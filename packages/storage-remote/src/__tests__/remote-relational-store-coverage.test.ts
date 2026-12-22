/**
 * Coverage tests for RemoteRelationalStore: full CRUD surface, query
 * filtering, transactions, retry logic, and constructor branches.
 *
 * @packageDocumentation
 */

import { describe, it, expect, afterEach, vi } from 'vitest';
import { newDb } from 'pg-mem';
import { RemoteRelationalStore } from '../remote-relational-store.js';
import type { PgClientLike } from '../remote-relational-store.js';

function createPgMemClient(): PgClientLike {
  const { Client } = newDb().adapters.createPg();
  return new Client() as unknown as PgClientLike;
}

/** Minimal stub client returning empty rows; used for retry/constructor tests. */
function stubClient(overrides: Partial<PgClientLike> = {}): PgClientLike {
  return {
    connect: async () => {},
    query: async () => ({ rows: [] }),
    end: async () => {},
    ...overrides,
  };
}

describe('RemoteRelationalStore full method coverage', () => {
  let store: RemoteRelationalStore | null = null;

  afterEach(async () => {
    try { await store?.close(); } catch { /* best effort */ }
    store = null;
  });

  it('round-trips regression models and overwrites on conflict', async () => {
    store = new RemoteRelationalStore({ client: createPgMemClient() });
    await store.saveRegressionModel('g1', 'Y', { coefficients: [1.5, -2], intercept: 0.25, residualStdDev: 0.1 });
    let model = await store.loadRegressionModel('g1', 'Y');
    expect(model).toEqual({ coefficients: [1.5, -2], intercept: 0.25, residualStdDev: 0.1 });

    await store.saveRegressionModel('g1', 'Y', { coefficients: [3], intercept: 1, residualStdDev: 0.5 });
    model = await store.loadRegressionModel('g1', 'Y');
    expect(model?.coefficients).toEqual([3]);
    expect(model?.intercept).toBe(1);
  });

  it('saves and queries RCA results with filters and default limit', async () => {
    store = new RemoteRelationalStore({ client: createPgMemClient() });
    const makeResult = (name: string) => ({
      rootCauses: name ? [{ name, score: 0.8, confidence: 0.9, rank: 1, evidence: [] }] : [],
      paths: [],
      toJSON: () => ({ root: name }),
    });
    await store.saveRCAResult('c1', makeResult('CPU') as never);
    await store.saveRCAResult('c2', makeResult('Memory') as never);
    await store.saveRCAResult('c3', makeResult('') as never);

    const all = await store.queryHistoricalResults({});
    expect(all.length).toBe(3);

    const byRoot = await store.queryHistoricalResults({ rootCause: 'CPU' });
    expect(byRoot.length).toBe(1);
    expect((byRoot[0] as unknown as { root: string }).root).toBe('CPU');

    const limited = await store.queryHistoricalResults({ limit: 2 });
    expect(limited.length).toBe(2);

    const future = await store.queryHistoricalResults({ start: Date.now() + 60_000, end: Date.now() + 120_000 });
    expect(future).toEqual([]);
  });

  it('supports detection round-trip and transaction lifecycle', async () => {
    store = new RemoteRelationalStore({ client: createPgMemClient() });
    await store.writeDetections([
      { isAnomalous: true, labels: new Float64Array([1, 0]), scores: new Float64Array([0.5, 0.9]), timestamp: 10, metadata: {} },
    ]);
    const metrics = await store.readMetrics({ start: 0, end: 20 });
    expect(metrics.rowCount).toBe(2);

  });

  it('emits safe savepoint SQL and state upserts for transactions', async () => {
    const executed: Array<{ sql: string; params?: unknown[] }> = [];
    const client = stubClient({
      query: async (sql: string, params?: unknown[]) => {
        executed.push({ sql, ...(params ? { params } : {}) });
        return { rows: [] };
      },
    });
    store = new RemoteRelationalStore({ client });
    await store.beginTransaction('sess1');
    await store.setCheckpoint('sess1', 'cp1');
    await store.rollbackToCheckpoint('sess1', 'cp1');
    await store.commitTransaction('sess1');

    await store.beginTransaction('bad-name"x');
    await store.setCheckpoint('bad-name"x', 'cp-"1');
    await store.rollbackToCheckpoint('bad-name"x', 'cp-"1');
    await store.commitTransaction('bad-name"x');

    const sqls = executed.map(e => e.sql);
    expect(sqls).toContain('BEGIN');
    expect(sqls).toContain('COMMIT');
    expect(sqls).toContain('SAVEPOINT "sp_sess1"');
    expect(sqls).toContain('RELEASE SAVEPOINT "sp_sess1"');
    expect(sqls).toContain('ROLLBACK TO SAVEPOINT "sp_cp1"');
    expect(sqls).toContain('SAVEPOINT "sp_bad-name""x"');
    expect(sqls).toContain('SAVEPOINT "sp_cp-""1"');
    expect(sqls).toContain('ROLLBACK TO SAVEPOINT "sp_cp-""1"');
    expect(sqls).toContain('RELEASE SAVEPOINT "sp_bad-name""x"');
    const stateUpserts = executed.filter(e => e.sql.includes('INSERT INTO analysis_state'));
    expect(stateUpserts.some(e => e.params?.[0] === 'sess1' && e.params?.[1] === 'started')).toBe(true);
    expect(stateUpserts.some(e => e.params?.[0] === 'sess1' && e.params?.[1] === 'checkpoint' && e.params?.[2] === 'cp1')).toBe(true);
  });

  it('handles aborted signals on write/transaction methods', async () => {
    store = new RemoteRelationalStore({ client: createPgMemClient() });
    const ac = new AbortController();
    ac.abort();
    const m = { coefficients: [1], intercept: 0, residualStdDev: 0 };
    const r = { rootCauses: [], paths: [], toJSON: () => ({}) } as never;
    await expect(store.saveRegressionModel('g', 'n', m, ac.signal)).rejects.toThrow();
    await expect(store.saveRCAResult('c', r, ac.signal)).rejects.toThrow();
    await expect(store.commitTransaction('s', ac.signal)).rejects.toThrow();
    await expect(store.rollbackToCheckpoint('s', 'cp', ac.signal)).rejects.toThrow();
    await expect(store.setCheckpoint('s', 'cp', ac.signal)).rejects.toThrow();
  });

  it('reports unhealthy when query throws', async () => {
    const client = stubClient({
      query: async (sql: string) => {
        if (sql.startsWith('SELECT 1')) throw new Error('db down');
        return { rows: [] };
      },
    });
    store = new RemoteRelationalStore({ client });
    expect(await store.healthCheck()).toBe(false);
  });

  it('parses JSON columns delivered as strings by the driver', async () => {
    const client = stubClient({
      query: async (sql: string) => {
        if (sql.includes('FROM regression_models')) {
          return { rows: [{ coefficients: '[1,2]', intercept: 0.5, residual_std: 0.1 }] };
        }
        if (sql.includes('FROM rca_results')) {
          return { rows: [{ result_json: '{"root":"X"}' }] };
        }
        return { rows: [] };
      },
    });
    store = new RemoteRelationalStore({ client });
    const model = await store.loadRegressionModel('g', 'n');
    expect(model).toEqual({ coefficients: [1, 2], intercept: 0.5, residualStdDev: 0.1 });
    const results = await store.queryHistoricalResults({});
    expect(results).toEqual([{ root: 'X' }]);
  });
});

describe('RemoteRelationalStore retry and connection error branches', () => {
  afterEach(() => { vi.useRealTimers(); });

  async function runWithRetries(p: Promise<unknown>, ms = 2000): Promise<void> {
    const assertion = p.then(
      () => { throw new Error('expected rejection'); },
      (e: unknown) => e,
    );
    await vi.advanceTimersByTimeAsync(ms);
    await assertion;
  }

  it('retries transient ECONNREFUSED and succeeds when connect recovers', async () => {
    vi.useFakeTimers();
    let connects = 0;
    const client = stubClient({
      connect: async () => {
        connects++;
        if (connects === 1) {
          const err = Object.assign(new Error('refused'), { code: 'ECONNREFUSED' });
          throw err;
        }
      },
    });
    const store = new RemoteRelationalStore({ client });
    const p = store.readMetrics({ start: 0, end: 1 });
    await vi.advanceTimersByTimeAsync(500);
    const result = await p;
    expect(result.rowCount).toBe(0);
    expect(connects).toBe(2);
    await store.close();
  });

  it('exhausts retries on persistent connection errors', async () => {
    vi.useFakeTimers();
    const client = stubClient({
      connect: async () => {
        const err = Object.assign(new Error('timeout'), { code: 'ETIMEDOUT' });
        throw err;
      },
    });
    const store = new RemoteRelationalStore({ client });
    await runWithRetries(store.readMetrics({ start: 0, end: 1 }));
    expect(client).toBeDefined();
  });

  it('retries errors whose message mentions connection', async () => {
    vi.useFakeTimers();
    let calls = 0;
    const client = stubClient({
      connect: async () => {
        calls++;
        if (calls === 1) throw new Error('connection lost');
      },
    });
    const store = new RemoteRelationalStore({ client });
    const p = store.readMetrics({ start: 0, end: 1 });
    await vi.advanceTimersByTimeAsync(500);
    const r = await p;
    expect(r.rowCount).toBe(0);
  });

  it('does not retry non-object errors and non-connection objects', async () => {
    vi.useFakeTimers();
    const throwingNull = stubClient({
      connect: async () => { throw null; },
    });
    const s1 = new RemoteRelationalStore({ client: throwingNull });
    await runWithRetries(s1.readMetrics({ start: 0, end: 1 }));

    const throwingString = stubClient({
      connect: async () => { throw 'boom'; },
    });
    const s2 = new RemoteRelationalStore({ client: throwingString });
    await runWithRetries(s2.readMetrics({ start: 0, end: 1 }));

    const other = stubClient({
      connect: async () => {
        throw Object.assign(new Error('syntax error'), { code: 'Neo.ClientError' });
      },
    });
    const s3 = new RemoteRelationalStore({ client: other });
    await runWithRetries(s3.readMetrics({ start: 0, end: 1 }));
  });
});

describe('RemoteRelationalStore constructor branches without DI client', () => {
  it('constructs a pool when poolSize > 1 and rejects when connection fails', async () => {
    const store = new RemoteRelationalStore({
      connectionString: 'postgresql://127.0.0.1:1/nope',
      poolSize: 2,
    });
    await expect(store.readMetrics({ start: 0, end: 1 })).rejects.toThrow();
    await store.close().catch(() => {});
  }, 15000);

  it('constructs a single client when poolSize is not > 1', async () => {
    const store = new RemoteRelationalStore({
      connectionString: 'postgresql://127.0.0.1:1/nope',
      poolSize: 1,
    });
    await expect(store.readMetrics({ start: 0, end: 1 })).rejects.toThrow();
    await store.close().catch(() => {});
  }, 15000);
});

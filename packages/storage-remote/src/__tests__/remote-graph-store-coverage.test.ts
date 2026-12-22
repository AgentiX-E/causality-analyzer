/**
 * Coverage tests for RemoteGraphStore: retry/backoff, logging, auth and
 * TLS configuration, empty-graph saves, health checks, and shutdown.
 *
 * @packageDocumentation
 */

import { describe, it, expect, afterEach, vi } from 'vitest';
import { createRequire } from 'module';
import { RemoteGraphStore } from '../remote-graph-store.js';
import type { DriverLike, SessionLike, TxLike } from '../remote-graph-store.js';
import { BoltDriverMock } from './bolt-session-mock.js';
import type { CausalGraph, GraphMetadata } from '@agentix-e/causality-analyzer-core';

const rawRequire = createRequire(import.meta.url);
const neo4j = rawRequire('neo4j-driver-lite') as {
  Neo4jError: new (message: string, code: string) => Error & { code?: string };
};

const meta = (id: string): GraphMetadata => ({
  id,
  method: 'pc',
  computedAt: 42,
  parameters: {},
  confidence: 0.9,
});

const graph = (nodes: string[], edges: CausalGraph['edges'] = []): CausalGraph => ({ nodes, edges });

/** A driver that delegates to BoltDriverMock after applying a per-session wrapper. */
function wrapDriver(
  wrapSession: (s: SessionLike) => SessionLike,
  inner: BoltDriverMock = new BoltDriverMock(),
): new (url: string, auth: unknown, config: Record<string, unknown>) => DriverLike {
  return class {
    session(): SessionLike { return wrapSession(inner.session()); }
    async close(): Promise<void> { inner.reset(); }
  } as unknown as new (url: string, auth: unknown, config: Record<string, unknown>) => DriverLike;
}

describe('RemoteGraphStore coverage: configuration', () => {
  const userCert = { certfile: '/cert.pem', keyfile: '/key.pem', password: 'pw' };

  const capture = (extra: Record<string, unknown>): Record<string, unknown> => {
    let captured: Record<string, unknown> = {};
    const store = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: class {
        constructor(_u: string, _a: unknown, cfg: Record<string, unknown>) { captured = cfg; }
        session(): SessionLike {
          return { run: async () => ({ records: [] }), executeWrite: async (fn) => fn({ run: async () => ({ records: [] }) }), close: async () => {} };
        }
        async close(): Promise<void> {}
      } as never,
      ...extra,
    });
    expect(store).toBeDefined();
    return captured;
  };

  it('passes trusted certificates and explicit tuning options', () => {
    const cfg = capture({
      trustedCertificates: ['CA-PEM'],
      maxPoolSize: 9,
      maxTransactionRetryTime: 1234,
      maxConnectionLifetime: 5555,
      connectionAcquisitionTimeout: 777,
      connectionLivenessCheckTimeout: 888,
      trustStrategy: 'TRUST_ALL_CERTIFICATES',
    });
    expect(cfg.trustedCertificates).toEqual(['CA-PEM']);
    expect(cfg.maxConnectionPoolSize).toBe(9);
    expect(cfg.maxTransactionRetryTime).toBe(1234);
    expect(cfg.maxConnectionLifetime).toBe(5555);
    expect(cfg.connectionAcquisitionTimeout).toBe(777);
    expect(cfg.connectionLivenessCheckTimeout).toBe(888);
    expect(cfg.trustStrategy).toBe('TRUST_ALL_CERTIFICATES');
  });

  it('passes file-path clientCertificate when mtls is absent', () => {
    const cfg = capture({ clientCertificate: userCert });
    expect(cfg.clientCertificate).toEqual(userCert);
  });

  it('includes mtls passphrase as clientCertificate password', () => {
    const cfg = capture({ mtls: { cert: 'CERT', key: 'KEY', passphrase: 'secret' } });
    const cc = cfg.clientCertificate as { certfile: string; keyfile: string; password?: string };
    expect(cc.password).toBe('secret');
    expect(cc.certfile).toContain('client.crt');
  });

  it('supports kerberos and custom auth tokens', () => {
    expect(() => new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      auth: { type: 'kerberos', ticket: 'TICKET' },
      _Driver: wrapDriver(s => s),
    })).not.toThrow();
    expect(() => new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      auth: {
        type: 'custom',
        principal: 'p',
        credentials: 'c',
        realm: 'r',
        scheme: 's',
        parameters: { a: 1 },
      },
      _Driver: wrapDriver(s => s),
    })).not.toThrow();
  });
});

describe('RemoteGraphStore coverage: retry, logging, and edge operations', () => {
  let warnSpy: ReturnType<typeof vi.spyOn> | null = null;
  let errorSpy: ReturnType<typeof vi.spyOn> | null = null;

  afterEach(() => {
    warnSpy?.mockRestore();
    errorSpy?.mockRestore();
    warnSpy = null;
    errorSpy = null;
    vi.useRealTimers();
  });

  it('retries ECONNRESET once and logs a warning with the default logger', async () => {
    warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    let failed = false;
    const store = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      retryBaseMs: 1,
      maxRetries: 2,
      _Driver: wrapDriver(s => ({
        run: async (q, p) => {
          if (!failed) {
            failed = true;
            const err = new Error('reset') as Error & { code?: string };
            err.code = 'ECONNRESET';
            throw err;
          }
          return s.run(q, p);
        },
        executeWrite: async (fn: (tx: TxLike) => Promise<unknown>) => s.executeWrite(fn as never) as never,
        close: async () => {},
      })) as never,
    });
    expect(await store.loadGraph('missing')).toBeNull();
    expect(warnSpy).toHaveBeenCalled();
  });

  it('retries retryable Neo4jError instances and logs on exhaustion', async () => {
    errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    let attempts = 0;
    const store = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      retryBaseMs: 1,
      maxRetries: 2,
      _Driver: wrapDriver(() => ({
        run: async () => {
          attempts++;
          throw new neo4j.Neo4jError('transient', 'Neo.TransientError.General');
        },
        executeWrite: async () => { throw new Error('unused'); },
        close: async () => {},
      })) as never,
    });
    await expect(store.loadGraph('x')).rejects.toThrow('transient');
    expect(attempts).toBe(2);
    expect(errorSpy).toHaveBeenCalled();
  });

  it('does not retry thrown non-Error values or permanent errors', async () => {
    errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const throws = (value: unknown) => wrapDriver(() => ({
      run: async () => { throw value; },
      executeWrite: async () => { throw value; },
      close: async () => {},
    })) as never;

    const s1 = new RemoteGraphStore({ uri: 'bolt://x', retryBaseMs: 1, maxRetries: 1, _Driver: throws('boom') });
    await expect(s1.loadGraph('x')).rejects.toBe('boom');

    const s2 = new RemoteGraphStore({ uri: 'bolt://x', retryBaseMs: 1, maxRetries: 1, _Driver: throws(new Error('plain')) });
    await expect(s2.loadGraph('x')).rejects.toThrow('plain');

    const s3 = new RemoteGraphStore({ uri: 'bolt://x', retryBaseMs: 1, maxRetries: 1, _Driver: throws(null) });
    await expect(s3.loadGraph('x')).rejects.toBeNull();
    expect(errorSpy).toHaveBeenCalled();
  });

  it('saves graphs with empty node/edge lists and skips empty UNWIND queries', async () => {
    const mock = new BoltDriverMock();
    const store = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: wrapDriver(s => s, mock),
    });
    await store.saveGraph(graph([]), meta('g-empty'));
    expect(await store.loadGraph('g-empty')).toBeNull();

    await store.saveGraph(graph(['A']), meta('g-nodes-only'));
    const loaded = await store.loadGraph('g-nodes-only');
    expect(loaded).toEqual({ nodes: ['A'], edges: [] });

    await store.saveGraph(graph(['A', 'B'], [{ source: 'A', target: 'B', weight: 1, directed: true }]), meta('g-full'));
    const full = await store.loadGraph('g-full');
    expect(full?.edges).toHaveLength(1);
  });

  it('returns null when latest version exists but the node list is empty', async () => {
    const store = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: class {
        session(): SessionLike {
          return {
            run: async (q: string) => {
              if (q.includes('max(n.version)')) return { records: [{ get: () => 1 }] };
              return { records: [] };
            },
            executeWrite: async (fn) => fn({ run: async () => ({ records: [] }) }),
            close: async () => {},
          };
        }
        async close(): Promise<void> {}
      } as never,
    });
    expect(await store.loadGraph('g')).toBeNull();
  });

  it('falls back to Date.now() when listGraphVersions has null computedAt', async () => {
    const store = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: class {
        session(): SessionLike {
          return {
            run: async () => ({
              records: [{
                get: (k: string) => (k === 'graphId' ? 'g' : k === 'version' ? 1 : null),
              }],
            }),
            executeWrite: async (fn) => fn({ run: async () => ({ records: [] }) }),
            close: async () => {},
          };
        }
        async close(): Promise<void> {}
      } as never,
    });
    const versions = await store.listGraphVersions('g');
    expect(versions).toHaveLength(1);
    expect(versions[0]!.timestamp).toBeGreaterThan(0);
  });

  it('findSimilarGraphs skips graphs whose load returns null', async () => {
    const mock = new BoltDriverMock();
    const store = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: wrapDriver(s => s, mock),
    });
    await store.saveGraph(graph([]), meta('empty-g'));
    await store.saveGraph(graph(['A', 'B'], [{ source: 'A', target: 'B', weight: 1, directed: true }]), meta('real-g'));
    const results = await store.findSimilarGraphs(graph(['A', 'B']), 5);
    expect(results).toHaveLength(1);
    expect(results[0]!.nodes).toEqual(['A', 'B']);
  });

  it('healthCheck uses getServerInfo when available and handles failures', async () => {
    const make = (driver: Partial<DriverLike> & { getServerInfo?: () => Promise<unknown> }) =>
      new RemoteGraphStore({
        uri: 'bolt://localhost:7687',
        _Driver: class { constructor() {} } as never,
      });
    // Use explicit _Driver classes that expose getServerInfo.
    const okDriver = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: class {
        async getServerInfo() { return { address: 'x' }; }
        session(): SessionLike { return { run: async () => ({ records: [] }), executeWrite: async (fn) => fn({ run: async () => ({ records: [] }) }), close: async () => {} }; }
        async close(): Promise<void> {}
      } as never,
    });
    expect(await okDriver.healthCheck()).toBe(true);

    const failDriver = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: class {
        async getServerInfo() { throw new Error('down'); }
        session(): SessionLike { return { run: async () => ({ records: [] }), executeWrite: async (fn) => fn({ run: async () => ({ records: [] }) }), close: async () => {} }; }
        async close(): Promise<void> {}
      } as never,
    });
    expect(await failDriver.healthCheck()).toBe(false);

    // No getServerInfo: falls back to a session query.
    const sessionOk = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: class {
        session(): SessionLike { return { run: async () => ({ records: [] }), executeWrite: async (fn) => fn({ run: async () => ({ records: [] }) }), close: async () => {} }; }
        async close(): Promise<void> {}
      } as never,
    });
    expect(await sessionOk.healthCheck()).toBe(true);

    const sessionFail = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: class {
        session(): SessionLike { return { run: async () => { throw new Error('down'); }, executeWrite: async (fn) => fn({ run: async () => ({ records: [] }) }), close: async () => {} }; }
        async close(): Promise<void> {}
      } as never,
    });
    expect(await sessionFail.healthCheck()).toBe(false);
    expect(make).toBeDefined();
  });

  it('gracefulShutdown works with the default timeout', async () => {
    vi.useFakeTimers();
    const store = new RemoteGraphStore({
      uri: 'bolt://localhost:7687',
      _Driver: class {
        session(): SessionLike { return { run: async () => ({ records: [] }), executeWrite: async (fn) => fn({ run: async () => ({ records: [] }) }), close: async () => {} }; }
        async close(): Promise<void> {}
      } as never,
    });
    const p = store.gracefulShutdown();
    await vi.advanceTimersByTimeAsync(5000);
    await expect(p).resolves.toBeUndefined();
  });
});

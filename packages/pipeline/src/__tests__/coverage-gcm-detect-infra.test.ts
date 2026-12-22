/**
 * Additional behavioral coverage for root infrastructure, visualization
 * builders, and data preprocessing helpers.
 */
import { describe, it, expect, vi, afterEach } from 'vitest';
import { ColumnarTable } from '@agentix-e/causality-analyzer-core';
import { CausalGraph } from '../graph/causal-graph.js';
import { StreamingPipeline } from '../streaming.js';
import { AuditLogger, MetricsRegistry } from '../observability.js';
import { RateLimiter } from '../rate-limiter.js';
import { FusionAnalyzer } from '../viz/fusion.js';
import {
  buildTimeseriesVizData,
  buildRankingVizData,
  buildGraphVizData,
} from '../viz/viz-data.js';
import { discretize, extractWindows, imputeMean, standardize } from '../data/standardizer.js';

function makeRCA(method: string, causes: Array<{ name: string; score: number }>, paths: Array<{ nodes: string[]; score: number }> = []) {
  return {
    rootCauses: causes.map((c, idx) => ({
      name: c.name,
      score: c.score,
      confidence: 0.8,
      rank: idx + 1,
      evidence: [{ type: 'causal_effect', description: c.name, value: c.score }],
    })),
    paths: paths as never,
    metadata: { method, analyzedAt: 0, durationMs: 0, extra: {} },
    toJSON() { return {}; },
  } as never;
}

// ── streaming.ts ──────────────────────────────────────────────────────
describe('streaming edge coverage', () => {
  it('shifts history, handles missing keys as NaN, and short clean windows return empty', () => {
    const g = new CausalGraph(['A', 'B']);
    g.addEdge('A', 'B');
    const pipeline = new StreamingPipeline(g, {
      windowSize: 5,
      slideInterval: 5,
      maxHistory: 5,
    });

    let result = null;
    for (let i = 0; i < 5; i++) {
      result = pipeline.ingest({ A: i, B: i * 2 });
      if (i < 4) expect(result).toBeNull();
    }
    // 5 valid points → window of size 5 < 10 → empty result
    expect(result).not.toBeNull();
    expect(result!.anomalies).toEqual([]);
    expect(result!.rootCauses).toBeNull();

    // Missing key becomes NaN; history shift triggers because maxHistory = 5
    expect(pipeline.ingest({ A: 1 })).toBeNull();
    // Further points prove the pipeline did not crash and still processes windows
    let later = null;
    for (let i = 0; i < 4; i++) later = pipeline.ingest({ A: 1, B: 2 });
    expect(later).not.toBeNull();
    expect(later!.anomalies).toEqual([]);
  });

  it('returns null on slide ticks before the window is full', () => {
    const g = new CausalGraph(['X']);
    const pipeline = new StreamingPipeline(g, { windowSize: 10, slideInterval: 5 });
    for (let i = 0; i < 5; i++) {
      expect(pipeline.ingest({ X: i })).toBeNull();
    }
    // 5th point hits a slide boundary but window not full yet
    for (let i = 5; i < 6; i++) expect(pipeline.ingest({ X: i })).toBeNull();
    let res = null;
    for (let i = 6; i < 10; i++) res = pipeline.ingest({ X: i });
    expect(res).not.toBeNull();
    expect(res!.anomalies).toEqual([]);
  });

  it('detects outlying window and runs heuristic RCA', () => {
    const g = new CausalGraph(['A', 'B']);
    g.addEdge('A', 'B');
    const pipeline = new StreamingPipeline(g, {
      windowSize: 30,
      slideInterval: 30,
      maxHistory: 100,
    });

    for (let i = 0; i < 29; i++) {
      expect(pipeline.ingest({ A: 0, B: 0 })).toBeNull();
    }
    const result = pipeline.ingest({ A: 100, B: 100 });
    expect(result).not.toBeNull();
    expect(result!.anomalies.length).toBeGreaterThanOrEqual(1);
    for (const a of result!.anomalies) {
      expect(Math.abs(a.score)).toBeGreaterThan(2);
    }
    expect(result!.rootCauses).not.toBeNull();
    expect(Array.isArray(result!.rootCauses!.rootCauses)).toBe(true);
  });

  it('only records anomalous nodes with score > 2 when another node is normal', () => {
    const g = new CausalGraph(['A', 'B']);
    g.addEdge('A', 'B');
    const pipeline = new StreamingPipeline(g, {
      windowSize: 30,
      slideInterval: 30,
      maxHistory: 100,
    });
    for (let i = 0; i < 29; i++) pipeline.ingest({ A: 0, B: 10 });
    const result = pipeline.ingest({ A: 100, B: 10 });
    expect(result).not.toBeNull();
    expect(result!.anomalies.map(a => a.node)).toEqual(['A']);
    for (const a of result!.anomalies) expect(Math.abs(a.score)).toBeGreaterThan(2);
  });

  it('processStream collects non-null window results', async () => {
    const g = new CausalGraph(['X']);
    const pipeline = new StreamingPipeline(g, { windowSize: 5, slideInterval: 5 });
    async function* source() {
      for (let i = 0; i < 10; i++) yield { X: i };
    }
    const results = await pipeline.processStream(source());
    expect(results.length).toBe(2);
    expect(results.every(r => r.anomalies.length === 0)).toBe(true);
  });
});

// ── observability.ts ──────────────────────────────────────────────────
describe('observability edge coverage', () => {
  it('MetricsRegistry exports zero summaries for empty histogram buckets', () => {
    const reg = new MetricsRegistry();
    // Inject an empty bucket to exercise defensive zero-summary branch
    const internal = reg as unknown as { histograms: Map<string, number[]> };
    internal.histograms.set('empty.bucket', []);
    reg.observe('latency', 10);
    reg.observe('latency', 30);
    const hists = reg.exportHistograms();
    const empty = hists.find(h => h.name === 'empty.bucket')!;
    expect(empty).toEqual({ name: 'empty.bucket', count: 0, sum: 0, min: 0, max: 0 });
    const latency = hists.find(h => h.name === 'latency')!;
    expect(latency.count).toBe(2);
    expect(latency.min).toBe(10);
    expect(latency.max).toBe(30);
  });

  it('AuditLogger forwards context/error and handles missing logger methods', () => {
    const info: Array<{ msg: string; ctx: unknown }> = [];
    const err: Array<{ msg: string; ctx: unknown }> = [];
    const logger = {
      info: (msg: string, ctx: unknown) => info.push({ msg, ctx }),
      error: (msg: string, ctx: unknown) => err.push({ msg, ctx }),
      warn: () => {},
      debug: () => {},
    } as never;
    const audit = new AuditLogger(logger);
    audit.log('ok.event', 1.234, true, { a: 1 });
    audit.log('fail.event', 2, false, undefined, 'boom');
    expect(info[0]!.msg).toBe('[audit] ok.event');
    expect(err[0]!.msg).toBe('[audit] fail.event');
    expect((err[0]!.ctx as Record<string, unknown>).error).toBe('boom');
    // Audit with logger missing info method should be optional-chained safely
    const partial = new AuditLogger({} as never);
    expect(() => partial.log('x', 1, true)).not.toThrow();
  });
});

// ── rate-limiter.ts ───────────────────────────────────────────────────
describe('rate-limiter HTTP window edge coverage', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('blocks requests past maxRequests and reports reset time until new window', () => {
    vi.useFakeTimers();
    vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'));
    const limiter = new RateLimiter({ maxRequests: 2, windowMs: 1000 });

    const first = limiter.check('client');
    expect(first).toEqual({ allowed: true, remaining: 1, resetInMs: 1000 });
    const second = limiter.check('client');
    expect(second.allowed).toBe(true);
    expect(second.remaining).toBe(0);

    const third = limiter.check('client');
    expect(third.allowed).toBe(false);
    expect(third.remaining).toBe(0);
    expect(third.resetInMs).toBe(1000);

    vi.advanceTimersByTime(400);
    const blocked = limiter.check('client');
    expect(blocked.allowed).toBe(false);
    expect(blocked.resetInMs).toBe(600);

    vi.advanceTimersByTime(600);
    const reset = limiter.check('client');
    expect(reset.allowed).toBe(true);
    expect(reset.remaining).toBe(1);
    expect(reset.resetInMs).toBe(1000);

    // Different client has independent bucket
    expect(limiter.check('other').allowed).toBe(true);
  });
});

// ── viz/fusion.ts ─────────────────────────────────────────────────────
describe('viz/fusion edge coverage', () => {
  it('weighted fusion merges log RCA and implements toJSON', () => {
    const fusion = new FusionAnalyzer({ strategy: 'weighted' });
    const metric = makeRCA('metric', [{ name: 'cpu', score: 0.9 }], [{ nodes: ['cpu'], score: 0.9 }]);
    const trace = makeRCA('trace', [{ name: 'db', score: 0.5 }], [{ nodes: ['db'], score: 0.5 }]);
    const log = makeRCA('log', [{ name: 'cpu', score: 0.4 }]);
    const res = fusion.fuse(metric, trace, log);
    expect(res.rootCauses[0]!.name).toBe('cpu');
    expect(res.paths.length).toBe(2);
    const json = res.toJSON();
    expect(json.rootCauses).toBeDefined();
    expect(json.paths.length).toBe(2);
    expect(json.metadata.method).toBe('fusion_weighted');
  });

  it('nested fusion combines metric scope with matching trace causes and implements toJSON', () => {
    const fusion = new FusionAnalyzer({ strategy: 'nested' });
    const metric = makeRCA('metric', [{ name: 'cpu', score: 0.8 }, { name: 'mem', score: 0.6 }], [{ nodes: ['cpu'], score: 0.8 }]);
    const trace = makeRCA('trace', [{ name: 'cpu', score: 0.7 }, { name: 'disk', score: 0.9 }]);
    const res = fusion.fuse(metric, trace);
    expect(res.rootCauses.map(r => r.name)).toContain('cpu');
    expect(res.rootCauses.map(r => r.name)).toContain('mem');
    expect(res.rootCauses.map(r => r.name)).not.toContain('disk');
    expect(res.rootCauses[0]!.rank).toBe(1);
    const json = res.toJSON();
    expect(json.paths).toHaveLength(1);
    expect(json.metadata.method).toBe('fusion_nested');
  });

  it('nested fusion fallback to single input or empty placeholder implements toJSON', () => {
    const fusion = new FusionAnalyzer({ strategy: 'nested' });
    const metric = makeRCA('metric', [{ name: 'cpu', score: 0.8 }]);
    expect(fusion.fuse(metric, null).rootCauses).toHaveLength(1);
    expect(fusion.fuse(null, metric).rootCauses).toHaveLength(1);

    const empty = fusion.fuse(null, null);
    expect(empty.rootCauses).toEqual([]);
    expect(empty.toJSON()).toEqual({});
  });

  it('voting fusion tie-breaks by score and implements toJSON', () => {
    const fusion = new FusionAnalyzer({ strategy: 'voting' });
    const metric = makeRCA('metric', [
      { name: 'low', score: 0.2 },
      { name: 'high', score: 0.9 },
      { name: 'shared', score: 0.5 },
    ]);
    const trace = makeRCA('trace', [
      { name: 'shared', score: 0.4 },
      { name: 'mid', score: 0.6 },
    ]);
    const res = fusion.fuse(metric, trace);
    // shared has 2 votes, others 1. Among single-vote entries max score sorts desc
    expect(res.rootCauses[0]!.name).toBe('shared');
    const singleVoteNames = res.rootCauses.slice(1).map(r => r.name);
    expect(singleVoteNames.indexOf('high')).toBeLessThan(singleVoteNames.indexOf('mid'));
    expect(singleVoteNames.indexOf('mid')).toBeLessThan(singleVoteNames.indexOf('low'));
    const json = res.toJSON();
    expect(json.rootCauses.length).toBe(res.rootCauses.length);
    expect(json.rootCauses[0]!.name).toBe('shared');
    expect(json.metadata.method).toBe('fusion_voting');

    // Empty input voting works and emits empty causes
    const empty = fusion.fuse(null, null);
    expect(empty.rootCauses).toEqual([]);
    expect(empty.metadata.method).toBe('fusion_voting');
  });
});

// ── viz/viz-data.ts ───────────────────────────────────────────────────
describe('viz/viz-data edge coverage', () => {
  it('timeseries falls back to indices when timestamps are missing', () => {
    const data = buildTimeseriesVizData(
      { cpu: [1, 2, 3] },
      [100],
      [1, 2],
      'cpu',
    );
    expect(data.series[0]!.data.map(d => d.ts)).toEqual([100, 1, 2]);
    expect(data.anomalyRegions).toHaveLength(1);
    expect(data.anomalyRegions[0]!.start).toBe(1);
    expect(data.anomalyRegions[0]!.end).toBe(2);
    expect(data.anomalyRegions[0]!.rootCause).toBe('cpu');
  });

  it('ranking builder handles empty path node arrays with empty root fallback', () => {
    const causes = [{ name: 'cpu', score: 0.8, confidence: 0.9, rank: 1, evidence: [] }] as never;
    const paths = [
      { nodes: [], score: 0.2 },
      { nodes: ['a', 'b'], score: 0.7 },
    ] as never;
    const res = buildRankingVizData(causes, paths);
    expect(res.rootCauses).toHaveLength(1);
    expect(res.propagationPaths[0]!.root).toBe('');
    expect(res.propagationPaths[1]!.root).toBe('a');
    expect(res.propagationPaths[1]!.path).toEqual(['a', 'b']);
  });

  it('graph builder maps root cause, anomaly and intermediate node types', () => {
    const res = buildGraphVizData(
      ['A', 'B', 'C'],
      [{ source: 'A', target: 'B', weight: 1, directed: true }],
      [{ name: 'A', score: 0.9, confidence: 0.9, rank: 1, evidence: [] }] as never,
      ['B'],
    );
    const byId = new Map(res.nodes.map(n => [n.id, n]));
    expect(byId.get('A')!.type).toBe('root_cause');
    expect(byId.get('B')!.type).toBe('anomaly');
    expect(byId.get('C')!.type).toBe('intermediate');
    expect(byId.get('C')!.score).toBe(0);
  });
});

// ── data/standardizer.ts ──────────────────────────────────────────────
describe('standardizer edge coverage', () => {
  it('discretize handles mixed-order data and constant columns', () => {
    const mixed = ColumnarTable.fromRows([3, 1, 4, 1, 5, 9, 2].map(v => ({ x: v })));
    const d = discretize(mixed, 3);
    const vals = Array.from(d.column('x'));
    expect(vals.every(v => v >= 0 && v <= 2)).toBe(true);
    expect(vals[5]).toBe(2); // value 9 is the maximum → top bin
    expect(vals[0]).toBe(0);

    const constant = ColumnarTable.fromRows([5, 5, 5, 5].map(v => ({ x: v })));
    const dc = discretize(constant, 4);
    expect(Array.from(dc.column('x'))).toEqual([0, 0, 0, 0]);
  });

  it('standardize, windows and mean imputation handle degenerate data', () => {
    const constant = ColumnarTable.fromRows([2, 2, 2].map(v => ({ a: v, b: v })));
    for (const method of ['zscore', 'minmax', 'robust'] as const) {
      const out = standardize(constant, method);
      const vals = Array.from(out.column('a'));
      expect(vals.every(v => Number.isFinite(v))).toBe(true);
    }

    const table = ColumnarTable.fromRows([
      { x: 1 }, { x: NaN }, { x: 3 }, { x: NaN },
    ]);
    const imputed = imputeMean(table);
    expect(Array.from(imputed.column('x'))).toEqual([1, 2, 3, 2]);

    // All-NaN column falls back to mean 0
    const allNaN = ColumnarTable.fromRows([{ x: NaN }, { x: NaN }]);
    expect(Array.from(imputeMean(allNaN).column('x'))).toEqual([0, 0]);

    const windows = [...extractWindows(ColumnarTable.fromRows(
      Array.from({ length: 5 }, (_, i) => ({ x: i })),
    ), 3, 2)];
    expect(windows).toHaveLength(2);
    expect(windows[0]!.rowCount).toBe(3);
  });
});

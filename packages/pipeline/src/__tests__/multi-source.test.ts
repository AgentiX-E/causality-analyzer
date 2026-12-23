import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { RCAgent } from '../agent/rca-agent.js';
import {
  MultiSourceScorer,
  bucketTraceSpans,
  traceShiftsFromBuckets,
  type TraceSpan,
  type TraceBuckets,
} from '../analyze/multi-source.js';

const T0 = 1_000_000; // aligned to 60s boundary: 16 * 60000 = 960000 is nearest multiple below

function span(service: string, durationMs: number, timestampMs: number): TraceSpan {
  return { service, durationMs, timestampMs };
}

function bucket(ts: number, max: number, count: number): [number, number, number] {
  return [Math.floor(ts / 60_000) * 60_000, max, count];
}

describe('bucketTraceSpans', () => {
  it('returns an empty object for empty input', () => {
    expect(bucketTraceSpans([])).toEqual({});
  });

  it('aggregates max duration and count per service and minute, sorted by time', () => {
    const aligned = Math.floor(T0 / 60_000) * 60_000;
    const spans = [
      span('a', 10, aligned + 5_000),
      span('a', 25, aligned + 10_000),
      span('a', 7, aligned + 61_000),
      span('b', 3, aligned + 1_000),
    ];
    const out = bucketTraceSpans(spans);
    expect(out.a).toEqual([
      [aligned, 25, 2],
      [aligned + 60_000, 7, 1],
    ]);
    expect(out.b).toEqual([[aligned, 3, 1]]);
  });

  it('uses the default width for invalid bucket sizes', () => {
    const aligned = Math.floor(T0 / 60_000) * 60_000;
    for (const bad of [0, -5, Number.NaN]) {
      const out = bucketTraceSpans([span('a', 1, aligned + 10)], bad);
      expect(out.a![0]![0]).toBe(aligned);
    }
  });

  it('skips malformed spans', () => {
    const good = Math.floor(T0 / 60_000) * 60_000;
    const badSpans: unknown[] = [
      { service: '', durationMs: 5, timestampMs: good },
      { service: 123, durationMs: 5, timestampMs: good },
      { service: 'a', durationMs: Number.NaN, timestampMs: good },
      { service: 'a', durationMs: Number.POSITIVE_INFINITY, timestampMs: good },
      { service: 'a', durationMs: -1, timestampMs: good },
      { service: 'a', durationMs: 5, timestampMs: Number.NaN },
      { service: 'a', durationMs: 5, timestampMs: good + 10 },
    ];
    const out = bucketTraceSpans(badSpans as TraceSpan[]);
    expect(Object.keys(out)).toEqual(['a']);
    expect(out.a).toEqual([[good, 5, 1]]);
  });
});

describe('traceShiftsFromBuckets', () => {
  it('returns no shifts for non-finite split times', () => {
    const buckets: TraceBuckets = { a: [[0, 1, 5]] };
    expect(traceShiftsFromBuckets(buckets, Number.NaN)).toEqual([]);
  });

  it('computes pre/post worst-case ratios with the minimum sample gate', () => {
    const buckets: TraceBuckets = {
      root: [bucket(T0, 100, 3), bucket(T0 + 60_000, 100, 2), bucket(T0 + 120_000, 500, 3), bucket(T0 + 180_000, 400, 2)],
      victim: [bucket(T0, 100, 10), bucket(T0 + 120_000, 150, 10)],
      sparse: [bucket(T0, 100, 1), bucket(T0 + 120_000, 900, 1)],
    };
    const shifts = traceShiftsFromBuckets(buckets, T0 + 90_000, 5);
    expect(shifts.map(s => s.service)).toEqual(['root', 'victim']);
    const root = shifts[0]!;
    expect(root).toMatchObject({ preMax: 100, postMax: 500, preSamples: 5, postSamples: 5 });
    expect(root.ratio).toBeCloseTo((500 + 1) / (100 + 1), 12);
    const victim = shifts[1]!;
    expect(victim.ratio).toBeCloseTo((150 + 1) / (100 + 1), 12);
  });

  it('sorts ties deterministically by service name', () => {
    const buckets: TraceBuckets = {
      zeta: [bucket(T0, 10, 5), bucket(T0 + 60_000, 20, 5)],
      alpha: [bucket(T0, 10, 5), bucket(T0 + 60_000, 20, 5)],
    };
    const shifts = traceShiftsFromBuckets(buckets, T0 + 60_000, 5);
    expect(shifts.map(s => s.service)).toEqual(['alpha', 'zeta']);
  });

  it('ignores malformed bucket entries and tolerates zero minimum samples', () => {
    const buckets: TraceBuckets = {
      noisy: [
        [Number.NaN, 100, 5],
        [T0, Number.NaN, 5],
        [T0, 100, Number.NaN],
        [T0, 100, 0],
        [T0, 100, -3],
        [T0 + 60_000, 50, 4],
      ],
    };
    const shifts = traceShiftsFromBuckets(buckets, T0 + 10, 0);
    expect(shifts).toHaveLength(1);
    expect(shifts[0]).toMatchObject({ preMax: 0, postMax: 50, preSamples: 0, postSamples: 4, ratio: 51 });
  });

  it('accepts custom bucket widths and falls back on invalid ones', () => {
    const customBuckets: TraceBuckets = {
      a: [
        [0, 10, 5],
        [10_000, 30, 5],
      ],
    };
    const custom = traceShiftsFromBuckets(customBuckets, 15_000, 5, 10_000);
    expect(custom[0]!.ratio).toBeCloseTo(31 / 11, 12);
    // Invalid width falls back to 60s buckets, aligned with the supplied data.
    const minuteBuckets: TraceBuckets = {
      a: [
        [0, 10, 5],
        [120_000, 30, 5],
      ],
    };
    for (const bad of [0, -1, Number.NaN]) {
      const fallback = traceShiftsFromBuckets(minuteBuckets, 130_000, 5, bad);
      expect(fallback[0]).toMatchObject({ preMax: 10, postMax: 30 });
    }
  });
});

describe('MultiSourceScorer', () => {
  const confidentMetric = [
    { service: 'root', score: 10 },
    { service: 'victim', score: 1 },
  ];
  const ambiguousMetric = [
    { service: 'victim', score: 6 },
    { service: 'root', score: 5.5 },
  ];
  const traceSpike: TraceBuckets = {
    root: [bucket(T0, 100, 10), bucket(T0 + 60_000, 500, 10)],
    victim: [bucket(T0, 100, 10), bucket(T0 + 60_000, 120, 10)],
  };
  const split = T0 + 30_000;

  it('exposes merged configuration', () => {
    const scorer = new MultiSourceScorer({ bucketMs: 1000 });
    expect(scorer.describe()).toMatchObject({
      ambiguousMargin: 0.5,
      minTraceRatio: 2,
      minTraceMargin: 0.4,
      minSamplesPerWindow: 5,
      bucketMs: 1000,
    });
  });

  it('keeps a confident metric ranking even when traces spike', () => {
    const out = new MultiSourceScorer().score(confidentMetric, traceSpike, split);
    expect(out.overridden).toBe(false);
    expect(out.source).toBe('metric');
    expect(out.ranking).toEqual(['root', 'victim']);
    expect(out.reason).toContain('metric ranking is confident');
    expect(out.traceTop).toBe('root');
  });

  it('overrides an ambiguous metric ranking when one service shows an isolated spike', () => {
    const trace: TraceBuckets = {
      root: [bucket(T0, 100, 10), bucket(T0 + 60_000, 500, 10)],
      victim: [bucket(T0, 100, 10), bucket(T0 + 60_000, 110, 10)],
    };
    const out = new MultiSourceScorer().score(ambiguousMetric, trace, split);
    expect(out.overridden).toBe(true);
    expect(out.source).toBe('trace');
    expect(out.ranking).toEqual(['root', 'victim']);
    expect(out.metricTop).toBe('victim');
    expect(out.traceTop).toBe('root');
    expect(out.metricMargin).toBeCloseTo((6 - 5.5) / 6, 12);
    expect(out.reason).toContain('trace override');
  });

  it('keeps metric ranking when trace ratio is not strong enough', () => {
    const trace: TraceBuckets = {
      root: [bucket(T0, 100, 10), bucket(T0 + 60_000, 150, 10)],
      victim: [bucket(T0, 100, 10), bucket(T0 + 60_000, 105, 10)],
    };
    const out = new MultiSourceScorer().score(ambiguousMetric, trace, split);
    expect(out.overridden).toBe(false);
    expect(out.ranking).toEqual(['victim', 'root']);
    expect(out.reason).toContain('below 2');
  });

  it('keeps metric ranking when the trace spike is not isolated', () => {
    const trace: TraceBuckets = {
      root: [bucket(T0, 100, 10), bucket(T0 + 60_000, 500, 10)],
      victim: [bucket(T0, 100, 10), bucket(T0 + 60_000, 480, 10)],
    };
    const out = new MultiSourceScorer().score(ambiguousMetric, trace, split);
    expect(out.overridden).toBe(false);
    expect(out.reason).toContain('trace isolation');
  });

  it('does not override when the trace leader is already the metric top', () => {
    const trace: TraceBuckets = {
      victim: [bucket(T0, 100, 10), bucket(T0 + 60_000, 500, 10)],
      root: [bucket(T0, 100, 10), bucket(T0 + 60_000, 110, 10)],
    };
    const out = new MultiSourceScorer().score(ambiguousMetric, trace, split);
    expect(out.overridden).toBe(false);
    expect(out.reason).toContain('trace top equals metric top');
  });

  it('uses trace ranking alone when no metric candidates exist', () => {
    const out = new MultiSourceScorer().score([], traceSpike, split);
    expect(out.source).toBe('trace');
    expect(out.overridden).toBe(false);
    expect(out.metricTop).toBe('');
    expect(out.ranking).toEqual(['root', 'victim']);
    expect(out.reason).toContain('no metric candidates');
  });

  it('returns no source when neither modality provides evidence', () => {
    const out = new MultiSourceScorer().score([], null, split);
    expect(out.source).toBe('none');
    expect(out.ranking).toEqual([]);
    expect(out.traceTop).toBeNull();
    expect(out.reason).toContain('no evidence available');
  });

  it('treats missing or sparse traces as no trace evidence', () => {
    const sparse: TraceBuckets = { root: [bucket(T0, 100, 1)] };
    for (const input of [undefined, null, {}, sparse]) {
      const out = new MultiSourceScorer().score(confidentMetric, input as TraceBuckets | null | undefined, split);
      expect(out.traceTop).toBeNull();
      expect(out.source).toBe('metric');
      expect(out.reason).toContain('no trace evidence');
    }
  });

  it('filters non-finite metric scores, sorts candidates and handles single candidates', () => {
    const scorer = new MultiSourceScorer();
    const messy = [
      { service: 'zeta', score: 2 },
      { service: 'alpha', score: 2 },
      { service: 'bad', score: Number.NaN },
    ];
    const out = scorer.score(messy, null, split);
    expect(out.ranking).toEqual(['alpha', 'zeta']);
    expect(out.metricMargin).toBe(0);

    const single = scorer.score([{ service: 'only', score: 3 }], null, split);
    expect(single.metricMargin).toBe(1);
    expect(single.ranking).toEqual(['only']);
  });

  it('treats non-positive metric scores as zero margin and single trace shifts as full isolation', () => {
    const trace: TraceBuckets = {
      root: [bucket(T0, 10, 10), bucket(T0 + 60_000, 500, 10)],
    };
    const out = new MultiSourceScorer().score(
      [
        { service: 'victim', score: 0 },
        { service: 'other', score: 0 },
      ],
      trace,
      split,
    );
    expect(out.metricMargin).toBe(0);
    expect(out.traceMargin).toBe(1);
    expect(out.overridden).toBe(true);
    expect(out.ranking[0]).toBe('root');
    expect(out.ranking).toContain('victim');
  });
});

// ── RCAgent metric + trace fusion ─────────────────────────────────────

describe('RCAgent multi-source fusion', () => {
  function shiftMatrix(): number[][] {
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) {
      const post = i >= 10;
      rows.push([
        post ? 10 + (i % 2) : 1 + (i % 2),
        post ? 9 + (i % 2) : 1 + (i % 2),
      ]);
    }
    return rows;
  }

  function spikeBuckets(): TraceBuckets {
    const cut = 20 * 60_000;
    return {
      a: [[cut - 60_000, 100, 10], [cut, 100, 10]],
      b: [[cut - 60_000, 10, 10], [cut, 100, 10]],
    };
  }

  it('overrides a low-margin metric ranking with decisive trace evidence', () => {
    const agent = new RCAgent();
    const base = agent.diagnoseV3(new Matrix(shiftMatrix()), ['a', 'b'], undefined, {
      splitIndex: 10,
      skipGraph: true,
    });
    expect(base.ranking[0]!.component).toBe('a');
    expect(base.multiSource).toBeUndefined();

    const fused = agent.diagnoseV3(new Matrix(shiftMatrix()), ['a', 'b'], undefined, {
      splitIndex: 10,
      skipGraph: true,
      traceBuckets: spikeBuckets(),
      splitTimeMs: 20 * 60_000,
    });
    expect(fused.ranking[0]!.component).toBe('b');
    expect(fused.multiSource).toEqual({
      overridden: true,
      source: 'trace',
      metricTop: 'a',
      traceTop: 'b',
      reason: expect.stringContaining('trace override') as string,
    });
  });

  it('keeps the metric ranking when traces are absent or splitTimeMs is missing', () => {
    const agent = new RCAgent();
    const noSplit = agent.diagnoseV3(new Matrix(shiftMatrix()), ['a', 'b'], undefined, {
      splitIndex: 10,
      skipGraph: true,
      traceBuckets: spikeBuckets(),
    });
    expect(noSplit.ranking[0]!.component).toBe('a');
    expect(noSplit.multiSource).toBeUndefined();

    const noTraces = agent.diagnoseV3(new Matrix(shiftMatrix()), ['a', 'b'], undefined, {
      splitIndex: 10,
      skipGraph: true,
      splitTimeMs: 20 * 60_000,
    });
    expect(noTraces.multiSource).toBeUndefined();
  });

  it('respects multiSourceConfig and supports diagnoseMetrics fusion', () => {
    const agent = new RCAgent();
    const rows = shiftMatrix();
    const columns = ['a_cpu', 'b_cpu'];
    const blocked = agent.diagnoseMetrics(new Matrix(rows), columns, {
      splitIndex: 10,
      skipGraph: true,
      traceBuckets: spikeBuckets(),
      splitTimeMs: 20 * 60_000,
      multiSourceConfig: { ambiguousMargin: 0 },
    });
    expect(blocked.ranking[0]!.component).toBe('a');
    expect(blocked.multiSource!.overridden).toBe(false);
    expect(blocked.multiSource!.source).toBe('metric');

    const fused = agent.diagnoseMetrics(new Matrix(rows), columns, {
      splitIndex: 10,
      skipGraph: true,
      traceBuckets: spikeBuckets(),
      splitTimeMs: 20 * 60_000,
    });
    expect(fused.ranking[0]!.component).toBe('b');
    expect(fused.multiSource!.overridden).toBe(true);
  });

  it('fuses deterministic log evidence through diagnoseV3 without traces', () => {
    const agent = new RCAgent();
    const logs = [
      { service: 'a', timestampMs: 100_000, message: 'normal' },
      { service: 'b', timestampMs: 100_000, message: 'normal' },
      { service: 'b', timestampMs: 1_200_000, message: 'Starting the service' },
      { service: 'b', timestampMs: 1_201_000, message: 'listening on port 8080' },
    ];
    const fused = agent.diagnoseV3(new Matrix(shiftMatrix()), ['a', 'b'], undefined, {
      splitIndex: 10,
      skipGraph: true,
      splitTimeMs: 20 * 60_000,
      logs,
    });
    expect(fused.ranking[0]!.component).toBe('b');
    expect(fused.multiSource).toMatchObject({
      overridden: true,
      source: 'log',
      logTop: 'b',
      logMargin: 3,
    });

    const emptyLogs = agent.diagnoseV3(new Matrix(shiftMatrix()), ['a', 'b'], undefined, {
      splitIndex: 10,
      skipGraph: true,
      splitTimeMs: 20 * 60_000,
      logs: [],
    });
    expect(emptyLogs.multiSource).toBeUndefined();
  });
});

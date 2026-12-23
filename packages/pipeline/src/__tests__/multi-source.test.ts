import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { RCAgent } from '../agent/rca-agent.js';
import {
  MultiSourceScorer,
  bucketTraceSpans,
  traceShiftsFromBuckets,
  isTraceReachable,
  isTraceRoot,
  resolveGrpcPeerService,
  serviceTopologyKey,
  type TraceSpan,
  type TraceBuckets,
  type TraceTopology,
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

  it('attributes gRPC client spans to the callee service and leaves others unchanged', () => {
    const aligned = Math.floor(T0 / 60_000) * 60_000;
    const spans: TraceSpan[] = [
      { service: 'frontend', durationMs: 42, timestampMs: aligned + 1_000, operationName: 'hipstershop.CartService/GetCart' },
      { service: 'frontend', durationMs: 7, timestampMs: aligned + 2_000, operationName: 'frontend' },
      { service: 'frontend', durationMs: 9, timestampMs: aligned + 3_000, operationName: 'opentelemetry.proto.collector.trace.v1.TraceService/Export' },
      { service: 'frontend', durationMs: 11, timestampMs: aligned + 4_000, operationName: 99 as unknown as string },
    ];
    const out = bucketTraceSpans(spans);
    expect(out.cartservice).toEqual([[aligned, 42, 1]]);
    expect(out.frontend).toEqual([[aligned, 11, 3]]);
  });
});

describe('trace topology helpers', () => {
  it('resolves gRPC peer services and ignores collector or non-gRPC operations', () => {
    expect(resolveGrpcPeerService('hipstershop.CartService/GetCart')).toBe('cartservice');
    expect(resolveGrpcPeerService('grpc.hipstershop.CurrencyService/Convert')).toBe('currencyservice');
    expect(resolveGrpcPeerService('/hipstershop.ProductCatalogService/ListProducts')).toBe('productcatalogservice');
    expect(resolveGrpcPeerService('opentelemetry.proto.collector.trace.v1.TraceService/Export')).toBeNull();
    expect(resolveGrpcPeerService('GET /api/v1/travelservice/trips/left')).toBeNull();
    expect(resolveGrpcPeerService('')).toBeNull();
    expect(resolveGrpcPeerService(undefined as unknown as string)).toBeNull();
  });

  it('canonicalizes service names across naming conventions', () => {
    expect(serviceTopologyKey('frontend')).toBe('frontend');
    expect(serviceTopologyKey('front-end')).toBe('frontend');
    expect(serviceTopologyKey('frontendservice')).toBe('frontend');
    expect(serviceTopologyKey('orderservice')).toBe('order');
    expect(serviceTopologyKey('service')).toBe('service');
    expect(serviceTopologyKey('')).toBe('');
  });

  it('checks directed reachability with cycles, invalid edges and transitivity', () => {
    const topology: TraceTopology = [
      { caller: 'frontendservice', callee: 'cartservice' },
      { caller: 'cartservice', callee: 'db' },
      { caller: 'frontend', callee: 'cart' },
      { caller: '', callee: 'x' },
      { caller: 'x', callee: '' },
      { caller: 'x', callee: 'x' },
      null as unknown as { caller: string; callee: string },
    ];
    expect(isTraceReachable(topology, 'front-end', 'cart')).toBe(true);
    expect(isTraceReachable(topology, 'front-end', 'db')).toBe(true);
    expect(isTraceReachable(topology, 'front-end', 'front-end')).toBe(true);
    expect(isTraceReachable(topology, 'db', 'front-end')).toBe(false);
    expect(isTraceReachable(topology, '', 'cart')).toBe(false);
    expect(isTraceReachable(topology, 'front-end', '')).toBe(false);
    expect(isTraceReachable(null, 'a', 'b')).toBe(false);
    expect(isTraceReachable(undefined, 'a', 'b')).toBe(false);
    expect(isTraceReachable([], 'a', 'b')).toBe(false);
    expect(isTraceReachable([{ caller: 'a', callee: 'a' }], 'a', 'b')).toBe(false);
    const cyclic: TraceTopology = [
      { caller: 'a', callee: 'b' },
      { caller: 'b', callee: 'a' },
    ];
    expect(isTraceReachable(cyclic, 'a', 'c')).toBe(false);
    expect(isTraceReachable(cyclic, 'a', 'b')).toBe(true);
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
    expect(root).toMatchObject({ prePeak: 100, postPeak: 495, preSamples: 5, postSamples: 5 });
    expect(root.ratio).toBeCloseTo((495 + 1) / (100 + 1), 12);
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
    expect(shifts[0]).toMatchObject({ prePeak: 0, postPeak: 50, preSamples: 0, postSamples: 4, ratio: 51 });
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
      expect(fallback[0]).toMatchObject({ prePeak: 10, postPeak: 30 });
    }
  });
});

describe('isTraceRoot', () => {
  it('recognizes roots with outgoing edges and no incoming edges', () => {
    const topology: TraceTopology = [
      { caller: 'frontend', callee: 'checkoutservice' },
      { caller: 'checkoutservice', callee: 'paymentservice' },
    ];
    expect(isTraceRoot(topology, 'frontend')).toBe(true);
    expect(isTraceRoot(topology, 'checkoutservice')).toBe(false);
    expect(isTraceRoot(topology, 'paymentservice')).toBe(false);
    expect(isTraceRoot(null, 'frontend')).toBe(false);
    expect(isTraceRoot([], 'frontend')).toBe(false);
  });

  it('canonicalizes names and ignores malformed or self-loop edges', () => {
    const topology: TraceTopology = [
      { caller: '', callee: 'x' },
      { caller: 'frontendservice', callee: 'frontendservice' },
      { caller: 'frontendservice', callee: 'cartservice' },
      { caller: 'cartservice', callee: 'currencyservice' },
    ];
    expect(isTraceRoot(topology, 'frontend')).toBe(true);
    expect(isTraceRoot(topology, 'cartservice')).toBe(false);
    expect(isTraceRoot(topology, '')).toBe(false);
  });
});

describe('traceShiftsFromBuckets robust quantile', () => {
  it('suppresses a single bucket outlier under the default p95 peak', () => {
    const pre = Array.from({ length: 100 }, (_, i) => bucket(T0 + i * 60_000, 100, 1));
    const post = Array.from({ length: 100 }, (_, i) => bucket(T0 + (100 + i) * 60_000, i === 50 ? 5000 : 100, 1));
    const [shift] = traceShiftsFromBuckets({ svc: [...pre, ...post] }, T0 + 100 * 60_000, 5);
    expect(shift!.prePeak).toBe(100);
    expect(shift!.postPeak).toBe(100);
    expect(shift!.ratio).toBe(1);
  });

  it('honours traceBucketQuantile bounds and invalid fallbacks', () => {
    const pre = [bucket(T0, 10, 5), bucket(T0 + 60_000, 20, 5)];
    const post = [bucket(T0 + 120_000, 100, 5), bucket(T0 + 180_000, 200, 5)];
    const buckets: TraceBuckets = { svc: [...pre, ...post] };
    const split = T0 + 120_000;
    const low = traceShiftsFromBuckets(buckets, split, 5, 60_000, 0)[0]!;
    const high = traceShiftsFromBuckets(buckets, split, 5, 60_000, 1)[0]!;
    const clamped = traceShiftsFromBuckets(buckets, split, 5, 60_000, 5)[0]!;
    const invalid = traceShiftsFromBuckets(buckets, split, 5, 60_000, Number.NaN)[0]!;
    expect(low.ratio).toBeCloseTo((100 + 1) / (10 + 1), 12);
    expect(high.ratio).toBeCloseTo(201 / 21, 12);
    expect(clamped.ratio).toBeCloseTo(high.ratio, 12);
    expect(invalid.ratio).toBeCloseTo(traceShiftsFromBuckets(buckets, split)[0]!.ratio, 12);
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
      logMinScore: 1.5,
      logMinMargin: 0.5,
      logDownstreamMarginDiscount: 0.1,
      logDownstreamMinScore: 0.5,
      traceBucketQuantile: 0.95,
      logRequireRestartForOverride: true,
    });
  });

  it('suppresses trace overrides from an entry root whose latency cascades from the metric top', () => {
    const ordered = [
      { service: 'leaf', score: 6 },
      { service: 'other', score: 5.5 },
    ];
    const trace: TraceBuckets = {
      root: [bucket(T0, 100, 10), bucket(T0 + 60_000, 500, 10)],
      leaf: [bucket(T0, 100, 10), bucket(T0 + 60_000, 120, 10)],
      other: [bucket(T0, 100, 10), bucket(T0 + 60_000, 110, 10)],
    };
    const topology: TraceTopology = [{ caller: 'root', callee: 'leaf' }];
    const blocked = new MultiSourceScorer().score(ordered, trace, split, undefined, topology);
    expect(blocked.overridden).toBe(false);
    expect(blocked.source).toBe('metric');
    expect(blocked.ranking[0]).toBe('leaf');
    expect(blocked.reason).toContain('entry caller');

    // The same evidence override succeeds without topology or when the root
    // does not reach the metric top.
    const withoutTopology = new MultiSourceScorer().score(ordered, trace, split);
    expect(withoutTopology.source).toBe('trace');
    expect(withoutTopology.ranking[0]).toBe('root');
    const unrelated: TraceTopology = [{ caller: 'root', callee: 'other' }];
    const reachable = new MultiSourceScorer().score(ordered, trace, split, undefined, unrelated);
    expect(reachable.source).toBe('trace');
    expect(reachable.ranking[0]).toBe('root');

    // Supplying logs must not bypass the topology-aware trace gate.
    const withLogs = new MultiSourceScorer().score(ordered, trace, split, [], topology);
    expect(withLogs.ranking[0]).toBe('leaf');
    expect(withLogs.logTop).toBeNull();
  });

  it('matches canonical service names across metric and trace rankings', () => {
    const ordered = [
      { service: 'frontend', score: 6 },
      { service: 'victim', score: 5.5 },
    ];
    const trace: TraceBuckets = {
      frontendservice: [bucket(T0, 100, 10), bucket(T0 + 60_000, 500, 10)],
      victim: [bucket(T0, 100, 10), bucket(T0 + 60_000, 110, 10)],
    };
    const out = new MultiSourceScorer().score(ordered, trace, split);
    expect(out.overridden).toBe(false);
    expect(out.source).toBe('metric');
    expect(out.ranking).toEqual(['frontend', 'victim']);
    expect(out.reason).toContain('trace top equals metric top');
  });

  it('discounts the log margin gate for a downstream callee in trace topology', () => {
    const ordered = [
      { service: 'frontend', score: 10 },
      { service: 'paymentservice', score: 1 },
    ];
    const templates = [
      'exception alpha',
      'exception beta',
      'exception gamma',
      'exception delta',
      'exception epsilon',
      'exception zeta',
      'exception eta',
    ];
    const logs = [
      { service: 'frontend', timestampMs: 100_000, message: 'normal' },
      { service: 'paymentservice', timestampMs: 100_000, message: 'normal' },
      { service: 'cartservice', timestampMs: 100_000, message: 'normal' },
      { service: 'cartservice', timestampMs: 1_000_000, message: 'Starting the service' },
      { service: 'cartservice', timestampMs: 1_000_100, message: 'exception zero' },
      ...templates.map((message, index) => ({
        service: 'paymentservice',
        timestampMs: 1_000_000 + index,
        message,
      })),
    ];
    const topology: TraceTopology = [{ caller: 'frontend', callee: 'cartservice' }];
    const out = new MultiSourceScorer().score(ordered, null, split, logs, topology);
    expect(out.logMargin).toBeGreaterThan(0.4);
    expect(out.logMargin).toBeLessThan(0.5);
    expect(out.source).toBe('log');
    expect(out.ranking[0]).toBe('cartservice');
    expect(out.logTopologyRelation).toBe('downstream');
    expect(out.reason).toContain('margin');
    expect(out.reason).toContain('downstream');

    for (const logDownstreamMarginDiscount of [0, Number.NaN, Number.POSITIVE_INFINITY]) {
      const strict = new MultiSourceScorer({ logDownstreamMarginDiscount }).score(
        ordered,
        null,
        split,
        logs,
        topology,
      );
      expect(strict.source).toBe('metric');
      expect(strict.ranking[0]).toBe('frontend');
      expect(strict.logTop).toBe('cartservice');
      expect(strict.reason).toContain('below gate');
    }
  });

  it('accepts a low-score downstream log top only with undiscounted margin', () => {
    const ordered = [
      { service: 'frontend', score: 10 },
      { service: 'paymentservice', score: 1 },
    ];
    const logs = [
      { service: 'frontend', timestampMs: 100_000, message: 'normal' },
      { service: 'cartservice', timestampMs: 100_000, message: 'normal' },
      { service: 'cartservice', timestampMs: 1_000_000, message: 'exception unique' },
    ];
    const topology: TraceTopology = [{ caller: 'frontend', callee: 'cartservice' }];
    const accepted = new MultiSourceScorer().score(ordered, null, split, logs, topology);
    expect(accepted.logTop).toBe('cartservice');
    expect(accepted.source).toBe('log');
    expect(accepted.ranking[0]).toBe('cartservice');
    expect(accepted.logTopologyRelation).toBe('downstream');

    const strictMargin = new MultiSourceScorer({ logMinMargin: 0.6 }).score(
      ordered, null, split, logs, topology,
    );
    expect(strictMargin.source).toBe('metric');
    expect(strictMargin.ranking[0]).toBe('frontend');

    const strictScore = new MultiSourceScorer({ logDownstreamMinScore: Number.NaN }).score(
      ordered, null, split, logs, topology,
    );
    expect(strictScore.source).toBe('metric');
    expect(strictScore.ranking[0]).toBe('frontend');

    const nondownstream = new MultiSourceScorer().score(ordered, null, split, logs);
    expect(nondownstream.source).toBe('metric');
    expect(nondownstream.ranking[0]).toBe('frontend');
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

  it('accepts a downstream callee log top despite consensus (trace topology)', () => {
    const ordered = [
      { service: 'frontend', score: 10 },
      { service: 'cartservice', score: 1 },
    ];
    const trace: TraceBuckets = {
      frontend: [bucket(T0, 100, 10), bucket(T0 + 60_000, 500, 10)],
      cartservice: [bucket(T0, 100, 10), bucket(T0 + 60_000, 110, 10)],
    };
    const logs = [
      { service: 'frontend', timestampMs: 100_000, message: 'normal' },
      { service: 'cartservice', timestampMs: 100_000, message: 'normal' },
      { service: 'cartservice', timestampMs: 1_000_000, message: 'Starting the service' },
      { service: 'cartservice', timestampMs: 1_001_000, message: 'listening on port 8080' },
    ];
    const topology: TraceTopology = [{ caller: 'frontendservice', callee: 'cartservice' }];
    const out = new MultiSourceScorer().score(ordered, trace, split, logs, topology);
    expect(out.overridden).toBe(true);
    expect(out.source).toBe('log');
    expect(out.ranking[0]).toBe('cartservice');
    expect(out.logTopologyRelation).toBe('downstream');
    expect(out.reason).toContain('trace topology');
  });

  it('vetoes a log top that is an upstream caller of the baseline top', () => {
    const logs = [
      { service: 'root', timestampMs: 100_000, message: 'normal' },
      { service: 'victim', timestampMs: 100_000, message: 'normal' },
      { service: 'victim', timestampMs: 1_000_000, message: 'Starting the service' },
      { service: 'victim', timestampMs: 1_001_000, message: 'listening on port 8080' },
    ];
    const topology: TraceTopology = [{ caller: 'victim', callee: 'root' }];
    const out = new MultiSourceScorer().score(confidentMetric, null, split, logs, topology);
    expect(out.overridden).toBe(false);
    expect(out.source).toBe('metric');
    expect(out.ranking[0]).toBe('root');
    expect(out.logTop).toBe('victim');
    expect(out.logTopologyRelation).toBe('upstream');
    expect(out.reason).toContain('upstream cascade symptom');
  });

  it('falls back to consensus veto when topology is ambiguous or absent', () => {
    const ordered = [
      { service: 'a', score: 10 },
      { service: 'b', score: 1 },
    ];
    const trace: TraceBuckets = {
      a: [bucket(T0, 100, 10), bucket(T0 + 60_000, 500, 10)],
      b: [bucket(T0, 100, 10), bucket(T0 + 60_000, 120, 10)],
    };
    const logs = [
      { service: 'a', timestampMs: 100_000, message: 'normal' },
      { service: 'b', timestampMs: 100_000, message: 'normal' },
      { service: 'b', timestampMs: 1_000_000, message: 'Starting the service' },
      { service: 'b', timestampMs: 1_001_000, message: 'listening on port 8080' },
    ];
    const cyclic: TraceTopology = [
      { caller: 'a', callee: 'b' },
      { caller: 'b', callee: 'a' },
    ];
    for (const topology of [null, cyclic]) {
      const out = new MultiSourceScorer().score(ordered, trace, split, logs, topology);
      expect(out.overridden).toBe(false);
      expect(out.ranking[0]).toBe('a');
      expect(out.reason).toContain('cross-source consensus');
    }
  });

  it('records a null topology relation when log and baseline tops agree', () => {
    const ordered = [
      { service: 'root', score: 10 },
      { service: 'victim', score: 1 },
    ];
    const logs = [
      { service: 'root', timestampMs: 100_000, message: 'normal' },
      { service: 'root', timestampMs: 1_000_000, message: 'Starting the service' },
      { service: 'root', timestampMs: 1_001_000, message: 'listening on port 8080' },
    ];
    const out = new MultiSourceScorer().score(ordered, null, split, logs, [{ caller: 'root', callee: 'victim' }]);
    expect(out.source).toBe('log');
    expect(out.logTopologyRelation).toBeNull();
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

  it('passes trace topology through diagnoseV3 for downstream resolution', () => {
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
      traceTopology: [{ caller: 'a', callee: 'b' }],
    });
    expect(fused.ranking[0]!.component).toBe('b');
    expect(fused.multiSource).toMatchObject({
      source: 'log',
      logTopologyRelation: 'downstream',
    });
  });
});

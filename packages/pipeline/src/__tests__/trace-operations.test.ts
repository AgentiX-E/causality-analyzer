import { describe, it, expect } from 'vitest';
import {
  MultiSourceScorer,
  bucketTraceOperations,
  traceOperationShiftsFromBuckets,
  type TraceOperationBuckets,
  type TraceSpan,
  type TraceTopology,
} from '../analyze/multi-source.js';

const T0 = 960_000; // aligned to a 60s boundary
const SPLIT = T0 + 60_000;

function callTreeSpan(
  service: string,
  durationMs: number,
  timestampMs: number,
  extra: Partial<TraceSpan> = {},
): TraceSpan {
  return { service, durationMs, timestampMs, ...extra };
}

function opBucket(
  ts: number,
  selfSum: number,
  selfCount: number,
  netSum = 0,
  netCount = 0,
): [number, number, number, number, number] {
  return [ts, selfSum, selfCount, netSum, netCount];
}

describe('bucketTraceOperations', () => {
  it('returns an empty object for empty input', () => {
    expect(bucketTraceOperations([])).toEqual({});
  });

  it('splits server self time and client network time over a call tree', () => {
    const spans: TraceSpan[] = [
      callTreeSpan('frontend', 100, T0 + 1_000, {
        spanId: 'f', operationName: 'GET /cart', traceId: 't1',
      }),
      callTreeSpan('frontend', 60, T0 + 1_100, {
        spanId: 'c', parentSpanId: 'f', operationName: 'GET /cart/items', traceId: 't1',
      }),
      callTreeSpan('cartservice', 40, T0 + 1_200, {
        spanId: 's', parentSpanId: 'c', operationName: 'GET /cart/items', traceId: 't1',
      }),
    ];
    const out = bucketTraceOperations(spans);
    // frontend server span (self = 100 - 60) and its client span (net = 60 - 40)
    expect(out.frontend!['GET /cart']).toEqual([[T0, 40, 1, 0, 0]]);
    // Client span is attributed to the callee service and its own operation.
    expect(out.cartservice!['GET /cart/items']).toEqual([
      [T0, 40, 1, 20, 1],
    ]);
  });

  it('removes all child durations from self spans and clamps negative self time', () => {
    const spans: TraceSpan[] = [
      callTreeSpan('api', 50, T0 + 1_000, { spanId: 'a', operationName: 'op' }),
      callTreeSpan('api', 20, T0 + 1_100, {
        spanId: 'a1', parentSpanId: 'a', operationName: 'child',
      }),
      callTreeSpan('api', 40, T0 + 1_200, {
        spanId: 'a2', parentSpanId: 'a', operationName: 'child',
      }),
    ];
    const out = bucketTraceOperations(spans);
    // Parent self time clamps to zero; children are separate self spans too.
    expect(out.api!.op).toEqual([[T0, 0, 1, 0, 0]]);
    expect(out.api!.child).toEqual([[T0, 60, 2, 0, 0]]);
  });

  it('attributes a client span to its longest different-service child and sums diff children', () => {
    const spans: TraceSpan[] = [
      callTreeSpan('gateway', 100, T0 + 1_000, { spanId: 'p', operationName: 'fanout' }),
      callTreeSpan('slow', 30, T0 + 1_010, {
        spanId: 's1', parentSpanId: 'p', operationName: 'run',
      }),
      callTreeSpan('fast', 50, T0 + 1_020, {
        spanId: 's2', parentSpanId: 'p', operationName: 'run',
      }),
      // A same-service child of the server span remains part of gateway self time.
      callTreeSpan('gateway', 20, T0 + 1_030, {
        spanId: 'g1', parentSpanId: 'p', operationName: 'local',
      }),
    ];
    const out = bucketTraceOperations(spans);
    // gateway p is a call span (diff children exist) -> attributed to fast with net 100 - 80 = 20.
    expect(out.fast!.fanout).toEqual([[T0, 0, 0, 20, 1]]);
    expect(out.slow!.run).toEqual([[T0, 30, 1, 0, 0]]);
    expect(out.fast!.run).toEqual([[T0, 50, 1, 0, 0]]);
    expect(out.gateway?.fanout).toBeUndefined();
  });

  it('uses the deterministic alphabetical tie-break when diff children have equal duration', () => {
    const spans: TraceSpan[] = [
      callTreeSpan('gateway', 50, T0 + 1_000, { spanId: 'p', operationName: 'fanout' }),
      callTreeSpan('zservice', 20, T0 + 1_010, {
        spanId: 'z', parentSpanId: 'p', operationName: 'run',
      }),
      callTreeSpan('aservice', 20, T0 + 1_020, {
        spanId: 'a', parentSpanId: 'p', operationName: 'run',
      }),
    ];
    const out = bucketTraceOperations(spans);
    expect(out.aservice?.fanout).toEqual([[T0, 0, 0, 10, 1]]);
    expect(out.zservice?.fanout).toBeUndefined();
  });

  it('aggregates multiple spans into sorted per-minute buckets without resolving peer names', () => {
    const spans: TraceSpan[] = [
      // No ids: treated as a self span attributed to the raw owner service even for a gRPC path.
      callTreeSpan('frontend', 10, T0 + 5_000, { operationName: 'hipstershop.CartService/GetCart' }),
      callTreeSpan('frontend', 20, T0 + 6_000, { operationName: 'hipstershop.CartService/GetCart' }),
      callTreeSpan('frontend', 5, T0 + 61_000, { operationName: 'hipstershop.CartService/GetCart' }),
      callTreeSpan('frontend', 7, T0 + 5_500),
    ];
    const out = bucketTraceOperations(spans);
    expect(Object.keys(out)).toEqual(['frontend']);
    expect(Object.keys(out.frontend!)).toEqual(['', 'hipstershop.CartService/GetCart']);
    expect(out.frontend!['']).toEqual([[T0, 7, 1, 0, 0]]);
    expect(out.frontend!['hipstershop.CartService/GetCart']).toEqual([
      [T0, 30, 2, 0, 0],
      [T0 + 60_000, 5, 1, 0, 0],
    ]);
  });

  it('links parents by traceId and ignores children whose parent is missing', () => {
    const spans: TraceSpan[] = [
      callTreeSpan('api', 100, T0 + 1_000, { traceId: 't1', spanId: 'same', operationName: 'root' }),
      callTreeSpan('api', 40, T0 + 1_050, {
        traceId: 't1', spanId: 'c1', parentSpanId: 'same', operationName: 'client',
      }),
      callTreeSpan('db', 30, T0 + 1_100, {
        traceId: 't1', spanId: 's1', parentSpanId: 'c1', operationName: 'query',
      }),
      callTreeSpan('api', 100, T0 + 61_000, { traceId: 't2', spanId: 'same', operationName: 'root' }),
      callTreeSpan('db', 10, T0 + 62_100, {
        traceId: 't9', spanId: 'c2', parentSpanId: 'same', operationName: 'query',
      }),
    ];
    const out = bucketTraceOperations(spans);
    // t1 links api root -> api client -> db; t2 has no same-trace child and t9 is an orphan span for db.
    expect(out.api!.root).toEqual([[T0, 60, 1, 0, 0], [T0 + 60_000, 100, 1, 0, 0]]);
    expect(out.db!.client).toEqual([[T0, 0, 0, 10, 1]]);
    expect(out.db!.query).toEqual([
      [T0, 30, 1, 0, 0],
      [T0 + 60_000, 10, 1, 0, 0],
    ]);
  });

  it('falls back to the default bucket width and skips malformed spans', () => {
    const good = T0;
    const badSpans: unknown[] = [
      { service: '', durationMs: 5, timestampMs: good },
      { service: 123, durationMs: 5, timestampMs: good },
      { service: 'a', durationMs: Number.NaN, timestampMs: good },
      { service: 'a', durationMs: Number.POSITIVE_INFINITY, timestampMs: good },
      { service: 'a', durationMs: -1, timestampMs: good },
      { service: 'a', durationMs: 5, timestampMs: Number.NaN },
      { service: 'a', durationMs: 5, timestampMs: good + 10, operationName: 42 },
    ];
    for (const width of [0, -5, Number.NaN]) {
      const out = bucketTraceOperations(badSpans as TraceSpan[], width);
      expect(out).toEqual({ a: { '': [[T0, 5, 1, 0, 0]] } });
    }
  });

  it('links only the first duplicate span key while keeping every record', () => {
    const spans: TraceSpan[] = [
      callTreeSpan('a', 10, T0 + 1_000, { spanId: 'dup', operationName: 'op' }),
      callTreeSpan('a', 6, T0 + 1_050, { spanId: 'dup', operationName: 'op' }),
      callTreeSpan('a', 4, T0 + 1_100, {
        spanId: 'child', parentSpanId: 'dup', operationName: 'child',
      }),
    ];
    const out = bucketTraceOperations(spans);
    // Only the first duplicate span links the child, so it keeps 10 - 4 = 6 self time.
    // The second duplicate remains an independent self span (6), and the child keeps 4.
    expect(out.a!.op).toEqual([[T0, 12, 2, 0, 0]]);
    expect(out.a!.child).toEqual([[T0, 4, 1, 0, 0]]);
  });
});

describe('traceOperationShiftsFromBuckets', () => {
  it('returns an empty list for invalid split times or malformed bucket maps', () => {
    expect(traceOperationShiftsFromBuckets({}, Number.NaN)).toEqual([]);
    expect(traceOperationShiftsFromBuckets({}, Number.POSITIVE_INFINITY)).toEqual([]);
    expect(traceOperationShiftsFromBuckets(null as unknown as TraceOperationBuckets, SPLIT)).toEqual([]);
    expect(traceOperationShiftsFromBuckets({ svc: null } as unknown as TraceOperationBuckets, SPLIT)).toEqual([]);
  });

  it('splits buckets at minute granularity and multiplies self and network ratios', () => {
    const buckets: TraceOperationBuckets = {
      api: {
        handle: [
          // Bucket containing the split belongs to the post window.
          opBucket(T0, 100, 10),
          opBucket(T0 + 60_000, 1_000, 10),
        ],
        call: [
          opBucket(T0, 0, 0, 100, 10),
          opBucket(T0 + 60_000, 0, 0, 300, 10),
        ],
      },
      idle: {
        handle: [
          opBucket(T0, 100, 10, 50, 10),
          opBucket(T0 + 60_000, 100, 10, 50, 10),
        ],
      },
    };
    const shifts = traceOperationShiftsFromBuckets(buckets, SPLIT, 5);
    expect(shifts.map(s => s.service)).toEqual(['api', 'idle']);
    const api = shifts[0]!;
    expect(api.selfRatio).toBeCloseTo((100 + 1) / (10 + 1), 12);
    expect(api.networkRatio).toBeCloseTo((30 + 1) / (10 + 1), 12);
    expect(api.ratio).toBeCloseTo(api.selfRatio * api.networkRatio, 12);
    expect(api.selfOperation).toBe('handle');
    expect(api.networkOperation).toBe('call');
    expect(api.selfSamples).toBe(20);
    expect(api.networkSamples).toBe(20);

    const idle = shifts[1]!;
    expect(idle.selfOperation).toBe('handle');
    expect(idle.networkOperation).toBe('handle');
    expect(idle.ratio).toBeCloseTo(1, 12);
  });

  it('treats a missing modality as neutral ratio one', () => {
    const selfOnly: TraceOperationBuckets = {
      onlySelf: {
        op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 1_000, 10)],
      },
    };
    const [shift] = traceOperationShiftsFromBuckets(selfOnly, SPLIT, 5);
    expect(shift!.networkRatio).toBe(1);
    expect(shift!.networkOperation).toBeNull();
    expect(shift!.networkSamples).toBe(0);
    expect(shift!.ratio).toBeCloseTo((100 + 1) / (10 + 1), 12);

    const netOnly: TraceOperationBuckets = {
      onlyNet: {
        op: [opBucket(T0, 0, 0, 100, 10), opBucket(T0 + 60_000, 0, 0, 300, 10)],
      },
    };
    const [netShift] = traceOperationShiftsFromBuckets(netOnly, SPLIT, 5);
    expect(netShift!.selfRatio).toBe(1);
    expect(netShift!.selfOperation).toBeNull();
    expect(netShift!.selfSamples).toBe(0);
    expect(netShift!.ratio).toBeCloseTo((30 + 1) / (10 + 1), 12);
  });

  it('requires minimum samples independently for self and network windows', () => {
    const buckets: TraceOperationBuckets = {
      sparse: {
        self: [opBucket(T0, 50, 3), opBucket(T0 + 60_000, 500, 3)],
        net: [opBucket(T0, 0, 0, 50, 10), opBucket(T0 + 60_000, 0, 0, 500, 10)],
      },
      empty: {
        self: [opBucket(T0, 0, 0), opBucket(T0 + 60_000, 0, 0)],
      },
    };
    const [shift] = traceOperationShiftsFromBuckets(buckets, SPLIT, 5);
    expect(shift!.service).toBe('sparse');
    expect(shift!.selfRatio).toBe(1);
    expect(shift!.networkRatio).toBeGreaterThan(1);
  });

  it('handles invalid minimum sample values and zero-count buckets', () => {
    const buckets: TraceOperationBuckets = {
      svc: {
        op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 200, 10)],
      },
    };
    for (const min of [0, -3, Number.NaN]) {
      const shifts = traceOperationShiftsFromBuckets(buckets, SPLIT, min);
      expect(shifts).toHaveLength(1);
      expect(shifts[0]!.ratio).toBeCloseTo((20 + 1) / (10 + 1), 12);
    }
    // Even with minSamples <= 0, a window without spans is not eligible.
    const zeroOnly: TraceOperationBuckets = {
      svc: { op: [opBucket(T0, 0, 0), opBucket(T0 + 60_000, 10, 1)] },
    };
    expect(traceOperationShiftsFromBuckets(zeroOnly, SPLIT, 0)).toEqual([]);
  });

  it('skips malformed bucket rows and ignores non-finite or negative values', () => {
    const buckets: TraceOperationBuckets = {
      svc: {
        bad: [
          null as unknown as [number, number, number, number, number],
          [T0] as unknown as [number, number, number, number, number],
          [Number.NaN, 100, 10, 0, 0],
          [T0, Number.NaN, 10, 0, 0],
          [T0, 100, Number.NaN, 0, 0],
          [T0, 100, -1, 0, 0],
          [T0, -5, 10, 0, 0],
          [T0, 0, 0, Number.POSITIVE_INFINITY, 0],
          [T0 + 60_000, 200, 10, 0, 0],
        ],
      },
    };
    const shifts = traceOperationShiftsFromBuckets(buckets, SPLIT, 5);
    // Only the final valid post bucket remains, so pre has no samples -> omitted.
    expect(shifts).toEqual([]);
  });

  it('selects the maximum operation ratios and orders ties deterministically by service', () => {
    const buckets: TraceOperationBuckets = {
      beta: {
        a: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 100, 10)],
        b: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 1_000, 10)],
      },
      alpha: {
        z: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 1_000, 10)],
        y: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 200, 10)],
      },
    };
    const shifts = traceOperationShiftsFromBuckets(buckets, SPLIT, 5);
    expect(shifts.map(s => s.service)).toEqual(['alpha', 'beta']);
    expect(shifts[0]!.selfOperation).toBe('z');
    expect(shifts[1]!.selfOperation).toBe('b');
    // Both self and network pick the same operation when it is the maximum in both.
    expect(shifts[0]!.networkOperation).toBeNull();
  });
});

describe('MultiSourceScorer operation evidence', () => {
  const topology: TraceTopology = [{ caller: 'caller', callee: 'callee' }];

  function operationBuckets(
    self: { preSum: number; preCount: number; postSum: number; postCount: number },
    network?: { preSum: number; preCount: number; postSum: number; postCount: number },
  ): TraceOperationBuckets {
    const net = network ?? { preSum: 0, preCount: 0, postSum: 0, postCount: 0 };
    return {
      svc: {
        op: [
          opBucket(T0, self.preSum, self.preCount, net.preSum, net.preCount),
          opBucket(T0 + 60_000, self.postSum, self.postCount, net.postSum, net.postCount),
        ],
      },
    };
  }

  function bucketFor(service: string): TraceOperationBuckets {
    return {
      [service]: {
        op: [
          opBucket(T0, 100, 10),
          opBucket(T0 + 60_000, 1_000, 10),
        ],
      },
    };
  }

  it('exposes the downstream calm and dominance thresholds in describe()', () => {
    expect(new MultiSourceScorer().describe()).toMatchObject({
      traceMetricTopCalmRatio: 2,
      traceMetricTopDominanceRatio: 5,
    });
  });

  it('overrides a confident metric top when a non-downstream trace top dominates its operation ratio', () => {
    const metric = [
      { service: 'callee', score: 10 },
      { service: 'caller', score: 4 },
    ];
    const ops = {
      caller: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 15_854, 10)] },
      callee: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 565, 10)] },
    };
    const out = new MultiSourceScorer().score(
      metric,
      null,
      SPLIT,
      undefined,
      [
        { caller: 'frontend', callee: 'caller' },
        { caller: 'caller', callee: 'callee' },
      ],
      ops,
    );
    expect(out.overridden).toBe(true);
    expect(out.source).toBe('trace');
    expect(out.ranking[0]).toBe('caller');
    expect(out.traceTop).toBe('caller');
    expect(out.reason).toContain('trace override');
    expect(out.reason).toContain('trace top caller dominates metric top callee operation ratio');

    // A trace top that is a downstream callee is not eligible for the dominance relaxation.
    const reverse = new MultiSourceScorer().score(
      metric,
      null,
      SPLIT,
      undefined,
      [
        { caller: 'frontend', callee: 'caller' },
        { caller: 'callee', callee: 'caller' },
      ],
      ops,
    );
    expect(reverse.overridden).toBe(false);
    expect(reverse.source).toBe('metric');

    // In a cyclic topology, dominance still applies when the metric top is not calm.
    const cyclic = new MultiSourceScorer().score(
      metric,
      null,
      SPLIT,
      undefined,
      [
        { caller: 'frontend', callee: 'caller' },
        { caller: 'caller', callee: 'callee' },
        { caller: 'callee', callee: 'caller' },
      ],
      ops,
    );
    expect(cyclic.overridden).toBe(true);
    expect(cyclic.ranking[0]).toBe('caller');

    // Without topology or with a dominating factor below the threshold the metric top stays.
    const noTopology = new MultiSourceScorer().score(metric, null, SPLIT, undefined, undefined, ops);
    expect(noTopology.overridden).toBe(false);
    const strict = new MultiSourceScorer({ traceMetricTopDominanceRatio: 100 })
      .score(metric, null, SPLIT, undefined, [
        { caller: 'frontend', callee: 'caller' },
        { caller: 'caller', callee: 'callee' },
      ], ops);
    expect(strict.overridden).toBe(false);
    expect(strict.reason).toContain('metric ranking is confident');

    // A metric top without its own operation shift cannot be compared by ratio.
    const missingMetricTop = new MultiSourceScorer().score(
      metric,
      null,
      SPLIT,
      undefined,
      [
        { caller: 'frontend', callee: 'caller' },
        { caller: 'caller', callee: 'callee' },
      ],
      { caller: ops.caller },
    );
    expect(missingMetricTop.overridden).toBe(false);
  });

  it('overrides a confident metric top when its trace ratio is calm and a downstream callee spikes', () => {
    const metric = [
      { service: 'caller', score: 10 },
      { service: 'callee', score: 1 },
    ];
    const ops = {
      ...bucketFor('callee'),
      caller: {
        op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 120, 10)],
      },
    };
    const out = new MultiSourceScorer().score(metric, null, SPLIT, undefined, topology, ops);
    expect(out.overridden).toBe(true);
    expect(out.source).toBe('trace');
    expect(out.ranking[0]).toBe('callee');
    expect(out.traceTop).toBe('callee');
    expect(out.traceShifts).toEqual([]);
    expect(out.traceOperationShifts?.length).toBe(2);
    expect(out.traceOperationShifts?.[0]!.service).toBe('callee');
    expect(out.metricTop).toBe('caller');
    expect(out.reason).toContain('trace override');
    expect(out.reason).toContain('downstream');
  });

  it('blocks the calm downstream override when the metric top trace ratio is not calm', () => {
    const metric = [
      { service: 'caller', score: 10 },
      { service: 'callee', score: 1 },
    ];
    const ops = {
      callee: {
        op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 10_000, 10)],
      },
      caller: {
        op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 1_000, 10)],
      },
    };
    const out = new MultiSourceScorer().score(metric, null, SPLIT, undefined, topology, ops);
    expect(out.overridden).toBe(false);
    expect(out.source).toBe('metric');
    expect(out.ranking[0]).toBe('caller');
    expect(out.reason).toContain('metric ranking is confident');
    // Disabling the calm gate by raising the threshold restores the override.
    const relaxed = new MultiSourceScorer({ traceMetricTopCalmRatio: 100 })
      .score(metric, null, SPLIT, undefined, topology, ops);
    expect(relaxed.overridden).toBe(true);
    expect(relaxed.ranking[0]).toBe('callee');
  });

  it('restricts the calm relaxation to operation evidence and directed downstream topology', () => {
    const metric = [
      { service: 'caller', score: 10 },
      { service: 'callee', score: 1 },
    ];
    const ops = {
      ...bucketFor('callee'),
      caller: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 110, 10)] },
    };
    const withoutTopology = new MultiSourceScorer().score(metric, null, SPLIT, undefined, undefined, ops);
    expect(withoutTopology.overridden).toBe(false);
    expect(withoutTopology.source).toBe('metric');

    const reversed: TraceTopology = [{ caller: 'callee', callee: 'caller' }];
    const upstream = new MultiSourceScorer().score(metric, null, SPLIT, undefined, reversed, ops);
    expect(upstream.overridden).toBe(false);
    expect(upstream.source).toBe('metric');

    // Legacy bucket evidence keeps the strict ambiguity gate.
    const legacy: Parameters<MultiSourceScorer['score']>[1] = {
      callee: [[T0, 100, 10], [T0 + 60_000, 1_000, 10]],
      caller: [[T0, 100, 10], [T0 + 60_000, 120, 10]],
    };
    const legacyOut = new MultiSourceScorer().score(metric, legacy, SPLIT, undefined, topology);
    expect(legacyOut.overridden).toBe(false);
    expect(legacyOut.source).toBe('metric');
  });

  it('stays conservative when a cyclic topology makes the downstream direction ambiguous', () => {
    const metric = [
      { service: 'caller', score: 10 },
      { service: 'callee', score: 1 },
    ];
    const ops = {
      ...bucketFor('callee'),
      caller: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 110, 10)] },
    };
    const cyclic: TraceTopology = [
      { caller: 'caller', callee: 'callee' },
      { caller: 'callee', callee: 'caller' },
    ];
    const out = new MultiSourceScorer().score(metric, null, SPLIT, undefined, cyclic, ops);
    expect(out.overridden).toBe(false);
    expect(out.reason).toContain('metric ranking is confident');
  });

  it('prefers operation evidence over legacy buckets and falls back when operations are empty', () => {
    const metric = [
      { service: 'victim', score: 6 },
      { service: 'callee', score: 5.5 },
    ];
    const legacy = {
      callee: [[T0, 100, 10], [T0 + 60_000, 500, 10]],
      victim: [[T0, 100, 10], [T0 + 60_000, 120, 10]],
    };
    const ops = bucketFor('callee');
    const preferred = new MultiSourceScorer().score(metric, legacy, SPLIT, undefined, undefined, ops);
    expect(preferred.source).toBe('trace');
    expect(preferred.traceTop).toBe('callee');
    expect(preferred.traceShifts.length).toBe(2);
    expect(preferred.traceOperationShifts?.[0]!.service).toBe('callee');

    const emptyOps: TraceOperationBuckets = { sparse: { op: [opBucket(T0, 10, 1)] } };
    const fallback = new MultiSourceScorer().score(metric, legacy, SPLIT, undefined, undefined, emptyOps);
    expect(fallback.source).toBe('trace');
    expect(fallback.traceTop).toBe('callee');
    expect(fallback.traceOperationShifts).toBeUndefined();
  });

  it('keeps the root cascade guard for operation evidence', () => {
    const metric = [
      { service: 'leaf', score: 6 },
      { service: 'other', score: 5.5 },
    ];
    const ops = {
      ...bucketFor('root'),
      leaf: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 110, 10)] },
      other: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 105, 10)] },
    };
    const out = new MultiSourceScorer().score(
      metric,
      null,
      SPLIT,
      undefined,
      [{ caller: 'root', callee: 'leaf' }],
      ops,
    );
    expect(out.overridden).toBe(false);
    expect(out.reason).toContain('entry caller');
  });

  it('uses operation ranking alone when no metric candidates exist', () => {
    const out = new MultiSourceScorer().score([], null, SPLIT, undefined, undefined, bucketFor('svc'));
    expect(out.source).toBe('trace');
    expect(out.overridden).toBe(false);
    expect(out.ranking).toEqual(['svc']);
    expect(out.traceTop).toBe('svc');
    expect(out.traceOperationShifts?.length).toBe(1);
    expect(out.reason).toContain('no metric candidates');
  });

  it('returns no evidence when operations yield no shifts and no other trace data exists', () => {
    const emptyOps: TraceOperationBuckets = { sparse: { op: [opBucket(T0, 10, 1)] } };
    const out = new MultiSourceScorer().score(
      [{ service: 'svc', score: 1 }],
      null,
      SPLIT,
      undefined,
      undefined,
      emptyOps,
    );
    expect(out.source).toBe('metric');
    expect(out.traceTop).toBeNull();
    expect(out.reason).toContain('no trace evidence');
  });

  it('carries operation evidence through the log fusion stage', () => {
    const metric = [
      { service: 'victim', score: 6 },
      { service: 'root', score: 5.5 },
    ];
    const ops = bucketFor('root');
    const logs = [
      { service: 'victim', timestampMs: 100_000, message: 'normal' },
      { service: 'root', timestampMs: 1_000_000, message: 'Starting the service' },
      { service: 'root', timestampMs: 1_000_001, message: 'Starting the service' },
      { service: 'root', timestampMs: 1_000_002, message: 'exception a' },
      { service: 'root', timestampMs: 1_000_003, message: 'exception b' },
      { service: 'root', timestampMs: 1_000_004, message: 'exception c' },
      { service: 'root', timestampMs: 1_000_005, message: 'exception d' },
    ];
    const out = new MultiSourceScorer().score(metric, null, SPLIT, logs, undefined, ops);
    expect(out.logTop).toBe('root');
    expect(out.source).toBe('log');
    expect(out.ranking[0]).toBe('root');
    expect(out.traceOperationShifts?.length).toBe(1);
  });

  it('rejects invalid operation buckets without throwing', () => {
    const out = new MultiSourceScorer().score(
      [
        { service: 'victim', score: 6 },
        { service: 'root', score: 5.5 },
      ],
      null,
      SPLIT,
      undefined,
      undefined,
      { svc: { op: [opBucket(T0, 10, 1)] } },
    );
    expect(out.source).toBe('metric');
    expect(out.traceTop).toBeNull();
  });

  it('does not treat a flat trace ranking as cross-source consensus against logs', () => {
    const metric = [
      { service: 'root', score: 10 },
      { service: 'victim', score: 1 },
    ];
    const weakOps: TraceOperationBuckets = {
      root: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 120, 10)] },
      victim: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 110, 10)] },
    };
    const logs = [
      { service: 'root', timestampMs: 100_000, message: 'normal' },
      { service: 'root', timestampMs: 1_000_000, message: 'normal' },
      { service: 'victim', timestampMs: 100_000, message: 'normal' },
      { service: 'victim', timestampMs: 1_000_000, message: 'Starting the service' },
      { service: 'victim', timestampMs: 1_001_000, message: 'listening on port 8080' },
    ];
    const out = new MultiSourceScorer().score(metric, null, SPLIT, logs, undefined, weakOps);
    expect(out.source).toBe('log');
    expect(out.overridden).toBe(true);
    expect(out.ranking).toEqual(['victim', 'root']);

    // A strong operation shift that independently confirms the metric top
    // still vetoes a diverging log override.
    const strongOps: TraceOperationBuckets = {
      root: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 1_000, 10)] },
      victim: { op: [opBucket(T0, 100, 10), opBucket(T0 + 60_000, 110, 10)] },
    };
    const vetoed = new MultiSourceScorer().score(metric, null, SPLIT, logs, undefined, strongOps);
    expect(vetoed.source).toBe('metric');
    expect(vetoed.overridden).toBe(false);
    expect(vetoed.ranking).toEqual(['root', 'victim']);
    expect(vetoed.reason).toContain('cross-source consensus on root');
  });
});

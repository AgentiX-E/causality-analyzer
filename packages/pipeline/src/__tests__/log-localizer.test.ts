import { describe, it, expect } from 'vitest';
import {
  DEFAULT_LOG_LOCALIZER_CONFIG,
  isErrorLogMessage,
  isRestartLogMessage,
  localizeLogRootCause,
  normalizeLogTemplate,
  type LogEntry,
  type LogLocalizerConfig,
} from '../analyze/log-localizer.js';
import { MultiSourceScorer } from '../analyze/multi-source.js';

const SPLIT = 1_000_000;

function entry(service: string, timestampMs: number, message: string): LogEntry {
  return { service, timestampMs, message };
}

describe('log pattern helpers', () => {
  it('detects error and restart signatures case-insensitively', () => {
    expect(isErrorLogMessage('rpc ERROR: connection refused')).toBe(true);
    expect(isErrorLogMessage('request completed normally')).toBe(false);
    expect(isErrorLogMessage('Posting Customer: {"username":"iWxRpCjbSdR"}')).toBe(false);
    expect(isErrorLogMessage('npm timing npm:load:mkdirpcache Completed in 15ms')).toBe(false);
    expect(isErrorLogMessage('WARN connection reset by peer')).toBe(true);
    expect(isErrorLogMessage('payment request failed')).toBe(true);
    expect(isRestartLogMessage('Starting the email service in dummy mode.')).toBe(true);
    expect(isRestartLogMessage('Started Application in 3.2 seconds')).toBe(true);
    expect(isRestartLogMessage('Refreshing org.springframework.context')).toBe(true);
    expect(isRestartLogMessage('npm ERR! signal SIGTERM')).toBe(true);
    expect(isRestartLogMessage('process received SIGKILL')).toBe(true);
    expect(isRestartLogMessage('container OOMKilled')).toBe(true);
    expect(isRestartLogMessage('regular request log')).toBe(false);
    expect(isErrorLogMessage('npm ERR! path /usr/src/app')).toBe(false);
  });

  it('normalizes UUIDs, hex ids, numbers and whitespace into stable templates', () => {
    const template = normalizeLogTemplate(
      '  failed  userId=123e4567-e89b-12d3-a456-426614174000 trace=deadbeef0123456789 count=42 in 3.5ms  ',
    );
    expect(template).toBe('failed userId=<UUID> trace=<HEX> count=<N> in <N>ms');
  });

  it('collapses JSON payloads, arrays and quoted strings into stable templates', () => {
    const first = normalizeLogTemplate('Order response: {"id":"abc","items":[1,2,3],"nested":{"k":"v"}} status=500');
    const second = normalizeLogTemplate('Order response: {"id":"xyz","items":[4],"nested":{"k":"long"}} status=503');
    expect(first).toBe('Order response: <JSON> status=<N>');
    expect(second).toBe(first);
    expect(normalizeLogTemplate('Order response: <JSON> status=500')).toBe('Order response: <JSON> status=<N>');
    const arrayOnly = normalizeLogTemplate('shard [17, 18, 19] ready');
    expect(arrayOnly).toBe('shard <ARR> ready');
  });

  it('truncates to the requested length and falls back on invalid lengths', () => {
    expect(normalizeLogTemplate('abcdef', 3)).toBe('abc');
    expect(normalizeLogTemplate('abcdef', Number.NaN)).toHaveLength(6);
    expect(normalizeLogTemplate('abcdef', -1)).toHaveLength(6);
  });
});

describe('localizeLogRootCause', () => {
  it('returns an empty result for non-finite split times', () => {
    const result = localizeLogRootCause([entry('a', 0, 'x')], Number.NaN);
    expect(result).toEqual({
      ranking: [],
      top: null,
      scores: {},
      evidence: [],
      cutTimeMs: Number.NaN,
      baselineStartMs: Number.NaN,
    });
  });

  it('ignores malformed entries and returns empty when no valid entries exist', () => {
    const malformed: unknown[] = [
      { service: '', timestampMs: 10, message: 'x' },
      { service: 'a', timestampMs: Number.NaN, message: 'x' },
      { service: 'a', timestampMs: 10, message: 42 },
      { service: 7, timestampMs: 10, message: 'x' },
    ];
    const result = localizeLogRootCause(malformed as LogEntry[], SPLIT);
    expect(result.ranking).toEqual([]);
    expect(result.top).toBeNull();
    expect(result.cutTimeMs).toBe(SPLIT);
    expect(result.baselineStartMs).toBe(SPLIT);
  });

  it('scores novel error templates after the cut and ignores baseline templates', () => {
    const logs: LogEntry[] = [
      entry('a', 100_000, 'request failed with 500'),
      entry('a', 500_000, 'request failed with 500'),
      entry('b', 1_000_001, 'payment error code 99'),
      entry('a', 1_000_002, 'request failed with 500'),
      entry('a', 1_100_000, 'new exception type 7'),
    ];
    const result = localizeLogRootCause(logs, SPLIT, { lookbackMs: 0, minBaselineMs: 0 });
    expect(result.top).toBe('a');
    expect(result.ranking).toEqual(['a', 'b']);
    const a = result.evidence.find(item => item.service === 'a')!;
    expect(a).toMatchObject({
      baselineLines: 2,
      anomalyLines: 2,
      anomalyErrorLines: 2,
      newErrorTemplates: 1,
      newErrorLines: 1,
      restartLines: 0,
    });
    expect(a.score).toBeCloseTo(0.5 * Math.log(2) + 0.25 * Math.log(2), 12);
    const b = result.evidence.find(item => item.service === 'b')!;
    expect(b.newErrorTemplates).toBe(1);
    expect(b.anomalyLines).toBe(1);
  });

  it('applies full, single and zero restart factors', () => {
    const logs: LogEntry[] = [
      entry('full', 100_000, 'normal'),
      entry('full', 1_000_000, 'Starting the service'),
      entry('full', 1_001_000, 'listening on port 8080'),
      entry('single', 100_000, 'normal'),
      entry('single', 1_000_000, 'shutting down'),
      entry('zero', 100_000, 'normal'),
      entry('zero', 1_000_000, 'still working'),
    ];
    const result = localizeLogRootCause(logs, SPLIT, { lookbackMs: 0, minBaselineMs: 0 });
    expect(result.ranking[0]).toBe('full');
    expect(result.scores['full']).toBe(3);
    expect(result.scores['single']).toBe(1.5);
    expect(result.scores['zero']).toBe(0);
  });

  it('clamps the cut to preserve a minimum baseline before the lookback window', () => {
    const first = 100_000;
    const logs: LogEntry[] = [
      entry('a', first, 'normal'),
      entry('a', first + 350_000, 'normal'),
      entry('a', first + 400_000, 'error occurred'),
    ];
    const result = localizeLogRootCause(logs, first + 100_000, {
      lookbackMs: 300_000,
      minBaselineMs: 300_000,
    });
    expect(result.cutTimeMs).toBe(first + 300_000);
    expect(result.top).toBe('a');

    const lookbackResult = localizeLogRootCause(logs, first + 500_000, {
      lookbackMs: 100_000,
      minBaselineMs: 0,
    });
    expect(lookbackResult.cutTimeMs).toBe(first + 400_000);
    expect(lookbackResult.top).toBe('a');
  });

  it('breaks score ties deterministically by service name code-point order', () => {
    const logs: LogEntry[] = [
      entry('zeta', 1_000_000, 'value 1'),
      entry('alpha', 1_000_000, 'value 2'),
    ];
    const result = localizeLogRootCause(logs, SPLIT, { lookbackMs: 0, minBaselineMs: 0 });
    expect(result.scores['zeta']).toBe(0);
    expect(result.scores['alpha']).toBe(0);
    expect(result.ranking).toEqual(['alpha', 'zeta']);
    expect(result.top).toBe('alpha');
  });

  it('uses default config and ignores non-finite overrides', () => {
    const bad: Partial<LogLocalizerConfig> = {
      lookbackMs: Number.NaN,
      minBaselineMs: -1,
      templateWeight: Number.NaN,
      lineWeight: Number.NaN,
      restartWeight: -2,
      minRestartLines: 0,
      templateMaxLength: -5,
    };
    const logs: LogEntry[] = [
      entry('a', 0, 'failed id=123'),
      entry('a', 400_000, 'failed id=456'),
      entry('a', 1_000_000, 'Starting the service'),
      entry('a', 1_001_000, 'Started Application in 4 seconds'),
    ];
    const result = localizeLogRootCause(logs, SPLIT, bad);
    expect(result.top).toBe('a');
    expect(result.scores['a']).toBe(DEFAULT_LOG_LOCALIZER_CONFIG.restartWeight);
  });

  it('keeps valid zero weights and allows every service to score zero', () => {
    const logs: LogEntry[] = [entry('b', 0, 'ok'), entry('a', 1_000_000, 'ok')];
    const result = localizeLogRootCause(logs, SPLIT, {
      lookbackMs: 0,
      minBaselineMs: 0,
      templateWeight: 0,
      lineWeight: 0,
      restartWeight: 0,
    });
    expect(result.ranking).toEqual(['a', 'b']);
    expect(result.top).toBe('a');
  });
});

describe('localizeLogRootCause route latency evidence', () => {
  const topology = [{ caller: 'front-end', callee: 'orders' }];

  function accessLogs(service: string, method: string, path: string, base: number, step: number, count: number, startMs: number): LogEntry[] {
    const logs: LogEntry[] = [];
    for (let i = 0; i < count; i++) {
      logs.push(entry(service, startMs + i, `${method} ${path} 201 ${base + i * step} ms - -`));
    }
    return logs;
  }

  it('attributes anomalous access-log route latency through the call topology', () => {
    const logs = [
      ...accessLogs('front-end', 'POST', '/orders', 100, 5, 6, 1000),
      ...accessLogs('front-end', 'POST', '/orders', 400, 10, 6, 1_000_000),
    ];
    const result = localizeLogRootCause(logs, SPLIT, {
      lookbackMs: 0,
      minBaselineMs: 0,
      routeTopology: topology,
    });
    expect(result.top).toBe('orders');
    const orders = result.evidence.find(item => item.service === 'orders')!;
    expect(orders).toMatchObject({
      baselineLines: 0,
      anomalyLines: 0,
      routeLatencyRoutes: 1,
    });
    expect(orders.routeLatencyScore).toBeCloseTo(2 * Math.log(425 / 112.5), 12);
    expect(orders.score).toBeCloseTo(orders.routeLatencyScore, 12);
  });

  it('maxes across multiple matching routes and matches singular or plural segments', () => {
    const logs = [
      // Singular route segment maps to a plural callee.
      ...accessLogs('front-end', 'GET', '/cart', 100, 0, 5, 1000),
      ...accessLogs('front-end', 'GET', '/cart', 300, 0, 5, 1_000_000),
      ...accessLogs('front-end', 'POST', '/orders?page=2', 100, 0, 5, 1000),
      ...accessLogs('front-end', 'POST', '/orders?page=2', 200, 0, 5, 1_000_000),
      ...accessLogs('front-end', 'GET', '/orders/items', 100, 0, 5, 1000),
      ...accessLogs('front-end', 'GET', '/orders/items', 800, 0, 5, 1_000_000),
    ];
    const result = localizeLogRootCause(logs, SPLIT, {
      lookbackMs: 0,
      minBaselineMs: 0,
      routeTopology: [
        { caller: 'front-end', callee: 'carts' },
        { caller: 'front-end', callee: 'orders' },
      ],
    });
    expect(result.scores['carts']).toBeCloseTo(2 * Math.log(3), 12);
    expect(result.scores['orders']).toBeCloseTo(2 * Math.log(8), 12);
    expect(result.evidence.find(item => item.service === 'orders')!.routeLatencyRoutes).toBe(2);
    expect(result.ranking).toEqual(['orders', 'carts', 'front-end']);
  });

  it('enforces sample, ratio and delta thresholds and skips ambiguous or unmatched routes', () => {
    const sparse = [
      ...accessLogs('front-end', 'POST', '/orders', 100, 0, 4, 1000),
      ...accessLogs('front-end', 'POST', '/orders', 400, 0, 5, 1_000_000),
    ];
    expect(localizeLogRootCause(sparse, SPLIT, { lookbackMs: 0, minBaselineMs: 0, routeTopology: topology }).scores.orders).toBeUndefined();

    const lowRatio = [
      ...accessLogs('front-end', 'POST', '/orders', 100, 0, 5, 1000),
      ...accessLogs('front-end', 'POST', '/orders', 140, 0, 5, 1_000_000),
    ];
    expect(localizeLogRootCause(lowRatio, SPLIT, { lookbackMs: 0, minBaselineMs: 0, routeTopology: topology }).scores.orders).toBeUndefined();
    const highDelta = localizeLogRootCause(lowRatio, SPLIT, {
      lookbackMs: 0,
      minBaselineMs: 0,
      routeTopology: topology,
      routeLatencyMinDeltaMs: 500,
    });
    expect(highDelta.scores.orders).toBeUndefined();

    const unmatched = [
      ...accessLogs('front-end', 'POST', '/catalogue', 100, 0, 5, 1000),
      ...accessLogs('front-end', 'POST', '/catalogue', 400, 0, 5, 1_000_000),
    ];
    expect(localizeLogRootCause(unmatched, SPLIT, { lookbackMs: 0, minBaselineMs: 0, routeTopology: topology }).scores.orders).toBeUndefined();

    const ambiguous = localizeLogRootCause([...unmatched, ...accessLogs('front-end', 'POST', '/', 100, 0, 5, 1000)], SPLIT, {
      lookbackMs: 0,
      minBaselineMs: 0,
      routeTopology: [
        { caller: 'front-end', callee: 'orders' },
        { caller: 'front-end', callee: 'order-service' },
      ],
    });
    expect(ambiguous.scores.orders).toBeUndefined();
    expect(ambiguous.scores['order-service']).toBeUndefined();
  });

  it('ignores malformed topology entries, zero durations, disabled weights and non-finite config', () => {
    const logs = [
      ...accessLogs('front-end', 'POST', '/orders', 100, 0, 5, 1000),
      ...accessLogs('front-end', 'POST', '/orders', 400, 0, 5, 1_000_000),
      entry('front-end', 1_000_100, 'POST /orders 201 0 ms - -'),
      entry('front-end', 1_000_101, 'not an access log line'),
      entry('front-end', 1_000_102, 'GET / 200 120 ms - -'),
    ];
    const malformed = [
      null,
      { caller: 1, callee: 'orders' },
      { caller: 'front-end', callee: 2 },
      { caller: 'front-end', callee: 'orders' },
    ] as unknown as Array<{ caller: string; callee: string }>;
    const fallback = localizeLogRootCause(logs, SPLIT, {
      lookbackMs: 0,
      minBaselineMs: 0,
      routeTopology: malformed,
      routeLatencyWeight: Number.NaN,
      routeLatencyMinRatio: Number.NaN,
      routeLatencyMinDeltaMs: Number.NaN,
      routeLatencyMinSamples: Number.NaN,
    });
    expect(fallback.scores.orders).toBeCloseTo(2 * Math.log(4), 12);

    const disabled = localizeLogRootCause(logs, SPLIT, {
      lookbackMs: 0,
      minBaselineMs: 0,
      routeTopology: topology,
      routeLatencyWeight: 0,
    });
    expect(disabled.scores.orders).toBeUndefined();

    const invalidTopology = localizeLogRootCause(logs, SPLIT, {
      lookbackMs: 0,
      minBaselineMs: 0,
      routeTopology: 'bad' as unknown as Array<{ caller: string; callee: string }>,
    });
    expect(invalidTopology.scores.orders).toBeUndefined();
  });
});

describe('MultiSourceScorer log fusion', () => {
  const metric = [
    { service: 'victim', score: 6 },
    { service: 'root', score: 5.5 },
  ];

  it('overrides metric+trace ranking when log evidence is decisive', () => {
    const logs: LogEntry[] = [
      entry('root', 100_000, 'normal request'),
      entry('root', 1_000_000, 'Starting the service'),
      entry('root', 1_001_000, 'listening on port 8080'),
      entry('victim', 100_000, 'normal request'),
      entry('victim', 1_000_000, 'normal request'),
    ];
    const out = new MultiSourceScorer().score(metric, null, SPLIT, logs);
    expect(out.overridden).toBe(true);
    expect(out.source).toBe('log');
    expect(out.ranking).toEqual(['root', 'victim']);
    expect(out.logTop).toBe('root');
    expect(out.logEvidence?.top).toBe('root');
    expect(out.logMargin).toBe(3);
    expect(out.reason).toContain('replaced victim');
  });

  it('adopts the log ranking and confirms top-1 when it matches the baseline', () => {
    const ordered = [
      { service: 'root', score: 10 },
      { service: 'victim', score: 1 },
      { service: 'other', score: 0.5 },
    ];
    const logs: LogEntry[] = [
      entry('root', 100_000, 'normal'),
      entry('root', 1_000_000, 'new exception A'),
      entry('root', 1_000_001, 'new failure C'),
      entry('victim', 100_000, 'normal'),
      entry('other', 1_000_000, 'new exception B'),
    ];
    const out = new MultiSourceScorer({ logMinScore: 0.1, logMinMargin: 0.1 }).score(ordered, null, SPLIT, logs);
    expect(out.overridden).toBe(false);
    expect(out.source).toBe('log');
    expect(out.reason).toContain('confirmed');
    expect(out.logTop).toBe('root');
  });

  it('vetoes a decisive log override when metric and trace agree on the top-1', () => {
    const ordered = [
      { service: 'a', score: 10 },
      { service: 'b', score: 1 },
    ];
    const buckets = {
      a: [[60_000, 100, 10] as [number, number, number], [960_000, 500, 10] as [number, number, number]],
      b: [[60_000, 100, 10] as [number, number, number], [960_000, 120, 10] as [number, number, number]],
    };
    const logs: LogEntry[] = [
      entry('b', 100_000, 'normal'),
      entry('b', 1_000_000, 'Starting the service'),
      entry('b', 1_001_000, 'listening on port 8080'),
      entry('a', 100_000, 'normal'),
      entry('a', 1_000_000, 'normal'),
    ];
    const scorer = new MultiSourceScorer();
    const out = scorer.score(ordered, buckets, SPLIT, logs);
    expect(out.overridden).toBe(false);
    expect(out.source).toBe('metric');
    expect(out.ranking).toEqual(['a', 'b']);
    expect(out.logTop).toBe('b');
    expect(out.reason).toContain('vetoed: cross-source consensus on a');

    const forced = new MultiSourceScorer({ logConsensusVeto: false }).score(ordered, buckets, SPLIT, logs);
    expect(forced.overridden).toBe(true);
    expect(forced.source).toBe('log');
    expect(forced.ranking).toEqual(['b', 'a']);
  });

  it('preserves the baseline when log evidence is below the gate', () => {
    const logs: LogEntry[] = [
      entry('root', 100_000, 'normal'),
      entry('root', 1_000_000, 'new exception'),
      entry('victim', 100_000, 'normal'),
      entry('victim', 1_000_000, 'new exception'),
    ];
    const out = new MultiSourceScorer().score(metric, null, SPLIT, logs);
    expect(out.overridden).toBe(false);
    expect(out.source).toBe('metric');
    expect(out.ranking).toEqual(['victim', 'root']);
    expect(out.logTop).toBe('root');
    expect(out.logMargin).toBe(0);
    expect(out.reason).toContain('log evidence below gate');
  });

  it('rejects a decisive log top when its score is below logMinScore', () => {
    const logs: LogEntry[] = [
      entry('root', 100_000, 'normal'),
      entry('root', 1_000_000, 'normal'),
      entry('victim', 1_000_000, 'normal'),
    ];
    const out = new MultiSourceScorer({ logMinScore: 0.5 }).score(metric, null, SPLIT, logs);
    expect(out.overridden).toBe(false);
    expect(out.source).toBe('metric');
    expect(out.reason).toContain('below gate');
  });

  it('handles empty logs without altering the metric+trace decision', () => {
    const out = new MultiSourceScorer().score(metric, null, SPLIT, []);
    expect(out.logTop).toBeNull();
    expect(out.logMargin).toBe(0);
    expect(out.logEvidence?.ranking).toEqual([]);
    expect(out.ranking).toEqual(['victim', 'root']);
    expect(out.source).toBe('metric');
  });

  it('overrides an empty baseline when logs provide the only evidence', () => {
    const logs: LogEntry[] = [
      entry('root', 100_000, 'normal'),
      entry('root', 1_000_000, 'Starting the service'),
      entry('root', 1_001_000, 'listening on port 8080'),
    ];
    const out = new MultiSourceScorer().score([], null, SPLIT, logs);
    expect(out.overridden).toBe(true);
    expect(out.source).toBe('log');
    expect(out.ranking).toEqual(['root']);
    expect(out.reason).toContain('empty top-1');
  });

  it('prefers a service whose novel error signature repeats more often', () => {
    const logs: LogEntry[] = [
      entry('burst', 100_000, 'normal'),
      entry('burst', 1_000_000, 'new timeout signature 1'),
      entry('burst', 1_001_000, 'new timeout signature 2'),
      entry('burst', 1_002_000, 'new timeout signature 3'),
      entry('quiet', 100_000, 'normal'),
      entry('quiet', 1_000_000, 'new failure A'),
    ];
    const result = localizeLogRootCause(logs, SPLIT, { lookbackMs: 0, minBaselineMs: 0 });
    expect(result.top).toBe('burst');
    const burst = result.evidence.find(item => item.service === 'burst')!;
    const quiet = result.evidence.find(item => item.service === 'quiet')!;
    expect(burst.newErrorTemplates).toBe(1);
    expect(burst.newErrorLines).toBe(3);
    expect(quiet.newErrorTemplates).toBe(1);
    expect(quiet.newErrorLines).toBe(1);
    expect(burst.score).toBeGreaterThan(quiet.score);
    expect(burst.score - quiet.score).toBeCloseTo(0.25 * (Math.log(4) - Math.log(2)), 12);
  });

  it('requires restart evidence or downstream topology for log overrides', () => {
    const logs: LogEntry[] = [
      entry('root', 100_000, 'normal'),
      entry('root', 1_000_000, 'new timeout 1'),
      entry('root', 1_001_000, 'new timeout 2'),
      entry('root', 1_002_000, 'new timeout 3'),
      entry('victim', 100_000, 'normal'),
      entry('victim', 1_000_000, 'normal'),
    ];
    const scorer = new MultiSourceScorer({ logMinScore: 0.1, logMinMargin: 0.1 });
    const blocked = scorer.score(metric, null, SPLIT, logs);
    expect(blocked.overridden).toBe(false);
    expect(blocked.source).toBe('metric');
    expect(blocked.ranking).toEqual(['victim', 'root']);
    expect(blocked.reason).toContain('restart signature or downstream trace topology required');

    const downstream = scorer.score(metric, null, SPLIT, logs, [{ caller: 'victim', callee: 'root' }]);
    expect(downstream.overridden).toBe(true);
    expect(downstream.source).toBe('log');
    expect(downstream.logTopologyRelation).toBe('downstream');

    const relaxed = new MultiSourceScorer({
      logMinScore: 0.1,
      logMinMargin: 0.1,
      logRequireRestartForOverride: false,
    }).score(metric, null, SPLIT, logs);
    expect(relaxed.overridden).toBe(true);
    expect(relaxed.source).toBe('log');
  });

  it('uses route latency only to resolve ambiguous metric rankings', () => {
    const routeLogs: LogEntry[] = [];
    for (let i = 0; i < 6; i++) {
      routeLogs.push(entry('front-end', 1000 + i, `POST /orders 201 ${100 + i} ms - -`));
      routeLogs.push(entry('front-end', 1_000_000 + i, `POST /orders 201 ${400 + i} ms - -`));
    }
    const ambiguous = [
      { service: 'victim', score: 6 },
      { service: 'orders', score: 5.5 },
    ];
    const topology = [{ caller: 'front-end', callee: 'orders' }];
    const relaxed = new MultiSourceScorer({ logRouteLatencyWeight: 2 });
    const confirmed = relaxed.score(ambiguous, null, SPLIT, routeLogs, topology);
    expect(confirmed.overridden).toBe(true);
    expect(confirmed.source).toBe('log');
    expect(confirmed.logTop).toBe('orders');
    expect(confirmed.reason).toContain('route-latency evidence resolved ambiguous metric margin');

    const viaRouteArg = relaxed.score(ambiguous, null, SPLIT, routeLogs, null, null, topology);
    expect(viaRouteArg.overridden).toBe(true);
    expect(viaRouteArg.logTop).toBe('orders');

    const upstreamTopology = [
      ...topology,
      { caller: 'orders', callee: 'victim' },
    ];
    const upstream = relaxed.score(ambiguous, null, SPLIT, routeLogs, upstreamTopology);
    expect(upstream.overridden).toBe(true);
    expect(upstream.logTopologyRelation).toBeNull();
    expect(upstream.reason).toContain('route-latency evidence resolved ambiguous metric margin');

    const confident = [
      { service: 'victim', score: 10 },
      { service: 'orders', score: 1 },
    ];
    const blocked = relaxed.score(confident, null, SPLIT, routeLogs, topology);
    expect(blocked.overridden).toBe(false);
    expect(blocked.source).toBe('metric');
    expect(blocked.reason).toContain('restart signature or downstream trace topology required');

    const blockedUpstream = relaxed.score(confident, null, SPLIT, routeLogs, upstreamTopology);
    expect(blockedUpstream.overridden).toBe(false);
    expect(blockedUpstream.reason).toContain('upstream cascade symptom');

    const withErrorLogs = [
      ...routeLogs,
      entry('orders', 1_000_100, 'new payment failure code 42'),
    ];
    const errorBlocked = relaxed.score(ambiguous, null, SPLIT, withErrorLogs, topology);
    expect(errorBlocked.overridden).toBe(false);
    expect(errorBlocked.reason).toContain('restart signature or downstream trace topology required');

    const withRestartLogs = [
      ...routeLogs,
      entry('orders', 1_000_200, 'Starting the service'),
    ];
    const restartBlocked = relaxed.score(ambiguous, null, SPLIT, withRestartLogs, upstreamTopology);
    expect(restartBlocked.overridden).toBe(false);
    expect(restartBlocked.reason).toContain('upstream cascade symptom');
  });

  it('exposes log fusion configuration defaults', () => {
    expect(new MultiSourceScorer().describe()).toMatchObject({
      logLookbackMs: 300_000,
      logMinBaselineMs: 300_000,
      logTemplateWeight: 0.5,
      logLineWeight: 0.25,
      logRestartWeight: 3,
      logMinRestartLines: 2,
      logMinScore: 1.5,
      logMinMargin: 0.5,
      logConsensusVeto: true,
      logRequireRestartForOverride: true,
      logRouteLatencyWeight: 2,
      logRouteLatencyMinRatio: 1.5,
      logRouteLatencyMinDeltaMs: 100,
      logRouteLatencyMinSamples: 5,
    });
  });
});

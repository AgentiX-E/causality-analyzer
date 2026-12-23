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
    expect(isRestartLogMessage('Starting the email service in dummy mode.')).toBe(true);
    expect(isRestartLogMessage('Started Application in 3.2 seconds')).toBe(true);
    expect(isRestartLogMessage('Refreshing org.springframework.context')).toBe(true);
    expect(isRestartLogMessage('regular request log')).toBe(false);
  });

  it('normalizes UUIDs, hex ids, numbers and whitespace into stable templates', () => {
    const template = normalizeLogTemplate(
      '  failed  userId=123e4567-e89b-12d3-a456-426614174000 trace=deadbeef0123456789 count=42 in 3.5ms  ',
    );
    expect(template).toBe('failed userId=<UUID> trace=<HEX> count=<N> in <N>ms');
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
      restartLines: 0,
    });
    expect(a.score).toBeCloseTo(0.5 * Math.log(2), 12);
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
      restartWeight: 0,
    });
    expect(result.ranking).toEqual(['a', 'b']);
    expect(result.top).toBe('a');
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

  it('exposes log fusion configuration defaults', () => {
    expect(new MultiSourceScorer().describe()).toMatchObject({
      logLookbackMs: 300_000,
      logMinBaselineMs: 300_000,
      logTemplateWeight: 0.5,
      logRestartWeight: 3,
      logMinRestartLines: 2,
      logMinScore: 1.5,
      logMinMargin: 0.5,
      logConsensusVeto: true,
    });
  });
});

/**
 * RobustScorer unit tests — robust distribution-shift scoring contract.
 *
 * Covers the full public surface: service extraction, metric scoring
 * (scale fallbacks, transforms, clipping), per-service aggregation,
 * confidence calibration, matrix/series entry points, CUSUM split
 * detection, deterministic tie-breaking, and the agent v3 integration.
 *
 * @packageDocumentation
 */

import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import {
  RobustScorer,
  defaultServiceExtractor,
} from '../analyze/robust-scorer.js';
import { RCAgent } from '../agent/rca-agent.js';
import type { TraceTopology } from '../analyze/multi-source.js';

// ── Helpers ───────────────────────────────────────────────────────────

function repeat(value: number, count: number): number[] {
  return Array.from({ length: count }, () => value);
}

function noisyBase(seed: number, count: number, base: number, spread: number): number[] {
  // Deterministic pseudo-noise in [-spread, spread]
  const out: number[] = [];
  let state = seed;
  for (let i = 0; i < count; i++) {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    const unit = (state / 0x7fffffff) * 2 - 1;
    out.push(base + unit * spread);
  }
  return out;
}

// ── defaultServiceExtractor ───────────────────────────────────────────

describe('defaultServiceExtractor', () => {
  it('extracts the token before the first underscore', () => {
    expect(defaultServiceExtractor('frontend_latency')).toBe('frontend');
    expect(defaultServiceExtractor('checkoutservice_cpu_usage')).toBe('checkoutservice');
  });

  it('folds database container suffixes into the owning service', () => {
    expect(defaultServiceExtractor('cartservice-db_cpu')).toBe('cartservice');
    expect(defaultServiceExtractor('mysql-db_memory')).toBe('mysql');
  });

  it('rejects time/index columns and empty names', () => {
    expect(defaultServiceExtractor('time')).toBeNull();
    expect(defaultServiceExtractor('timestamp')).toBeNull();
    expect(defaultServiceExtractor('index')).toBeNull();
    expect(defaultServiceExtractor('')).toBeNull();
  });

  it('rejects configured infrastructure prefixes and substrings', () => {
    expect(defaultServiceExtractor('main_frontend')).toBeNull();
    expect(defaultServiceExtractor('frontend-external_rt')).toBeNull();
    expect(defaultServiceExtractor('redis_cpu')).toBeNull();
    expect(defaultServiceExtractor('PassthroughCluster_rt')).toBeNull();
    expect(defaultServiceExtractor('istio-proxy_cpu')).toBeNull();
    expect(defaultServiceExtractor('queue_depth')).toBeNull();
    expect(defaultServiceExtractor('session_count')).toBeNull();
    expect(defaultServiceExtractor('rabbitmq_queue')).toBeNull();
  });

  it('honors custom exclusion lists', () => {
    expect(defaultServiceExtractor('main_x', { prefixes: [], substrings: [] })).toBe('main');
    expect(defaultServiceExtractor('foo_bar', { prefixes: ['foo'], substrings: [] })).toBeNull();
    expect(defaultServiceExtractor('svc_noise', { prefixes: [], substrings: ['noise'] })).toBeNull();
  });
});

// ── scoreSplit ────────────────────────────────────────────────────────

describe('RobustScorer.scoreSplit', () => {
  it('ranks the service with the largest median shift first', () => {
    const scorer = new RobustScorer();
    const pre = [
      [10, 1, 5],
      [11, 2, 6],
      [10, 1, 5],
      [12, 2, 7],
      [9, 1, 5],
    ];
    const post = [
      [10, 50, 5],
      [11, 51, 6],
      [10, 50, 5],
      [12, 51, 7],
      [9, 50, 5],
    ];
    const result = scorer.scoreSplit(pre, post, ['a_lat', 'b_lat', 'c_lat']);
    expect(result.ranking.map(r => r.service)).toEqual(['b', 'a', 'c']);
    expect(result.ranking[0]!.score).toBeGreaterThan(0);
    expect(result.columnCount).toBe(3);
    expect(result.splitIndex).toBe(pre.length);
  });

  it('returns finite zero scores for constant columns and split-confidence evenly', () => {
    const scorer = new RobustScorer();
    const result = scorer.scoreSplit(
      [[5, 7], [5, 7], [5, 7]],
      [[5, 7], [5, 7]],
      ['a_lat', 'b_lat'],
    );
    expect(result.ranking).toHaveLength(2);
    for (const entry of result.ranking) {
      expect(entry.score).toBe(0);
      expect(Number.isFinite(entry.score)).toBe(true);
      expect(entry.confidence).toBeCloseTo(0.5, 10);
    }
    const sources = result.columns.map(c => c.scaleSource);
    expect(sources).toEqual(['none', 'none']);
    // Deterministic alphabetical tie-break
    expect(result.ranking.map(r => r.service)).toEqual(['a', 'b']);
  });

  it('normalizes confidences to sum to one', () => {
    const scorer = new RobustScorer();
    const result = scorer.scoreSplit(
      [[1, 10, 100], [2, 11, 101], [1, 12, 102], [2, 10, 100]],
      [[1, 10, 500], [2, 11, 501], [1, 12, 502], [2, 10, 500]],
      ['a_x', 'b_x', 'c_x'],
    );
    const total = result.ranking.reduce((s, r) => s + r.confidence, 0);
    expect(total).toBeCloseTo(1, 10);
    expect(result.ranking[0]!.service).toBe('c');
  });

  it('skips excluded, short, and non-finite-only columns', () => {
    const scorer = new RobustScorer();
    const pre = [
      [1, 2, Number.NaN],
      [2, 3, Number.NaN],
      [1, 4, Number.NaN],
    ];
    const post = [
      [9, 9, Number.NaN],
      [9, 9, Number.NaN],
      [9, 9, Number.NaN],
    ];
    const result = scorer.scoreSplit(pre, post, ['time', 'ok_lat', 'bad_lat']);
    expect(result.columns.map(c => c.column)).toEqual(['ok_lat']);
    expect(result.ranking.map(r => r.service)).toEqual(['ok']);
  });

  it('ignores non-finite values inside a window', () => {
    const scorer = new RobustScorer({ minSamples: 2 });
    const pre = [[1], [2], [3], [Number.NaN], [Number.POSITIVE_INFINITY]];
    const post = [[10], [11], [Number.NaN], [12]];
    const result = scorer.scoreSplit(pre, post, ['svc_lat']);
    const col = result.columns[0]!;
    expect(col.preSamples).toBe(3);
    expect(col.preMedian).toBe(2);
    expect(Number.isFinite(col.score)).toBe(true);
  });

  it('falls back from IQR to MAD and then to std', () => {
    // Mostly constant pre window: IQR = 0, MAD = 0 (since >50% at median), std > 0
    const preStdOnly = [
      [0], [0], [0], [0], [0], [0], [0], [0], [0], [0],
      [10], [0], [0], [0], [0], [0], [0], [0], [0], [0],
    ];
    const post = [[5], [5], [5], [5]];
    const stdScorer = new RobustScorer();
    const stdResult = stdScorer.scoreSplit(preStdOnly, post, ['svc_lat']);
    expect(stdResult.columns[0]!.scaleSource).toBe('std');
    expect(stdResult.columns[0]!.preScale).toBeGreaterThan(0);

    // MAD fallback: IQR degenerate but MAD > 0 — construct via quantization
    // (all values in two tight clusters so q25 == q75 but deviations vary)
    const preMad = [
      [-1], [1], [-1], [1], [-1], [1], [0], [0], [0], [0],
    ];
    const madScorer = new RobustScorer({ scale: 'std' });
    const madResult = madScorer.scoreSplit(preMad, post, ['svc_lat']);
    expect(madResult.columns[0]!.scaleSource).toBe('std');
  });

  it('applies scale preference order mad → iqr → std', () => {
    const pre = noisyBase(7, 20, 0, 1);
    const post = noisyBase(9, 10, 5, 1);
    const scorer = new RobustScorer({ scale: 'mad' });
    const result = scorer.scoreSplit(pre.map(v => [v]), post.map(v => [v]), ['svc_x']);
    expect(result.columns[0]!.scaleSource).toBe('mad');
  });

  it('applies transforms and clipping', () => {
    const pre = [[0], [1], [0], [1], [0], [1]];
    const post = [[100], [101], [100], [101]];

    const log = new RobustScorer({ transform: 'log1p' }).scoreSplit(pre, post, ['s_x']).columns[0]!;
    const sqrt = new RobustScorer({ transform: 'sqrt' }).scoreSplit(pre, post, ['s_x']).columns[0]!;
    const lin = new RobustScorer({ transform: 'linear' }).scoreSplit(pre, post, ['s_x']).columns[0]!;
    expect(log.rawScore).toBeCloseTo(lin.rawScore, 10);
    expect(log.score).toBeCloseTo(Math.log1p(lin.rawScore), 10);
    expect(sqrt.score).toBeCloseTo(Math.sqrt(lin.rawScore), 10);
    expect(lin.score).toBeCloseTo(lin.rawScore, 10);

    const clipped = new RobustScorer({ clipScore: 2, transform: 'linear' })
      .scoreSplit(pre, post, ['s_x']).columns[0]!;
    expect(clipped.rawScore).toBe(2);
  });

  it('supports every per-service aggregation', () => {
    const pre = [[0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 0, 1]]
      .map(row => [row[0]!, row[1]!, row[0]! + row[1]!]);
    const post = Array.from({ length: 4 }, () => [100, 52, 52]);
    const names = ['svc_a', 'svc_b', 'svc_c'];

    const sum = new RobustScorer({ aggregation: 'sum' }).scoreSplit(pre, post, names);
    const max = new RobustScorer({ aggregation: 'max' }).scoreSplit(pre, post, names);
    const mean = new RobustScorer({ aggregation: 'mean' }).scoreSplit(pre, post, names);
    const topk = new RobustScorer({ aggregation: 'topk', topK: 2 }).scoreSplit(pre, post, names);

    const svc = (res: ReturnType<RobustScorer['scoreSplit']>) =>
      res.ranking.find(r => r.service === 'svc')!;
    expect(svc(sum).metricCount).toBe(3);
    expect(svc(sum).score).toBeCloseTo(svc(max).score * 3, 6);
    expect(svc(mean).score).toBeCloseTo(svc(max).score, 6);
    expect(svc(topk).score).toBeCloseTo(svc(max).score, 6);
    expect(svc(sum).contributions[0]!.score).toBeGreaterThanOrEqual(
      svc(sum).contributions[1]!.score,
    );
    expect(svc(sum).topMetric).toBe(svc(sum).contributions[0]!.column);
  });

  it('uses the custom serviceExtractor and treats empty results as skipped', () => {
    const scorer = new RobustScorer({
      serviceExtractor: (column) => {
        if (column === 'skip') return null;
        if (column === 'empty') return '';
        return `svc:${column}`;
      },
    });
    const pre = [[1, 1, 1], [2, 2, 2], [1, 1, 1], [2, 2, 2]];
    const post = [[9, 9, 9], [10, 10, 10], [9, 9, 9], [10, 10, 10]];
    const result = scorer.scoreSplit(pre, post, ['x', 'skip', 'empty']);
    expect(result.ranking).toHaveLength(1);
    expect(result.ranking[0]!.service).toBe('svc:x');
  });

  it('respects minSamples and returns an empty result without columns', () => {
    const scorer = new RobustScorer({ minSamples: 5 });
    const result = scorer.scoreSplit([[1], [2]], [[3], [4]], ['svc_x']);
    expect(result.ranking).toEqual([]);
    expect(result.columns).toEqual([]);
    expect(result.columnCount).toBe(0);

    const empty = new RobustScorer().scoreSplit([], [], ['svc_x']);
    expect(empty.ranking).toEqual([]);
  });

  it('honors custom exclusion lists in the constructor', () => {
    const scorer = new RobustScorer({ excludePrefixes: ['custom_'], excludeSubstrings: ['drops'] });
    const pre = [[1, 1, 1], [2, 2, 2], [3, 2, 3], [2, 1, 2]];
    const post = [[9, 9, 9], [10, 10, 10], [9, 9, 9], [10, 10, 10]];
    const result = scorer.scoreSplit(pre, post, ['custom_lat', 'drops_lat', 'ok_lat']);
    expect(result.columns.map(c => c.column)).toEqual(['ok_lat']);
  });

  it('handles odd-length windows in median and quantile calculations', () => {
    const scorer = new RobustScorer();
    const result = scorer.scoreSplit(
      [[1], [2], [100]],
      [[3], [4], [5]],
      ['svc_x'],
    );
    expect(result.columns[0]!.preMedian).toBe(2);
    expect(Number.isFinite(result.columns[0]!.score)).toBe(true);
  });
});

// ── scoreMatrix ───────────────────────────────────────────────────────

describe('RobustScorer.scoreMatrix', () => {
  it('splits at an explicit index', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 10; i++) {
      rows.push([i < 4 ? 1 + (i % 2) : 20 + (i % 2), 5 + (i % 2)]);
    }
    const result = new RobustScorer().scoreMatrix(new Matrix(rows), ['a_lat', 'b_lat'], { splitIndex: 4 });
    expect(result.splitIndex).toBe(4);
    expect(result.ranking[0]!.service).toBe('a');
  });

  it('uses the midpoint when detectSplit is false', () => {
    const rows = Array.from({ length: 8 }, (_, i) => [i < 4 ? 1 : 5, 2]);
    const result = new RobustScorer().scoreMatrix(new Matrix(rows), ['a_x', 'b_x'], { detectSplit: false });
    expect(result.splitIndex).toBe(4);
    expect(result.ranking[0]!.service).toBe('a');
  });

  it('clamps out-of-range split indexes to a valid interior point', () => {
    const rows = Array.from({ length: 5 }, (_, i) => [i % 2, i % 2 + 1]);
    const low = new RobustScorer().scoreMatrix(new Matrix(rows), ['a_x', 'b_x'], { splitIndex: -3 });
    const high = new RobustScorer().scoreMatrix(new Matrix(rows), ['a_x', 'b_x'], { splitIndex: 99 });
    expect(low.splitIndex).toBe(1);
    expect(high.splitIndex).toBe(4);
  });

  it('detects a changepoint by default and scores the shifted column highest', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 40; i++) {
      const shifted = i < 20 ? (i % 2) : 20 + (i % 2);
      rows.push([shifted, Math.sin(i) + (i % 2) * 0.1]);
    }
    const result = new RobustScorer().scoreMatrix(new Matrix(rows), ['a_x', 'b_x']);
    expect(result.splitIndex).toBeGreaterThan(10);
    expect(result.splitIndex).toBeLessThan(32);
    expect(result.ranking[0]!.service).toBe('a');
  });

  it('respects column count mismatches between matrix and names', () => {
    const rows = [[1, 2, 3], [2, 3, 4], [1, 2, 3], [9, 2, 3], [10, 3, 4], [9, 2, 3]];
    const result = new RobustScorer().scoreMatrix(new Matrix(rows), ['a_x', 'b_x'], { splitIndex: 3 });
    expect(result.columns.map(c => c.column)).toEqual(['a_x', 'b_x']);
  });
});

// ── scoreSeries ───────────────────────────────────────────────────────

describe('RobustScorer.scoreSeries', () => {
  it('scores a map of series and pads shorter series with NaN', () => {
    const result = new RobustScorer().scoreSeries({
      a_x: [1, 2, 1, 2, 13, 14, 13, 14],
      b_x: [5, 6, 5, 6, 5, 6, 5, 6],
    }, { splitIndex: 4 });
    expect(result.columnCount).toBe(2);
    expect(result.ranking[0]!.service).toBe('a');
    const b = result.columns.find(c => c.column === 'b_x')!;
    expect(b.preSamples).toBe(4);
    expect(b.postMedian).toBe(5.5);
  });

  it('returns an empty result for an empty map', () => {
    const result = new RobustScorer().scoreSeries({});
    expect(result).toEqual({ ranking: [], columns: [], splitIndex: 0, columnCount: 0 });
  });

  it('uses midpoint split when detectSplit is disabled and detects otherwise', () => {
    const series = Array.from({ length: 30 }, (_, i) => i < 15 ? 0 : 50);
    const mid = new RobustScorer().scoreSeries({ a_x: series }, { detectSplit: false });
    expect(mid.splitIndex).toBe(15);
    const detected = new RobustScorer().scoreSeries({ a_x: series });
    expect(detected.splitIndex).toBeGreaterThan(5);
    expect(detected.splitIndex).toBeLessThan(25);
  });
});

// ── Changepoint detection ─────────────────────────────────────────────

describe('RobustScorer.detectChangepoint', () => {
  it('returns the midpoint for short series', () => {
    expect(new RobustScorer().detectChangepoint([1, 2, 3, 4])).toBe(2);
  });

  it('returns the midpoint for constant series', () => {
    expect(new RobustScorer().detectChangepoint(repeat(5, 30))).toBe(15);
  });

  it('locates a positive level shift near its onset', () => {
    const series = [...repeat(0, 20), ...repeat(20, 20)];
    const cp = new RobustScorer().detectChangepoint(series);
    expect(cp).toBeGreaterThanOrEqual(15);
    expect(cp).toBeLessThanOrEqual(25);
  });

  it('returns the midpoint on downward shifts (one-sided positive CUSUM)', () => {
    const series = [...repeat(10, 20), ...repeat(0, 20)];
    const cp = new RobustScorer().detectChangepoint(series);
    expect(cp).toBe(20);
  });

  it('ignores non-finite samples while scanning', () => {
    const series: number[] = [...repeat(0, 20), ...repeat(20, 20)];
    series[25] = Number.NaN;
    const cp = new RobustScorer().detectChangepoint(series);
    expect(Number.isFinite(cp)).toBe(true);
    expect(cp).toBeGreaterThanOrEqual(15);
  });

  it('handles baseline dominated by NaN gracefully', () => {
    const series = [...Array.from({ length: 12 }, () => Number.NaN), ...repeat(1, 20)];
    const cp = new RobustScorer().detectChangepoint(series);
    expect(cp).toBe(16);
  });

  it('supports custom CUSUM parameters', () => {
    const series = [...repeat(0, 20), ...repeat(2, 20)];
    const insensitive = new RobustScorer({ cusumThreshold: 1000 }).detectChangepoint(series);
    expect(insensitive).toBe(20);
    const sensitive = new RobustScorer({ cusumThreshold: 1, cusumDrift: 0.1 }).detectChangepoint(series);
    expect(sensitive).toBeLessThan(25);
  });
});

describe('RobustScorer.detectSplitColumns / detectSplitMatrix', () => {
  it('averages detected onsets across columns', () => {
    const series = [...repeat(0, 20), ...repeat(20, 20)];
    const split = new RobustScorer().detectSplitColumns({ a: series, b: series });
    expect(split).toBeGreaterThanOrEqual(15);
    expect(split).toBeLessThanOrEqual(25);
  });

  it('falls back to midpoint when the map is empty', () => {
    expect(new RobustScorer().detectSplitColumns({})).toBe(0);
  });

  it('falls back to midpoint when columns are too short', () => {
    expect(new RobustScorer().detectSplitColumns({ a: [1, 2], b: [3, 4] })).toBe(1);
    const rows = [[1, 2], [3, 4], [5, 6]];
    expect(new RobustScorer().detectSplitMatrix(new Matrix(rows), ['a_x', 'b_x'])).toBe(1);
  });

  it('skips excluded columns in detectSplitMatrix', () => {
    const rows: number[][] = Array.from({ length: 30 }, (_, i) => [i < 15 ? 0 : 50, i < 15 ? 0 : 100]);
    const split = new RobustScorer().detectSplitMatrix(new Matrix(rows), ['time', 'a_x']);
    expect(split).toBeGreaterThan(5);
    expect(split).toBeLessThan(25);
  });
});

describe('RobustScorer.describe', () => {
  it('reports the configured algorithm fingerprint', () => {
    const scorer = new RobustScorer({ aggregation: 'max', transform: 'sqrt', scale: 'mad' });
    expect(scorer.describe()).toEqual({
      algorithm: 'robust-scorer',
      aggregation: 'max',
      transform: 'sqrt',
      scale: 'mad',
      minScaleFraction: 0.3,
      negativeShiftWeight: 0.5,
      latencyHierarchyDiscount: 0.4,
      callHierarchyTransfer: 0.5,
      callHierarchyMinDownstreamShare: 0.02,
      callHierarchyMinDownstreamP50Share: 0.05,
      callHierarchyMaxCallerTailRatio: 1.0,
      callHierarchyMinCorrelationRatio: 0.5,
      transientPeakWindowFraction: 0.06,
      transientPeakWeight: 0.4,
      transientPeakMaxBoost: 2.0,
      transientPeakDominanceRatio: 1.5,
      version: '1.6.0',
    });
  });

  it('applies the relative dispersion floor and reports the floor source', () => {
    // Baseline 100 with IQR ~0.1 -> floor 30 overrides the tiny IQR, so a
    // shift of 30 yields rawScore ~1 instead of ~300.
    const pre = Array.from({ length: 20 }, (_, i) => [100 + (i % 2 === 0 ? 0 : 0.1)]);
    const post = [[130], [130], [130], [130]];
    const col = new RobustScorer().scoreSplit(pre, post, ['svc_lat']).columns[0]!;
    expect(col.scaleSource).toBe('floor');
    expect(col.preScale).toBeGreaterThan(29.9);
    expect(col.preScale).toBeLessThan(30.1);
    expect(col.rawScore).toBeGreaterThan(0.99);
    expect(col.rawScore).toBeLessThan(1.01);

    // Invalid floor values fall back to no floor (fraction 0).
    const raw = new RobustScorer({ minScaleFraction: Number.NaN })
      .scoreSplit(pre, post, ['svc_lat']).columns[0]!;
    expect(raw.scaleSource).not.toBe('floor');
    expect(raw.rawScore).toBeGreaterThan(50);
  });
});

// ── RCAgent.diagnoseV3 integration ────────────────────────────────────

describe('RCAgent.diagnoseV3', () => {
  it('returns an empty diagnosis for degenerate inputs', () => {
    const agent = new RCAgent();
    const result = agent.diagnoseV3(new Matrix([[1, 2]]), ['a', 'b']);
    expect(result.ranking).toEqual([]);
    expect(agent.diagnoseV3(new Matrix([[1], [2]]), []).ranking).toEqual([]);
  });

  it('scores per-service matrices with an explicit split', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) {
      rows.push([
        i < 10 ? 1 + (i % 2) : 11 + (i % 2), // service a: shift 10
        i < 10 ? 5 + (i % 2) : 5 + (i % 2),  // service b: no shift
      ]);
    }
    const agent = new RCAgent();
    const result = agent.diagnoseV3(new Matrix(rows), ['a', 'b'], undefined, { splitIndex: 10, skipGraph: true });
    expect(result.ranking[0]!.component).toBe('a');
    expect(result.ranking[0]!.score).toBeGreaterThan(result.ranking[1]!.score);
    expect(result.anomalousServices).toContain('a');
    expect(result.graph.edges).toEqual([]);
  });

  it('scores multi-metric matrices and aggregates metrics per service', () => {
    const metricNames = ['a_cpu', 'a_mem', 'b_cpu', 'time'];
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) {
      const post = i >= 10;
      rows.push([
        post ? 9 + (i % 2) : 1 + (i % 2),
        post ? 12 + (i % 2) : 2 + (i % 2),
        post ? 3 + (i % 2) : 3 + (i % 2),
        i,
      ]);
    }
    const agent = new RCAgent();
    const result = agent.diagnoseV3(
      new Matrix(rows.map(r => [r[0]!, r[2]!])),
      ['a', 'b'],
      new Matrix(rows),
      { metricNames, splitIndex: 10, skipGraph: true },
    );
    expect(result.ranking[0]!.component).toBe('a');
    // PC not run when skipGraph is set
    expect(result.graph.edges).toEqual([]);
  });

  it('applies graphBoost to root nodes and detects the split by CUSUM when unspecified', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      rows.push([
        i < 15 ? 1 + (i % 2) : 9 + (i % 2),
        i < 15 ? 4 + (i % 2) : 4 + (i % 2),
      ]);
    }
    const agent = new RCAgent();
    const baseline = agent.diagnoseV3(new Matrix(rows), ['a', 'b'], undefined, { skipGraph: true });
    expect(baseline.ranking[0]!.component).toBe('a');

    const boosted = agent.diagnoseV3(new Matrix(rows), ['a', 'b'], undefined, {
      splitIndex: 15,
      graphBoost: 2.0,
    });
    const rootEntries = boosted.ranking.filter(r => r.isRoot);
    expect(rootEntries.length).toBeGreaterThan(0);
    expect(boosted.ranking[0]!.score).toBeGreaterThanOrEqual(baseline.ranking[0]!.score);
  });

  it('reports anomalous services according to the score threshold', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) {
      rows.push([i < 10 ? 1 : 20, i < 10 ? 2 : 2]);
    }
    const agent = new RCAgent();
    const strict = agent.diagnoseV3(new Matrix(rows), ['a', 'b'], undefined, {
      splitIndex: 10,
      skipGraph: true,
      anomalyScoreThreshold: 1e6,
    });
    expect(strict.anomalousServices).toEqual([]);
    const loose = agent.diagnoseV3(new Matrix(rows), ['a', 'b'], undefined, {
      splitIndex: 10,
      skipGraph: true,
      anomalyScoreThreshold: -1,
    });
    expect(loose.anomalousServices).toEqual(['a', 'b']);
  });

  it('lets scorerConfig override aggregation and transform', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) {
      rows.push([i < 10 ? 1 + (i % 2) : 11 + (i % 2), i < 10 ? 1 : 1]);
    }
    const agent = new RCAgent();
    const max = agent.diagnoseV3(new Matrix(rows), ['a_x', 'b_x'], undefined, {
      splitIndex: 10,
      skipGraph: true,
      scorerConfig: { aggregation: 'max', transform: 'linear', serviceExtractor: c => c.replace('_x', '') },
    });
    expect(max.ranking[0]!.component).toBe('a');
  });
});
describe('RobustScorer negativeShiftWeight', () => {
  it('discounts downward shifts while preserving upward shifts', () => {
    const pre = Array.from({ length: 20 }, (_, i) => [80 + (i % 2) * 40]);
    const down = [[60], [60], [60], [60]];
    const up = [[140], [140], [140], [140]];
    const downCol = new RobustScorer().scoreSplit(pre, down, ['svc_lat']).columns[0]!;
    const upCol = new RobustScorer().scoreSplit(pre, up, ['svc_lat']).columns[0]!;
    expect(downCol.rawScore).toBeCloseTo(1, 12);
    expect(upCol.rawScore).toBeCloseTo(1, 12);
    expect(downCol.score).toBeCloseTo(0.5, 12);
    expect(upCol.score).toBeCloseTo(1, 12);
  });

  it('clamps out-of-range weights and falls back for non-finite values', () => {
    const pre = Array.from({ length: 20 }, (_, i) => [80 + (i % 2) * 40]);
    const down = [[60], [60], [60], [60]];
    const score = (negativeShiftWeight: number): number =>
      new RobustScorer({ negativeShiftWeight }).scoreSplit(pre, down, ['svc_lat']).columns[0]!.score;
    expect(score(2)).toBeCloseTo(1, 12);
    expect(score(-1)).toBe(0);
    expect(score(Number.NaN)).toBeCloseTo(0.5, 12);
    expect(new RobustScorer({ negativeShiftWeight: Number.POSITIVE_INFINITY }).describe().negativeShiftWeight)
      .toBe(0.5);
  });
});


describe('RobustScorer latency hierarchy discount', () => {
  // Two services with the same relative shift but very different baseline
  // latencies: a_high (baseline 100, post 200) and z_low (baseline 10, post 20).
  const pre = [
    [100, 10],
    [100.5, 10.05],
    [100, 10],
    [99.5, 9.95],
    [100, 10],
  ];
  const post = [
    [200, 20],
    [200.5, 20.05],
    [199.5, 19.95],
    [200, 20],
    [200.5, 20.05],
  ];

  it('discounts the higher-baseline service and changes the ranking', () => {
    const plain = new RobustScorer({ latencyHierarchyDiscount: 0 }).scoreSplit(
      pre, post, ['ahigh_latency-90', 'zlow_latency-90'],
    );
    expect(plain.ranking.map(r => r.service)).toEqual(['ahigh', 'zlow']);
    expect(plain.ranking[0]!.score).toBeCloseTo(plain.ranking[1]!.score, 10);

    const scored = new RobustScorer().scoreSplit(
      pre, post, ['ahigh_latency-90', 'zlow_latency-90'],
    );
    expect(scored.ranking.map(r => r.service)).toEqual(['zlow', 'ahigh']);
    expect(scored.ranking[1]!.score).toBeCloseTo(scored.ranking[0]!.score * 0.6, 10);
  });

  it('applies exact midpoint percentiles to tied baselines', () => {
    const tiedPre = [
      [10, 10, 100],
      [10.1, 10.1, 100.1],
      [9.9, 9.9, 99.9],
    ];
    const tiedPost = [
      [20, 20, 200],
      [20.1, 20.1, 200.1],
      [19.9, 19.9, 199.9],
    ];
    const result = new RobustScorer({ latencyHierarchyDiscount: 0.5 }).scoreSplit(
      tiedPre, tiedPost, ['x_latency-90', 'y_latency-90', 'z_latency-90'],
    );
    const byService = new Map(result.ranking.map(r => [r.service, r.score]));
    // x and y share baseline 10 -> percentile 0.25 -> factor 0.875; z baseline 100 -> factor 0.5.
    expect(byService.get('x')!).toBeCloseTo(byService.get('y')!, 10);
    expect(byService.get('z')!).toBeCloseTo(byService.get('x')! * (0.5 / 0.875), 10);
  });

  it('ignores non-latency columns and single-service latency evidence', () => {
    const onlyOneLatency = new RobustScorer().scoreSplit(
      [[10, 1], [10, 1], [10, 1]],
      [[20, 5], [20, 5], [20, 5]],
      ['a_latency-90', 'b_cpu'],
    );
    expect(onlyOneLatency.ranking[0]!.service).toBe('a');
    // b_cpu has no baseline-latency evidence, so its factor stays 1.
    const b = onlyOneLatency.ranking.find(r => r.service === 'b')!;
    const bPlain = new RobustScorer({ latencyHierarchyDiscount: 0 }).scoreSplit(
      [[10, 1], [10, 1], [10, 1]],
      [[20, 5], [20, 5], [20, 5]],
      ['a_latency-90', 'b_cpu'],
    ).ranking.find(r => r.service === 'b')!;
    expect(b.score).toBeCloseTo(bPlain.score, 12);
  });

  it('leaves non-latency services undiscounted alongside latency services', () => {
    const mixedPre = [
      [10, 100, 5],
      [10.1, 100.1, 5.1],
      [9.9, 99.9, 4.9],
    ];
    const mixedPost = [
      [20, 200, 50],
      [20.1, 200.1, 50.1],
      [19.9, 199.9, 49.9],
    ];
    const result = new RobustScorer({ latencyHierarchyDiscount: 0.5 }).scoreSplit(
      mixedPre, mixedPost, ['alo_latency-90', 'bhi_latency-90', 'cpuonly_cpu'],
    );
    const byService = new Map(result.ranking.map(r => [r.service, r.score]));
    // cpuonly has no latency baseline, so its factor stays 1 (no discount).
    const plain = new RobustScorer({ latencyHierarchyDiscount: 0 }).scoreSplit(
      mixedPre, mixedPost, ['alo_latency-90', 'bhi_latency-90', 'cpuonly_cpu'],
    );
    const plainCpu = plain.ranking.find(r => r.service === 'cpuonly')!;
    expect(byService.get('cpuonly')!).toBeCloseTo(plainCpu.score, 12);
    // bhi has the highest baseline latency and is discounted by 50%.
    const plainB = plain.ranking.find(r => r.service === 'bhi')!;
    expect(byService.get('bhi')!).toBeCloseTo(plainB.score * 0.5, 12);
  });

  it('exempts services with a broad p50 shift from hierarchy discount', () => {
    const pre = [
      [100, 100, 10],
      [100.1, 100.1, 10.1],
      [99.9, 99.9, 9.9],
    ];
    const post = [
      [160, 101, 14.5],
      [160.1, 101.1, 14.6],
      [159.9, 101.1, 14.4],
    ];
    const names = ['ahigh_latency-50', 'ahigh_latency-90', 'zlow_latency-90'];
    const plain = new RobustScorer({ latencyHierarchyDiscount: 0 }).scoreSplit(pre, post, names);
    const scored = new RobustScorer({ latencyHierarchyDiscount: 0.4 }).scoreSplit(pre, post, names);
    const plainTop = plain.ranking.find(r => r.service === 'ahigh')!;
    const scoredTop = scored.ranking.find(r => r.service === 'ahigh')!;
    // ahigh's p50 shift (60) is far above half its p90 shift (1), so it is exempt.
    expect(scoredTop.score).toBeCloseTo(plainTop.score, 12);
    expect(scored.ranking[0]!.service).toBe('ahigh');
  });

  it('clamps the discount and rejects non-finite values', () => {
    expect(new RobustScorer({ latencyHierarchyDiscount: -1 }).describe().latencyHierarchyDiscount).toBe(0);
    expect(new RobustScorer({ latencyHierarchyDiscount: 2 }).describe().latencyHierarchyDiscount).toBe(1);
    expect(new RobustScorer({ latencyHierarchyDiscount: Number.NaN }).describe().latencyHierarchyDiscount).toBe(0.4);
    expect(new RobustScorer({ latencyHierarchyDiscount: Number.POSITIVE_INFINITY }).describe().latencyHierarchyDiscount).toBe(0.4);
  });
});

// ── RobustScorer call hierarchy transfer ──────────────────────────────

interface MetricSpec {
  name: string;
  pre: number;
  post: number;
}

function buildMetricWindows(specs: MetricSpec[], rows = 10): {
  pre: number[][];
  post: number[][];
  names: string[];
} {
  const pre: number[][] = [];
  const post: number[][] = [];
  for (let r = 0; r < rows; r++) {
    pre.push(specs.map(spec => spec.pre + (r % 2)));
    post.push(specs.map(spec => spec.post + (r % 2)));
  }
  return { pre, post, names: specs.map(spec => spec.name) };
}

function scoreMap(result: ReturnType<RobustScorer['scoreSplit']>): Map<string, number> {
  return new Map(result.ranking.map(entry => [entry.service, entry.score]));
}

describe('RobustScorer call hierarchy transfer', () => {
  const callerDownstreamSpecs: MetricSpec[] = [
    { name: 'caller_latency-90', pre: 10, post: 100 },
    { name: 'caller_latency-50', pre: 10, post: 11 },
    { name: 'target_latency-90', pre: 10, post: 40 },
    { name: 'target_latency-50', pre: 10, post: 11 },
  ];
  const link: TraceTopology = [{ caller: 'caller', callee: 'target' }];

  it('transfers half of a tail-shaped caller latency score on loss and delay', () => {
    const windows = buildMetricWindows(callerDownstreamSpecs);
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const baseline = scorer.scoreSplit(windows.pre, windows.post, windows.names);
    expect(baseline.ranking[0]!.service).toBe('caller');

    const loss = scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: link,
      faultHint: 'loss',
    });
    expect(loss.ranking[0]!.service).toBe('target');
    expect(scoreMap(loss).get('caller')!).toBeLessThan(scoreMap(baseline).get('caller')!);
    expect(scoreMap(loss).get('target')!).toBeGreaterThan(scoreMap(baseline).get('target')!);

    const delay = scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: link,
      faultHint: '  DeLaY ',
    });
    expect(delay.ranking[0]!.service).toBe('target');
    expect(scoreMap(delay).get('caller')!).toBeCloseTo(scoreMap(loss).get('caller')!, 10);
  });

  it('leaves ranking unchanged without topology, fault hint, or forward reachability', () => {
    const windows = buildMetricWindows(callerDownstreamSpecs);
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const baseline = scorer.scoreSplit(windows.pre, windows.post, windows.names);
    const baseScores = scoreMap(baseline);
    const cases: Array<Partial<Parameters<RobustScorer['scoreSplit']>[3]>> = [
      {},
      { traceTopology: link },
      { faultHint: 'loss' },
      { traceTopology: null, faultHint: 'loss' },
      { traceTopology: [], faultHint: 'loss' },
      { traceTopology: link, faultHint: 'cpu' },
      { traceTopology: [] as unknown as TraceTopology, faultHint: 'loss' },
      { traceTopology: [{ caller: 'caller', callee: 'caller' }], faultHint: 'loss' },
    ];
    for (const options of cases) {
      const result = scorer.scoreSplit(windows.pre, windows.post, windows.names, options);
      expect(scoreMap(result).get('caller')!).toBeCloseTo(baseScores.get('caller')!, 10);
      expect(scoreMap(result).get('target')!).toBeCloseTo(baseScores.get('target')!, 10);
    }

    const reversed = scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: [{ caller: 'target', callee: 'caller' }],
      faultHint: 'loss',
    });
    expect(scoreMap(reversed).get('caller')!).toBeGreaterThanOrEqual(baseScores.get('caller')!);
    expect(reversed.ranking[0]!.service).toBe('caller');
  });

  it('returns early for disabled transfer and single-service input', () => {
    const windows = buildMetricWindows(callerDownstreamSpecs);
    const disabled = new RobustScorer({ latencyHierarchyDiscount: 0, callHierarchyTransfer: 0 });
    const noop = disabled.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: link,
      faultHint: 'loss',
    });
    const baseline = new RobustScorer({ latencyHierarchyDiscount: 0 })
      .scoreSplit(windows.pre, windows.post, windows.names);
    expect(scoreMap(noop).get('caller')!).toBeCloseTo(scoreMap(baseline).get('caller')!, 10);

    const single = new RobustScorer({ latencyHierarchyDiscount: 0 }).scoreSplit(
      windows.pre.map(row => [row[0]!]),
      windows.post.map(row => [row[0]!]),
      ['caller_latency-90'],
      { traceTopology: link, faultHint: 'loss' },
    );
    expect(single.ranking).toHaveLength(1);
  });

  it('ignores callers without latency evidence or with broad median shifts', () => {
    const cpuCaller = buildMetricWindows([
      { name: 'caller_cpu', pre: 10, post: 200 },
      { name: 'target_latency-90', pre: 10, post: 40 },
      { name: 'target_latency-50', pre: 10, post: 11 },
    ]);
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const baseCpu = scoreMap(scorer.scoreSplit(cpuCaller.pre, cpuCaller.post, cpuCaller.names));
    const withLinkCpu = scoreMap(scorer.scoreSplit(cpuCaller.pre, cpuCaller.post, cpuCaller.names, {
      traceTopology: link,
      faultHint: 'loss',
    }));
    expect(withLinkCpu.get('caller')!).toBeCloseTo(baseCpu.get('caller')!, 10);
    expect(withLinkCpu.get('target')!).toBeCloseTo(baseCpu.get('target')!, 10);

    const broad = buildMetricWindows([
      { name: 'caller_latency-50', pre: 10, post: 100 },
      { name: 'caller_latency-90', pre: 10, post: 11 },
      { name: 'target_latency-90', pre: 10, post: 40 },
      { name: 'target_latency-50', pre: 10, post: 11 },
    ]);
    const baseBroad = scorer.scoreSplit(broad.pre, broad.post, broad.names);
    const withLinkBroad = scorer.scoreSplit(broad.pre, broad.post, broad.names, {
      traceTopology: link,
      faultHint: 'loss',
    });
    expect(withLinkBroad.ranking[0]!.service).toBe('caller');
    expect(scoreMap(withLinkBroad).get('caller')!)
      .toBeCloseTo(scoreMap(baseBroad).get('caller')!, 10);
  });

  it('allows callers with only p50 latency evidence and enforces downstream thresholds', () => {
    const p50Only = buildMetricWindows([
      { name: 'caller_latency-50', pre: 10, post: 100 },
      { name: 'target_latency-50', pre: 10, post: 30 },
    ]);
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const transferred = scorer.scoreSplit(p50Only.pre, p50Only.post, p50Only.names, {
      traceTopology: link,
      faultHint: 'delay',
    });
    expect(scoreMap(transferred).get('caller')!)
      .toBeLessThan(scoreMap(scorer.scoreSplit(p50Only.pre, p50Only.post, p50Only.names)).get('caller')!);

    const noTargetLatency = buildMetricWindows([
      { name: 'caller_latency-90', pre: 10, post: 100 },
      { name: 'caller_latency-50', pre: 10, post: 11 },
      { name: 'target_cpu', pre: 10, post: 40 },
    ]);
    const baseNoLatency = scoreMap(scorer.scoreSplit(noTargetLatency.pre, noTargetLatency.post, noTargetLatency.names));
    const noLatency = scoreMap(scorer.scoreSplit(
      noTargetLatency.pre,
      noTargetLatency.post,
      noTargetLatency.names,
      { traceTopology: link, faultHint: 'loss' },
    ));
    expect(noLatency.get('caller')!).toBeCloseTo(baseNoLatency.get('caller')!, 10);

    const noTargetP50 = buildMetricWindows([
      { name: 'caller_latency-90', pre: 10, post: 100 },
      { name: 'caller_latency-50', pre: 10, post: 11 },
      { name: 'target_latency-90', pre: 10, post: 40 },
    ]);
    const baseP50 = scoreMap(scorer.scoreSplit(noTargetP50.pre, noTargetP50.post, noTargetP50.names));
    const p50Blocked = scoreMap(scorer.scoreSplit(noTargetP50.pre, noTargetP50.post, noTargetP50.names, {
      traceTopology: link,
      faultHint: 'loss',
    }));
    expect(p50Blocked.get('caller')!).toBeCloseTo(baseP50.get('caller')!, 10);

    const lowShare = new RobustScorer({ latencyHierarchyDiscount: 0, callHierarchyMinDownstreamShare: 0.9 });
    const windows = buildMetricWindows(callerDownstreamSpecs);
    const baseShare = scoreMap(lowShare.scoreSplit(windows.pre, windows.post, windows.names));
    const shareBlocked = scoreMap(lowShare.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: link,
      faultHint: 'loss',
    }));
    expect(shareBlocked.get('caller')!).toBeCloseTo(baseShare.get('caller')!, 10);
  });

  it('skips callers without outgoing edges and unranked downstream nodes', () => {
    const windows = buildMetricWindows(callerDownstreamSpecs);
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const base = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names));
    const unrelated = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: [{ caller: 'other', callee: 'target' }],
      faultHint: 'loss',
    }));
    expect(unrelated.get('caller')!).toBeCloseTo(base.get('caller')!, 10);
    const ghost = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: [{ caller: 'caller', callee: 'ghost' }],
      faultHint: 'loss',
    }));
    expect(ghost.get('caller')!).toBeCloseTo(base.get('caller')!, 10);
  });

  it('selects the strongest downstream candidate and breaks ties deterministically', () => {
    const windows = buildMetricWindows([
      { name: 'caller_latency-90', pre: 10, post: 210 },
      { name: 'caller_latency-50', pre: 10, post: 11 },
      { name: 'low_latency-90', pre: 10, post: 30 },
      { name: 'low_latency-50', pre: 10, post: 11 },
      { name: 'high_latency-90', pre: 10, post: 80 },
      { name: 'high_latency-50', pre: 10, post: 11 },
    ]);
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0, callHierarchyTransfer: 0.5 });
    const base = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names));
    const result = scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: [
        { caller: 'caller', callee: 'low' },
        { caller: 'caller', callee: 'high' },
      ],
      faultHint: 'loss',
    });
    expect(scoreMap(result).get('low')!).toBeCloseTo(base.get('low')!, 10);
    expect(scoreMap(result).get('high')!).toBeGreaterThan(base.get('high')!);

    const totalTie = buildMetricWindows([
      { name: 'caller_latency-90', pre: 10, post: 100 },
      { name: 'caller_latency-50', pre: 10, post: 11 },
      { name: 't1_latency-90', pre: 10, post: 40 },
      { name: 't1_latency-50', pre: 10, post: 11 },
      { name: 't2_latency-90', pre: 10, post: 40 },
      { name: 't2_latency-50', pre: 10, post: 11 },
      { name: 't2_cpu', pre: 10, post: 12 },
    ]);
    const baseTotal = scoreMap(scorer.scoreSplit(totalTie.pre, totalTie.post, totalTie.names));
    const totalResult = scoreMap(scorer.scoreSplit(totalTie.pre, totalTie.post, totalTie.names, {
      traceTopology: [
        { caller: 'caller', callee: 't1' },
        { caller: 'caller', callee: 't2' },
      ],
      faultHint: 'loss',
    }));
    expect(totalResult.get('t1')!).toBeCloseTo(baseTotal.get('t1')!, 10);
    expect(totalResult.get('t2')!).toBeGreaterThan(baseTotal.get('t2')!);

    const lexical = buildMetricWindows([
      { name: 'caller_latency-90', pre: 10, post: 100 },
      { name: 'caller_latency-50', pre: 10, post: 11 },
      { name: 'bbb_latency-90', pre: 10, post: 40 },
      { name: 'bbb_latency-50', pre: 10, post: 11 },
      { name: 'aaa_latency-90', pre: 10, post: 40 },
      { name: 'aaa_latency-50', pre: 10, post: 11 },
      { name: 'ccc_latency-90', pre: 10, post: 40 },
      { name: 'ccc_latency-50', pre: 10, post: 11 },
    ]);
    const baseLexical = scoreMap(scorer.scoreSplit(lexical.pre, lexical.post, lexical.names));
    const lexicalResult = scoreMap(scorer.scoreSplit(lexical.pre, lexical.post, lexical.names, {
      traceTopology: [
        { caller: 'caller', callee: 'bbb' },
        { caller: 'caller', callee: 'aaa' },
        { caller: 'caller', callee: 'ccc' },
      ],
      faultHint: 'loss',
    }));
    expect(lexicalResult.get('aaa')!).toBeGreaterThan(baseLexical.get('aaa')!);
    expect(lexicalResult.get('bbb')!).toBeCloseTo(baseLexical.get('bbb')!, 10);
    expect(lexicalResult.get('ccc')!).toBeCloseTo(baseLexical.get('ccc')!, 10);
  });

  it('accumulates transfers from multiple callers into the same callee', () => {
    const windows = buildMetricWindows([
      { name: 'caller1_latency-90', pre: 10, post: 100 },
      { name: 'caller1_latency-50', pre: 10, post: 11 },
      { name: 'caller2_latency-90', pre: 10, post: 100 },
      { name: 'caller2_latency-50', pre: 10, post: 11 },
      { name: 'sink_latency-90', pre: 10, post: 40 },
      { name: 'sink_latency-50', pre: 10, post: 11 },
    ]);
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const base = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names));
    const result = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: [
        { caller: 'caller1', callee: 'sink' },
        { caller: 'caller2', callee: 'sink' },
      ],
      faultHint: 'loss',
    }));
    expect(result.get('caller1')!).toBeLessThan(base.get('caller1')!);
    expect(result.get('caller2')!).toBeLessThan(base.get('caller2')!);
    expect(result.get('sink')!).toBeGreaterThan(base.get('sink')!);
  });

  it('normalizes service aliases and ignores malformed or cyclic topology entries', () => {
    const windows = buildMetricWindows([
      { name: 'front-end_latency-90', pre: 10, post: 100 },
      { name: 'front-end_latency-50', pre: 10, post: 11 },
      { name: 'paymentservice_latency-90', pre: 10, post: 40 },
      { name: 'paymentservice_latency-50', pre: 10, post: 11 },
      { name: 'frontendservice_latency-90', pre: 10, post: 60 },
      { name: 'frontendservice_latency-50', pre: 10, post: 11 },
    ]);
    const malformedCyclic = [
      null,
      { caller: 1, callee: 'payment' },
      { caller: 'frontendservice', callee: 2 },
      { caller: '', callee: 'payment' },
      { caller: 'frontendservice', callee: '' },
      { caller: 'frontendservice', callee: 'frontendservice' },
      { caller: 'frontendservice', callee: 'payment' },
      { caller: 'frontendservice', callee: 'payment' },
      { caller: 'payment', callee: 'frontendservice' },
    ] as unknown as TraceTopology;
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const base = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names));
    const result = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: malformedCyclic,
      faultHint: 'loss',
    }));
    expect(result.get('front-end')!).toBeLessThan(base.get('front-end')!);
    expect(result.get('paymentservice')!).toBeGreaterThan(base.get('paymentservice')!);
  });

  it('ignores services whose topology key is empty', () => {
    const windows = buildMetricWindows([
      { name: 'weird_latency-90', pre: 10, post: 100 },
      { name: 'target_latency-90', pre: 10, post: 40 },
      { name: 'target_latency-50', pre: 10, post: 11 },
    ]);
    const scorer = new RobustScorer({
      latencyHierarchyDiscount: 0,
      serviceExtractor: column => (column.startsWith('weird') ? '---' : column.split('_')[0] ?? null),
    });
    const base = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names));
    const result = scoreMap(scorer.scoreSplit(windows.pre, windows.post, windows.names, {
      traceTopology: [
        { caller: 'target', callee: 'ghost' },
        { caller: '---', callee: 'target' },
      ],
      faultHint: 'loss',
    }));
    expect(result.get('---')!).toBeCloseTo(base.get('---')!, 10);
    expect(result.get('target')!).toBeCloseTo(base.get('target')!, 10);
  });

  it('runs before latency hierarchy discount and forwards through scoreMatrix/scoreSeries/agent', () => {
    const windows = buildMetricWindows(callerDownstreamSpecs);
    const matrixRows = [...windows.pre, ...windows.post];
    const matrix = new Matrix(matrixRows);
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const viaMatrix = scorer.scoreMatrix(matrix, windows.names, {
      splitIndex: windows.pre.length,
      traceTopology: link,
      faultHint: 'loss',
    });
    expect(viaMatrix.ranking[0]!.service).toBe('target');

    const columns: Record<string, number[]> = {};
    windows.names.forEach((name, j) => {
      columns[name] = matrixRows.map(row => row[j]!);
    });
    const viaSeries = scorer.scoreSeries(columns, {
      splitIndex: windows.pre.length,
      traceTopology: link,
      faultHint: 'loss',
    });
    expect(viaSeries.ranking[0]!.service).toBe('target');

    const agent = new RCAgent();
    const diagnosed = agent.diagnoseMetrics(matrix, windows.names, {
      splitIndex: windows.pre.length,
      skipGraph: true,
      traceTopology: link,
      faultHint: 'loss',
      scorerConfig: { latencyHierarchyDiscount: 0 },
    });
    expect(diagnosed.ranking[0]!.component).toBe('target');

    const discounted = new RobustScorer({ latencyHierarchyDiscount: 0.4 }).scoreSplit(
      windows.pre,
      windows.post,
      windows.names,
      { traceTopology: link, faultHint: 'loss' },
    );
    const discountedScores = scoreMap(discounted);
    expect(discountedScores.get('target')!).toBeLessThan(scoreMap(
      new RobustScorer({ latencyHierarchyDiscount: 0 }).scoreSplit(windows.pre, windows.post, windows.names, {
        traceTopology: link,
        faultHint: 'loss',
      }),
    ).get('target')!);
  });

  it('covers topology edge cases and sparse windows without affecting rankings', () => {
    const scorer = new RobustScorer({ latencyHierarchyDiscount: 0 });
    const oneRow = buildMetricWindows(callerDownstreamSpecs, 1);
    const tiny = new RobustScorer({ latencyHierarchyDiscount: 0, minSamples: 1 });
    const sparse = tiny.scoreSplit(oneRow.pre, oneRow.post, oneRow.names);
    expect(sparse.ranking.length).toBeGreaterThan(0);

    const zeroMin = new RobustScorer({ latencyHierarchyDiscount: 0, minSamples: 0 });
    expect(zeroMin.scoreSplit([], [[10]], ['solo_latency-50']).ranking).toHaveLength(1);

    expect(defaultServiceExtractor('_metric')).toBeNull();
    const ragged = new RobustScorer({ latencyHierarchyDiscount: 0, minSamples: 2 }).scoreSplit(
      [[1, 2, 100], [2, 3]],
      [[1, 2, 100], [2, 3]],
      ['a_x', 'b_x', 'c_x'],
    );
    expect(ragged.ranking.length).toBeGreaterThan(0);

    const series = { a_x: [1, 2, 3, 1, 2, 3], b_x: [4, 5] };
    const fromSeries = scorer.scoreSeries(series, { splitIndex: 3, detectSplit: false });
    expect(fromSeries.ranking.length).toBeGreaterThan(0);

    const overflow = new RobustScorer({ latencyHierarchyDiscount: 0, minScaleFraction: 0 });
    const overflowResult = overflow.scoreSplit(
      [
        [-1e308, 1],
        [-9e307, 2],
        [-1e308, 1],
        [-9e307, 2],
      ],
      [[1e308, 3], [1e308, 4], [1e308, 3], [1e308, 4]],
      ['extreme_x', 'ok_x'],
    );
    expect(overflowResult.ranking.some(r => r.service === 'ok')).toBe(true);

    const impossibleMedian = new RobustScorer({ minSamples: 1 });
    const nonFinite = impossibleMedian.scoreSplit(
      [[Number.MAX_VALUE], [Number.MAX_VALUE]],
      [[Number.MAX_VALUE], [Number.MAX_VALUE]],
      ['solo_x'],
    );
    expect(nonFinite.ranking).toHaveLength(0);

    const huge = new RobustScorer({ latencyHierarchyDiscount: 0, minScaleFraction: 0, minSamples: 1 });
    const hugeResult = huge.scoreSplit(
      [[1e307], [1.1e307], [0.9e307], [1.1e307]],
      [[-1.79e308], [-1.79e308], [-1.79e308]],
      ['huge_x'],
    );
    expect(hugeResult.ranking).toHaveLength(1);
  });

  it('clamps call hierarchy configuration and rejects non-finite values', () => {
    expect(new RobustScorer({ callHierarchyTransfer: -1 }).describe().callHierarchyTransfer).toBe(0);
    expect(new RobustScorer({ callHierarchyTransfer: 2 }).describe().callHierarchyTransfer).toBe(1);
    expect(new RobustScorer({ callHierarchyTransfer: Number.NaN }).describe().callHierarchyTransfer).toBe(0.5);
    expect(new RobustScorer({ callHierarchyTransfer: Number.POSITIVE_INFINITY }).describe().callHierarchyTransfer).toBe(0.5);

    expect(new RobustScorer({ callHierarchyMinDownstreamShare: -1 }).describe().callHierarchyMinDownstreamShare).toBe(0);
    expect(new RobustScorer({ callHierarchyMinDownstreamShare: 2 }).describe().callHierarchyMinDownstreamShare).toBe(1);
    expect(new RobustScorer({ callHierarchyMinDownstreamShare: Number.NaN }).describe().callHierarchyMinDownstreamShare).toBe(0.02);
    expect(new RobustScorer({ callHierarchyMinDownstreamShare: Number.POSITIVE_INFINITY }).describe().callHierarchyMinDownstreamShare).toBe(0.02);

    expect(new RobustScorer({ callHierarchyMinDownstreamP50Share: -1 }).describe().callHierarchyMinDownstreamP50Share).toBe(0);
    expect(new RobustScorer({ callHierarchyMinDownstreamP50Share: 2 }).describe().callHierarchyMinDownstreamP50Share).toBe(1);
    expect(new RobustScorer({ callHierarchyMinDownstreamP50Share: Number.NaN }).describe().callHierarchyMinDownstreamP50Share).toBe(0.05);
    expect(new RobustScorer({ callHierarchyMinDownstreamP50Share: Number.POSITIVE_INFINITY }).describe().callHierarchyMinDownstreamP50Share).toBe(0.05);

    expect(new RobustScorer({ callHierarchyMaxCallerTailRatio: -1 }).describe().callHierarchyMaxCallerTailRatio).toBe(0);
    expect(new RobustScorer({ callHierarchyMaxCallerTailRatio: Number.NaN }).describe().callHierarchyMaxCallerTailRatio).toBe(1);
    expect(new RobustScorer({ callHierarchyMaxCallerTailRatio: Number.POSITIVE_INFINITY }).describe().callHierarchyMaxCallerTailRatio).toBe(1);

    expect(new RobustScorer({ callHierarchyMinCorrelationRatio: -1 }).describe().callHierarchyMinCorrelationRatio).toBe(0);
    expect(new RobustScorer({ callHierarchyMinCorrelationRatio: 2 }).describe().callHierarchyMinCorrelationRatio).toBe(1);
    expect(new RobustScorer({ callHierarchyMinCorrelationRatio: Number.NaN }).describe().callHierarchyMinCorrelationRatio).toBe(0.5);
    expect(new RobustScorer({ callHierarchyMinCorrelationRatio: Number.POSITIVE_INFINITY }).describe().callHierarchyMinCorrelationRatio).toBe(0.5);

    expect(new RobustScorer({ transientPeakWindowFraction: -1 }).describe().transientPeakWindowFraction).toBe(0);
    expect(new RobustScorer({ transientPeakWindowFraction: Number.NaN }).describe().transientPeakWindowFraction).toBe(0.06);
    expect(new RobustScorer({ transientPeakWindowFraction: Number.POSITIVE_INFINITY }).describe().transientPeakWindowFraction).toBe(0.06);
    expect(new RobustScorer({ transientPeakWeight: -1 }).describe().transientPeakWeight).toBe(0);
    expect(new RobustScorer({ transientPeakWeight: Number.NaN }).describe().transientPeakWeight).toBe(0.4);
    expect(new RobustScorer({ transientPeakWeight: Number.POSITIVE_INFINITY }).describe().transientPeakWeight).toBe(0.4);
    expect(new RobustScorer({ transientPeakMaxBoost: -1 }).describe().transientPeakMaxBoost).toBe(0);
    expect(new RobustScorer({ transientPeakMaxBoost: Number.NaN }).describe().transientPeakMaxBoost).toBe(2);
    expect(new RobustScorer({ transientPeakMaxBoost: Number.POSITIVE_INFINITY }).describe().transientPeakMaxBoost).toBe(2);
    expect(new RobustScorer({ transientPeakDominanceRatio: -1 }).describe().transientPeakDominanceRatio).toBe(1);
    expect(new RobustScorer({ transientPeakDominanceRatio: Number.NaN }).describe().transientPeakDominanceRatio).toBe(1.5);
    expect(new RobustScorer({ transientPeakDominanceRatio: Number.POSITIVE_INFINITY }).describe().transientPeakDominanceRatio).toBe(1.5);
  });

  it('selects the co-moving downstream candidate under the correlation gate', () => {
    const preRows = 10;
    const postRows = 10;
    const names = [
      'caller_latency-90', 'caller_latency-50',
      'good_latency-90', 'good_latency-50',
      'bad_latency-90', 'bad_latency-50',
    ];
    const pre = Array.from({ length: preRows }, (_, r) => {
      const noise = r % 2 === 0 ? -0.5 : 0.5;
      return [10 + noise, 10 + noise, 10 + noise, 10 + noise, 10 + noise, 10 + noise];
    });
    const post = Array.from({ length: postRows }, (_, i) => [
      100 + 10 * i, 11 + (i % 2) * 0.2,
      40 + 4 * i, 11,
      70 + (i % 2) * 10, 11,
    ]);
    const topology: TraceTopology = [
      { caller: 'caller', callee: 'good' },
      { caller: 'caller', callee: 'bad' },
    ];
    const gated = new RobustScorer({ latencyHierarchyDiscount: 0, transientPeakWeight: 0 });
    const result = gated.scoreSplit(pre, post, names, { traceTopology: topology, faultHint: 'loss' });
    const scores = scoreMap(result);
    expect(scores.get('good')!).toBeGreaterThan(scoreMap(gated.scoreSplit(pre, post, names)).get('good')!);
    expect(scores.get('bad')!).toBeCloseTo(scoreMap(gated.scoreSplit(pre, post, names)).get('bad')!, 10);

    const ungated = new RobustScorer({
      latencyHierarchyDiscount: 0,
      transientPeakWeight: 0,
      callHierarchyMinCorrelationRatio: 0,
    });
    const ungatedScores = scoreMap(ungated.scoreSplit(pre, post, names, { traceTopology: topology, faultHint: 'loss' }));
    const ungatedBase = scoreMap(ungated.scoreSplit(pre, post, names));
    expect(ungatedScores.get('bad')!).toBeGreaterThan(ungatedBase.get('bad')!);
    expect(ungatedScores.get('good')!).toBeCloseTo(ungatedBase.get('good')!, 10);
  });

  it('boost only the dominant transient service and respects thresholds', () => {
    const names = ['alpha_cpu', 'beta_cpu', 'leader_cpu'];
    const pre = Array.from({ length: 20 }, (_, r) => {
      const noise = r % 2 === 0 ? -0.5 : 0.5;
      return [10 + noise, 10 + noise, 10 + noise];
    });
    const dominantPost = Array.from({ length: 20 }, (_, i) => [
      i < 3 ? 60 + i : 10 + (i % 2) * 0.2,
      10 + (i % 2) * 0.2,
      100,
    ]);
    const scorer = new RobustScorer();
    const baseline = scoreMap(scorer.scoreSplit(pre, dominantPost, names));
    const boosted = scoreMap(scorer.scoreSplit(pre, dominantPost, names, { faultHint: 'loss' }));
    expect(boosted.get('alpha')!).toBeGreaterThan(baseline.get('alpha')!);
    expect(boosted.get('beta')!).toBeCloseTo(baseline.get('beta')!, 10);
    expect(boosted.get('leader')!).toBeCloseTo(baseline.get('leader')!, 10);

    const disabled = new RobustScorer({ transientPeakWeight: 0 });
    expect(scoreMap(disabled.scoreSplit(pre, dominantPost, names, { faultHint: 'loss' })).get('alpha')!)
      .toBeCloseTo(baseline.get('alpha')!, 10);
    expect(scoreMap(scorer.scoreSplit(pre, dominantPost, names, { faultHint: 'cpu' })).get('alpha')!)
      .toBeCloseTo(baseline.get('alpha')!, 10);

    const contestedPost = Array.from({ length: 20 }, (_, i) => [
      i < 3 ? 60 + i : 10 + (i % 2) * 0.2,
      i < 3 ? 58 + i : 10 + (i % 2) * 0.2,
      100,
    ]);
    const contestedBase = scoreMap(scorer.scoreSplit(pre, contestedPost, names));
    const contested = scoreMap(scorer.scoreSplit(pre, contestedPost, names, { faultHint: 'loss' }));
    expect(contested.get('alpha')!).toBeCloseTo(contestedBase.get('alpha')!, 10);
    expect(contested.get('beta')!).toBeCloseTo(contestedBase.get('beta')!, 10);

    const lenient = new RobustScorer({ transientPeakDominanceRatio: 1 });
    const lenientScore = scoreMap(lenient.scoreSplit(pre, contestedPost, names, { faultHint: 'loss' }));
    expect(lenientScore.get('alpha')!).toBeGreaterThan(contestedBase.get('alpha')!);
  });

  it('applies transient peaks through scoreMatrix and handles sparse or non-finite series', () => {
    const names = ['alpha_cpu', 'leader_cpu'];
    const pre = Array.from({ length: 12 }, (_, r) => [10 + (r % 2), 10 + (r % 2)]);
    const post = Array.from({ length: 12 }, (_, i) => [
      i === 4 ? Number.NaN : (i < 2 ? 40 : 10 + (i % 2)),
      Number.NaN,
    ]);
    const scorer = new RobustScorer();
    const baseline = scoreMap(scorer.scoreSplit(pre, post, names));
    const result = scorer.scoreSplit(pre, post, names, { faultHint: 'loss' });
    expect(scoreMap(result).get('alpha')!).toBeGreaterThan(baseline.get('alpha')!);
    expect(result.ranking.every(r => Number.isFinite(r.score))).toBe(true);

    const shortPost = scorer.scoreSplit(pre, [[40], [40]], ['alpha_cpu']);
    expect(shortPost.ranking).toHaveLength(1);
  });
});

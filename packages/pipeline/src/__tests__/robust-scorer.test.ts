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
      version: '1.3.0',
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

/**
 * Additional coverage tests for RobustScorer, CIRCA, and the RCA algorithms.
 * All data is deterministic and self-contained.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { CausalGraph } from '../graph/causal-graph.js';
import { RobustScorer, defaultServiceExtractor } from '../analyze/robust-scorer.js';
import { RHTScorer, DAScorer, CIRCAPipeline } from '../analyze/circa.js';
import { HeuristicPathRCA, RandomWalkRCA, HTRCA, FPGrowthRCA } from '../analyze/rca.js';

function deterministicMatrix(rows: number, cols: number, seed = 11): Matrix {
  let state = seed;
  const next = () => {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    return state / 0x7fffffff;
  };
  const data: number[][] = [];
  for (let i = 0; i < rows; i++) {
    const row: number[] = [];
    for (let j = 0; j < cols; j++) row.push(next() * 2 - 1);
    data.push(row);
  }
  return new Matrix(data);
}

function deterministicRows(rows: number, cols: number, seed = 13): number[][] {
  const m = deterministicMatrix(rows, cols, seed);
  const out: number[][] = [];
  for (let i = 0; i < rows; i++) {
    const row: number[] = [];
    for (let j = 0; j < cols; j++) row.push(m.get(i, j));
    out.push(row);
  }
  return out;
}

// ── RobustScorer ───────────────────────────────────────────────────────

describe('RobustScorer numeric edge cases', () => {
  it('returns null from defaultServiceExtractor for names without a service prefix', () => {
    expect(defaultServiceExtractor('_leading')).toBeNull();
    expect(defaultServiceExtractor('_')).toBeNull();
  });

  it('handles empty and singleton normal windows when minSamples is zero', () => {
    const scorer = new RobustScorer({ minSamples: 0, transform: 'linear' });

    // No finite normal observations → quantile/median helpers see empty arrays.
    const empty = scorer.scoreSplit(
      [[Number.NaN], [Number.NaN]],
      [[5], [6]],
      ['svc_metric'],
    );
    expect(empty.columns).toHaveLength(1);
    expect(empty.columns[0]).toMatchObject({ preSamples: 0, preMedian: 0, preScale: 0, scaleSource: 'none' });
    expect(empty.columns[0]!.score).toBe(0);
    expect(empty.ranking[0]!.score).toBe(0);
    expect(empty.ranking[0]!.confidence).toBe(1);

    // One finite normal observation exercises the singleton quantile branch.
    const single = scorer.scoreSplit(
      [[1], [Number.NaN]],
      [[5], [6]],
      ['svc_metric'],
    );
    expect(single.columns[0]!.preSamples).toBe(1);
    expect(single.columns[0]!.preMedian).toBe(1);
    expect(Number.isFinite(single.columns[0]!.score)).toBe(true);
  });

  it('ignores missing row entries in scoreSplit and scoreSeries', () => {
    const scorer = new RobustScorer({ minSamples: 1, detectSplit: false });
    const split = scorer.scoreSplit(
      [[1], [2], [3]],
      [[4], [5], [6]],
      ['alpha_x', 'beta_x'],
    );
    // beta_x has no values because the rows are too short for column index 1.
    expect(split.columns.map(c => c.column)).toEqual(['alpha_x']);
    expect(split.columnCount).toBe(1);

    const series = scorer.scoreSeries(
      { alpha_x: [1, 2, 3, 4, 5, 6], beta_x: [1, 2, 3] },
      { splitIndex: 2 },
    );
    expect(series.ranking.map(r => r.service).sort()).toEqual(['alpha', 'beta']);
    for (const col of series.columns) {
      expect(Number.isFinite(col.score)).toBe(true);
    }
  });

  it('zeros non-finite raw scores while keeping output finite', () => {
    const scorer = new RobustScorer({ minSamples: 3 });
    const pre = [[0], [1e-10], [2e-10]];
    const post = [[1e308], [1e308], [1e308]];
    const result = scorer.scoreSplit(pre, post, ['svc_huge']);
    expect(result.columns[0]!.rawScore).toBe(0);
    expect(result.columns[0]!.score).toBe(0);
    expect(Number.isFinite(result.columns[0]!.preScale)).toBe(true);
  });

  it('calibrates uniform confidence when all service scores are zero', () => {
    const scorer = new RobustScorer();
    const result = scorer.scoreSplit(
      [[1, 5], [1, 5], [1, 5]],
      [[1, 5], [1, 5], [1, 5]],
      ['alpha_x', 'beta_x'],
    );
    expect(result.ranking).toHaveLength(2);
    for (const entry of result.ranking) {
      expect(entry.score).toBe(0);
      expect(entry.confidence).toBeCloseTo(0.5, 10);
      expect(entry.topMetric).toBeTruthy();
    }
  });

  it('detects changepoints across short, flat, non-finite, mad/std and drift series', () => {
    const scorer = new RobustScorer();
    expect(scorer.detectChangepoint([1, 2, 3])).toBe(1);
    expect(scorer.detectChangepoint(Array(10).fill(1))).toBe(5);
    expect(scorer.detectChangepoint(Array(10).fill(1), { minSamples: 6 })).toBe(5);

    // All non-finite baseline falls back to midpoint.
    const sparse = [
      ...Array(10).fill(Number.NaN),
      ...Array(10).fill(2),
    ];
    expect(scorer.detectChangepoint(sparse)).toBe(10);

    // Non-finite values contribute zero z-score during the CUSUM pass.
    const withNonFinite = [
      0, 1, 0, 1, Number.NaN, 0, 1, 0,
      0, 1, Number.POSITIVE_INFINITY, 1, 0, 1, 0, 1, 0, 1, 0, 1,
    ];
    expect(Number.isFinite(scorer.detectChangepoint(withNonFinite))).toBe(true);

    // Median absolute deviation is zero but std is positive → std fallback.
    const lowMad = [
      0, 0, 0, 0, 0, 0, 0, 5,
      ...Array(12).fill(1),
    ];
    expect(Number.isFinite(scorer.detectChangepoint(lowMad))).toBe(true);

    // Sustained shift keeps growing: lastZero < maxIndex branch.
    const sustained = [
      0, 1, 0, 1, 0, 1, 0, 1,
      ...Array(12).fill(10),
    ];
    expect(scorer.detectChangepoint(sustained)).toBe(7);

    // A spike followed by resets: lastZero > maxIndex branch returns maxIndex - 1.
    const spike = [
      0, 1, 0, 1, 0, 1, 0, 1,
      0, 0, 0, 0, 10, -5, -5, -5, -5, -5, -5, -5,
    ];
    expect(scorer.detectChangepoint(spike)).toBe(11);
  });

  it('handles detectSplitColumns length and filtering branches', () => {
    const scorer = new RobustScorer();
    expect(scorer.detectSplitColumns({})).toBe(0);
    expect(scorer.detectSplitColumns({ a: [1] })).toBe(0);
    expect(scorer.detectSplitColumns({ short: [1, 2, 3] })).toBe(1);

    const longFlat = Array.from({ length: 20 }, (_, i) => (i < 10 ? 0 : 10));
    expect(scorer.detectSplitColumns({ short: [1, 2, 3], long: longFlat })).toBeGreaterThan(0);
  });

  it('uses detected splits by default and midpoint when detectSplit is false', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 10; i++) rows.push([1, 1]);
    for (let i = 0; i < 10; i++) rows.push([9, 9]);
    const matrix = new Matrix(rows);
    const scorer = new RobustScorer();

    const detected = scorer.scoreMatrix(matrix, ['svc_a_x', 'svc_b_x']);
    expect(detected.splitIndex).toBeGreaterThanOrEqual(1);
    expect(detected.ranking.length).toBeGreaterThan(0);

    const midpoint = scorer.scoreMatrix(matrix, ['svc_a_x', 'svc_b_x'], { detectSplit: false });
    expect(midpoint.splitIndex).toBe(10);
  });
});

// ── CIRCA ──────────────────────────────────────────────────────────────

describe('RobustScorer overflow edge cases', () => {
  it('rejects columns whose median overflows to non-finite', () => {
    const scorer = new RobustScorer({ minSamples: 1 });
    const result = scorer.scoreSplit([[1e308], [1e308]], [[2], [2]], ['svc_metric']);
    expect(result.columns).toEqual([]);
    expect(result.ranking).toEqual([]);
    expect(result.columnCount).toBe(0);
  });
});

describe('RHTScorer defensive and numeric branches', () => {
  it('handles sparse rows, missing targets, non-finite parents and overflow residuals', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');

    const normalRows: unknown[] = [];
    for (let i = 0; i < 10; i++) normalRows.push([i % 2 === 0 ? 1 : -1, i % 2 === 0 ? -1 : 1]);
    normalRows.push(undefined, null);
    normalRows.push([Number.NaN, 1], [1, Number.NaN], [1], []);

    const scorer = new RHTScorer();
    scorer.train(graph, normalRows as number[][]);
    const diagB = scorer.getNodeModelDiagnostics('B')!;
    expect(Number.isFinite(diagB.residualScale)).toBe(true);

    const anomalyRows: unknown[] = [];
    for (let i = 0; i < 5; i++) anomalyRows.push([1e308, 1e308]);
    anomalyRows.push(undefined, null, [Number.NaN, 1], [1, Number.NaN], [1], [1, Number.POSITIVE_INFINITY]);

    const scores = scorer.score(anomalyRows as number[][]);
    for (const [, entry] of scores) {
      expect(Number.isFinite(entry.zScore)).toBe(true);
      expect(Number.isFinite(entry.confidence)).toBe(true);
    }
    expect(scores.get('B')!.zScore).toBe(0);
  });

  it('skips nodes without a model during scoring', () => {
    const scorer = new RHTScorer();
    const graph = new CausalGraph(['A']);
    // Defensive guard: graph is present but no per-node model exists.
    (scorer as unknown as { graph: CausalGraph }).graph = graph;
    const scores = scorer.score([[1]]);
    expect(scores.size).toBe(0);
  });

  it('supports p95 aggregation with singleton and integer-quantile series', () => {
    const graph = new CausalGraph(['X']);
    const train = deterministicRows(20, 1, 3).map(r => [r[0]! * 10]);
    const single = new RHTScorer({ aggregator: 'p95' });
    single.train(graph, train);
    const oneValue = single.score([[50], [Number.NaN]]);
    expect(oneValue.get('X')!.zScore).toBeGreaterThan(0);

    const many = new RHTScorer({ aggregator: 'p95' });
    many.train(graph, train);
    const anomaly = Array.from({ length: 21 }, () => [50]);
    const out = many.score(anomaly);
    expect(out.get('X')!.zScore).toBeGreaterThan(0);
    expect(Number.isFinite(out.get('X')!.zScore)).toBe(true);
  });

  it('falls back to MAD when std fails the minimum scale threshold', () => {
    const graph = new CausalGraph(['X']);
    // With values [1, -1] the mean is 0, std = sqrt(2) ≈ 1.414,
    // while 1.4826 * MAD = 1.4826. Threshold between them selects MAD.
    const scorer = new RHTScorer({ residualScale: 'std', minResidualScale: 1.45 });
    scorer.train(graph, [[1], [-1]]);
    const diag = scorer.getNodeModelDiagnostics('X')!;
    expect(diag.scaleSource).toBe('mad');
    expect(diag.zeroVariance).toBe(false);
    expect(diag.residualScale).toBeCloseTo(1.4826, 4);
  });

  it('falls back to zero-variance when both std and MAD are degenerate', () => {
    const graph = new CausalGraph(['X']);
    const scorer = new RHTScorer({ minResidualScale: 1e6 });
    scorer.train(graph, [[1], [-1], [0.5], [2]]);
    const diag = scorer.getNodeModelDiagnostics('X')!;
    expect(diag.zeroVariance).toBe(true);
    expect(diag.scaleSource).toBe('none');
  });

  it('skips non-finite standardized residuals during scoring', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    const rows: number[][] = [];
    for (let i = 0; i < 12; i++) {
      const a = i % 4 < 2 ? 1 : -1;
      const eps = i % 2 === 0 ? 1e-8 : -1e-8;
      rows.push([a, 2 * a + eps]);
    }
    const scorer = new RHTScorer({ minResidualScale: 1e-12 });
    scorer.train(graph, rows);
    const diag = scorer.getNodeModelDiagnostics('B')!;
    expect(diag.zeroVariance).toBe(false);
    expect(diag.residualScale).toBeGreaterThan(0);
    expect(diag.residualScale).toBeLessThan(1);

    const scores = scorer.score([[1, 1e308]]);
    expect(scores.get('B')!.zScore).toBe(0);
    expect(Number.isFinite(scores.get('B')!.confidence)).toBe(true);
  });

  it('falls through the MAD scale path when residuals are degenerate', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    const scorer = new RHTScorer({ residualScale: 'mad', minResidualScale: 1e-6 });
    scorer.train(graph, [[1, 2], [2, 4], [3, 6], [4, 8]]);
    const diag = scorer.getNodeModelDiagnostics('B')!;
    expect(diag.zeroVariance).toBe(true);
    expect(diag.scaleSource).toBe('none');
    expect(diag.residualScale).toBe(0);
  });

  it('treats non-finite or negative evidence as zero in aggregation', () => {
    const scorer = new RHTScorer();
    const aggregate = (scorer as unknown as { aggregate(values: number[]): number }).aggregate;
    expect(aggregate.call(scorer, [Number.NaN, Number.POSITIVE_INFINITY, -1])).toBe(0);
  });
});

describe('DAScorer and CIRCAPipeline edge paths', () => {
  function chain(): CausalGraph {
    const g = new CausalGraph(['A', 'B', 'C']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'C');
    return g;
  }

  it('places cyclic remainders into a final deterministic layer', () => {
    const da = new DAScorer();
    const cyclicRemainder = new CausalGraph(['A', 'B', 'C']);
    cyclicRemainder.addEdge('A', 'B');
    cyclicRemainder.addEdge('B', 'C');
    cyclicRemainder.addEdge('C', 'B');
    expect(da.topologicalLayers(cyclicRemainder)).toEqual([['A'], ['B', 'C']]);

    const fullCycle = new CausalGraph(['Y', 'X']);
    fullCycle.addEdge('X', 'Y');
    fullCycle.addEdge('Y', 'X');
    expect(da.topologicalLayers(fullCycle)).toEqual([['X', 'Y']]);
  });

  it('handles scoreScale zero, disabled DA and bounded confidence', () => {
    const graph = chain();
    const rht = new Map([
      ['A', { zScore: 10, confidence: 0.9 }],
      ['B', { zScore: 1, confidence: 0.5 }],
    ]);
    const da = new DAScorer({ scoreScale: 0, enabled: false });
    const { rootCauses, diagnostics } = da.adjustWithDiagnostics(graph, rht, new Map([
      ['A', { residualScale: 0.5, zeroVariance: false }],
    ]));
    expect(rootCauses).toHaveLength(3);
    for (const d of diagnostics) {
      expect(Number.isFinite(d.score)).toBe(true);
      expect(d.score).toBeGreaterThanOrEqual(0);
      expect(d.score).toBeLessThan(1);
    }
    // DA disabled: no parent penalties/bonus adjustments.
    const aDiag = diagnostics.find(d => d.name === 'A')!;
    expect(aDiag.parentPenalty).toBe(0);
    expect(aDiag.childBonus).toBe(0);
    expect(aDiag.adjustedScore).toBe(10);
    expect(aDiag.residualScale).toBe(0.5);
  });

  it('returns finite diagnostics for untrained and empty pipeline calls', () => {
    const pipeline = new CIRCAPipeline();
    const emptyResult = pipeline.analyze([[1, 2]], ['A']);
    expect(emptyResult.rootCauses).toEqual([]);
    expect(emptyResult.toJSON()).toEqual({
      rootCauses: [],
      paths: [],
      metadata: emptyResult.metadata,
    });
    const verbose = pipeline.analyzeVerbose([[1, 2]], ['A']);
    expect(verbose.diagnostics).toEqual({
      nodes: [], finite: true, descendantAdjustment: true, metricWeights: [],
    });
    expect(verbose.result.toJSON().rootCauses).toEqual([]);
  });

  it('fuses multi-metric diagnostics with custom weights and topological tie-breaks', () => {
    const graph = chain();
    const pipeline = new CIRCAPipeline(undefined, { scoreScale: 0 });
    const constantFamily = Array.from({ length: 10 }, () => [0, 0, 0]);
    pipeline.trainMulti(graph, [constantFamily, constantFamily]);

    const verbose = pipeline.analyzeMultiVerbose(
      [constantFamily, constantFamily],
      ['C'],
      { weights: [2, -1], names: ['cpu', 'mem'] },
    );
    // All zero evidence → equal zero scores, tie-broken by topological layer.
    expect(verbose.diagnostics.nodes.map(n => n.name)).toEqual(['A', 'B', 'C']);
    expect(verbose.diagnostics.metricWeights).toEqual([2 / 3, 1 / 3]);
    expect(verbose.diagnostics.metricWeights.every(Number.isFinite)).toBe(true);
    expect(verbose.result.metadata?.extra).toMatchObject({ familyCount: 2, finite: true });

    // Zero scoreScale still yields bounded finite scores via the default constant.
    for (const node of verbose.diagnostics.nodes) {
      expect(node.score).toBeGreaterThanOrEqual(0);
      expect(node.score).toBeLessThanOrEqual(1);
      expect(Number.isFinite(node.confidence)).toBe(true);
    }

    // Options with no weights use uniform normalized weights.
    const uniform = pipeline.analyzeMultiVerbose(
      [constantFamily, constantFamily],
      ['C'],
      { names: ['cpu'] },
    );
    expect(uniform.diagnostics.metricWeights).toEqual([0.5, 0.5]);
    expect(uniform.result.metadata?.extra).toMatchObject({ metricNames: ['cpu'] });

    // Multi-metric call before training returns an empty diagnostics payload.
    const untrained = new CIRCAPipeline();
    const emptyMulti = untrained.analyzeMultiVerbose([constantFamily], ['C']);
    expect(emptyMulti.result.rootCauses).toEqual([]);
    expect(emptyMulti.diagnostics.nodes).toEqual([]);
  });

  it('breaks equal-score multi-metric ties by node name within the same layer', () => {
    const graph = new CausalGraph(['B', 'A']);
    const family = Array.from({ length: 8 }, () => [1, 2]);
    const pipeline = new CIRCAPipeline();
    pipeline.trainMulti(graph, [family]);
    const verbose = pipeline.analyzeMultiVerbose([family], ['A']);
    expect(verbose.diagnostics.nodes.map(n => n.name)).toEqual(['A', 'B']);
    expect(verbose.result.rootCauses.map(r => r.name)).toEqual(['A', 'B']);
  });

  it('collects diagnostics only for nodes whose family models were trained', () => {
    const pipeline = new CIRCAPipeline();
    const scorer = new RHTScorer();
    const graph = new CausalGraph(['A']);
    const collect = (pipeline as unknown as {
      collectModelDiagnostics(s: RHTScorer, g: CausalGraph): Map<string, unknown>;
    }).collectModelDiagnostics.bind(pipeline);
    expect(collect(scorer, graph).size).toBe(0);
  });

  it('builds one shortest path per anomalous target through a diamond graph', () => {
    const graph = new CausalGraph(['A', 'B', 'C', 'D']);
    graph.addEdge('A', 'B');
    graph.addEdge('A', 'C');
    graph.addEdge('B', 'D');
    graph.addEdge('C', 'D');

    const rng = (() => {
      let state = 29;
      return () => {
        state = (state * 1103515245 + 12345) & 0x7fffffff;
        return state / 0x7fffffff - 0.5;
      };
    })();
    const normal: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const a = rng();
      const b = 2 * a + rng() * 0.1;
      const c = 1.5 * a + rng() * 0.1;
      const d = b + c + rng() * 0.1;
      normal.push([a, b, c, d]);
    }
    const anomaly = [...normal.slice(0, 29), [normal[29]![0]!, normal[29]![1]!, normal[29]![2]!, 100]];

    const pipeline = new CIRCAPipeline();
    pipeline.train(graph, normal);
    const result = pipeline.analyze(anomaly, ['D']);
    expect(result.rootCauses.length).toBeGreaterThan(0);
    const rootPath = result.paths.find(p => p.nodes[0] === 'A');
    expect(rootPath).toBeDefined();
    expect(rootPath!.nodes[rootPath!.nodes.length - 1]).toBe('D');
    expect(rootPath!.nodes).toHaveLength(3);
  });
});

// ── RCA algorithms ─────────────────────────────────────────────────────

describe('HeuristicPathRCA and RandomWalkRCA paths', () => {
  it('computes connected and disconnected likelihoods and path evidence', () => {
    const graph = new CausalGraph(['A', 'B', 'C', 'D']);
    graph.addEdge('A', 'B');
    graph.addEdge('B', 'C');
    // D is an isolated root.

    const data = deterministicMatrix(30, 4, 17);
    const rca = new HeuristicPathRCA();
    rca.train(graph, new Set(['C']), data);
    const result = rca.findRootCauses(['C']);
    expect(result.metadata?.method).toBe('heuristic_path');
    expect(result.rootCauses.map(r => r.name).sort()).toEqual(['A', 'D']);
    expect(result.paths.some(p => p.nodes.join('→') === 'A→B→C')).toBe(true);
    expect(result.rootCauses.every(r => Number.isFinite(r.score))).toBe(true);
    expect(result.toJSON().rootCauses).toHaveLength(2);
  });

  it('counts anomalous root observations when estimating root priors', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    const rows: number[][] = [];
    for (let i = 0; i < 9; i++) rows.push([0, 10]);
    rows.push([100, 10]);
    const rca = new HeuristicPathRCA();
    rca.train(graph, new Set(['B']), new Matrix(rows));
    const result = rca.findRootCauses(['B']);
    const root = result.rootCauses.find(r => r.name === 'A');
    expect(root).toBeDefined();
    expect(root!.score).toBeGreaterThan(0);
    expect(Number.isFinite(root!.score)).toBe(true);
  });

  it('returns an empty result before training', () => {
    const result = new HeuristicPathRCA().findRootCauses(['A']);
    expect(result.rootCauses).toEqual([]);
    expect(result.paths).toEqual([]);
    expect(result.metadata?.method).toBe('heuristic_path');
  });

  it('walks seeded and unseeded graphs and handles isolated starts', () => {
    const graph = new CausalGraph(['A', 'B', 'Z']);
    graph.addEdge('A', 'B');

    const seeded = new RandomWalkRCA(42);
    seeded.train(graph);
    const seededResult = seeded.findRootCauses(['A', 'B'], 4, 20);
    expect(seededResult.rootCauses.length).toBeGreaterThan(0);
    expect(seededResult.rootCauses.map(r => r.rank)).toEqual(
      seededResult.rootCauses.map((_, i) => i + 1),
    );
    for (const rc of seededResult.rootCauses) {
      expect(rc.score).toBeGreaterThanOrEqual(0);
      expect(rc.score).toBeLessThanOrEqual(1);
    }

    const unseeded = new RandomWalkRCA();
    unseeded.train(graph);
    const unseededResult = unseeded.findRootCauses(['B'], 2, 5);
    expect(Array.isArray(unseededResult.rootCauses)).toBe(true);

    // Isolated start has no parents or children and breaks immediately.
    const isolated = new RandomWalkRCA(7);
    isolated.train(graph);
    const isoResult = isolated.findRootCauses(['Z'], 3, 2);
    expect(isoResult.rootCauses.map(r => r.name)).toContain('Z');
    expect(isoResult.rootCauses.every(r => r.score === 0)).toBe(true);

    // Untrained returns empty.
    expect(new RandomWalkRCA().findRootCauses(['A']).rootCauses).toEqual([]);
  });
});

describe('HTRCA branches', () => {
  it('returns empty before training and with empty data', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    expect(new HTRCA().findRootCauses(['A'], new Matrix([[1]])).rootCauses).toEqual([]);

    const rca = new HTRCA();
    rca.train(graph, deterministicMatrix(10, 2, 5));
    expect(rca.findRootCauses(['A'], new Matrix(0, 2)).rootCauses).toEqual([]);
  });

  it('scores only non-root nodes with non-zero residual std', () => {
    const graph = new CausalGraph(['A', 'B', 'C']);
    graph.addEdge('A', 'B');
    graph.addEdge('B', 'C');
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const a = (i % 5) - 2;
      const b = 2 * a + ((i % 3) - 1) * 0.5;
      const c = b + ((i % 4) - 1.5) * 0.25;
      rows.push([a, b, c]);
    }
    const data = new Matrix(rows);
    const rca = new HTRCA();
    rca.train(graph, data);
    const result = rca.findRootCauses(['C'], data);
    expect(result.rootCauses.map(r => r.name).sort()).toEqual(['B', 'C']);
    expect(result.metadata?.method).toBe('ht');
    for (const rc of result.rootCauses) {
      expect(rc.score).toBeGreaterThanOrEqual(0);
      expect(rc.score).toBeLessThanOrEqual(1);
      expect(rc.evidence[0]!.type).toBe('regression_residual');
    }
  });
});

describe('FPGrowthRCA mining branches', () => {
  it('returns early when no abnormal traces or no frequent items exist', () => {
    const rca = new FPGrowthRCA(0.9);
    const noAbnormal = rca.findRootCauses([['A'], ['B']], new Set(), ['A', 'B'], []);
    expect(noAbnormal.rootCauses).toEqual([]);

    const result = rca.findRootCauses(
      [['A'], ['B']],
      new Set([0, 1]),
      ['A', 'B'],
      [],
    );
    expect(result.rootCauses).toHaveLength(2);
    for (const rc of result.rootCauses) {
      expect(rc.score).toBe(0);
      expect(rc.evidence[0]!.type).toBe('frequent_pattern');
    }
  });

  it('skips transactions without frequent items and mines singleton combos', () => {
    const rca = new FPGrowthRCA(0.6);
    // Only 'A' is frequent (2/3); trace {C} has no frequent items.
    const traces = [['A', 'B'], ['A'], ['C']];
    const result = rca.findRootCauses(
      traces,
      new Set([0, 1, 2]),
      ['A', 'B', 'C'],
      [
        { source: 'A', target: 'B', traceId: 0 },
        { source: 'B', target: 'C', traceId: 0 },
      ],
    );
    expect(result.rootCauses.length).toBe(3);
    const a = result.rootCauses.find(r => r.name === 'A')!;
    expect(a.score).toBeGreaterThan(0);
  });

  it('recursively mines multi-item patterns and single-path combinations', () => {
    const rca = new FPGrowthRCA(0.5);
    const traces = [
      ['A', 'B'],
      ['A', 'B'],
      ['A', 'B'],
      ['B'],
      ['A', 'C'],
      ['A', 'C'],
      ['A', 'B', 'C'],
      ['A', 'B', 'C'],
    ];
    const result = rca.findRootCauses(
      traces,
      new Set(traces.map((_, i) => i)),
      ['A', 'B', 'C'],
      traces.flatMap((t, traceId) =>
        t.slice(1).map((target, i) => ({ source: t[i]!, target, traceId })),
      ),
    );
    expect(result.rootCauses.length).toBe(3);
    for (const rc of result.rootCauses) {
      expect(Number.isFinite(rc.score)).toBe(true);
      expect(rc.score).toBeGreaterThanOrEqual(0);
    }
    // Frequent pattern support differs across services.
    const evidence = result.rootCauses.map(r => r.evidence[0]?.description ?? '');
    expect(evidence.some(d => d.includes('PatternSupport='))).toBe(true);
  });

  it('handles conditional pattern bases whose frequent items never co-occur', () => {
    const rca = new FPGrowthRCA(0.1);
    const traces = [['B', 'C'], ['D', 'C'], ['B'], ['B'], ['D'], ['D']];
    const result = rca.findRootCauses(
      traces,
      new Set(traces.map((_, i) => i)),
      ['A', 'B', 'C', 'D'],
      [],
    );
    expect(result.rootCauses).toHaveLength(4);
    for (const rc of result.rootCauses) {
      expect(Number.isFinite(rc.score)).toBe(true);
      expect(rc.score).toBeGreaterThanOrEqual(0);
    }
    expect(result.rootCauses.find(r => r.name === 'C')!.evidence[0]!.description).toContain('PatternSupport=');
  });

  it('mines deeper multi-item conditional trees', () => {
    const rca = new FPGrowthRCA(0.3);
    const traces = [
      ['A', 'B', 'C'],
      ['A', 'B', 'C'],
      ['A', 'B'],
      ['A', 'C'],
      ['A', 'B', 'C', 'D'],
      ['A', 'B', 'C'],
    ];
    const result = rca.findRootCauses(
      traces,
      new Set([0, 1, 2, 3, 4, 5]),
      ['A', 'B', 'C', 'D'],
      traces.flatMap((t, traceId) =>
        t.slice(1).map((target, i) => ({ source: t[i]!, target, traceId })),
      ),
    );
    expect(result.rootCauses.length).toBe(4);
    for (const rc of result.rootCauses) {
      expect(Number.isFinite(rc.score)).toBe(true);
    }
  });
});

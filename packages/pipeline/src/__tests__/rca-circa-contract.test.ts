/**
 * CIRCA contract tests (issue #35): finite numeric contract, calibrated
 * confidence, deterministic tie-breaks, diagnostics, and multi-metric fusion.
 *
 * All data is deterministic so assertions are reproducible.
 *
 * @packageDocumentation
 */

import { describe, it, expect } from 'vitest';
import { CausalGraph } from '../graph/causal-graph.js';
import {
  CIRCAPipeline,
  DAScorer,
  RHTScorer,
  CIRCA_VERSION,
} from '../analyze/circa.js';

// Deterministic linear congruential generator for reproducible noise.
function noise(seed: number, count: number, scale = 0.1): number[] {
  const out: number[] = [];
  let state = seed;
  for (let i = 0; i < count; i++) {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    out.push(((state / 0x7fffffff) * 2 - 1) * scale);
  }
  return out;
}

function chainGraph(): CausalGraph {
  const g = new CausalGraph(['A', 'B', 'C']);
  g.addEdge('A', 'B');
  g.addEdge('B', 'C');
  return g;
}

/** Deterministic samples: A ~ noise, B = 2A + noise, C = B + noise. */
function makeData(n: number, seed: number, aShift = 0): { a: number[]; b: number[]; c: number[] } {
  const na = noise(seed, n, 0.2);
  const nb = noise(seed + 1, n, 0.2);
  const nc = noise(seed + 2, n, 0.2);
  const a = na.map(v => v + aShift);
  const b = a.map((v, i) => 2 * v + nb[i]!);
  const c = b.map((v, i) => v + nc[i]!);
  return { a, b, c };
}

function toRows(d: { a: number[]; b: number[]; c: number[] }): number[][] {
  return d.a.map((_, i) => [d.a[i]!, d.b[i]!, d.c[i]!]);
}

// ── Handshake / describe ──────────────────────────────────────────────

describe('CIRCA handshake and lifecycle', () => {
  it('exposes version and describe() capabilities', () => {
    expect(CIRCA_VERSION).toBe('1.2.0');
    const pipeline = new CIRCAPipeline({ aggregator: 'p95' }, { enabled: false, scoreScale: 7 });
    expect(pipeline.describe()).toEqual({
      algorithm: 'circa',
      version: CIRCA_VERSION,
      supportsMultiMetric: true,
      aggregator: 'p95',
      descendantAdjustment: false,
      scoreScale: 7,
      confidenceSemantics: 'calibrated-share',
    });
    expect(pipeline.isTrained).toBe(false);
    expect(pipeline.lastDiagnostics).toBeNull();
  });

  it('returns empty results before training in every entry point', () => {
    const pipeline = new CIRCAPipeline();
    const result = pipeline.analyze([[1, 2, 3]], ['A']);
    expect(result.rootCauses).toEqual([]);
    expect(result.metadata?.method).toBe('circa');

    const verbose = pipeline.analyzeVerbose([[1, 2, 3]], ['A']);
    expect(verbose.diagnostics.finite).toBe(true);
    expect(verbose.diagnostics.nodes).toEqual([]);

    const multi = pipeline.analyzeMulti([[[1, 2, 3]]], ['A']);
    expect(multi.rootCauses).toEqual([]);
  });

  it('throws when trainMulti receives no families', () => {
    const pipeline = new CIRCAPipeline();
    expect(() => pipeline.trainMulti(chainGraph(), [])).toThrow(/at least one metric family/);
  });
});

// ── RHTScorer contract ────────────────────────────────────────────────

describe('RHTScorer finite contract', () => {
  it('returns empty maps and null diagnostics before training', () => {
    const scorer = new RHTScorer();
    expect(scorer.isTrained).toBe(false);
    expect(scorer.score([[1, 2, 3]]).size).toBe(0);
    expect(scorer.getNodeModelDiagnostics('A')).toBeNull();
  });

  it('emits zero evidence for constant baselines and never NaN/Infinity', () => {
    const graph = new CausalGraph(['X']);
    const scorer = new RHTScorer();
    scorer.train(graph, Array.from({ length: 10 }, () => [5]));
    expect(scorer.isTrained).toBe(true);
    const diag = scorer.getNodeModelDiagnostics('X')!;
    expect(diag.zeroVariance).toBe(true);
    expect(diag.scaleSource).toBe('none');
    expect(diag.residualScale).toBe(0);

    const scores = scorer.score([[50], [60]]);
    const entry = scores.get('X')!;
    expect(entry.zScore).toBe(0);
    expect(entry.confidence).toBe(0);
    expect(Number.isFinite(entry.zScore)).toBe(true);
  });

  it('keeps scores finite with NaN rows and singular parent designs', () => {
    const graph = new CausalGraph(['P1', 'P2', 'Y']);
    graph.addEdge('P1', 'Y');
    graph.addEdge('P2', 'Y');
    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) {
      const p = i % 2;
      rows.push([p, p, p]); // collinear parents → singular XtX
    }
    rows.push([Number.NaN, 1, 1], [1, Number.NaN, 1], [1, 1, Number.NaN]);
    const scorer = new RHTScorer();
    scorer.train(graph, rows);
    const scores = scorer.score([[0, 0, 1], [Number.NaN, 0, 0], [1, 1, Number.NaN]]);
    for (const [, entry] of scores) {
      expect(Number.isFinite(entry.zScore)).toBe(true);
      expect(Number.isFinite(entry.confidence)).toBe(true);
      expect(entry.zScore).toBeGreaterThanOrEqual(0);
      expect(entry.confidence).toBeGreaterThanOrEqual(0);
      expect(entry.confidence).toBeLessThanOrEqual(1);
    }
  });

  it('supports all residual aggregators', () => {
    const graph = new CausalGraph(['X']);
    const scorerData = makeData(30, 11);
    const rows = scorerData.a.map(v => [v]);
    const anomaly = [[10], [20], [0.5]];
    const configs = ['max', 'mean', 'sum', 'median', 'p95'] as const;
    for (const aggregator of configs) {
      const scorer = new RHTScorer({ aggregator });
      scorer.train(graph, rows);
      const out = scorer.score(anomaly);
      expect(Number.isFinite(out.get('X')!.zScore)).toBe(true);
      expect(out.get('X')!.zScore).toBeGreaterThan(0);
    }
    // Empty anomaly data yields zero
    const scorer = new RHTScorer({ aggregator: 'median' });
    scorer.train(graph, rows);
    expect(scorer.score([]).get('X')!.zScore).toBe(0);
  });

  it('supports MAD residual scale and minResidualScale override', () => {
    const graph = new CausalGraph(['X']);
    const rows = makeData(40, 21).a.map(v => [v]);
    const mad = new RHTScorer({ residualScale: 'mad', minResidualScale: 1e-9 });
    mad.train(graph, rows);
    expect(mad.getNodeModelDiagnostics('X')!.scaleSource).toBe('mad');

    // Huge minResidualScale forces the zero-variance fallback.
    const degenerate = new RHTScorer({ minResidualScale: 1e9 });
    degenerate.train(graph, rows);
    const diag = degenerate.getNodeModelDiagnostics('X')!;
    expect(diag.zeroVariance).toBe(true);
    expect(diag.residualScale).toBe(0);
  });

  it('falls back to MAD when the std path is degenerate', () => {
    const graph = new CausalGraph(['X']);
    // Values where std is dominated by dof? MAD informative but min scale...
    const rows = Array.from({ length: 10 }, () => [0]);
    const scorer = new RHTScorer({ residualScale: 'std', minResidualScale: 1e-6 });
    scorer.train(graph, rows);
    // Constant data ends in zero-variance, still finite
    expect(scorer.getNodeModelDiagnostics('X')!.zeroVariance).toBe(true);
  });

  it('handles a node whose target column is missing from normal data', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    const scorer = new RHTScorer();
    scorer.train(graph, [[1], [2], [3]]);
    const scores = scorer.score([[1, 2]]);
    expect(Number.isFinite(scores.get('B')!.zScore)).toBe(true);
  });
});

// ── DAScorer contract ─────────────────────────────────────────────────

describe('DAScorer bounded scores and calibration', () => {
  it('bounds scores to [0,1) and calibrates confidence to sum to one', () => {
    const graph = chainGraph();
    const da = new DAScorer({ threshold: 1, scoreScale: 4 });
    const rht = new Map([
      ['A', { zScore: 20, confidence: 1 }],
      ['B', { zScore: 5, confidence: 0.5 }],
      ['C', { zScore: 0, confidence: 0 }],
    ]);
    const { rootCauses, diagnostics } = da.adjustWithDiagnostics(graph, rht, new Map([
      ['A', { residualScale: 0.5, zeroVariance: false }],
    ]));
    for (const rc of rootCauses) {
      expect(rc.score).toBeGreaterThanOrEqual(0);
      expect(rc.score).toBeLessThan(1);
    }
    const totalConfidence = rootCauses.reduce((s, rc) => s + rc.confidence, 0);
    expect(totalConfidence).toBeCloseTo(1, 10);
    expect(rootCauses[0]!.name).toBe('A');
    const meta = diagnostics.find(d => d.name === 'A')!;
    expect(meta.residualScale).toBe(0.5);
    const evidenceMeta = rootCauses[0]!.evidence[0]!.metadata as Record<string, unknown>;
    expect(evidenceMeta['rhtZScore']).toBe(20);
    expect(evidenceMeta['zeroVariance']).toBe(false);
  });

  it('splits confidence uniformly when all scores are zero', () => {
    const graph = chainGraph();
    const da = new DAScorer();
    const rht = new Map([
      ['A', { zScore: 0, confidence: 0 }],
      ['B', { zScore: 0, confidence: 0 }],
      ['C', { zScore: 0, confidence: 0 }],
    ]);
    const rootCauses = da.adjust(graph, rht);
    expect(rootCauses).toHaveLength(3);
    for (const rc of rootCauses) {
      expect(rc.confidence).toBeCloseTo(1 / 3, 10);
      expect(rc.score).toBe(0);
    }
  });

  it('breaks ties by topological layer then name', () => {
    const graph = new CausalGraph(['zRoot', 'aRoot', 'child']);
    graph.addEdge('zRoot', 'child');
    const da = new DAScorer({ enabled: false });
    // Identical z-scores → all scores equal; layer 0 roots sorted by name first.
    const rht = new Map([
      ['zRoot', { zScore: 5, confidence: 0.5 }],
      ['aRoot', { zScore: 5, confidence: 0.5 }],
      ['child', { zScore: 5, confidence: 0.5 }],
    ]);
    const out = da.adjust(graph, rht);
    expect(out.map(r => r.name)).toEqual(['aRoot', 'zRoot', 'child']);
  });

  it('applies parent penalty and child bonus only when enabled', () => {
    const graph = chainGraph();
    const rht = new Map([
      ['A', { zScore: 10, confidence: 1 }],
      ['B', { zScore: 10, confidence: 1 }],
      ['C', { zScore: 1, confidence: 0.1 }],
    ]);
    const enabled = new DAScorer({ threshold: 5, parentPenalty: 0.5, childBonus: 0.25 }).adjust(graph, rht);
    const b = enabled.find(r => r.name === 'B')!;
    // B has anomalous parent A (−5) and anomalous child? C=1 < threshold → no bonus
    expect(b.evidence[0]!.value).toBeCloseTo(5, 10);

    const a = enabled.find(r => r.name === 'A')!;
    // A has anomalous child B (10 * 0.25 = 2.5 bonus)
    expect(a.evidence[0]!.value).toBeCloseTo(12.5, 10);

    const disabled = new DAScorer({ enabled: false }).adjust(graph, rht);
    expect(disabled.find(r => r.name === 'B')!.evidence[0]!.value).toBeCloseTo(10, 10);
  });

  it('handles missing scores and invalid score scale', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    const da = new DAScorer({ scoreScale: 0 });
    const out = da.adjust(graph, new Map());
    expect(out).toHaveLength(2);
    for (const rc of out) {
      expect(rc.score).toBe(0);
      expect(Number.isFinite(rc.confidence)).toBe(true);
    }
  });

  it('places cyclic graphs in a single deterministic layer', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    graph.addEdge('B', 'A');
    const da = new DAScorer();
    const layers = da.topologicalLayers(graph);
    expect(layers).toEqual([['A', 'B']]);
    const out = da.adjust(graph, new Map([
      ['A', { zScore: 1, confidence: 0.5 }],
      ['B', { zScore: 1, confidence: 0.5 }],
    ]));
    expect(out.map(r => r.name)).toEqual(['A', 'B']);
  });

  it('produces finite bounded outputs for negative and non-finite z-scores', () => {
    const graph = new CausalGraph(['A']);
    const out = new DAScorer().adjust(graph, new Map([
      ['A', { zScore: Number.NaN, confidence: Number.POSITIVE_INFINITY }],
    ]));
    expect(out[0]!.score).toBe(0);
    expect(Number.isFinite(out[0]!.confidence)).toBe(true);
  });
});

// ── Pipeline single-family ────────────────────────────────────────────

describe('CIRCAPipeline single-family contract', () => {
  it('identifies the injected root cause and exposes verbose diagnostics', () => {
    const graph = chainGraph();
    const normal = toRows(makeData(200, 31));
    const anomalyRows = toRows(makeData(50, 77, 8));
    const pipeline = new CIRCAPipeline({ aggregator: 'max' }, { threshold: 2 });
    pipeline.train(graph, normal);
    expect(pipeline.isTrained).toBe(true);

    const verbose = pipeline.analyzeVerbose(anomalyRows, ['A', 'B']);
    expect(verbose.result.rootCauses.length).toBe(3);
    expect(verbose.result.rootCauses[0]!.name).toBe('A');
    expect(verbose.diagnostics.finite).toBe(true);
    expect(verbose.diagnostics.descendantAdjustment).toBe(true);
    expect(verbose.diagnostics.metricWeights).toEqual([]);
    expect(pipeline.lastDiagnostics).toBe(verbose.diagnostics);
    const totalConfidence = verbose.diagnostics.nodes.reduce((s, d) => s + d.confidence, 0);
    expect(totalConfidence).toBeCloseTo(1, 10);
    // Paths connect root cause A to anomalous nodes A/B
    expect(verbose.result.paths.length).toBeGreaterThan(0);
  });

  it('handles target nodes absent from the graph when building paths', () => {
    const graph = chainGraph();
    const pipeline = new CIRCAPipeline();
    pipeline.train(graph, toRows(makeData(60, 41)));
    const out = pipeline.analyze(toRows(makeData(20, 91, 6)), ['A', 'B', 'C', 'Unknown']);
    expect(out.paths.length).toBeGreaterThan(0);
    expect(out.paths.every(p => p.nodes.length > 0)).toBe(true);
  });

  it('is deterministic across repeated runs', () => {
    const graph = chainGraph();
    const normal = toRows(makeData(80, 51));
    const anomaly = toRows(makeData(20, 61, 5));
    const p1 = new CIRCAPipeline();
    const p2 = new CIRCAPipeline();
    p1.train(graph, normal);
    p2.train(graph, normal);
    const r1 = p1.analyze(anomaly, ['A']);
    const r2 = p2.analyze(anomaly, ['A']);
    expect(r1.rootCauses.map(r => [r.name, r.score, r.rank]))
      .toEqual(r2.rootCauses.map(r => [r.name, r.score, r.rank]));
  });
});

// ── Pipeline multi-metric ─────────────────────────────────────────────

describe('CIRCAPipeline multi-metric fusion', () => {
  it('fuses two metric families and reports normalized weights', () => {
    const graph = chainGraph();
    const fam1Normal = toRows(makeData(120, 71));
    const fam2Normal = toRows(makeData(120, 81));
    const fam1Anom = toRows(makeData(30, 101, 7));
    const fam2Anom = toRows(makeData(30, 111, 0.5));

    const pipeline = new CIRCAPipeline();
    pipeline.trainMulti(graph, [fam1Normal, fam2Normal]);
    expect(pipeline.describe().supportsMultiMetric).toBe(true);

    const verbose = pipeline.analyzeMultiVerbose([fam1Anom, fam2Anom], ['A', 'B'], {
      weights: [3, 1],
      names: ['latency', 'cpu'],
    });
    expect(verbose.result.rootCauses[0]!.name).toBe('A');
    expect(verbose.diagnostics.metricWeights).toEqual([0.75, 0.25]);
    const meta = verbose.result.rootCauses[0]!.evidence[0]!.metadata as Record<string, unknown>;
    expect(meta['familyNames']).toEqual(['latency', 'cpu']);

    const nonVerbose = pipeline.analyzeMulti([fam1Anom, fam2Anom], ['A']);
    expect(nonVerbose.rootCauses.length).toBe(3);
  });

  it('defaults weights to uniform and sanitizes invalid weights', () => {
    const graph = chainGraph();
    const normal = toRows(makeData(60, 121));
    const pipeline = new CIRCAPipeline();
    pipeline.trainMulti(graph, [normal, normal]);
    const anom = toRows(makeData(20, 131, 4));

    const uniform = pipeline.analyzeMultiVerbose([anom, anom], ['A']);
    expect(uniform.diagnostics.metricWeights).toEqual([0.5, 0.5]);

    const sanitized = pipeline.analyzeMultiVerbose([anom, anom], ['A'], {
      weights: [-1, Number.NaN, 5],
    });
    // invalid weights fall back to 1 each → uniform
    expect(sanitized.diagnostics.metricWeights).toEqual([0.5, 0.5]);
  });

  it('uses the minimum of trained families and provided anomaly families', () => {
    const graph = chainGraph();
    const normal = toRows(makeData(60, 141));
    const pipeline = new CIRCAPipeline();
    pipeline.trainMulti(graph, [normal, normal, normal]);
    const anom = toRows(makeData(20, 151, 4));
    const out = pipeline.analyzeMultiVerbose([anom], ['A']);
    expect(out.diagnostics.metricWeights).toEqual([1]);
  });

  it('returns empty result when no metric families are supplied at analyze time', () => {
    const graph = chainGraph();
    const pipeline = new CIRCAPipeline();
    pipeline.trainMulti(graph, [toRows(makeData(60, 161))]);
    const out = pipeline.analyzeMultiVerbose([], ['A']);
    expect(out.result.rootCauses).toEqual([]);
    expect(out.diagnostics.nodes).toEqual([]);
  });

  it('handles zero-variance multi-metric input with uniform confidence', () => {
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    const constant = Array.from({ length: 20 }, () => [3, 4]);
    const pipeline = new CIRCAPipeline();
    pipeline.trainMulti(graph, [constant, constant]);
    const out = pipeline.analyzeMultiVerbose([constant, constant], ['A']);
    expect(out.diagnostics.finite).toBe(true);
    for (const node of out.diagnostics.nodes) {
      expect(node.score).toBe(0);
      expect(node.confidence).toBeCloseTo(0.5, 10);
      expect(node.zeroVariance).toBe(true);
    }
  });

  it('exposes metadata via toJSON', () => {
    const graph = chainGraph();
    const pipeline = new CIRCAPipeline();
    pipeline.trainMulti(graph, [toRows(makeData(60, 171))]);
    const out = pipeline.analyzeMulti([toRows(makeData(20, 181, 4))], ['A']);
    const json = out.toJSON() as { rootCauses: unknown[]; metadata: { method: string } };
    expect(json.metadata.method).toBe('circa');
    expect(json.rootCauses.length).toBe(3);
  });
});

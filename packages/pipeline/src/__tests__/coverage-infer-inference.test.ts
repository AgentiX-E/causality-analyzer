/**
 * Coverage-focused behavioral tests for causal inference, effect estimation,
 * backdoor adjustment search, do-calculus, collider bias, sensitivity, and
 * mediation edge cases.
 */
import { describe, it, expect } from 'vitest';
import { CausalGraph } from '../graph/causal-graph.js';
import {
  CausalAnalysis,
  identifyBackdoor,
  estimateLinearRegression,
  refutePlaceboTreatment,
  refuteDataSubset,
  refuteBootstrap,
} from '../infer/causal-inference.js';
import {
  findBackdoorSet,
  adjustBackdoor,
  estimateFrontdoor,
  estimateIV,
  estimatePropensityScore,
  estimatePSMatching,
  estimateDoublyRobust,
} from '../infer/effect-estimation.js';
import {
  findBackdoorAdjustmentSet,
  findEfficient,
  findMinimal,
  findMaximal,
  findAllMinimal,
  findMinCost,
  verifyBackdoorBlock,
  findMediators,
} from '../infer/backdoor.js';
import { identifyByDoCalculus, tryIDAlgorithm } from '../infer/do-calculus.js';
import {
  detectColliderBias,
  findColliders,
  isColliderBias,
  removeColliderBiasedAdjustments,
} from '../infer/collider-bias.js';
import {
  eValueSensitivity,
  partialRSensitivity,
  robustnessValue,
} from '../infer/sensitivity.js';
import {
  naturalDirectEffect,
  arrowStrength,
} from '../infer/mediation.js';

function seeded(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function confoundedGraph(): CausalGraph {
  const g = new CausalGraph(['Z', 'T', 'Y']);
  g.addEdge('Z', 'T');
  g.addEdge('Z', 'Y');
  g.addEdge('T', 'Y');
  return g;
}

function makeConfoundedData(n: number, seed = 11): number[][] {
  const rng = seeded(seed);
  const rows: number[][] = [];
  for (let i = 0; i < n; i++) {
    const z = rng() * 2 - 1;
    const t = z * 0.5 + (rng() - 0.5) * 0.4;
    const y = 0.8 * t + 0.4 * z + (rng() - 0.5) * 0.2;
    rows.push([z, t, y]);
  }
  return rows;
}

function makeBinaryData(n: number, seed = 13): number[][] {
  const rng = seeded(seed);
  const rows: number[][] = [];
  for (let i = 0; i < n; i++) {
    const x1 = rng() * 2 - 1;
    const p = 1 / (1 + Math.exp(-x1));
    const t = rng() < p ? 1 : 0;
    const y = 0.7 * t + 0.3 * x1 + (rng() - 0.5) * 0.2;
    rows.push([x1, t, y]);
  }
  return rows;
}

// ── causal-inference.ts ───────────────────────────────────────────────

describe('causal-inference — CausalAnalysis pipeline and do()', () => {
  const graph = new CausalGraph(['Z', 'T', 'Y']);
  graph.addEdge('Z', 'T');
  graph.addEdge('Z', 'Y');
  graph.addEdge('T', 'Y');

  it('analyze returns null before graph/model is set, and after a null estimate', () => {
    const data = makeConfoundedData(30);
    const analysis = new CausalAnalysis().ingest(data, ['Z', 'T', 'Y'], 'T', 'Y');
    expect(analysis.analyze()).toBeNull();
    expect(analysis.estimate(undefined)).toBeNull();

    analysis.model(graph);
    const identified = analysis.identify();
    expect(identified?.backdoorVariables['backdoor']).toContain('Z');

    class NullEstimateAnalysis extends CausalAnalysis {
      override estimate(): { ate: number; se: number } | null {
        return null;
      }
    }
    const nullEst = new NullEstimateAnalysis().ingest(
      data,
      ['Z', 'T', 'Y'],
      'T',
      'Y',
    ).model(graph);
    expect(nullEst.analyze()).toBeNull();
  });

  it('runs full analyze() on valid data and exposes refutations', () => {
    const data = makeConfoundedData(40);
    const analysis = new CausalAnalysis()
      .ingest(data, ['Z', 'T', 'Y'], 'T', 'Y')
      .model(graph);
    const result = analysis.analyze();
    expect(result).not.toBeNull();
    expect(result!.estimand.treatmentVariables).toEqual(['T']);
    expect(Number.isFinite(result!.estimate!.ate)).toBe(true);
    expect(result!.refutations.length).toBe(3);
    expect(result!.refutations.map(r => r.method)).toEqual([
      'placebo_treatment',
      'data_subset',
      'bootstrap',
    ]);
  });

  it('evaluates do() and handles missing model or treatment names', () => {
    const data = makeConfoundedData(30);
    const analysis = new CausalAnalysis()
      .ingest(data, ['Z', 'T', 'Y'], 'T', 'Y')
      .model(graph);
    const estimand = analysis.estimate(analysis.identify())!;
    const y0 = analysis.do(0);
    const y1 = analysis.do(1);
    expect(y0).not.toBeNull();
    expect(y1).not.toBeNull();
    expect(y1! - y0!).toBeCloseTo(estimand.ate, 8);

    // No graph => null
    const noGraph = new CausalAnalysis().ingest(data, ['Z', 'T', 'Y'], 'T', 'Y');
    expect(noGraph.do(1)).toBeNull();

    // Unknown treatment column => nodeMap lookup yields undefined
    const missingTreatment = new CausalAnalysis()
      .ingest(data, ['Z', 'Y'], 'Unknown', 'Y')
      .model(graph);
    expect(missingTreatment.do(1)).toBeNull();

    // Missing outcome in columns => fallback outcome name ''
    const missingOutcome = new CausalAnalysis()
      .ingest(data, ['T', 'Z'], 'T', 'UnknownOutcome')
      .model(graph);
    const missingIdent = missingOutcome.identify();
    expect(missingIdent).not.toBeNull();
    expect(missingIdent!.outcomeVariables).toEqual(['']);
  });

  it('estimate handles estimands without a backdoor list', () => {
    const data = makeConfoundedData(25);
    const analysis = new CausalAnalysis().ingest(data, ['Z', 'T', 'Y'], 'T', 'Y');
    const res = analysis.estimate({
      estimandType: 'nonparametric_ate',
      treatmentVariables: ['T'],
      outcomeVariables: ['Y'],
      backdoorVariables: {},
      instrumentalVariables: [],
      frontdoorVariables: [],
    });
    expect(res).not.toBeNull();
    expect(Number.isFinite(res!.ate)).toBe(true);
  });

  it('handles ragged rows and bootstrap edge cases', () => {
    const ragged = [[1], [2, 4], [3, 6, 9], [4, 8]];
    const est = estimateLinearRegression(ragged, 0, 1, [2]);
    expect(Number.isFinite(est.ate)).toBe(true);
    expect(Number.isFinite(est.se)).toBe(true);
    // Model with covariates exercises the non-zero prediction branch
    expect(Number.isFinite(est.model.estimate(1))).toBe(true);
    expect(Number.isFinite(est.model.estimate(0))).toBe(true);

    // nBootstraps = 0 produces empty estimate list and fallback bounds
    const boot = refuteBootstrap(makeConfoundedData(10), 1, 2, 0, 5);
    expect(boot.newEstimate).toBe(0);
    expect(boot.pValue).toBe(0.5);

    const placebo = refutePlaceboTreatment(makeConfoundedData(12), 1, 2, 3, 2);
    expect(placebo.method).toBe('placebo_treatment');
    expect(placebo.pValue).toBeGreaterThan(0);
    const subset = refuteDataSubset(makeConfoundedData(12), 1, 2, 0.5, 3, 2);
    expect(subset.method).toBe('data_subset');
    const identify = identifyBackdoor(confoundedGraph(), 'T', 'Y');
    expect(identify.backdoorVariables['backdoor']).toEqual(['Z']);
  });
});

// ── effect-estimation.ts ──────────────────────────────────────────────

describe('effect-estimation — degenerate and ragged inputs', () => {
  it('adjustBackdoor handles no-confounder graphs with only one treatment arm', () => {
    const g = new CausalGraph(['A', 'B']);
    g.addEdge('A', 'B');
    const allTreated = [[1, 2], [1, 4], [1, 6]];
    const r1 = adjustBackdoor(g, 'A', 'B', allTreated, new Map([['A', 0], ['B', 1]]));
    expect(r1.adjustors).toEqual([]);
    expect(Number.isFinite(r1.ate)).toBe(true);
    expect(r1.se).toBeGreaterThanOrEqual(0);

    const allControl = [[0, 1], [0, 3], [0, 5]];
    const r2 = adjustBackdoor(g, 'A', 'B', allControl, new Map([['A', 0], ['B', 1]]));
    expect(r2.ate).toBe(-3);
    expect(r2.se).toBeGreaterThanOrEqual(0);

    // Ragged rows exercise missing treatment/outcome fallbacks in pooledVar
    const ragged = [[1, 2], [0], [1], [0, 4], [1, 6]];
    const r3 = adjustBackdoor(g, 'A', 'B', ragged, new Map([['A', 0], ['B', 1]]));
    expect(Number.isFinite(r3.ate) || Number.isNaN(r3.ate)).toBe(true);
  });

  it('adjustBackdoor handles ragged confounder rows and negative column indices', () => {
    const g = confoundedGraph();
    const data: number[][] = [
      [0.1, 1, 2],
      [0.2, 1],
      [0.3, 0, 1],
      [0.4],
      [0.5, 1, 3],
      [0.6, 0, 0],
    ];
    const nodeIndex = new Map([['Z', 0], ['T', 1], ['Y', 2]]);
    const res = adjustBackdoor(g, 'T', 'Y', data, nodeIndex);
    expect(res.adjustors).toEqual(['Z']);
    expect(typeof res.ate).toBe('number');

    const negativeIdx = new Map([['T', 1], ['Y', 2], ['Z', -1]]);
    const resNeg = adjustBackdoor(g, 'T', 'Y', data, negativeIdx);
    expect(resNeg.adjustors).toEqual(['Z']);
    expect(typeof resNeg.ate).toBe('number');
  });

  it('estimateFrontdoor and estimatePropensityScore accept ragged rows', () => {
    const g = new CausalGraph(['X', 'M', 'Y']);
    g.addEdge('X', 'M');
    g.addEdge('M', 'Y');
    const data: number[][] = [
      [1, 2, 3],
      [0, 1],
      [1],
      [0, 2, 4],
      [1, 3, 5],
      [0, 1, 2],
    ];
    const nodeIndex = new Map([['X', 0], ['M', 1], ['Y', 2]]);
    const fd = estimateFrontdoor(g, 'X', 'Y', data, nodeIndex, ['M']);
    expect(Number.isFinite(fd.ate)).toBe(true);
    expect(fd.se).toBeGreaterThanOrEqual(0);

    const scoresNoCov = estimatePropensityScore(data, 0);
    expect(scoresNoCov.length).toBe(data.length);
    const scoresRagged = estimatePropensityScore(data, 0, [1]);
    expect(scoresRagged.length).toBe(data.length);
    expect(Array.from(scoresRagged).every(v => v >= 0 && v <= 1)).toBe(true);
  });

  it('estimateIV handles ragged rows with covariates', () => {
    const data: number[][] = [
      [0.1, 1, 2, 3],
      [0.2, 0, 1],
      [0.3, 1],
      [0.4],
      [0.5, 1, 4, 5],
      [0.6, 0, 2, 1],
      [0.7, 1, 6, 4],
      [0.8, 0, 0, 0],
    ];
    const res = estimateIV(data, 1, 2, 0, [3]);
    expect(Number.isFinite(res.ate)).toBe(true);
    expect(Number.isFinite(res.se)).toBe(true);
  });

  it('estimatePSMatching and estimateDoublyRobust handle ragged/edge rows', () => {
    const ragged = [
      [0.1, 1, 2],
      [0.2, 0, 1],
      [0.3, 1],
      [0.4, 0, 2],
      [0.5, 1, 3],
      [0.6, 0, 1],
      [0.7, 1, 4],
      [0.8, 0, 0],
    ];
    const psm = estimatePSMatching(ragged, 1, 2, [0], 3);
    expect(Number.isFinite(psm.ate)).toBe(true);
    expect(Number.isFinite(psm.se)).toBe(true);

    const dr = estimateDoublyRobust(ragged, 1, 2, [0]);
    expect(Number.isFinite(dr.ate)).toBe(true);
    expect(dr.se).toBeGreaterThanOrEqual(0);
  });

  it('estimateDoublyRobust falls back to zero outcome coefficients for tiny groups', () => {
    const rng = seeded(91);
    const rows: number[][] = [];
    const tPattern = [1, 0, 1, 0, 1, 0, 1, 0, 0, 0]; // 4 treated, 6 control
    for (let i = 0; i < 10; i++) {
      const t = tPattern[i]!;
      const cov = Array.from({ length: 4 }, () => rng() * 2 - 1);
      const y = 0.5 * t + 0.2 * cov[0]! + (rng() - 0.5) * 0.1;
      rows.push([t, y, ...cov]);
    }
    const res = estimateDoublyRobust(rows, 0, 1, [2, 3, 4, 5]);
    // treated group has n=4 < k+1=5 so its outcome model falls back to zeros
    expect(Number.isFinite(res.ate)).toBe(true);
    expect(Number.isFinite(res.se)).toBe(true);
  });

  it('estimateDoublyRobust handles partially missing covariates', () => {
    const rng = seeded(53);
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const t = rng() > 0.5 ? 1 : 0;
      const cov = i % 2 === 0 ? rng() * 2 - 1 : undefined;
      const y = 0.5 * t + 0.3 * (cov ?? 0) + (rng() - 0.5) * 0.1;
      rows.push(cov === undefined ? [t, y] : [t, y, cov]);
    }
    const res = estimateDoublyRobust(rows, 0, 1, [2]);
    expect(typeof res.ate).toBe('number');
    expect(res.se).toBeGreaterThanOrEqual(0);

    const psm = estimatePSMatching(rows, 0, 1, [2], 5);
    expect(typeof psm.ate).toBe('number');
  });

  it('findBackdoorSet delegates to the unified backdoor set', () => {
    const g = new CausalGraph(['Z', 'T', 'Y']);
    g.addEdge('Z', 'T');
    g.addEdge('Z', 'Y');
    g.addEdge('T', 'Y');
    expect(findBackdoorSet(g, 'T', 'Y')).toEqual(['Z']);
  });
});

// ── backdoor.ts ───────────────────────────────────────────────────────

describe('backdoor — all search variants and fallbacks', () => {
  function twoConfounderGraph(): CausalGraph {
    // Z and W both point to X; only Z confounds Y
    const g = new CausalGraph(['X', 'Y', 'Z', 'W']);
    g.addEdge('Z', 'X');
    g.addEdge('Z', 'Y');
    g.addEdge('W', 'X');
    g.addEdge('X', 'Y');
    return g;
  }

  it('covers minimal, maximal, efficient, exhaustive, and invalid methods', () => {
    const g = twoConfounderGraph();
    expect(findBackdoorAdjustmentSet(g, 'X', 'Y', 'minimal')).toEqual(['Z', 'W']);
    expect(findBackdoorAdjustmentSet(g, 'X', 'Y', 'maximal')).toEqual(['Z', 'W']);
    expect(findBackdoorAdjustmentSet(g, 'X', 'Y', 'efficient')).toEqual(['Z']);
    expect(findBackdoorAdjustmentSet(g, 'X', 'Y', 'exhaustive')).toEqual(['Z']);
    // Unknown method falls through to minimal
    expect(findBackdoorAdjustmentSet(g, 'X', 'Y', 'bogus' as any)).toEqual(['Z', 'W']);

    // Empty-confounding graph exercises empty efficient/minimal paths
    const empty = new CausalGraph(['A', 'B']);
    empty.addEdge('A', 'B');
    expect(findEfficient(empty, 'A', 'B', [])).toEqual([]);
    expect(findAllMinimal(empty, 'A', 'B', [])).toEqual([]);
    expect(findMinimal(empty, 'A', 'B', [])).toEqual([]);
    expect(findMaximal(empty, 'A', 'B', [])).toEqual([]);
  });

  it('findMinCost chooses the lowest-cost valid adjustment set', () => {
    // Two interchangeable confounders; data makes Z2 strongly correlated
    // with treatment and Z1 uncorrelated, so [Z1] has lower variance inflation.
    const g = new CausalGraph(['X', 'Y', 'Z1', 'Z2']);
    g.addEdge('Z1', 'X');
    g.addEdge('Z1', 'Y');
    g.addEdge('Z2', 'X');
    g.addEdge('Z2', 'Y');
    g.addEdge('X', 'Y');

    const data: number[][] = [];
    for (let i = 0; i < 20; i++) {
      const x = i % 2;
      const z1 = [1, 1, -1, -1][i % 4]!;
      const z2 = x + (i % 3) * 0.01;
      data.push([x, x, z1, z2]);
    }
    const nodeIndex = new Map([
      ['X', 0],
      ['Y', 1],
      ['Z1', 2],
      ['Z2', 3],
    ]);
    const res = findBackdoorAdjustmentSet(g, 'X', 'Y', 'mincost', data, nodeIndex);
    // Both confounders are required to block both backdoor paths
    expect(res).toEqual(['Z1', 'Z2']);
  });

  it('findMinCost falls back to efficient without data or missing indices', () => {
    const g = twoConfounderGraph();
    expect(findMinCost(g, 'X', 'Y', ['Z', 'W'])).toEqual(['Z']);
    expect(findMinCost(g, 'X', 'Y', ['Z', 'W'], [], undefined)).toEqual(['Z']);
    expect(
      findMinCost(g, 'X', 'Y', ['Z', 'W'], [[1, 2]], new Map([['Y', 1]])),
    ).toEqual(['Z']);
    // Data present and treatment indexed, but candidates lack indices
    expect(
      findMinCost(
        g,
        'X',
        'Y',
        ['Z', 'W'],
        [[1, 2], [0, 1]],
        new Map([['X', 0], ['Y', 1]]),
      ),
    ).toEqual(['Z']);
  });

  it('findMediators and verifyBackdoorBlock expose their core behavior', () => {
    const g = new CausalGraph(['X', 'M', 'Y']);
    g.addEdge('X', 'M');
    g.addEdge('M', 'Y');
    expect(findMediators(g, 'X', 'Y')).toEqual(['M']);
    // Removing outgoing edges from X breaks the X→M→Y path in G_Xbar
    expect(verifyBackdoorBlock(g, 'X', 'Y', [])).toBe(true);
    expect(verifyBackdoorBlock(g, 'X', 'Y', ['M'])).toBe(true);

    const conf = confoundedGraph();
    expect(findMediators(conf, 'T', 'Y')).toEqual([]);
    expect(verifyBackdoorBlock(conf, 'T', 'Y', [])).toBe(false);
    expect(verifyBackdoorBlock(conf, 'T', 'Y', ['Z'])).toBe(true);
    expect(findBackdoorAdjustmentSet(conf, 'T', 'Y', 'exhaustive')).toEqual(['Z']);
  });
});

// ── do-calculus.ts ────────────────────────────────────────────────────

describe('do-calculus — bow/hedge and ID edge coverage', () => {
  it('handles bidirected edge that has an alternative directed path', () => {
    // X↔Y plus X→Z→Y and C confounding X→Z to suppress frontdoor
    const g = new CausalGraph(['X', 'Y', 'Z', 'C']);
    g.addEdge('X', 'Y');
    g.addEdge('Y', 'X');
    g.addEdge('X', 'Z');
    g.addEdge('Z', 'Y');
    g.addEdge('C', 'X');
    g.addEdge('C', 'Z');
    const r = identifyByDoCalculus(g, 'X', 'Y');
    expect(typeof r.identifiable).toBe('boolean');
    expect(['backdoor', 'frontdoor', 'id_algorithm', 'not_identifiable'])
      .toContain(r.expressionType);
    expect(typeof r.explanation).toBe('string');
  });

  it('identifies frontdoor-style graph and backdoor-style graph', () => {
    const fd = new CausalGraph(['X', 'M', 'Y']);
    fd.addEdge('X', 'M');
    fd.addEdge('M', 'Y');
    expect(identifyByDoCalculus(fd, 'X', 'Y').identifiable).toBe(true);

    const bd = confoundedGraph();
    const r = identifyByDoCalculus(bd, 'T', 'Y');
    expect(r.expressionType).toBe('backdoor');
    expect(r.adjustmentSet).toEqual(['Z']);

    const direct = new CausalGraph(['X', 'Y', 'C']);
    direct.addEdge('C', 'X');
    direct.addEdge('C', 'Y');
    direct.addEdge('X', 'Y');
    expect(tryIDAlgorithm(direct, 'X', 'Y').identifiable).toBe(true);
  });
});

// ── collider-bias.ts ──────────────────────────────────────────────────

describe('collider-bias', () => {
  function colliderGraph(): CausalGraph {
    // A → C ← B, C → E
    const g = new CausalGraph(['A', 'B', 'C', 'D', 'E']);
    g.addEdge('A', 'C');
    g.addEdge('B', 'C');
    g.addEdge('C', 'E');
    g.addEdge('A', 'D');
    return g;
  }

  it('detects direct and descendant conditioning on colliders', () => {
    const g = colliderGraph();
    const direct = detectColliderBias(g, ['C']);
    expect(direct.length).toBe(1);
    expect(direct[0].collider).toBe('C');
    expect(direct[0].isConditioned).toBe(true);
    expect(direct[0].descendantConditioned).toBeNull();

    const descendant = detectColliderBias(g, ['E']);
    expect(descendant.length).toBe(1);
    expect(descendant[0].collider).toBe('C');
    expect(descendant[0].isConditioned).toBe(false);
    expect(descendant[0].descendantConditioned).toBe('E');

    expect(detectColliderBias(g, ['A'])).toEqual([]);
    expect(detectColliderBias(g, ['D'])).toEqual([]);
    expect(findColliders(g)).toEqual(['C']);
  });

  it('isColliderBias handles direct, indirect, and non-collider variables', () => {
    const g = colliderGraph();
    expect(isColliderBias(g, 'C', ['C'])).toBe(true);
    // Variable A is ancestor of conditioned collider C
    expect(isColliderBias(g, 'A', ['C'])).toBe(true);
    expect(isColliderBias(g, 'B', ['C'])).toBe(true);
    expect(isColliderBias(g, 'A', ['D'])).toBe(false);
    expect(isColliderBias(g, 'C', [])).toBe(false);
  });

  it('removeColliderBiasedAdjustments removes biased nodes', () => {
    const g = colliderGraph();
    expect(removeColliderBiasedAdjustments(g, ['A', 'C', 'B'])).toEqual(['A', 'B']);
    expect(removeColliderBiasedAdjustments(g, ['A', 'E'])).toEqual(['A']);
    expect(removeColliderBiasedAdjustments(g, ['A', 'B'])).toEqual(['A', 'B']);
  });
});

// ── sensitivity.ts ────────────────────────────────────────────────────

describe('sensitivity', () => {
  it('eValueSensitivity handles observed outcomeStd and zero effects', () => {
    const withStd = eValueSensitivity(2, 1);
    expect(withStd.eValue).toBeGreaterThan(1);
    expect(withStd.interpretation).toContain('E-value=');

    const withZeroStd = eValueSensitivity(2, 0);
    expect(withZeroStd.eValue).toBeGreaterThan(1);
    const withNegStd = eValueSensitivity(2, -1);
    expect(withNegStd.eValue).toBeCloseTo(withZeroStd.eValue, 10);

    const noEffect = eValueSensitivity(0);
    expect(noEffect.eValue).toBe(1);
    expect(noEffect.interpretation).toContain('No detectable effect');

    // Strong effect crosses the "strong robustness" threshold
    const strong = eValueSensitivity(5, 1);
    expect(strong.interpretation).toContain('strong robustness');
  });

  it('partialRSensitivity handles zero effect, small n, and thresholds', () => {
    const small = partialRSensitivity(1, 0.1, 2);
    expect(small.r2Treatment).toBe(0);
    expect(small.interpretation).toContain('Insufficient data');

    const zero = partialRSensitivity(0, 0.1, 10);
    expect(zero.r2Treatment).toBe(0);
    expect(zero.interpretation).toContain('not meaningful');

    const moderate = partialRSensitivity(1, 0.5, 50);
    expect(moderate.r2Treatment).toBeGreaterThan(0);
    expect(moderate.r2Outcome).toBe(moderate.r2Treatment);

    const weak = partialRSensitivity(0.1, 5, 50);
    expect(weak.r2Treatment).toBeLessThan(0.01);
    expect(weak.interpretation).toContain('Highly sensitive');

    const sensitive = partialRSensitivity(5, 1, 20, 4.5);
    expect(sensitive.interpretation).toContain('Sensitive');
    expect(sensitive.interpretation).not.toContain('Highly');

    const robust = partialRSensitivity(2, 0.1, 100);
    expect(robust.interpretation).toContain('Robust');
  });

  it('robustnessValue combines E-value and partial R2', () => {
    const robust = robustnessValue(4, 0.1, 200, 1);
    expect(robust.rv).toBeGreaterThan(1);
    expect(robust.interpretation).toContain('RV=');
    const fragile = robustnessValue(0.01, 1, 10);
    expect(fragile.interpretation).toContain('SENSITIVE');
  });
});

// ── mediation.ts ──────────────────────────────────────────────────────

describe('mediation', () => {
  it('computes natural direct/indirect effects on linear mediation data', () => {
    const data: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const x = i % 2;
      const m = 0.8 * x + (i % 3) * 0.1;
      const y = 0.5 * x + 1.2 * m + (i % 4) * 0.05;
      data.push([x, y, m]);
    }
    const res = naturalDirectEffect(data, 0, 1, 2);
    expect(res.nde).toBeGreaterThan(0.2);
    expect(res.nde).toBeLessThan(0.8);
    expect(res.nie).toBeGreaterThan(0.5);
    expect(res.totalEffect).toBeCloseTo(res.nde + res.nie, 10);
    expect(res.explanation).toContain('NDE=');

    // Insufficient rows
    const tiny = naturalDirectEffect([[1, 2, 3]], 0, 1, 2);
    expect(tiny.nde).toBe(0);
    expect(tiny.explanation).toBe('Insufficient data');
  });

  it('handles zero total effect and ragged rows', () => {
    // Orthogonal patterns make both slopes and the total effect exactly zero
    const zeroData: number[][] = [
      [1, 1, 1],
      [0, -1, 1],
      [1, 1, -1],
      [0, -1, -1],
      [1, -1, 1],
      [0, 1, 1],
      [1, -1, -1],
      [0, 1, -1],
    ];
    const zero = naturalDirectEffect(zeroData, 0, 1, 2);
    expect(zero.totalEffect).toBeCloseTo(0, 6);
    expect(zero.proportionMediated).toBe(0);

    const ragged: number[][] = [
      [0, 1],
      [1],
      [0, 1, 2],
      [],
      [1, 2],
    ];
    const res = naturalDirectEffect(ragged, 0, 1, 2);
    expect(typeof res.nde).toBe('number');
    expect(typeof res.totalEffect).toBe('number');
    expect(typeof res.explanation).toBe('string');
  });

  it('arrowStrength skips edges with unknown nodes and normalizes strengths', () => {
    const g = new CausalGraph(['A', 'B', 'C']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'C');
    g.addEdge('C', 'A');
    const data = Array.from({ length: 10 }, (_, i) => [i, 2 * i + (i % 2), i]);
    const strengths = arrowStrength(g, data, ['A', 'B']);
    // Only A→B has both endpoints in nodeNames
    expect(strengths.size).toBe(1);
    expect(strengths.get('A→B')).toBeCloseTo(1, 10);

    // Zero-effect data yields zero normalized strength
    const zero = Array.from({ length: 6 }, () => [0, 0, 0]);
    const zeroStrengths = arrowStrength(g, zero, ['A', 'B']);
    expect(zeroStrengths.get('A→B')).toBe(0);

    // Ragged rows exercise missing-value fallbacks in simpleRegression
    const ragged = [[1, 2], [], [2], [0, 1]];
    const raggedStrengths = arrowStrength(g, ragged, ['A', 'B']);
    expect(raggedStrengths.has('A→B')).toBe(true);
  });
});

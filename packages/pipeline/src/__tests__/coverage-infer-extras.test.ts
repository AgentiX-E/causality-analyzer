/**
 * Targeted coverage tests for remaining edge branches discovered from the
 * frozen gap report: empty/ragged inputs, malformed factor tables, extreme
 * separation, matrix fallbacks, and refutation report variants.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { CausalGraph } from '../graph/causal-graph.js';
import { PolicyTree } from '../infer/policy-learning.js';
import { CausalForest } from '../infer/causal-forest.js';
import {
  SLearner as LegacySLearner,
  TLearner as LegacyTLearner,
  XLearner as LegacyXLearner,
} from '../infer/meta-learners.js';
import {
  estimateCATE,
  estimateIPW,
  checkFairness,
} from '../infer/cate-fairness.js';
import {
  bootstrapATE,
} from '../infer/bootstrap-ci.js';
import {
  compareUpliftModels,
  evaluateUplift,
  type UpliftObservation,
} from '../infer/uplift.js';
import {
  refuteRandomCommonCause,
} from '../infer/refutation-extensions.js';
import {
  generateRefutationReport,
  refuteSimulatedOutcome,
  runAllRefutations,
  type RefutationPortalResult,
} from '../infer/refutation-portal.js';
import {
  factorMarginalize,
  factorMultiply,
  loopyBeliefPropagation,
  gibbsSampling,
  junctionTreeInference,
  DirichletLearner,
  type Factor,
  type CPT,
} from '../infer/bayesian-network.js';
import { findMinCost } from '../infer/backdoor.js';
import { tryIDAlgorithm } from '../infer/do-calculus.js';
import { runRefutationBatch, summarizeRefutation } from '../infer/refutation-base.js';
import { naturalDirectEffect } from '../infer/mediation.js';
import {
  CausalAnalysis,
  estimateLinearRegression,
  identifyFrontdoor,
} from '../infer/causal-inference.js';
import type { IdentifiedEstimand } from '@agentix-e/causality-analyzer-core';
import {
  adjustBackdoor,
  estimateFrontdoor,
  estimatePropensityScore,
  estimatePSMatching,
  estimateDoublyRobust,
} from '../infer/effect-estimation.js';
import {
  polynomialModel,
  DoubleMLPLR,
  DoubleMLPLIV,
  doubleMLATE,
  testHeterogeneity,
} from '../infer/double-ml.js';
import { NonParamDML } from '../infer/dml-estimators.js';
import { LinearDRLearner } from '../infer/dr-estimators.js';
import { federatedDMLWithDP } from '../infer/federated-dp.js';
import { unifiedCATE } from '../infer/cate-unified.js';
import { TLearner as CateTLearner, RLearner } from '../infer/cate-meta-learners.js';

function seeded(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

describe('policy-learning edge branches', () => {
  it('constant feature prevents splitting and returns a leaf root', () => {
    const n = 40;
    const X = Array.from({ length: n }, () => [0, 0]);
    const cate = Array.from({ length: n }, (_, i) => (i < 20 ? -1 : 1));
    const y = Array.from({ length: n }, (_, i) => i % 5);
    const t = Array.from({ length: n }, (_, i) => i % 2);
    const tree = new PolicyTree({ maxDepth: 4, minLeafSize: 20, seed: 1 });
    tree.fit(X, cate, y, t);
    expect(tree.isFitted).toBe(true);
    expect(tree.leafCount).toBe(1);
    const decisions = tree.predict(X);
    expect(new Set(decisions).size).toBe(1);
  });

  it('empty and ragged inputs produce a valid fitted tree', () => {
    const empty = new PolicyTree();
    empty.fit([], [], [], []);
    expect(empty.isFitted).toBe(true);
    expect(empty.leafCount).toBe(1);
    expect(empty.predict([])).toEqual([]);

    const ragged: number[][] = [];
    const cate: number[] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < 60; i++) {
      // Keep the first row full so feature width detection succeeds, then mix
      // ragged rows to exercise per-feature fallbacks during splitting.
      if (i === 0) {
        ragged.push([i / 60, i / 120]);
      } else {
        ragged.push(i % 7 === 0 ? [] : i % 5 === 0 ? [i / 60] : [i / 60, i / 120]);
      }
      cate.push(i < 30 ? -1 : 1);
      y.push(i % 3);
      t.push(i % 2);
    }
    const tree = new PolicyTree({ maxDepth: 2, minLeafSize: 5, seed: 3 });
    tree.fit(ragged, cate, y, t);
    expect(tree.isFitted).toBe(true);
    const preds = tree.predict(ragged);
    expect(preds).toHaveLength(60);
    expect(preds.every(d => d === 0 || d === 1)).toBe(true);

    // Short prediction rows exercise fallback indexing.
    const shortPreds = tree.predict([[0.2], [], [0.9, 0.8]]);
    expect(shortPreds).toHaveLength(3);
  });
});

describe('causal-forest empty and legacy train paths', () => {
  it('fits empty input and returns zero predictions/ATE', () => {
    const forest = new CausalForest({ numTrees: 2, minNodeSize: 2 });
    forest.fit(new Matrix(0, 2), new Float64Array(0), new Float64Array(0));
    expect(forest.ate().estimate).toBe(0);
    expect(forest.ate().se).toBe(0);
    const eff = forest.effect(new Matrix([[0.1, 0.2]]));
    expect(Array.from(eff)).toEqual([0]);
    expect(forest.predict([[0.1, 0.2]])).toEqual([0]);
  });

  it('legacy train handles matrix-like objects without to2DArray', () => {
    const forest = new CausalForest({ numTrees: 2, minNodeSize: 2 });
    const matrixLike = { sliced: () => ({}) };
    forest.train(matrixLike as never);
    expect(forest.ate().estimate).toBe(0);
    // Also cover the to2DArray branch returning an array.
    const matrixLike2 = { sliced: () => ({ to2DArray: () => [] }) };
    forest.train(matrixLike2 as never);
    expect(forest.ate().estimate).toBe(0);
  });
});

describe('legacy meta-learners ridge and empty dimensions', () => {
  it('uses stronger ridge penalties for wide feature spaces', () => {
    const n = 20;
    const rng = seeded(5);
    for (const p of [12, 25]) {
      const X: number[][] = [];
      const y: number[] = [];
      const t: number[] = [];
      for (let i = 0; i < n; i++) {
        X.push(Array.from({ length: p }, () => rng() * 2 - 1));
        t.push(i % 2);
        y.push(i % 2 + 0.3 * (i % 3));
      }
      const learner = new LegacySLearner();
      learner.fit(X, y, t);
      expect(learner.isFitted).toBe(true);
      const eff = learner.effect(X.slice(0, 2));
      expect(eff).toHaveLength(2);
      expect(eff.every(v => typeof v === 'number')).toBe(true);
    }
  });

  it('XLearner handles zero-row fit and effect on empty data', () => {
    const learner = new LegacyXLearner();
    learner.fit([], [], []);
    expect(learner.isFitted).toBe(true);
    // No rows means the stage-3 CATE models were never fit.
    expect(() => learner.effect([])).toThrow(/Not fitted/);
    expect(() => learner.ate([], [])).toThrow(/Not fitted/);
  });

  it('linear and logistic solvers handle huge-scale collinear features', () => {
    const n = 24;
    const X: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < n; i++) {
      const v = (i - n / 2) * 1e9;
      X.push([v, v]);
      t.push(i % 2);
      y.push(i % 2 * 2 + 0.1 * (i % 4));
    }
    const s = new LegacySLearner();
    s.fit(X, y, t);
    expect(s.isFitted).toBe(true);
    const eff = s.effect(X.slice(0, 2));
    expect(eff).toHaveLength(2);

    const x = new LegacyXLearner();
    x.fit(X, y, t);
    expect(x.isFitted).toBe(true);
    expect(x.effect(X.slice(0, 2))).toHaveLength(2);
  });
});

describe('cate-fairness extreme separation and equal disparity', () => {
  it('extreme propensity separation exercises safe floors', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = i < 30 ? -1000 : 1000;
      const t = i < 30 ? 0 : 1;
      rows.push([x, t, 1 + 2 * t]);
    }
    const res = estimateIPW(rows, 1, 2, [0]);
    expect(typeof res.ate).toBe('number');
    expect(typeof res.se).toBe('number');
  });

  it('equal group and non-group means yield zero disparity safely', () => {
    const causes = [
      { name: 'A', score: 0.5 },
      { name: 'B', score: 0.5 },
      { name: 'C', score: 0.5 },
    ];
    const res = checkFairness(causes, { team: ['A'] });
    expect(res.fair).toBe(true);
    expect(res.disparity).toBe(0);
    expect(res.protectedGroup).toBe('');
  });

  it('estimateCATE with all rows empty and missing columns', () => {
    const rows = [[], [], []];
    const res = estimateCATE(rows, 0, 1, [0, 1]);
    expect(typeof res.baselineATE).toBe('number');
    expect(typeof res.cateFn([])).toBe('number');
  });
});

describe('uplift non-degenerate model comparison', () => {
  const obs = (scores: number[], treatments: number[], outcomes: number[]): UpliftObservation[] =>
    scores.map((score, i) => ({
      score,
      treatment: treatments[i]!,
      outcome: outcomes[i]!,
    }));

  it('compares two informative models with a finite ratio', () => {
    const modelA = obs(
      [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1],
      [1, 0, 1, 0, 1, 0, 1, 0],
      [5, 0, 4, 0, 3, 0, 2, 0],
    );
    const modelB = obs(
      [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1],
      [1, 0, 1, 0, 1, 0, 1, 0],
      [2, 1, 2, 1, 2, 1, 2, 1],
    );
    const ratio = compareUpliftModels(modelA, modelB);
    expect(Number.isFinite(ratio)).toBe(true);
    expect(ratio).toBeGreaterThan(0);
    const same = compareUpliftModels(modelA, modelA);
    expect(same).toBeCloseTo(1, 10);
    expect(evaluateUplift(modelA).auuc).toBeGreaterThan(0);
  });

  it('handles control observations appearing before any treated observation', () => {
    const observations = obs(
      [0.99, 0.8, 0.7, 0.6, 0.5, 0.4],
      [0, 1, 1, 0, 1, 0],
      [1, 3, 4, 1, 2, 0],
    );
    const ev = evaluateUplift(observations);
    expect(ev.curve).toHaveLength(6);
    expect(Number.isFinite(ev.curve[0]!.cumulativeUplift)).toBe(true);
    expect(ev.curve[0]!.cumulativeUplift).toBeCloseTo(-1 / 6, 10);
  });
});

describe('refutation-extension and portal edge branches', () => {
  const est = (): { ate: number; se: number } => ({ ate: 0, se: 1 });

  it('refuteRandomCommonCause handles empty data rows', () => {
    const res = refuteRandomCommonCause([], 0, 1, est, { numSimulations: 2, seed: 1 });
    expect(res.method).toBe('random_common_cause');
    expect(res.newEstimate).toBe(0);
    expect(res.pValue).toBeGreaterThan(0);
    expect(res.pValue).toBeLessThanOrEqual(1);
  });

  it('refuteSimulatedOutcome handles omitted options defaults', () => {
    const data = [[1, 2], [0, 1], [1, 3], [0, 2]];
    const res = refuteSimulatedOutcome(data, 0, 1, () => ({ ate: 0, se: 1 }));
    expect(res.method).toBe('Simulated Outcome');
    expect(res.pValue).toBe(0);
    expect(res.isRobust).toBe(true);
  });

  it('generateRefutationReport renders mixed robust and non-robust rows', () => {
    const portal: RefutationPortalResult = {
      originalATE: 1.2345,
      results: [
        { method: 'placebo_treatment', originalEstimate: 1.2, newEstimate: 0.1, pValue: 0.9, isRobust: true },
        { method: 'bootstrap', originalEstimate: 1.2, newEstimate: 1.3, pValue: 0.01, isRobust: false },
      ],
      robustFraction: 0.5,
      verdict: 'inconclusive',
      runtimeMs: 12,
    };
    const report = generateRefutationReport(portal);
    expect(report.markdown).toContain('INCONCLUSIVE');
    expect(report.markdown).toContain('✅');
    expect(report.markdown).toContain('❌');
    expect(report.html).toContain('class="robust"');
    expect(report.html).toContain('class=""');
    expect(report.json).toBe(portal);
  });

  it('reaches the inconclusive verdict tier with a 4-of-7 robust mix', () => {
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const t = i % 2;
      rows.push([t, 2 * t]);
    }
    const res = runAllRefutations(rows, 0, 1, est, {
      numSimulations: 21, seed: 1,
    });
    expect(res.results).toHaveLength(7);
    expect(res.robustFraction).toBeGreaterThanOrEqual(3 / 7);
    expect(res.robustFraction).toBeLessThan(5 / 7);
    expect(res.verdict).toBe('inconclusive');
  });
});

describe('bayesian-network malformed factors and Dirichlet extremes', () => {
  const malformed: Factor = {
    variables: ['A', 'B'],
    table: new Map<string, number>([['0', 0.5], ['1', 0.5]]),
  };

  it('factor operations tolerate short assignment keys', () => {
    const marginalized = factorMarginalize(malformed, 'B');
    expect(marginalized.variables).toEqual(['A']);
    expect(marginalized.table.size).toBeGreaterThan(0);

    const reduced = factorMultiply(malformed, {
      variables: ['B'],
      table: new Map<string, number>([['0', 1], ['1', 1]]),
    });
    expect(reduced.variables).toContain('A');
    expect(reduced.variables).toContain('B');
  });

  it('inference engines tolerate malformed factor tables and undefined evidence', () => {
    const jt = junctionTreeInference([malformed], {});
    expect(jt.posteriors.size).toBeGreaterThan(0);

    const loop = loopyBeliefPropagation([malformed], {}, { maxIter: 3, seed: 2 });
    expect(loop.posteriors).toBeInstanceOf(Map);
    expect(loop.iterations).toBeGreaterThanOrEqual(1);

    const normalFactor: Factor = {
      variables: ['A', 'B'],
      table: new Map<string, number>([
        ['0,0', 0.25], ['0,1', 0.25], ['1,0', 0.25], ['1,1', 0.25],
      ]),
    };
    const undefEvidence = { A: undefined as unknown as number };
    const loopUndef = loopyBeliefPropagation([normalFactor], undefEvidence, { maxIter: 2, seed: 3 });
    const postA = loopUndef.posteriors.get('A');
    expect(postA).toBeDefined();
    expect(postA!.get(0)).toBe(1);
  });

  it('gibbsSampling tolerates NaN CPT entries', () => {
    const cpts = new Map<string, CPT>([
      ['A', { entries: { '': NaN }, domainSize: 2 }],
    ]);
    const parents = new Map<string, string[]>([['A', []]]);
    const res = gibbsSampling(cpts, ['A'], parents, 'A', {}, {
      iterations: 5, burnIn: 0, thin: 1, seed: 1,
    });
    expect(res.acceptanceRate).toBeGreaterThanOrEqual(0);
    expect(res.acceptanceRate).toBeLessThanOrEqual(1);
  });

  it('DirichletLearner handles zero-variance and negative-alpha cells', () => {
    const zero = new DirichletLearner({ alpha: 0 });
    zero.update('A', '', false);
    const ci = zero.getCredibleInterval('A', '');
    expect(ci.concentration).toBe(1);
    expect(ci.estimate).toBe(0);
    expect(ci.low).toBe(0);
    expect(ci.high).toBe(0);

    const neg = new DirichletLearner({ alpha: -1 });
    neg.update('A', '', false);
    const cpts = neg.getCPTs();
    expect(cpts.get('A')!.entries['']).toBe(0.5);
    expect(neg.getCPT('A', '')).toBe(1);
    expect(neg.getCPT('missing', '')).toBe(0.5);
    expect(neg.getCount('missing', '')).toBe(0);
    expect(neg.getCount('A', '')).toBe(-1);
    expect(typeof neg.totalObservations).toBe('number');
    expect(zero.getCount('A', '')).toBe(1);
    expect(zero.totalObservations).toBe(1);
  });
});

describe('backdoor mincost ragged fallbacks', () => {
  it('findMinCost handles rows missing treatment/candidate columns', () => {
    const g = new CausalGraph(['A', 'B', 'X', 'Y']);
    g.addEdge('B', 'A');
    g.addEdge('A', 'X');
    g.addEdge('B', 'Y');
    g.addEdge('X', 'Y');
    const ragged: number[][] = [[], [1], [1, 0, 1, 2]];
    for (let i = 0; i < 20; i++) {
      ragged.push([i % 2, i % 3, i % 2, i % 5]);
    }
    const nodeIndex = new Map<string, number>([
      ['X', 0], ['A', 1], ['B', 2], ['Y', 3],
    ]);
    const chosen = findMinCost(g, 'X', 'Y', ['A', 'B'], ragged, nodeIndex);
    expect(chosen.length).toBe(1);
    expect(['A', 'B']).toContain(chosen[0]);
  });
});

describe('causal-inference fallback branches', () => {
  it('identify uses empty-string fallback when node names are absent', () => {
    const analysis = new CausalAnalysis();
    analysis.ingest([], ['Z'], 'T', 'Y').model(new CausalGraph(['', 'Z']));
    const estimand = analysis.identify();
    expect(estimand).not.toBeNull();
    expect(estimand!.treatmentVariables).toEqual(['']);
    expect(estimand!.outcomeVariables).toEqual(['']);
  });

  it('do handles estimand without backdoor key and ragged rows', () => {
    class EmptyBackdoorAnalysis extends CausalAnalysis {
      override identify(): IdentifiedEstimand {
        return {
          estimandType: 'nonparametric_ate',
          treatmentVariables: ['T'],
          outcomeVariables: ['Y'],
          backdoorVariables: {},
          instrumentalVariables: [],
          frontdoorVariables: [],
        };
      }
    }
    const g = new CausalGraph(['T', 'Y']);
    g.addEdge('T', 'Y');
    const ragged: number[][] = [[], [1], [0, 2], [1, 3], [0, 1]];
    const analysis = new EmptyBackdoorAnalysis();
    analysis.ingest(ragged, ['T', 'Y'], 'T', 'Y').model(g);
    const value = analysis.do(1);
    expect(value).not.toBeNull();
    expect(typeof value).toBe('number');
  });

  it('analyze uses identified estimand and estimate directly', () => {
    const analysis = new CausalAnalysis();
    const g = new CausalGraph(['T', 'Y']);
    g.addEdge('T', 'Y');
    const data = [[1, 2], [0, 1], [1, 3], [0, 2]];
    analysis.ingest(data, ['T', 'Y'], 'T', 'Y').model(g);
    const out = analysis.analyze();
    expect(out).not.toBeNull();
    expect(out!.refutations.length).toBe(3);
    expect(Number.isFinite(out!.estimate!.ate) || Number.isNaN(out!.estimate!.ate)).toBe(true);
  });

  it('identifyFrontdoor finds mediators or returns null when absent', () => {
    const g = new CausalGraph(['T', 'M', 'Y']);
    g.addEdge('T', 'M');
    g.addEdge('M', 'Y');
    const res = identifyFrontdoor(g, 'T', 'Y');
    expect(res).not.toBeNull();
    expect(res!.frontdoorVariables).toEqual(['M']);

    const direct = new CausalGraph(['T', 'Y']);
    direct.addEdge('T', 'Y');
    expect(identifyFrontdoor(direct, 'T', 'Y')).toBeNull();
  });

  it('estimateLinearRegression handles empty rows with missing columns', () => {
    const res = estimateLinearRegression([[], [1], [0, 2]], 0, 1);
    expect(typeof res.ate).toBe('number');
    expect(typeof res.se).toBe('number');
  });
});

describe('effect-estimation missing-column fallbacks', () => {
  it('estimateFrontdoor tolerates rows missing treatment/mediator/outcome', () => {
    const g = new CausalGraph(['T', 'M', 'Y']);
    g.addEdge('T', 'M');
    g.addEdge('M', 'Y');
    const data: number[][] = [[], [1], [0, 1], [1, 2, 3], [0, 1, 2], [1, 2, 4], [0, 0, 1]];
    const res = estimateFrontdoor(
      g, 'T', 'Y', data, new Map([['T', 0], ['M', 1], ['Y', 2]]), ['M'],
    );
    expect(typeof res.ate).toBe('number');
  });

  it('estimatePropensityScore no-covariate path handles missing treatments', () => {
    const data: number[][] = [[], [1], [0, 1], [1, 0], [0]];
    const scores = estimatePropensityScore(data, 0, []);
    expect(scores).toBeInstanceOf(Float64Array);
    expect(scores.length).toBe(data.length);
    expect(Array.from(scores).every(v => v >= 0 && v <= 1)).toBe(true);
  });

  it('estimatePSMatching default seed, ragged rows, and no treated units', () => {
    const g = new CausalGraph(['T', 'Y']);
    g.addEdge('T', 'Y');
    void g;
    const rng = seeded(9);
    const data: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const t = i % 2;
      const y = 1 + 2 * t + (rng() - 0.5) * 0.2;
      data.push([t, y]);
    }
    const withDefaultSeed = estimatePSMatching(data, 0, 1);
    expect(typeof withDefaultSeed.ate).toBe('number');
    expect(typeof withDefaultSeed.se).toBe('number');

    const ragged: number[][] = [[], [1], [0, 2], [1, 0], ...data];
    const raggedRes = estimatePSMatching(ragged, 0, 1, [], 7);
    expect(typeof raggedRes.ate).toBe('number');

    const allControl = [[0, 1], [0, 2], [0, 3], [0, 4]];
    const noTreated = estimatePSMatching(allControl, 0, 1, [], 5);
    expect(noTreated.ate).toBe(0);
  });

  it('estimateDoublyRobust tolerates missing treatment/outcome entries', () => {
    const data: number[][] = [
      [], [1], [0], [1, 3], [0, 1],
      [1, 4, 0.5], [0, 1, -0.5], [1, 2, 0.2], [0, 0, 0.8],
    ];
    const res = estimateDoublyRobust(data, 0, 1, [2]);
    expect(typeof res.ate).toBe('number');
    expect(typeof res.se).toBe('number');
  });

  it('adjustBackdoor ragged rows exercise pooled variance defaults', () => {
    const g = new CausalGraph(['T', 'Y']);
    g.addEdge('T', 'Y');
    const data: number[][] = [[1, 5], [], [0, 1], [0, 2], [1, 3], [0, 0]];
    const res = adjustBackdoor(g, 'T', 'Y', data, new Map([['T', 0], ['Y', 1]]));
    expect(typeof res.ate).toBe('number');
    expect(typeof res.se).toBe('number');
  });
});

describe('mediation missing-column mean fallback', () => {
  it('naturalDirectEffect handles rows with no valid column values', () => {
    const res = naturalDirectEffect([[], [], []], 0, 1, 2);
    expect(Number.isNaN(res.nde) || Number.isFinite(res.nde)).toBe(true);
    expect(Number.isNaN(res.nie) || Number.isFinite(res.nie)).toBe(true);
    expect(typeof res.explanation).toBe('string');
  });
});

describe('double-ml and DR estimator fallback branches', () => {
  it('NonParamDML empty fit and short query feature fallback', () => {
    const empty = new NonParamDML();
    let threw = false;
    try {
      empty.fit([], [], []);
    } catch {
      threw = true;
    }
    expect(threw || empty.isFitted === true).toBe(true);

    const data: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < 30; i++) {
      const a = (i % 5) / 4;
      const b = ((i * 3) % 7) / 6;
      data.push([a, b]);
      t.push(i % 2);
      y.push(1 + 2 * (i % 2) + 0.3 * a - 0.2 * b);
    }
    const dml = new NonParamDML({ nFolds: 3, seed: 2 });
    dml.fit(data, y, t);
    expect(dml.isFitted).toBe(true);
    const shortQuery = dml.effect([[0.5]]);
    expect(shortQuery).toHaveLength(1);
    expect(typeof shortQuery[0]).toBe('number');
    const band = dml.effectInterval([[0.5]], 0.01, 5);
    expect(band[0]).toHaveLength(1);
    expect(typeof dml.usedBandwidth).toBe('number');
    expect(typeof dml.baselineATE).toBe('number');
  });

  it('polynomialModel predict handles shorter feature rows', () => {
    const model = polynomialModel(2);
    model.fit([[0, 1], [1, 0], [1, 1], [2, 1]], [1, 2, 3, 5]);
    const preds = model.predict([[0.5], [1, 2]]);
    expect(preds).toHaveLength(2);
    expect(preds.every(v => Number.isFinite(v))).toBe(true);
  });

  it('DoubleMLPLR/PLIV handle shorter outcome/treatment arrays in folds and single path', () => {
    const rng = seeded(6);
    const rows: number[][] = [];
    for (let i = 0; i < 36; i++) {
      rows.push([rng() * 2 - 1, rng() * 2 - 1]);
    }
    const X = new Matrix(rows);
    const shortD = new Float64Array(10);
    const shortY = new Float64Array(10);
    for (let i = 0; i < 10; i++) { shortD[i] = i % 2; shortY[i] = i * 0.5; }

    const plrFolds = new DoubleMLPLR({ nFolds: 3, seed: 1 });
    plrFolds.fit(X, shortD, shortY);
    expect(typeof plrFolds.theta).toBe('number');

    const plrSingle = new DoubleMLPLR({ nFolds: 10, seed: 1 });
    plrSingle.fit(X, shortD, shortY);
    expect(typeof plrSingle.theta).toBe('number');

    const plivFolds = new DoubleMLPLIV({ nFolds: 3, seed: 1 });
    plivFolds.fitIV(X, shortD, shortY, shortY);
    expect(typeof plivFolds.ate().estimate).toBe('number');

    const plivSingle = new DoubleMLPLIV({ nFolds: 10, seed: 1 });
    plivSingle.fitIV(X, shortD, shortY, shortY);
    expect(typeof plivSingle.ate().estimate).toBe('number');
    expect(() => plivSingle.fit(X, shortD, shortY)).toThrow(/fitIV/);
  });

  it('DoubleMLPLIV with all-zero instrument exercises zero-denominator branches', () => {
    const rows: number[][] = [];
    const D = new Float64Array(24);
    const Y = new Float64Array(24);
    const Z = new Float64Array(24);
    for (let i = 0; i < 24; i++) {
      rows.push([i / 24, (i % 5) / 5]);
      D[i] = i % 2;
      Y[i] = 1 + 2 * (i % 2);
      Z[i] = 0;
    }
    const pliv = new DoubleMLPLIV({ nFolds: 3, seed: 2 });
    pliv.fitIV(new Matrix(rows), Z, D, Y);
    expect(pliv.ate().estimate).toBe(0);

    const plivSingle = new DoubleMLPLIV({ nFolds: 10, seed: 2 });
    plivSingle.fitIV(new Matrix(rows), Z, D, Y);
    expect(plivSingle.ate().estimate).toBe(0);
  });

  it('single-fold fallback and exactly-one-fold variance branches', () => {
    // n < nFolds*3 takes the single-path estimator, while shorter D/Y arrays
    // exercise fallback indexing inside it.
    const smallRows: number[][] = [];
    const smallD = new Float64Array(6);
    const smallY = new Float64Array(6);
    for (let i = 0; i < 12; i++) {
      smallRows.push([i / 12, (i % 4) / 4]);
    }
    for (let i = 0; i < 6; i++) {
      smallD[i] = i % 2;
      smallY[i] = 2 * (i % 2) + 0.1 * i;
    }
    const plrSingle = new DoubleMLPLR({ nFolds: 5, seed: 2 });
    plrSingle.fit(new Matrix(smallRows), smallD, smallY);
    expect(typeof plrSingle.theta).toBe('number');

    const plivSingle = new DoubleMLPLIV({ nFolds: 5, seed: 2 });
    plivSingle.fitIV(new Matrix(smallRows), smallD, smallD, smallY);
    expect(typeof plivSingle.ate().estimate).toBe('number');

    // n=7 with 2 folds and 3 covariates: one fold has too few training rows,
    // leaving exactly one fold estimate (variance fallback to 0).
    const tinyRows: number[][] = [];
    for (let i = 0; i < 7; i++) tinyRows.push([i / 7, (i % 3) / 3, (i % 2) * 0.5]);
    const tinyD = Float64Array.from([0, 1, 0, 1, 0, 1, 0]);
    const tinyY = Float64Array.from([1, 4, 1, 4, 1, 4, 1]);
    const plrTiny = new DoubleMLPLR({ nFolds: 2, seed: 3 });
    plrTiny.fit(new Matrix(tinyRows), tinyD, tinyY);
    expect(typeof plrTiny.theta).toBe('number');
    expect(typeof plrTiny.se).toBe('number');

    const plivTiny = new DoubleMLPLIV({ nFolds: 2, seed: 3 });
    plivTiny.fitIV(new Matrix(tinyRows), tinyD, tinyD, tinyY);
    expect(typeof plivTiny.ate().estimate).toBe('number');
    expect(typeof plivTiny.ate().se).toBe('number');
  });

  it('doubleMLATE and testHeterogeneity defaults execute', () => {
    const rows: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < 24; i++) {
      const x = (i % 6) / 5;
      rows.push([x]);
      t.push(i % 2);
      y.push(1 + 2 * (i % 2) + 0.3 * x);
    }
    const ate = doubleMLATE(rows, y, t);
    expect(typeof ate.ate).toBe('number');
    expect(typeof ate.se).toBe('number');

    const het = testHeterogeneity(rows, y, t);
    expect(het.significant).toBe(false);
    expect(het.pValue).toBe(1);
    expect(het.statistic).toBe(0);
  });

  it('LinearDRLearner handles ragged first row and huge-scale features', () => {
    const X: number[][] = [[0]];
    const y: number[] = [1];
    const t: number[] = [0];
    for (let i = 1; i < 40; i++) {
      const x2 = (i % 7) / 6;
      X.push([i % 2, x2]);
      t.push(i % 2);
      y.push(1 + 2 * (i % 2) + 0.4 * x2);
    }
    const dr = new LinearDRLearner();
    dr.fit(X, y, t);
    expect(dr.isFitted).toBe(true);
    expect(typeof dr.ate).toBe('number');
    expect(typeof dr.se).toBe('number');
    expect(dr.effectInterval(0.01).significanceLevel).toBe(0.01);

    const hugeX: number[][] = [];
    const hugeY: number[] = [];
    const hugeT: number[] = [];
    for (let i = 0; i < 40; i++) {
      const v = (i - 20) * 1e9;
      hugeX.push([v, v]);
      hugeT.push(i % 2);
      hugeY.push(i % 2 + (i % 3));
    }
    const hugeDr = new LinearDRLearner();
    hugeDr.fit(hugeX, hugeY, hugeT);
    expect(hugeDr.isFitted).toBe(true);
    expect(typeof hugeDr.ate).toBe('number');
  });
});

describe('bootstrap-ci default alpha and seed edges', () => {
  it('alpha=2 makes upper index fall back to mean', () => {
    const data = [[0, 1], [1, 2], [0, 3], [1, 4]];
    const est = (rows: number[][]): number => rows.reduce((s, r) => s + r[1]!, 0) / rows.length;
    const res = bootstrapATE(data, est, 8, 2, 42);
    expect(res.ciLow).toBe(res.ate);
    expect(Number.isFinite(res.ciHigh)).toBe(true);
  });
});

describe('cate-fairness numeric branches', () => {
  it('estimateIPW with single-row dataset exercises marginal fallback', () => {
    const rows = [[1, 2, 3]];
    const res = estimateIPW(rows, 1, 2);
    expect(typeof res.ate).toBe('number');
    expect(typeof res.se).toBe('number');
  });
});

describe('remaining reachable branches sweep', () => {
  it('federatedDMLWithDP aggregates non-zero sample nodes', () => {
    const nodes = [
      { nodeId: 'a', localATE: 1.2, localSE: 0.2, nTreated: 10, nControl: 12, outcomeMax: 5 },
      { nodeId: 'b', localATE: 0.8, localSE: 0.25, nTreated: 8, nControl: 9, outcomeMax: 4 },
      { nodeId: 'c', localATE: 1.5, localSE: 0.3, nTreated: 6, nControl: 7, outcomeMax: 6 },
    ];
    const res = federatedDMLWithDP(nodes, {
      epsilon: 0.5,
      mechanism: 'gaussian',
      sensitivity: 1,
      minNodes: 2,
      seed: 11,
    });
    expect(res.nodes).toHaveLength(3);
    expect(res.aggregation.nodeCount).toBe(3);
    expect(res.aggregation.totalSamples).toBe(52);
    expect(Number.isFinite(res.aggregation.aggregateValue)).toBe(true);
    expect(res.aggregation.standardError).toBeGreaterThanOrEqual(0);
  });

  it('bootstrapATE uses default seed when omitted', () => {
    const data = [[0, 1], [1, 2], [0, 3], [1, 4], [0, 5], [1, 6]];
    const est = (rows: number[][]): number =>
      rows.reduce((s, r) => s + r[1]!, 0) / rows.length;
    const res = bootstrapATE(data, est, 10, 0.05);
    expect(Number.isFinite(res.ate)).toBe(true);
    expect(res.ciLow).toBeLessThanOrEqual(res.ciHigh);
  });

  it('unifiedCATE supports empty linear input and default double-ml folds', () => {
    const empty = unifiedCATE([], [], [], 'linear');
    expect(empty.estimator).toBe('linear');
    expect(empty.cate).toEqual([]);
    expect(Number.isNaN(empty.baselineATE)).toBe(true);

    const X: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < 24; i++) {
      const x = (i % 6) / 5;
      X.push([x]);
      t.push(i % 2);
      y.push(1 + 2 * (i % 2) + 0.2 * x);
    }
    const dm = unifiedCATE(X, y, t, 'double-ml');
    expect(dm.estimator).toBe('double-ml');
    expect(dm.cate).toHaveLength(24);
    expect(Number.isFinite(dm.baselineATE)).toBe(true);
    expect(dm.config).toEqual({});
  });

  it('legacy meta-learners reject effect before fit', () => {
    const s = new LegacySLearner();
    const t = new LegacyTLearner();
    const x = new LegacyXLearner();
    expect(() => s.effect([[1]])).toThrow(/not fitted/i);
    expect(() => t.effect([[1]])).toThrow(/not fitted/i);
    expect(() => x.effect([[1]])).toThrow(/not fitted/i);
  });

  it('LinearDRLearner handles constant outcomes', () => {
    const X: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < 30; i++) {
      X.push([(i % 5) / 4]);
      y.push(0);
      t.push(i % 2);
    }
    const dr = new LinearDRLearner();
    dr.fit(X, y, t);
    expect(dr.isFitted).toBe(true);
    expect(dr.ate).toBeCloseTo(0, 6);
    expect(dr.se).toBeGreaterThanOrEqual(0);
  });

  it('findMinCost handles constant candidate and treatment columns', () => {
    const g = new CausalGraph(['Z1', 'Z2', 'X', 'Y']);
    g.addEdge('Z1', 'X');
    g.addEdge('Z2', 'X');
    g.addEdge('Z1', 'Y');
    g.addEdge('Z2', 'Y');
    g.addEdge('X', 'Y');
    const data = [
      [0, 0, 1, 2],
      [0, 0, 1, 3],
      [0, 0, 0, 4],
      [0, 0, 0, 5],
    ];
    const idx = new Map<string, number>([
      ['Z1', 0],
      ['Z2', 1],
      ['X', 2],
      ['Y', 3],
    ]);
    const set = findMinCost(g, 'X', 'Y', ['Z1', 'Z2'], data, idx);
    expect(Array.isArray(set)).toBe(true);
    expect(set.length).toBeLessThanOrEqual(2);
  });

  it('tryIDAlgorithm traverses multi-node bidirected c-components', () => {
    const g = new CausalGraph(['A', 'B', 'C', 'D']);
    g.addEdge('A', 'B');
    g.addEdge('B', 'A');
    g.addEdge('B', 'C');
    g.addEdge('C', 'D');
    const res = tryIDAlgorithm(g, 'A', 'D');
    expect(typeof res.identifiable).toBe('boolean');
    expect(Array.isArray(res.adjustmentSet)).toBe(true);
  });
});


describe('meta-learner and DML remaining branches', () => {
  it('meta-learners handle positive huge collinear features and pivot skip', () => {
    const n = 24;
    const X: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < n; i++) {
      const v = (i + 1) * 1e9;
      X.push([v, v]);
      t.push(i % 2);
      y.push((i % 2) * 2 + 0.1 * (i % 4));
    }
    const s = new LegacySLearner();
    s.fit(X, y, t);
    expect(s.isFitted).toBe(true);
    expect(s.effect(X.slice(0, 2))).toHaveLength(2);

    const x = new LegacyXLearner();
    x.fit(X, y, t);
    expect(x.isFitted).toBe(true);
    expect(x.effect(X.slice(0, 2))).toHaveLength(2);
  });

  it('SLearner predicts with more features than fit', () => {
    const X = [[0], [1], [2], [3], [4], [5]];
    const y = [0, 1, 2, 3, 4, 5];
    const t = [0, 1, 0, 1, 0, 1];
    const s = new LegacySLearner();
    s.fit(X, y, t);
    const eff = s.effect([[1, 5, 7], [2, 3, 4]]);
    expect(eff).toHaveLength(2);
    expect(eff.every(v => Number.isFinite(v))).toBe(true);
  });

  it('CATE TLearner predicts with fewer features than fit', () => {
    const X = new Matrix([
      [0, 1, 2],
      [1, 0, 1],
      [2, 1, 0],
      [3, 0, 1],
      [4, 1, 2],
      [5, 0, 0],
    ]);
    const T = Float64Array.from([0, 1, 0, 1, 0, 1]);
    const Y = Float64Array.from([1, 2, 3, 4, 5, 6]);
    const learner = new CateTLearner();
    learner.fit(X, T, Y);
    const eff = learner.effect(new Matrix([[1], [2], [3]]));
    expect(eff).toHaveLength(3);
    expect(eff.every(v => Number.isFinite(v))).toBe(true);
    const ate = learner.ate();
    expect(Number.isFinite(ate.estimate)).toBe(true);
    expect(ate.se).toBeGreaterThanOrEqual(0);
  });

  it('CATE RLearner estimates non-zero treatment residual variance', () => {
    const X = new Matrix([
      [0], [0.1], [0.2], [0.3], [0.4], [0.5],
      [0.6], [0.7], [0.8], [0.9], [1], [1.1],
      [1.2], [1.3], [1.4], [1.5], [1.6], [1.7],
      [1.8], [1.9], [2], [2.1], [2.2], [2.3],
    ]);
    const T = Float64Array.from(Array.from({ length: 24 }, (_, i) => (i % 3 === 0 ? 0 : 1)));
    const Y = Float64Array.from(Array.from({ length: 24 }, (_, i) => 1 + 2 * (i % 3 === 0 ? 0 : 1) + (i % 4) * 0.25));
    const learner = new RLearner();
    learner.fit(X, T, Y);
    const ate = learner.ate();
    expect(Number.isFinite(ate.estimate)).toBe(true);
    expect(Number.isFinite(ate.se)).toBe(true);
    expect(ate.se).toBeGreaterThan(0);
    const eff = learner.effect(X);
    expect(eff).toHaveLength(24);
  });
});


describe('refutation-base batch and summary', () => {
  it('runs synchronous refuters in batch and summarizes robust/sensitive outcomes', () => {
    const data = [[0, 1], [1, 2], [0, 3], [1, 4]];
    const refuters = [
      {
        method: 'placebo',
        refute: () => ({
          method: 'placebo',
          originalEstimate: 1.5,
          newEstimate: 0.05,
          pValue: 0.8,
          isRobust: true,
          details: {},
        }),
      },
      {
        method: 'subset',
        refute: () => ({
          method: 'subset',
          originalEstimate: 1.5,
          newEstimate: 0.2,
          pValue: 0.2,
          isRobust: false,
          details: {},
        }),
      },
    ];
    const batch = runRefutationBatch(refuters, data, 0, 1);
    expect(batch).toHaveLength(2);
    expect(batch[0]).toMatchObject({ method: 'placebo', isRobust: true });
    expect(batch[1]).toMatchObject({ method: 'subset', isRobust: false });
    const summary = summarizeRefutation(batch);
    expect(summary).toContain('Refutation Results:');
    expect(summary).toContain('placebo: ✅ ROBUST');
    expect(summary).toContain('subset: ⚠️ SENSITIVE');
    expect(summary).toContain('Passed: 1/2 refutation tests');
    expect(summary).toContain('0.0500');
  });

  it('empty batch summarizes without tests', () => {
    expect(summarizeRefutation([])).toBe('No refutations performed.');
    expect(runRefutationBatch([], [], 0, 0)).toEqual([]);
  });
});

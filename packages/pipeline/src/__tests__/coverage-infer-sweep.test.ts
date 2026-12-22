/**
 * Coverage-focused behavioral tests for the remaining inference modules:
 * policy learning, meta-learners, CATE fairness/unification, bootstrap CI,
 * federated DP, uplift, refutation extensions/portal, and a few targeted
 * edge paths in backdoor/do-calculus/sensitivity/causal-inference.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { CausalGraph } from '../graph/causal-graph.js';
import { PolicyTree, PolicyForest } from '../infer/policy-learning.js';
import { SLearner, TLearner, XLearner } from '../infer/meta-learners.js';
import {
  SLearner as CMetaSLearner,
  TLearner as CMetaTLearner,
  XLearner as CMetaXLearner,
  RLearner as CMetaRLearner,
} from '../infer/cate-meta-learners.js';
import {
  estimateCATE,
  estimateIPW,
  checkFairness,
} from '../infer/cate-fairness.js';
import { unifiedCATE, compareCATEModels } from '../infer/cate-unified.js';
import {
  bootstrapATE,
  parallelBootstrap,
  bootstrapATEParallel,
} from '../infer/bootstrap-ci.js';
import {
  laplaceMechanism,
  gaussianMechanism,
  computeATESensitivity,
  federatedDMLWithDP,
  secureAggregate,
  totalPrivacyCost,
} from '../infer/federated-dp.js';
import {
  evaluateUplift,
  upliftAtK,
  compareUpliftModels,
  type UpliftObservation,
} from '../infer/uplift.js';
import { refuteAddUnobservedCommonCause } from '../infer/refutation-advanced.js';
import {
  refuteRandomCommonCause,
  refuteDummyOutcome,
} from '../infer/refutation-extensions.js';
import {
  runAllRefutations,
  generateRefutationReport,
  refuteSimulatedOutcome,
} from '../infer/refutation-portal.js';
import {
  findBackdoorAdjustmentSet,
  findAllMinimal,
  findMinCost,
  verifyBackdoorBlock,
} from '../infer/backdoor.js';
import {
  tryIDAlgorithm,
  identifyByDoCalculus,
} from '../infer/do-calculus.js';
import {
  eValueSensitivity,
  robustnessValue,
} from '../infer/sensitivity.js';
import {
  CausalAnalysis,
} from '../infer/causal-inference.js';
import {
  adjustBackdoor,
  estimateDoublyRobust,
} from '../infer/effect-estimation.js';

function seeded(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

/** Binary-treatment dataset with heterogeneous CATE driven by x0. */
function makePolicyData(n: number, seed = 31): {
  X: number[][];
  cate: number[];
  y: number[];
  t: number[];
} {
  const rng = seeded(seed);
  const X: number[][] = [];
  const cate: number[] = [];
  const y: number[] = [];
  const t: number[] = [];
  for (let i = 0; i < n; i++) {
    const x0 = i / (n - 1);
    const x1 = 0.9 * x0 + (rng() - 0.5) * 0.05;
    const c = x0 < 0.5 ? -2.5 : 2.5;
    const ti = i % 2 === 0 ? 1 : 0;
    X.push([x0, x1]);
    cate.push(c);
    t.push(ti);
    y.push(c + 1.5 * ti + (rng() - 0.5) * 0.2);
  }
  return { X, cate, y, t };
}

/** Linear S/T/X-learner data with zero-mean covariates. */
function makeMetaData(n: number, seed = 17): {
  X: number[][];
  y: number[];
  t: number[];
} {
  const rng = seeded(seed);
  const X: number[][] = [];
  const y: number[] = [];
  const t: number[] = [];
  for (let i = 0; i < n; i++) {
    const x1 = i % 2 === 0 ? -1 : 1;
    const x2 = [-1, 0, 1][i % 3]!;
    const ti = (i * 7) % 4 < 2 ? 1 : 0;
    const yi = 2 * ti + 0.8 * x1 - 0.4 * x2 + (rng() - 0.5) * 0.01;
    X.push([x1, x2]);
    y.push(yi);
    t.push(ti);
  }
  return { X, y, t };
}

// ── Policy learning ─────────────────────────────────────────────────────

describe('PolicyTree / PolicyForest edge coverage', () => {
  it('unfitted PolicyTree defaults: guards and empty leaf count', () => {
    const tree = new PolicyTree();
    expect(tree.isFitted).toBe(false);
    expect(tree.leafCount).toBe(0);
    expect(() => tree.predict([[0.1, 0.2]])).toThrow(/not fitted/i);
    expect(() => tree.evaluate([[0.1, 0.2]], [1], [1])).toThrow(/not fitted/i);
  });

  it('unfitted default PolicyForest rejects prediction', () => {
    const forest = new PolicyForest();
    expect(forest.isFitted).toBe(false);
    expect(() => forest.predict([[0.5, 0.5]])).toThrow(/not fitted/i);
  });

  it('PolicyTree splits data into leaves with both treatment decisions', () => {
    const { X, cate, y, t } = makePolicyData(80);
    const tree = new PolicyTree({ maxDepth: 3, minLeafSize: 5, seed: 9 });
    tree.fit(X, cate, y, t);
    expect(tree.isFitted).toBe(true);
    expect(tree.leafCount).toBeGreaterThan(1);

    const decisions = tree.predict(X);
    expect(decisions).toHaveLength(X.length);
    expect(new Set(decisions)).toEqual(new Set([0, 1]));
    expect(decisions.filter(d => d === 1).length).toBeGreaterThan(10);

    const evalResult = tree.evaluate(X, y, t);
    expect(Number.isFinite(evalResult.policyValue)).toBe(true);
    expect(Number.isFinite(evalResult.baselineValue)).toBe(true);
    expect(evalResult.treatmentFraction).toBeGreaterThan(0);
    expect(evalResult.treatmentFraction).toBeLessThan(1);
    expect(evalResult.improvement).toBeCloseTo(
      evalResult.policyValue - evalResult.baselineValue, 10,
    );
  });

  it('PolicyForest aggregates tree votes and evaluates observed policy outcomes', () => {
    const { X, cate, y, t } = makePolicyData(80);
    const forest = new PolicyForest({
      nTrees: 5,
      maxDepth: 2,
      minLeafSize: 5,
      sampleFraction: 0.8,
      seed: 23,
    });
    forest.fit(X, cate, y, t);
    expect(forest.isFitted).toBe(true);

    const decisions = forest.predict(X);
    expect(decisions).toHaveLength(X.length);
    expect(decisions.every(d => d === 0 || d === 1)).toBe(true);
    expect(new Set(decisions)).toEqual(new Set([0, 1]));

    const evalResult = forest.evaluate(X, y, t);
    expect(evalResult.treatmentFraction).toBeGreaterThan(0);
    expect(evalResult.treatmentFraction).toBeLessThan(1);
    expect(evalResult.policyValue).toBeCloseTo(evalResult.baselineValue, 10);
    expect(evalResult.improvement).toBe(0);
  });
});

// ── Legacy meta-learners (linear + causal-forest base learners) ──────────

describe('meta-learners linear and causal-forest backends', () => {
  it('SLearner linear recovers positive treatment effect and handles zero-centered features', () => {
    const { X, y, t } = makeMetaData(60);
    const learner = new SLearner();
    expect(learner.isFitted).toBe(false);
    learner.fit(X, y, t);
    expect(learner.isFitted).toBe(true);
    const eff = learner.effect(X);
    expect(eff).toHaveLength(X.length);
    expect(eff.every(v => Number.isFinite(v))).toBe(true);
    const ate = learner.ate(X, t);
    expect(Number.isFinite(ate)).toBe(true);
    expect(Math.abs(ate)).toBeGreaterThan(0.5);
  });

  it('TLearner linear recovers effect and handles prediction with mismatched width', () => {
    const { X, y, t } = makeMetaData(60);
    const learner = new TLearner();
    learner.fit(X, y, t);
    expect(learner.isFitted).toBe(true);
    expect(Number.isFinite(learner.ate(X, t))).toBe(true);

    // Fit with two features, predict with one → beta overhang fallback.
    const shortX = X.map(row => [row[0]!]);
    const shortEff = learner.effect(shortX);
    expect(shortEff).toHaveLength(X.length);
    expect(shortEff.every(v => Number.isFinite(v))).toBe(true);

    // Fit with one feature, predict with three → x overhang fallback.
    const oneFeat = X.map(row => [row[0]!]);
    const thin = new TLearner();
    thin.fit(oneFeat, y, t);
    const wideX = X.map(row => [row[0]!, row[1]!, 0.5]);
    const wideEff = thin.effect(wideX);
    expect(wideEff).toHaveLength(X.length);
  });

  it('XLearner supports logistic and mean propensity variants', () => {
    const { X, y, t } = makeMetaData(60);
    const logistic = new XLearner({ propensityMethod: 'logistic' });
    logistic.fit(X, y, t);
    expect(logistic.isFitted).toBe(true);
    const effLog = logistic.effect(X);
    expect(effLog).toHaveLength(X.length);
    expect(effLog.every(v => Number.isFinite(v))).toBe(true);
    expect(Number.isFinite(logistic.ate(X, t))).toBe(true);

    const mean = new XLearner({ propensityMethod: 'mean' });
    mean.fit(X, y, t);
    const effMean = mean.effect(X);
    expect(effMean).toHaveLength(X.length);
    expect(effMean.every(v => Number.isFinite(v))).toBe(true);
  });

  it('XLearner handles single-arm data and ragged rows', () => {
    const { X, y, t } = makeMetaData(20);
    const onlyTreated = new XLearner();
    onlyTreated.fit(X.slice(0, 10), y.slice(0, 10), new Array(10).fill(1));
    expect(onlyTreated.isFitted).toBe(true);
    // Missing control group leaves the control CATE model unfitted.
    expect(() => onlyTreated.effect(X.slice(0, 2))).toThrow(/Not fitted/);

    const onlyControl = new XLearner();
    onlyControl.fit(X.slice(0, 10), y.slice(0, 10), new Array(10).fill(0));
    expect(onlyControl.isFitted).toBe(true);
    expect(() => onlyControl.effect(X.slice(0, 2))).toThrow(/Not fitted/);

    const ragged = X.map((row, i) => (i % 3 === 0 ? [row[0]!] : row));
    const raggedLearner = new XLearner();
    raggedLearner.fit(ragged, y, t);
    expect(raggedLearner.effect(ragged.slice(0, 4))).toHaveLength(4);
  });

  it('causal-forest base learner paths for S/T/X learners', () => {
    // CausalForest.train interprets the last two columns of the matrix passed
    // by ForestBaseLearner as treatment/outcome. Build covariates accordingly
    // so rows have a binary column in the last-two slot.
    const n = 24;
    const rng = seeded(5);
    const Xs: number[][] = [];
    const Xt: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < n; i++) {
      const f = i / n;
      const d = i % 2;
      const out = 0.5 * d + (rng() - 0.5) * 0.1;
      // SLearner appends T, so D = last original covariate, Y = T.
      Xs.push([f, out, d]);
      // T/X learners pass X unchanged, so D = col n-2, Y = col n-1.
      Xt.push([f, d, out]);
      y.push(out);
      t.push(1 - d);
    }
    const forestConfig = { nTrees: 3, maxDepth: 2, minLeafSize: 2, seed: 3 };

    const s = new SLearner({ learnerType: 'causal-forest', forestConfig });
    s.fit(Xs, y, t);
    expect(s.isFitted).toBe(true);
    const se = s.effect(Xs);
    expect(se).toHaveLength(n);
    expect(se.every(v => Number.isFinite(v))).toBe(true);

    const tLearner = new TLearner({ learnerType: 'causal-forest', forestConfig });
    tLearner.fit(Xt, y, t);
    expect(tLearner.isFitted).toBe(true);
    expect(tLearner.effect(Xt).every(v => Number.isFinite(v))).toBe(true);

    const xLearner = new XLearner({ learnerType: 'causal-forest', forestConfig });
    xLearner.fit(Xt, y, t);
    expect(xLearner.isFitted).toBe(true);
    expect(xLearner.effect(Xt).every(v => Number.isFinite(v))).toBe(true);
    expect(Number.isFinite(xLearner.ate(Xt, t))).toBe(true);
  });

  it('linear base learner handles extreme collinearity without throwing', () => {
    const n = 20;
    const X: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < n; i++) {
      const v = (i - n / 2) * 1e6;
      X.push([v, 2 * v]);
      t.push(i % 2);
      y.push(i % 2 + (i % 3));
    }
    const learner = new SLearner();
    learner.fit(X, y, t);
    expect(learner.isFitted).toBe(true);
    expect(learner.effect(X.slice(0, 3))).toHaveLength(3);
  });
});

// ── CATE meta-learners edge cases ──────────────────────────────────────

describe('cate-meta-learners edge coverage', () => {
  const make = (n: number): { X: Matrix; T: Float64Array; Y: Float64Array } => {
    const rng = seeded(41);
    const rows: number[][] = [];
    const T = new Float64Array(n);
    const Y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const x = (rng() - 0.5) * 2;
      rows.push([x, x * x]);
      T[i] = i % 2;
      Y[i] = 1.5 * T[i]! + 0.5 * x;
    }
    return { X: new Matrix(rows), T, Y };
  };

  it('TLearner handles single-group and zero-sample edge cases', () => {
    const { X, T, Y } = make(10);
    const onlyTreated = new CMetaTLearner();
    onlyTreated.fit(X, new Float64Array(10).fill(1), Y);
    expect(onlyTreated.effect(X).length).toBe(10);
    expect(Number.isFinite(onlyTreated.ate().estimate)).toBe(true);

    const onlyControl = new CMetaTLearner();
    onlyControl.fit(X, new Float64Array(10), Y);
    expect(onlyControl.effect(X).length).toBe(10);

    const empty = new CMetaTLearner();
    expect(empty.ate()).toEqual({ estimate: 0, se: 0 });
    expect(empty.effect(X).length).toBe(10);
    void T;
  });

  it('TLearner handles shorter treatment vectors and mismatched prediction width', () => {
    const { X, Y } = make(10);
    const shortT = new Float64Array(6).fill(1);
    const learner = new CMetaTLearner();
    learner.fit(X, shortT, Y);
    expect(learner.effect(X).length).toBe(10);

    // Wide prediction matrix relative to fitted beta length.
    const wideRows: number[][] = [];
    for (let i = 0; i < 4; i++) wideRows.push([i * 0.2, i * 0.1, 0.3, -0.2]);
    const wide = new Matrix(wideRows);
    learner.fit(X, new Float64Array(10).fill(1), Y);
    const eff = learner.effect(wide);
    expect(eff.length).toBe(4);
    expect(Array.from(eff).every(v => Number.isFinite(v))).toBe(true);
  });

  it('XLearner before fit uses default propensity and zero betas', () => {
    const { X } = make(4);
    const learner = new CMetaXLearner();
    expect(learner.ate()).toEqual({ estimate: 0, se: 0 });
    const eff = learner.effect(X);
    expect(eff.length).toBe(4);
    expect(Array.from(eff).every(v => v === 0)).toBe(true);
  });

  it('XLearner handles tiny groups, zero rows, and shorter treatment vectors', () => {
    const oneRow = new Matrix([[0.5]]);
    const single = new CMetaXLearner();
    single.fit(oneRow, new Float64Array([1]), new Float64Array([2]));
    expect(single.effect(oneRow)[0]).toBe(0);

    const zero = new CMetaXLearner();
    zero.fit(new Matrix(0, 1), new Float64Array(0), new Float64Array(0));
    expect(zero.ate()).toEqual({ estimate: 0, se: 0 });

    const { X, Y } = make(10);
    const shortT = new Float64Array(5);
    for (let i = 0; i < 5; i++) shortT[i] = i % 2;
    const learner = new CMetaXLearner();
    learner.fit(X, shortT, Y);
    expect(learner.effect(X).length).toBe(10);
    expect(Number.isFinite(learner.ate().estimate)).toBe(true);
  });

  it('RLearner before fit and with shorter treatment/outcome vectors', () => {
    const empty = new CMetaRLearner();
    expect(empty.ate()).toEqual({ estimate: 0, se: 0 });
    expect(empty.effect(new Matrix([[0.2, 0.4]]))[0]).toBe(0);

    const { X, Y } = make(8);
    const shortT = new Float64Array(4);
    shortT[0] = 1; shortT[1] = 0; shortT[2] = 1; shortT[3] = 0;
    const shortY = new Float64Array(4);
    for (let i = 0; i < 4; i++) shortY[i] = i;
    const learner = new CMetaRLearner();
    learner.fit(X, shortT, shortY);
    const res = learner.ate();
    expect(Number.isFinite(res.estimate)).toBe(true);
    expect(res.se).toBeCloseTo(Math.sqrt(1 / 8), 10);
    void Y;
  });

  it('SLearner standalone ate uses reconstructed zero matrix', () => {
    const { X, T, Y } = make(12);
    const s = new CMetaSLearner();
    s.fit(X, T, Y);
    const ate = s.ate();
    expect(Number.isFinite(ate.estimate)).toBe(true);
    expect(ate.se).toBeGreaterThanOrEqual(0);
    expect(s.effect(X).length).toBe(12);
  });
});

// ── CATE fairness / IPW / fairness checks ──────────────────────────────

describe('cate-fairness edge coverage', () => {
  it('estimateCATE handles missing/NaN feature values and missing rows', () => {
    const rng = seeded(3);
    const data: number[][] = [];
    for (let i = 0; i < 40; i++) {
      const x = (rng() - 0.5) * 2;
      const t = i % 2;
      const y = 1 + 2 * t + 0.5 * x + 1.5 * t * x;
      data.push([t, y, x]);
    }
    // Missing/undefined entries in a feature column use 0 defaults.
    const raggedMissing = data.map((row, i) => {
      if (i === 0) return [row[0]!, row[1]!]; // missing feature
      if (i === 2) return [row[0]!, row[1]!, undefined as unknown as number];
      return row;
    });
    const { baselineATE, cateFn } = estimateCATE(raggedMissing, 0, 1, [2]);
    expect(Number.isFinite(baselineATE)).toBe(true);
    expect(Number.isFinite(cateFn([0]))).toBe(true);
    // Missing feature input to the returned function uses the fallback 0.
    expect(Number.isFinite(cateFn([]))).toBe(true);

    // NaN feature entries are skipped when computing the mean.
    const withNaN = data.map((row, i) => (i === 1 ? [row[0]!, row[1]!, NaN] : row));
    const nanRes = estimateCATE(withNaN, 0, 1, [2]);
    expect(typeof nanRes.baselineATE).toBe('number');
    expect(typeof nanRes.cateFn([0])).toBe('number');

    // All values for the feature column missing → mean falls back to 0.
    const allMissing = data.map(row => [row[0]!, row[1]!]);
    const res2 = estimateCATE(allMissing, 0, 1, [5]);
    expect(typeof res2.baselineATE).toBe('number');
    expect(typeof res2.cateFn([1])).toBe('number');

    // Missing treatment/outcome columns use 0 defaults.
    const shortRows = [[1, 2], [0, 3], [1, 4], [0, 5]];
    const res3 = estimateCATE(shortRows, 5, 6, []);
    expect(typeof res3.baselineATE).toBe('number');

    // Empty feature list and zero rows.
    const res4 = estimateCATE([], 0, 1, []);
    expect(typeof res4.baselineATE).toBe('number');
  });

  it('estimateIPW handles marginal, ragged, and separable propensity data', () => {
    const rng = seeded(7);
    const data: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = (rng() - 0.5) * 2;
      const t = i % 2;
      const y = 1 + t + 0.5 * x + (rng() - 0.5) * 0.1;
      data.push([x, t, y]);
    }

    // No covariates (marginal propensity path) with ragged rows.
    const ragged = data.map((row, i) => {
      if (i === 0) return [row[0]!, row[1]!]; // missing outcome
      if (i === 1) return [row[0]!]; // missing treatment & outcome
      if (i === 2) return [];
      return row;
    });
    const marginal = estimateIPW(ragged, 1, 2);
    expect(Number.isFinite(marginal.ate) || Number.isNaN(marginal.ate)).toBe(true);
    expect(marginal.se).toBeGreaterThanOrEqual(0);

    // Covariates with missing entries (rows too short or undefined values).
    const raggedCov = data.map((row, i) => {
      if (i === 0) return [];
      if (i === 1) return [undefined as unknown as number, row[1]!, row[2]!];
      if (i === 2) return [row[0]!, undefined as unknown as number, row[2]!];
      if (i === 3) return [row[0]!, row[1]!];
      return row;
    });
    const withCov = estimateIPW(raggedCov, 1, 2, [0]);
    expect(typeof withCov.ate).toBe('number');
    expect(typeof withCov.se).toBe('number');
    if (Number.isFinite(withCov.se)) expect(withCov.se).toBeGreaterThanOrEqual(0);

    // Perfectly separated treatment → extreme logit clipping.
    const sep: number[][] = [];
    for (let i = 0; i < 40; i++) {
      const x = i < 20 ? -50 : 50;
      const t = i < 20 ? 0 : 1;
      sep.push([x, t, 1 + 2 * t]);
    }
    const sepRes = estimateIPW(sep, 1, 2, [0]);
    expect(typeof sepRes.ate).toBe('number');
    expect(typeof sepRes.se).toBe('number');
  });

  it('checkFairness handles empty groups, missing names, and unequal scores', () => {
    const causes = [
      { name: 'A', score: 0.8 },
      { name: 'B', score: 0.2 },
      { name: 'C', score: 0.0 },
    ];
    const empty = checkFairness(causes, { team1: [] });
    expect(empty.fair).toBe(true);
    expect(empty.disparity).toBe(0);
    expect(empty.protectedGroup).toBe('');

    const missing = checkFairness(causes, { team1: ['missing'] });
    expect(missing.fair).toBe(true);

    const allGroup = checkFairness(causes, { team1: ['A', 'B', 'C'] });
    expect(allGroup.fair).toBe(true);

    const unfair = checkFairness(causes, { team1: ['A'] });
    expect(unfair.fair).toBe(false);
    expect(unfair.disparity).toBeGreaterThan(0);
    expect(unfair.protectedGroup).toBe('team1');
    expect(unfair.explanation).toContain('team1');
  });
});

// ── CATE unification ────────────────────────────────────────────────────

describe('cate-unified single-sample and dual-backend comparison', () => {
  const makeData = (n: number): { X: number[][]; y: number[]; t: number[] } => {
    const rng = seeded(13);
    const X: number[][] = [];
    const y: number[] = [];
    const t: number[] = [];
    for (let i = 0; i < n; i++) {
      const a = (rng() - 0.5) * 2;
      const b = (rng() - 0.5) * 2;
      X.push([a, b]);
      t.push(i % 2);
      y.push(1 + 2 * (i % 2) + a + 0.5 * b);
    }
    return { X, y, t };
  };

  it('compareCATEModels with a single observation hits n=1 concordance fallback', () => {
    const comp = compareCATEModels([[0.5, 0.1]], [3], [1], { nTrees: 2 });
    expect(comp.models).toHaveLength(3);
    expect(comp.correlations).toHaveLength(3);
    expect(comp.concordance).toBe(1);
  });

  it('unifiedCATE returns consistent shapes for each estimator', () => {
    const { X, y, t } = makeData(24);
    for (const est of ['linear', 'double-ml', 'causal-forest'] as const) {
      const res = unifiedCATE(X, y, t, est, { nTrees: 4, nFolds: 3 });
      expect(res.estimator).toBe(est);
      expect(res.cate).toHaveLength(X.length);
      expect(Number.isFinite(res.baselineATE) || Number.isNaN(res.baselineATE)).toBe(true);
      expect(res.cateSD).toBeGreaterThanOrEqual(0);
    }
    expect(() => unifiedCATE(X, y, t, 'bogus' as never)).toThrow(/Unknown CATE estimator/);
  });

  it('compareCATEModels produces pairwise correlations and rank concordance', () => {
    const { X, y, t } = makeData(36);
    const comp = compareCATEModels(X, y, t, { nTrees: 5 });
    expect(comp.models.map(m => m.name)).toEqual(['linear', 'double-ml', 'causal-forest']);
    for (const c of comp.correlations) {
      expect(typeof c.correlation).toBe('number');
      if (Number.isFinite(c.correlation)) {
        expect(c.correlation).toBeGreaterThanOrEqual(-1.0001);
        expect(c.correlation).toBeLessThanOrEqual(1.0001);
      }
    }
    expect(typeof comp.concordance).toBe('number');
    if (Number.isFinite(comp.concordance)) {
      expect(comp.concordance).toBeGreaterThanOrEqual(0);
      expect(comp.concordance).toBeLessThanOrEqual(1.0001);
    }
  });
});

// ── Bootstrap CI utilities ──────────────────────────────────────────────

describe('bootstrap-ci default and out-of-range alpha edge cases', () => {
  const data = [[0, 1], [1, 2], [0, 2], [1, 3]];
  const est = (rows: number[][]): number => {
    let s = 0;
    for (const r of rows) s += r[1]!;
    return s / Math.max(1, rows.length);
  };

  it('alpha out of range falls back to mean for both CI bounds', () => {
    const res = bootstrapATE(data, est, 10, -1, 42);
    expect(res.ciLow).toBe(res.ate);
    expect(res.ciHigh).toBe(res.ate);
    expect(res.se).toBeGreaterThanOrEqual(0);
  });

  it('n<2 returns point estimate without resampling', () => {
    const res = bootstrapATE([[1, 2]], est, 10, 0.05, 1);
    expect(res.ate).toBe(2);
    expect(res.ciLow).toBe(0);
    expect(res.ciHigh).toBe(0);
    expect(res.se).toBe(0);
  });

  it('parallelBootstrap default seeds in task, chunk, and sequential paths', async () => {
    const task = (rows: number[][], seed: number): number => rows.length * 1000 + seed;
    const single = await parallelBootstrap(data, task, 1);
    expect(single).toEqual([task(data, 0)]);

    const concurrent = await parallelBootstrap(data, task, 3);
    expect(concurrent).toHaveLength(3);
    expect(concurrent[0]).toBe(4000);
    expect(concurrent[1]).toBe(4101);

    const sequential = await parallelBootstrap(data, task, 3, undefined, 1);
    expect(sequential).toHaveLength(3);
    expect(sequential[0]).toBe(4000);
    expect(sequential[2]).toBe(4202);
  });

  it('bootstrapATEParallel over zero tasks handles empty estimates', async () => {
    const res = await bootstrapATEParallel(data, est, 0, 2, 0.05, 42);
    expect(Number.isNaN(res.ate)).toBe(true);
    expect(Number.isNaN(res.ciLow)).toBe(true);
    expect(Number.isNaN(res.ciHigh)).toBe(true);
    expect(Number.isNaN(res.se)).toBe(true);
  });
});

// ── Federated DP ────────────────────────────────────────────────────────

describe('federated-dp defaults and zero-weight aggregation', () => {
  it('laplace and gaussian mechanisms work with omitted seeds and delta', () => {
    const lap = laplaceMechanism(10, 2, 0.5);
    expect(lap.privatizedValue).toBeCloseTo(10 + lap.noiseAdded, 10);
    expect(Number.isFinite(lap.noiseAdded)).toBe(true);

    const lapZeroSens = laplaceMechanism(3, 0, 1, 42);
    expect(lapZeroSens.noiseAdded).toBe(0);
    expect(lapZeroSens.privatizedValue).toBe(3);

    const gauss = gaussianMechanism(5, 1, 1);
    expect(gauss.privatizedValue).toBeCloseTo(5 + gauss.noiseAdded, 10);
    expect(Number.isFinite(gauss.noiseAdded)).toBe(true);

    const gaussDefaultDelta = gaussianMechanism(5, 1, 1, undefined, 7);
    expect(Number.isFinite(gaussDefaultDelta.privatizedValue)).toBe(true);
  });

  it('computeATESensitivity handles zero group counts and normal groups', () => {
    expect(computeATESensitivity(10, 0, 5)).toBe(10);
    expect(computeATESensitivity(10, 5, 0)).toBe(10);
    expect(computeATESensitivity(10, 0, 0)).toBe(10);
    expect(computeATESensitivity(10, 5, 2)).toBe(5);
    expect(computeATESensitivity(10, 2, 5)).toBe(5);
  });

  it('federatedDMLWithDP throws when minNodes unmet and handles zero-sample nodes', () => {
    const zeroNodes = [
      { nodeId: 'a', localATE: 1, localSE: 0.1, nTreated: 0, nControl: 0, outcomeMax: 5 },
      { nodeId: 'b', localATE: 2, localSE: 0.2, nTreated: 0, nControl: 0, outcomeMax: 5 },
    ];
    expect(() => federatedDMLWithDP(zeroNodes, {
      epsilon: 1, mechanism: 'laplace', sensitivity: 1, minNodes: 3,
    })).toThrow(/at least 3 nodes/);

    const res = federatedDMLWithDP(zeroNodes, {
      epsilon: 1, mechanism: 'gaussian', delta: 1e-4, sensitivity: 1, minNodes: 1, seed: 5,
    });
    expect(res.nodes).toHaveLength(2);
    expect(res.nodes.every(n => n.sampleCount === 0)).toBe(true);
    expect(res.aggregation.aggregateValue).toBe(0);
    expect(res.aggregation.standardError).toBe(0);
    expect(res.aggregation.totalSamples).toBe(0);
    expect(res.aggregation.nodeCount).toBe(2);
    expect(res.aggregation.effectiveEpsilon).toBe(1);

    const lapRes = federatedDMLWithDP(zeroNodes, {
      epsilon: 0.5, mechanism: 'laplace', sensitivity: 1, minNodes: 2, seed: 9,
    });
    expect(lapRes.aggregation.totalSamples).toBe(0);
  });

  it('secureAggregate and totalPrivacyCost edge cases', () => {
    expect(secureAggregate([], [])).toBe(0);
    expect(secureAggregate([1, 2], [0, 0])).toBe(0);
    expect(secureAggregate([2, 4], [1, 3])).toBe(3.5);
    expect(totalPrivacyCost([])).toBe(0);
    expect(totalPrivacyCost([0.1, 0.2, 0.3])).toBeCloseTo(0.6, 10);
  });
});

// ── Uplift evaluation ───────────────────────────────────────────────────

describe('uplift evaluation degenerate and zero-effect cases', () => {
  const obs = (scores: number[], treatments: number[], outcomes: number[]): UpliftObservation[] =>
    scores.map((score, i) => ({
      score,
      treatment: treatments[i]!,
      outcome: outcomes[i]!,
    }));

  it('empty and one-arm observations return zero metrics', () => {
    const empty = evaluateUplift([]);
    expect(empty).toEqual({
      auuc: 0, qiniCoefficient: 0,
      upliftAt10: 0, upliftAt20: 0, upliftAt50: 0,
      curve: [],
    });

    const allTreated = evaluateUplift(obs([1, 2], [1, 1], [3, 4]));
    expect(allTreated.auuc).toBe(0);
    expect(allTreated.curve).toEqual([]);

    const allControl = evaluateUplift(obs([1, 2], [0, 0], [3, 4]));
    expect(allControl.qiniCoefficient).toBe(0);
    expect(allControl.curve).toEqual([]);
  });

  it('zero overall ATE hits qini fallback and unnormalized area paths', () => {
    const observations = obs(
      [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
      [1, 0, 1, 0, 1, 0, 1, 0],
      [1, 1, 1, 1, 1, 1, 1, 1],
    );
    const ev = evaluateUplift(observations);
    expect(ev.qiniCoefficient).toBe(0);
    expect(Number.isFinite(ev.auuc)).toBe(true);
    expect(Math.abs(ev.auuc)).toBeLessThan(0.05);
    expect(ev.curve).toHaveLength(8);
    expect(ev.upliftAt50).toBe(0);

    const nonNormalized = evaluateUplift(observations, false);
    expect(Number.isFinite(nonNormalized.auuc)).toBe(true);
    expect(nonNormalized.curve).toHaveLength(8);
  });

  it('random-control-comparison edge: both treatment groups present and reversed ordering', () => {
    const observations = obs(
      [4, 3, 2, 1, 2, 1, 0.5, 0.2],
      [1, 1, 1, 1, 0, 0, 0, 0],
      [5, 4, 3, 2, 1, 0, 0, 0],
    );
    const ev = evaluateUplift(observations);
    expect(ev.auuc).toBeGreaterThan(0);
    expect(ev.curve).toHaveLength(8);
    expect(Number.isFinite(ev.qiniCoefficient)).toBe(true);
  });

  it('upliftAtK returns zero when the top-k slice has a single arm', () => {
    const observations = obs(
      [0.9, 0.8, 0.7, 0.6],
      [1, 1, 0, 0],
      [5, 4, 1, 0],
    );
    expect(upliftAtK(observations, 0.5)).toBe(0);
    expect(upliftAtK(observations, 1)).toBeCloseTo(4, 10);
    expect(upliftAtK([], 0.5)).toBe(0);
  });

  it('compareUpliftModels handles zero-AUUC baseline and positive/negative numerators', () => {
    const good = obs(
      [4, 3, 2, 1, 2, 1, 0.5, 0.2],
      [1, 1, 1, 1, 0, 0, 0, 0],
      [5, 4, 3, 2, 1, 0, 0, 0],
    );
    const degenerate = obs([1, 2], [1, 1], [3, 4]);
    expect(compareUpliftModels(good, degenerate)).toBe(Infinity);

    const flat = obs(
      [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
      [1, 0, 1, 0, 1, 0, 1, 0],
      [0, 0, 0, 0, 0, 0, 0, 0],
    );
    expect(compareUpliftModels(flat, degenerate)).toBe(0);
  });
});

// ── Refutation advanced / extensions / portal ───────────────────────────

describe('refutation extensions and advanced defaults/ragged rows', () => {
  const simpleEstimate = (data: number[][]): { ate: number; se: number } => {
    let sumT = 0, sumY = 0, sumTY = 0, sumT2 = 0, n = 0;
    for (const row of data) {
      const t = row[0] ?? 0;
      const y = row[1] ?? 0;
      sumT += t; sumY += y; sumTY += t * y; sumT2 += t * t; n++;
    }
    const denom = n * sumT2 - sumT * sumT;
    const ate = denom === 0 ? 0 : (n * sumTY - sumT * sumY) / denom;
    return { ate, se: 0.1 };
  };

  const data = (() => {
    const rows: number[][] = [];
    for (let i = 0; i < 30; i++) {
      const t = i % 2;
      rows.push([t, 1 + 2 * t + (i % 5) * 0.1]);
    }
    return rows;
  })();

  it('refuteAddUnobservedCommonCause defaults and ragged rows', () => {
    const def = refuteAddUnobservedCommonCause(data, 0, 1, simpleEstimate);
    expect(def.method).toBe('add_unobserved_common_cause');
    expect(Number.isFinite(def.originalEstimate)).toBe(true);
    expect(Number.isFinite(def.newEstimate)).toBe(true);
    expect(def.pValue).toBeGreaterThan(0);
    expect(def.pValue).toBeLessThanOrEqual(1);
    expect(def.isRobust).toBe(def.pValue > 0.05);

    const ragged = [
      [1],
      [0],
      [],
      [1, 3],
      [0, 1],
      ...data.slice(0, 10),
    ];
    const r1 = refuteAddUnobservedCommonCause(ragged, 0, 1, simpleEstimate, {
      confoundCorrelation: 0.5, numSimulations: 5, seed: 11,
    });
    expect(Number.isFinite(r1.newEstimate)).toBe(true);
    expect(r1.pValue).toBeGreaterThan(0);
    expect(r1.pValue).toBeLessThanOrEqual(1);

    const r2 = refuteAddUnobservedCommonCause(data, 0, 1, simpleEstimate, {
      confoundCorrelation: 1.5, numSimulations: 3, seed: 12,
    });
    expect(Number.isFinite(r2.newEstimate)).toBe(true);
  });

  it('refuteRandomCommonCause defaults, ragged rows, and strength zero', () => {
    const def = refuteRandomCommonCause(data, 0, 1, simpleEstimate);
    expect(def.method).toBe('random_common_cause');
    expect(def.pValue).toBeGreaterThan(0);
    expect(def.pValue).toBeLessThanOrEqual(1);
    expect(def.isRobust).toBe(def.pValue > 0.05);

    const ragged = [
      [1],
      [0],
      [],
      [1, 3],
      [0, 1],
      ...data.slice(0, 10),
    ];
    const r = refuteRandomCommonCause(ragged, 0, 1, simpleEstimate, {
      numSimulations: 4, confoundStrength: 0, seed: 8,
    });
    expect(Number.isFinite(r.newEstimate)).toBe(true);
    expect(r.pValue).toBeGreaterThan(0);
    expect(r.pValue).toBeLessThanOrEqual(1);
  });

  it('refuteDummyOutcome defaults and ragged rows', () => {
    const def = refuteDummyOutcome(data, 0, 1, simpleEstimate);
    expect(def.method).toBe('dummy_outcome');
    expect(def.pValue).toBeGreaterThan(0);
    expect(def.pValue).toBeLessThanOrEqual(1);
    expect(typeof def.isRobust).toBe('boolean');

    const ragged = [
      [1],
      [0],
      [],
      [1, 3],
      [0, 1],
      ...data.slice(0, 10),
    ];
    const r = refuteDummyOutcome(ragged, 0, 1, simpleEstimate, {
      numSimulations: 4, seed: 8,
    });
    expect(Number.isFinite(r.newEstimate)).toBe(true);
    expect(r.pValue).toBeGreaterThan(0);
    expect(r.pValue).toBeLessThanOrEqual(1);

    // Original effect zero → threshold uses the small numeric floor.
    const zeroEst = (): { ate: number; se: number } => ({ ate: 0, se: 1 });
    const z = refuteDummyOutcome(data, 0, 1, zeroEst, { numSimulations: 6, seed: 2 });
    expect(z.newEstimate).toBe(0);
    expect(z.pValue).toBeCloseTo(1 / 7, 10);
  });

  it('runAllRefutations defaults and robust verdict on zero-effect data', () => {
    const zeroY = data.map(row => [row[0]!, 0]);
    const zeroEst = (): { ate: number; se: number } => ({ ate: 0, se: 1 });
    const res = runAllRefutations(zeroY, 0, 1, zeroEst, {
      numSimulations: 12, seed: 21,
    });
    expect(res.results).toHaveLength(7);
    expect(res.originalATE).toBe(0);
    expect(res.runtimeMs).toBeGreaterThanOrEqual(0);
    expect(res.robustFraction).toBeGreaterThanOrEqual(0);
    expect(res.verdict).toMatch(/^(robust|inconclusive|sensitive)$/);

    // With default options (no seed/numSimulations) the portal still runs.
    const defaults = runAllRefutations(zeroY.slice(0, 6), 0, 1, zeroEst);
    expect(defaults.results).toHaveLength(7);
    expect(defaults.robustFraction).toBeGreaterThanOrEqual(0);
  });

  it('runAllRefutations catches individual refuter failures on malformed rows', () => {
    const malformed: number[][] = [[0, 0], [1, 1]];
    malformed.push(null as unknown as number[]);
    const constantEst = (): { ate: number; se: number } => ({ ate: 0, se: 1 });
    const res = runAllRefutations(malformed, 0, 1, constantEst, {
      numSimulations: 2, seed: 3,
    });
    expect(res.results).toHaveLength(7);
    expect(res.results.every(r => r.pValue === 1 && r.isRobust === false)).toBe(true);
    expect(res.results.every(r => r.newEstimate === 0)).toBe(true);
    expect(res.robustFraction).toBe(0);
    expect(res.verdict).toBe('sensitive');

    const report = generateRefutationReport(res);
    expect(report.markdown).toContain('SENSITIVE');
    expect(report.html).toContain('0/7');
    expect(report.json).toBe(res);
  });

  it('refuteSimulatedOutcome handles estimator returning zero and reports p-value branches', () => {
    const zeroEst = (): { ate: number; se: number } => ({ ate: 0, se: 1 });
    const r = refuteSimulatedOutcome(data, 0, 1, zeroEst, { numSimulations: 5, seed: 1 });
    expect(r.pValue).toBe(0);
    expect(r.isRobust).toBe(true);
    expect(r.newEstimate).toBe(0);

    const nonZeroEst = (): { ate: number; se: number } => ({ ate: 2, se: 0.1 });
    const r2 = refuteSimulatedOutcome(data, 0, 1, nonZeroEst, { numSimulations: 5, seed: 1 });
    expect(r2.pValue).toBe(0.5);
    expect(Number.isFinite(r2.newEstimate)).toBe(true);
  });
});

// ── Backdoor mincost / exhaustive minimal sets ──────────────────────────

describe('backdoor exhaustive minimal and mincost subset selection', () => {
  // Backdoor path X ← A ← B → Y. Conditioning on either A or B blocks it,
  // and both A and B are admissible ancestors of X.
  function chainConfounderGraph(): CausalGraph {
    const g = new CausalGraph(['A', 'B', 'X', 'Y']);
    g.addEdge('B', 'A');
    g.addEdge('A', 'X');
    g.addEdge('B', 'Y');
    g.addEdge('X', 'Y');
    return g;
  }

  it('findAllMinimal returns a minimal set and exercises multiple minimal sets', () => {
    const g = chainConfounderGraph();
    const set = findAllMinimal(g, 'X', 'Y', ['A', 'B']);
    expect(set.length).toBe(1);
    expect(['A', 'B']).toContain(set[0]);

    const viaMethod = findBackdoorAdjustmentSet(g, 'X', 'Y', 'exhaustive');
    expect(viaMethod.length).toBe(1);
  });

  it('findMinCost prefers the lower-cost valid subset over the efficient baseline', () => {
    const g = chainConfounderGraph();
    // Nodes/columns: X=0, A=1, B=2, Y=3.
    // Make A uncorrelated with X and B strongly correlated with X.
    const data: number[][] = [];
    for (let i = 0; i < 60; i++) {
      const x = i % 2;
      const b = x; // high correlation with X
      const a = (i * 7) % 5; // weak/limited correlation with X
      const y = 1 + 2 * x + a + (i % 3) * 0.1;
      data.push([x, a, b, y]);
    }
    const nodeIndex = new Map<string, number>([
      ['X', 0], ['A', 1], ['B', 2], ['Y', 3],
    ]);

    // Sanity: both singleton sets block the backdoor path.
    expect(verifyBackdoorBlock(g, 'X', 'Y', ['A'])).toBe(true);
    expect(verifyBackdoorBlock(g, 'X', 'Y', ['B'])).toBe(true);

    const expectedEfficient = findBackdoorAdjustmentSet(g, 'X', 'Y', 'efficient');
    expect(expectedEfficient.length).toBe(1);

    const chosen = findMinCost(g, 'X', 'Y', ['A', 'B'], data, nodeIndex);
    expect(chosen.length).toBe(1);

    // Fallback paths: missing data/nodeIndex/treatment index.
    const fallback = findMinCost(g, 'X', 'Y', ['A', 'B']);
    expect(fallback.length).toBe(1);
    const noTreatIndex = findMinCost(g, 'X', 'Y', ['A', 'B'], data, new Map([['A', 1], ['B', 2]]));
    expect(noTreatIndex.length).toBe(1);
    const missingCandidateIndex = findMinCost(
      g, 'X', 'Y', ['A', 'B'], data, new Map([['X', 0], ['A', 1]]),
    );
    expect(missingCandidateIndex.length).toBe(1);

    // Invalid method falls through to minimal.
    const invalidMethod = findBackdoorAdjustmentSet(
      g, 'X', 'Y', 'not-a-method' as never,
    );
    expect(invalidMethod.length).toBeLessThanOrEqual(2);
  });
});

// ── Do-calculus reachable recursion edges ───────────────────────────────

describe('do-calculus recursion paths', () => {
  it('tryIDAlgorithm restricts to outcome ancestors and adds W nodes', () => {
    const g1 = new CausalGraph(['X', 'Y', 'W']);
    g1.addEdge('X', 'Y');
    const r1 = tryIDAlgorithm(g1, 'X', 'Y');
    expect(r1.identifiable).toBe(true);

    const g2 = new CausalGraph(['Z', 'X', 'Y']);
    g2.addEdge('Z', 'X');
    g2.addEdge('X', 'Y');
    const r2 = tryIDAlgorithm(g2, 'X', 'Y');
    expect(r2.identifiable).toBe(true);
    expect(r2.expressionType).toBe('id_algorithm');
  });

  it('identifyByDoCalculus handles bow plus alternative path and frontdoor fallback', () => {
    // Bow graph with an additional mediator path: the bow-specific guard is
    // skipped and the ID algorithm handles the recursive case.
    const g = new CausalGraph(['X', 'M', 'Y']);
    g.addEdge('X', 'Y');
    g.addEdge('Y', 'X');
    g.addEdge('X', 'M');
    g.addEdge('M', 'Y');
    const r = identifyByDoCalculus(g, 'X', 'Y');
    expect(r).toHaveProperty('identifiable');
    expect(r).toHaveProperty('explanation');

    // Pure bow graph still detected as non-identifiable.
    const bow = new CausalGraph(['X', 'Y']);
    bow.addEdge('X', 'Y');
    bow.addEdge('Y', 'X');
    const rm = identifyByDoCalculus(bow, 'X', 'Y');
    expect(rm.identifiable).toBe(false);
    expect(rm.explanation).toMatch(/Bow graph/);
  });
});

// ── Sensitivity moderate branches ───────────────────────────────────────

describe('sensitivity moderate robustness thresholds', () => {
  it('eValueSensitivity returns moderate interpretation for RR in [1.5, 3)', () => {
    const res = eValueSensitivity(0.5);
    expect(res.eValue).toBeGreaterThan(1.5);
    expect(res.eValue).toBeLessThan(3);
    expect(res.interpretation).toContain('moderate robustness');
  });

  it('robustnessValue reports MODERATE for RV between 1.5 and 2', () => {
    const res = robustnessValue(0.4, 0.2, 18);
    expect(res.rv).toBeGreaterThan(1.5);
    expect(res.rv).toBeLessThanOrEqual(2);
    expect(res.interpretation).toContain('MODERATE');
  });
});

// ── CausalAnalysis.do identifiability guard + frontdoor ─────────────────

describe('CausalAnalysis do() identifiability guard', () => {
  class NullIdentifyAnalysis extends CausalAnalysis {
    override identify(): null {
      return null;
    }
  }

  it('do returns null when the estimand cannot be identified', () => {
    const g = new CausalGraph(['Z', 'T', 'Y']);
    g.addEdge('Z', 'T');
    g.addEdge('Z', 'Y');
    g.addEdge('T', 'Y');
    const data: number[][] = [];
    for (let i = 0; i < 20; i++) {
      const z = i % 2;
      const t = (i + z) % 2;
      const y = 1 + t + z;
      data.push([z, t, y]);
    }
    const analysis = new NullIdentifyAnalysis();
    analysis.ingest(data, ['Z', 'T', 'Y'], 'T', 'Y').model(g);
    expect(analysis.identify()).toBeNull();
    expect(analysis.do(1)).toBeNull();
    expect(analysis.analyze()).toBeNull();
  });

  it('do returns a finite interventional prediction when identified', () => {
    const g = new CausalGraph(['Z', 'T', 'Y']);
    g.addEdge('Z', 'T');
    g.addEdge('Z', 'Y');
    g.addEdge('T', 'Y');
    const data: number[][] = [];
    for (let i = 0; i < 40; i++) {
      const z = (i % 5) / 4;
      const t = (i % 2);
      const y = 1 + 2 * t + 0.5 * z;
      data.push([z, t, y]);
    }
    const analysis = new CausalAnalysis();
    analysis.ingest(data, ['Z', 'T', 'Y'], 'T', 'Y').model(g);
    const value = analysis.do(1);
    expect(value).not.toBeNull();
    expect(Number.isFinite(value!)).toBe(true);
  });

  it('effect-estimation tiny-group paths stay finite', () => {
    const graph = new CausalGraph(['T', 'Y']);
    graph.addEdge('T', 'Y');
    const nodeIndex = new Map<string, number>([['T', 0], ['Y', 1]]);
    // Single treated row hits pooledVar's n < 2 guard.
    const tiny = [[1, 5], [0, 1], [0, 2], [0, 3]];
    const adj = adjustBackdoor(graph, 'T', 'Y', tiny, nodeIndex);
    expect(Number.isFinite(adj.ate) || Number.isNaN(adj.ate)).toBe(true);

    // Fewer observations than covariates hits fitOLS' small-n fallback.
    const small = [[1, 5, 0.1, 0.2], [0, 2, 0.3, 0.4]];
    const dr = estimateDoublyRobust(small, 0, 1, [2, 3]);
    expect(typeof dr.ate).toBe('number');
  });
});

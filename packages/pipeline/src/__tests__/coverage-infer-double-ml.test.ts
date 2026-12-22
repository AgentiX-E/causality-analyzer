/**
 * Coverage-focused behavioral tests for Double ML, Causal Forest, and the
 * DML/DR estimator families.
 *
 * Targets uncovered branches and edge cases: small-sample paths, singular
 * designs, constant treatments, cross-fitting guards, legacy compatibility
 * APIs, and unfitted/error handling.
 */
import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import {
  DoubleMLPLR,
  DoubleMLPLIV,
  linearModel,
  polynomialModel,
  doubleMLATE,
  doubleMLCATE,
  testHeterogeneity,
} from '../infer/double-ml.js';
import { CausalForest } from '../infer/causal-forest.js';
import {
  LinearDML,
  CausalForestDML,
  NonParamDML,
} from '../infer/dml-estimators.js';
import {
  LinearDRLearner,
  ForestDRLearner,
} from '../infer/dr-estimators.js';

// ── Deterministic helpers ─────────────────────────────────────────────

function seeded(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function makeLinearData(n: number, p: number, seed = 7): {
  X: number[][];
  T: number[];
  Y: number[];
  Z: number[];
} {
  const rng = seeded(seed);
  const X: number[][] = [];
  const T: number[] = [];
  const Y: number[] = [];
  const Z: number[] = [];
  for (let i = 0; i < n; i++) {
    const row = Array.from({ length: p }, () => rng() * 2 - 1);
    const z = rng() * 2 - 1;
    const t = 0.8 * z + (rng() - 0.5) * 0.4;
    const y = 2 * t + 0.4 * row[0] + (rng() - 0.5) * 0.2;
    X.push(row);
    T.push(t);
    Y.push(y);
    Z.push(z);
  }
  return { X, T, Y, Z };
}

function toMatrix(X: number[][]): Matrix {
  return new Matrix(X);
}

// ── double-ml.ts ──────────────────────────────────────────────────────

describe('double-ml — DoubleMLPLR edge paths', () => {
  it('uses single-split path for tiny n and returns finite estimates', () => {
    const X = new Matrix([[0.5], [-0.2], [0.8], [0.1], [-0.4]]);
    const D = Float64Array.from([0.2, 0.4, 0.1, 0.7, 0.3]);
    const Y = Float64Array.from([1.0, 0.8, 1.4, 0.5, 0.9]);
    const est = new DoubleMLPLR({ nFolds: 5, seed: 3 }).fit(X, D, Y);
    const ate = est.ate();
    expect(Number.isFinite(ate.estimate)).toBe(true);
    expect(ate.se).toBeGreaterThan(0);
    expect(est.theta).toBe(ate.estimate);
    expect(est.se).toBe(ate.se);
    const eff = est.effect(X);
    expect(eff.length).toBe(5);
    expect(Array.from(eff).every(v => v === ate.estimate)).toBe(true);
  });

  it('handles n=1 (uses max(1,n) in SE) and constant treatment degeneracy', () => {
    const tiny = new DoubleMLPLR().fit(
      new Matrix([[1]]),
      Float64Array.from([1]),
      Float64Array.from([2]),
    );
    expect(tiny.ate().estimate).toBe(2);
    expect(tiny.ate().se).toBe(1);

    const n = 20;
    const X = Matrix.ones(n, 1);
    const constD = new Float64Array(n); // constant treatment -> den = 0
    const Y = new Float64Array(n).map((_, i) => i);
    const est = new DoubleMLPLR({ nFolds: 2, seed: 5 }).fit(X, constD, Y);
    // Every fold has dTilde = 0 so no fold contributes; theta remains 0.
    expect(est.theta).toBe(0);
    expect(est.se).toBe(0);
  });

  it('skips folds whose training split is smaller than d+1', () => {
    const n = 15;
    const d = 15; // d+1 = 16 > trainIdx (12)
    const X = new Matrix(
      Array.from({ length: n }, (_, i) =>
        Array.from({ length: d }, (_, j) => (i * (j + 1)) % 7 / 7),
      ),
    );
    const D = Float64Array.from({ length: n }, (_, i) => i / n);
    const Y = Float64Array.from({ length: n }, (_, i) => (i % 5) / 5);
    const est = new DoubleMLPLR({ nFolds: 5 }).fit(X, D, Y);
    expect(est.theta).toBe(0);
    expect(est.se).toBe(0);
  });

  it('cross-fits on larger samples with multiple folds and reports variance', () => {
    const { X, T, Y } = makeLinearData(80, 1, 11);
    const est = new DoubleMLPLR({ nFolds: 4, seed: 2 }).fit(
      toMatrix(X),
      Float64Array.from(T),
      Float64Array.from(Y),
    );
    expect(Number.isFinite(est.theta)).toBe(true);
    expect(est.se).toBeGreaterThanOrEqual(0);
    expect(est.ate().estimate).toBe(est.theta);
  });
});

describe('double-ml — DoubleMLPLIV', () => {
  it('runs cross-fitted IV on a larger sample and returns constant effect', () => {
    const { X, T, Y, Z } = makeLinearData(60, 1, 13);
    const est = new DoubleMLPLIV({ nFolds: 3, seed: 4 }).fitIV(
      toMatrix(X),
      Float64Array.from(Z),
      Float64Array.from(T),
      Float64Array.from(Y),
    );
    const ate = est.ate();
    expect(Number.isFinite(ate.estimate)).toBe(true);
    expect(ate.se).toBeGreaterThanOrEqual(0);
    const eff = est.effect(toMatrix(X));
    expect(eff.length).toBe(60);
    expect(Array.from(eff).every(v => v === ate.estimate)).toBe(true);
  });

  it('supports small-n single-split path and skips oversized folds', () => {
    const X = new Matrix([[0.1], [0.4], [0.2], [0.9], [0.5]]);
    const Z = Float64Array.from([0.2, 0.5, 0.1, 0.8, 0.4]);
    const D = Float64Array.from([0.3, 0.6, 0.2, 0.9, 0.5]);
    const Y = Float64Array.from([1, 2, 0.5, 3, 1.5]);
    const est = new DoubleMLPLIV({ nFolds: 5 }).fitIV(X, Z, D, Y);
    expect(Number.isFinite(est.ate().estimate)).toBe(true);

    // Constant instrument -> denominator d2 = 0 in single-split fallback
    const constZ = Float64Array.from([1, 1, 1, 1, 1]);
    const estZero = new DoubleMLPLIV().fitIV(X, constZ, D, Y);
    expect(estZero.ate().estimate).toBe(0);

    // Large d makes every fold's training split too small
    const n = 15;
    const d = 15;
    const bigX = new Matrix(
      Array.from({ length: n }, (_, i) =>
        Array.from({ length: d }, (_, j) => ((i + 1) * (j + 2)) % 5 / 5),
      ),
    );
    const z = Float64Array.from({ length: n }, (_, i) => (i % 4) / 4);
    const dd = Float64Array.from({ length: n }, (_, i) => (i % 3) / 3);
    const yy = Float64Array.from({ length: n }, (_, i) => (i % 7) / 7);
    const skipped = new DoubleMLPLIV({ nFolds: 5 }).fitIV(bigX, z, dd, yy);
    expect(skipped.ate().estimate).toBe(0);
    expect(skipped.ate().se).toBe(0);
  });

  it('rejects fit() and directs callers to fitIV()', () => {
    const est = new DoubleMLPLIV();
    expect(() =>
      est.fit(Matrix.ones(3, 1), new Float64Array(3), new Float64Array(3)),
    ).toThrow(/fitIV/);
  });
});

describe('double-ml — nuisance models and legacy wrappers', () => {
  it('linearModel handles small and singular designs', () => {
    // n < d + 1 -> solveOLS returns zero coefficients
    const small = linearModel();
    small.fit([[1, 2]], [5]);
    expect(small.predict([[1, 2], [3, 4]])).toEqual([0, 0]);

    // Collinear columns trigger singular-pivot skip
    const singular = linearModel();
    singular.fit([[1, 2], [2, 4], [3, 6]], [1, 2, 3]);
    const preds = singular.predict([[1, 2], [2, 4]]);
    expect(preds.length).toBe(2);
    expect(preds.every(v => Number.isFinite(v))).toBe(true);

    // Normal fit recovers linear mapping
    const normal = linearModel();
    normal.fit([[1, 0], [0, 1], [1, 1], [2, 1]], [3, 5, 8, 11]);
    const p = normal.predict([[2, 1]]);
    expect(p[0]).toBeGreaterThan(9);
    expect(p[0]).toBeLessThan(13);
  });

  it('polynomialModel fits nonlinear data and respects degree/defaults', () => {
    const poly = polynomialModel(); // default degree 2
    const X = [[0], [1], [2], [3], [4], [5]];
    const y = [1, 2, 5, 10, 17, 26]; // x^2 + 1
    poly.fit(X, y);
    const preds = poly.predict([[2], [3]]);
    expect(preds[0]).toBeCloseTo(5, 1);
    expect(preds[1]).toBeCloseTo(10, 1);

    // Custom degree
    const cubic = polynomialModel(3);
    cubic.fit([[0], [1], [2], [3], [4], [5], [6]], [0, 1, 8, 27, 64, 125, 216]);
    expect(cubic.predict([[3]])[0]).toBeCloseTo(27, 1);
  });

  it('doubleMLATE / doubleMLCATE wrap the PLR estimator with options', () => {
    const { X, T, Y } = makeLinearData(40, 1, 17);
    const ate = doubleMLATE(X, Y, T, { nFolds: 2, seed: 9 });
    expect(Number.isFinite(ate.ate)).toBe(true);
    expect(ate.se).toBeGreaterThanOrEqual(0);

    const { cateFn, baselineATE } = doubleMLCATE(X, Y, T, { nFolds: 2, seed: 9 });
    expect(Number.isFinite(baselineATE)).toBe(true);
    expect(cateFn(X[0]!)).toBeCloseTo(baselineATE, 10);
  });

  it('testHeterogeneity reports non-significant for too-small groups', () => {
    const X = [[0], [1], [0], [1]];
    const y = [1, 2, 3, 4];
    const t = [0, 1, 0, 1];
    const res = testHeterogeneity(X, y, t);
    expect(res.significant).toBe(false);
    expect(res.pValue).toBe(1.0);
    expect(res.statistic).toBe(0);

    // Constant effect produces no high/low separation and stays non-significant
    const many = Array.from({ length: 30 }, (_, i) => [i % 3]);
    const res2 = testHeterogeneity(many, many.map((_, i) => i % 2), many.map((_, i) => i % 2));
    expect(typeof res2.statistic).toBe('number');
    expect(res2.pValue).toBeGreaterThanOrEqual(0);
    expect(res2.pValue).toBeLessThanOrEqual(1);
  });
});

// ── causal-forest.ts ──────────────────────────────────────────────────

describe('causal-forest — edge paths and legacy API', () => {
  it('returns empty/zero results before fitting', () => {
    const forest = new CausalForest();
    const eff = forest.effect(new Matrix([[1], [2]]));
    expect(Array.from(eff)).toEqual([0, 0]);
    expect(forest.ate()).toEqual({ estimate: 0, se: 0 });
  });

  it('handles tiny samples where honesty split cannot form a tree', () => {
    const X = new Matrix([[1], [2], [3], [4]]);
    const D = Float64Array.from([1, 0, 1, 0]);
    const Y = Float64Array.from([2, 1, 4, 3]);
    const forest = new CausalForest({ numTrees: 3, minNodeSize: 5 }).fit(X, D, Y);
    // No trees built: effect zeros and ate se=0, but n>0 still computes ate
    expect(Array.from(forest.effect(X))).toEqual([0, 0, 0, 0]);
    const ate = forest.ate();
    expect(ate.estimate).toBe(0);
    expect(ate.se).toBe(0);
  });

  it('skips trees when estimation half has fewer than 2 samples', () => {
    const n = 6;
    const X = new Matrix(Array.from({ length: n }, (_, i) => [i / n]));
    const D = Float64Array.from({ length: n }, (_, i) => (i % 2));
    const Y = Float64Array.from({ length: n }, (_, i) => i);
    // honestySplit = floor(6 * 0.9) = 5 (>= minNodeSize 2), estimation = 1
    const forest = new CausalForest({
      numTrees: 2,
      minNodeSize: 2,
      maxDepth: 2,
      honestyFraction: 0.9,
    }).fit(X, D, Y);
    expect(Array.from(forest.effect(X))).toEqual([0, 0, 0, 0, 0, 0]);
  });

  it('handles pivot swaps and singular nuisance design', () => {
    const n = 24;
    // Small X values make feature/covariate cross-products larger than
    // diagonal self-products, forcing pivot row swaps in the OLS solver.
    const smallX = new Matrix(
      Array.from({ length: n }, (_, i) => [0.05 + 0.01 * (i % 4)]),
    );
    const D = Float64Array.from({ length: n }, (_, i) => (i % 3) / 2);
    const Y = Float64Array.from({ length: n }, (_, i) => 1 + (i % 5));
    const forestSmall = new CausalForest({
      numTrees: 3,
      minNodeSize: 3,
      maxDepth: 2,
    }).fit(smallX, D, Y);
    expect(Number.isFinite(forestSmall.ate().estimate)).toBe(true);

    // Constant feature => rank-deficient XtX triggers small-pivot skip
    const constX = new Matrix(
      Array.from({ length: n }, () => [1]),
    );
    const forestConst = new CausalForest({
      numTrees: 3,
      minNodeSize: 3,
      maxDepth: 2,
    }).fit(constX, D, Y);
    expect(Number.isFinite(forestConst.ate().estimate)).toBe(true);
  });

  it('builds actual trees with mtry and produces predictions/CI APIs', () => {
    const { X, T, Y } = makeLinearData(60, 2, 21);
    const forest = new CausalForest({
      numTrees: 6,
      minNodeSize: 3,
      maxDepth: 3,
      mtry: 1,
      seed: 5,
    }).fit(toMatrix(X), Float64Array.from(T), Float64Array.from(Y));
    const effects = forest.effect(toMatrix(X.slice(0, 5)));
    expect(effects.length).toBe(5);
    expect(Array.from(effects).every(v => Number.isFinite(v))).toBe(true);

    const preds = forest.predict(X.slice(0, 3));
    expect(preds.length).toBe(3);
    const ci = forest.predictWithCI(X.slice(0, 2));
    expect(ci.length).toBe(2);
    expect(ci[0].lower).toBeLessThanOrEqual(ci[0].point);
    expect(ci[0].upper).toBeGreaterThanOrEqual(ci[0].point);
    expect(Number.isFinite(forest.predictOne(X[0]!))).toBe(true);
    expect(forest.getResult().ate).toBeCloseTo(forest.ate().estimate, 10);
  });

  it('supports legacy train() with non-array matrix-like input', () => {
    const rows = [
      [0.2, 0.4, 1, 2.0],
      [0.7, 0.1, 0, 1.0],
      [0.3, 0.8, 1, 2.4],
      [0.9, 0.2, 0, 0.8],
      [0.4, 0.5, 1, 1.9],
      [0.6, 0.9, 0, 1.1],
    ];
    const matrixLike = {
      sliced: () => ({ to2DArray: () => rows }),
    };
    const forest = new CausalForest({
      numTrees: 3,
      minNodeSize: 2,
      maxDepth: 2,
    }).train(matrixLike);
    expect(Array.from(forest.effect(new Matrix([[0.2, 0.4]]))).length).toBe(1);
  });
});

// ── dml-estimators.ts ─────────────────────────────────────────────────

describe('dml-estimators', () => {
  const { X, T, Y } = makeLinearData(60, 1, 23);

  it('LinearDML supports alpha levels and confidence intervals', () => {
    // Default constructor exercises config fallbacks
    new LinearDML();
    const dml = new LinearDML({ nFolds: 2, seed: 4 });
    expect(dml.isFitted).toBe(false);
    expect(() => dml.effect(X)).toThrow(/not fitted/i);
    dml.fit(X, Y, T);
    expect(dml.isFitted).toBe(true);
    const eff = dml.effect(X.slice(0, 4));
    expect(eff.length).toBe(4);
    expect(Number.isFinite(dml.baselineATE)).toBe(true);

    const [lo01, hi01] = dml.effectInterval(X.slice(0, 2), 0.01);
    const [lo10, hi10] = dml.effectInterval(X.slice(0, 2), 0.10);
    const [lo05, hi05] = dml.effectInterval(X.slice(0, 2));
    expect(lo01[0]).toBeLessThan(lo05[0]);
    expect(hi01[0]).toBeGreaterThan(hi05[0]);
    expect(lo10[0]).toBeGreaterThan(lo05[0]);
    expect(hi10[0]).toBeLessThan(hi05[0]);

    const interval = dml.constMarginalEffect();
    expect(interval.point).toBe(dml.baselineATE);
    expect(interval.ciLower).toBeLessThan(interval.ciUpper);
    expect(interval.significanceLevel).toBe(0.05);
  });

  it('CausalForestDML handles unfitted checks, custom forest config, and CI fallbacks', () => {
    new CausalForestDML(); // default nested forest config
    const dml = new CausalForestDML({
      nFolds: 2,
      seed: 4,
      forestConfig: { nTrees: 3, minLeafSize: 3, maxDepth: 2 },
    });
    expect(dml.isFitted).toBe(false);
    expect(() => dml.effect(X)).toThrow(/not fitted/i);
    expect(() => dml.effectInterval(X)).toThrow(/not fitted/i);
    expect(() => dml.featureImportance(X)).toThrow(/not fitted/i);

    dml.fit(X, Y, T);
    expect(dml.isFitted).toBe(true);
    expect(dml.baselineATE).toBe(Number.isFinite(dml.baselineATE) ? dml.baselineATE : 0);
    const eff = dml.effect(X.slice(0, 3));
    expect(eff.length).toBe(3);
    expect(Number.isFinite(eff[0]!)).toBe(true);

    const [lo, hi] = dml.effectInterval(X.slice(0, 2), 0.01);
    expect(lo.length).toBe(2);
    expect(lo[0]).toBeLessThanOrEqual(hi[0]!);

    // Exercise legacy field-name fallbacks on the forest CI helper
    const forest = (dml as any).forest;
    forest.predictWithCI = () => [{ point: 0, se: 0.1, ciLow: -0.5, ciHigh: 0.5 }];
    const [lo2, hi2] = dml.effectInterval(X.slice(0, 1));
    expect(lo2[0]).toBe(-0.5);
    expect(hi2[0]).toBe(0.5);
    forest.predictWithCI = () => [{}];
    const [lo3, hi3] = dml.effectInterval(X.slice(0, 1));
    expect(lo3[0]).toBe(0);
    expect(hi3[0]).toBe(0);

    const imp = dml.featureImportance(X);
    expect(Array.isArray(imp)).toBe(true);
    const cm = dml.constMarginalEffect();
    expect(cm.point).toBe(dml.baselineATE);
    expect(cm.se).toBeGreaterThanOrEqual(0);
  });

  it('NonParamDML covers unfitted errors, bandwidth selection, and kernel fallback', () => {
    const before = new NonParamDML();
    expect(before.isFitted).toBe(false);
    expect(before.usedBandwidth).toBe(0);
    expect(before.baselineATE).toBe(0);
    expect(() => before.effect(X)).toThrow(/not fitted/i);
    expect(() => before.effectInterval(X)).toThrow(/not fitted/i);

    const dml = new NonParamDML({ nFolds: 2, seed: 4, bandwidth: 0.5 });
    dml.fit(X, Y, T);
    expect(dml.isFitted).toBe(true);
    expect(dml.usedBandwidth).toBe(0.5);

    const eff = dml.effect(X.slice(0, 3));
    expect(eff.length).toBe(3);
    expect(eff.every(v => Number.isFinite(v))).toBe(true);

    // Huge query point => all Gaussian weights underflow to 0 => baselineATE
    const far = dml.effect([[1e6]]);
    expect(far[0]).toBe(dml.baselineATE);

    const [lo, hi] = dml.effectInterval(X.slice(0, 2), 0.01);
    expect(lo.length).toBe(2);
    expect(lo[0]).toBeLessThanOrEqual(hi[0]!);
    const interval = dml.constMarginalEffect();
    expect(interval.point).toBe(dml.baselineATE);
    expect(interval.se).toBeGreaterThanOrEqual(0);

    // Query with no features exercises missing-query-dimension fallback
    const emptyQuery = dml.effect([[]]);
    expect(emptyQuery.length).toBe(1);
    expect(Number.isFinite(emptyQuery[0]!)).toBe(true);

    // Default alpha path for effect intervals
    const [lo05, hi05] = dml.effectInterval(X.slice(0, 2));
    expect(lo05[0]).toBeLessThanOrEqual(hi05[0]!);

    // Default (Silverman) bandwidth path + default constructor
    const auto = new NonParamDML();
    expect(auto.usedBandwidth).toBe(0);
    const autoCfg = new NonParamDML({ nFolds: 2, seed: 4 });
    autoCfg.fit(X, Y, T);
    expect(autoCfg.usedBandwidth).toBeGreaterThan(0);
    expect(autoCfg.baselineATE).toBe(Number.isFinite(autoCfg.baselineATE) ? autoCfg.baselineATE : 0);
  });
});

// ── dr-estimators.ts ──────────────────────────────────────────────────

describe('dr-estimators', () => {
  const { X, T: contT, Y } = makeLinearData(80, 1, 31);
  const T = contT.map(v => (v > 0 ? 1 : 0));

  it('LinearDRLearner exposes unfitted errors and alpha-dependent intervals', () => {
    const learner = new LinearDRLearner();
    expect(learner.isFitted).toBe(false);
    expect(() => learner.ate).toThrow(/not fitted/i);
    expect(() => learner.se).toThrow(/not fitted/i);
    expect(() => learner.effectInterval()).toThrow(/not fitted/i);

    learner.fit(X, Y, T);
    expect(learner.isFitted).toBe(true);
    expect(Number.isFinite(learner.ate)).toBe(true);
    expect(learner.se).toBeGreaterThanOrEqual(0);

    const ci05 = learner.effectInterval();
    const ci01 = learner.effectInterval(0.01);
    expect(ci01.ciLower).toBeLessThan(ci05.ciLower);
    expect(ci01.ciUpper).toBeGreaterThan(ci05.ciUpper);
    expect(ci05.significanceLevel).toBe(0.05);
  });

  it('LinearDRLearner handles empty data, zero features, and high-dimensional ridge', () => {
    const empty = new LinearDRLearner();
    empty.fit([], [], []);
    expect(empty.isFitted).toBe(true);

    // Zero covariate matrix triggers exact-zero elimination entries
    const zero = new LinearDRLearner();
    zero.fit([[0], [0], [0], [0]], [1, 2, 3, 4], [0, 0, 1, 1]);
    expect(zero.isFitted).toBe(true);
    expect(Number.isFinite(zero.ate)).toBe(true);

    // p = 11 and p = 21 hit the medium/high ridge-regularization branches
    const rng = seeded(33);
    for (const p of [11, 21]) {
      const Xp = Array.from({ length: 8 }, () =>
        Array.from({ length: p }, () => rng() * 2 - 1),
      );
      const yp = Xp.map((_, i) => i % 2);
      const tp = Xp.map((_, i) => (i % 2 === 0 ? 1 : 0));
      const lr = new LinearDRLearner();
      lr.fit(Xp, yp, tp);
      expect(Number.isFinite(lr.ate)).toBe(true);
    }
  });

  it('ForestDRLearner exposes unfitted errors and trains/predicts with custom forests', () => {
    new ForestDRLearner(); // default forest config fallbacks
    const learner = new ForestDRLearner({
      forestConfig: { nTrees: 4, minLeafSize: 3, maxDepth: 3, sampleFraction: 0.6 },
    });
    expect(learner.isFitted).toBe(false);
    expect(() => learner.ate).toThrow(/not fitted/i);
    expect(() => learner.se).toThrow(/not fitted/i);
    expect(() => learner.effectInterval()).toThrow(/not fitted/i);

    learner.fit(X, Y, T);
    expect(learner.isFitted).toBe(true);
    expect(Number.isFinite(learner.ate)).toBe(true);
    expect(learner.se).toBeGreaterThan(0);
    const ci05 = learner.effectInterval();
    const ci01 = learner.effectInterval(0.01);
    expect(ci01.ciLower).toBeLessThan(ci05.ciLower);
    expect(ci01.ciUpper).toBeGreaterThan(ci05.ciUpper);
  });

  it('LinearDRLearner handles ragged rows with extra columns', () => {
    const ragged: number[][] = [
      [1],
      [2, 5],
      [3, 1],
      [4, 2],
      [1, 3],
      [2, 4],
    ];
    const y = [1, 2, 3, 4, 5, 6];
    const t = [0, 1, 0, 1, 1, 0];
    const lr = new LinearDRLearner();
    lr.fit(ragged, y, t);
    expect(Number.isFinite(lr.ate)).toBe(true);
  });

  it('ForestDRLearner skips outcome forest training for tiny groups', () => {
    const small = new ForestDRLearner({
      forestConfig: { nTrees: 3, minLeafSize: 10, maxDepth: 2 },
    });
    small.fit(
      [[1], [2], [3], [4], [5], [6]],
      [1, 2, 3, 4, 5, 6],
      [0, 0, 1, 1, 0, 1],
    );
    expect(small.isFitted).toBe(true);
    // Untrained forests default to zero predictions in the DR score
    expect(Number.isFinite(small.ate)).toBe(true);
    expect(small.se).toBeGreaterThan(0);
  });
});

/**
 * Edge-case and branch-coverage tests for math.ts utilities.
 *
 * Complements the correctness suites by exercising degenerate inputs,
 * ragged data matrices, defensive guards, and cache eviction.
 *
 * @packageDocumentation
 */

import { describe, it, expect } from 'vitest';
import {
  gicScore,
  chiSquareTest,
  gSquareTest,
  chiSquarePValue,
  digamma,
  chiSquareCDF,
  partialCorrelationFromCov,
  partialCorrelationRaw,
  solveOLS,
  precomputeCorrelation,
  fisherZTest,
  _resetFisherZCache,
  _setFisherZCacheMax,
} from '../math.js';

describe('gicScore edge cases', () => {
  it('returns Infinity for non-positive sample sizes', () => {
    expect(gicScore(1, 0, 2)).toBe(Infinity);
    expect(gicScore(1, -5, 2)).toBe(Infinity);
    expect(gicScore(4, 10, 2, 2)).toBeLessThan(Infinity);
  });
});

describe('chiSquareTest edge cases', () => {
  it('returns 1 for degenerate shapes and empty tables', () => {
    expect(chiSquareTest([])).toBe(1);
    expect(chiSquareTest([[1, 2]])).toBe(1);
    expect(chiSquareTest([[1], [2]])).toBe(1);
  });

  it('returns 1 when the table contains only zeros', () => {
    expect(chiSquareTest([[0, 0], [0, 0]])).toBe(1);
  });

  it('skips zero expected counts for empty rows', () => {
    const p = chiSquareTest([[0, 0], [1, 1]]);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it('handles ragged rows (missing cells treated as zero)', () => {
    const p = chiSquareTest([[1, 2], [3]]);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it('computes a small p-value for strongly associated tables', () => {
    const p = chiSquareTest([[40, 10], [10, 40]]);
    expect(p).toBeLessThan(1e-5);
  });
});

describe('gSquareTest edge cases', () => {
  it('returns 1 for degenerate shapes and empty tables', () => {
    expect(gSquareTest([])).toBe(1);
    expect(gSquareTest([[1, 2]])).toBe(1);
    expect(gSquareTest([[1], [2]])).toBe(1);
  });

  it('returns 1 when the table contains only zeros', () => {
    expect(gSquareTest([[0, 0], [0, 0]])).toBe(1);
  });

  it('skips zero observed cells', () => {
    const p = gSquareTest([[0, 0], [1, 1]]);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it('handles ragged rows', () => {
    const p = gSquareTest([[1, 2], [3]]);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it('computes a small p-value for strongly associated tables', () => {
    const p = gSquareTest([[40, 10], [10, 40]]);
    expect(p).toBeLessThan(1e-5);
  });
});

describe('chiSquarePValue edge cases', () => {
  it('returns 1 for invalid inputs', () => {
    expect(chiSquarePValue(-1, 3)).toBe(1);
    expect(chiSquarePValue(2, 0)).toBe(1);
  });

  it('matches the 0.05 critical value for df=1', () => {
    expect(chiSquarePValue(3.841, 1)).toBeCloseTo(0.05, 2);
  });
});

describe('digamma edge cases', () => {
  it('returns -Infinity at non-positive integers', () => {
    expect(digamma(0)).toBe(-Infinity);
    expect(digamma(-2)).toBe(-Infinity);
  });

  it('uses the reflection formula for negative non-integers', () => {
    const value = digamma(-0.5);
    expect(Number.isFinite(value)).toBe(true);
    // ψ(0.5) = -γ - 2ln(2) ≈ -1.9635; reflection: ψ(-0.5) = ψ(0.5) + 2
    expect(value).toBeCloseTo(-1.96351 + 2, 3);
  });

  it('is accurate for small and large positive arguments', () => {
    expect(digamma(1)).toBeCloseTo(-0.5772156649, 6);
    expect(digamma(10)).toBeCloseTo(2.251752589, 5);
  });
});

describe('chiSquareCDF edge cases', () => {
  it('returns 1 for non-positive or non-finite inputs', () => {
    expect(chiSquareCDF(0, 2)).toBe(1);
    expect(chiSquareCDF(-1, 2)).toBe(1);
    expect(chiSquareCDF(1, 0)).toBe(1);
    expect(chiSquareCDF(Infinity, 2)).toBe(1);
    expect(chiSquareCDF(2, Infinity)).toBe(1);
  });

  it('uses the series expansion when x < a + 1', () => {
    // x=1, df=5 → survival ≈ 0.9625658
    expect(chiSquareCDF(1, 5)).toBeCloseTo(0.9625658, 5);
  });

  it('uses the continued fraction when x >= a + 1', () => {
    const p = chiSquareCDF(50, 5);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThan(1e-6);
  });

  it('is monotone decreasing in x', () => {
    const a = chiSquareCDF(2, 4);
    const b = chiSquareCDF(5, 4);
    const c = chiSquareCDF(20, 4);
    expect(a).toBeGreaterThan(b);
    expect(b).toBeGreaterThan(c);
  });

  it('supports fractional degrees of freedom (logGamma reflection path)', () => {
    const p = chiSquareCDF(0.2, 0.5);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThan(1);
  });

  it('matches critical values of the chi-square distribution', () => {
    // Upper 5% critical points: df=1 → 3.841, df=5 → 11.0705
    expect(chiSquareCDF(3.841, 1)).toBeCloseTo(0.05, 4);
    expect(chiSquareCDF(11.0705, 5)).toBeCloseTo(0.05, 4);
  });
});

describe('partialCorrelationFromCov edge cases', () => {
  it('returns 0 for non-positive variances on 2-variable covariance', () => {
    expect(partialCorrelationFromCov([[0, 1], [1, 1]], 0, 1)).toBe(0);
    expect(partialCorrelationFromCov([[0, 0], [0, 0]], 0, 1)).toBe(0);
  });

  it('returns 0 when the precision denominator is near zero', () => {
    const cov = [
      [1e16, 0, 0],
      [0, 1e16, 0],
      [0, 0, 1e16],
    ];
    expect(partialCorrelationFromCov(cov, 0, 1)).toBe(0);
  });
});

describe('partialCorrelationRaw degenerate and pivoting paths', () => {
  it('returns NaN when residuals are identically zero', () => {
    const data = [
      [1, 2, 0],
      [2, 5, 0],
      [3, 1, 0],
      [4, 8, 0],
      [5, 3, 0],
    ];
    // Regressing the all-zero column on z produces zero residuals
    expect(partialCorrelationRaw(data, 1, 2, [0])).toBeNaN();
  });

  it('handles singular conditioning sets with row swaps', () => {
    const data = [
      [1, 2, 1, 2],
      [3, 1, 2, 4],
      [2, 5, 3, 6],
      [4, 4, 4, 8],
    ];
    // Columns 2 and 3 are collinear → requires swap and singular skip
    const r = partialCorrelationRaw(data, 0, 1, [2, 3]);
    expect(Number.isNaN(r) || Number.isFinite(r)).toBe(true);
  });

  it('handles orthogonal conditioning columns (zero elimination factor)', () => {
    const data = [
      [1, 2, 1, 1],
      [2, 1, 1, -1],
      [4, 5, -1, 1],
      [3, 6, -1, -1],
    ];
    const r = partialCorrelationRaw(data, 0, 1, [2, 3]);
    expect(r).toBeGreaterThanOrEqual(-1);
    expect(r).toBeLessThanOrEqual(1);
  });

  it('returns NaN for constant columns without conditioning', () => {
    const data = [[1, 5], [1, 6], [1, 7]];
    expect(partialCorrelationRaw(data, 0, 1, [])).toBeNaN();
  });
});

describe('solveOLS edge cases', () => {
  it('handles empty or zero-column design matrices', () => {
    expect(solveOLS([], [])).toEqual([]);
    expect(solveOLS([[]], [])).toEqual([]);
  });

  it('treats missing cells in ragged rows as zero', () => {
    const X = [[1, 2], [1], [1, 2]];
    const y = [5, 2, 5];
    const beta = solveOLS(X, y);
    expect(beta.length).toBe(2);
    expect(Number.isFinite(beta[0])).toBe(true);
  });
});

describe('fisherZTest ragged data and cache edge cases', () => {
  it('handles ragged data rows', () => {
    const data = [[1, 2], [3], [4, 5], [6, 7]];
    const p = fisherZTest(data, 0, 1, []);
    expect(p).toBeGreaterThanOrEqual(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it('handles partial correlation matrices with missing entries', () => {
    const data = [[1, 2], [2, 3], [3, 4], [4, 5]];
    const p = fisherZTest(data, 0, 1, [], [[1]]);
    expect(p).toBeGreaterThanOrEqual(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it('evicts cache entries even when the cache limit is zero', () => {
    _resetFisherZCache();
    _setFisherZCacheMax(0);
    try {
      const data = [[1, 2, 3], [2, 4, 1], [3, 1, 5], [4, 3, 2]];
      expect(fisherZTest(data, 0, 1, [])).toBeGreaterThanOrEqual(0);
      expect(fisherZTest(data, 0, 1, [2])).toBeGreaterThanOrEqual(0);
    } finally {
      _setFisherZCacheMax(50000);
      _resetFisherZCache();
    }
  });
});

describe('precomputeCorrelation ragged data', () => {
  it('treats missing cells as zero', () => {
    const corr = precomputeCorrelation([[1, 2], [3], [4, 5]]);
    expect(corr.length).toBe(2);
    expect(corr[0]![0]).toBe(1);
    expect(corr[1]![1]).toBe(1);
  });

  it('handles ragged rows in the middle columns', () => {
    const corr = precomputeCorrelation([[1, 2, 3], [4], [5, 6, 7]]);
    expect(corr.length).toBe(3);
    expect(corr[0]![2]).toBeGreaterThan(-1);
    expect(Number.isNaN(corr[1]![2])).toBe(false);
  });

  it('returns an empty matrix for empty data', () => {
    expect(precomputeCorrelation([])).toEqual([]);
  });
});

describe('fisherZTest clipping for perfect correlations', () => {
  it('clips perfect negative correlations safely', () => {
    const data = [[1, 5], [2, 4], [3, 3], [4, 2], [5, 1]];
    const p = fisherZTest(data, 0, 1, []);
    expect(p).toBeGreaterThanOrEqual(0);
    expect(p).toBeLessThanOrEqual(1);
  });

  it('clips perfect positive correlations safely', () => {
    const data = [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]];
    const p = fisherZTest(data, 0, 1, []);
    expect(p).toBeGreaterThanOrEqual(0);
    expect(p).toBeLessThanOrEqual(1);
  });
});

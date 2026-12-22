/**
 * Pure-TypeScript fallback coverage tests for math.ts.
 *
 * Simulates an environment where the ubique WASM package cannot load,
 * exercising every Gauss-Jordan / Gaussian-elimination path that the
 * fast WASM route normally bypasses.
 *
 * @packageDocumentation
 */

import { describe, it, expect, vi } from 'vitest';

// Force dynamic `import('ubique')` to reject so math.ts falls back to pure TS.
vi.mock('ubique', () => {
  throw new Error('WASM unavailable in fallback test');
});

import {
  solveLinear,
  solveLinearSafe,
  invertMatrix,
  partialCorrelationFromCov,
  solveOLS,
} from '../math.js';

describe('math.ts pure-TS fallbacks (ubique unavailable)', () => {
  it('solveLinear solves a 2×2 system without WASM', () => {
    const x = solveLinear([[2, 1], [1, 3]], [5, 6]);
    expect(x[0]).toBeCloseTo(1.8, 8);
    expect(x[1]).toBeCloseTo(1.4, 8);
  });

  it('solveLinear returns empty array for n=0', () => {
    expect(solveLinear([], [])).toEqual([]);
  });

  it('solveLinear pads a short RHS vector with zeros', () => {
    // b[1] is undefined → treated as 0
    const x = solveLinear([[2, 0], [0, 4]], [8]);
    expect(x[0]).toBeCloseTo(4, 8);
    expect(x[1]).toBeCloseTo(0, 8);
  });

  it('solveLinear uses partial pivoting when the diagonal is zero', () => {
    const x = solveLinear([[0, 1], [1, 0]], [3, 7]);
    expect(x[0]).toBeCloseTo(7, 8);
    expect(x[1]).toBeCloseTo(3, 8);
  });

  it('solveLinear skips a near-singular pivot instead of dividing by zero', () => {
    const x = solveLinear([[1, 1], [1, 1]], [2, 2]);
    expect(x.length).toBe(2);
    expect(Number.isNaN(x[1])).toBe(true);
  });

  it('solveLinearSafe falls back cleanly and reports singular matrices', () => {
    const ok = solveLinearSafe([[1, 1], [1, 1]], [1, 1]);
    expect(ok.singular).toBe(true);
    expect(ok.solution).toBeNull();
    const good = solveLinearSafe([[2, 1], [1, 3]], [5, 6]);
    expect(good.singular).toBe(false);
    expect(good.solution?.[0]).toBeCloseTo(1.8, 8);
  });

  it('invertMatrix inverts a 2×2 matrix', () => {
    const inv = invertMatrix([[4, 7], [2, 6]]);
    expect(inv[0]![0]).toBeCloseTo(0.6, 8);
    expect(inv[0]![1]).toBeCloseTo(-0.7, 8);
    expect(inv[1]![0]).toBeCloseTo(-0.2, 8);
    expect(inv[1]![1]).toBeCloseTo(0.4, 8);
  });

  it('invertMatrix pivots rows when needed', () => {
    const inv = invertMatrix([[0, 1], [1, 0]]);
    expect(inv).toEqual([[0, 1], [1, 0]]);
  });

  it('invertMatrix exercises 3×3 elimination with row skips', () => {
    const inv = invertMatrix([
      [2, 0, 1],
      [0, 3, 0],
      [1, 0, 2],
    ]);
    expect(inv[0]![0]).toBeCloseTo(2 / 3, 8);
    expect(inv[0]![2]).toBeCloseTo(-1 / 3, 8);
    expect(inv[1]![1]).toBeCloseTo(1 / 3, 8);
    expect(inv[2]![0]).toBeCloseTo(-1 / 3, 8);
    expect(inv[2]![2]).toBeCloseTo(2 / 3, 8);
  });

  it('invertMatrix skips a zero pivot for singular matrices', () => {
    const inv = invertMatrix([[1, 2], [2, 4]]);
    expect(inv.length).toBe(2);
    expect(inv.every(row => row.every(Number.isFinite))).toBe(true);
  });

  it('partialCorrelationFromCov detects near-zero precision denominator', () => {
    const cov = [
      [1e16, 0, 0],
      [0, 1e16, 0],
      [0, 0, 1e16],
    ];
    expect(partialCorrelationFromCov(cov, 0, 1)).toBe(0);
  });

  it('partialCorrelationFromCov returns 0 when variances are non-positive', () => {
    expect(partialCorrelationFromCov([[0, 1], [1, 1]], 0, 1)).toBe(0);
    expect(partialCorrelationFromCov([[0, 0], [0, 0]], 0, 1)).toBe(0);
  });

  it('solveOLS works through the fallback linear solver', () => {
    // y = 1 + 2x
    const X = [[1, 0], [1, 1], [1, 2], [1, 3]];
    const y = [1, 3, 5, 7];
    const beta = solveOLS(X, y);
    expect(beta[0]).toBeCloseTo(1, 8);
    expect(beta[1]).toBeCloseTo(2, 8);
  });
});

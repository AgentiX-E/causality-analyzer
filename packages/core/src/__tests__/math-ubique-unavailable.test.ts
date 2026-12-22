/**
 * Coverage tests for the "WASM unavailable" paths of math-ubique.ts.
 *
 * The ubique module mock rejects every import so that ensureUbique()
 * fails, isUbiqueAvailable() stays false, and every async wrapper
 * returns null.
 *
 * @packageDocumentation
 */

import { describe, it, expect, vi } from 'vitest';

vi.mock('ubique', () => {
  throw new Error('WASM unavailable');
});

import {
  invertMatrixUbique,
  solveLinearUbique,
  matrixMultiplyUbique,
  correlationUbique,
  determinantUbique,
  ensureUbique,
  isUbiqueAvailable,
  initUbiqueSync,
} from '../math-ubique.js';

describe('math-ubique unavailable branches', () => {
  it('reports unavailable and returns null from every wrapper', async () => {
    expect(isUbiqueAvailable()).toBe(false);
    // First call launches the async probe and returns false synchronously.
    expect(initUbiqueSync()).toBe(false);
    expect(await ensureUbique()).toBe(false);
    // Subsequent calls report the cached result.
    expect(initUbiqueSync()).toBe(false);
    expect(isUbiqueAvailable()).toBe(false);

    const a = [new Float64Array([1, 0]), new Float64Array([0, 1])];
    expect(await invertMatrixUbique(a)).toBeNull();
    expect(await solveLinearUbique(a, new Float64Array([1, 2]))).toBeNull();
    expect(await matrixMultiplyUbique(a, a)).toBeNull();
    expect(await correlationUbique(new Float64Array([1, 2]), new Float64Array([2, 3]))).toBeNull();
    expect(await determinantUbique(a)).toBeNull();
  });
});

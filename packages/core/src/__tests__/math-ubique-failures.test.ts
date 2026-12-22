/**
 * Coverage tests for math-ubique.ts failure-path handling.
 *
 * The ubique mock passes the smoke test but then returns non-finite
 * values or throws, exercising singular/error branches in every wrapper.
 *
 * @packageDocumentation
 */

import { describe, it, expect, vi } from 'vitest';

const state = vi.hoisted(() => ({
  invCalls: 0,
  linCalls: 0,
  detCalls: 0,
}));

vi.mock('ubique', () => ({
  inv: () => {
    state.invCalls++;
    if (state.invCalls === 1) return [[1, 0], [0, 1]]; // smoke test succeeds
    if (state.invCalls === 2) return [[NaN]]; // singular result
    throw new Error('inv failed'); // unexpected exception
  },
  linsolve: () => {
    state.linCalls++;
    if (state.linCalls === 1) return [NaN]; // non-finite solution
    throw new Error('linsolve failed');
  },
  mtimes: () => { throw new Error('mtimes failed'); },
  corrcoef: () => { throw new Error('corrcoef failed'); },
  det: () => {
    state.detCalls++;
    if (state.detCalls === 1) return NaN; // non-finite determinant
    throw new Error('det failed');
  },
}));

import {
  invertMatrixUbique,
  solveLinearUbique,
  matrixMultiplyUbique,
  correlationUbique,
  determinantUbique,
  ensureUbique,
  isUbiqueAvailable,
} from '../math-ubique.js';

describe('math-ubique failure branches', () => {
  it('treats non-finite results and thrown errors as null', async () => {
    expect(await ensureUbique()).toBe(true);
    expect(isUbiqueAvailable()).toBe(true);

    const a = [new Float64Array([1, 0]), new Float64Array([0, 1])];

    expect(await invertMatrixUbique(a)).toBeNull(); // NaN result
    expect(await invertMatrixUbique(a)).toBeNull(); // thrown error

    expect(await solveLinearUbique(a, new Float64Array([1, 2]))).toBeNull();
    expect(await solveLinearUbique(a, new Float64Array([1, 2]))).toBeNull();

    expect(await matrixMultiplyUbique(a, a)).toBeNull();
    expect(await correlationUbique(new Float64Array([1, 2]), new Float64Array([2, 3]))).toBeNull();

    expect(await determinantUbique(a)).toBeNull();
    expect(await determinantUbique(a)).toBeNull();
  });
});

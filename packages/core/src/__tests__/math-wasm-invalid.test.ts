/**
 * Coverage tests for math.ts when ubique loads but returns invalid results
 * or throws at call time. Verifies the fast path falls back to pure TS.
 *
 * @packageDocumentation
 */

import { describe, it, expect, vi } from 'vitest';

const state = vi.hoisted(() => ({ linCalls: 0, invCalls: 0 }));

vi.mock('ubique', () => ({
  inv: () => {
    state.invCalls++;
    if (state.invCalls === 1) return [[NaN, 0], [0, 1]]; // non-finite → fallback
    throw new Error('inv exploded');
  },
  linsolve: () => {
    state.linCalls++;
    if (state.linCalls === 1) return [1]; // wrong length → fallback
    throw new Error('linsolve exploded');
  },
  mtimes: () => [[0]],
  det: () => 1,
}));

import { solveLinear, invertMatrix } from '../math.js';

describe('math.ts WASM fast-path fallback on invalid results', () => {
  it('falls back to pure TS when linsolve returns bad results or throws', async () => {
    // Let _initUbique() resolve its dynamic import.
    await new Promise(resolve => setTimeout(resolve, 0));

    const first = solveLinear([[2, 1], [1, 3]], [5, 6]);
    expect(first[0]).toBeCloseTo(1.8, 8);
    expect(first[1]).toBeCloseTo(1.4, 8);

    const second = solveLinear([[2, 1], [1, 3]], [5, 6]);
    expect(second[0]).toBeCloseTo(1.8, 8);
    expect(second[1]).toBeCloseTo(1.4, 8);
  });

  it('falls back to pure TS when inv returns non-finite values or throws', async () => {
    await new Promise(resolve => setTimeout(resolve, 0));

    const first = invertMatrix([[4, 7], [2, 6]]);
    expect(first[0]![0]).toBeCloseTo(0.6, 8);
    expect(first[0]![1]).toBeCloseTo(-0.7, 8);

    const second = invertMatrix([[4, 7], [2, 6]]);
    expect(second[0]![0]).toBeCloseTo(0.6, 8);
    expect(second[0]![1]).toBeCloseTo(-0.7, 8);
  });
});

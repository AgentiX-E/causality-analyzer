/**
 * Coverage test for the ubique smoke-test failure path in math-ubique.ts.
 *
 * The mock's `inv` returns a malformed result so ensureUbique() rejects
 * the module during its smoke test.
 *
 * @packageDocumentation
 */

import { describe, it, expect, vi } from 'vitest';

vi.mock('ubique', () => ({
  inv: () => [], // malformed smoke-test result
  linsolve: () => [],
  mtimes: () => [],
  det: () => 0,
  corrcoef: () => [],
  cov: () => [],
  mean: () => 0,
  std: () => 0,
  eye: () => [],
  zeros: () => [],
  transpose: () => [],
  lu: () => ({ L: [], U: [], P: [] }),
}));

import { ensureUbique, isUbiqueAvailable } from '../math-ubique.js';

describe('math-ubique smoke test failure', () => {
  it('marks the module unavailable when the smoke test returns malformed output', async () => {
    expect(await ensureUbique()).toBe(false);
    expect(isUbiqueAvailable()).toBe(false);
  });
});

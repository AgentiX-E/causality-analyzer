/**
 * Built-in labelled probe matrix accessor.
 *
 * The matrix is loaded from the versioned JSON file and parsed through the
 * public schema so probes can be added to JSON without touching core or
 * engine internals.
 *
 * @packageDocumentation
 */
import rawBuiltinMatrix from './probes/core-probe-matrix.v1.json' with { type: 'json' };
import { parseProbeMatrix } from './schema.js';
import type { ProbeMatrix } from './types.js';

/**
 * Parse and return a fresh copy of the built-in labelled probe matrix.
 */
export function getBuiltinProbeMatrix(): ProbeMatrix {
  return parseProbeMatrix(rawBuiltinMatrix);
}

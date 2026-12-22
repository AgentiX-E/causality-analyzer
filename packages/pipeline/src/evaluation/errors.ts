/**
 * Typed error taxonomy for the deterministic causal-evaluation bundle.
 *
 * Every fail-closed guard throws an {@link EvaluationError} carrying a stable
 * machine-readable code. Callers and the CLI can rely on these codes instead
 * of parsing error messages.
 *
 * @packageDocumentation
 */

/** Stable error codes emitted by the evaluation bundle. */
export const EVALUATION_ERROR_CODES = [
  'INVALID_SCHEMA',
  'INVALID_THRESHOLD',
  'INVALID_PARAMETER',
  'NON_FINITE_NUMBER',
  'ZERO_VARIANCE',
  'ZERO_DENOMINATOR',
  'SINGULAR_INPUT',
  'DEGENERATE_GRAPH',
  'UNKNOWN_NODE',
  'DUPLICATE_EDGE',
  'CYCLIC_GRAPH',
  'DUPLICATE_RANKING',
  'INCOMPLETE_RANKING',
  'UNKNOWN_CANDIDATE',
  'ADAPTER_ERROR',
  'NON_DETERMINISTIC',
  'UNSUPPORTED_SCHEMA_VERSION',
  'STALE_EPOCH',
  'DIGEST_MISMATCH',
  'UNWIRED_FEATURE_FLAG',
] as const;

/** Union of all evaluation error codes. */
export type EvaluationErrorCode = (typeof EVALUATION_ERROR_CODES)[number];

/** Optional structured context attached to an evaluation error. */
export interface EvaluationErrorOptions {
  readonly details?: Readonly<Record<string, unknown>>;
}

/**
 * Fail-closed evaluation error.
 *
 * Never use generic `Error` for validation, numeric or determinism failures in
 * the evaluation bundle: every failure must be typed and reproducible.
 */
export class EvaluationError extends Error {
  readonly code: EvaluationErrorCode;
  readonly details?: Readonly<Record<string, unknown>>;

  constructor(code: EvaluationErrorCode, message: string, options?: EvaluationErrorOptions) {
    super(message);
    this.name = 'EvaluationError';
    this.code = code;
    if (options?.details !== undefined) this.details = options.details;
    Object.setPrototypeOf(this, EvaluationError.prototype);
  }
}

/** Type guard for {@link EvaluationError}. */
export function isEvaluationError(error: unknown): error is EvaluationError {
  return error instanceof EvaluationError;
}

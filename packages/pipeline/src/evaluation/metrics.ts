/**
 * Pure deterministic metrics for the causal-evaluation bundle.
 *
 * Formulas (let `k >= 1`):
 *   - directionAccuracy = correct oriented pairs / labelled pairs.
 *   - precisionAtK     = |expected ∩ top_k(ranked)| / k.
 *   - recallAtK        = |expected ∩ top_k(ranked)| / |expected|.
 *   - MRR              = 1 / (1-based rank of first expected item), or 0.
 *   - nDCG@k           = DCG@k / IDCG@k with binary relevance and
 *                        DCG@k = Σ_{i=1..k} rel_i / log2(i + 1),
 *                        IDCG@k = Σ_{i=1..min(k, |expected|)} 1 / log2(i + 1).
 *
 * Every metric is rounded to 6 decimal places (half-up for non-negative
 * values). Ranking tie-breaking is explicit: descending score, then node
 * identifier ascending by UTF-16 code unit. Zero denominators fail closed
 * with `ZERO_DENOMINATOR`; malformed parameters fail with `INVALID_PARAMETER`.
 *
 * @packageDocumentation
 */
import { EvaluationError } from './errors.js';
import { assertFiniteNumber } from './guards.js';
import { directedKey } from './keys.js';
import type { ExpectedOrientation, PredictedOrientation } from './types.js';

const METRIC_SCALE = 1_000_000;

/** Round a metric to 6 decimal places (half-up for non-negative values). */
export function roundMetric(value: number): number {
  assertFiniteNumber(value, 'Metric value');
  const rounded = Math.round((value + Number.EPSILON) * METRIC_SCALE) / METRIC_SCALE;
  return rounded === 0 ? 0 : rounded;
}

/** Direction accuracy over labelled orientations. */
export function directionAccuracy(
  expected: readonly ExpectedOrientation[],
  predicted: readonly PredictedOrientation[],
): number {
  if (expected.length === 0) {
    throw new EvaluationError('ZERO_DENOMINATOR', 'Direction accuracy requires at least one expected orientation');
  }
  const predictedKeys = new Set(predicted.map(item => directedKey(item.source, item.target)));
  let correct = 0;
  for (const item of expected) {
    if (predictedKeys.has(directedKey(item.source, item.target))) correct++;
  }
  return roundMetric(correct / expected.length);
}

function validateRankingInputs(
  expected: readonly string[],
  ranked: readonly string[],
  rankedLengthRequirement?: number,
): Set<string> {
  if (expected.length === 0) {
    throw new EvaluationError('ZERO_DENOMINATOR', 'Ranking metric requires at least one expected item');
  }
  const expectedSet = new Set(expected);
  if (expectedSet.size !== expected.length) {
    throw new EvaluationError('INVALID_PARAMETER', 'Expected ranking items must be unique');
  }
  const rankedSet = new Set(ranked);
  if (rankedSet.size !== ranked.length) {
    throw new EvaluationError('DUPLICATE_RANKING', 'Ranked list contains duplicate identifiers');
  }
  if (rankedLengthRequirement !== undefined) {
    if (!Number.isInteger(rankedLengthRequirement) || rankedLengthRequirement < 1) {
      throw new EvaluationError('INVALID_PARAMETER', `Ranking cutoff k must be a positive integer, received ${rankedLengthRequirement}`);
    }
    if (ranked.length < rankedLengthRequirement) {
      throw new EvaluationError(
        'INVALID_PARAMETER',
        `Ranked list length ${ranked.length} is shorter than cutoff k=${rankedLengthRequirement}`,
      );
    }
  }
  return expectedSet;
}

function relevantInTopK(ranked: readonly string[], expectedSet: ReadonlySet<string>, k: number): number {
  let relevant = 0;
  for (let index = 0; index < k; index++) {
    if (expectedSet.has(ranked[index])) relevant++;
  }
  return relevant;
}

/** Precision at cutoff k. */
export function precisionAtK(expected: readonly string[], ranked: readonly string[], k: number): number {
  const expectedSet = validateRankingInputs(expected, ranked, k);
  return roundMetric(relevantInTopK(ranked, expectedSet, k) / k);
}

/** Recall at cutoff k. */
export function recallAtK(expected: readonly string[], ranked: readonly string[], k: number): number {
  const expectedSet = validateRankingInputs(expected, ranked, k);
  return roundMetric(relevantInTopK(ranked, expectedSet, k) / expected.length);
}

/** Mean reciprocal rank (single query). */
export function meanReciprocalRank(expected: readonly string[], ranked: readonly string[]): number {
  const expectedSet = validateRankingInputs(expected, ranked);
  for (let index = 0; index < ranked.length; index++) {
    if (expectedSet.has(ranked[index])) {
      return roundMetric(1 / (index + 1));
    }
  }
  return 0;
}

/** Normalized discounted cumulative gain at cutoff k with binary relevance. */
export function ndcgAtK(expected: readonly string[], ranked: readonly string[], k: number): number {
  const expectedSet = validateRankingInputs(expected, ranked, k);
  let dcg = 0;
  for (let index = 0; index < k; index++) {
    if (expectedSet.has(ranked[index])) {
      dcg += 1 / Math.log2(index + 2);
    }
  }
  const idealCount = Math.min(k, expected.length);
  let idcg = 0;
  for (let index = 0; index < idealCount; index++) {
    idcg += 1 / Math.log2(index + 2);
  }
  return roundMetric(dcg / idcg);
}

/**
 * Deterministically order identifiers by descending finite score, breaking
 * ties by identifier ascending (UTF-16 code units).
 */
export function rankByDescendingScore(scores: Readonly<Record<string, number>>): string[] {
  const entries = Object.entries(scores);
  for (const [identifier, score] of entries) {
    assertFiniteNumber(score, `Score for ${identifier}`);
  }
  return entries
    .sort(([leftId, leftScore], [rightId, rightScore]) => {
      if (leftScore !== rightScore) return rightScore - leftScore;
      return leftId < rightId ? -1 : 1;
    })
    .map(([identifier]) => identifier);
}

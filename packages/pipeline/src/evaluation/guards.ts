/**
 * Fail-closed numeric, graph and threshold guards.
 *
 * Guards throw {@link EvaluationError} with stable codes; they never coerce
 * degenerate inputs or return partial results.
 *
 * @packageDocumentation
 */
import { EvaluationError } from './errors.js';
import { unorderedPairKey } from './keys.js';
import type {
  MetricDimension,
  MetricThreshold,
  ProbeDataset,
  ProbeGraph,
  ProbeInput,
  ThresholdMap,
} from './types.js';
import { METRIC_DIMENSIONS } from './types.js';

const METRIC_DIMENSION_SET: ReadonlySet<string> = new Set(METRIC_DIMENSIONS);
const SINGULARITY_TOLERANCE = 1e-10;

/** Assert that a number is finite (rejects NaN and ±Infinity). */
export function assertFiniteNumber(value: number, label: string): void {
  if (!Number.isFinite(value)) {
    throw new EvaluationError('NON_FINITE_NUMBER', `${label} must be finite, received ${String(value)}`);
  }
}

/**
 * Validate graph structure: non-empty unique nodes, known edge endpoints,
 * no self-loops, no duplicate directed edges and no directed cycles.
 */
export function validateGraph(graph: ProbeGraph): void {
  if (graph.nodes.length === 0) {
    throw new EvaluationError('DEGENERATE_GRAPH', 'Graph must contain at least one node');
  }

  const nodeSet = new Set<string>();
  for (const node of graph.nodes) {
    if (node.length === 0) {
      throw new EvaluationError('DEGENERATE_GRAPH', 'Graph node names must be non-empty');
    }
    if (nodeSet.has(node)) {
      throw new EvaluationError('DEGENERATE_GRAPH', `Duplicate graph node: ${node}`);
    }
    nodeSet.add(node);
  }

  const edgeKeys = new Set<string>();
  const adjacency = new Map<string, string[]>();
  const indegree = new Map<string, number>();
  for (const node of graph.nodes) {
    adjacency.set(node, []);
    indegree.set(node, 0);
  }

  for (const edge of graph.edges) {
    if (!nodeSet.has(edge.source) || !nodeSet.has(edge.target)) {
      throw new EvaluationError(
        'UNKNOWN_NODE',
        `Edge references unknown node: ${edge.source}->${edge.target}`,
      );
    }
    if (edge.source === edge.target) {
      throw new EvaluationError('CYCLIC_GRAPH', `Self-loop detected on node ${edge.source}`);
    }
    const key = `${edge.source}\u0000${edge.target}`;
    if (edgeKeys.has(key)) {
      throw new EvaluationError('DUPLICATE_EDGE', `Duplicate edge: ${edge.source}->${edge.target}`);
    }
    edgeKeys.add(key);
    adjacency.get(edge.source)!.push(edge.target);
    indegree.set(edge.target, indegree.get(edge.target)! + 1);
  }

  // Kahn's algorithm: deterministic cycle detection independent of edge order.
  const queue: string[] = [];
  for (const node of graph.nodes) {
    if (indegree.get(node) === 0) queue.push(node);
  }
  let visited = 0;
  for (let cursor = 0; cursor < queue.length; cursor++) {
    const node = queue[cursor];
    visited++;
    for (const next of adjacency.get(node)!) {
      const nextDegree = indegree.get(next)! - 1;
      indegree.set(next, nextDegree);
      if (nextDegree === 0) queue.push(next);
    }
  }
  if (visited !== graph.nodes.length) {
    throw new EvaluationError('CYCLIC_GRAPH', 'Graph contains a directed cycle');
  }
}

/**
 * Validate dataset shape and numeric finiteness.
 * Empty datasets fail closed with `ZERO_DENOMINATOR`.
 */
export function validateDatasetNumeric(dataset: ProbeDataset): void {
  if (dataset.columns.length === 0) {
    throw new EvaluationError('INVALID_SCHEMA', 'Dataset must declare at least one column');
  }
  const seenColumns = new Set<string>();
  for (const column of dataset.columns) {
    if (column.length === 0) {
      throw new EvaluationError('INVALID_SCHEMA', 'Dataset column names must be non-empty');
    }
    if (seenColumns.has(column)) {
      throw new EvaluationError('INVALID_SCHEMA', `Duplicate dataset column: ${column}`);
    }
    seenColumns.add(column);
  }
  if (dataset.rows.length === 0) {
    throw new EvaluationError('ZERO_DENOMINATOR', 'Dataset must contain at least one row');
  }
  for (let rowIndex = 0; rowIndex < dataset.rows.length; rowIndex++) {
    const row = dataset.rows[rowIndex];
    if (row.length !== dataset.columns.length) {
      throw new EvaluationError(
        'INVALID_SCHEMA',
        `Dataset row ${rowIndex} has ${row.length} values, expected ${dataset.columns.length}`,
      );
    }
    for (let columnIndex = 0; columnIndex < row.length; columnIndex++) {
      const value = row[columnIndex];
      if (typeof value !== 'number') {
        throw new EvaluationError(
          'INVALID_SCHEMA',
          `Dataset value at row ${rowIndex}, column ${columnIndex} is not a number`,
        );
      }
      assertFiniteNumber(value, `Dataset value at row ${rowIndex}, column ${columnIndex}`);
    }
  }
}

/** Reject zero-variance columns (constant columns). */
export function validateDatasetVariance(dataset: ProbeDataset): void {
  for (let columnIndex = 0; columnIndex < dataset.columns.length; columnIndex++) {
    let min = dataset.rows[0][columnIndex];
    let max = min;
    for (let rowIndex = 1; rowIndex < dataset.rows.length; rowIndex++) {
      const value = dataset.rows[rowIndex][columnIndex];
      if (value < min) min = value;
      if (value > max) max = value;
    }
    if (min === max) {
      throw new EvaluationError(
        'ZERO_VARIANCE',
        `Dataset column ${dataset.columns[columnIndex]} has zero variance`,
      );
    }
  }
}

/**
 * Reject singular datasets by checking the rank of the column correlation
 * matrix with deterministic Gaussian elimination.
 */
export function validateDatasetNonSingular(dataset: ProbeDataset): void {
  const dimension = dataset.columns.length;
  if (dimension < 2) return;
  if (dataset.rows.length < dimension) {
    throw new EvaluationError(
      'SINGULAR_INPUT',
      `Dataset has ${dataset.rows.length} rows for ${dimension} columns`,
    );
  }

  const sampleCount = dataset.rows.length;
  const means = new Array<number>(dimension);
  const variances = new Array<number>(dimension);
  for (let column = 0; column < dimension; column++) {
    let sum = 0;
    for (const row of dataset.rows) sum += row[column];
    const mean = sum / sampleCount;
    means[column] = mean;
    let squared = 0;
    for (const row of dataset.rows) {
      const delta = row[column] - mean;
      squared += delta * delta;
    }
    variances[column] = squared / sampleCount;
  }
  for (const variance of variances) {
    if (!Number.isFinite(variance)) {
      throw new EvaluationError('NON_FINITE_NUMBER', 'Dataset variance overflowed');
    }
    if (variance <= 0) {
      throw new EvaluationError('ZERO_VARIANCE', 'Dataset column has zero variance');
    }
  }

  const correlations: number[][] = [];
  for (let row = 0; row < dimension; row++) {
    const entries = new Array<number>(dimension).fill(0);
    for (let column = 0; column < dimension; column++) {
      let covariance = 0;
      for (let sample = 0; sample < sampleCount; sample++) {
        const left = dataset.rows[sample][row] - means[row];
        const right = dataset.rows[sample][column] - means[column];
        covariance += (left * right) / sampleCount;
      }
      const correlation = covariance / Math.sqrt(variances[row] * variances[column]);
      entries[column] = row === column ? 1 : correlation;
    }
    correlations.push(entries);
  }

  // Correlation matrices are positive semidefinite, so diagonal elimination
  // without pivoting is sufficient to detect rank deficiency deterministically.
  for (let pivot = 0; pivot < dimension; pivot++) {
    const pivotValue = correlations[pivot][pivot];
    if (Math.abs(pivotValue) < SINGULARITY_TOLERANCE) {
      throw new EvaluationError('SINGULAR_INPUT', 'Dataset correlation matrix is singular');
    }
    for (let row = pivot + 1; row < dimension; row++) {
      const factor = correlations[row][pivot] / pivotValue;
      for (let column = pivot; column < dimension; column++) {
        correlations[row][column] = correlations[row][column] - factor * correlations[pivot][column];
      }
    }
  }
}

/**
 * Validate candidate pair and candidate list references against the universe
 * of nodes (dataset columns when a dataset is present, otherwise graph nodes).
 */
export function validateInputReferences(input: ProbeInput): void {
  const universe = new Set(input.dataset ? input.dataset.columns : input.graph.nodes);

  if (input.pairs) {
    const seenPairs = new Set<string>();
    for (const pair of input.pairs) {
      if (!universe.has(pair.left) || !universe.has(pair.right)) {
        throw new EvaluationError(
          'UNKNOWN_NODE',
          `Pair references unknown node: ${pair.left}, ${pair.right}`,
        );
      }
      if (pair.left === pair.right) {
        throw new EvaluationError('DEGENERATE_GRAPH', `Pair must reference two distinct nodes: ${pair.left}`);
      }
      const key = unorderedPairKey(pair.left, pair.right);
      if (seenPairs.has(key)) {
        throw new EvaluationError('DUPLICATE_EDGE', `Duplicate candidate pair: ${pair.left}, ${pair.right}`);
      }
      seenPairs.add(key);
    }
  }

  if (input.candidates) {
    const seenCandidates = new Set<string>();
    for (const candidate of input.candidates) {
      if (!universe.has(candidate)) {
        throw new EvaluationError('UNKNOWN_CANDIDATE', `Unknown candidate: ${candidate}`);
      }
      if (seenCandidates.has(candidate)) {
        throw new EvaluationError('INVALID_SCHEMA', `Duplicate candidate: ${candidate}`);
      }
      seenCandidates.add(candidate);
    }
  }
}

/**
 * Validate and normalize a threshold map.
 * Requires at least one metric dimension; bounds must be finite in [0, 1]
 * with `min <= max` and at least one bound present.
 */
export function validateThresholdMap(raw: unknown): ThresholdMap {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new EvaluationError('INVALID_THRESHOLD', 'Thresholds must be an object keyed by metric dimension');
  }
  const entries = Object.entries(raw as Record<string, unknown>);
  if (entries.length === 0) {
    throw new EvaluationError('INVALID_THRESHOLD', 'At least one metric threshold is required');
  }

  const normalized: ThresholdMap = {};
  // Sort keys so validation error selection and resulting key order are stable.
  entries.sort(([left], [right]) => (left < right ? -1 : 1));
  for (const [dimension, spec] of entries) {
    if (!METRIC_DIMENSION_SET.has(dimension)) {
      throw new EvaluationError('INVALID_THRESHOLD', `Unknown metric dimension: ${dimension}`);
    }
    if (spec === null || typeof spec !== 'object' || Array.isArray(spec)) {
      throw new EvaluationError('INVALID_THRESHOLD', `Threshold for ${dimension} must be an object`);
    }
    const record = spec as Record<string, unknown>;
    for (const key of Object.keys(record)) {
      if (key !== 'min' && key !== 'max') {
        throw new EvaluationError('INVALID_THRESHOLD', `Unsupported threshold key "${key}" for ${dimension}`);
      }
    }
    const hasMin = record['min'] !== undefined;
    const hasMax = record['max'] !== undefined;
    if (!hasMin && !hasMax) {
      throw new EvaluationError('INVALID_THRESHOLD', `Threshold for ${dimension} must define min and/or max`);
    }
    const min = hasMin ? parseThresholdBound(record['min'], dimension, 'min') : undefined;
    const max = hasMax ? parseThresholdBound(record['max'], dimension, 'max') : undefined;
    if (min !== undefined && max !== undefined && min > max) {
      throw new EvaluationError('INVALID_THRESHOLD', `Threshold for ${dimension} has min > max`);
    }
    const threshold: MetricThreshold = {
      ...(min !== undefined ? { min } : {}),
      ...(max !== undefined ? { max } : {}),
    };
    normalized[dimension as MetricDimension] = threshold;
  }
  return normalized;
}

function parseThresholdBound(value: unknown, dimension: string, bound: 'min' | 'max'): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new EvaluationError(
      'INVALID_THRESHOLD',
      `Threshold ${bound} for ${dimension} must be a finite number`,
    );
  }
  if (value < 0 || value > 1) {
    throw new EvaluationError(
      'INVALID_THRESHOLD',
      `Threshold ${bound} for ${dimension} must be within [0, 1]`,
    );
  }
  return value;
}

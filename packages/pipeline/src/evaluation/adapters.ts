/**
 * Reference provider-agnostic adapter for the evaluation bundle.
 *
 * `ReferenceProbeAdapter` wraps the pipeline's deterministic PC discovery for
 * orientation probes and a deterministic maximal-deviation score for ranking
 * probes. It is one injectable backend only: the evaluation engine depends on
 * the {@link CausalEvaluationAdapter} interface, not on this implementation.
 *
 * @packageDocumentation
 */
import { Matrix } from 'ml-matrix';
import { EvaluationError } from './errors.js';
import { unorderedPairKey } from './keys.js';
import { rankByDescendingScore } from './metrics.js';
import { pcAlgorithm } from '../graph/pc.js';
import type {
  AdapterPrediction,
  CausalEvaluationAdapter,
  PredictedOrientation,
  ProbeInput,
} from './types.js';

/** Identifier of the built-in reference adapter. */
export const REFERENCE_ADAPTER_ID = 'reference-pc-deviation';
/** Version of the built-in reference adapter. */
export const REFERENCE_ADAPTER_VERSION = '1.0.0';

/**
 * Deterministic reference adapter.
 *
 * Orientation probes run stable PC on the dataset and keep directed edges that
 * belong to `input.pairs`. Ranking probes score each candidate by
 * `max_i |x_ij - x_0j| / (|x_0j| + 1)` using the first row as the baseline,
 * then rank descending with lexicographic tie-breaking.
 */
export class ReferenceProbeAdapter implements CausalEvaluationAdapter {
  readonly id = REFERENCE_ADAPTER_ID;
  readonly version = REFERENCE_ADAPTER_VERSION;

  predict(input: ProbeInput): AdapterPrediction {
    const dataset = input.dataset;
    if (dataset === undefined) return {};

    const columns = [...dataset.columns];
    const prediction: { orientations?: PredictedOrientation[]; ranking?: string[] } = {};

    if (input.pairs !== undefined && input.pairs.length > 0) {
      const candidatePairs = new Set(input.pairs.map(pair => unorderedPairKey(pair.left, pair.right)));
      const data = new Matrix(dataset.rows.map(row => [...row]));
      const { graph } = pcAlgorithm(data, columns, { alpha: 0.05, stable: true });
      const orientations: PredictedOrientation[] = [];
      for (const edge of graph.edges) {
        if (edge.directed && candidatePairs.has(unorderedPairKey(edge.source, edge.target))) {
          orientations.push({ source: edge.source, target: edge.target });
        }
      }
      prediction.orientations = orientations;
    }

    if (input.candidates !== undefined && input.candidates.length > 0) {
      const indexByColumn = new Map(columns.map((column, index) => [column, index] as const));
      const firstRow = dataset.rows[0];
      const scores: Record<string, number> = {};
      for (const candidate of input.candidates) {
        const columnIndex = indexByColumn.get(candidate);
        if (columnIndex === undefined) {
          throw new EvaluationError('UNKNOWN_CANDIDATE', `Candidate ${candidate} is not a dataset column`);
        }
        const reference = firstRow[columnIndex];
        let maxDeviation = 0;
        for (const row of dataset.rows) {
          const deviation = Math.abs(row[columnIndex] - reference);
          if (deviation > maxDeviation) maxDeviation = deviation;
        }
        scores[candidate] = maxDeviation / (Math.abs(reference) + 1);
      }
      prediction.ranking = rankByDescendingScore(scores);
    }

    return prediction;
  }
}

/** Factory for the reference adapter. */
export function createReferenceAdapter(): CausalEvaluationAdapter {
  return new ReferenceProbeAdapter();
}

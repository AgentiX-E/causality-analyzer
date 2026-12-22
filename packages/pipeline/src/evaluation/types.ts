/**
 * Data model for the deterministic causal-evaluation bundle.
 *
 * The bundle is provider-agnostic: causal discovery and scoring live behind
 * {@link CausalEvaluationAdapter}; the engine only knows graphs, datasets,
 * labelled expectations, metrics and traces.
 *
 * @packageDocumentation
 */
import type { EvaluationErrorCode } from './errors.js';

/** Directed graph edge used by probe inputs. */
export interface ProbeGraphEdge {
  readonly source: string;
  readonly target: string;
}

/** Simple graph supplied by a probe case. */
export interface ProbeGraph {
  readonly nodes: readonly string[];
  readonly edges: readonly ProbeGraphEdge[];
}

/** Fixed tabular logical input for a probe case. */
export interface ProbeDataset {
  readonly columns: readonly string[];
  readonly rows: readonly (readonly number[])[];
}

/** Candidate unordered pair for orientation probes. */
export interface ProbePair {
  readonly left: string;
  readonly right: string;
}

/** Fixed logical input passed to adapters and guards. */
export interface ProbeInput {
  readonly graph: ProbeGraph;
  readonly dataset?: ProbeDataset;
  readonly pairs?: readonly ProbePair[];
  readonly candidates?: readonly string[];
}

/** Ground-truth causal orientation for one pair. */
export interface ExpectedOrientation {
  readonly source: string;
  readonly target: string;
}

/** Structural invariant asserted on a probe graph. */
export type ProbeInvariant =
  | { readonly kind: 'single_node' }
  | { readonly kind: 'no_edges' }
  | { readonly kind: 'component_count'; readonly value: number };

/** Labelled expectation for a probe case. */
export interface ProbeExpectation {
  readonly orientations?: readonly ExpectedOrientation[];
  readonly ranking?: readonly string[];
  readonly invariant?: ProbeInvariant;
  readonly errorCode?: EvaluationErrorCode;
}

/** One labelled probe case. */
export interface ProbeCase {
  readonly id: string;
  readonly group: string;
  readonly description?: string;
  readonly input: ProbeInput;
  readonly expected: ProbeExpectation;
}

/** Per-dimension threshold gate specification. */
export interface MetricThreshold {
  readonly min?: number;
  readonly max?: number;
}

/** Supported metric dimensions. */
export const METRIC_DIMENSIONS = [
  'directionAccuracy',
  'precisionAtK',
  'recallAtK',
  'mrr',
  'ndcgAtK',
] as const;

/** Union of supported metric dimension names. */
export type MetricDimension = (typeof METRIC_DIMENSIONS)[number];

/** Threshold map keyed by metric dimension. */
export type ThresholdMap = Partial<Record<MetricDimension, MetricThreshold>>;

/** Versioned labelled probe matrix. */
export interface ProbeMatrix {
  readonly schemaVersion: string;
  readonly matrixId: string;
  readonly epoch: number;
  readonly description?: string;
  readonly rankingK: number;
  readonly thresholds: ThresholdMap;
  readonly cases: readonly ProbeCase[];
}

/** Predicted directed orientation returned by an adapter. */
export interface PredictedOrientation {
  readonly source: string;
  readonly target: string;
}

/** Prediction returned by an adapter for one probe input. */
export interface AdapterPrediction {
  readonly orientations?: readonly PredictedOrientation[];
  readonly ranking?: readonly string[];
}

/**
 * Provider-agnostic adapter contract.
 *
 * Implementations wrap any discovery/scoring backend. The evaluation engine
 * never imports a backend directly.
 */
export interface CausalEvaluationAdapter {
  readonly id: string;
  readonly version: string;
  predict(input: ProbeInput): AdapterPrediction;
}

/** Structured decision/step trace entry. */
export interface TraceStep {
  readonly stage: string;
  readonly allow: boolean;
  readonly orientation?: string;
  readonly code: string;
}

/** Per-dimension threshold evaluation result. */
export interface ThresholdResult {
  readonly actual: number | null;
  readonly pass: boolean;
}

/** Evidence entry for one probe case. */
export interface EvidenceCase {
  readonly id: string;
  readonly group: string;
  readonly passed: boolean;
  readonly trace: readonly TraceStep[];
  readonly digest: string;
}

/** Aggregate case counts. */
export interface EvidenceSummary {
  readonly total: number;
  readonly passed: number;
  readonly failed: number;
  readonly expectedErrors: number;
  readonly unexpectedAllows: number;
}

/** Per-group case counts. */
export interface EvidenceGroup {
  readonly group: string;
  readonly total: number;
  readonly passed: number;
  readonly failed: number;
}

/** Deterministic evidence artifact. */
export interface EvaluationEvidence {
  readonly schemaVersion: string;
  readonly matrix: {
    readonly id: string;
    readonly schemaVersion: string;
    readonly epoch: number;
    readonly digest: string;
  };
  readonly adapter: {
    readonly id: string;
    readonly version: string;
  };
  readonly summary: EvidenceSummary;
  readonly groups: readonly EvidenceGroup[];
  readonly metrics: Readonly<Partial<Record<MetricDimension, number>>>;
  readonly thresholds: Readonly<ThresholdMap>;
  readonly thresholdResults: Readonly<Partial<Record<MetricDimension, ThresholdResult>>>;
  readonly accepted: boolean;
  readonly cases: readonly EvidenceCase[];
  readonly digest: string;
}

/** Result of generating one deterministic evidence artifact. */
export interface EvidenceArtifact {
  readonly evidence: EvaluationEvidence;
  readonly json: string;
  readonly digest: string;
}

/** Result of the double-run determinism gate. */
export interface DoubleRunResult extends EvidenceArtifact {
  readonly doubleRunDigest: string;
}

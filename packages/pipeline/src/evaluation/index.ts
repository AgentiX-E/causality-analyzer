/**
 * Deterministic causal-evaluation bundle.
 *
 * @packageDocumentation
 */
export {
  EVALUATION_ERROR_CODES,
  EvaluationError,
  isEvaluationError,
} from './errors.js';
export type { EvaluationErrorCode, EvaluationErrorOptions } from './errors.js';

export {
  canonicalJson,
  digestOf,
  sanitizeForDigest,
  sha256Hex,
  sortKeysDeep,
} from './canonical.js';

export {
  assertFiniteNumber,
  validateDatasetNonSingular,
  validateDatasetNumeric,
  validateDatasetVariance,
  validateGraph,
  validateInputReferences,
  validateThresholdMap,
} from './guards.js';

export {
  directionAccuracy,
  meanReciprocalRank,
  ndcgAtK,
  precisionAtK,
  rankByDescendingScore,
  recallAtK,
  roundMetric,
} from './metrics.js';

export {
  ABLATION_REPORT_SCHEMA_VERSION,
  DEFAULT_RANKING_K,
  EVIDENCE_SCHEMA_VERSION,
  PROBE_MATRIX_SCHEMA_VERSION,
  assertSupportedSchemaVersion,
  parseProbeMatrix,
  parseThresholds,
} from './schema.js';

export {
  REFERENCE_ADAPTER_ID,
  REFERENCE_ADAPTER_VERSION,
  ReferenceProbeAdapter,
  createReferenceAdapter,
} from './adapters.js';

export {
  digestProbeMatrix,
  evaluateProbeMatrix,
  generateEvidenceArtifact,
  runEvaluationWithDoubleRun,
  serializeEvidence,
} from './engine.js';

export { verifyEvidenceArtifact } from './artifact.js';

export {
  runAblationProtocol,
  serializeAblationReport,
} from './ablation.js';
export type {
  AblationArm,
  AblationArmReport,
  AblationProtocolInput,
  AblationReport,
  AblationRevertCriteria,
  FeatureFlagDeclaration,
} from './ablation.js';

export { getBuiltinProbeMatrix } from './probes.js';

export { METRIC_DIMENSIONS } from './types.js';
export type {
  AdapterPrediction,
  CausalEvaluationAdapter,
  DoubleRunResult,
  EvaluationEvidence,
  EvidenceArtifact,
  EvidenceCase,
  EvidenceGroup,
  EvidenceSummary,
  ExpectedOrientation,
  MetricDimension,
  MetricThreshold,
  PredictedOrientation,
  ProbeCase,
  ProbeDataset,
  ProbeExpectation,
  ProbeGraph,
  ProbeGraphEdge,
  ProbeInput,
  ProbeInvariant,
  ProbeMatrix,
  ProbePair,
  ThresholdMap,
  ThresholdResult,
  TraceStep,
} from './types.js';

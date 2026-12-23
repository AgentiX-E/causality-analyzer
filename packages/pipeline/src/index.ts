export { standardize, discretize, extractWindows, imputeMean } from './data/standardizer.js';
export type { StandardizeMethod } from './data/standardizer.js';
export { StatsDetector } from './detect/stats-detector.js';
export type { StatsMethod, StatsDetectorConfig } from './detect/stats-detector.js';
export { SpectralResidualDetector } from './detect/spectral-residual.js';
export type { SRConfig } from './detect/spectral-residual.js';
export { SPOTDetector, DSPOTDetector } from './detect/spot.js';
export type { SPOTConfig, DSPOTConfig } from './detect/spot.js';
export { VotingDetector } from './detect/voting-detector.js';
export type { VotingStrategy, VotingDetectorConfig } from './detect/voting-detector.js';

// Graph — all 32 causal discovery algorithms
export {
  CausalGraph, pcAlgorithm, fisherZTest, pcMaxAlgorithm,
  gesAlgorithm, fciAlgorithm, gfciAlgorithm, rfciAlgorithm,
  directLiNGAM, icaLiNGAM, notearsAlgorithm, golemAlgorithm,
  dagmaAlgorithm, graspAlgorithm, bossAlgorithm,
  rcdAlgorithm, cdnodAlgorithm, mvpcAlgorithm,
  tsIcdAlgorithm, varLingam, pcmciAlgorithm, tsFciAlgorithm,
  timinoAlgorithm, ginDetect, faskAlgorithm, ccdAlgorithm,
  imagesAlgorithm, discoverClusters,
  stabilitySelection, starsSelection, exactSearch, kciTest,
  growShrink, targetedDiscovery, OnlinePC, detectCausalDrift, detectDriftFromGraphs,
  // PCMCI+
  pcmciPlusAlgorithm, ciTest, parCorrTest, cmiknnTest, gsquaredCITest,
  orientCPDAG,
  // CAM-UV + Meta-Learner
  camUVAlgorithm, extractCharacteristics, recommendAlgorithm,
  // Data generators
  generateVARTimeSeries, generateNonlinearVARTimeSeries, generateSCMTimeSeries,
  simpleTestTimeSeries, chainTimeSeries, fullyConnectedVAR1,
} from './graph/index.js';
export type {
  PCConfig, GESConfig, TSConfig, TimeSeriesEdge, TSResult,
  KCIConfig, NOTEARSConfig, GRaSPConfig, RCDConfig,
  CDNODConfig, MVPCConfig, BOSSConfig, GFCIConfig,
  RFCIConfig, StabilityResult, StARSResult, FASKConfig,
  DAGMAConfig, CCDConfig, ClusterResult, GOLEMConfig,
  ICALiNGAMConfig, PCMCIEdge, PCMCIResult, PCMCIconfig,
  VARLiNGAMConfig, VARLiNGAMResult, TsFCIResult, TsFCIConfig,
  TiMINoResult, GINResult, OnlinePCConfig, StreamingGraphState, GraphChangeEvent,
  DriftDetectionResult,
  // PCMCI+ types
  CIBackend, CITestResult,
  // CAM-UV + Meta-Learner types
  CAMUVConfig, CAMUVResult, DiscoveryAlgorithm, DataCharacteristics,
  AlgorithmRecommendation, MetaLearnerResult,
  // Generator types
  VARGeneratorConfig, NonlinearVARConfig, NonlinearityType,
  SCMMechanism, SCMTimeSeriesConfig, TestTimeSeries,
} from './graph/index.js';

// Analyze (RCA)
export { HeuristicPathRCA, RandomWalkRCA, HTRCA, FPGrowthRCA } from './analyze/index.js';
export { RHTScorer, DAScorer, CIRCAPipeline, CIRCA_VERSION } from './analyze/index.js';
export type {
  RHTConfig, DAConfig, RHTAggregator, CIRCADiagnostic, CIRCADiagnostics,
  CIRCAVerboseResult, MetricFamily, MultiMetricOptions, CIRCADescribe,
} from './analyze/index.js';
export { RobustScorer, defaultServiceExtractor } from './analyze/index.js';
export type {
  RobustScorerConfig, RobustAggregation, RobustTransform, RobustScaleFallback,
  MetricContribution, ServiceScore, RobustScoreResult, RobustScoreOptions,
} from './analyze/index.js';
export {
  MultiSourceScorer, bucketTraceSpans, traceShiftsFromBuckets,
  bucketTraceOperations, traceOperationShiftsFromBuckets,
  isTraceReachable, isTraceRoot, resolveGrpcPeerService, serviceTopologyKey,
} from './analyze/index.js';
export type {
  TraceSpan, TraceBucket, TraceBuckets, TraceShift, TraceOperationBucket,
  TraceOperationBuckets, TraceOperationShift, MultiSourceConfig,
  TraceCallEdge, TraceTopology, MetricCandidate, MultiSourceResult,
} from './analyze/index.js';
export {
  DEFAULT_LOG_LOCALIZER_CONFIG, isErrorLogMessage, isRestartLogMessage,
  localizeLogRootCause, normalizeLogTemplate,
} from './analyze/index.js';
export type {
  LogEntry, LogLocalizerConfig, LogServiceEvidence, LogLocalizationResult,
} from './analyze/index.js';

// Agent
export { RCAgent } from './agent/rca-agent.js';
export type {
  RCAgentConfig, DiagnoseV3Options, AnomalyDetector, RCAMethod,
  CausalGraphResult, RCARankEntry, RCADiagnosis, RCAPrediction, MultiSourceSummary,
} from './agent/rca-agent.js';
export { LLMServiceAdjudicator, buildAdjudicationMessages } from './agent/llm-adjudicator.js';
export type {
  AdjudicationCandidate, AdjudicationInput, AdjudicationDecision, LLMAdjudicatorConfig,
  CandidateLatencyEvidence,
} from './agent/llm-adjudicator.js';

// Causal Inference
export {
  CausalAnalysis, identifyBackdoor, identifyFrontdoor,
  estimateLinearRegression, refutePlaceboTreatment,
  refuteDataSubset, refuteBootstrap,
} from './infer/index.js';
export type { RefutationResult, LinearRegressionEstimate } from './infer/index.js';

// Effect estimation (I7)
export {
  findBackdoorSet, adjustBackdoor, estimateFrontdoor,
  estimateIV, estimatePropensityScore, estimatePSMatching,
  estimateDoublyRobust,
} from './infer/index.js';

// GCM
export {
  StructuralCausalModel, cateToRCA,
  evaluateMechanismR2, evaluateMSE,
  shapleyAttribute, bootstrapRCA,
  detectMechanismChanges, distributionChangeRobust, changeAttributionCI,
  resitTest,
} from './gcm/index.js';
export type { RESITResult, RESITConfig, MechanismChangeResult } from './gcm/index.js';

// Visualization
export {
  buildGraphVizData, buildTimeseriesVizData, buildRankingVizData,
} from './viz/index.js';
export type {
  GraphVisualizationData, GraphVizNode,
  TimeSeriesChartData, TimeSeriesDataPoint, AnomalyRegion, ThresholdLine,
  RCARankingData, RankingEntry, RankingEvidence, PropagationPath,
} from './viz/index.js';
export { FusionAnalyzer } from './viz/index.js';
export type { FusionConfig, FusionStrategy } from './viz/index.js';

// ── Bayesian Network Inference (all engines + factor algebra) ──
export {
  cptToFactor, factorMultiply, factorMarginalize,
  factorReduce, factorNormalize,
  variableElimination, junctionTreeInference,
  loopyBeliefPropagation, likelihoodWeighting, gibbsSampling,
  estimateCPTs, bruteForceOracle,
  DirichletLearner,
} from './infer/index.js';
export type { Factor, CPT, Evidence, JunctionTreeResult, CredibleInterval } from './infer/index.js';

// ── Audit Trail ────────────────────────────────────────────────
export { AuditTrail } from './audit-trail.js';
export type { AuditEntryType, AuditVerifyResult } from './audit-trail.js';

// ── NL Explainer ───────────────────────────────────────────────
export {
  explainRCA, explainSensitivity, explainEstimate, explainDetection,
} from './explainer.js';
export type {
  RCAExplanation, SensitivityExplanation, EstimateExplanation,
} from './explainer.js';

// ── LLM Provider Abstraction ─────────────────────────────────
export {
  OpenAICompatibleLLMProvider, OpenAICompatibleEmbeddingProvider,
  MeteredLLMProvider, CachingLLMProvider, LLMError,
  createLLMProvider, createEmbeddingProvider, resolveLLMConfig,
  resolveLLMProvider, detectLLMProvider, toProviderConfig,
} from './llm/index.js';
export type {
  ChatRole, ChatMessage, ModelTier, BuiltInProvider, LLMProviderKind,
  TokenUsage, LLMRequest, LLMResponse, LLMProvider, LLMProviderConfig,
  ResolvedLLMProviderConfig, EmbeddingRequest, EmbeddingResponse, EmbeddingProvider,
  EmbeddingProviderConfig, LLMErrorCode, TokenMeterRecord, TokenMeterOptions,
} from './llm/index.js';

// ── LLM-Powered Explainer ────────────────────────────────────
export {
  explainRCAWithLLM,
  explainSensitivityWithLLM,
  explainEstimateWithLLM,
} from './explain/llm-explainer.js';
export type { LLMExplainerOptions } from './explain/llm-explainer.js';

// ── LLM-Enhanced Causal Reasoning ──────────────────────────────
export {
  proposeCausalGraph,
  fuseDomainKnowledge,
  applyDomainKnowledge,
  explainAnalysis,
  generateHypotheses,
  CausalDialogue,
} from './explain/llm-causal.js';
export type {
  GraphProposal,
  DomainFusionResult,
  UnifiedExplanation,
  LLMCausalConfig,
  AnalysisResultType,
  AnalysisInput,
} from './explain/llm-causal.js';

// ── Observability ──────────────────────────────────────────────
export { AuditLogger, MetricsRegistry } from './observability.js';
export type { AuditEntry, MetricCounter, MetricHistogram } from './observability.js';

// ── Infrastructure ───────────────────────────────────────────
export { RateLimiter } from './rate-limiter.js';
export type { RateLimiterConfig, RateLimitResult, RateLimitCheckResult, OverflowStrategy } from './rate-limiter.js';
export { EncryptedStore } from './encrypted-store.js';
export type { EncryptedStoreConfig } from './encrypted-store.js';

// ── HTTP Server ──────────────────────────────────────────────
export { CausalityServer } from './server.js';

// ── Streaming ────────────────────────────────────────────────
export { StreamingPipeline } from './streaming.js';
export type { StreamingConfig, StreamingResult } from './streaming.js';

// ── Health Check ─────────────────────────────────────────────
export { HealthChecker } from './health.js';
export type { HealthStatus, HealthCheckResult } from './health.js';

// ── Parallel ──────────────────────────────────────────────────
export { WorkerPool, sequentialRestart } from './parallel/index.js';

// ── Constants ─────────────────────────────────────────────────
export { CONSTANTS, clamp, safeDiv, safeLog } from './constants.js';

// ── Benchmark ────────────────────────────────────────────────
export { runBenchmark, computeSHD, formatBenchmarkTable, asiaGraph, sachsGraph, mBiasGraph, butterflyGraph, childGraph, alarmGraph, randomDAG, generateLinearData } from './benchmark.js';
export type { BenchmarkResult, AlgorithmResult } from './benchmark.js';

// ── Deterministic Causal Evaluation ──────────────────────────
export {
  EVALUATION_ERROR_CODES, EvaluationError, isEvaluationError,
  canonicalJson, digestOf, sanitizeForDigest, sha256Hex, sortKeysDeep,
  assertFiniteNumber, validateDatasetNonSingular, validateDatasetNumeric,
  validateDatasetVariance, validateGraph, validateInputReferences, validateThresholdMap,
  directionAccuracy, meanReciprocalRank, ndcgAtK, precisionAtK,
  rankByDescendingScore, recallAtK, roundMetric,
  ABLATION_REPORT_SCHEMA_VERSION, DEFAULT_RANKING_K, EVIDENCE_SCHEMA_VERSION,
  PROBE_MATRIX_SCHEMA_VERSION, assertSupportedSchemaVersion, parseProbeMatrix, parseThresholds,
  REFERENCE_ADAPTER_ID, REFERENCE_ADAPTER_VERSION, ReferenceProbeAdapter, createReferenceAdapter,
  digestProbeMatrix, evaluateProbeMatrix, generateEvidenceArtifact,
  runEvaluationWithDoubleRun, serializeEvidence, verifyEvidenceArtifact,
  runAblationProtocol, serializeAblationReport, getBuiltinProbeMatrix, METRIC_DIMENSIONS,
} from './evaluation/index.js';
export type {
  EvaluationErrorCode, EvaluationErrorOptions, AblationArm, AblationArmReport,
  AblationProtocolInput, AblationReport, AblationRevertCriteria, FeatureFlagDeclaration,
  AdapterPrediction, CausalEvaluationAdapter, DoubleRunResult, EvaluationEvidence,
  EvidenceArtifact, EvidenceCase, EvidenceGroup, EvidenceSummary, ExpectedOrientation,
  MetricDimension, MetricThreshold, PredictedOrientation, ProbeCase, ProbeDataset,
  ProbeExpectation, ProbeGraph, ProbeGraphEdge, ProbeInput, ProbeInvariant,
  ProbeMatrix, ProbePair, ThresholdMap, ThresholdResult, TraceStep,
} from './evaluation/index.js';

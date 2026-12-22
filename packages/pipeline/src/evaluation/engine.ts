/**
 * Deterministic probe-matrix evaluation engine.
 *
 * The engine validates every case fail-closed, records structured decision
 * traces, computes pure metrics, applies per-dimension threshold gates, and
 * emits a deterministic evidence artifact with SHA-256 digests.
 *
 * @packageDocumentation
 */
import { canonicalJson, digestOf, sanitizeForDigest, sha256Hex, sortKeysDeep } from './canonical.js';
import { EvaluationError, isEvaluationError } from './errors.js';
import {
  validateDatasetNonSingular,
  validateDatasetNumeric,
  validateDatasetVariance,
  validateGraph,
  validateInputReferences,
  validateThresholdMap,
} from './guards.js';
import { directedKey, orientationLabel, unorderedPairKey } from './keys.js';
import {
  directionAccuracy,
  meanReciprocalRank,
  ndcgAtK,
  precisionAtK,
  recallAtK,
  roundMetric,
} from './metrics.js';
import { assertSupportedSchemaVersion, EVIDENCE_SCHEMA_VERSION, PROBE_MATRIX_SCHEMA_VERSION } from './schema.js';
import type {
  AdapterPrediction,
  CausalEvaluationAdapter,
  EvaluationEvidence,
  EvidenceArtifact,
  EvidenceCase,
  EvidenceGroup,
  DoubleRunResult,
  MetricDimension,
  PredictedOrientation,
  ProbeCase,
  ProbeGraph,
  ProbeInput,
  ProbeInvariant,
  ProbeMatrix,
  ThresholdResult,
  TraceStep,
} from './types.js';

interface RankingMetrics {
  readonly precisionAtK: number;
  readonly recallAtK: number;
  readonly mrr: number;
  readonly ndcgAtK: number;
}

interface CaseOutcome {
  readonly evidenceCase: EvidenceCase;
  readonly directionCorrect: number;
  readonly directionTotal: number;
  readonly ranking?: RankingMetrics;
  readonly expectedErrorMatched: boolean;
  readonly unexpectedAllow: boolean;
}

interface CaseOutcomeExtras {
  readonly directionCorrect?: number;
  readonly directionTotal?: number;
  readonly ranking?: RankingMetrics;
  readonly expectedErrorMatched?: boolean;
  readonly unexpectedAllow?: boolean;
}

function compareStrings(left: string, right: string): number {
  return left < right ? -1 : 1;
}

function validateAdapter(adapter: unknown): asserts adapter is CausalEvaluationAdapter {
  if (typeof adapter !== 'object' || adapter === null) {
    throw new EvaluationError('ADAPTER_ERROR', 'Adapter must be an object implementing predict()');
  }
  const candidate = adapter as Partial<CausalEvaluationAdapter>;
  if (
    typeof candidate.id !== 'string' ||
    candidate.id.length === 0 ||
    typeof candidate.version !== 'string' ||
    candidate.version.length === 0 ||
    typeof candidate.predict !== 'function'
  ) {
    throw new EvaluationError(
      'ADAPTER_ERROR',
      'Adapter must expose non-empty id/version and a predict(input) function',
    );
  }
}

function runGuard<T>(
  trace: TraceStep[],
  stage: string,
  okCode: string,
  operation: () => T,
): T {
  try {
    const result = operation();
    trace.push({ stage, allow: true, code: okCode });
    return result;
  } catch (error) {
    const code = isEvaluationError(error) ? error.code : 'ADAPTER_ERROR';
    trace.push({ stage, allow: false, code });
    throw error;
  }
}

function cloneInput(input: ProbeInput): ProbeInput {
  return {
    graph: {
      nodes: [...input.graph.nodes],
      edges: input.graph.edges.map(edge => ({ source: edge.source, target: edge.target })),
    },
    ...(input.dataset !== undefined
      ? {
          dataset: {
            columns: [...input.dataset.columns],
            rows: input.dataset.rows.map(row => [...row]),
          },
        }
      : {}),
    ...(input.pairs !== undefined
      ? { pairs: input.pairs.map(pair => ({ left: pair.left, right: pair.right })) }
      : {}),
    ...(input.candidates !== undefined ? { candidates: [...input.candidates] } : {}),
  };
}

function validatePrediction(
  raw: AdapterPrediction,
  input: ProbeInput,
): { readonly orientations: readonly PredictedOrientation[]; readonly ranking?: readonly string[] } {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    throw new EvaluationError('ADAPTER_ERROR', 'Adapter prediction must be an object');
  }
  const record = raw as unknown as Record<string, unknown>;
  const universe = new Set(input.dataset ? input.dataset.columns : input.graph.nodes);
  const candidatePairs =
    input.pairs !== undefined
      ? new Set(input.pairs.map(pair => unorderedPairKey(pair.left, pair.right)))
      : null;

  const orientations: PredictedOrientation[] = [];
  const rawOrientations = record['orientations'];
  if (rawOrientations !== undefined) {
    if (!Array.isArray(rawOrientations)) {
      throw new EvaluationError('ADAPTER_ERROR', 'Adapter orientations must be an array');
    }
    const seenPairs = new Set<string>();
    for (const item of rawOrientations) {
      if (item === null || typeof item !== 'object' || Array.isArray(item)) {
        throw new EvaluationError('ADAPTER_ERROR', 'Each predicted orientation must be an object');
      }
      const entry = item as Record<string, unknown>;
      const source = entry['source'];
      const target = entry['target'];
      if (typeof source !== 'string' || typeof target !== 'string') {
        throw new EvaluationError('ADAPTER_ERROR', 'Predicted orientation requires string source and target');
      }
      if (!universe.has(source) || !universe.has(target)) {
        throw new EvaluationError('UNKNOWN_NODE', `Predicted orientation references unknown node: ${source}->${target}`);
      }
      if (source === target) {
        throw new EvaluationError('CYCLIC_GRAPH', `Predicted orientation is a self-loop: ${source}`);
      }
      const pairKey = unorderedPairKey(source, target);
      if (seenPairs.has(pairKey)) {
        throw new EvaluationError('DUPLICATE_EDGE', `Duplicate predicted pair: ${source}, ${target}`);
      }
      if (candidatePairs !== null && !candidatePairs.has(pairKey)) {
        throw new EvaluationError('UNKNOWN_CANDIDATE', `Predicted pair is not a candidate pair: ${source}, ${target}`);
      }
      seenPairs.add(pairKey);
      orientations.push({ source, target });
    }
  }

  let ranking: readonly string[] | undefined;
  const rawRanking = record['ranking'];
  if (rawRanking !== undefined) {
    if (!Array.isArray(rawRanking)) {
      throw new EvaluationError('ADAPTER_ERROR', 'Adapter ranking must be an array');
    }
    const seenRanking = new Set<string>();
    const validatedRanking: string[] = [];
    for (const item of rawRanking) {
      if (typeof item !== 'string') {
        throw new EvaluationError('ADAPTER_ERROR', 'Ranking entries must be strings');
      }
      if (seenRanking.has(item)) {
        throw new EvaluationError('DUPLICATE_RANKING', `Duplicate ranking entry: ${item}`);
      }
      seenRanking.add(item);
      validatedRanking.push(item);
    }
    if (input.candidates !== undefined) {
      const candidateSet = new Set(input.candidates);
      for (const candidate of input.candidates) {
        if (!seenRanking.has(candidate)) {
          throw new EvaluationError('INCOMPLETE_RANKING', `Ranking is missing candidate: ${candidate}`);
        }
      }
      for (const item of validatedRanking) {
        if (!candidateSet.has(item)) {
          throw new EvaluationError('UNKNOWN_CANDIDATE', `Ranking contains unknown candidate: ${item}`);
        }
      }
    }
    ranking = validatedRanking;
  }

  return {
    orientations,
    ...(ranking !== undefined ? { ranking } : {}),
  };
}

function countComponents(graph: ProbeGraph): number {
  const adjacency = new Map<string, string[]>();
  for (const node of graph.nodes) adjacency.set(node, []);
  for (const edge of graph.edges) {
    adjacency.get(edge.source)!.push(edge.target);
    adjacency.get(edge.target)!.push(edge.source);
  }
  const visited = new Set<string>();
  let components = 0;
  for (const node of graph.nodes) {
    if (visited.has(node)) continue;
    components++;
    const stack = [node];
    visited.add(node);
    while (stack.length > 0) {
      const current = stack.pop()!;
      for (const neighbor of adjacency.get(current)!) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          stack.push(neighbor);
        }
      }
    }
  }
  return components;
}

function checkInvariant(graph: ProbeGraph, invariant: ProbeInvariant): boolean {
  if (invariant.kind === 'single_node') {
    return graph.nodes.length === 1 && graph.edges.length === 0;
  }
  if (invariant.kind === 'no_edges') {
    return graph.edges.length === 0;
  }
  return countComponents(graph) === invariant.value;
}

function invariantPassCode(invariant: ProbeInvariant): string {
  if (invariant.kind === 'single_node') return 'SINGLE_NODE_OK';
  if (invariant.kind === 'no_edges') return 'NO_EDGES_OK';
  return 'COMPONENT_COUNT_OK';
}

function buildOutcome(
  probeCase: ProbeCase,
  trace: TraceStep[],
  passed: boolean,
  extras?: CaseOutcomeExtras,
): CaseOutcome {
  const digest = digestOf({
    id: probeCase.id,
    group: probeCase.group,
    input: sanitizeForDigest(probeCase.input),
    expected: sanitizeForDigest(probeCase.expected),
    passed,
    trace,
  });
  const evidenceCase: EvidenceCase = {
    id: probeCase.id,
    group: probeCase.group,
    passed,
    trace,
    digest,
  };
  return {
    evidenceCase,
    directionCorrect: extras?.directionCorrect ?? 0,
    directionTotal: extras?.directionTotal ?? 0,
    expectedErrorMatched: extras?.expectedErrorMatched ?? false,
    unexpectedAllow: extras?.unexpectedAllow ?? false,
    ...(extras?.ranking !== undefined ? { ranking: extras.ranking } : {}),
  };
}

function evaluateCase(
  probeCase: ProbeCase,
  adapter: CausalEvaluationAdapter,
  rankingK: number,
): CaseOutcome {
  const trace: TraceStep[] = [];
  const input = probeCase.input;
  const expected = probeCase.expected;
  let passed = true;

  try {
    runGuard(trace, 'graph_guard', 'GRAPH_VALID', () => validateGraph(input.graph));
    if (input.dataset !== undefined) {
      const dataset = input.dataset;
      runGuard(trace, 'numeric_guard', 'NUMERIC_FINITE', () => validateDatasetNumeric(dataset));
      runGuard(trace, 'variance_guard', 'VARIANCE_NONZERO', () => validateDatasetVariance(dataset));
      runGuard(trace, 'singularity_guard', 'MATRIX_NONSINGULAR', () => validateDatasetNonSingular(dataset));
    }
    runGuard(trace, 'input_guard', 'INPUT_REFERENCES_OK', () => validateInputReferences(input));
  } catch (error) {
    if (!isEvaluationError(error)) throw error;
    if (expected.errorCode === error.code) {
      trace.push({ stage: 'expectation', allow: true, code: 'EXPECTED_ERROR' });
      trace.push({ stage: 'case', allow: true, code: 'CASE_PASSED' });
      return buildOutcome(probeCase, trace, true, { expectedErrorMatched: true });
    }
    trace.push({
      stage: 'expectation',
      allow: false,
      code: expected.errorCode !== undefined ? 'EXPECTED_ERROR_MISMATCH' : 'UNEXPECTED_ERROR',
    });
    trace.push({ stage: 'case', allow: false, code: 'CASE_FAILED' });
    return buildOutcome(probeCase, trace, false);
  }

  if (expected.errorCode !== undefined) {
    trace.push({ stage: 'expectation', allow: false, code: 'UNEXPECTED_ALLOW' });
    trace.push({ stage: 'case', allow: false, code: 'CASE_FAILED' });
    return buildOutcome(probeCase, trace, false, { unexpectedAllow: true });
  }

  if (expected.invariant !== undefined) {
    const invariantOk = checkInvariant(input.graph, expected.invariant);
    trace.push({
      stage: 'invariant',
      allow: invariantOk,
      code: invariantOk ? invariantPassCode(expected.invariant) : 'INVARIANT_MISMATCH',
    });
    if (!invariantOk) passed = false;
  }

  let directionCorrect = 0;
  let directionTotal = 0;
  let rankingMetrics: RankingMetrics | undefined;

  if (expected.orientations !== undefined || expected.ranking !== undefined) {
    let prediction: { readonly orientations: readonly PredictedOrientation[]; readonly ranking?: readonly string[] };
    try {
      prediction = validatePrediction(adapter.predict(cloneInput(input)), input);
      if (expected.ranking !== undefined && prediction.ranking === undefined) {
        throw new EvaluationError('INCOMPLETE_RANKING', 'Adapter returned no ranking for a ranking probe');
      }
      trace.push({ stage: 'adapter', allow: true, code: 'ADAPTER_INVOKED' });
    } catch (error) {
      const code = isEvaluationError(error) ? error.code : 'ADAPTER_ERROR';
      trace.push({ stage: 'adapter', allow: false, code });
      trace.push({ stage: 'expectation', allow: false, code: 'UNEXPECTED_ERROR' });
      trace.push({ stage: 'case', allow: false, code: 'CASE_FAILED' });
      return buildOutcome(probeCase, trace, false);
    }

    if (expected.orientations !== undefined) {
      const predictedKeys = new Set(
        prediction.orientations.map(item => directedKey(item.source, item.target)),
      );
      for (const expectedOrientation of expected.orientations) {
        const forwardKey = directedKey(expectedOrientation.source, expectedOrientation.target);
        const reverseKey = directedKey(expectedOrientation.target, expectedOrientation.source);
        const correct = predictedKeys.has(forwardKey);
        const reversed = !correct && predictedKeys.has(reverseKey);
        let code: string;
        let orientation: string;
        if (correct) {
          code = 'ORIENTATION_CORRECT';
          orientation = orientationLabel(expectedOrientation.source, expectedOrientation.target);
        } else if (reversed) {
          code = 'ORIENTATION_REVERSED';
          orientation = orientationLabel(expectedOrientation.target, expectedOrientation.source);
        } else {
          code = 'ORIENTATION_MISSING';
          orientation = 'unoriented';
        }
        trace.push({ stage: 'direction', allow: correct, orientation, code });
        directionTotal++;
        if (correct) {
          directionCorrect++;
        } else {
          passed = false;
        }
      }
    }

    if (expected.ranking !== undefined) {
      const ranked = prediction.ranking!;
      const expectedRanking = expected.ranking;
      const prefixMatches = expectedRanking.every((item, index) => ranked[index] === item);
      trace.push({
        stage: 'ranking',
        allow: prefixMatches,
        code: prefixMatches ? 'RANKING_EXACT' : 'RANKING_MISMATCH',
      });
      if (!prefixMatches) passed = false;
      rankingMetrics = {
        precisionAtK: precisionAtK(expectedRanking, ranked, rankingK),
        recallAtK: recallAtK(expectedRanking, ranked, rankingK),
        mrr: meanReciprocalRank(expectedRanking, ranked),
        ndcgAtK: ndcgAtK(expectedRanking, ranked, rankingK),
      };
    }
  }

  trace.push({ stage: 'case', allow: passed, code: passed ? 'CASE_PASSED' : 'CASE_FAILED' });
  return buildOutcome(probeCase, trace, passed, {
    directionCorrect,
    directionTotal,
    ...(rankingMetrics !== undefined ? { ranking: rankingMetrics } : {}),
  });
}

/**
 * Evaluate a validated probe matrix against an injected adapter and return
 * the deterministic evidence artifact.
 */
export function evaluateProbeMatrix(
  matrix: ProbeMatrix,
  adapter: CausalEvaluationAdapter,
): EvaluationEvidence {
  assertSupportedSchemaVersion(matrix.schemaVersion, PROBE_MATRIX_SCHEMA_VERSION, 'probe matrix');
  const thresholds = validateThresholdMap(matrix.thresholds);
  validateAdapter(adapter);
  const candidateCases: unknown = matrix.cases;
  if (!Array.isArray(candidateCases) || candidateCases.length === 0) {
    throw new EvaluationError('INVALID_SCHEMA', 'Probe matrix must contain at least one case');
  }
  const seenIds = new Set<string>();
  for (const probeCase of matrix.cases) {
    if (seenIds.has(probeCase.id)) {
      throw new EvaluationError('INVALID_SCHEMA', `Duplicate probe case id: ${probeCase.id}`);
    }
    seenIds.add(probeCase.id);
  }

  const matrixDigest = digestOf(sanitizeForDigest(matrix));
  const sortedCases = [...matrix.cases].sort((left, right) => compareStrings(left.id, right.id));

  let directionCorrectTotal = 0;
  let directionTotal = 0;
  let rankingCaseCount = 0;
  let precisionSum = 0;
  let recallSum = 0;
  let mrrSum = 0;
  let ndcgSum = 0;
  const outcomes: CaseOutcome[] = [];

  for (const probeCase of sortedCases) {
    const outcome = evaluateCase(probeCase, adapter, matrix.rankingK);
    outcomes.push(outcome);
    directionCorrectTotal += outcome.directionCorrect;
    directionTotal += outcome.directionTotal;
    if (outcome.ranking !== undefined) {
      rankingCaseCount++;
      precisionSum += outcome.ranking.precisionAtK;
      recallSum += outcome.ranking.recallAtK;
      mrrSum += outcome.ranking.mrr;
      ndcgSum += outcome.ranking.ndcgAtK;
    }
  }

  const metrics: Partial<Record<MetricDimension, number>> = {};
  if (directionTotal > 0) {
    metrics.directionAccuracy = roundMetric(directionCorrectTotal / directionTotal);
  }
  if (rankingCaseCount > 0) {
    metrics.precisionAtK = roundMetric(precisionSum / rankingCaseCount);
    metrics.recallAtK = roundMetric(recallSum / rankingCaseCount);
    metrics.mrr = roundMetric(mrrSum / rankingCaseCount);
    metrics.ndcgAtK = roundMetric(ndcgSum / rankingCaseCount);
  }

  const finished = outcomes.filter(outcome => outcome.evidenceCase.passed).length;
  const summary = {
    total: outcomes.length,
    passed: finished,
    failed: outcomes.length - finished,
    expectedErrors: outcomes.filter(outcome => outcome.expectedErrorMatched).length,
    unexpectedAllows: outcomes.filter(outcome => outcome.unexpectedAllow).length,
  };

  const groupCounts = new Map<string, { total: number; passed: number }>();
  for (const outcome of outcomes) {
    const group = outcome.evidenceCase.group;
    const current = groupCounts.get(group) ?? { total: 0, passed: 0 };
    current.total++;
    if (outcome.evidenceCase.passed) current.passed++;
    groupCounts.set(group, current);
  }
  const groups: EvidenceGroup[] = [...groupCounts.entries()]
    .sort(([left], [right]) => compareStrings(left, right))
    .map(([group, counts]) => ({
      group,
      total: counts.total,
      passed: counts.passed,
      failed: counts.total - counts.passed,
    }));

  const thresholdResults: Partial<Record<MetricDimension, ThresholdResult>> = {};
  let allThresholdsPass = true;
  const thresholdDimensions = (Object.keys(thresholds) as MetricDimension[]).sort(compareStrings);
  for (const dimension of thresholdDimensions) {
    const spec = thresholds[dimension]!;
    const actual = metrics[dimension] ?? null;
    const minOk = spec.min === undefined || (actual !== null && actual >= spec.min);
    const maxOk = spec.max === undefined || (actual !== null && actual <= spec.max);
    const pass = actual !== null && minOk && maxOk;
    thresholdResults[dimension] = { actual, pass };
    if (!pass) allThresholdsPass = false;
  }

  const accepted = summary.failed === 0 && allThresholdsPass;
  const evidenceBase = {
    schemaVersion: EVIDENCE_SCHEMA_VERSION,
    matrix: {
      id: matrix.matrixId,
      schemaVersion: matrix.schemaVersion,
      epoch: matrix.epoch,
      digest: matrixDigest,
    },
    adapter: {
      id: adapter.id,
      version: adapter.version,
    },
    summary,
    groups,
    metrics,
    thresholds,
    thresholdResults,
    accepted,
    cases: outcomes.map(outcome => outcome.evidenceCase),
  };
  const digest = digestOf(evidenceBase);
  return { ...evidenceBase, digest };
}

/** Serialize evidence as canonical pretty JSON with a trailing newline. */
export function serializeEvidence(evidence: EvaluationEvidence): string {
  return `${JSON.stringify(sortKeysDeep(evidence), null, 2)}\n`;
}

/** Evaluate once and serialize the deterministic evidence artifact. */
export function generateEvidenceArtifact(
  matrix: ProbeMatrix,
  adapter: CausalEvaluationAdapter,
): EvidenceArtifact {
  const evidence = evaluateProbeMatrix(matrix, adapter);
  const json = serializeEvidence(evidence);
  return { evidence, json, digest: evidence.digest };
}

/**
 * Determinism gate: run evidence generation twice and require byte-identical
 * JSON and identical SHA-256 digests.
 */
export function runEvaluationWithDoubleRun(
  matrix: ProbeMatrix,
  adapter: CausalEvaluationAdapter,
): DoubleRunResult {
  const first = generateEvidenceArtifact(matrix, adapter);
  const second = generateEvidenceArtifact(matrix, adapter);
  if (first.json !== second.json || first.digest !== second.digest) {
    throw new EvaluationError(
      'NON_DETERMINISTIC',
      `Evidence generation is not deterministic (digest ${sha256Hex(first.json)} vs ${sha256Hex(second.json)})`,
    );
  }
  return { ...first, doubleRunDigest: second.digest };
}

/** Digest of a probe matrix (canonical JSON + SHA-256). */
export function digestProbeMatrix(matrix: ProbeMatrix): string {
  return sha256Hex(canonicalJson(sanitizeForDigest(matrix)));
}

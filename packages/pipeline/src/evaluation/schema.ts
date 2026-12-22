/**
 * Versioned schemas and normalization for probe matrices.
 *
 * Schema versioning rules (documented in `docs/reference/model-evaluation.md`):
 *   - Additive fields increment the minor version and must be optional.
 *   - Breaking changes increment the major version and require a migration.
 *   - Readers accept exactly the current schema version and reject other
 *     versions with `UNSUPPORTED_SCHEMA_VERSION` (no silent coercion).
 *
 * @packageDocumentation
 */
import { z } from 'zod';
import { EvaluationError, EVALUATION_ERROR_CODES } from './errors.js';
import { unorderedPairKey } from './keys.js';
import { validateThresholdMap } from './guards.js';
import type {
  ExpectedOrientation,
  ProbeCase,
  ProbeDataset,
  ProbeExpectation,
  ProbeGraph,
  ProbeInput,
  ProbeMatrix,
  ProbePair,
  ThresholdMap,
} from './types.js';

/** Current probe-matrix schema version. */
export const PROBE_MATRIX_SCHEMA_VERSION = '1.0.0';
/** Current evidence-artifact schema version. */
export const EVIDENCE_SCHEMA_VERSION = '1.0.0';
/** Current ablation-report schema version. */
export const ABLATION_REPORT_SCHEMA_VERSION = '1.0.0';
/** Default ranking cutoff when `rankingK` is omitted. */
export const DEFAULT_RANKING_K = 3;

const graphEdgeSchema = z.object({
  source: z.string().min(1),
  target: z.string().min(1),
}).strict();

const graphSchema = z.object({
  nodes: z.array(z.string().min(1)),
  edges: z.array(graphEdgeSchema),
}).strict();

const datasetSchema = z.object({
  columns: z.array(z.string().min(1)).min(1),
  rows: z.array(z.array(z.unknown())),
}).strict();

const pairSchema = z.object({
  left: z.string().min(1),
  right: z.string().min(1),
}).strict();

const inputSchema = z.object({
  graph: graphSchema,
  dataset: datasetSchema.optional(),
  pairs: z.array(pairSchema).min(1).optional(),
  candidates: z.array(z.string().min(1)).min(1).optional(),
}).strict();

const invariantSchema = z.discriminatedUnion('kind', [
  z.object({ kind: z.literal('single_node') }).strict(),
  z.object({ kind: z.literal('no_edges') }).strict(),
  z.object({ kind: z.literal('component_count'), value: z.number().int().positive() }).strict(),
]);

const orientationSchema = z.object({
  source: z.string().min(1),
  target: z.string().min(1),
}).strict();

const expectationSchema = z.object({
  orientations: z.array(orientationSchema).min(1).optional(),
  ranking: z.array(z.string().min(1)).min(1).optional(),
  invariant: invariantSchema.optional(),
  errorCode: z.enum(EVALUATION_ERROR_CODES).optional(),
}).strict();

const caseSchema = z.object({
  id: z.string().min(1),
  group: z.string().min(1),
  description: z.string().optional(),
  input: inputSchema,
  expected: expectationSchema,
}).strict();

const matrixSchema = z.object({
  schemaVersion: z.string().min(1),
  matrixId: z.string().min(1),
  epoch: z.number().int().positive(),
  description: z.string().optional(),
  rankingK: z.number().int().positive().optional(),
  thresholds: z.unknown(),
  cases: z.array(caseSchema).min(1),
}).strict();

/**
 * Reject unsupported schema versions (strict equality, no silent migration).
 */
export function assertSupportedSchemaVersion(version: string, supported: string, label: string): void {
  if (version !== supported) {
    throw new EvaluationError(
      'UNSUPPORTED_SCHEMA_VERSION',
      `${label} schema version ${version} is not supported (expected ${supported})`,
    );
  }
}

/** Validate and normalize a threshold map from untrusted JSON. */
export function parseThresholds(raw: unknown): ThresholdMap {
  return validateThresholdMap(raw);
}

function normalizeDataset(raw: { columns: string[]; rows: unknown[][] }): ProbeDataset {
  const columns = [...raw.columns];
  if (new Set(columns).size !== columns.length) {
    throw new EvaluationError('INVALID_SCHEMA', 'Dataset contains duplicate column names');
  }
  const rows = raw.rows.map((row, rowIndex) => {
    if (row.length !== columns.length) {
      throw new EvaluationError(
        'INVALID_SCHEMA',
        `Dataset row ${rowIndex} has ${row.length} values, expected ${columns.length}`,
      );
    }
    return row.map((value, columnIndex) => {
      if (typeof value !== 'number') {
        throw new EvaluationError(
          'INVALID_SCHEMA',
          `Dataset value at row ${rowIndex}, column ${columnIndex} is not a number`,
        );
      }
      return value;
    });
  });
  return { columns, rows };
}

function normalizeInput(raw: z.infer<typeof inputSchema>): ProbeInput {
  const graph: ProbeGraph = {
    nodes: [...raw.graph.nodes],
    edges: raw.graph.edges.map(edge => ({ source: edge.source, target: edge.target })),
  };
  const input: ProbeInput = {
    graph,
    ...(raw.dataset !== undefined ? { dataset: normalizeDataset(raw.dataset) } : {}),
    ...(raw.pairs !== undefined
      ? { pairs: raw.pairs.map(pair => ({ left: pair.left, right: pair.right })) }
      : {}),
    ...(raw.candidates !== undefined ? { candidates: [...raw.candidates] } : {}),
  };
  return input;
}

function normalizeExpectation(
  raw: z.infer<typeof expectationSchema>,
  input: ProbeInput,
  rankingK: number,
): ProbeExpectation {
  const presentFields = [
    raw.orientations !== undefined,
    raw.ranking !== undefined,
    raw.invariant !== undefined,
    raw.errorCode !== undefined,
  ].filter(Boolean).length;
  if (presentFields === 0) {
    throw new EvaluationError('INVALID_SCHEMA', 'Probe expectation must define at least one assertion');
  }
  if (raw.errorCode !== undefined && presentFields > 1) {
    throw new EvaluationError('INVALID_SCHEMA', 'Expected errorCode cannot be combined with other expectations');
  }

  const universe = new Set(input.dataset ? input.dataset.columns : input.graph.nodes);
  const expectation: ProbeExpectation = {};

  if (raw.orientations !== undefined) {
    if (input.pairs === undefined) {
      throw new EvaluationError('INVALID_SCHEMA', 'Orientation expectations require candidate pairs');
    }
    const candidateKeys = new Set(input.pairs.map(pair => unorderedPairKey(pair.left, pair.right)));
    const seenExpected = new Set<string>();
    const orientations: ExpectedOrientation[] = [];
    for (const item of raw.orientations) {
      if (!universe.has(item.source) || !universe.has(item.target)) {
        throw new EvaluationError(
          'INVALID_SCHEMA',
          `Expected orientation references unknown node: ${item.source}->${item.target}`,
        );
      }
      if (item.source === item.target) {
        throw new EvaluationError('INVALID_SCHEMA', `Expected orientation must reference two nodes: ${item.source}`);
      }
      const key = unorderedPairKey(item.source, item.target);
      if (!candidateKeys.has(key)) {
        throw new EvaluationError(
          'INVALID_SCHEMA',
          `Expected orientation pair is not listed in input.pairs: ${item.source}, ${item.target}`,
        );
      }
      if (seenExpected.has(key)) {
        throw new EvaluationError('INVALID_SCHEMA', 'Duplicate expected orientation pair');
      }
      seenExpected.add(key);
      orientations.push({ source: item.source, target: item.target });
    }
    (expectation as { orientations?: readonly ExpectedOrientation[] }).orientations = orientations;
  }

  if (raw.ranking !== undefined) {
    if (input.candidates === undefined) {
      throw new EvaluationError('INVALID_SCHEMA', 'Ranking expectations require input.candidates');
    }
    const candidateSet = new Set(input.candidates);
    const seenRanking = new Set<string>();
    const ranking: string[] = [];
    for (const item of raw.ranking) {
      if (!candidateSet.has(item)) {
        throw new EvaluationError('INVALID_SCHEMA', `Expected ranking item is not a candidate: ${item}`);
      }
      if (seenRanking.has(item)) {
        throw new EvaluationError('INVALID_SCHEMA', `Duplicate expected ranking item: ${item}`);
      }
      seenRanking.add(item);
      ranking.push(item);
    }
    if (rankingK > input.candidates.length) {
      throw new EvaluationError(
        'INVALID_PARAMETER',
        `rankingK ${rankingK} exceeds candidate count ${input.candidates.length}`,
      );
    }
    (expectation as { ranking?: readonly string[] }).ranking = ranking;
  }

  if (raw.invariant !== undefined) {
    const invariant = raw.invariant;
    if (invariant.kind === 'component_count') {
      (expectation as { invariant?: ProbeExpectation['invariant'] }).invariant = {
        kind: 'component_count',
        value: invariant.value,
      };
    } else {
      (expectation as { invariant?: ProbeExpectation['invariant'] }).invariant = { kind: invariant.kind };
    }
  }

  if (raw.errorCode !== undefined) {
    (expectation as { errorCode?: ProbeExpectation['errorCode'] }).errorCode = raw.errorCode;
  }
  return expectation;
}

/**
 * Parse and validate a raw probe matrix JSON value into a normalized
 * `ProbeMatrix`. Throws typed {@link EvaluationError} failures.
 */
export function parseProbeMatrix(raw: unknown): ProbeMatrix {
  const parsedResult = matrixSchema.safeParse(raw);
  if (!parsedResult.success) {
    const issue = parsedResult.error.issues[0];
    const location = issue.path.join('.');
    throw new EvaluationError(
      'INVALID_SCHEMA',
      location.length > 0 ? `${location}: ${issue.message}` : issue.message,
    );
  }
  const parsed = parsedResult.data;
  assertSupportedSchemaVersion(parsed.schemaVersion, PROBE_MATRIX_SCHEMA_VERSION, 'probe matrix');
  const thresholds = parseThresholds(parsed.thresholds);
  const rankingK = parsed.rankingK ?? DEFAULT_RANKING_K;

  const seenCaseIds = new Set<string>();
  const cases: ProbeCase[] = [];
  for (const rawCase of parsed.cases) {
    if (seenCaseIds.has(rawCase.id)) {
      throw new EvaluationError('INVALID_SCHEMA', `Duplicate probe case id: ${rawCase.id}`);
    }
    seenCaseIds.add(rawCase.id);
    const input = normalizeInput(rawCase.input);
    const expected = normalizeExpectation(rawCase.expected, input, rankingK);
    const probeCase: ProbeCase = {
      id: rawCase.id,
      group: rawCase.group,
      input,
      expected,
      ...(rawCase.description !== undefined ? { description: rawCase.description } : {}),
    };
    cases.push(probeCase);
  }

  return {
    schemaVersion: parsed.schemaVersion,
    matrixId: parsed.matrixId,
    epoch: parsed.epoch,
    rankingK,
    thresholds,
    cases,
    ...(parsed.description !== undefined ? { description: parsed.description } : {}),
  };
}

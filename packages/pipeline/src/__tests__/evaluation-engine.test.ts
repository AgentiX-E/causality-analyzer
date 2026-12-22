/**
 * Unit tests for the deterministic evaluation engine, evidence artifacts,
 * double-run identity gate and replay verification.
 */
import { describe, it, expect } from 'vitest';
import {
  DEFAULT_RANKING_K,
  EvaluationError,
  PROBE_MATRIX_SCHEMA_VERSION,
  createReferenceAdapter,
  digestProbeMatrix,
  evaluateProbeMatrix,
  generateEvidenceArtifact,
  getBuiltinProbeMatrix,
  meanReciprocalRank,
  ndcgAtK,
  precisionAtK,
  recallAtK,
  runEvaluationWithDoubleRun,
  serializeEvidence,
  verifyEvidenceArtifact,
} from '../evaluation/index.js';
import type {
  AdapterPrediction,
  CausalEvaluationAdapter,
  ProbeCase,
  ProbeMatrix,
  ThresholdMap,
} from '../evaluation/index.js';

function makeMatrix(
  cases: ProbeCase[],
  options: {
    thresholds?: ThresholdMap;
    rankingK?: number;
    epoch?: number;
    matrixId?: string;
  } = {},
): ProbeMatrix {
  return {
    schemaVersion: PROBE_MATRIX_SCHEMA_VERSION,
    matrixId: options.matrixId ?? 'engine-unit-matrix',
    epoch: options.epoch ?? 1,
    rankingK: options.rankingK ?? DEFAULT_RANKING_K,
    thresholds: options.thresholds ?? { directionAccuracy: { min: 0 } },
    cases,
  };
}

function adapterReturning(prediction: unknown): CausalEvaluationAdapter {
  return {
    id: 'stub-adapter',
    version: '1.0.0',
    predict: () => prediction as AdapterPrediction,
  };
}

function expectCode(fn: () => unknown, code: string): void {
  let caught: unknown;
  try {
    fn();
  } catch (error) {
    caught = error;
  }
  expect(caught).toBeInstanceOf(EvaluationError);
  expect((caught as EvaluationError).code).toBe(code);
}

const singleNodeCase: ProbeCase = {
  id: 'single-node',
  group: 'invariants',
  input: { graph: { nodes: ['A'], edges: [] } },
  expected: { invariant: { kind: 'single_node' } },
};

const orientationCase: ProbeCase = {
  id: 'orientation-case',
  group: 'orientation',
  input: {
    graph: {
      nodes: ['A', 'B', 'C', 'D'],
      edges: [{ source: 'A', target: 'B' }],
    },
    pairs: [
      { left: 'A', right: 'B' },
      { left: 'C', right: 'D' },
    ],
  },
  expected: {
    orientations: [
      { source: 'A', target: 'B' },
      { source: 'C', target: 'D' },
    ],
  },
};

const rankingCase: ProbeCase = {
  id: 'ranking-case',
  group: 'ranking',
  input: {
    graph: { nodes: ['a', 'b', 'c'], edges: [] },
    candidates: ['a', 'b', 'c'],
  },
  expected: { ranking: ['b', 'a'] },
};

describe('built-in deterministic bundle', () => {
  it('passes all built-in probes with byte-identical double-run evidence', () => {
    const matrix = getBuiltinProbeMatrix();
    const adapter = createReferenceAdapter();
    const first = runEvaluationWithDoubleRun(matrix, adapter);
    const second = runEvaluationWithDoubleRun(matrix, adapter);

    expect(first.evidence.accepted).toBe(true);
    expect(first.evidence.summary).toEqual({
      total: 14,
      passed: 14,
      failed: 0,
      expectedErrors: 8,
      unexpectedAllows: 0,
    });
    expect(first.evidence.groups).toEqual([
      { group: 'edge-cases', total: 8, passed: 8, failed: 0 },
      { group: 'invariants', total: 3, passed: 3, failed: 0 },
      { group: 'orientation', total: 2, passed: 2, failed: 0 },
      { group: 'ranking', total: 1, passed: 1, failed: 0 },
    ]);
    expect(first.evidence.metrics).toEqual({
      directionAccuracy: 1,
      precisionAtK: 1,
      recallAtK: 0.666667,
      mrr: 1,
      ndcgAtK: 1,
    });
    expect(first.evidence.thresholdResults['recallAtK']).toEqual({
      actual: 0.666667,
      pass: true,
    });
    expect(first.evidence.matrix.digest).toBe(digestProbeMatrix(matrix));
    expect(first.digest).toBe(first.doubleRunDigest);
    expect(first.json).toBe(second.json);
    expect(first.digest).toHaveLength(64);
    expect(first.json.endsWith('\n')).toBe(true);
    expect(first.evidence.cases[0]!.id).toBe('edge-cyclic-graph');
    for (const evidenceCase of first.evidence.cases) {
      expect(evidenceCase.digest).toHaveLength(64);
    }
    const serialized = serializeEvidence(first.evidence);
    expect(serialized).toBe(first.json);
    expect(verifyEvidenceArtifact(first.json, matrix)).toEqual(first.evidence);
    expect(verifyEvidenceArtifact(JSON.parse(first.json) as unknown, matrix)).toEqual(
      first.evidence,
    );
  });

  it('generates artifacts once and records adapter identity', () => {
    const matrix = makeMatrix([singleNodeCase]);
    const artifact = generateEvidenceArtifact(matrix, {
      id: 'custom',
      version: '2.3.4',
      predict: () => ({}),
    });
    expect(artifact.evidence.adapter).toEqual({ id: 'custom', version: '2.3.4' });
    expect(artifact.digest).toBe(artifact.evidence.digest);
  });
});

describe('engine validation and guard flows', () => {
  it('rejects invalid schema versions, thresholds, adapters and case lists', () => {
    const validMatrix = makeMatrix([singleNodeCase]);
    const adapter = adapterReturning({});

    expectCode(
      () => evaluateProbeMatrix({ ...validMatrix, schemaVersion: '2.0.0' }, adapter),
      'UNSUPPORTED_SCHEMA_VERSION',
    );
    expectCode(
      () =>
        evaluateProbeMatrix(
          { ...validMatrix, thresholds: { mrr: { min: 2 } } },
          adapter,
        ),
      'INVALID_THRESHOLD',
    );

    const invalidAdapters: unknown[] = [
      null,
      undefined,
      {},
      { id: '', version: '1.0.0', predict: () => ({}) },
      { id: 'a', version: '', predict: () => ({}) },
      { id: 'a', version: '1', predict: 'not-a-function' },
    ];
    for (const invalidAdapter of invalidAdapters) {
      expectCode(
        () => evaluateProbeMatrix(validMatrix, invalidAdapter as CausalEvaluationAdapter),
        'ADAPTER_ERROR',
      );
    }

    expectCode(
      () => evaluateProbeMatrix({ ...validMatrix, cases: [] }, adapter),
      'INVALID_SCHEMA',
    );
    expectCode(
      () => evaluateProbeMatrix({ ...validMatrix, cases: [singleNodeCase, singleNodeCase] }, adapter),
      'INVALID_SCHEMA',
    );
  });

  it('flags unexpected allows for probes expecting a typed error', () => {
    const matrix = makeMatrix(
      [
        {
          id: 'should-error',
          group: 'edge-cases',
          input: { graph: { nodes: ['A'], edges: [] } },
          expected: { errorCode: 'DEGENERATE_GRAPH' },
        },
      ],
      { thresholds: { directionAccuracy: { min: 0 } } },
    );
    const evidence = evaluateProbeMatrix(matrix, adapterReturning({}));
    expect(evidence.accepted).toBe(false);
    expect(evidence.summary).toEqual({
      total: 1,
      passed: 0,
      failed: 1,
      expectedErrors: 0,
      unexpectedAllows: 1,
    });
    expect(evidence.cases[0]!.trace).toEqual([
      { stage: 'graph_guard', allow: true, code: 'GRAPH_VALID' },
      { stage: 'input_guard', allow: true, code: 'INPUT_REFERENCES_OK' },
      { stage: 'expectation', allow: false, code: 'UNEXPECTED_ALLOW' },
      { stage: 'case', allow: false, code: 'CASE_FAILED' },
    ]);
  });

  it('reports expected-error mismatches and unexpected guard errors', () => {
    const matrix = makeMatrix([
      {
        id: 'wrong-error',
        group: 'edge-cases',
        input: { graph: { nodes: [], edges: [] } },
        expected: { errorCode: 'UNKNOWN_NODE' },
      },
      {
        id: 'unexpected-error',
        group: 'edge-cases',
        input: {
          graph: {
            nodes: ['A', 'B'],
            edges: [
              { source: 'A', target: 'B' },
              { source: 'B', target: 'A' },
            ],
          },
        },
        expected: { invariant: { kind: 'no_edges' } },
      },
    ]);
    const evidence = evaluateProbeMatrix(matrix, adapterReturning({}));
    expect(evidence.summary.failed).toBe(2);
    const wrong = evidence.cases.find(item => item.id === 'wrong-error')!;
    expect(wrong.trace).toContainEqual({
      stage: 'graph_guard',
      allow: false,
      code: 'DEGENERATE_GRAPH',
    });
    expect(wrong.trace).toContainEqual({
      stage: 'expectation',
      allow: false,
      code: 'EXPECTED_ERROR_MISMATCH',
    });
    const unexpected = evidence.cases.find(item => item.id === 'unexpected-error')!;
    expect(unexpected.trace).toContainEqual({
      stage: 'graph_guard',
      allow: false,
      code: 'CYCLIC_GRAPH',
    });
    expect(unexpected.trace).toContainEqual({
      stage: 'expectation',
      allow: false,
      code: 'UNEXPECTED_ERROR',
    });
  });

  it('propagates non-EvaluationError thrown by a guard input as fail-closed', () => {
    const throwingGraph = {
      get nodes(): string[] {
        throw new Error('graph access failed');
      },
      edges: [],
    } as unknown as ProbeCase['input']['graph'];
    const matrix = makeMatrix([
      {
        id: 'throwing-graph',
        group: 'edge-cases',
        input: { graph: throwingGraph },
        expected: { invariant: { kind: 'no_edges' } },
      },
    ]);
    expect(() => evaluateProbeMatrix(matrix, adapterReturning({}))).toThrow(
      'graph access failed',
    );
  });

  it('handles non-finite dataset values expected to fail closed with digests', () => {
    const matrix = makeMatrix([
      {
        id: 'non-finite',
        group: 'edge-cases',
        input: {
          graph: { nodes: ['A', 'B'], edges: [] },
          dataset: {
            columns: ['A', 'B'],
            rows: [
              [Number.NaN, 1],
              [2, 3],
            ],
          },
        },
        expected: { errorCode: 'NON_FINITE_NUMBER' },
      },
    ]);
    const evidence = evaluateProbeMatrix(matrix, adapterReturning({}));
    expect(evidence.summary.expectedErrors).toBe(1);
    expect(evidence.cases[0]!.passed).toBe(true);
    expect(evidence.cases[0]!.digest).toHaveLength(64);
    expect(evidence.cases[0]!.trace).toContainEqual({
      stage: 'numeric_guard',
      allow: false,
      code: 'NON_FINITE_NUMBER',
    });
  });

  it('evaluates structural invariants and reports mismatches', () => {
    const matrix = makeMatrix([
      {
        id: 'single-mismatch',
        group: 'invariants',
        input: { graph: { nodes: ['A', 'B'], edges: [] } },
        expected: { invariant: { kind: 'single_node' } },
      },
      {
        id: 'no-edges-mismatch',
        group: 'invariants',
        input: {
          graph: { nodes: ['A', 'B'], edges: [{ source: 'A', target: 'B' }] },
        },
        expected: { invariant: { kind: 'no_edges' } },
      },
      {
        id: 'components-mismatch',
        group: 'invariants',
        input: {
          graph: { nodes: ['A', 'B'], edges: [{ source: 'A', target: 'B' }] },
        },
        expected: { invariant: { kind: 'component_count', value: 2 } },
      },
    ]);
    const evidence = evaluateProbeMatrix(matrix, adapterReturning({}));
    expect(evidence.summary.failed).toBe(3);
    for (const item of evidence.cases) {
      expect(item.trace).toContainEqual({
        stage: 'invariant',
        allow: false,
        code: 'INVARIANT_MISMATCH',
      });
    }
  });
});

describe('orientation and ranking evaluation', () => {
  it('records correct, reversed and missing orientations with accuracy metric', () => {
    const matrix = makeMatrix([orientationCase], {
      thresholds: { directionAccuracy: { min: 0 } },
    });
    const evidence = evaluateProbeMatrix(
      matrix,
      adapterReturning({ orientations: [{ source: 'B', target: 'A' }] }),
    );
    expect(evidence.metrics.directionAccuracy).toBe(0);
    expect(evidence.cases[0]!.passed).toBe(false);
    expect(evidence.cases[0]!.trace).toContainEqual({
      stage: 'direction',
      allow: false,
      orientation: 'B->A',
      code: 'ORIENTATION_REVERSED',
    });
    expect(evidence.cases[0]!.trace).toContainEqual({
      stage: 'direction',
      allow: false,
      orientation: 'unoriented',
      code: 'ORIENTATION_MISSING',
    });
  });

  it('computes direction accuracy for partially correct orientations', () => {
    const matrix = makeMatrix([orientationCase], {
      thresholds: { directionAccuracy: { min: 0.5 } },
    });
    const evidence = evaluateProbeMatrix(
      matrix,
      adapterReturning({
        orientations: [
          { source: 'A', target: 'B' },
          { source: 'D', target: 'C' },
        ],
      }),
    );
    expect(evidence.metrics.directionAccuracy).toBe(0.5);
    expect(evidence.cases[0]!.passed).toBe(false);
    expect(evidence.cases[0]!.trace).toContainEqual({
      stage: 'direction',
      allow: true,
      orientation: 'A->B',
      code: 'ORIENTATION_CORRECT',
    });
  });

  it('evaluates exact and mismatched rankings and ranking metrics', () => {
    const exact = evaluateProbeMatrix(
      makeMatrix([rankingCase], {
        rankingK: 2,
        thresholds: { precisionAtK: { min: 0.9 } },
      }),
      adapterReturning({ ranking: ['b', 'a', 'c'] }),
    );
    expect(exact.cases[0]!.passed).toBe(true);
    expect(exact.metrics).toEqual({
      precisionAtK: 1,
      recallAtK: 1,
      mrr: 1,
      ndcgAtK: 1,
    });
    expect(exact.cases[0]!.trace).toContainEqual({
      stage: 'ranking',
      allow: true,
      code: 'RANKING_EXACT',
    });

    const ranked = ['c', 'a', 'b'];
    const mismatch = evaluateProbeMatrix(
      makeMatrix([rankingCase], {
        rankingK: 2,
        thresholds: { precisionAtK: { min: 0 } },
      }),
      adapterReturning({ ranking: ranked }),
    );
    const expected = ['b', 'a'];
    expect(mismatch.metrics).toEqual({
      precisionAtK: precisionAtK(expected, ranked, 2),
      recallAtK: recallAtK(expected, ranked, 2),
      mrr: meanReciprocalRank(expected, ranked),
      ndcgAtK: ndcgAtK(expected, ranked, 2),
    });
    expect(mismatch.cases[0]!.passed).toBe(false);
    expect(mismatch.cases[0]!.trace).toContainEqual({
      stage: 'ranking',
      allow: false,
      code: 'RANKING_MISMATCH',
    });
  });

  it('fails closed when a ranking prediction is missing', () => {
    const evidence = evaluateProbeMatrix(
      makeMatrix([rankingCase], { thresholds: { mrr: { min: 0 } } }),
      adapterReturning({}),
    );
    expect(evidence.cases[0]!.trace).toContainEqual({
      stage: 'adapter',
      allow: false,
      code: 'INCOMPLETE_RANKING',
    });
    expect(evidence.cases[0]!.passed).toBe(false);
  });

  it('validates adapter predictions and reports typed codes', () => {
    const invalidPredictions: Array<{ prediction: unknown; code: string }> = [
      { prediction: null, code: 'ADAPTER_ERROR' },
      { prediction: [], code: 'ADAPTER_ERROR' },
      { prediction: { orientations: 'bad' }, code: 'ADAPTER_ERROR' },
      { prediction: { orientations: [null] }, code: 'ADAPTER_ERROR' },
      { prediction: { orientations: [{ source: 1, target: 'B' }] }, code: 'ADAPTER_ERROR' },
      { prediction: { orientations: [{ source: 'A', target: 'Z' }] }, code: 'UNKNOWN_NODE' },
      { prediction: { orientations: [{ source: 'A', target: 'A' }] }, code: 'CYCLIC_GRAPH' },
      {
        prediction: {
          orientations: [
            { source: 'A', target: 'B' },
            { source: 'B', target: 'A' },
          ],
        },
        code: 'DUPLICATE_EDGE',
      },
      { prediction: { orientations: [{ source: 'B', target: 'C' }] }, code: 'UNKNOWN_CANDIDATE' },
    ];
    for (const { prediction, code } of invalidPredictions) {
      const evidence = evaluateProbeMatrix(
        makeMatrix([orientationCase]),
        adapterReturning(prediction),
      );
      expect(evidence.cases[0]!.passed).toBe(false);
      expect(evidence.cases[0]!.trace).toContainEqual({
        stage: 'adapter',
        allow: false,
        code,
      });
    }

    const badRankings: Array<{ prediction: unknown; code: string }> = [
      { prediction: { ranking: 'x' }, code: 'ADAPTER_ERROR' },
      { prediction: { ranking: [1] }, code: 'ADAPTER_ERROR' },
      { prediction: { ranking: ['a', 'a'] }, code: 'DUPLICATE_RANKING' },
      { prediction: { ranking: ['a'] }, code: 'INCOMPLETE_RANKING' },
      { prediction: { ranking: ['a', 'b', 'c', 'z'] }, code: 'UNKNOWN_CANDIDATE' },
    ];
    for (const { prediction, code } of badRankings) {
      const evidence = evaluateProbeMatrix(
        makeMatrix([rankingCase], { thresholds: { mrr: { min: 0 } } }),
        adapterReturning(prediction),
      );
      expect(evidence.cases[0]!.passed).toBe(false);
      expect(evidence.cases[0]!.trace).toContainEqual({
        stage: 'adapter',
        allow: false,
        code,
      });
    }
  });

  it('converts thrown adapter errors into ADAPTER_ERROR', () => {
    const throwingAdapter: CausalEvaluationAdapter = {
      id: 'throws',
      version: '1.0.0',
      predict: () => {
        throw new Error('adapter exploded');
      },
    };
    const evidence = evaluateProbeMatrix(makeMatrix([orientationCase]), throwingAdapter);
    expect(evidence.cases[0]!.trace).toContainEqual({
      stage: 'adapter',
      allow: false,
      code: 'ADAPTER_ERROR',
    });
  });

  it('clones probe inputs before invoking the adapter', () => {
    const mutatingAdapter: CausalEvaluationAdapter = {
      id: 'mutates',
      version: '1.0.0',
      predict: input => {
        input.graph.nodes.push('MUTATED');
        return { orientations: [] };
      },
    };
    const matrix = makeMatrix([orientationCase]);
    evaluateProbeMatrix(matrix, mutatingAdapter);
    expect(matrix.cases[0]!.input.graph.nodes).toEqual(['A', 'B', 'C', 'D']);
  });
});

describe('threshold gates and metric availability', () => {
  it('fails thresholds when the corresponding metric is absent', () => {
    const matrix = makeMatrix([singleNodeCase], {
      thresholds: {
        directionAccuracy: { min: 0.5 },
        mrr: { max: 0.5 },
      },
    });
    const evidence = evaluateProbeMatrix(matrix, adapterReturning({}));
    expect(evidence.summary.failed).toBe(0);
    expect(evidence.accepted).toBe(false);
    expect(evidence.thresholdResults).toEqual({
      directionAccuracy: { actual: null, pass: false },
      mrr: { actual: null, pass: false },
    });
  });

  it('supports max-only and min+max thresholds', () => {
    const matrix = makeMatrix([rankingCase], {
      rankingK: 2,
      thresholds: {
        precisionAtK: { max: 1 },
        mrr: { min: 0, max: 1 },
      },
    });
    const evidence = evaluateProbeMatrix(
      matrix,
      adapterReturning({ ranking: ['b', 'a', 'c'] }),
    );
    expect(evidence.accepted).toBe(true);
    expect(evidence.thresholdResults).toEqual({
      mrr: { actual: 1, pass: true },
      precisionAtK: { actual: 1, pass: true },
    });
  });

  it('rejects a passing case when a max threshold is violated', () => {
    const matrix = makeMatrix([rankingCase], {
      rankingK: 2,
      thresholds: { precisionAtK: { max: 0.5 } },
    });
    const evidence = evaluateProbeMatrix(
      matrix,
      adapterReturning({ ranking: ['b', 'a', 'c'] }),
    );
    expect(evidence.summary.failed).toBe(0);
    expect(evidence.accepted).toBe(false);
    expect(evidence.thresholdResults['precisionAtK']).toEqual({
      actual: 1,
      pass: false,
    });
  });

  it('supports orientation-only matrices without ranking metrics', () => {
    const evidence = evaluateProbeMatrix(
      makeMatrix([orientationCase], { thresholds: { directionAccuracy: { min: 1 } } }),
      adapterReturning({
        orientations: [
          { source: 'A', target: 'B' },
          { source: 'C', target: 'D' },
        ],
      }),
    );
    expect(evidence.accepted).toBe(true);
    expect(evidence.metrics).toEqual({ directionAccuracy: 1 });
  });
});

describe('double-run identity and artifact verification', () => {
  it('fails closed with NON_DETERMINISTIC when evidence changes between runs', () => {
    const rankingMatrix = makeMatrix([rankingCase], {
      rankingK: 2,
      thresholds: { mrr: { min: 0 } },
    });
    let calls = 0;
    const alternating: CausalEvaluationAdapter = {
      id: 'alternating',
      version: '1.0.0',
      predict: () => {
        calls++;
        return { ranking: calls === 1 ? ['b', 'a', 'c'] : ['a', 'b', 'c'] };
      },
    };
    expectCode(() => runEvaluationWithDoubleRun(rankingMatrix, alternating), 'NON_DETERMINISTIC');
  });

  it('verifies artifacts and rejects malformed, stale or tampered artifacts', () => {
    const matrix = getBuiltinProbeMatrix();
    const { json } = generateEvidenceArtifact(matrix, createReferenceAdapter());
    const parsed = JSON.parse(json) as Record<string, unknown>;

    expect(verifyEvidenceArtifact(json, matrix).digest).toHaveLength(64);
    expect(verifyEvidenceArtifact(parsed, matrix).accepted).toBe(true);

    expectCode(() => verifyEvidenceArtifact('{not-json', matrix), 'INVALID_SCHEMA');
    expectCode(() => verifyEvidenceArtifact(null, matrix), 'INVALID_SCHEMA');
    expectCode(() => verifyEvidenceArtifact([], matrix), 'INVALID_SCHEMA');
    expectCode(() => verifyEvidenceArtifact(42, matrix), 'INVALID_SCHEMA');
    expectCode(() => verifyEvidenceArtifact({ ...parsed, schemaVersion: 1 }, matrix), 'INVALID_SCHEMA');
    expectCode(
      () => verifyEvidenceArtifact({ ...parsed, schemaVersion: '2.0.0' }, matrix),
      'UNSUPPORTED_SCHEMA_VERSION',
    );
    expectCode(() => verifyEvidenceArtifact({ ...parsed, matrix: null }, matrix), 'INVALID_SCHEMA');
    expectCode(() => verifyEvidenceArtifact({ ...parsed, matrix: [] }, matrix), 'INVALID_SCHEMA');

    const matrixSection = parsed['matrix'] as Record<string, unknown>;
    expectCode(
      () => verifyEvidenceArtifact({ ...parsed, matrix: { ...matrixSection, epoch: '1' } }, matrix),
      'INVALID_SCHEMA',
    );
    expectCode(
      () => verifyEvidenceArtifact({ ...parsed, matrix: { ...matrixSection, epoch: 99 } }, matrix),
      'STALE_EPOCH',
    );
    expectCode(
      () => verifyEvidenceArtifact({ ...parsed, matrix: { ...matrixSection, id: 'other' } }, matrix),
      'DIGEST_MISMATCH',
    );
    expectCode(
      () =>
        verifyEvidenceArtifact(
          { ...parsed, matrix: { ...matrixSection, digest: 'deadbeef' } },
          matrix,
        ),
      'DIGEST_MISMATCH',
    );
    expectCode(
      () => verifyEvidenceArtifact({ ...parsed, digest: 123 }, matrix),
      'INVALID_SCHEMA',
    );
    expectCode(
      () => verifyEvidenceArtifact({ ...parsed, accepted: false }, matrix),
      'DIGEST_MISMATCH',
    );
  });
});

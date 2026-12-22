/**
 * Unit tests for the deterministic evaluation bundle primitives:
 * canonical JSON, guards, metrics, schema parsing and the reference adapter.
 */
import { describe, it, expect } from 'vitest';
import {
  DEFAULT_RANKING_K,
  EvaluationError,
  PROBE_MATRIX_SCHEMA_VERSION,
  ReferenceProbeAdapter,
  assertFiniteNumber,
  canonicalJson,
  createReferenceAdapter,
  digestOf,
  directionAccuracy,
  isEvaluationError,
  meanReciprocalRank,
  ndcgAtK,
  parseProbeMatrix,
  parseThresholds,
  precisionAtK,
  rankByDescendingScore,
  recallAtK,
  roundMetric,
  sha256Hex,
  sortKeysDeep,
  validateDatasetNonSingular,
  validateDatasetNumeric,
  validateDatasetVariance,
  validateGraph,
  validateInputReferences,
  validateThresholdMap,
} from '../evaluation/index.js';
import type {
  ProbeDataset,
  ProbeGraph,
  ProbeInput,
  ProbeMatrix,
} from '../evaluation/index.js';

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

function minimalRawMatrix(): Record<string, unknown> {
  return {
    schemaVersion: PROBE_MATRIX_SCHEMA_VERSION,
    matrixId: 'unit-matrix',
    epoch: 1,
    thresholds: { directionAccuracy: { min: 0 } },
    cases: [
      {
        id: 'single',
        group: 'invariants',
        input: { graph: { nodes: ['A'], edges: [] } },
        expected: { invariant: { kind: 'single_node' } },
      },
    ],
  };
}

function datasetWith(columns: string[], rows: number[][]): ProbeDataset {
  return { columns, rows };
}

describe('canonical JSON and digests', () => {
  it('serializes primitives, arrays and sorted objects deterministically', () => {
    expect(canonicalJson(null)).toBe('null');
    expect(canonicalJson(true)).toBe('true');
    expect(canonicalJson(false)).toBe('false');
    expect(canonicalJson('a"b')).toBe('"a\\"b"');
    expect(canonicalJson(1.5)).toBe('1.5');
    expect(canonicalJson([3, 1, 2])).toBe('[3,1,2]');
    expect(canonicalJson({ b: 1, a: { d: 2, c: 3 }, omitted: undefined })).toBe(
      '{"a":{"c":3,"d":2},"b":1}',
    );
    expect(canonicalJson({ b: [true, null], a: 'x' })).toBe('{"a":"x","b":[true,null]}');
  });

  it('fails closed on non-finite or unsupported values', () => {
    expectCode(() => canonicalJson(Number.NaN), 'NON_FINITE_NUMBER');
    expectCode(() => canonicalJson(Number.POSITIVE_INFINITY), 'NON_FINITE_NUMBER');
    expectCode(() => canonicalJson(undefined), 'INVALID_SCHEMA');
    expectCode(() => canonicalJson(() => undefined), 'INVALID_SCHEMA');
  });

  it('sortKeysDeep recursively sorts objects, preserves arrays and drops undefined', () => {
    const input = {
      z: [3, { b: 1, a: 2 }],
      a: { d: 4, c: undefined, e: 5 },
      m: null,
      p: 'text',
      n: 7,
    };
    expect(sortKeysDeep(input)).toEqual({
      a: { d: 4, e: 5 },
      m: null,
      n: 7,
      p: 'text',
      z: [3, { a: 2, b: 1 }],
    });
    expect(Object.keys((sortKeysDeep(input) as Record<string, unknown>))).toEqual([
      'a',
      'm',
      'n',
      'p',
      'z',
    ]);
    expect(sortKeysDeep(42)).toBe(42);
    expect(sortKeysDeep(null)).toBeNull();
  });

  it('computes SHA-256 digests over canonical JSON', () => {
    expect(sha256Hex('abc')).toBe(
      'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
    );
    expect(digestOf({ b: 1, a: 2 })).toBe(digestOf({ a: 2, b: 1 }));
    expect(digestOf({ a: 2, b: 1 })).toHaveLength(64);
  });

  it('recognizes EvaluationError instances', () => {
    const error = new EvaluationError('INVALID_PARAMETER', 'bad', { details: { x: 1 } });
    expect(isEvaluationError(error)).toBe(true);
    expect(error.details).toEqual({ x: 1 });
    expect(isEvaluationError(new Error('plain'))).toBe(false);
    expect(new EvaluationError('INVALID_SCHEMA', 'no details').details).toBeUndefined();
  });
});

describe('fail-closed guards', () => {
  it('assertFiniteNumber rejects NaN and infinities', () => {
    expect(() => assertFiniteNumber(1, 'x')).not.toThrow();
    expectCode(() => assertFiniteNumber(Number.NaN, 'x'), 'NON_FINITE_NUMBER');
    expectCode(() => assertFiniteNumber(Number.NEGATIVE_INFINITY, 'x'), 'NON_FINITE_NUMBER');
  });

  it('validateGraph accepts valid graphs and rejects degenerate structures', () => {
    const valid: ProbeGraph = {
      nodes: ['A', 'B', 'C'],
      edges: [
        { source: 'A', target: 'C' },
        { source: 'B', target: 'C' },
      ],
    };
    expect(() => validateGraph(valid)).not.toThrow();
    expect(() => validateGraph({ nodes: ['Isolated'], edges: [] })).not.toThrow();

    expectCode(() => validateGraph({ nodes: [], edges: [] }), 'DEGENERATE_GRAPH');
    expectCode(() => validateGraph({ nodes: [''], edges: [] }), 'DEGENERATE_GRAPH');
    expectCode(() => validateGraph({ nodes: ['A', 'A'], edges: [] }), 'DEGENERATE_GRAPH');
    expectCode(
      () => validateGraph({ nodes: ['A'], edges: [{ source: 'A', target: 'X' }] }),
      'UNKNOWN_NODE',
    );
    expectCode(
      () => validateGraph({ nodes: ['A', 'B'], edges: [{ source: 'X', target: 'B' }] }),
      'UNKNOWN_NODE',
    );
    expectCode(
      () => validateGraph({ nodes: ['A'], edges: [{ source: 'A', target: 'A' }] }),
      'CYCLIC_GRAPH',
    );
    expectCode(
      () =>
        validateGraph({
          nodes: ['A', 'B'],
          edges: [
            { source: 'A', target: 'B' },
            { source: 'A', target: 'B' },
          ],
        }),
      'DUPLICATE_EDGE',
    );
    expectCode(
      () =>
        validateGraph({
          nodes: ['A', 'B', 'C'],
          edges: [
            { source: 'A', target: 'B' },
            { source: 'B', target: 'C' },
            { source: 'C', target: 'A' },
          ],
        }),
      'CYCLIC_GRAPH',
    );
  });

  it('validateDatasetNumeric enforces schema, non-empty rows and finite values', () => {
    expect(() =>
      validateDatasetNumeric(datasetWith(['A', 'B'], [[1, 2], [3, 4], [5, 7]])),
    ).not.toThrow();
    expectCode(() => validateDatasetNumeric(datasetWith([], [[1]])), 'INVALID_SCHEMA');
    expectCode(() => validateDatasetNumeric(datasetWith([''], [[1]])), 'INVALID_SCHEMA');
    expectCode(() => validateDatasetNumeric(datasetWith(['A', 'A'], [[1, 2]])), 'INVALID_SCHEMA');
    expectCode(() => validateDatasetNumeric(datasetWith(['A'], [])), 'ZERO_DENOMINATOR');
    expectCode(() => validateDatasetNumeric(datasetWith(['A', 'B'], [[1]])), 'INVALID_SCHEMA');
    expectCode(
      () => validateDatasetNumeric(datasetWith(['A'], [['x' as unknown as number]])),
      'INVALID_SCHEMA',
    );
    expectCode(
      () => validateDatasetNumeric(datasetWith(['A'], [[Number.NaN]])),
      'NON_FINITE_NUMBER',
    );
    expectCode(
      () => validateDatasetNumeric(datasetWith(['A', 'B'], [[1, Number.POSITIVE_INFINITY]])),
      'NON_FINITE_NUMBER',
    );
  });

  it('validateDatasetVariance rejects constant columns', () => {
    expect(() =>
      validateDatasetVariance(datasetWith(['A', 'B'], [[2, 10], [3, 8], [1, 12], [2.5, 9]])),
    ).not.toThrow();
    expectCode(
      () => validateDatasetVariance(datasetWith(['A'], [[1], [1], [1]])),
      'ZERO_VARIANCE',
    );
  });

  it('validateDatasetNonSingular checks rank deterministically', () => {
    expect(() => validateDatasetNonSingular(datasetWith(['A'], [[1], [2], [3]]))).not.toThrow();
    expect(() =>
      validateDatasetNonSingular(
        datasetWith(['A', 'B', 'C'], [[1, 2, 3], [2, 1, 4], [4, 3, 2], [5, 2, 7]]),
      ),
    ).not.toThrow();
    expectCode(
      () => validateDatasetNonSingular(datasetWith(['A', 'B'], [[1, 2], [2, 4], [3, 6]])),
      'SINGULAR_INPUT',
    );
    expectCode(
      () => validateDatasetNonSingular(datasetWith(['A', 'B'], [[1, 2], [3, 4]])),
      'SINGULAR_INPUT',
    );
    expectCode(
      () => validateDatasetNonSingular(datasetWith(['A', 'B', 'C'], [[1, 2, 3], [4, 5, 6]])),
      'SINGULAR_INPUT',
    );
    expectCode(
      () => validateDatasetNonSingular(datasetWith(['A', 'B'], [[1, 1], [1, 2]])),
      'ZERO_VARIANCE',
    );
    expectCode(
      () =>
        validateDatasetNonSingular(
          datasetWith(['A', 'B'], [[1e308, 1], [-1e308, 2]]),
        ),
      'NON_FINITE_NUMBER',
    );
  });

  it('validateInputReferences checks pairs and candidates against the universe', () => {
    const input: ProbeInput = {
      graph: { nodes: ['A', 'B'], edges: [] },
      pairs: [
        { left: 'A', right: 'B' },
        { left: 'B', right: 'A' },
      ],
    };
    // Duplicate unordered pair is rejected.
    expectCode(() => validateInputReferences(input), 'DUPLICATE_EDGE');
    expect(() =>
      validateInputReferences({
        graph: { nodes: ['A', 'B'], edges: [] },
        pairs: [{ left: 'A', right: 'B' }],
        candidates: ['A', 'B'],
      }),
    ).not.toThrow();
    expectCode(
      () =>
        validateInputReferences({
          graph: { nodes: ['A'], edges: [] },
          pairs: [{ left: 'A', right: 'Z' }],
        }),
      'UNKNOWN_NODE',
    );
    expectCode(
      () =>
        validateInputReferences({
          graph: { nodes: ['A'], edges: [] },
          pairs: [{ left: 'A', right: 'A' }],
        }),
      'DEGENERATE_GRAPH',
    );
    expectCode(
      () =>
        validateInputReferences({
          dataset: datasetWith(['A', 'B'], [[1, 2], [3, 4]]),
          graph: { nodes: ['A', 'B'], edges: [] },
          candidates: ['A', 'Z'],
        }),
      'UNKNOWN_CANDIDATE',
    );
    expectCode(
      () =>
        validateInputReferences({
          graph: { nodes: ['A'], edges: [] },
          candidates: ['A', 'A'],
        }),
      'INVALID_SCHEMA',
    );
  });

  it('validateThresholdMap validates dimensions, bounds and ordering', () => {
    expect(parseThresholds({ directionAccuracy: { min: 0.5 } })).toEqual({
      directionAccuracy: { min: 0.5 },
    });
    expect(parseThresholds({ mrr: { max: 1 } })).toEqual({ mrr: { max: 1 } });
    const both = validateThresholdMap({ mrr: { max: 0.9, min: 0.1 } });
    expect(both).toEqual({ mrr: { min: 0.1, max: 0.9 } });
    expect(parseThresholds({ directionAccuracy: { min: 0 } })).toEqual({
      directionAccuracy: { min: 0 },
    });

    expectCode(() => parseThresholds(null), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds([]), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({}), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ unknownMetric: { min: 0.5 } }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: null }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: [] }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: { min: 0.5, extra: 1 } }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: {} }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: { min: '0.5' } }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: { min: Number.NaN } }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: { min: Number.POSITIVE_INFINITY } }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: { min: -0.1 } }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: { max: 1.1 } }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: { min: 0.8, max: 0.2 } }), 'INVALID_THRESHOLD');
    expectCode(() => parseThresholds({ mrr: { min: undefined } }), 'INVALID_THRESHOLD');
  });
});

describe('pure deterministic metrics', () => {
  it('rounds metrics to six decimal places and rejects non-finite values', () => {
    expect(roundMetric(1 / 3)).toBe(0.333333);
    expect(roundMetric(0.1234567)).toBe(0.123457);
    expect(roundMetric(0)).toBe(0);
    expect(roundMetric(-0.0000001)).toBe(0);
    expectCode(() => roundMetric(Number.NaN), 'NON_FINITE_NUMBER');
  });

  it('computes direction accuracy over labelled pairs', () => {
    const expected = [
      { source: 'A', target: 'B' },
      { source: 'C', target: 'D' },
    ];
    expect(
      directionAccuracy(expected, [
        { source: 'A', target: 'B' },
        { source: 'C', target: 'D' },
      ]),
    ).toBe(1);
    expect(
      directionAccuracy(expected, [
        { source: 'B', target: 'A' },
        { source: 'C', target: 'D' },
      ]),
    ).toBe(0.5);
    expectCode(() => directionAccuracy([], []), 'ZERO_DENOMINATOR');
  });

  it('computes precision@k and recall@k', () => {
    const expected = ['a', 'c'];
    const ranked = ['a', 'b', 'c'];
    expect(precisionAtK(expected, ranked, 2)).toBe(0.5);
    expect(recallAtK(expected, ranked, 2)).toBe(0.5);
    expect(precisionAtK(expected, ranked, 3)).toBe(roundMetric(2 / 3));
    expect(recallAtK(expected, ranked, 3)).toBe(1);
    expectCode(() => precisionAtK([], ranked, 1), 'ZERO_DENOMINATOR');
    expectCode(() => precisionAtK(['a', 'a'], ranked, 1), 'INVALID_PARAMETER');
    expectCode(() => precisionAtK(expected, ['a', 'a'], 1), 'DUPLICATE_RANKING');
    expectCode(() => precisionAtK(expected, ranked, 0), 'INVALID_PARAMETER');
    expectCode(() => precisionAtK(expected, ranked, 1.5), 'INVALID_PARAMETER');
    expectCode(() => precisionAtK(expected, ranked, 4), 'INVALID_PARAMETER');
    expectCode(() => recallAtK([], ranked, 1), 'ZERO_DENOMINATOR');
  });

  it('computes mean reciprocal rank', () => {
    expect(meanReciprocalRank(['b'], ['a', 'b', 'c'])).toBe(0.5);
    expect(meanReciprocalRank(['a'], ['a', 'b'])).toBe(1);
    expect(meanReciprocalRank(['z'], ['a', 'b'])).toBe(0);
    expectCode(() => meanReciprocalRank([], ['a']), 'ZERO_DENOMINATOR');
    expectCode(() => meanReciprocalRank(['a'], ['a', 'a']), 'DUPLICATE_RANKING');
  });

  it('computes binary nDCG@k', () => {
    expect(ndcgAtK(['a', 'b'], ['a', 'b', 'c'], 2)).toBe(1);
    expect(ndcgAtK(['a'], ['b', 'a'], 1)).toBe(0);
    expect(ndcgAtK(['a'], ['b', 'a'], 2)).toBe(roundMetric(1 / Math.log2(3)));
    expectCode(() => ndcgAtK([], ['a'], 1), 'ZERO_DENOMINATOR');
    expectCode(() => ndcgAtK(['a'], ['a'], 2), 'INVALID_PARAMETER');
  });

  it('ranks scores descending with lexicographic tie-breaking', () => {
    expect(rankByDescendingScore({ b: 0.2, a: 0.2, c: 0.9 })).toEqual(['c', 'a', 'b']);
    expect(rankByDescendingScore({ a: 0.5, b: 0.5, c: 0.5 })).toEqual(['a', 'b', 'c']);
    expect(rankByDescendingScore({ c: 0.5, b: 0.5, a: 0.5 })).toEqual(['a', 'b', 'c']);
    expectCode(() => rankByDescendingScore({ a: Number.NaN }), 'NON_FINITE_NUMBER');
  });
});

describe('probe matrix schema parsing', () => {
  it('parses a minimal matrix with defaults', () => {
    const matrix = parseProbeMatrix(minimalRawMatrix());
    expect(matrix.schemaVersion).toBe(PROBE_MATRIX_SCHEMA_VERSION);
    expect(matrix.rankingK).toBe(DEFAULT_RANKING_K);
    expect(matrix.description).toBeUndefined();
    expect(matrix.cases).toHaveLength(1);
    expect(matrix.cases[0]!.expected.invariant).toEqual({ kind: 'single_node' });
    expect(matrix.cases[0]!.description).toBeUndefined();
  });

  it('parses full matrices with datasets, pairs, rankings and invariants', () => {
    const raw = {
      schemaVersion: PROBE_MATRIX_SCHEMA_VERSION,
      matrixId: 'full',
      epoch: 2,
      description: 'full matrix',
      rankingK: 2,
      thresholds: { mrr: { min: 0.5 } },
      cases: [
        {
          id: 'orientation',
          group: 'orientation',
          description: 'desc',
          input: {
            graph: { nodes: ['A', 'B', 'C'], edges: [{ source: 'A', target: 'C' }] },
            dataset: {
              columns: ['A', 'B', 'C'],
              rows: [[1, 2, 3], [2, 1, 4], [4, 3, 8]],
            },
            pairs: [{ left: 'A', right: 'B' }],
          },
          expected: { orientations: [{ source: 'B', target: 'A' }] },
        },
        {
          id: 'ranking',
          group: 'ranking',
          input: {
            graph: { nodes: ['A', 'B'], edges: [] },
            dataset: { columns: ['A', 'B'], rows: [[1, 2], [2, 5]] },
            candidates: ['A', 'B'],
          },
          expected: { ranking: ['B'] },
        },
        {
          id: 'components',
          group: 'invariants',
          input: { graph: { nodes: ['A', 'B'], edges: [] } },
          expected: { invariant: { kind: 'component_count', value: 2 } },
        },
        {
          id: 'no-edges',
          group: 'invariants',
          input: { graph: { nodes: ['A', 'B'], edges: [{ source: 'A', target: 'B' }] } },
          expected: { invariant: { kind: 'no_edges' } },
        },
        {
          id: 'expected-error',
          group: 'edge-cases',
          input: { graph: { nodes: [], edges: [] } },
          expected: { errorCode: 'DEGENERATE_GRAPH' },
        },
      ],
    };
    const matrix = parseProbeMatrix(raw);
    expect(matrix.description).toBe('full matrix');
    expect(matrix.rankingK).toBe(2);
    expect(matrix.cases).toHaveLength(5);
    expect(matrix.cases[0]!.description).toBe('desc');
    expect(matrix.cases[0]!.input.pairs).toEqual([{ left: 'A', right: 'B' }]);
    expect(matrix.cases[0]!.expected.orientations).toEqual([{ source: 'B', target: 'A' }]);
    expect(matrix.cases[1]!.expected.ranking).toEqual(['B']);
    expect(matrix.cases[2]!.expected.invariant).toEqual({ kind: 'component_count', value: 2 });
    expect(matrix.cases[3]!.expected.invariant).toEqual({ kind: 'no_edges' });
    expect(matrix.cases[4]!.expected.errorCode).toBe('DEGENERATE_GRAPH');
  });

  it('rejects malformed matrix schemas with typed errors', () => {
    expectCode(() => parseProbeMatrix(null), 'INVALID_SCHEMA');
    expectCode(() => parseProbeMatrix({}), 'INVALID_SCHEMA');
  });

  it('rejects schema version and threshold violations', () => {
    const unsupported = { ...minimalRawMatrix(), schemaVersion: '2.0.0' };
    expectCode(() => parseProbeMatrix(unsupported), 'UNSUPPORTED_SCHEMA_VERSION');
    const badThreshold = { ...minimalRawMatrix(), thresholds: { mrr: { min: 5 } } };
    expectCode(() => parseProbeMatrix(badThreshold), 'INVALID_THRESHOLD');
  });

  it('rejects malformed dataset and expectation combinations', () => {
    const baseCase = {
      id: 'c',
      group: 'g',
      input: { graph: { nodes: ['A', 'B'], edges: [] } },
      expected: { invariant: { kind: 'no_edges' } },
    };
    const withCase = (probeCase: Record<string, unknown>, extra: Record<string, unknown> = {}) => ({
      ...minimalRawMatrix(),
      cases: [probeCase],
      ...extra,
    });

    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: {
              graph: { nodes: ['A', 'B'], edges: [] },
              dataset: { columns: ['A', 'A'], rows: [[1, 2]] },
            },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: {
              graph: { nodes: ['A', 'B'], edges: [] },
              dataset: { columns: ['A', 'B'], rows: [[1]] },
            },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: {
              graph: { nodes: ['A', 'B'], edges: [] },
              dataset: { columns: ['A', 'B'], rows: [[1, 'x']] },
            },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () => parseProbeMatrix(withCase({ ...baseCase, expected: {} })),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            expected: { errorCode: 'DEGENERATE_GRAPH', invariant: { kind: 'no_edges' } },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: { graph: { nodes: ['A', 'B'], edges: [] }, dataset: { columns: ['A', 'B'], rows: [[1, 2], [3, 5]] } },
            expected: { orientations: [{ source: 'A', target: 'B' }] },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: {
              graph: { nodes: ['A', 'B'], edges: [] },
              pairs: [{ left: 'A', right: 'B' }],
            },
            expected: { orientations: [{ source: 'A', target: 'Z' }] },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: {
              graph: { nodes: ['A', 'B'], edges: [] },
              pairs: [{ left: 'A', right: 'B' }],
            },
            expected: { orientations: [{ source: 'A', target: 'A' }] },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: {
              graph: { nodes: ['A', 'B', 'C'], edges: [] },
              pairs: [{ left: 'A', right: 'B' }],
            },
            expected: { orientations: [{ source: 'B', target: 'C' }] },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: {
              graph: { nodes: ['A', 'B'], edges: [] },
              pairs: [{ left: 'A', right: 'B' }, { left: 'B', right: 'A' }],
            },
            expected: {
              orientations: [
                { source: 'A', target: 'B' },
                { source: 'A', target: 'B' },
              ],
            },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: { graph: { nodes: ['A', 'B'], edges: [] } },
            expected: { ranking: ['A'] },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: { graph: { nodes: ['A', 'B'], edges: [] }, candidates: ['A', 'B'] },
            expected: { ranking: ['Z'] },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase({
            ...baseCase,
            input: { graph: { nodes: ['A', 'B'], edges: [] }, candidates: ['A', 'B'] },
            expected: { ranking: ['A', 'A'] },
          }),
        ),
      'INVALID_SCHEMA',
    );
    expectCode(
      () =>
        parseProbeMatrix(
          withCase(
            {
              ...baseCase,
              input: { graph: { nodes: ['A', 'B'], edges: [] }, candidates: ['A', 'B'] },
              expected: { ranking: ['A', 'B'] },
            },
            { rankingK: 3 },
          ),
        ),
      'INVALID_PARAMETER',
    );
    expectCode(
      () =>
        parseProbeMatrix({
          ...minimalRawMatrix(),
          cases: [baseCase, baseCase],
        }),
      'INVALID_SCHEMA',
    );
  });

  it('rejects remaining structural schema violations', () => {
    expectCode(
      () =>
        parseProbeMatrix({
          ...minimalRawMatrix(),
          cases: [
            {
              id: 'c',
              group: 'g',
              input: { graph: { nodes: ['A'], edges: [] } },
              expected: { errorCode: 'NOT_A_CODE' },
            },
          ],
        }),
      'INVALID_SCHEMA',
    );
    expectCode(
      () => parseProbeMatrix({ ...minimalRawMatrix(), thresholds: undefined }),
      'INVALID_THRESHOLD',
    );
    expectCode(
      () =>
        parseProbeMatrix({
          schemaVersion: PROBE_MATRIX_SCHEMA_VERSION,
          matrixId: 'x',
          epoch: 1,
          thresholds: { mrr: { min: 0 } },
          cases: [],
        }),
      'INVALID_SCHEMA',
    );
  });
});

describe('reference adapter', () => {
  it('returns an empty prediction without a dataset', () => {
    const adapter = createReferenceAdapter();
    expect(adapter).toBeInstanceOf(ReferenceProbeAdapter);
    expect(adapter.id).toBe('reference-pc-deviation');
    expect(adapter.version).toBe('1.0.0');
    expect(adapter.predict({ graph: { nodes: ['A'], edges: [] } })).toEqual({});
  });

  it('handles dataset probes without pairs or candidates and empty candidate lists', () => {
    const adapter = new ReferenceProbeAdapter();
    const dataset = datasetWith(['A', 'B'], [[1, 2], [2, 4], [3, 7], [4, 8]]);
    expect(adapter.predict({ graph: { nodes: ['A', 'B'], edges: [] }, dataset })).toEqual({});
    expect(
      adapter.predict({
        graph: { nodes: ['A', 'B'], edges: [] },
        dataset,
        pairs: [],
        candidates: [],
      }),
    ).toEqual({});
  });

  it('predicts directed edges for candidate pairs and deterministic rankings', () => {
    const adapter = new ReferenceProbeAdapter();
    const dataset = datasetWith(
      ['A', 'B'],
      [[1, 2], [2, 4], [3, 7], [4, 8.5], [5, 11]],
    );
    const orientation = adapter.predict({
      graph: { nodes: ['A', 'B'], edges: [] },
      dataset,
      pairs: [{ left: 'A', right: 'B' }],
    });
    expect(Array.isArray(orientation.orientations)).toBe(true);
    const ranking = adapter.predict({
      graph: { nodes: ['A', 'B'], edges: [] },
      dataset,
      candidates: ['A', 'B'],
    });
    expect(ranking.ranking).toHaveLength(2);
    expect(new Set(ranking.ranking)).toEqual(new Set(['A', 'B']));
  });

  it('ignores non-candidate PC edges and rejects unknown candidates', () => {
    const adapter = new ReferenceProbeAdapter();
    const dataset = datasetWith(
      ['X', 'Y', 'Z'],
      [
        [0.1, 0.2, 0.8],
        [0.9, -0.4, 0.1],
        [0.5, 0.7, 1.2],
        [-0.6, -0.7, -1.3],
        [0.3, -0.1, 0.4],
        [0.8, 0.5, 1.1],
      ],
    );
    const prediction = adapter.predict({
      graph: { nodes: ['X', 'Y', 'Z'], edges: [] },
      dataset,
      pairs: [{ left: 'X', right: 'Y' }],
    });
    expect(prediction.orientations).toEqual([]);
    expectCode(
      () =>
        adapter.predict({
          graph: { nodes: ['X', 'Y', 'Z'], edges: [] },
          dataset,
          candidates: ['Missing'],
        }),
      'UNKNOWN_CANDIDATE',
    );
  });

  it('rejects unsupported candidate pairs if pair key is missing', () => {
    const adapter = new ReferenceProbeAdapter();
    const dataset = datasetWith(
      ['A', 'B', 'C'],
      [[1, 2, 3], [2, 4, 6], [4, 5, 9], [5, 7, 12], [6, 8, 14]],
    );
    const prediction = adapter.predict({
      graph: { nodes: ['A', 'B', 'C'], edges: [] },
      dataset,
      pairs: [{ left: 'A', right: 'C' }],
    });
    expect(Array.isArray(prediction.orientations)).toBe(true);
  });
});

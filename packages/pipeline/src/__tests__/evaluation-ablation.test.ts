/**
 * Unit tests for the baseline-vs-candidate ablation protocol.
 */
import { describe, it, expect } from 'vitest';
import {
  ABLATION_REPORT_SCHEMA_VERSION,
  EvaluationError,
  PROBE_MATRIX_SCHEMA_VERSION,
  runAblationProtocol,
  serializeAblationReport,
} from '../evaluation/index.js';
import type {
  AblationProtocolInput,
  CausalEvaluationAdapter,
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

const rankingMatrix: ProbeMatrix = {
  schemaVersion: PROBE_MATRIX_SCHEMA_VERSION,
  matrixId: 'ablation-matrix',
  epoch: 1,
  rankingK: 2,
  thresholds: { precisionAtK: { min: 0.9 } },
  cases: [
    {
      id: 'ranking-case',
      group: 'ranking',
      input: {
        graph: { nodes: ['a', 'b', 'c'], edges: [] },
        candidates: ['a', 'b', 'c'],
      },
      expected: { ranking: ['b', 'a'] },
    },
  ],
};

function makeAdapter(id: string, ranking: string[]): CausalEvaluationAdapter {
  return {
    id,
    version: '1.0.0',
    predict: () => ({ ranking }),
  };
}

const correctAdapter = makeAdapter('correct-adapter', ['b', 'a', 'c']);
const wrongAdapter = makeAdapter('wrong-adapter', ['c', 'a', 'b']);
const emptyAdapter = makeAdapter('empty-adapter', []);

function input(overrides: Partial<AblationProtocolInput> = {}): AblationProtocolInput {
  return {
    matrix: rankingMatrix,
    baseline: {
      name: 'baseline',
      adapter: correctAdapter,
      features: { featureA: false },
    },
    candidate: {
      name: 'candidate',
      adapter: correctAdapter,
      features: { featureA: true },
    },
    features: [{ name: 'featureA', wired: true }],
    revertCriteria: {},
    ...overrides,
  };
}

describe('ablation protocol validation', () => {
  it('rejects invalid revert criteria', () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, -0.1, 1.1]) {
      expectCode(
        () => runAblationProtocol(input({ revertCriteria: { maxRegression: bad } })),
        'INVALID_THRESHOLD',
      );
      expectCode(
        () => runAblationProtocol(input({ revertCriteria: { minImprovement: bad } })),
        'INVALID_THRESHOLD',
      );
    }
    expect(
      runAblationProtocol(
        input({ revertCriteria: { maxRegression: 0, minImprovement: 0 } }),
      ).decision,
    ).toBe('keep');
  });

  it('rejects malformed feature declarations and unwired flags', () => {
    expectCode(
      () =>
        runAblationProtocol(
          input({
            baseline: { name: '', adapter: correctAdapter, features: { featureA: false } },
          }),
        ),
      'INVALID_PARAMETER',
    );
    expectCode(
      () =>
        runAblationProtocol(
          input({
            candidate: { name: '', adapter: correctAdapter, features: { featureA: true } },
          }),
        ),
      'INVALID_PARAMETER',
    );
    expectCode(() => runAblationProtocol(input({ features: [] })), 'INVALID_PARAMETER');
    expectCode(
      () => runAblationProtocol(input({ features: [{ name: '', wired: true }] })),
      'INVALID_PARAMETER',
    );
    expectCode(
      () =>
        runAblationProtocol(
          input({
            features: [
              { name: 'featureA', wired: true },
              { name: 'featureA', wired: true },
            ],
          }),
        ),
      'INVALID_PARAMETER',
    );
    expectCode(
      () =>
        runAblationProtocol(
          input({ features: [{ name: 'featureA', wired: false }] }),
        ),
      'UNWIRED_FEATURE_FLAG',
    );
    expectCode(
      () =>
        runAblationProtocol(
          input({
            baseline: { name: 'baseline', adapter: correctAdapter, features: {} },
          }),
        ),
      'UNWIRED_FEATURE_FLAG',
    );
    expectCode(
      () =>
        runAblationProtocol(
          input({
            candidate: {
              name: 'candidate',
              adapter: correctAdapter,
              features: { featureA: true, extra: true },
            },
          }),
        ),
      'INVALID_PARAMETER',
    );
    expectCode(
      () =>
        runAblationProtocol(
          input({
            baseline: {
              name: 'baseline',
              adapter: correctAdapter,
              features: { featureA: 'yes' as unknown as boolean },
            },
          }),
        ),
      'UNWIRED_FEATURE_FLAG',
    );
    expectCode(
      () =>
        runAblationProtocol(
          input({
            baseline: { name: 'baseline', adapter: correctAdapter, features: { featureB: false } },
            candidate: { name: 'candidate', adapter: correctAdapter, features: { featureA: true } },
          }),
        ),
      'UNWIRED_FEATURE_FLAG',
    );
  });

  it('rejects arms with different metric availability', () => {
    expectCode(
      () =>
        runAblationProtocol(
          input({
            baseline: { name: 'baseline', adapter: correctAdapter, features: { featureA: false } },
            candidate: { name: 'candidate', adapter: emptyAdapter, features: { featureA: true } },
          }),
        ),
      'INVALID_PARAMETER',
    );
  });
});

describe('ablation decisions and reports', () => {
  it('keeps a candidate that matches the baseline', () => {
    const report = runAblationProtocol(input());
    expect(report.schemaVersion).toBe(ABLATION_REPORT_SCHEMA_VERSION);
    expect(report.decision).toBe('keep');
    expect(report.reasons).toEqual([]);
    expect(report.revertCriteria).toEqual({ requireCandidateAccepted: true });
    expect(report.features).toEqual([{ name: 'featureA', wired: true }]);
    expect(report.baseline.name).toBe('baseline');
    expect(report.candidate.name).toBe('candidate');
    expect(report.baseline.adapter).toEqual({ id: 'correct-adapter', version: '1.0.0' });
    expect(report.baseline.evidenceDigest).toHaveLength(64);
    expect(report.deltas).toEqual({
      precisionAtK: 0,
      recallAtK: 0,
      mrr: 0,
      ndcgAtK: 0,
    });
    expect(report.digest).toHaveLength(64);
    expect(runAblationProtocol(input()).digest).toBe(report.digest);
    expect(serializeAblationReport(report).endsWith('\n')).toBe(true);
  });

  it('reverts on metric regression and applies candidate acceptance', () => {
    const regression = runAblationProtocol(
      input({
        candidate: { name: 'candidate', adapter: wrongAdapter, features: { featureA: true } },
        revertCriteria: { requireCandidateAccepted: false, maxRegression: 0.4 },
      }),
    );
    expect(regression.decision).toBe('revert');
    expect(regression.reasons).toEqual([
      'regression:precisionAtK',
      'regression:recallAtK',
      'regression:mrr',
      'regression:ndcgAtK',
    ]);
    expect(regression.deltas['precisionAtK']).toBe(-0.5);
    expect(regression.candidate.accepted).toBe(false);
    expect(regression.revertCriteria).toEqual({
      maxRegression: 0.4,
      requireCandidateAccepted: false,
    });

    const rejected = runAblationProtocol(
      input({
        candidate: { name: 'candidate', adapter: wrongAdapter, features: { featureA: true } },
        revertCriteria: { maxRegression: 1 },
      }),
    );
    expect(rejected.decision).toBe('revert');
    expect(rejected.reasons).toEqual(['candidate_not_accepted']);
  });

  it('applies minImprovement criteria in both directions', () => {
    const noImprovement = runAblationProtocol(
      input({ revertCriteria: { minImprovement: 0.1 } }),
    );
    expect(noImprovement.decision).toBe('revert');
    expect(noImprovement.reasons).toEqual(['insufficient_improvement']);

    const improved = runAblationProtocol(
      input({
        baseline: { name: 'baseline', adapter: wrongAdapter, features: { featureA: false } },
        candidate: { name: 'candidate', adapter: correctAdapter, features: { featureA: true } },
        revertCriteria: { minImprovement: 0.1, maxRegression: 0.5 },
      }),
    );
    expect(improved.decision).toBe('keep');
    expect(improved.reasons).toEqual([]);
    expect(improved.deltas['precisionAtK']).toBe(0.5);
    expect(improved.baseline.accepted).toBe(false);
    expect(improved.candidate.accepted).toBe(true);
  });
});

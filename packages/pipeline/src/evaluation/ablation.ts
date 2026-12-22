/**
 * Ablation protocol for baseline-vs-candidate feature-flag comparisons.
 *
 * Un-wired feature flags are rejected (`UNWIRED_FEATURE_FLAG`) so an
 * unimplemented flag can never be reported as a measured contribution.
 * Candidate evidence must be recomputed through the same probe matrix, and
 * revert criteria are applied to the rounded metric deltas.
 *
 * @packageDocumentation
 */
import { digestOf, sortKeysDeep } from './canonical.js';
import { EvaluationError } from './errors.js';
import { evaluateProbeMatrix } from './engine.js';
import { roundMetric } from './metrics.js';
import { ABLATION_REPORT_SCHEMA_VERSION } from './schema.js';
import type {
  CausalEvaluationAdapter,
  EvaluationEvidence,
  MetricDimension,
  ProbeMatrix,
} from './types.js';
import { METRIC_DIMENSIONS } from './types.js';

/** Declared feature flag and whether it is actually wired into the code path. */
export interface FeatureFlagDeclaration {
  readonly name: string;
  readonly wired: boolean;
}

/** One arm of an ablation (baseline or candidate). */
export interface AblationArm {
  readonly name: string;
  readonly adapter: CausalEvaluationAdapter;
  readonly features: Readonly<Record<string, boolean>>;
}

/** Revert criteria applied to candidate-vs-baseline metric deltas. */
export interface AblationRevertCriteria {
  /** Maximum allowed absolute drop per metric (candidate - baseline >= -maxRegression). */
  readonly maxRegression?: number;
  /** Require at least one metric delta >= minImprovement. */
  readonly minImprovement?: number;
  /** Revert when the candidate evidence is not accepted (default true). */
  readonly requireCandidateAccepted?: boolean;
}

/** Input protocol configuration. */
export interface AblationProtocolInput {
  readonly matrix: ProbeMatrix;
  readonly baseline: AblationArm;
  readonly candidate: AblationArm;
  readonly features: readonly FeatureFlagDeclaration[];
  readonly revertCriteria: AblationRevertCriteria;
}

/** Per-arm report entry. */
export interface AblationArmReport {
  readonly name: string;
  readonly adapter: { readonly id: string; readonly version: string };
  readonly features: Readonly<Record<string, boolean>>;
  readonly accepted: boolean;
  readonly metrics: Readonly<Partial<Record<MetricDimension, number>>>;
  readonly evidenceDigest: string;
  readonly digest: string;
}

/** Deterministic ablation report. */
export interface AblationReport {
  readonly schemaVersion: string;
  readonly features: readonly FeatureFlagDeclaration[];
  readonly baseline: AblationArmReport;
  readonly candidate: AblationArmReport;
  readonly deltas: Readonly<Partial<Record<MetricDimension, number>>>;
  readonly revertCriteria: {
    readonly maxRegression?: number;
    readonly minImprovement?: number;
    readonly requireCandidateAccepted: boolean;
  };
  readonly decision: 'keep' | 'revert';
  readonly reasons: readonly string[];
  readonly digest: string;
}

function validateCriteria(criteria: AblationRevertCriteria): {
  readonly maxRegression?: number;
  readonly minImprovement?: number;
  readonly requireCandidateAccepted: boolean;
} {
  if (criteria.maxRegression !== undefined) {
    if (
      !Number.isFinite(criteria.maxRegression) ||
      criteria.maxRegression < 0 ||
      criteria.maxRegression > 1
    ) {
      throw new EvaluationError('INVALID_THRESHOLD', 'maxRegression must be a finite number within [0, 1]');
    }
  }
  if (criteria.minImprovement !== undefined) {
    if (
      !Number.isFinite(criteria.minImprovement) ||
      criteria.minImprovement < 0 ||
      criteria.minImprovement > 1
    ) {
      throw new EvaluationError('INVALID_THRESHOLD', 'minImprovement must be a finite number within [0, 1]');
    }
  }
  return {
    ...(criteria.maxRegression !== undefined ? { maxRegression: criteria.maxRegression } : {}),
    ...(criteria.minImprovement !== undefined ? { minImprovement: criteria.minImprovement } : {}),
    requireCandidateAccepted: criteria.requireCandidateAccepted ?? true,
  };
}

function validateFeatures(
  features: readonly FeatureFlagDeclaration[],
  baseline: AblationArm,
  candidate: AblationArm,
): void {
  if (baseline.name.length === 0 || candidate.name.length === 0) {
    throw new EvaluationError('INVALID_PARAMETER', 'Ablation arm names must be non-empty');
  }
  if (features.length === 0) {
    throw new EvaluationError('INVALID_PARAMETER', 'Ablation requires at least one declared feature flag');
  }
  const declaredNames = new Set<string>();
  for (const feature of features) {
    if (feature.name.length === 0) {
      throw new EvaluationError('INVALID_PARAMETER', 'Feature flag names must be non-empty');
    }
    if (declaredNames.has(feature.name)) {
      throw new EvaluationError('INVALID_PARAMETER', `Duplicate feature flag declaration: ${feature.name}`);
    }
    declaredNames.add(feature.name);
    if (!feature.wired) {
      throw new EvaluationError(
        'UNWIRED_FEATURE_FLAG',
        `Feature flag "${feature.name}" is not wired and cannot be reported as a measured contribution`,
      );
    }
  }

  for (const [armLabel, arm] of [
    ['baseline', baseline],
    ['candidate', candidate],
  ] as const) {
    for (const name of declaredNames) {
      if (typeof arm.features[name] !== 'boolean') {
        throw new EvaluationError(
          'UNWIRED_FEATURE_FLAG',
          `${armLabel} arm is missing boolean feature flag "${name}"`,
        );
      }
    }
    for (const name of Object.keys(arm.features)) {
      if (!declaredNames.has(name)) {
        throw new EvaluationError(
          'INVALID_PARAMETER',
          `${armLabel} arm contains undeclared feature flag "${name}"`,
        );
      }
    }
  }
}

function buildArmReport(
  arm: AblationArm,
  evidence: EvaluationEvidence,
): AblationArmReport {
  const unsigned = {
    name: arm.name,
    adapter: { id: arm.adapter.id, version: arm.adapter.version },
    features: { ...arm.features },
    accepted: evidence.accepted,
    metrics: { ...evidence.metrics },
    evidenceDigest: evidence.digest,
  };
  return { ...unsigned, digest: digestOf(unsigned) };
}

function metricsMatch(
  baseline: Readonly<Partial<Record<MetricDimension, number>>>,
  candidate: Readonly<Partial<Record<MetricDimension, number>>>,
): void {
  for (const dimension of METRIC_DIMENSIONS) {
    const baselineValue = baseline[dimension];
    const candidateValue = candidate[dimension];
    if ((baselineValue === undefined) !== (candidateValue === undefined)) {
      throw new EvaluationError(
        'INVALID_PARAMETER',
        `Metric availability differs between ablation arms for ${dimension}`,
      );
    }
  }
}

/**
 * Run a deterministic baseline-vs-candidate ablation over the supplied probe
 * matrix and apply revert criteria.
 */
export function runAblationProtocol(input: AblationProtocolInput): AblationReport {
  const criteria = validateCriteria(input.revertCriteria);
  validateFeatures(input.features, input.baseline, input.candidate);

  const baselineEvidence = evaluateProbeMatrix(input.matrix, input.baseline.adapter);
  const candidateEvidence = evaluateProbeMatrix(input.matrix, input.candidate.adapter);
  metricsMatch(baselineEvidence.metrics, candidateEvidence.metrics);

  const deltas: Partial<Record<MetricDimension, number>> = {};
  for (const dimension of METRIC_DIMENSIONS) {
    const baselineValue = baselineEvidence.metrics[dimension];
    const candidateValue = candidateEvidence.metrics[dimension];
    if (baselineValue !== undefined && candidateValue !== undefined) {
      deltas[dimension] = roundMetric(candidateValue - baselineValue);
    }
  }

  const reasons: string[] = [];
  if (criteria.requireCandidateAccepted && !candidateEvidence.accepted) {
    reasons.push('candidate_not_accepted');
  }
  if (criteria.maxRegression !== undefined) {
    for (const dimension of METRIC_DIMENSIONS) {
      const delta = deltas[dimension];
      if (delta !== undefined && delta < -criteria.maxRegression) {
        reasons.push(`regression:${dimension}`);
      }
    }
  }
  if (criteria.minImprovement !== undefined) {
    const hasImprovement = METRIC_DIMENSIONS.some(dimension => {
      const delta = deltas[dimension];
      return delta !== undefined && delta >= criteria.minImprovement!;
    });
    if (!hasImprovement) reasons.push('insufficient_improvement');
  }

  const decision: 'keep' | 'revert' = reasons.length === 0 ? 'keep' : 'revert';
  const reportBase = {
    schemaVersion: ABLATION_REPORT_SCHEMA_VERSION,
    features: input.features.map(feature => ({ name: feature.name, wired: feature.wired })),
    baseline: buildArmReport(input.baseline, baselineEvidence),
    candidate: buildArmReport(input.candidate, candidateEvidence),
    deltas,
    revertCriteria: criteria,
    decision,
    reasons,
  };
  return { ...reportBase, digest: digestOf(reportBase) };
}

/** Serialize an ablation report as canonical pretty JSON. */
export function serializeAblationReport(report: AblationReport): string {
  return `${JSON.stringify(sortKeysDeep(report), null, 2)}\n`;
}

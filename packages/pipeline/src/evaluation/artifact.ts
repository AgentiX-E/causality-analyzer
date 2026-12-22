/**
 * Verification helpers for replayable evidence artifacts.
 *
 * Verification rejects malformed artifacts, unsupported schema versions,
 * stale matrix epochs, matrix-digest mismatches and tampered evidence digests.
 *
 * @packageDocumentation
 */
import { digestOf, sanitizeForDigest } from './canonical.js';
import { EvaluationError } from './errors.js';
import { assertSupportedSchemaVersion, EVIDENCE_SCHEMA_VERSION } from './schema.js';
import type { EvaluationEvidence, ProbeMatrix } from './types.js';

function asRecord(value: unknown, label: string): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new EvaluationError('INVALID_SCHEMA', `${label} must be a JSON object`);
  }
  return value as Record<string, unknown>;
}

/**
 * Verify an evidence artifact against the current probe matrix.
 *
 * Accepts either a JSON string or a parsed object. Throws typed
 * {@link EvaluationError} on any schema, epoch or digest violation.
 */
export function verifyEvidenceArtifact(raw: unknown, matrix: ProbeMatrix): EvaluationEvidence {
  let candidate: unknown = raw;
  if (typeof raw === 'string') {
    try {
      candidate = JSON.parse(raw) as unknown;
    } catch (error) {
      throw new EvaluationError(
        'INVALID_SCHEMA',
        `Evidence artifact is not valid JSON: ${(error as Error).message}`,
      );
    }
  }
  const record = asRecord(candidate, 'Evidence artifact');

  const schemaVersion = record['schemaVersion'];
  if (typeof schemaVersion !== 'string') {
    throw new EvaluationError('INVALID_SCHEMA', 'Evidence artifact schemaVersion must be a string');
  }
  assertSupportedSchemaVersion(schemaVersion, EVIDENCE_SCHEMA_VERSION, 'evidence artifact');

  const matrixSection = asRecord(record['matrix'], 'Evidence artifact matrix section');
  const epoch = matrixSection['epoch'];
  if (typeof epoch !== 'number') {
    throw new EvaluationError('INVALID_SCHEMA', 'Evidence artifact matrix epoch must be a number');
  }
  if (epoch !== matrix.epoch) {
    throw new EvaluationError(
      'STALE_EPOCH',
      `Evidence artifact epoch ${epoch} does not match matrix epoch ${matrix.epoch}`,
    );
  }
  if (matrixSection['id'] !== matrix.matrixId) {
    throw new EvaluationError('DIGEST_MISMATCH', 'Evidence artifact matrix id does not match');
  }
  if (matrixSection['digest'] !== digestOf(sanitizeForDigest(matrix))) {
    throw new EvaluationError('DIGEST_MISMATCH', 'Evidence artifact matrix digest does not match matrix');
  }

  const artifactDigest = record['digest'];
  if (typeof artifactDigest !== 'string') {
    throw new EvaluationError('INVALID_SCHEMA', 'Evidence artifact digest must be a string');
  }
  const unsigned: Record<string, unknown> = { ...record };
  delete unsigned['digest'];
  if (digestOf(unsigned) !== artifactDigest) {
    throw new EvaluationError('DIGEST_MISMATCH', 'Evidence artifact digest does not match content');
  }
  return record as unknown as EvaluationEvidence;
}

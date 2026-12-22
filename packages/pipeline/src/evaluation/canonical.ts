/**
 * Canonical JSON serialization and SHA-256 digests.
 *
 * Evidence artifacts must be byte-identical across runs. Object keys are
 * sorted recursively, `undefined` properties are omitted, and every hash uses
 * SHA-256 over the canonical UTF-8 encoding.
 *
 * @packageDocumentation
 */
import { createHash } from 'node:crypto';
import { EvaluationError } from './errors.js';

/**
 * Produce a deterministic compact JSON string.
 *
 * Object keys are sorted ascending by UTF-16 code unit; array order is
 * preserved. Non-finite numbers fail closed with `NON_FINITE_NUMBER`.
 */
export function canonicalJson(value: unknown): string {
  return encodeCanonicalValue(value);
}

function encodeCanonicalValue(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'string') return JSON.stringify(value);
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new EvaluationError('NON_FINITE_NUMBER', `Cannot canonicalize non-finite number: ${String(value)}`);
    }
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map(item => encodeCanonicalValue(item)).join(',')}]`;
  }
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const keys = Object.keys(record)
      .filter(key => record[key] !== undefined)
      .sort();
    const entries = keys.map(key => `${JSON.stringify(key)}:${encodeCanonicalValue(record[key])}`);
    return `{${entries.join(',')}}`;
  }
  throw new EvaluationError(
    'INVALID_SCHEMA',
    `Unsupported value in canonical JSON: ${typeof value}`,
  );
}

/**
 * Recursively copy a JSON-like value with object keys sorted ascending.
 * Arrays keep their order; `undefined` properties are omitted.
 */
export function sortKeysDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(item => sortKeysDeep(item));
  if (value !== null && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const sorted: Record<string, unknown> = {};
    for (const key of Object.keys(record).sort()) {
      const entry = record[key];
      if (entry !== undefined) sorted[key] = sortKeysDeep(entry);
    }
    return sorted;
  }
  return value;
}


/**
 * Replace non-finite numbers with their string representation for digests of
 * programmatic inputs that may contain NaN/±Infinity. Used only for input
 * digesting; evidence values themselves still reject non-finite numbers.
 */
export function sanitizeForDigest(value: unknown): unknown {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : String(value);
  }
  if (Array.isArray(value)) return value.map(item => sanitizeForDigest(item));
  if (value !== null && typeof value === 'object') {
    const result: Record<string, unknown> = {};
    for (const [key, entry] of Object.entries(value)) {
      result[key] = sanitizeForDigest(entry);
    }
    return result;
  }
  return value;
}

/** Lowercase hexadecimal SHA-256 digest of a UTF-8 string. */
export function sha256Hex(input: string): string {
  return createHash('sha256').update(input, 'utf8').digest('hex');
}

/** SHA-256 digest of the canonical JSON encoding of `value`. */
export function digestOf(value: unknown): string {
  return sha256Hex(canonicalJson(value));
}

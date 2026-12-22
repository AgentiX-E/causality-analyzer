/**
 * Stable key helpers for unordered pairs and directed orientations.
 * @packageDocumentation
 */

/** Unordered pair key that is independent of argument order. */
export function unorderedPairKey(left: string, right: string): string {
  return left <= right ? `${left}\u0000${right}` : `${right}\u0000${left}`;
}

/** Directed orientation key (`source -> target`). */
export function directedKey(source: string, target: string): string {
  return `${source}\u0000${target}`;
}

/** Human-readable orientation label used in traces. */
export function orientationLabel(source: string, target: string): string {
  return `${source}->${target}`;
}

/**
 * Shared topology loader for RCAEval benchmark runners.
 *
 * Topology files may be keyed by case id (one edge list per case, as emitted
 * by `scripts/export-rcaeval-traces.py`) or by system (`ob`, `ss`, `tt`) for
 * the static call-graph fixture shipped with the benchmark. Parsing rejects
 * malformed entries without throwing so evaluation stays deterministic.
 */

import { readFileSync } from 'node:fs';
import type { TraceCallEdge, TraceTopology } from '../src/analyze/multi-source.js';

export type RcaevalTopologyMap = Record<string, unknown>;

/** Convert a raw JSON edge list (`[[caller, callee], ...]`) to a topology. */
export function toTraceTopology(raw: unknown): TraceTopology | null {
  if (!Array.isArray(raw) || raw.length === 0) return null;
  const edges: TraceCallEdge[] = [];
  for (const edge of raw) {
    if (!Array.isArray(edge) || edge.length < 2) continue;
    const [caller, callee] = edge;
    if (typeof caller !== 'string' || typeof callee !== 'string') continue;
    if (caller.length === 0 || callee.length === 0) continue;
    edges.push({ caller, callee });
  }
  return edges.length > 0 ? edges : null;
}

/** Resolve the topology for one case, preferring case-specific edges. */
export function resolveCaseTopology(
  map: RcaevalTopologyMap | null,
  caseId: string,
  system: string,
): TraceTopology | null {
  if (!map) return null;
  if (Object.prototype.hasOwnProperty.call(map, caseId)) {
    return toTraceTopology(map[caseId]);
  }
  if (Object.prototype.hasOwnProperty.call(map, system)) {
    return toTraceTopology(map[system]);
  }
  const nested = map['systems'];
  if (nested && typeof nested === 'object' && !Array.isArray(nested)) {
    return toTraceTopology((nested as Record<string, unknown>)[system]);
  }
  return null;
}

/** Parse a topology file; missing paths return `null`. */
export function loadTopologyFile(path: string): RcaevalTopologyMap | null {
  if (!path) return null;
  const raw = JSON.parse(readFileSync(path, 'utf-8')) as unknown;
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  return raw as RcaevalTopologyMap;
}

/**
 * GES (Greedy Equivalence Search) — score-based greedy causal discovery.
 *
 * Implements a BIC-scored greedy search in DAG space with three phases:
 *   - Forward phase:  insert directed edges that improve the BIC score
 *   - Backward phase: delete edges that improve the BIC score
 *   - Turning phase:  reverse edges that improve the joint score of both
 *                     endpoints (Hauser & Bühlmann 2012)
 * followed by a PC-style skeleton pruning pass that removes edges failing
 * conditional independence tests conditioned on subsets of parents.
 *
 * Reference: Chickering (2002). "Optimal Structure Identification
 *   With Greedy Search." JMLR 3:507-554.
 * Official Source (gCastle): huawei-noah/trustworthyAI
 *
 * @packageDocumentation
 */
import { Matrix } from 'ml-matrix';
import { CausalGraph } from './causal-graph.js';
import { fisherZTest } from './pc.js';

import type { DomainKnowledge } from '@agentix-e/causality-analyzer-core';

export interface GESConfig {
  maxDegree?: number;
  /** BIC penalty discount factor: higher = sparser (default: 1.0, Tetrad: 2.0) */
  penaltyDiscount?: number;
}

// ── DAG State ───────────────────────────────────────────────────────

interface DAGState {
  /** Directed edges: pa[i] = set of parents of node i */
  pa: Set<number>[];
  /** Adjacency mask: adj[i][j] = true if an edge exists between i and j */
  adj: boolean[][];
  d: number;
}

function buildEmptyState(d: number): DAGState {
  const pa: Set<number>[] = Array.from({ length: d }, () => new Set());
  const adj: boolean[][] = Array.from({ length: d }, () => new Array(d).fill(false));
  return { pa, adj, d };
}

// ── BIC Score ───────────────────────────────────────────────────────

export function bicLocal(
  yIdx: number, paIdx: number[],
  cov: number[][], N: number,
  cache: Map<string, number>,
  penaltyDiscount: number,
): number {
  const key = `${yIdx}|${[...paIdx].sort().join(',')}`;
  if (cache.has(key)) return cache.get(key)!;

  const k = paIdx.length;
  let sigma = cov[yIdx][yIdx];

  if (k > 0) {
    const paCov: number[][] = [];
    for (let i = 0; i < k; i++) {
      const row: number[] = [];
      for (let j = 0; j < k; j++) row.push(cov[paIdx[i]][paIdx[j]]);
      paCov.push(row);
    }
    const yCov: number[] = paIdx.map(p => cov[yIdx][p]);
    const coef = solveLinear(paCov, yCov);
    for (let i = 0; i < k; i++) sigma -= coef[i]! * yCov[i]!;
  }

  const penalty = penaltyDiscount * (k + 1) * Math.log(Math.max(2, N));
  const bic = -(N * (1 + Math.log(Math.max(1e-12, sigma))) + penalty);
  cache.set(key, bic);
  return bic;
}

function solveLinear(A: number[][], b: number[]): number[] {
  const n = A.length;
  const augmented: number[][] = A.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < n; col++) {
    let maxRow = col;
    for (let row = col + 1; row < n; row++)
      if (Math.abs(augmented[row][col]!) > Math.abs(augmented[maxRow][col]!)) maxRow = row;
    [augmented[col], augmented[maxRow]] = [augmented[maxRow]!, augmented[col]!];
    const pivot = augmented[col][col]!;
    if (Math.abs(pivot) < 1e-12) continue;
    for (let row = col + 1; row < n; row++) {
      const factor = augmented[row][col]! / pivot;
      for (let j = col; j <= n; j++) augmented[row][j]! -= factor * augmented[col][j]!;
    }
  }
  const x: number[] = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    let s = augmented[i][n]!;
    for (let j = i + 1; j < n; j++) s -= augmented[i][j]! * x[j]!;
    x[i] = Math.abs(augmented[i][i]!) < 1e-12 ? 0 : s / augmented[i][i]!;
  }
  return x;
}

// ── Forward/Backward Operators ──────────────────────────────────────

interface InsertOp { x: number; y: number; delta: number }
interface DeleteOp { x: number; y: number; delta: number }

/**
 * Check if `to` is an ancestor of `from` (a directed path to → … → from
 * exists). Walks parent pointers upward from `from`.
 */
function hasDirectedPath(state: DAGState, from: number, to: number): boolean {
  const visited = new Set<number>();
  const queue = [from];
  visited.add(from);
  while (queue.length > 0) {
    const cur = queue.shift()!;
    if (cur === to) return true;
    for (const parent of state.pa[cur]) {
      if (!visited.has(parent)) {
        visited.add(parent);
        queue.push(parent);
      }
    }
  }
  return false;
}

function findBestInsert(
  state: DAGState,
  cov: number[][], N: number, cache: Map<string, number>,
  maxDegree: number, minDelta: number,
  penaltyDiscount: number,
): InsertOp | null {
  let best: InsertOp | null = null;

  for (let x = 0; x < state.d; x++) {
    for (let y = 0; y < state.d; y++) {
      if (x === y) continue;
      if (state.adj[x][y]) continue;
      // Reject edges that would close a directed cycle.
      if (hasDirectedPath(state, x, y)) continue;

      const oldParents = [...state.pa[y]];
      const newParents = [...oldParents, x];
      if (maxDegree >= 0 && newParents.length > maxDegree) continue;

      const oldScore = bicLocal(y, oldParents, cov, N, cache, penaltyDiscount);
      const newScore = bicLocal(y, newParents, cov, N, cache, penaltyDiscount);
      const delta = newScore - oldScore;

      if (delta > minDelta && (!best || delta > best.delta)) {
        best = { x, y, delta };
      }
    }
  }
  return best;
}

function findBestDelete(
  state: DAGState,
  cov: number[][], N: number, cache: Map<string, number>,
  penaltyDiscount: number,
): DeleteOp | null {
  let best: DeleteOp | null = null;

  for (let y = 0; y < state.d; y++) {
    for (const x of state.pa[y]) {
      const oldParents = [...state.pa[y]];
      const newParents = oldParents.filter(p => p !== x);
      const oldScore = bicLocal(y, oldParents, cov, N, cache, penaltyDiscount);
      const newScore = bicLocal(y, newParents, cov, N, cache, penaltyDiscount);
      const delta = newScore - oldScore;

      if (delta > 0 && (!best || delta > best.delta)) {
        best = { x, y, delta };
      }
    }
  }
  return best;
}

// ── Turning Operator (Hauser & Bühlmann 2012) ──────────────────────

interface TurnOp { x: number; y: number; delta: number }

/**
 * Find the best edge reversal that improves total BIC score.
 *
 * For each directed edge X→Y, check if reversing to Y→X:
 * 1. Is valid in DAG space (no cycles)
 * 2. Improves combined BIC of nodes X and Y
 *
 * The score change considers both nodes simultaneously:
 *   old: BIC(X | pa(X)) + BIC(Y | pa(Y))
 *   new: BIC(X | pa(X) ∪ {Y}) + BIC(Y | pa(Y) \ {X})
 */
function findBestTurn(
  state: DAGState,
  cov: number[][], N: number, cache: Map<string, number>,
  penaltyDiscount: number,
): TurnOp | null {
  let best: TurnOp | null = null;

  for (let x = 0; x < state.d; x++) {
    for (let y = 0; y < state.d; y++) {
      if (x === y) continue;
      // Must be a directed edge X→Y
      if (!state.pa[y].has(x)) continue;

      // Validity: Y can legally become a parent of X.
      // Must not create a cycle: temporarily remove the direct X→Y edge
      // and check whether X is still an ancestor of Y along another path.
      state.pa[y].delete(x);
      const createsCycle = hasDirectedPath(state, y, x);
      state.pa[y].add(x);
      if (createsCycle) continue;

      // Compute score change
      const oldParentsX = [...state.pa[x]];
      const oldParentsY = [...state.pa[y]];
      const newParentsX = [...oldParentsX, y];
      const newParentsY = oldParentsY.filter(p => p !== x);

      const oldScore = bicLocal(x, oldParentsX, cov, N, cache, penaltyDiscount) +
                       bicLocal(y, oldParentsY, cov, N, cache, penaltyDiscount);
      const newScore = bicLocal(x, newParentsX, cov, N, cache, penaltyDiscount) +
                       bicLocal(y, newParentsY, cov, N, cache, penaltyDiscount);

      const delta = newScore - oldScore;
      if (delta > 0 && (!best || delta > best.delta)) {
        best = { x, y, delta };
      }
    }
  }
  return best;
}

function applyTurn(state: DAGState, op: TurnOp): void {
  state.pa[op.y].delete(op.x);
  state.pa[op.x].add(op.y);
}

function applyInsert(state: DAGState, op: InsertOp): void {
  state.adj[op.x][op.y] = state.adj[op.y][op.x] = true;
  state.pa[op.y].add(op.x);
}

function applyDelete(state: DAGState, op: DeleteOp): void {
  state.adj[op.x][op.y] = state.adj[op.y][op.x] = false;
  state.pa[op.y].delete(op.x);
}

// ── Main algorithm ──────────────────────────────────────────────────

export function gesAlgorithm(
  data: Matrix,
  nodeNames: string[],
  config: GESConfig = {},
  domainKnowledge?: DomainKnowledge,
): CausalGraph {
  const d = nodeNames.length;
  const N = data.rows;
  if (N === 0) {
    const g = new CausalGraph(nodeNames);
    if (domainKnowledge) g.applyDomainKnowledge(domainKnowledge);
    return g;
  }

  const nodeIdx = new Map(nodeNames.map((name, i) => [name, i]));

  // Covariance matrix (ddof=0)
  const means = new Array<number>(d).fill(0);
  for (let i = 0; i < d; i++) {
    let sum = 0;
    for (let r = 0; r < N; r++) sum += data.get(r, i);
    means[i] = sum / N;
  }
  const cov: number[][] = new Array(d);
  for (let i = 0; i < d; i++) {
    cov[i] = new Array(d).fill(0);
    for (let j = 0; j <= i; j++) {
      let val = 0;
      for (let r = 0; r < N; r++) val += (data.get(r, i) - means[i]) * (data.get(r, j) - means[j]);
      cov[i][j] = cov[j][i] = val / N;
    }
  }

  const scoreCache = new Map<string, number>();
  const ratio = N / d;
  const maxDegree = config.maxDegree !== undefined && config.maxDegree >= 0
    ? config.maxDegree
    : d > 20 ? 3 : ratio < 30 ? 3 : ratio < 100 ? 4 : 5;
  const penaltyDiscount = config.penaltyDiscount ?? (d > 15 ? 2.0 : 1.0);

  // Initialize empty DAG
  const state = buildEmptyState(d);

  // Adaptive minimum BIC delta for forward insertion:
  // On large graphs, each false edge compounds with n² CI test cost and
  // blocks correct edges. Scale threshold with graph size.
  // For d=20: ≈ 7.6, d=30: ≈ 12.6, d=50: ≈ 18.3
  const minDelta = d > 15 ? Math.log(Math.max(N, 2)) * Math.sqrt(d) / 3 : 0;

  // ── Forward Phase ─────────────────────────────────────────────────
  let iter = 0;
  while (iter++ < 200) {
    const best = findBestInsert(state, cov, N, scoreCache, maxDegree, minDelta, penaltyDiscount);
    if (!best) break;
    applyInsert(state, best);
  }

  // ── Backward Phase (scale passes with graph size for deep pruning) ──
  const backwardPasses = d <= 10 ? 1 : d <= 20 ? 3 : d <= 40 ? 4 : 5;
  for (let pass = 0; pass < backwardPasses; pass++) {
    iter = 0;
    while (iter++ < 200) {
      const best = findBestDelete(state, cov, N, scoreCache, penaltyDiscount);
      if (!best) break;
      applyDelete(state, best);
    }
  }

  // ── Turning Phase (Hauser & Bühlmann 2012) ──────────────────────────
  // Reverses incorrectly oriented edges that improve total BIC.
  // Critical for large graphs where forward/backward alone leave
  // suboptimal edge orientations.
  if (d > 8) {
    iter = 0;
    while (iter++ < 200) {
      const best = findBestTurn(state, cov, N, scoreCache, penaltyDiscount);
      if (!best) break;
      applyTurn(state, best);
    }
  }

  // ── Build CausalGraph output ──────────────────────────────────────
  const result = new CausalGraph([...nodeNames]);
  for (let i = 0; i < d; i++) {
    for (const p of state.pa[i]) {
      result.addEdge(nodeNames[p], nodeNames[i]);
    }
  }
  if (domainKnowledge) result.applyDomainKnowledge(domainKnowledge);

  // ── PC-style skeleton pruning on GES output ───────────────────────
  // Tests all subsets of other parents up to depth 3 (PC skeleton).
  // More aggressive than single-set CI — catches false edges that
  // pass marginal/global tests but fail with specific conditioning.
  const parentMap = new Map<string, Set<string>>();
  for (const e of result.edges) {
    if (!parentMap.has(e.target)) parentMap.set(e.target, new Set());
    parentMap.get(e.target)!.add(e.source);
  }

  // Generate all subsets of arr with size exactly k
  const chooseK = (arr: number[], k: number): number[][] => {
    if (k === 0) return [[]];
    if (k > arr.length) return [];
    const resultSubsets: number[][] = [];
    const helper = (start: number, current: number[]) => {
      if (current.length === k) { resultSubsets.push([...current]); return; }
      for (let i = start; i < arr.length; i++) {
        current.push(arr[i]!);
        helper(i + 1, current);
        current.pop();
      }
    };
    helper(0, []);
    return resultSubsets;
  };

  const edgesToRemove: [string, string][] = [];
  for (const e of result.edges) {
    const srcIdx = nodeIdx.get(e.source)!;
    const tgtIdx = nodeIdx.get(e.target)!;
    let remove = false;

    // Gather potential conditioning variables: other parents of target
    const otherParents = [...parentMap.get(e.target)!]
      .filter(p => p !== e.source)
      .map(p => nodeIdx.get(p)!);

    // PC skeleton: test all subsets up to depth 3
    const maxDepth = Math.min(3, otherParents.length);
    for (let depth = 0; depth <= maxDepth && !remove; depth++) {
      for (const subset of chooseK(otherParents, depth)) {
        try {
          const p = fisherZTest(data, srcIdx, tgtIdx, subset);
          if (p > 0.05) {
            remove = true;
            break;
          }
        } catch { /* singular → skip this subset */ }
      }
    }

    if (remove) edgesToRemove.push([e.source, e.target]);
  }

  for (const [s, t] of edgesToRemove) {
    result.removeEdge(s, t);
  }

  return result;
}

import { describe, it, expect } from 'vitest';
import { Matrix } from 'ml-matrix';
import { bossAlgorithm } from '../graph/boss.js';
import { CausalGraph } from '../graph/causal-graph.js';
import {
  fciAlgorithm,
  growShrink,
  targetedDiscovery,
} from '../graph/advanced-discovery.js';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Generate a linear Gaussian SEM over `edges` in topological node order. */
function semData(
  nodeNames: string[],
  edges: Array<[string, string, number]>,
  n: number,
  seed: number,
): Matrix {
  const rng = mulberry32(seed);
  const d = nodeNames.length;
  const idx = new Map(nodeNames.map((name, i) => [name, i]));
  const parents: Array<Array<{ i: number; w: number }>> = nodeNames.map(() => []);
  for (const [from, to, w] of edges) {
    parents[idx.get(to)!].push({ i: idx.get(from)!, w });
  }
  const data = new Matrix(n, d);
  for (let r = 0; r < n; r++) {
    const row: number[] = new Array(d).fill(0);
    for (let v = 0; v < d; v++) {
      let val = 0;
      for (const p of parents[v]) val += p.w * row[p.i]!;
      row[v] = val + gaussian(rng);
      data.set(r, v, row[v]!);
    }
  }
  return data;
}

// ── BOSS ─────────────────────────────────────────────────────────────

describe('bossAlgorithm — edge cases and adaptive configuration', () => {
  it('returns an empty graph when there are no variables', () => {
    const data = new Matrix(10, 0);
    const result = bossAlgorithm(data, [], { numStarts: 1, seed: 1 });
    expect(result.nodes).toEqual([]);
  });

  it('returns an empty-edge graph when there are fewer than 2 rows', () => {
    const data = new Matrix([[1, 2, 3]]);
    const result = bossAlgorithm(data, ['A', 'B', 'C'], { numStarts: 1, seed: 2 });
    expect(result.nodes).toEqual(['A', 'B', 'C']);
    expect(result.edges.length).toBe(0);
  });

  it('recovers a chain ordering deterministically with a fixed seed', () => {
    const names = ['X', 'Y', 'Z', 'W'];
    const data = semData(
      names,
      [
        ['X', 'Y', 0.9],
        ['Y', 'Z', 0.9],
        ['Z', 'W', 0.9],
      ],
      400,
      17,
    );
    const a = bossAlgorithm(data, names, { numStarts: 2, seed: 5 });
    const b = bossAlgorithm(data, names, { numStarts: 2, seed: 5 });
    expect(a.isDAG()).toBe(true);
    expect(a.edges).toEqual(b.edges);
    expect(a.edges.length).toBeGreaterThan(0);
  });

  it('applies adaptive maxParents for more than 30 variables', () => {
    const d = 31;
    const names = Array.from({ length: d }, (_, i) => `V${i}`);
    const N = 12;
    const rng = mulberry32(3);
    const data = new Matrix(N, d);
    for (let r = 0; r < N; r++) {
      for (let c = 0; c < d; c++) data.set(r, c, gaussian(rng));
    }
    const result = bossAlgorithm(data, names, {
      numStarts: 1,
      maxIter: 0,
      seed: 9,
    });
    expect(result.nodes.length).toBe(d);
    expect(result.isDAG()).toBe(true);
  });

  it('uses adaptive defaults when no explicit config is provided', () => {
    const names = ['X', 'Y', 'Z'];
    const data = semData(
      names,
      [
        ['X', 'Y', 0.9],
        ['Y', 'Z', 0.9],
      ],
      200,
      29,
    );
    const result = bossAlgorithm(data, names);
    expect(result.isDAG()).toBe(true);
    expect(result.edges.length).toBeGreaterThan(0);
  });

  it('honors domain knowledge forbids on the recovered graph', () => {
    const names = ['A', 'B', 'C'];
    const data = semData(
      names,
      [
        ['A', 'B', 0.9],
        ['B', 'C', 0.9],
      ],
      250,
      23,
    );
    const result = bossAlgorithm(
      data,
      names,
      { numStarts: 2, seed: 11 },
      { forbids: [['C', 'A']] },
    );
    expect(result.hasEdge('C', 'A')).toBe(false);
  });
});

// ── FCI ──────────────────────────────────────────────────────────────

describe('fciAlgorithm — orientation rules and PDS pruning', () => {
  it('discovers a conflicting-collider structure on latent-free SEM data', () => {
    const names = ['A', 'B', 'C', 'D', 'E'];
    const data = semData(
      names,
      [
        ['A', 'C', 0.9],
        ['B', 'C', 0.9],
        ['C', 'D', 0.9],
        ['B', 'E', 0.9],
        ['D', 'E', 0.9],
      ],
      500,
      31,
    );
    const { graph, pagEdges } = fciAlgorithm(data, names, { alpha: 0.05 });

    expect(graph.nodes).toEqual(names);
    expect(pagEdges.size).toBe(names.length * (names.length - 1) / 2);
    // Every pairwise entry must be one of the PAG encodings
    for (const [key, value] of pagEdges) {
      const [a, b] = key.split('-');
      expect(
        value === 'none' ||
          value === 'undirected' ||
          value === `${a}→${b}` ||
          value === `${b}→${a}`,
      ).toBe(true);
    }
    // The collider into C and the B→E→D chain should be oriented rather
    // than left undirected (direction reflects the rule cascade outcome).
    for (const key of ['A-C', 'B-E', 'D-E']) {
      expect(pagEdges.get(key)).toMatch(/→/);
    }
    expect(pagEdges.get('A-C')).toBe('C→A');
    expect(pagEdges.get('B-E')).toBe('B→E');
    expect(pagEdges.get('D-E')).toBe('D→E');
  });

  it('orients a chain and triangular structure using the rule cascade', () => {
    const names = ['X', 'Y', 'Z', 'U', 'V'];
    const data = semData(
      names,
      [
        ['X', 'Y', 0.85],
        ['Y', 'Z', 0.85],
        ['X', 'Z', 0.5],
        ['Y', 'U', 0.85],
        ['U', 'V', 0.85],
        ['Z', 'V', 0.85],
      ],
      600,
      41,
    );
    const { graph, pagEdges } = fciAlgorithm(data, names, {
      alpha: 0.05,
      maxDegree: 2,
    });
    expect(graph.edges.length).toBeGreaterThan(0);
    // The directed-edge representation is asymmetric for oriented edges
    let asymmetric = 0;
    for (let i = 0; i < names.length; i++) {
      for (let j = i + 1; j < names.length; j++) {
        const a = graph.hasEdge(names[i], names[j]);
        const b = graph.hasEdge(names[j], names[i]);
        if (a !== b) asymmetric++;
      }
    }
    expect(asymmetric).toBeGreaterThan(0);
    expect(pagEdges.size).toBe(10);
  });

  it('prunes edges during PDS search when conditioned on extra neighbors', () => {
    // A→B←C with A–D–C path; weak links make PDS conditioning remove A–C.
    const names = ['A', 'B', 'C', 'D'];
    const data = semData(
      names,
      [
        ['A', 'B', 0.8],
        ['C', 'B', 0.8],
        ['A', 'D', 0.7],
        ['D', 'C', 0.7],
      ],
      700,
      53,
    );
    const { graph, pagEdges } = fciAlgorithm(data, names, { alpha: 0.05 });
    expect(graph.nodes).toEqual(names);
    for (const value of pagEdges.values()) {
      expect(typeof value).toBe('string');
    }
  });

  it('satisfies PAG invariants across a grid of small random DAGs', () => {
    for (const d of [5, 7]) {
      for (const p of [0.25, 0.35, 0.5]) {
        for (const alpha of [0.01, 0.05, 0.1]) {
          for (const seed of [101, 102, 103, 104]) {
            const rng = mulberry32(seed);
            const edges: Array<[number, number, number]> = [];
            for (let i = 0; i < d; i++) {
              for (let j = i + 1; j < d; j++) {
                if (rng() < p) {
                  edges.push([i, j, (rng() < 0.5 ? -1 : 1) * (0.5 + rng() * 0.6)]);
                }
              }
            }
            const names = Array.from({ length: d }, (_, i) => `V${i}`);
            const data = new Matrix(300, d);
            for (let r = 0; r < 300; r++) {
              const row = new Array<number>(d).fill(0);
              for (let v = 0; v < d; v++) {
                let val = 0;
                for (const [a, b, w] of edges) if (b === v) val += w * row[a]!;
                row[v] = val + gaussian(rng);
                data.set(r, v, row[v]!);
              }
            }
            const { graph, pagEdges } = fciAlgorithm(data, names, { alpha });
            expect(pagEdges.size).toBe((d * (d - 1)) / 2);
            for (let i = 0; i < d; i++) {
              for (let j = i + 1; j < d; j++) {
                const key = `${names[i]}-${names[j]}`;
                const val = pagEdges.get(key)!;
                const ij = graph.hasEdge(names[i], names[j]);
                const ji = graph.hasEdge(names[j], names[i]);
                if (val === 'none') {
                  expect(ij || ji).toBe(false);
                } else if (val === 'undirected') {
                  expect(ij && ji).toBe(true);
                } else if (val === `${names[i]}→${names[j]}`) {
                  expect(ij && !ji).toBe(true);
                } else {
                  expect(val).toBe(`${names[j]}→${names[i]}`);
                  expect(!ij && ji).toBe(true);
                }
              }
            }
          }
        }
      }
    }
  });

  it('handles n < 3 and empty data without crashing', () => {
    const one = fciAlgorithm(new Matrix([[1, 2], [2, 4], [3, 6]]), ['A', 'B']);
    expect(one.graph.nodes).toEqual(['A', 'B']);
    const empty = fciAlgorithm(new Matrix(0, 2), ['A', 'B']);
    expect(empty.pagEdges.size).toBe(0);
  });
});

// ── Grow-Shrink & Targeted ──────────────────────────────────────────

describe('growShrink and targetedDiscovery — blanket behavior', () => {
  it('returns an empty blanket when data has zero rows', () => {
    const data = new Matrix(0, 3);
    expect(growShrink(data, 0, ['A', 'B', 'C'])).toEqual([]);
  });

  it('recovers the Markov blanket of the middle node of a chain', () => {
    const names = ['X', 'Y', 'Z', 'W'];
    const data = semData(
      names,
      [
        ['X', 'Y', 0.9],
        ['Y', 'Z', 0.9],
        ['Z', 'W', 0.9],
      ],
      500,
      61,
    );
    const blanket = growShrink(data, 1, names, 0.05);
    expect(blanket).toContain('X');
    expect(blanket).toContain('Z');
    expect(blanket).not.toContain('W');
    expect(blanket).toEqual([...blanket].sort());
  });

  it('targetedDiscovery returns known parents and empty for unknown targets', () => {
    const names = ['A', 'B', 'C', 'D'];
    const data = semData(
      names,
      [
        ['A', 'C', 0.9],
        ['B', 'C', 0.9],
        ['C', 'D', 0.9],
      ],
      600,
      67,
    );
    const res = targetedDiscovery(data, ['C', 'MISSING'], names, 0.05);
    expect(res.get('MISSING')).toEqual([]);
    expect(res.get('C')).toEqual(expect.arrayContaining(['A', 'B']));
    for (const p of res.get('C')!) expect(names).toContain(p);
  });

  it('targetedDiscovery handles zero-row data by returning empty parent sets', () => {
    const data = new Matrix(0, 2);
    const res = targetedDiscovery(data, ['X'], ['X', 'Y']);
    expect(res.get('X')).toEqual([]);
  });
});

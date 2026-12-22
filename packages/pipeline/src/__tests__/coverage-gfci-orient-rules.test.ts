import { describe, it, expect } from 'vitest';
import { orientRules } from '../graph/gfci.js';
import { CausalGraph } from '../graph/causal-graph.js';

describe('FCI orientation rules (orientRules)', () => {
  it('does not orient a v-structure when the middle node is in the sep-set', () => {
    // a → b ← c with b in sepSet(a, c): no v-structure orientation.
    const g = new CausalGraph(['a', 'b', 'c']);
    g.addEdge('a', 'b');
    g.addEdge('c', 'b');
    const sep = new Map<string, Set<string>>([['0-2', new Set(['b'])]]);
    orientRules(g, ['a', 'b', 'c'], 3, sep);
    expect(g.hasEdge('a', 'b')).toBe(true);
    expect(g.hasEdge('b', 'a')).toBe(false);
    expect(g.hasEdge('c', 'b')).toBe(true);
    expect(g.hasEdge('b', 'c')).toBe(false);
  });

  it('orients a v-structure when the middle node is not in the sep-set', () => {
    const g = new CausalGraph(['a', 'b', 'c']);
    g.addEdge('a', 'b');
    g.addEdge('c', 'b');
    orientRules(g, ['a', 'b', 'c'], 3, new Map());
    expect(g.hasEdge('a', 'b')).toBe(true);
    expect(g.hasEdge('b', 'a')).toBe(false);
    expect(g.hasEdge('c', 'b')).toBe(true);
    expect(g.hasEdge('b', 'c')).toBe(false);
  });

  it('applies R1: i→j—k with i,k non-adjacent orients j→k', () => {
    // a → b, b—c (undirected), a and c non-adjacent.
    const g = new CausalGraph(['a', 'b', 'c']);
    g.addEdge('a', 'b');
    g.undirectedEdge('b', 'c');
    // Keep R0 from firing on (a, c) by listing b as separator.
    const sep = new Map<string, Set<string>>([['0-2', new Set(['b'])]]);
    orientRules(g, ['a', 'b', 'c'], 3, sep);
    expect(g.hasEdge('b', 'c')).toBe(true);
    expect(g.hasEdge('c', 'b')).toBe(false);
  });

  it('applies R2: i→j→k with i—k undirected orients i→k', () => {
    // Triangle a→b→c plus undirected a—c.
    const g = new CausalGraph(['a', 'b', 'c']);
    g.addEdge('a', 'b');
    g.addEdge('b', 'c');
    g.undirectedEdge('a', 'c');
    orientRules(g, ['a', 'b', 'c'], 3, new Map());
    expect(g.hasEdge('a', 'c')).toBe(true);
    expect(g.hasEdge('c', 'a')).toBe(false);
  });

  it('applies R3: i—k→j and i—l→j with k,l non-adjacent orients i→j', () => {
    // a(i) — b(j), a — c(k), a — d(l), c → b, d → b, c and d non-adjacent.
    const g = new CausalGraph(['a', 'b', 'c', 'd']);
    g.undirectedEdge('a', 'b');
    g.undirectedEdge('a', 'c');
    g.undirectedEdge('a', 'd');
    g.addEdge('c', 'b');
    g.addEdge('d', 'b');
    // Suppress R0 on the non-adjacent (c, d) pair by listing both common
    // neighbours a and b in the separator.
    const sep = new Map<string, Set<string>>([['2-3', new Set(['a', 'b'])]]);
    orientRules(g, ['a', 'b', 'c', 'd'], 4, sep);
    expect(g.hasEdge('a', 'b')).toBe(true);
    expect(g.hasEdge('b', 'a')).toBe(false);
  });

  it('leaves a graph with no applicable rules unchanged', () => {
    const g = new CausalGraph(['a', 'b']);
    g.undirectedEdge('a', 'b');
    orientRules(g, ['a', 'b'], 2, new Map());
    expect(g.hasEdge('a', 'b')).toBe(true);
    expect(g.hasEdge('b', 'a')).toBe(true);
  });
});

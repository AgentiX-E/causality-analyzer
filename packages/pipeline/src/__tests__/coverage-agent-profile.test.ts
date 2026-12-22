/**
 * Additional coverage tests for the generic RCA agent and AutoProfile layers.
 *
 * Uses deterministic synthetic data, stubbed providers and temporary profile
 * storage; no network access is required.
 */
import { describe, it, expect, afterAll, vi } from 'vitest';
import { mkdtempSync, rmSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';
import { Matrix } from 'ml-matrix';
import { CausalGraph } from '../graph/causal-graph.js';
import { RCAgent } from '../agent/rca-agent.js';
import type { LLMProvider, LLMRequest } from '../llm/provider.js';
import {
  ProfileStore,
  DriftDetector,
  ShadowEvaluator,
  RollbackManager,
  ParameterPool,
  StagedRecovery,
  MetaTransfer,
  generateSourceIdentity,
  autonomousPipeline,
  productionPipeline,
  type AutoProfileConfig,
  type DataSourceIdentity,
  type TuningProfile,
} from '../profile/auto-profile.js';

// ── Shared helpers ─────────────────────────────────────────────────────

const tempDirs: string[] = [];

afterAll(() => {
  for (const dir of tempDirs) {
    try { rmSync(dir, { recursive: true, force: true }); } catch { /* ignore */ }
  }
});

function makeDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'cov-autoprofile-'));
  tempDirs.push(dir);
  return dir;
}

function baseConfig(storagePath = makeDir()): AutoProfileConfig {
  return {
    storagePath,
    maxProfiles: 5,
    ksWindowSize: 20,
    ksAlpha: 0.05,
    shdDegradationThreshold: 1.2,
    varianceSpikeThreshold: 2.0,
    shadowMinTrials: 5,
    shadowMinImprovement: 0.5,
    llmTriggerRatio: 0.01,
    maxAutoRollbacks: 3,
  };
}

function source(name = 'svc'): DataSourceIdentity {
  return generateSourceIdentity(name, ['cpu', 'mem', 'latency'], [[1, 2, 3], [2, 3, 4]]);
}

function entry(shd: number, params: Record<string, number> = {}, shadow = false) {
  return { params, shd, f1: 0.8, shadow, timestamp: new Date() };
}

function makeProfile(overrides: Partial<TuningProfile> = {}): TuningProfile {
  return {
    profileId: 'PC:src',
    algorithm: 'PC',
    sourceId: 'src',
    activeParams: { alpha: 0.05 },
    history: [],
    tuningCount: 0,
    status: 'cold-start',
    createdAt: new Date(),
    updatedAt: new Date(),
    ...overrides,
  };
}

function profileWithHistory(shdValues: number[], overrides: Partial<TuningProfile> = {}): TuningProfile {
  const history = shdValues.map((shd, i) => entry(shd, { step: i }, false));
  return makeProfile({ history, ...overrides });
}

function deterministicMatrix(rows: number, cols: number, seed = 7): Matrix {
  let state = seed;
  const next = () => {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    return state / 0x7fffffff;
  };
  const data: number[][] = [];
  for (let i = 0; i < rows; i++) {
    const row: number[] = [];
    for (let j = 0; j < cols; j++) row.push(next() * 2 - 1);
    data.push(row);
  }
  return new Matrix(data);
}

interface StubProvider extends LLMProvider {
  calls: LLMRequest[];
}

function stubProvider(
  handler: (request: LLMRequest) => Promise<{ content: string }> | { content: string },
  configured = true,
): StubProvider {
  const calls: LLMRequest[] = [];
  const provider: StubProvider = {
    id: 'stub:model',
    provider: 'stub',
    model: 'model',
    isConfigured: configured,
    calls,
    chat: async (request: LLMRequest) => {
      calls.push(request);
      const out = await handler(request);
      return {
        content: out.content,
        model: 'model',
        provider: 'stub',
        usage: { promptTokens: 1, completionTokens: 1, totalTokens: 2 },
      };
    },
  };
  return provider;
}

// ── RCAgent ────────────────────────────────────────────────────────────

describe('RCAgent configuration and discovery', () => {
  it('applies config defaults, explicit overrides and reasoning tier inference', () => {
    const defaultAgent = new RCAgent();
    expect(defaultAgent.config.tier).toBe('weak');
    expect(defaultAgent.config.reasoning).toBe(false);
    expect(defaultAgent.config.anomalyDetector).toBe('mad');
    expect(defaultAgent.config.anomalyTailFraction).toBe(0.2);
    expect(defaultAgent.config.anomalyThreshold).toBe(3.5);
    expect(defaultAgent.config.pcAlpha).toBeNull();
    expect(defaultAgent.config.multiFault).toBe(false);
    expect(defaultAgent.config.model).toBe('deepseek-chat');
    expect(defaultAgent.config.baseUrl).toBe('https://api.deepseek.com');
    expect(defaultAgent.llmProvider.id).toContain(':');

    const reasoningAgent = new RCAgent({ reasoning: true });
    expect(reasoningAgent.config.tier).toBe('strong');
    expect(reasoningAgent.config.reasoning).toBe(true);

    const explicit = new RCAgent({
      provider: stubProvider(() => ({ content: '{}' })),
      tier: 'weak',
      reasoning: true,
      anomalyDetector: 'zscore',
      anomalyTailFraction: 0.5,
      anomalyThreshold: 0.3,
      pcAlpha: 0.02,
      multiFault: true,
      model: 'custom-model',
      baseUrl: 'https://example.test/v1',
      apiKey: 'k',
    });
    expect(explicit.config.tier).toBe('weak');
    expect(explicit.config.anomalyDetector).toBe('zscore');
    expect(explicit.config.anomalyTailFraction).toBe(0.5);
    expect(explicit.config.anomalyThreshold).toBe(0.3);
    expect(explicit.config.pcAlpha).toBe(0.02);
    expect(explicit.config.multiFault).toBe(true);
    expect(explicit.config.model).toBe('custom-model');
    expect(explicit.config.baseUrl).toBe('https://example.test/v1');
    expect(explicit.llmProvider.provider).toBe('stub');

    // Zero values are preserved rather than replaced by defaults.
    const zeroThresh = new RCAgent({ anomalyThreshold: 0, anomalyTailFraction: 0 });
    expect(zeroThresh.config.anomalyThreshold).toBe(0);
    expect(zeroThresh.config.anomalyTailFraction).toBe(0);
  });

  it('discovers graphs, tracks lastGraph and supports the adaptive alpha range', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    expect(agent.lastGraph).toBeNull();

    const small = deterministicMatrix(100, 2, 3);
    const graphSmall = agent.discover(small, ['A', 'B']);
    expect(graphSmall.nodeCount).toBe(2);
    expect(agent.lastGraph).toBe(graphSmall);

    // Exercises the interpolation branch (200 < n < 500) and >= 500 branch.
    const mid = deterministicMatrix(300, 2, 5);
    expect(agent.discover(mid, ['A', 'B']).nodeCount).toBe(2);

    const large = deterministicMatrix(600, 2, 9);
    expect(agent.discover(large, ['A', 'B']).nodeCount).toBe(2);

    // Explicit pcAlpha skips adaptiveAlpha.
    const fixed = new RCAgent({ pcAlpha: 0.01, provider: stubProvider(() => ({ content: '{}' })) });
    expect(fixed.discover(small, ['A', 'B']).nodeCount).toBe(2);
  });

  it('detects anomalies with MAD across odd/even sizes and constant columns', () => {
    const agent = new RCAgent({ anomalyDetector: 'mad', anomalyThreshold: 3.5, anomalyTailFraction: 0.2 });

    // Fewer than 10 rows falls back to the first three services.
    const tiny = new Matrix([[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]);
    expect(agent.detectAnomalies(tiny, ['s1', 's2', 's3', 's4'])).toEqual(['s1', 's2', 's3']);

    // Even row count with a strong tail shift flags the shifted service.
    const evenRows: number[][] = [];
    for (let i = 0; i < 18; i++) evenRows.push([1 + (i % 2) * 0.01, 10 + (i % 2) * 0.01]);
    for (let i = 0; i < 4; i++) evenRows.push([100, 10 + (i % 2) * 0.01]);
    const evenData = new Matrix(evenRows);
    expect(agent.detectAnomalies(evenData, ['hot', 'flat'])).toContain('hot');

    // Odd row count and constant columns trigger mad === 0 fallback.
    const oddRows: number[][] = [];
    for (let i = 0; i < 21; i++) oddRows.push([5, 5]);
    const oddData = new Matrix(oddRows);
    expect(agent.detectAnomalies(oddData, ['a', 'b', 'c'])).toEqual(['a', 'b', 'c']);
  });

  it('detects anomalies with the zscore detector and handles flat series', () => {
    const agent = new RCAgent({
      anomalyDetector: 'zscore',
      anomalyTailFraction: 0.2,
      anomalyThreshold: 0.3,
    });

    const rows: number[][] = [];
    for (let i = 0; i < 20; i++) rows.push([1 + (i % 2), 10]);
    for (let i = 0; i < 5; i++) rows.push([50, 10]);
    const shifted = new Matrix(rows);
    expect(agent.detectAnomalies(shifted, ['spike', 'flat'])).toEqual(['spike']);

    // Constant columns: fullStd is 0 and falls back to 1; no anomaly → first 3.
    const flat = new Matrix(Array.from({ length: 12 }, () => [7, 7]));
    expect(agent.detectAnomalies(flat, ['x', 'y'])).toEqual(['x', 'y']);
  });

  it('ranks root causes with isRoot metadata', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    const graph = new CausalGraph(['A', 'B', 'C']);
    graph.addEdge('A', 'B');
    graph.addEdge('B', 'C');
    const data = deterministicMatrix(20, 3, 13);
    const ranking = agent.rank(graph, ['B', 'C'], data);
    expect(ranking.length).toBeGreaterThan(0);
    expect(ranking[0]!.isRoot).toBe(true);
    expect(ranking[0]!.component).toBe('A');
    for (const r of ranking) {
      expect(Number.isFinite(r.score)).toBe(true);
    }
  });

  it('diagnoses with given or detected anomalies and maps graph edges', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    const data = deterministicMatrix(30, 3, 17);
    const graph = new CausalGraph(['A', 'B', 'C']);
    graph.addEdge('A', 'B');
    vi.spyOn(agent, 'discover').mockReturnValue(graph);

    const withGiven = agent.diagnose(data, ['A', 'B', 'C'], ['B']);
    expect(withGiven.anomalousServices).toEqual(['B']);
    expect(withGiven.graph.nodes.map(n => n.name)).toEqual(['A', 'B', 'C']);
    expect(withGiven.graph.edges).toHaveLength(1);
    expect(withGiven.graph.edges[0]).toMatchObject({ source: 'A', target: 'B', weight: 1 });

    const detected = agent.diagnose(data, ['A', 'B', 'C']);
    expect(Array.isArray(detected.anomalousServices)).toBe(true);
    expect(detected.ranking.length).toBeGreaterThan(0);
  });

  it('runs iterative multi-fault diagnosis and removes top cause plus children', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    const graph = new CausalGraph(['A', 'B']);
    graph.addEdge('A', 'B');
    vi.spyOn(agent, 'discover').mockReturnValue(graph);
    const data = deterministicMatrix(20, 2, 21);

    const results = agent.diagnoseMulti(data, ['A', 'B'], ['A', 'B'], 2);
    expect(results.length).toBe(1);
    expect(results[0]!.anomalousServices).toEqual(['A', 'B']);
    expect(results[0]!.ranking[0]!.component).toBe('A');
    expect(results[0]!.graph.edges[0]).toMatchObject({ source: 'A', target: 'B' });

    // Default maxFaults argument and empty ranking loop still terminate.
    const emptyAgent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    vi.spyOn(emptyAgent, 'discover').mockReturnValue(new CausalGraph([]));
    const emptyResults = emptyAgent.diagnoseMulti(data, ['A'], undefined, 2);
    expect(emptyResults.length).toBe(2);
    expect(emptyResults[0]!.ranking).toEqual([]);

    // Single iteration path with no child removal (iteration === maxFaults - 1).
    const single = agent.diagnoseMulti(data, ['A', 'B'], ['A'], 1);
    expect(single.length).toBe(1);
    expect(single[0]!.ranking[0]!.component).toBe('A');
  });

  it('continues iterating when anomalies remain after removing the top root and children', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    const graph = new CausalGraph(['A', 'B', 'C']);
    graph.addEdge('A', 'C');
    graph.addEdge('B', 'C');
    vi.spyOn(agent, 'discover').mockReturnValue(graph);
    const data = deterministicMatrix(20, 3, 23);

    const results = agent.diagnoseMulti(data, ['A', 'B', 'C'], ['A', 'B'], 2);
    expect(results).toHaveLength(2);
    expect(results[0]!.ranking.length).toBeGreaterThan(0);
    expect(results[1]!.ranking.length).toBeGreaterThan(0);
  });

  it('diagnoseV3 handles degenerate inputs and both metric modes', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    expect(agent.diagnoseV3(new Matrix([[1, 2]]), ['A']).ranking).toEqual([]);
    expect(agent.diagnoseV3(deterministicMatrix(5, 1), []).ranking).toEqual([]);

    // Full-metrics branch with metric names and a custom extractor.
    const full = deterministicMatrix(20, 3, 25);
    const withMetrics = agent.diagnoseV3(full, ['svc1', 'svc2'], full, {
      metricNames: ['svc1_latency', 'svc1_cpu', 'svc2_error'],
      skipGraph: true,
      scorerConfig: { aggregation: 'max' },
    });
    expect(withMetrics.graph.edges).toEqual([]);
    expect(withMetrics.ranking.length).toBeGreaterThan(0);

    // Per-service matrix branch, including an empty column name skipped by extractor.
    const perService = deterministicMatrix(20, 3, 29);
    const result = agent.diagnoseV3(perService, ['A', 'B', ''], undefined, {
      skipGraph: true,
      splitIndex: 10,
      anomalyScoreThreshold: 0,
      scorerConfig: { serviceExtractor: (c) => (c.length > 0 ? c : null) },
    });
    expect(result.ranking.map(r => r.component).sort()).toEqual(['A', 'B']);
    expect(result.anomalousServices.length).toBeGreaterThan(0);
  });

  it('skips empty service names with the default per-service extractor', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    const data = deterministicMatrix(20, 3, 31);
    const result = agent.diagnoseV3(data, ['A', 'B', ''], undefined, {
      skipGraph: true,
      splitIndex: 10,
      anomalyScoreThreshold: 0,
    });
    expect(result.ranking.map(r => r.component).sort()).toEqual(['A', 'B']);
  });

  it('buildDiagnosis applies graph boost and maps graph edges', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    const graph = new CausalGraph(['root', 'child']);
    graph.addEdge('root', 'child');
    vi.spyOn(agent, 'discover').mockReturnValue(graph);

    const data = new Matrix([
      ...Array.from({ length: 10 }, () => [1, 1]),
      ...Array.from({ length: 10 }, () => [1, 100]),
    ]);
    const plain = agent.diagnoseV3(data, ['root', 'child'], undefined, { graphBoost: 1 });
    const boosted = agent.diagnoseV3(data, ['root', 'child'], undefined, { graphBoost: 2, anomalyScoreThreshold: 0 });

    const plainChild = plain.ranking.find(r => r.component === 'child');
    const boostedChild = boosted.ranking.find(r => r.component === 'child');
    expect(plainChild).toBeDefined();
    expect(boostedChild).toBeDefined();
    // child has a parent so graphBoost does not multiply it; root is boosted.
    const plainRoot = plain.ranking.find(r => r.component === 'root');
    const boostedRoot = boosted.ranking.find(r => r.component === 'root');
    expect(plainRoot!.isRoot).toBe(true);
    expect(boostedRoot!.score).toBeCloseTo(plainRoot!.score * 2, 10);
    expect(plain.graph.edges[0]).toMatchObject({ source: 'root', target: 'child' });
  });

  it('diagnoseMetrics aggregates metrics per service and respects skipGraph', () => {
    const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
    expect(agent.diagnoseMetrics(new Matrix([[1, 2]]), ['a_latency']).ranking).toEqual([]);
    expect(agent.diagnoseMetrics(deterministicMatrix(5, 2), []).ranking).toEqual([]);

    const rows: number[][] = [];
    for (let i = 0; i < 10; i++) rows.push([1, 2, 3, 4, i]);
    for (let i = 0; i < 10; i++) rows.push([100, 200, 1, 2, 10 + i]);
    const matrix = new Matrix(rows);
    const metrics = ['svc1_latency', 'svc1_cpu', 'svc2_error', 'svc2_mem', 'time'];

    const skipped = agent.diagnoseMetrics(matrix, metrics, { skipGraph: true, detectSplit: false });
    expect(skipped.graph.edges).toEqual([]);
    expect(skipped.graph.nodes.map(n => n.name).sort()).toEqual(['svc1', 'svc2']);
    expect(skipped.ranking.map(r => r.component).sort()).toEqual(['svc1', 'svc2']);

    const discovered = agent.diagnoseMetrics(matrix, metrics, { splitIndex: 10 });
    expect(discovered.graph.nodes.map(n => n.name).sort()).toEqual(['svc1', 'svc2']);
    expect(Array.isArray(discovered.anomalousServices)).toBe(true);
  });

  it('reason forwards options, captures prompt sections and parses dates', async () => {
    const provider = stubProvider(() => ({
      content: '```json\n{"root_cause_component":"DB","root_cause_reason":"slow query","root_cause_occurrence_datetime":"2026-01-01T00:00:00Z"}\n```',
    }));
    const agent = new RCAgent({ provider, reasoning: true });
    const diagnosis = {
      graph: { nodes: [{ name: 'DB' }, { name: 'API' }], edges: [{ source: 'DB', target: 'API', weight: 1 }] },
      ranking: [
        { component: 'DB', score: 0.9, isRoot: true },
        { component: 'API', score: 0.4, isRoot: false },
      ],
      anomalousServices: ['API'],
    };
    const prediction = await agent.reason(diagnosis, 'latency incident');
    expect(prediction.component).toBe('DB');
    expect(prediction.reason).toBe('slow query');
    expect(prediction.datetime).toBe('2026-01-01T00:00:00Z');
    expect(provider.calls).toHaveLength(1);
    expect(provider.calls[0]!.reasoning).toBe(true);
    expect(provider.calls[0]!.temperature).toBe(0);
    expect(provider.calls[0]!.maxTokens).toBe(300);
    expect(provider.calls[0]!.json).toBe(true);

    // Empty graph / ranking / anomalies use prompt fallback descriptions.
    const emptyProvider = stubProvider(() => ({ content: '{}' }));
    const emptyAgent = new RCAgent({ provider: emptyProvider });
    const fallback = await emptyAgent.reason(
      { graph: { nodes: [], edges: [] }, ranking: [], anomalousServices: [] },
      'quiet',
    );
    expect(fallback.component).toBe('UNKNOWN');
    expect(fallback.reason).toBe('No reason provided');
    const userPrompt = emptyProvider.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(userPrompt).toContain('No dependencies discovered');
    expect(userPrompt).toContain('No ranking available');
    expect(userPrompt).toContain('None detected');
  });

  it('reason reports API_ERROR for failed providers and UNKNOWN for unparseable content', async () => {
    const throwing = stubProvider(() => { throw new Error('connection reset'); });
    const agent = new RCAgent({ provider: throwing });
    const diag = { graph: { nodes: [], edges: [] }, ranking: [], anomalousServices: [] };
    const failed = await agent.reason(diag, 'ctx');
    expect(failed.component).toBe('API_ERROR');
    expect(failed.reason).toBe('connection reset');

    const stringThrow = stubProvider(() => { throw 'non-error'; });
    const failedUnknown = await new RCAgent({ provider: stringThrow }).reason(diag, 'ctx');
    expect(failedUnknown.component).toBe('API_ERROR');
    expect(failedUnknown.reason).toBe('unknown');

    const badJson = stubProvider(() => ({ content: 'this is not json' }));
    const bad = await new RCAgent({ provider: badJson }).reason(diag, 'ctx');
    expect(bad.component).toBe('UNKNOWN');
    expect(bad.reason).toContain('Failed to parse LLM response: this is not json');
  });

  it('reason builds prompts for multiple edges/rankings and caps entries', async () => {
    const provider = stubProvider(() => ({ content: '{"root_cause_component":"A"}' }));
    const agent = new RCAgent({ provider });
    const edges = Array.from({ length: 20 }, (_, i) => ({ source: `S${i}`, target: `T${i}`, weight: 1 }));
    const ranking = Array.from({ length: 8 }, (_, i) => ({ component: `S${i}`, score: 1 - i * 0.1, isRoot: i === 0 }));
    await agent.reason({ graph: { nodes: [], edges }, ranking, anomalousServices: ['S0', 'S1'] }, 'ctx');
    const userPrompt = provider.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(userPrompt).toContain('S0 → T0');
    expect(userPrompt).toContain('1. S0');
    expect(userPrompt).toContain('S0, S1');
  });
  it('defaults apiKey to empty when the process global is unavailable', () => {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'process');
    try {
      Object.defineProperty(globalThis, 'process', {
        value: undefined,
        configurable: true,
        writable: true,
      });
      const agent = new RCAgent({ provider: stubProvider(() => ({ content: '{}' })) });
      expect(agent.config.apiKey).toBe('');
    } finally {
      if (descriptor) Object.defineProperty(globalThis, 'process', descriptor);
    }
  });
});

// ── AutoProfile: ProfileStore ──────────────────────────────────────────

describe('ProfileStore persistence and cold-start params', () => {
  it('creates cold-start params per algorithm and column count', () => {
    const store = new ProfileStore(baseConfig());
    const src = source('params');
    expect(store.getOrCreate('NOTEARS', src).activeParams).toEqual({ lambda1: 0.005, wThreshold: 0.2 });

    const bossSmall = store.getOrCreate('BOSS', { ...src, sourceId: 'boss-s', columnCount: 10 }).activeParams;
    expect(bossSmall).toEqual({ numStarts: 3, maxParents: -1 });
    const bossLarge = store.getOrCreate('BOSS', { ...src, sourceId: 'boss-l', columnCount: 40 }).activeParams;
    expect(bossLarge).toEqual({ numStarts: 10, maxParents: 4 });

    expect(store.getOrCreate('GES', { ...src, sourceId: 'ges-s', columnCount: 15 }).activeParams).toEqual({ penaltyDiscount: 1.0 });
    expect(store.getOrCreate('GES', { ...src, sourceId: 'ges-l', columnCount: 16 }).activeParams).toEqual({ penaltyDiscount: 2.0 });

    expect(store.getOrCreate('PC', { ...src, sourceId: 'pc-s', columnCount: 20 }).activeParams).toEqual({ alpha: 0.05, maxDegree: -1 });
    expect(store.getOrCreate('PC', { ...src, sourceId: 'pc-l', columnCount: 21 }).activeParams).toEqual({ alpha: 0.05, maxDegree: 3 });
    expect(store.getOrCreate('CUSTOM', { ...src, sourceId: 'custom' }).activeParams).toEqual({});
  });

  it('records runs, trims history, persists to disk and reloads timestamps', () => {
    const dir = makeDir();
    const config = baseConfig(dir);
    const store = new ProfileStore(config);
    const src = source('persist');
    const profile = store.getOrCreate('PC', src);

    // Shadow run falls back to active params when no shadow params exist.
    store.recordRun(profile, 1.2, 0.7, true);
    expect(profile.history[0]!.shadow).toBe(true);
    expect(profile.history[0]!.params).toEqual(profile.activeParams);

    profile.shadowParams = { alpha: 0.02 };
    store.recordRun(profile, 1.1, 0.71, true);
    expect(profile.history[1]!.params).toEqual({ alpha: 0.02 });

    // Prefill 200 entries so one more record triggers trimming.
    profile.history = Array.from({ length: 200 }, (_, i) => entry(i));
    store.recordRun(profile, 0.5, 0.9, false);
    expect(profile.history).toHaveLength(200);
    expect(profile.history[0]!.shd).toBe(1);
    expect(profile.history[199]!.shd).toBe(0.5);

    // A fresh store reloads the profile from disk with Date timestamps.
    const reloadedStore = new ProfileStore(config);
    const reloaded = reloadedStore.getOrCreate('PC', src);
    expect(reloaded.profileId).toBe('PC:' + src.sourceId);
    expect(reloaded.history).toHaveLength(200);
    expect(reloaded.history[0]!.timestamp).toBeInstanceOf(Date);
    expect(reloaded.activeParams).toEqual(profile.activeParams);
  });

  it('returns a fresh profile when disk data is corrupt', () => {
    const dir = makeDir();
    const config = baseConfig(dir);
    const src = source('corrupt');
    const store = new ProfileStore(config);
    const key = `PC:${src.sourceId}`;
    writeFileSync(join(dir, `${key}.json`), '{not valid json', 'utf-8');

    const profile = store.getOrCreate('PC', src);
    expect(profile.profileId).toBe(key);
    expect(profile.history).toEqual([]);
    expect(profile.status).toBe('cold-start');
  });

  it('evicts least-recently-updated profiles and trims rollback history', () => {
    const config = baseConfig();
    config.maxProfiles = 1;
    const store = new ProfileStore(config);
    const pA = store.getOrCreate('PC', { ...source('a'), sourceId: 'srcA' });
    const pB = store.getOrCreate('PC', { ...source('b'), sourceId: 'srcB' });
    pA.status = 'active';
    pB.status = 'active';
    pA.updatedAt = new Date(1000);
    pB.updatedAt = new Date(2000);

    store.evictLRU('PC', 'src');
    const active = store.allProfiles();
    expect(active).toHaveLength(1);
    expect(active[0]!.sourceId).toBe('srcB');

    // Rollback history is bounded to the last 50 and returned as a copy.
    for (let i = 0; i < 51; i++) {
      store.registerRollback({
        timestamp: new Date(i),
        fromParams: { a: i },
        toParams: { a: i + 1 },
        reason: `r${i}`,
        severity: i,
      });
    }
    const history = store.getRollbackHistory();
    expect(history).toHaveLength(50);
    expect(history[0]!.reason).toBe('r1');
    history.pop();
    expect(store.getRollbackHistory()).toHaveLength(50);

    // allProfiles filters non-active statuses.
    pB.status = 'cold-start';
    expect(store.allProfiles()).toHaveLength(0);
  });
});

// ── DriftDetector signals ──────────────────────────────────────────────

describe('DriftDetector signal paths', () => {
  it('flags KS distribution shift without mean increase', () => {
    const config = { ...baseConfig(), ksWindowSize: 10, ksAlpha: 0.5 };
    const detector = new DriftDetector(config);
    const base = [...Array(5).fill(0), ...Array(5).fill(2)];
    const recent = Array.from({ length: 10 }, () => 1);
    const profile = makeProfile({
      history: [...base, ...recent].map((shd, i) => entry(shd, {}, false)),
    });
    const report = detector.detect(profile);
    expect(report.drifted).toBe(true);
    expect(report.trigger).toBe('ks-test');
    expect(report.details).toContain('KS statistic');
    expect(report.severity).toBeGreaterThan(0);
  });

  it('flags Bartlett variance spike with stable mean', () => {
    const config = { ...baseConfig(), ksWindowSize: 10, ksAlpha: 0.01 };
    const detector = new DriftDetector(config);
    const base = [...Array(5).fill(0), ...Array(5).fill(2)];
    const recent = [0, 0, 0, 0, 0, 0, 0, 0, 0, 20];
    const profile = makeProfile({
      history: [...base, ...recent].map((shd, i) => entry(shd, {}, false)),
    });
    const report = detector.detect(profile);
    expect(report.drifted).toBe(true);
    expect(report.trigger).toBe('variance-spike');
    expect(report.details).toContain('Bartlett');
  });

  it('returns none for identical stable distributions', () => {
    const config = { ...baseConfig(), ksWindowSize: 10 };
    const detector = new DriftDetector(config);
    const values = [0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2];
    const profile = makeProfile({ history: values.map(shd => entry(shd)) });
    const report = detector.detect(profile);
    expect(report.drifted).toBe(false);
    expect(report.trigger).toBe('none');
    expect(report.details).toBe('All signals stable');
  });

  it('skips the 3-sigma signal when the baseline has zero variance', () => {
    const config = { ...baseConfig(), ksWindowSize: 10, ksAlpha: 0.01 };
    const detector = new DriftDetector(config);
    const history = [
      ...Array.from({ length: 10 }, () => entry(10)),
      ...Array.from({ length: 10 }, () => entry(20)),
    ];
    const report = detector.detect(makeProfile({ history }));
    expect(report.drifted).toBe(true);
    expect(report.trigger).toBe('ks-test');
  });
});

// ── ShadowEvaluator / RollbackManager ──────────────────────────────────

describe('ShadowEvaluator and promotion stages', () => {
  it('handles missing active history when evaluating shadow entries', () => {
    const config = baseConfig();
    const evaluator = new ShadowEvaluator(config);
    const history = Array.from({ length: 5 }, () => entry(1, {}, true));
    const report = evaluator.evaluate(makeProfile({ history }));
    expect(report.ready).toBe(false);
    expect(report.trials).toBe(5);
    expect(report.shadowSHD).toBe(1);
    expect(report.activeSHD).toBe(0);
    expect(report.improvement).toBe(-1);
  });

  it('evaluates active entries alongside shadow trials', () => {
    const config = baseConfig();
    const evaluator = new ShadowEvaluator(config);
    const history = [
      ...Array.from({ length: 5 }, () => entry(10, {}, false)),
      ...Array.from({ length: 5 }, () => entry(1, {}, true)),
    ];
    const report = evaluator.evaluate(makeProfile({ history }));
    expect(report.ready).toBe(true);
    expect(report.activeSHD).toBe(10);
    expect(report.shadowSHD).toBe(1);
    expect(report.improvement).toBe(9);
  });

  it('promote respects missing shadow params, readiness and rollout stages', () => {
    const evaluator = new ShadowEvaluator(baseConfig());

    const noShadow = makeProfile();
    evaluator.promote(noShadow);
    expect(noShadow.status).toBe('cold-start');

    const notReady = makeProfile({
      shadowParams: { alpha: 0.02 },
      status: 'shadow-evaluating',
      history: [entry(10, {}, false)],
    });
    evaluator.promote(notReady);
    expect(notReady.status).toBe('shadow-evaluating');
    expect(notReady.activeParams).toEqual({ alpha: 0.05 });

    const readyHistory = [
      ...Array.from({ length: 5 }, () => entry(10, {}, false)),
      ...Array.from({ length: 5 }, () => entry(1, {}, true)),
    ];
    const canary = makeProfile({
      shadowParams: { alpha: 0.02 },
      status: 'shadow-evaluating',
      history: readyHistory,
    });
    evaluator.promote(canary);
    expect(canary.status).toBe('canary-rollout');
    expect(canary.shadowParams).toEqual({ alpha: 0.02 });
    expect(canary.activeParams).toEqual({ alpha: 0.05 });

    const full = makeProfile({
      shadowParams: { alpha: 0.02 },
      status: 'active',
      history: readyHistory,
      tuningCount: 2,
    });
    evaluator.promote(full);
    expect(full.status).toBe('active');
    expect(full.activeParams).toEqual({ alpha: 0.02 });
    expect(full.shadowParams).toBeUndefined();
    expect(full.tuningCount).toBe(3);
  });
});

describe('RollbackManager edge cases', () => {
  it('requires enough history and enough active baseline samples', () => {
    const config = baseConfig();
    const store = new ProfileStore(config);
    const manager = new RollbackManager(store, config);

    expect(manager.checkAndRollback(makeProfile({ history: [entry(10)] }), 100)).toBeNull();

    const mostlyShadow = makeProfile({
      history: [
        entry(10, {}, true),
        entry(10, {}, true),
        entry(10, {}, true),
        entry(10, {}, false),
        entry(10, {}, false),
      ],
    });
    expect(manager.checkAndRollback(mostlyShadow, 100)).toBeNull();
  });

  it('rolls back to previous params and marks stale after max rollbacks', () => {
    const config = baseConfig();
    const store = new ProfileStore(config);
    store.autoRollbackCount = config.maxAutoRollbacks - 1;
    const manager = new RollbackManager(store, config);
    const history = Array.from({ length: 6 }, (_, i) => entry(10, { step: i }, false));
    const profile = makeProfile({ history, activeParams: { step: 99 }, status: 'active' });

    const event = manager.checkAndRollback(profile, 30);
    expect(event).not.toBeNull();
    expect(event!.fromParams).toEqual({ step: 99 });
    expect(event!.toParams).toEqual({ step: 4 });
    expect(event!.reason).toContain('SHD spike');
    expect(profile.activeParams).toEqual({ step: 4 });
    expect(profile.status).toBe('stale');
    expect(store.autoRollbackCount).toBe(config.maxAutoRollbacks);
    expect(store.getRollbackHistory()).toHaveLength(1);
  });
});

// ── Search / recovery layers ───────────────────────────────────────────

describe('ParameterPool', () => {
  it('maintains EMA scores, deduplicates near params and caps size', () => {
    const empty = new ParameterPool(2);
    expect(empty.best).toBeNull();
    expect(empty.getNth(0)).toBeNull();

    empty.record({ a: 1 }, 1); // score 0.5
    empty.record({ a: 1 }, 0); // score 0.35 + 0.3 = 0.65
    expect(empty.size).toBe(1);
    expect(empty.best).toEqual({ a: 1 });
    expect(empty.topK[0]!.trials).toBe(2);

    // Near-duplicate within 5% is dropped after sorting.
    empty.record({ a: 1.01 }, 0); // score 1.0 -> sorted first; {a:1} within 5% dropped
    expect(empty.size).toBe(1);

    // Distinct params beyond tolerance are retained up to max size.
    const ranked = new ParameterPool(2);
    ranked.record({ a: 10 }, 0.25);
    ranked.record({ a: 100 }, 0);
    ranked.record({ a: 1000 }, 0.5);
    expect(ranked.size).toBe(2);
    expect(ranked.getNth(0)!.a).toBe(100);
    // Third entry had a lower score and was trimmed; index beyond bounds is null.
    expect(ranked.getNth(2)).toBeNull();
    expect(ranked.topK.map(e => e.params.a)).toEqual([100, 10]);

    // Missing keys are tolerated by paramsClose.
    const pool = new ParameterPool(5);
    pool.record({ a: 1, b: 2 }, 0);
    pool.record({ a: 1 }, 1);
    expect(pool.size).toBe(2);
  });
});

describe('StagedRecovery', () => {
  it('escalates ensemble → retune → transfer and can be cleared', () => {
    const recovery = new StagedRecovery();
    const pool = new ParameterPool();
    const profile = makeProfile();
    expect(recovery.escalate(profile, pool)).toBe('ensemble');
    for (let i = 0; i < 9; i++) expect(recovery.escalate(profile, pool)).toBe('ensemble');
    expect(recovery.escalate(profile, pool)).toBe('retune');
    expect(recovery.escalate(profile, pool)).toBe('retune');
    expect(recovery.escalate(profile, pool)).toBe('retune');
    expect(recovery.escalate(profile, pool)).toBe('transfer');
    expect(recovery.escalate(profile, pool)).toBe('transfer');

    recovery.clear(profile.profileId);
    expect(recovery.escalate(profile, pool)).toBe('ensemble');
  });
});

describe('MetaTransfer', () => {
  it('selects the active same-algorithm source with the lowest recent SHD', () => {
    const store = new ProfileStore(baseConfig());
    const sourceA = { ...source('fast'), sourceId: 'fast' };
    const sourceB = { ...source('slow'), sourceId: 'slow' };
    const sourceC = { ...source('idle'), sourceId: 'idle' };
    const sourceD = { ...source('other'), sourceId: 'other' };

    const target = store.getOrCreate('PC', { ...source('target'), sourceId: 'target' });
    target.status = 'active';
    target.history = [entry(5)];

    const fast = store.getOrCreate('PC', sourceA);
    fast.status = 'active';
    // Earlier bad runs do not matter; last 5 are low.
    fast.history = [entry(100), ...Array.from({ length: 5 }, () => entry(1))];

    const slow = store.getOrCreate('PC', sourceB);
    slow.status = 'active';
    slow.history = Array.from({ length: 5 }, () => entry(5));

    const idle = store.getOrCreate('PC', sourceC);
    idle.status = 'cold-start';
    idle.history = Array.from({ length: 5 }, () => entry(0.1));

    const other = store.getOrCreate('NOTEARS', sourceD);
    other.status = 'active';
    other.history = Array.from({ length: 5 }, () => entry(0.01));

    const transfer = new MetaTransfer(store);
    const best = transfer.findBestSource(target);
    expect(best?.sourceId).toBe('fast');

    const noMatch = transfer.findBestSource(makeProfile({ profileId: 'X:y', algorithm: 'UNKNOWN' }));
    expect(noMatch).toBeNull();
  });
  it('skips active candidates with no history', () => {
    const store = new ProfileStore(baseConfig());
    const target = store.getOrCreate('PC', { ...source('target2'), sourceId: 'target2' });
    target.status = 'active';
    target.history = [entry(5)];

    const empty = store.getOrCreate('PC', { ...source('empty'), sourceId: 'empty' });
    empty.status = 'active';
    empty.history = [];

    const good = store.getOrCreate('PC', { ...source('good'), sourceId: 'good' });
    good.status = 'active';
    good.history = [entry(3)];

    const transfer = new MetaTransfer(store);
    expect(transfer.findBestSource(target)?.sourceId).toBe('good');
  });
});

// ── Pipelines ──────────────────────────────────────────────────────────

describe('productionPipeline', () => {
  it('marks drifted profiles as retuning', () => {
    const config = { ...baseConfig(), ksWindowSize: 10 };
    const store = new ProfileStore(config);
    const src = source('drift');
    const profile = store.getOrCreate('PC', src);
    profile.history = [
      ...Array.from({ length: 10 }, () => entry(10)),
      ...Array.from({ length: 10 }, () => entry(20)),
    ];
    const pipeline = productionPipeline(
      'PC', src, store, new DriftDetector(config), new ShadowEvaluator(config),
      new RollbackManager(store, config),
      () => ({ shd: 20, f1: 0.7 }),
    );
    expect(pipeline.drift.drifted).toBe(true);
    expect(pipeline.status).toBe('retuning');
    expect(pipeline.shd).toBe(20);
  });

  it('evaluates and promotes shadow params during production', () => {
    const config = baseConfig();
    const store = new ProfileStore(config);
    const src = source('shadow');
    const profile = store.getOrCreate('PC', src);
    profile.status = 'shadow-evaluating';
    profile.shadowParams = { alpha: 0.01 };
    profile.history = [
      ...Array.from({ length: 5 }, () => entry(10, { alpha: 0.05 }, false)),
      ...Array.from({ length: 4 }, () => entry(1, { alpha: 0.01 }, true)),
    ];
    const calls: Array<Record<string, number>> = [];
    const out = productionPipeline(
      'PC', src, store, new DriftDetector(config), new ShadowEvaluator(config),
      new RollbackManager(store, config),
      (params) => {
        calls.push({ ...params });
        return { shd: params.alpha === 0.01 ? 1 : 10, f1: 0.9 };
      },
    );
    expect(calls).toHaveLength(2);
    expect(out.status).toBe('canary-rollout');
    expect(profile.history.some(e => e.shadow)).toBe(true);
  });

  it('re-runs discovery after an automatic rollback', () => {
    const config = baseConfig();
    const store = new ProfileStore(config);
    const src = source('rollback');
    const profile = store.getOrCreate('PC', src);
    profile.status = 'active';
    profile.activeParams = { alpha: 0.05 };
    profile.history = [
      ...Array.from({ length: 6 }, (_, i) => entry(10, { alpha: i === 4 ? 0.02 : 0.05 }, false)),
    ];
    const shds = [50, 9];
    let idx = 0;
    const calls: Array<Record<string, number>> = [];
    const out = productionPipeline(
      'PC', src, store, new DriftDetector(config), new ShadowEvaluator(config),
      new RollbackManager(store, config),
      (params) => {
        calls.push({ ...params });
        return { shd: shds[idx++]!, f1: 0.8 };
      },
    );
    expect(calls).toHaveLength(2);
    expect(calls[1]).toEqual({ alpha: 0.02 });
    expect(out.shd).toBe(9);
    expect(out.status).toBe('active');
  });
  it('keeps shadow params when evaluation is not ready during production', () => {
    const config = baseConfig();
    const store = new ProfileStore(config);
    const src = source('shadow-not-ready');
    const profile = store.getOrCreate('PC', src);
    profile.status = 'shadow-evaluating';
    profile.shadowParams = { alpha: 0.01 };
    profile.history = [entry(10, {}, true), entry(10, {}, true)];
    const initialParams = { ...profile.activeParams };

    const calls: Array<Record<string, number>> = [];
    const out = productionPipeline(
      'PC', src, store, new DriftDetector(config), new ShadowEvaluator(config),
      new RollbackManager(store, config),
      (params) => {
        calls.push({ ...params });
        return { shd: 10, f1: 0.5 };
      },
    );
    expect(calls).toHaveLength(2);
    expect(out.status).toBe('shadow-evaluating');
    expect(profile.shadowParams).toEqual({ alpha: 0.01 });
    expect(profile.activeParams).toEqual(initialParams);
  });
});

describe('autonomousPipeline', () => {
  function setup(config = baseConfig()) {
    const store = new ProfileStore(config);
    return {
      config,
      store,
      drift: new DriftDetector(config),
      shadow: new ShadowEvaluator(config),
      rollback: new RollbackManager(store, config),
      recovery: new StagedRecovery(),
      pool: new ParameterPool(5),
      transfer: new MetaTransfer(store),
    };
  }

  it('runs the healthy path and records results in pool and profile', () => {
    const ctx = setup();
    const src = source('healthy');
    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 8, f1: 0.85 }),
    );
    expect(out.shd).toBe(8);
    expect(out.stage).toBeNull();
    expect(ctx.pool.size).toBe(1);
    expect(ctx.store.getOrCreate('PC', src).history).toHaveLength(1);
  });

  it('applies ensemble recovery for stale profiles', () => {
    const ctx = setup();
    const src = source('ensemble');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'stale';
    ctx.pool.record({ alpha: 0.1 }, 1);
    ctx.pool.record({ alpha: 0.2 }, 0.5);
    ctx.pool.record({ alpha: 0.3 }, 0.25);

    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 8, f1: 0.85 }),
    );
    expect(out.stage).toBe('ensemble');
    const chosen = profile.activeParams.alpha;
    expect([0.1, 0.2, 0.3]).toContain(chosen);
  });

  it('applies retune recovery and invokes the retune callback', async () => {
    const ctx = setup();
    const src = source('retune');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'stale';
    ctx.pool.record({ alpha: 0.1 }, 1);
    // Drive recovery state into the retune stage; the next stale call stays in retune.
    for (let i = 0; i < 11; i++) ctx.recovery.escalate(profile, ctx.pool);

    let retuneCalls = 0;
    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 8, f1: 0.85 }),
      async () => { retuneCalls++; throw new Error('retune failed'); },
    );
    await Promise.resolve();
    expect(out.stage).toBe('retune');
    expect(retuneCalls).toBe(1);
    expect(profile.activeParams).toEqual(ctx.pool.best);
  });

  it('applies transfer recovery from the best matching source', () => {
    const ctx = setup();
    const src = source('transfer');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'stale';

    const donor = ctx.store.getOrCreate('PC', { ...source('donor'), sourceId: 'donor' });
    donor.status = 'active';
    donor.activeParams = { alpha: 0.07 };
    donor.history = [entry(2)];

    // Drive recovery state to transfer, then one more call returns transfer.
    for (let i = 0; i < 14; i++) ctx.recovery.escalate(profile, ctx.pool);

    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 8, f1: 0.85 }),
    );
    expect(out.stage).toBe('transfer');
    expect(profile.activeParams).toEqual({ alpha: 0.07 });
  });

  it('selects an ensemble candidate from a diverse pool on drift', () => {
    const ctx = setup({ ...baseConfig(), ksWindowSize: 10 });
    const src = source('drift-ensemble');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.history = [
      ...Array.from({ length: 10 }, () => entry(10)),
      ...Array.from({ length: 10 }, () => entry(20)),
    ];
    ctx.pool.record({ alpha: 0.1 }, 1);
    ctx.pool.record({ alpha: 0.2 }, 0.5);
    ctx.pool.record({ alpha: 0.3 }, 0.25);

    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 10, f1: 0.8 }),
    );
    expect(profile.status).toBe('active');
    expect(profile.activeParams).toEqual({ alpha: 0.2 });
    expect(out.stage).toBeNull();
  });

  it('marks profile retuning on drift when the pool is too small', () => {
    const ctx = setup({ ...baseConfig(), ksWindowSize: 10 });
    const src = source('drift-small');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.history = [
      ...Array.from({ length: 10 }, () => entry(10)),
      ...Array.from({ length: 10 }, () => entry(20)),
    ];
    ctx.pool.record({ alpha: 0.1 }, 1);

    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 10, f1: 0.8 }),
    );
    expect(profile.status).toBe('retuning');
    expect(out.stage).toBeNull();
  });

  it('evaluates shadow params before production and promotes them', () => {
    const ctx = setup();
    const src = source('shadow');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'shadow-evaluating';
    profile.shadowParams = { alpha: 0.01 };
    profile.history = [
      ...Array.from({ length: 5 }, () => entry(10, { alpha: 0.05 }, false)),
      ...Array.from({ length: 4 }, () => entry(1, { alpha: 0.01 }, true)),
    ];

    const calls: Array<Record<string, number>> = [];
    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      (params) => {
        calls.push({ ...params });
        return { shd: 1, f1: 0.9 };
      },
    );
    expect(calls).toHaveLength(2);
    expect(profile.status).toBe('canary-rollout');
    expect(out.shd).toBe(1);
  });

  it('rolls back and retries with restored params when SHD spikes', () => {
    const ctx = setup();
    const src = source('rollback');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'active';
    profile.activeParams = { alpha: 0.05 };
    profile.history = Array.from({ length: 6 }, (_, i) => entry(10, { alpha: i === 4 ? 0.02 : 0.05 }, false));

    const returns = [{ shd: 50, f1: 0.6 }, { shd: 9, f1: 0.9 }];
    let idx = 0;
    const calls: Array<Record<string, number>> = [];
    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      (params) => {
        calls.push({ ...params });
        const r = returns[idx++]!;
        return r;
      },
    );
    expect(calls).toHaveLength(2);
    expect(calls[1]).toEqual({ alpha: 0.02 });
    expect(out.shd).toBe(9);
    expect(ctx.pool.size).toBeGreaterThan(0);
  });

  it('clears recovery state when recent performance returns to baseline', () => {
    const ctx = setup();
    const src = source('recover');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'stale';
    profile.history = Array.from({ length: 6 }, () => entry(10));

    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 9, f1: 0.9 }),
    );
    expect(out.stage).toBeNull();
    expect(profile.status).toBe('active');
    // Recovery state was cleared, so a stale re-entry starts at ensemble again.
    profile.profileId = 'fresh-id';
    expect(ctx.recovery.escalate(profile, ctx.pool)).toBe('ensemble');
  });

  it('stays in ensemble recovery without clearing when SHD remains above baseline', () => {
    const ctx = setup();
    const src = source('recover-stalled');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'stale';
    profile.history = Array.from({ length: 6 }, () => entry(1));

    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 2, f1: 0.8 }),
    );
    expect(out.stage).toBe('ensemble');
    expect(profile.status).toBe('stale');
  });

  it('handles retune recovery without a callback or pool candidates', () => {
    const ctx = setup();
    const src = source('retune-empty');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'stale';
    const initialParams = { ...profile.activeParams };
    for (let i = 0; i < 11; i++) ctx.recovery.escalate(profile, ctx.pool);

    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 8, f1: 0.8 }),
    );
    expect(out.stage).toBe('retune');
    expect(profile.activeParams).toEqual(initialParams);
  });

  it('handles transfer recovery when no other active source exists', () => {
    const ctx = setup();
    const src = source('transfer-empty');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'stale';
    const initialParams = { ...profile.activeParams };
    for (let i = 0; i < 14; i++) ctx.recovery.escalate(profile, ctx.pool);

    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      () => ({ shd: 8, f1: 0.8 }),
    );
    expect(out.stage).toBe('transfer');
    expect(profile.activeParams).toEqual(initialParams);
  });

  it('keeps shadow params when evaluation is not ready in autonomous mode', () => {
    const ctx = setup();
    const src = source('shadow-wait');
    const profile = ctx.store.getOrCreate('PC', src);
    profile.status = 'shadow-evaluating';
    profile.shadowParams = { alpha: 0.01 };
    profile.history = [entry(10, {}, true), entry(10, {}, true)];

    const calls: Array<Record<string, number>> = [];
    const out = autonomousPipeline(
      'PC', src, ctx.store, ctx.drift, ctx.shadow, ctx.rollback,
      ctx.recovery, ctx.pool, ctx.transfer,
      (params) => {
        calls.push({ ...params });
        return { shd: 10, f1: 0.5 };
      },
    );
    expect(calls).toHaveLength(2);
    expect(out.status).toBe('shadow-evaluating');
    expect(profile.shadowParams).toEqual({ alpha: 0.01 });
  });
});

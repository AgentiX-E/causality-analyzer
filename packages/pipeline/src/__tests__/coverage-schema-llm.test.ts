/**
 * Additional coverage tests for metric semantic routing and LLM-enhanced
 * explanation helpers. Uses injected stub providers only.
 */
import { describe, it, expect, afterEach, vi } from 'vitest';
import {
  MetricSemanticParser,
  LLMMetricClassifier,
  ConfidenceCalibrator,
  MetricRouter,
  SelfEvolvingStrategy,
  classifyAllMetrics,
  datasetFingerprint,
  type MetricSemantic,
  type MetricContext,
  type CaseFeedback,
} from '../schema/metric-semantic.js';
import {
  proposeCausalGraph,
  generateHypotheses,
  fuseDomainKnowledge,
  applyDomainKnowledge,
  explainAnalysis,
  CausalDialogue,
  type GraphProposal,
  type AnalysisInput,
} from '../explain/llm-causal.js';
import {
  explainRCAWithLLM,
  explainSensitivityWithLLM,
  explainEstimateWithLLM,
} from '../explain/llm-explainer.js';
import { CausalGraph } from '../graph/causal-graph.js';
import type { LLMProvider, LLMRequest } from '../llm/provider.js';
import type { RCAResult } from '@agentix-e/causality-analyzer-core';

// ── Helpers ────────────────────────────────────────────────────────────

const ENV_KEYS = ['DEEPSEEK_API_KEY', 'ZHIPU_API_KEY', 'ZHIPUAI_API_KEY', 'OPENAI_API_KEY', 'LLM_API_KEY'];
const savedEnv = new Map<string, string | undefined>();

function clearEnv(): void {
  for (const key of ENV_KEYS) {
    if (!savedEnv.has(key)) savedEnv.set(key, process.env[key]);
    delete process.env[key];
  }
}

afterEach(() => {
  for (const [key, value] of savedEnv) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  savedEnv.clear();
});

interface StubProvider extends LLMProvider {
  calls: LLMRequest[];
}

function stubProvider(
  handler: (request: LLMRequest) => Promise<{ content: string }> | { content: string },
  configured = true,
  id = 'stub:model',
): StubProvider {
  const calls: LLMRequest[] = [];
  return {
    id,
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
}

function feedback(
  overrides: Partial<CaseFeedback> & { caseId: string },
): CaseFeedback {
  return {
    faultType: 'cpu',
    groundTruth: 'svc',
    predicted: 'svc',
    hitSource: 'bocpd',
    topRank: 1,
    metrics: { bocpdTop1: 'svc', cusumTop1: 'svc', ensembleTop1: 'svc' },
    ...overrides,
  };
}

function makeRcaResult(rootCauseNames: string[] = ['DB']): RCAResult {
  return {
    rootCauses: rootCauseNames.map((name, i) => ({
      name,
      score: 0.9 - i * 0.1,
      confidence: 0.8,
      rank: i + 1,
      evidence: [],
    })),
    paths: [],
  };
}

// ── MetricSemanticParser extras ────────────────────────────────────────

describe('MetricSemanticParser edge rules', () => {
  const parser = new MetricSemanticParser();

  it('disambiguates latency counters and error budgets', () => {
    expect(parser.classifyCategory('svc_latency_total')).toBe('traffic');
    expect(parser.classifyCategory('svc_latency_seconds')).toBe('latency');
    expect(parser.classifyCategory('svc_error_budget_burn')).toBe('saturation');
    expect(parser.classifyCategory('svc_error_count')).toBe('error');
    expect(parser.classifyCategory('mystery_signal')).toBeNull();
  });

  it('detects known naming structure and extracts cleaned services', () => {
    expect(parser.hasKnownStructure('svc_latency')).toBe(true);
    expect(parser.hasKnownStructure('svc.latency_total')).toBe(true);
    expect(parser.hasKnownStructure('singleword')).toBe(false);
    expect(parser.getAmbiguous(['svc_latency', 'mystery_signal'])).toEqual(['mystery_signal']);

    expect(parser.extractService('svc_latency{job="a"}')).toBe('svc');
    expect(parser.extractService('svc.latency.count')).toBe('svc');
    expect(parser.extractService('svc_requests_total')).toBe('svc');
  });

  it('classifies error-budget metrics as saturation in classify()', () => {
    const result = parser.classify(['svc_error_budget_burn']);
    expect(result.get('svc_error_budget_burn')).toMatchObject({
      category: 'saturation',
      service: 'svc',
      source: 'regex',
      confidence: 0.95,
    });
  });
});

// ── LLMMetricClassifier ────────────────────────────────────────────────

describe('LLMMetricClassifier', () => {
  it('exposes providerId and falls back when inputs are empty or unconfigured', async () => {
    const provider = stubProvider(() => ({ content: '{}' }), false, 'custom:id');
    const classifier = new LLMMetricClassifier({ provider });
    expect(classifier.providerId).toBe('custom:id');

    const empty = await classifier.classifyAmbiguous([]);
    expect(empty.size).toBe(0);
    expect(provider.calls).toHaveLength(0);

    const fallback = await classifier.classifyAmbiguous(['foo_bar', 'svc_latency']);
    expect(provider.calls).toHaveLength(0);
    expect(fallback.get('foo_bar')).toMatchObject({
      category: 'custom',
      service: 'foo',
      source: 'llm',
      confidence: 0.1,
    });
    expect(fallback.get('svc_latency')!.rationale).toContain('No LLM API key');
  });

  it('parses valid responses, clamps values, fills omissions and supports metrics alias', async () => {
    const response = [
      'Here is the response:',
      '```json',
      JSON.stringify({
        results: [
          { name: 'svc_latency', category: 'latency', service: 'svc', confidence: 1.5, rationale: 'high' },
          { name: 'svc_weird', category: 'not-a-category', confidence: -0.2 },
          { name: 'svc_defaults', category: 'error' },
          { category: 'latency', confidence: 0.9 },
          { name: 'svc_missing_cat' },
        ],
      }),
      '```',
    ].join('\n');
    const provider = stubProvider(() => ({ content: response }), true, 'p:m');
    const classifier = new LLMMetricClassifier({ provider });
    const out = await classifier.classifyAmbiguous([
      'svc_latency', 'svc_weird', 'svc_defaults', 'svc_unreported',
    ]);
    expect(out.get('svc_latency')).toMatchObject({
      category: 'latency', service: 'svc', confidence: 1, rationale: 'high', source: 'llm',
    });
    expect(out.get('svc_weird')).toMatchObject({
      category: 'custom', service: 'unknown', confidence: 0, rationale: 'LLM classified',
    });
    expect(out.get('svc_defaults')).toMatchObject({
      category: 'error', service: 'unknown', confidence: 0.7, rationale: 'LLM classified',
    });
    expect(out.get('svc_unreported')).toMatchObject({
      category: 'custom', service: 'unknown', confidence: 0.3,
      rationale: 'LLM did not classify this metric',
    });
    expect(out.has('svc_missing_cat')).toBe(false);

    // Provider request uses bounded maxTokens.
    expect(provider.calls[0]!.maxTokens).toBeLessThanOrEqual(4096);
  });

  it('accepts a metrics alias and prompts with context metadata', async () => {
    const content = JSON.stringify({
      metrics: [{ name: 'foo_bar', category: 'traffic', service: 'foo', confidence: 0.8 }],
    });
    const provider = stubProvider(() => ({ content }));
    const classifier = new LLMMetricClassifier({ provider });
    const context: MetricContext = {
      systemName: 'checkout',
      serviceNames: ['foo', 'bar'],
      valueSamples: { foo_bar: { mean: 1.234, std: 0.5 } },
    };
    const out = await classifier.classifyAmbiguous(['foo_bar'], context);
    expect(out.get('foo_bar')).toMatchObject({ category: 'traffic', service: 'foo', confidence: 0.8 });
    const prompt = provider.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(prompt).toContain('System: checkout');
    expect(prompt).toContain('Known services: foo, bar');
    expect(prompt).toContain('foo_bar: mean=1.23, std=0.50');

    // Empty context fields are omitted from the prompt.
    const minimalProvider = stubProvider(() => ({ content: '{"results":[]}' }));
    const minimal = new LLMMetricClassifier({ provider: minimalProvider });
    const minimalOut = await minimal.classifyAmbiguous(['foo_bar'], {
      serviceNames: [], valueSamples: {},
    });
    expect(minimalOut.get('foo_bar')!.category).toBe('custom');
    const minimalPrompt = minimalProvider.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(minimalPrompt).not.toContain('System:');
    expect(minimalPrompt).not.toContain('Known services:');
    expect(minimalPrompt).not.toContain('Value ranges');
  });

  it('falls back on malformed responses and provider failures', async () => {
    const invalid = new LLMMetricClassifier({
      provider: stubProvider(() => ({ content: 'not json at all' })),
    });
    const invalidOut = await invalid.classifyAmbiguous(['foo_bar']);
    expect(invalidOut.get('foo_bar')).toMatchObject({ category: 'custom', confidence: 0.3 });

    const throwing = new LLMMetricClassifier({
      provider: stubProvider(() => { throw new Error('network'); }),
    });
    const throwOut = await throwing.classifyAmbiguous(['foo_bar']);
    expect(throwOut.get('foo_bar')).toMatchObject({ category: 'custom', confidence: 0.1 });
  });

  it('defaults to empty classification lists when results and metrics are absent', async () => {
    const provider = stubProvider(() => ({ content: '{"unexpected":true}' }));
    const classifier = new LLMMetricClassifier({ provider });
    const out = await classifier.classifyAmbiguous(['foo_bar']);
    expect(out.get('foo_bar')).toMatchObject({
      category: 'custom', service: 'unknown', source: 'llm', confidence: 0.3,
    });
  });
});

// ── ConfidenceCalibrator ───────────────────────────────────────────────

describe('ConfidenceCalibrator conflict and penalty paths', () => {
  it('keeps regex outputs and calibrates LLM-only entries', () => {
    const regexResults = new Map<string, MetricSemantic>([
      ['svc_error_count', { category: 'error', service: 'svc', source: 'regex', confidence: 0.95 }],
    ]);
    const llmResults = new Map<string, MetricSemantic>([
      ['svc_error_count', { category: 'latency', service: 'svc', source: 'llm', confidence: 0.9 }],
      ['svc_error_budget', { category: 'latency', service: 'unknown', source: 'llm', confidence: 0.5, rationale: 'x' }],
      ['unknown_metric', { category: 'latency', service: 'other', source: 'llm', confidence: 0.9 }],
      ['bare_metric', { category: 'custom', service: 'unknown', source: 'llm', confidence: 0.5 }],
      ['trusted_metric', { category: 'latency', service: 'SVC', source: 'llm', confidence: 1.2 }],
    ]);

    const calibrator = new ConfidenceCalibrator();
    const out = calibrator.calibrate(regexResults, llmResults, ['svc']);

    // Regex entry wins and conflicts are skipped.
    expect(out.get('svc_error_count')).toMatchObject({ category: 'error', confidence: 0.95 });

    // Regex would classify error_budget as saturation → conflict penalty *0.6,
    // then drops below the 0.6 minimum and is demoted to custom.
    const budget = out.get('svc_error_budget')!;
    expect(budget.category).toBe('custom');
    expect(budget.confidence).toBeCloseTo(0.3, 5);
    expect(budget.rationale).toContain('[calibrated: low confidence]');

    // Unknown service with known services applies the *0.8 penalty but stays above threshold.
    const other = out.get('unknown_metric')!;
    expect(other.category).toBe('latency');
    expect(other.confidence).toBeCloseTo(0.72, 5);

    // No regex category and service is 'unknown': no service penalty, demoted on low confidence.
    const bare = out.get('bare_metric')!;
    expect(bare.category).toBe('custom');
    expect(bare.confidence).toBeCloseTo(0.5, 5);

    // Known service (case-insensitive) keeps confidence clamped at 1.
    const trusted = out.get('trusted_metric')!;
    expect(trusted.category).toBe('latency');
    expect(trusted.confidence).toBe(1);
  });
});

// ── MetricRouter aggregateBOCPD ────────────────────────────────────────

describe('MetricRouter.aggregateBOCPD', () => {
  it('groups latency/error series per service and ignores missing or other metrics', () => {
    const mapping = new Map<string, MetricSemantic>([
      ['svc_latency', { category: 'latency', service: 'svc', source: 'regex', confidence: 0.9 }],
      ['svc_error', { category: 'error', service: 'svc', source: 'regex', confidence: 0.9 }],
      ['svc_missing', { category: 'latency', service: 'svc', source: 'regex', confidence: 0.9 }],
      ['svc_cpu', { category: 'resource_cpu', service: 'svc', source: 'regex', confidence: 0.9 }],
      ['db_latency', { category: 'latency', service: 'db', source: 'regex', confidence: 0.9 }],
    ]);
    const metrics = new Map<string, number[]>([
      ['svc_latency', [1, 2, 3]],
      ['svc_error', [0, 1, 0]],
      ['svc_cpu', [5, 6, 7]],
      ['db_latency', [9, 9, 9]],
    ]);
    const router = new MetricRouter();
    const grouped = router.aggregateBOCPD(mapping, metrics);
    expect(grouped.get('svc')).toEqual([[1, 2, 3], [0, 1, 0]]);
    expect(grouped.get('db')).toEqual([[9, 9, 9]]);
    expect(grouped.get('svc')!.length).toBe(2);
  });
});

// ── SelfEvolvingStrategy ───────────────────────────────────────────────

describe('SelfEvolvingStrategy adaptation and review', () => {
  it('adapts weight profiles with topology/log hits and logs changes', () => {
    const strategy = new SelfEvolvingStrategy({ provider: stubProvider(() => ({ content: '{}' })) });
    for (let i = 0; i < 100; i++) {
      const hitSource: CaseFeedback['hitSource'] =
        i < 60 ? 'cusum' : i < 80 ? 'bocpd' : i < 90 ? 'topology' : i < 95 ? 'log' : 'ensemble';
      strategy.recordFeedback(feedback({ caseId: `c${i}`, hitSource, topRank: i % 3 === 0 ? 2 : 1 }));
    }
    expect(strategy.totalFeedback).toBe(100);
    const profile = strategy.getProfile('cpu');
    expect(profile.preferredPrimary).toBe('cusum');
    expect(profile.cusumWeight).toBeCloseTo(60 / 95, 5);
    expect(profile.bocpdWeight).toBeCloseTo(20 / 95, 5);
    expect(profile.topologyWeight).toBeCloseTo(10 / 95, 5);
    expect(profile.logErrorWeight).toBeCloseTo(5 / 95, 5);
    expect(strategy.history).toHaveLength(1);
    expect(strategy.history[0]!.reason).toContain('bocpd=20, cusum=60, topology=10, log=5');
  });

  it('skips adaptation when weights match defaults or evidence is insignificant', () => {
    const strategy = new SelfEvolvingStrategy();
    const sources: CaseFeedback['hitSource'][] = [
      ...Array.from({ length: 35 }, () => 'bocpd' as const),
      ...Array.from({ length: 35 }, () => 'cusum' as const),
      ...Array.from({ length: 20 }, () => 'topology' as const),
      ...Array.from({ length: 10 }, () => 'log' as const),
    ];
    sources.forEach((hitSource, i) => strategy.recordFeedback(feedback({ caseId: `m${i}`, faultType: 'mem', hitSource })));
    expect(strategy.history).toHaveLength(0);
    expect(strategy.getProfile('mem').bocpdWeight).toBe(0.35);

    // Unanimous hits still adapt regardless of topRank; valid length >= 5 is enough.
    const small = new SelfEvolvingStrategy();
    for (let i = 0; i < 100; i++) {
      small.recordFeedback(feedback({ caseId: `s${i}`, faultType: 'tiny', hitSource: 'cusum', topRank: 0 }));
    }
    expect(small.getProfile('tiny').cusumWeight).toBe(1);
    expect(small.getProfile('tiny').preferredPrimary).toBe('cusum');
  });

  it('compacts the adaptation log to the last 100 entries', () => {
    const strategy = new SelfEvolvingStrategy();
    for (let batch = 0; batch < 101; batch++) {
      for (let i = 0; i < 100; i++) {
        strategy.recordFeedback(feedback({
          caseId: `b${batch}-${i}`,
          faultType: `fault-${batch}`,
          hitSource: i < 90 ? 'cusum' : 'bocpd',
        }));
      }
    }
    const history = strategy.history;
    expect(history).toHaveLength(100);
    expect(history[0]!.trigger).toContain('fault-1');
    expect(history[99]!.trigger).toContain('fault-100');
  });

  it('reviewWithLLM requires configured provider and enough feedback', async () => {
    const unconfigured = new SelfEvolvingStrategy({ provider: stubProvider(() => ({ content: '{}' }), false) });
    for (let i = 0; i < 100; i++) unconfigured.recordFeedback(feedback({ caseId: `u${i}` }));
    expect(await unconfigured.reviewWithLLM()).toBeNull();

    const noDataProvider = stubProvider(() => ({ content: '{"reason":"ok"}' }));
    const noData = new SelfEvolvingStrategy({ provider: noDataProvider });
    expect(await noData.reviewWithLLM()).toBeNull();
    expect(noDataProvider.calls).toHaveLength(0);
  });

  it('reviews aggregate statistics through the provider and handles parse failures', async () => {
    const provider = stubProvider(() => ({
      content: 'Here: {"profiles":{},"reason":"Re-weight both detectors"}',
    }));
    const strategy = new SelfEvolvingStrategy({ provider });
    for (let i = 0; i < 100; i++) {
      const hitSource: CaseFeedback['hitSource'] =
        i % 10 === 0 ? 'topology' : i % 3 === 0 ? 'cusum' : 'bocpd';
      strategy.recordFeedback(feedback({
        caseId: `r${i}`,
        faultType: i < 70 ? 'cpu' : 'mem',
        hitSource,
        topRank: i % 11 === 0 ? 0 : i % 2 === 0 ? 1 : 2,
      }));
    }
    expect(await strategy.reviewWithLLM()).toBe('Re-weight both detectors');
    const prompt = provider.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(prompt).toContain('Recent 100 cases');
    expect(prompt).toContain('cpu: Top-1=');
    expect(prompt).toContain('bocpd=');
    expect(prompt).toContain('Current profiles');
    expect(provider.calls[0]!.json).toBe(true);

    const noReason = new SelfEvolvingStrategy({
      provider: stubProvider(() => ({ content: '{"profiles":{}}' })),
    });
    for (let i = 0; i < 100; i++) noReason.recordFeedback(feedback({ caseId: `n${i}` }));
    expect(await noReason.reviewWithLLM()).toBe('LLM review completed');

    const malformed = new SelfEvolvingStrategy({
      provider: stubProvider(() => ({ content: 'not json' })),
    });
    for (let i = 0; i < 100; i++) malformed.recordFeedback(feedback({ caseId: `x${i}` }));
    expect(await malformed.reviewWithLLM()).toBe('LLM review completed');

    const throwing = new SelfEvolvingStrategy({
      provider: stubProvider(() => { throw new Error('boom'); }),
    });
    for (let i = 0; i < 100; i++) throwing.recordFeedback(feedback({ caseId: `e${i}` }));
    expect(await throwing.reviewWithLLM()).toBeNull();

    // All zero topRank entries produce zero overall Top-1 and no per-fault stats.
    const zeroProvider = stubProvider(() => ({ content: '{"reason":"zero"}' }));
    const zero = new SelfEvolvingStrategy({ provider: zeroProvider });
    for (let i = 0; i < 100; i++) {
      zero.recordFeedback(feedback({ caseId: `z${i}`, topRank: 0, hitSource: 'cusum' }));
    }
    expect(await zero.reviewWithLLM()).toBe('zero');
    const zeroPrompt = zeroProvider.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(zeroPrompt).toContain('overall Top-1: 0.0%');
  });

  it('handles unknown hit sources by falling back to the total guard', () => {
    const strategy = new SelfEvolvingStrategy();
    for (let i = 0; i < 100; i++) {
      strategy.recordFeedback(feedback({
        caseId: `u${i}`,
        faultType: 'mystery',
        hitSource: 'unknown-source' as CaseFeedback['hitSource'],
      }));
    }
    const profile = strategy.getProfile('mystery');
    expect(profile.bocpdWeight).toBe(0);
    expect(profile.cusumWeight).toBe(0);
    expect(profile.topologyWeight).toBe(0);
    expect(profile.logErrorWeight).toBe(0);
    expect(profile.preferredPrimary).toBe('bocpd');
    expect(strategy.history).toHaveLength(1);
    expect(strategy.history[0]!.reason).toContain('bocpd=0, cusum=0, topology=0, log=0');
  });

  it('rejects empty cross-validation case sets', () => {
    const strategy = new SelfEvolvingStrategy();
    const validate = (strategy as unknown as {
      validateChange(
        oldProfile: ReturnType<SelfEvolvingStrategy['getProfile']>,
        newProfile: ReturnType<SelfEvolvingStrategy['getProfile']>,
        cases: CaseFeedback[],
      ): boolean;
    }).validateChange.bind(strategy);
    const oldProfile = strategy.getProfile('cpu');
    expect(validate(oldProfile, { ...oldProfile, bocpdWeight: 1 }, [])).toBe(false);
  });
});

// ── classifyAllMetrics / fingerprint ───────────────────────────────────

describe('classifyAllMetrics paths', () => {
  it('skips the LLM phase when all metrics are unambiguous', async () => {
    clearEnv();
    const out = await classifyAllMetrics(['svc_latency', 'svc_cpu_usage'], { serviceNames: ['svc'], valueSamples: {} });
    expect(out.get('svc_latency')).toMatchObject({ category: 'latency', source: 'regex' });
    expect(out.get('svc_cpu_usage')).toMatchObject({ category: 'resource_cpu', source: 'regex' });
  });

  it('uses fallback classification for ambiguous metrics without credentials', async () => {
    clearEnv();
    const out = await classifyAllMetrics(['svc_latency', 'mystery_signal'], { serviceNames: ['svc'], valueSamples: {} });
    expect(out.get('svc_latency')!.source).toBe('regex');
    const fallback = out.get('mystery_signal')!;
    expect(fallback).toMatchObject({ category: 'custom', source: 'llm' });
    expect(fallback.confidence).toBeCloseTo(0.08, 5);
  });

  it('calibrates without a context argument', async () => {
    clearEnv();
    const out = await classifyAllMetrics(['svc_latency']);
    expect(out.get('svc_latency')).toMatchObject({ category: 'latency', source: 'regex' });
  });

  it('uses an explicit API key for ambiguous metrics via fetch', async () => {
    clearEnv();
    const payload = {
      model: 'mock-model',
      choices: [{
        message: {
          content: JSON.stringify({
            results: [{ name: 'mystery_signal', category: 'latency', service: 'svc', confidence: 0.9 }],
          }),
        },
        finish_reason: 'stop',
      }],
      usage: { prompt_tokens: 2, completion_tokens: 2, total_tokens: 4 },
    };
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue({
      ok: true,
      status: 200,
      json: async () => payload,
      text: async () => JSON.stringify(payload),
    } as unknown as Response);
    try {
      const out = await classifyAllMetrics(['mystery_signal'], { serviceNames: ['svc'], valueSamples: {} }, 'test-key');
      expect(out.get('mystery_signal')).toMatchObject({
        category: 'latency', service: 'svc', source: 'llm', confidence: 0.9,
      });
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it('fingerprints are order independent for services as well', () => {
    expect(datasetFingerprint(['b', 'a'], ['s2', 's1'])).toBe(datasetFingerprint(['a', 'b'], ['s1', 's2']));
  });
});

// ── llm-causal: graph proposal parsing ─────────────────────────────────

describe('proposeCausalGraph parsing and fallbacks', () => {
  it('parses edges with defaults and clamps confidence', async () => {
    const payload = {
      edges: [
        { source: 'A', target: 'B', confidence: 2, rationale: 'strong' },
        { source: 'B', target: 'C', confidence: -1 },
        {},
      ],
    };
    const provider = stubProvider(() => ({ content: `prefix ${JSON.stringify(payload)} suffix` }));
    const proposal = await proposeCausalGraph('A drives B drives C', ['A', 'B', 'C'], { provider });
    expect(proposal).not.toBeNull();
    expect(proposal!.edges).toEqual([
      { source: 'A', target: 'B', confidence: 1, rationale: 'strong' },
      { source: 'B', target: 'C', confidence: 0, rationale: '' },
      { source: 'unknown', target: 'unknown', confidence: 0.5, rationale: '' },
    ]);
    expect(proposal!.rootNodes).toEqual([]);
    expect(proposal!.leafNodes).toEqual([]);
    expect(proposal!.rawResponse).toContain('prefix');
    const userPrompt = provider.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(userPrompt).toContain('Known variables: A, B, C');
  });

  it('returns null when the provider is unavailable or fails, and falls back on invalid JSON', async () => {
    const unconfigured = stubProvider(() => ({ content: '{}' }), false);
    expect(await proposeCausalGraph('desc', undefined, { provider: unconfigured })).toBeNull();

    const failing = stubProvider(() => { throw new Error('timeout'); });
    expect(await proposeCausalGraph('desc', undefined, { provider: failing })).toBeNull();

    const invalid = stubProvider(() => ({ content: 'no json object here' }));
    const fallback = await proposeCausalGraph('desc', undefined, { provider: invalid });
    expect(fallback).toEqual({
      edges: [],
      rootNodes: [],
      leafNodes: [],
      rawResponse: 'no json object here',
    });
    const userPrompt = invalid.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(userPrompt).not.toContain('Known variables');

    const malformedJson = stubProvider(() => ({ content: '{edges: [broken]' }));
    const malformed = await proposeCausalGraph('desc', undefined, { provider: malformedJson });
    expect(malformed!.edges).toEqual([]);
  });

  it('generateHypotheses includes optional context and sends variables', async () => {
    const provider = stubProvider(() => ({ content: '{"edges":[],"rootNodes":[],"leafNodes":[]}' }));
    const withCtx = await generateHypotheses(['CPU', 'Latency'], 'IT ops', { provider });
    expect(withCtx).not.toBeNull();
    const ctxPrompt = provider.calls[0]!.messages.find(m => m.role === 'user')!.content;
    expect(ctxPrompt).toContain('Domain context: IT ops');
    expect(ctxPrompt).toContain('Variables: CPU, Latency');

    const withoutCtx = await generateHypotheses(['CPU'], undefined, { provider });
    expect(withoutCtx).not.toBeNull();
    const plainPrompt = provider.calls[1]!.messages.find(m => m.role === 'user')!.content;
    expect(plainPrompt).not.toContain('Domain context:');
  });

  it('defaults missing edge and node arrays to empty collections', async () => {
    const provider = stubProvider(() => ({ content: '{}' }));
    const proposal = await proposeCausalGraph('A causes B', ['A', 'B'], { provider });
    expect(proposal).not.toBeNull();
    expect(proposal!.edges).toEqual([]);
    expect(proposal!.rootNodes).toEqual([]);
    expect(proposal!.leafNodes).toEqual([]);
    expect(proposal!.rawResponse).toContain('{}');
  });
});

// ── llm-causal: fusion ─────────────────────────────────────────────────

describe('fuseDomainKnowledge merge branches', () => {
  it('produces an empty knowledge object when there is nothing to merge', () => {
    const empty: GraphProposal = { edges: [], rootNodes: [], leafNodes: [], rawResponse: '' };
    const fused = fuseDomainKnowledge(empty);
    expect(fused.domainKnowledge).toEqual({});
    expect(fused.llmEdges).toEqual([]);
    expect(fused.conflicts).toEqual([]);
  });

  it('merges requires/forbids/roots/leaves and reports conflicts', () => {
    const proposal: GraphProposal = {
      edges: [
        { source: 'A', target: 'B', confidence: 0.9, rationale: 'conflict' },
        { source: 'C', target: 'D', confidence: 0.8, rationale: 'ok' },
        { source: 'E', target: 'F', confidence: 0.5, rationale: 'weak' },
      ],
      rootNodes: ['A', 'C'],
      leafNodes: ['B', 'D'],
      rawResponse: '',
    };
    const existing = {
      forbids: [['A', 'B']] as ReadonlyArray<readonly [string, string]>,
      requires: [['X', 'Y'], ['C', 'D']] as ReadonlyArray<readonly [string, string]>,
      rootNodes: ['C'] as ReadonlyArray<string>,
      leafNodes: ['Z'] as ReadonlyArray<string>,
    };
    const fused = fuseDomainKnowledge(proposal, existing);
    expect(fused.conflicts).toEqual([
      { edge: ['A', 'B'], reason: 'Conflicts with existing forbid constraint: conflict' },
    ]);
    expect(fused.llmEdges).toEqual([['C', 'D']]);
    expect(fused.domainKnowledge.forbids).toEqual([['A', 'B']]);
    expect(fused.domainKnowledge.requires).toEqual([['X', 'Y'], ['C', 'D']]);
    expect(fused.domainKnowledge.rootNodes).toEqual(['C', 'A']);
    expect(fused.domainKnowledge.leafNodes).toEqual(['Z', 'B', 'D']);
  });

  it('applies fused knowledge to a graph', () => {
    const graph = new CausalGraph(['A', 'B', 'C']);
    graph.addEdge('A', 'B');
    applyDomainKnowledge(graph, {
      forbids: [['A', 'B']],
      requires: [['B', 'C']],
    });
    expect(graph.hasEdge('A', 'B')).toBe(false);
    expect(graph.hasEdge('B', 'C')).toBe(true);
  });
});

// ── llm-causal: explainAnalysis ────────────────────────────────────────

describe('explainAnalysis branches', () => {
  it('falls back for incomplete RCA, sensitivity and estimate inputs', async () => {
    const provider = stubProvider(() => ({ content: 'unused' }), false);
    const rca = await explainAnalysis({ type: 'rca', rcaResult: makeRcaResult() }, { provider });
    expect(rca.summary).toBe('rca analysis completed');
    expect(rca.llmEnhanced).toBe(false);
    expect(rca.data).toMatchObject({ type: 'rca' });

    const sens = await explainAnalysis({ type: 'sensitivity', eValue: 2 }, { provider });
    expect(sens.summary).toBe('sensitivity analysis completed');

    const est = await explainAnalysis({ type: 'estimate', ate: 1 }, { provider });
    expect(est.summary).toBe('estimate analysis completed');
  });

  it('routes complete analyses through the LLM explainers', async () => {
    const provider = stubProvider(() => ({ content: 'AI summary line\nAI reasoning' }));
    const rca = await explainAnalysis({
      type: 'rca',
      rcaResult: makeRcaResult(['DB', 'API']),
      rcaMethod: 'HT',
      nodeCount: 4,
    }, { provider });
    expect(rca.llmEnhanced).toBe(true);
    expect(rca.type).toBe('rca');
    expect(rca.data).toEqual({ rootCauses: ['DB', 'API'] });
    expect(rca.recommendations.length).toBeGreaterThan(0);

    const sens = await explainAnalysis({
      type: 'sensitivity',
      eValue: 2.2,
      partialR2: 0.3,
      robustnessValue: 0.8,
    }, { provider });
    expect(sens.llmEnhanced).toBe(true);
    expect(sens.data).toEqual({ eValue: 2.2, partialR2: 0.3, robustnessValue: 0.8 });

    const est = await explainAnalysis({
      type: 'estimate',
      estimateMethod: 'Backdoor',
      ate: 1.2,
      se: 0.2,
    }, { provider });
    expect(est.llmEnhanced).toBe(true);
    expect(est.data).toEqual({ method: 'Backdoor', ate: 1.2, se: 0.2 });
  });

  it('explains graph and refutation inputs including defaulted fields', async () => {
    const graph = await explainAnalysis({ type: 'graph' });
    expect(graph.summary).toContain('?');
    expect(graph.interpretation).toContain('causal discovery');
    expect(graph.interpretation).toContain('N');

    const robust = await explainAnalysis({
      type: 'refutation',
      refutationVerdict: 'robust',
      robustFraction: 0.75,
    });
    expect(robust.summary).toContain('robust');
    expect(robust.interpretation).toContain('75%');
    expect(robust.recommendations).toContain('trustworthy');

    const failed = await explainAnalysis({
      type: 'refutation',
      refutationVerdict: 'failed',
    });
    expect(failed.summary).toContain('0/7 robust');
    expect(failed.interpretation).toContain('0%');
    expect(failed.interpretation).toContain('failed');
    expect(failed.recommendations).toContain('unreliable');

    const bare = await explainAnalysis({ type: 'refutation' });
    expect(bare.summary).toContain('unknown');
    expect(bare.summary).toContain('0/7 robust');
    expect(bare.interpretation).toContain('failed');
    expect(bare.interpretation).toContain('0%');
  });

  it('default route falls back to a graph explanation for unknown types', async () => {
    const result = await explainAnalysis({ type: 'legacy' as AnalysisInput['type'] });
    expect(result.type).toBe('graph');
    expect(result.summary).toBe('graph analysis completed');
    expect(result.llmEnhanced).toBe(false);
  });
});

// ── llm-causal: dialogue ───────────────────────────────────────────────

describe('CausalDialogue with injected providers', () => {
  it('sends messages, appends assistant responses and resets history', async () => {
    const provider = stubProvider(() => ({ content: 'CPU causes latency.' }));
    const dialogue = new CausalDialogue({ provider });
    expect(dialogue.isAvailable()).toBe(true);
    expect(await dialogue.send('What causes latency?')).toBe('CPU causes latency.');
    const history = dialogue.getHistory();
    expect(history.map(m => m.role)).toEqual(['system', 'user', 'assistant']);
    expect(history[2]!.content).toBe('CPU causes latency.');

    dialogue.reset();
    expect(dialogue.getHistory()).toHaveLength(1);
    expect(dialogue.getHistory()[0]!.role).toBe('system');
  });

  it('records user messages but not assistant errors when the provider fails', async () => {
    const provider = stubProvider(() => { throw new Error('offline'); });
    const dialogue = new CausalDialogue({ provider });
    expect(await dialogue.send('hello')).toBeNull();
    expect(dialogue.getHistory().map(m => m.role)).toEqual(['system', 'user']);
  });

  it('resets to an empty history when no system message is present', () => {
    const dialogue = new CausalDialogue({ provider: stubProvider(() => ({ content: 'x' })) });
    (dialogue as unknown as { history: unknown[] }).history = [];
    dialogue.reset();
    expect(dialogue.getHistory()).toEqual([]);
  });
});

// ── llm-explainer ──────────────────────────────────────────────────────

describe('LLM explainer fallback paths', () => {
  it('falls back to the template when RCA has no root causes', async () => {
    const provider = stubProvider(() => ({ content: 'unused' }));
    const result = await explainRCAWithLLM(makeRcaResult([]), 'HT', 2, { provider });
    expect(result.summary).toBe('No root causes were identified.');
    expect(provider.calls).toHaveLength(0);
  });

  it('handles a provider that becomes unconfigured between guard and call', async () => {
    let reads = 0;
    const flaky: LLMProvider = {
      id: 'flaky:x',
      provider: 'flaky',
      model: 'x',
      get isConfigured() {
        reads++;
        return reads === 1;
      },
      chat: async () => ({
        content: 'unused',
        model: 'x',
        provider: 'flaky',
        usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 },
      }),
    };
    const result = await explainRCAWithLLM(makeRcaResult(), 'HT', 3, { provider: flaky });
    expect(reads).toBeGreaterThanOrEqual(2);
    expect(result.summary).toBeTruthy();
    expect(result.reasoning).toContain('HT');
  });

  it('falls back to deterministic templates when the provider errors', async () => {
    const failing = stubProvider(() => { throw new Error('down'); });
    const rca = await explainRCAWithLLM(makeRcaResult(), 'HT', 2, { provider: failing });
    expect(rca.summary).toBeTruthy();
    expect(rca.ranking[0]!.name).toBe('DB');

    const sens = await explainSensitivityWithLLM(2.5, 0.2, 0.7, 1.1, { provider: failing });
    expect(sens.summary).toContain('E-value = 2.500');

    const est = await explainEstimateWithLLM('Backdoor', 1.5, 0.2, ['C'], { provider: failing });
    expect(est.summary).toContain('ATE = 1.5000');
  });

  it('produces deterministic sensitivity fallbacks across robustness bands', async () => {
    const off = stubProvider(() => ({ content: 'unused' }), false);
    const strong = await explainSensitivityWithLLM(2.5, 0.4, 0.2, 1, { provider: off });
    expect(strong.interpretation).toContain('Strong robustness');
    expect(strong.actionableAdvice).toContain('reasonably robust');

    const moderate = await explainSensitivityWithLLM(1.6, 0.4, 0.2, 1, { provider: off });
    expect(moderate.interpretation).toContain('Moderate robustness');

    const low = await explainSensitivityWithLLM(1.1, 0.4, 0.2, 1, { provider: off });
    expect(low.interpretation).toContain('Low robustness');
    expect(low.actionableAdvice).toContain('additional data');
  });

  it('produces deterministic estimate fallbacks for significant and null effects', async () => {
    const off = stubProvider(() => ({ content: 'unused' }), false);
    const significant = await explainEstimateWithLLM('Backdoor', 2, 0.5, ['C', 'D'], { provider: off });
    expect(significant.summary).toContain('significant');
    expect(significant.interpretation).toContain('at the 95% level');
    expect(significant.confidenceStatement).toContain('2 variable(s)');

    const notSignificant = await explainEstimateWithLLM('IV', 0.1, 1, [], { provider: off });
    expect(notSignificant.summary).toContain('not significant');
  });

  it('interprets LLM sensitivity and estimate responses', async () => {
    const provider = stubProvider(() => ({ content: 'First summary line\nSecond detail line' }));
    const sensRobust = await explainSensitivityWithLLM(2.0, 0.3, 0.5, 1.2, { provider });
    expect(sensRobust.summary).toBe('First summary line');
    expect(sensRobust.interpretation).toContain('Second detail line');
    expect(sensRobust.actionableAdvice).toContain('Estimate is robust');

    const sensWeak = await explainSensitivityWithLLM(1.0, 0.3, 0.5, 1.2, { provider });
    expect(sensWeak.actionableAdvice).toContain('Collect more confounder data');

    const estimate = await explainEstimateWithLLM('Backdoor', 1.5, 0.2, ['C'], { provider });
    expect(estimate.summary).toBe('First summary line');
    expect(estimate.interpretation).toContain('Second detail line');
    expect(estimate.confidenceStatement).toContain('Backdoor');
  });

  it('uses the non-significant fallback when a configured provider fails for a null estimate', async () => {
    const failing = stubProvider(() => { throw new Error('down'); });
    const result = await explainEstimateWithLLM('IV', 0.1, 1, [], { provider: failing });
    expect(result.summary).toContain('not significant');
    expect(result.confidenceStatement).toContain('0 variable(s)');
  });

  it('extracts RCA sections, confidence levels and fallback reasoning', async () => {
    const highProvider = stubProvider(() => ({ content: '1. Summary line\n2. Reasoning line\nhigh confidence' }));
    const high = await explainRCAWithLLM(makeRcaResult(['DB', 'API']), 'HT', 2, { provider: highProvider });
    expect(high.confidence).toBe('high');
    expect(high.summary).toBe('1. Summary line\n2. Reasoning line\nhigh confidence');
    expect(high.ranking).toHaveLength(2);
    expect(high.ranking[0]!.interpretation).toContain('ranked #1');

    const lowProvider = stubProvider(() => ({ content: '1. Summary\nlow confidence caveat' }));
    const low = await explainRCAWithLLM(makeRcaResult(), 'HT', 2, { provider: lowProvider });
    expect(low.confidence).toBe('low');

    const plainProvider = stubProvider(() => ({ content: 'plain text without markers' }));
    const plain = await explainRCAWithLLM(makeRcaResult(), 'HT', 2, { provider: plainProvider });
    expect(plain.confidence).toBe('medium');
    expect(plain.reasoning).toBe('plain text without markers');
  });

  it('extracts hyphen and numbered sections in RCA responses', async () => {
    const hyphenProvider = stubProvider(() => ({ content: '- Bullet summary\ncontinuation' }));
    const hyphen = await explainRCAWithLLM(makeRcaResult(), 'HT', 2, { provider: hyphenProvider });
    expect(hyphen.summary).toContain('Bullet summary');

    const numberedProvider = stubProvider(() => ({ content: 'Introduction\n2. Second section\nmore' }));
    const numbered = await explainRCAWithLLM(makeRcaResult(), 'HT', 2, { provider: numberedProvider });
    expect(numbered.summary).toContain('Second section');
  });
});

/**
 * LLM / Embedding provider abstraction tests.
 *
 * Verifies provider resolution from config and environment, request/response
 * translation, error taxonomy, retry policy, token metering and caching,
 * embedding provider behavior, and injection into higher-level explainers.
 *
 * Network calls are routed through the injected `fetchImpl` port, so no
 * live API key or network access is required.
 *
 * @packageDocumentation
 */

import { describe, it, expect, afterEach } from 'vitest';
import {
  OpenAICompatibleLLMProvider,
  OpenAICompatibleEmbeddingProvider,
  MeteredLLMProvider,
  CachingLLMProvider,
  LLMError,
  createLLMProvider,
  createEmbeddingProvider,
  resolveLLMConfig,
  resolveLLMProvider,
  detectLLMProvider,
  toProviderConfig,
} from '../llm/provider.js';
import type { LLMProvider, LLMRequest, LLMResponse } from '../llm/provider.js';
import { explainRCAWithLLM, explainSensitivityWithLLM, explainEstimateWithLLM } from '../explain/llm-explainer.js';
import { explainAnalysis } from '../explain/llm-causal.js';
import { RCAgent } from '../agent/rca-agent.js';
import type { RCAResult } from '@agentix-e/causality-analyzer-core';

// ── Env helpers ─────────────────────────────────────────────────────────

const ENV_KEYS = [
  'DEEPSEEK_API_KEY', 'DEEPSEEK_MODEL', 'DEEPSEEK_BASE_URL',
  'ZHIPU_API_KEY', 'ZHIPUAI_API_KEY', 'ZHIPU_MODEL', 'ZHIPU_BASE_URL',
  'OPENAI_API_KEY', 'LLM_API_KEY', 'LLM_MODEL', 'LLM_BASE_URL',
  'ZHIPU_EMBEDDING_API_KEY', 'ZHIPU_EMBEDDING_MODEL', 'ZHIPU_EMBEDDING_BASE_URL',
  'EMBEDDING_MODEL', 'EMBEDDING_BASE_URL',
];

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

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function completion(content: string, extras: Record<string, unknown> = {}): Response {
  return jsonResponse({
    model: 'served-model',
    choices: [{ message: { content }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 12, completion_tokens: 8, total_tokens: 20 },
    ...extras,
  });
}

// ── Resolution ──────────────────────────────────────────────────────────

describe('provider resolution', () => {
  it('auto-detects providers from environment keys in priority order', () => {
    clearEnv();
    expect(detectLLMProvider()).toBe('openai-compatible');
    process.env['ZHIPU_API_KEY'] = 'z-key';
    expect(detectLLMProvider()).toBe('zhipu');
    process.env['DEEPSEEK_API_KEY'] = 'd-key';
    expect(detectLLMProvider()).toBe('deepseek');
  });

  it('resolves DeepSeek defaults', () => {
    clearEnv();
    process.env['DEEPSEEK_API_KEY'] = 'd-key';
    const cfg = resolveLLMConfig();
    expect(cfg.provider).toBe('deepseek');
    expect(cfg.apiKey).toBe('d-key');
    expect(cfg.baseUrl).toBe('https://api.deepseek.com/v1');
    expect(cfg.model).toBe('deepseek-chat');
    expect(cfg.tier).toBe('weak');
    expect(cfg.temperature).toBe(0);
    expect(cfg.maxTokens).toBe(1024);
    expect(cfg.timeoutMs).toBe(30000);
    expect(cfg.maxRetries).toBe(2);
  });

  it('resolves strong-tier models and env overrides', () => {
    clearEnv();
    const cfg = resolveLLMConfig({ provider: 'deepseek', apiKey: 'k', tier: 'strong' });
    expect(cfg.model).toBe('deepseek-reasoner');
    process.env['ZHIPU_API_KEY'] = 'z';
    process.env['ZHIPU_MODEL'] = 'glm-4.6';
    process.env['ZHIPU_BASE_URL'] = 'https://example.test/v4/';
    const zhipu = resolveLLMConfig({ provider: 'zhipu' });
    expect(zhipu.apiKey).toBe('z');
    expect(zhipu.model).toBe('glm-4.6');
    expect(zhipu.baseUrl).toBe('https://example.test/v4');
    expect(resolveLLMConfig({ provider: 'zhipu', model: 'explicit' }).model).toBe('explicit');
  });

  it('falls back to secondary Zhipu env key and OpenAI-compatible presets', () => {
    clearEnv();
    process.env['ZHIPUAI_API_KEY'] = 'legacy-z';
    expect(resolveLLMConfig({ provider: 'zhipu' }).apiKey).toBe('legacy-z');

    process.env['OPENAI_API_KEY'] = 'o-key';
    process.env['LLM_MODEL'] = 'custom-model';
    process.env['LLM_BASE_URL'] = 'https://llm.test/v1';
    const cfg = resolveLLMConfig({ provider: 'openai-compatible', tier: 'strong' });
    expect(cfg.apiKey).toBe('o-key');
    expect(cfg.model).toBe('custom-model');
    expect(cfg.baseUrl).toBe('https://llm.test/v1');
    expect(cfg.headers).toEqual({});
    expect(cfg.extraBody).toEqual({});
  });

  it('resolveLLMProvider honors injected providers and legacy fields', () => {
    clearEnv();
    const injected: LLMProvider = {
      id: 'custom:x', provider: 'custom', model: 'x', isConfigured: true,
      chat: async () => ({ content: 'ok', model: 'x', provider: 'custom', usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 } }),
    };
    expect(resolveLLMProvider(injected, {})).toBe(injected);
    process.env['DEEPSEEK_API_KEY'] = 'env-key';
    const built = resolveLLMProvider(undefined, { apiKey: 'k', model: 'm', baseUrl: 'https://x.test/v1', tier: 'strong', reasoning: true });
    expect(built.provider).toBe('deepseek');
    expect(built.model).toBe('m');
    const reasoningOnly = resolveLLMProvider(undefined, { apiKey: 'k', reasoning: true });
    expect(reasoningOnly.model).toBe('deepseek-reasoner');
  });

  it('toProviderConfig drops undefined fields', () => {
    const cfg = toProviderConfig({ apiKey: undefined, model: 'm', baseUrl: undefined, timeoutMs: 5, maxTokens: undefined, temperature: 0.1 });
    expect(cfg).toEqual({ model: 'm', timeoutMs: 5, temperature: 0.1 });
  });
});

// ── Chat provider ───────────────────────────────────────────────────────

describe('OpenAICompatibleLLMProvider.chat', () => {
  it('parses content, usage, model, finish reason and reasoning content', async () => {
    const calls: Array<{ url: string; init: RequestInit }> = [];
    const provider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'test-key',
      baseUrl: 'https://api.test/v1',
      model: 'deepseek-chat',
      fetchImpl: async (url, init) => {
        calls.push({ url: String(url), init });
        return jsonResponse({
          model: 'deepseek-chat',
          choices: [{ message: { content: '{"a":1}', reasoning_content: 'thinking...' }, finish_reason: 'stop' }],
          usage: { prompt_tokens: 5, completion_tokens: 7, total_tokens: 12 },
        });
      },
    });
    expect(provider.id).toBe('deepseek:deepseek-chat');
    expect(provider.isConfigured).toBe(true);

    const res = await provider.chat({
      messages: [{ role: 'user', content: 'hi' }],
      json: true,
      reasoning: true,
      maxTokens: 64,
      temperature: 0.2,
      extraBody: { top_p: 0.9 },
      metadata: { case: 'x' },
    } as LLMRequest);

    expect(res.content).toBe('{"a":1}');
    expect(res.model).toBe('deepseek-chat');
    expect(res.provider).toBe('deepseek');
    expect(res.finishReason).toBe('stop');
    expect(res.reasoningContent).toBe('thinking...');
    expect(res.usage).toEqual({ promptTokens: 5, completionTokens: 7, totalTokens: 12 });
    expect(calls[0]!.url).toBe('https://api.test/v1/chat/completions');
    const headers = calls[0]!.init.headers as Record<string, string>;
    expect(headers['Authorization']).toBe('Bearer test-key');
    const body = JSON.parse(calls[0]!.init.body as string) as Record<string, unknown>;
    // Explicit model is pinned even when reasoning is requested.
    expect(body['model']).toBe('deepseek-chat');
    expect(body['response_format']).toEqual({ type: 'json_object' });
    expect(body['max_tokens']).toBe(64);
    expect(body['temperature']).toBe(0.2);
    expect(body['top_p']).toBe(0.9);
  });

  it('selects the strong model for reasoning requests when tier is weak', () => {
    const provider = createLLMProvider({ provider: 'deepseek', apiKey: 'k', tier: 'weak' });
    expect(provider.resolveModel({ messages: [], reasoning: true })).toBe('deepseek-reasoner');
    expect(provider.resolveModel({ messages: [], model: 'explicit' })).toBe('explicit');
    expect(provider.resolveModel({ messages: [] })).toBe('deepseek-chat');
    const pinned = createLLMProvider({ provider: 'deepseek', apiKey: 'k', tier: 'weak', model: 'deepseek-chat' });
    expect(pinned.resolveModel({ messages: [], reasoning: true })).toBe('deepseek-chat');
  });

  it('rejects with NO_API_KEY when unconfigured', async () => {
    clearEnv();
    const provider = createLLMProvider({ provider: 'zhipu' });
    expect(provider.isConfigured).toBe(false);
    await expect(provider.chat({ messages: [{ role: 'user', content: 'x' }] })).rejects.toMatchObject({
      code: 'NO_API_KEY',
      provider: 'zhipu',
    });
  });

  it('throws HTTP_ERROR without retrying on non-retryable status', async () => {
    let calls = 0;
    const provider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 2,
      fetchImpl: async () => {
        calls++;
        return new Response('bad request details', { status: 400 });
      },
    });
    await expect(provider.chat({ messages: [{ role: 'user', content: 'x' }] })).rejects.toMatchObject({
      code: 'HTTP_ERROR',
      status: 400,
    });
    expect(calls).toBe(1);
  });

  it('retries retryable status then succeeds', async () => {
    let calls = 0;
    const provider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 1,
      fetchImpl: async () => {
        calls++;
        if (calls === 1) return new Response('busy', { status: 429 });
        return completion('recovered');
      },
    });
    const res = await provider.chat({ messages: [{ role: 'user', content: 'x' }] });
    expect(res.content).toBe('recovered');
    expect(calls).toBe(2);
  });

  it('exhausts retries on 5xx and surfaces HTTP_ERROR', async () => {
    const provider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => new Response('boom', { status: 503 }),
    });
    await expect(provider.chat({ messages: [] })).rejects.toMatchObject({ code: 'HTTP_ERROR', status: 503 });
  });

  it('maps abort errors to TIMEOUT and other failures to NETWORK_ERROR', async () => {
    const abortProvider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => {
        const err = new Error('aborted');
        err.name = 'AbortError';
        throw err;
      },
    });
    await expect(abortProvider.chat({ messages: [] })).rejects.toMatchObject({ code: 'TIMEOUT' });

    const netProvider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => { throw new Error('ECONNRESET'); },
    });
    await expect(netProvider.chat({ messages: [] })).rejects.toMatchObject({ code: 'NETWORK_ERROR' });
  });

  it('rejects malformed JSON and missing content as INVALID_RESPONSE', async () => {
    const badJson = createLLMProvider({
      provider: 'deepseek', apiKey: 'k', maxRetries: 0,
      fetchImpl: async () => new Response('not-json', { status: 200 }),
    });
    await expect(badJson.chat({ messages: [] })).rejects.toMatchObject({ code: 'INVALID_RESPONSE' });

    const noChoice = createLLMProvider({
      provider: 'deepseek', apiKey: 'k', maxRetries: 0,
      fetchImpl: async () => jsonResponse({ choices: [] }),
    });
    await expect(noChoice.chat({ messages: [] })).rejects.toMatchObject({ code: 'INVALID_RESPONSE' });
  });

  it('estimates usage when the provider omits it and maps input/output variants', async () => {
    const noUsage = createLLMProvider({
      provider: 'zhipu', apiKey: 'k',
      fetchImpl: async () => jsonResponse({ choices: [{ message: { content: 'abcd' } }] }),
    });
    const res = await noUsage.chat({ messages: [{ role: 'user', content: '12345678' }] });
    expect(res.usage).toEqual({ promptTokens: 2, completionTokens: 0, totalTokens: 2 });

    const altUsage = createLLMProvider({
      provider: 'zhipu', apiKey: 'k',
      fetchImpl: async () => jsonResponse({
        choices: [{ message: { content: 'ok' } }],
        usage: { input_tokens: 3, output_tokens: 4 },
      }),
    });
    const alt = await altUsage.chat({ messages: [{ role: 'user', content: 'x' }] });
    expect(alt.usage).toEqual({ promptTokens: 3, completionTokens: 4, totalTokens: 7 });
    expect(alt.model).toBe('glm-4-flash');
  });

  it('does not add reasoning_effort for non-DeepSeek providers', async () => {
    let body: Record<string, unknown> = {};
    const provider = createLLMProvider({
      provider: 'zhipu', apiKey: 'k',
      fetchImpl: async (_url, init) => {
        body = JSON.parse(init.body as string) as Record<string, unknown>;
        return completion('ok');
      },
    });
    await provider.chat({ messages: [{ role: 'user', content: 'x' }], reasoning: true });
    expect(body['reasoning_effort']).toBeUndefined();
    // Reasoning hint upgrades the weak tier to the strong GLM model.
    expect(body['model']).toBe('glm-4-plus');
  });
});

// ── Metered & caching providers ─────────────────────────────────────────

function stubProvider(responses: LLMResponse[]): LLMProvider & { calls: number } {
  let index = 0;
  const provider = {
    calls: 0,
    id: 'stub:stub-model',
    provider: 'stub',
    model: 'stub-model',
    isConfigured: true,
    chat: async (_request: LLMRequest): Promise<LLMResponse> => {
      provider.calls++;
      const response = responses[Math.min(index, responses.length - 1)]!;
      index++;
      return response;
    },
  };
  return provider;
}

describe('MeteredLLMProvider', () => {
  it('accumulates usage across calls and tracks per-model totals', async () => {
    const inner = stubProvider([
      { content: 'a', model: 'm1', provider: 'stub', usage: { promptTokens: 10, completionTokens: 5, totalTokens: 15 } },
      { content: 'b', model: 'm2', provider: 'stub', usage: { promptTokens: 20, completionTokens: 10, totalTokens: 30 } },
      { content: 'c', model: 'm1', provider: 'stub', usage: { promptTokens: 1, completionTokens: 1, totalTokens: 2 } },
    ]);
    const metered = new MeteredLLMProvider(inner);
    expect(metered.id).toBe(inner.id);
    expect(metered.provider).toBe('stub');
    expect(metered.model).toBe('stub-model');
    expect(metered.isConfigured).toBe(true);

    await metered.chat({ messages: [] });
    await metered.chat({ messages: [] });
    await metered.chat({ messages: [] });
    expect(metered.usage.calls).toBe(3);
    expect(metered.usage.promptTokens).toBe(31);
    expect(metered.usage.completionTokens).toBe(16);
    expect(metered.usage.totalTokens).toBe(47);
    expect(metered.usage.byModel['m1']).toEqual({ promptTokens: 11, completionTokens: 6, totalTokens: 17 });
    expect(metered.usage.byModel['m2']).toEqual({ promptTokens: 20, completionTokens: 10, totalTokens: 30 });
  });

  it('enforces a hard token budget', async () => {
    const inner = stubProvider([
      { content: 'a', model: 'm', provider: 'stub', usage: { promptTokens: 10, completionTokens: 10, totalTokens: 20 } },
    ]);
    const metered = new MeteredLLMProvider(inner, { maxTotalTokens: 20 });
    await metered.chat({ messages: [] });
    await expect(metered.chat({ messages: [] })).rejects.toMatchObject({ code: 'BUDGET_EXCEEDED' });
    expect(inner.calls).toBe(1);
  });
});

describe('CachingLLMProvider', () => {
  it('serves repeated identical requests from cache', async () => {
    const inner = stubProvider([
      { content: 'first', model: 'm', provider: 'stub', usage: { promptTokens: 1, completionTokens: 1, totalTokens: 2 } },
    ]);
    const cached = new CachingLLMProvider(inner);
    expect(cached.isConfigured).toBe(true);
    const req: LLMRequest = { messages: [{ role: 'user', content: 'same' }], temperature: 0 };
    const first = await cached.chat(req);
    const second = await cached.chat(req);
    expect(first.content).toBe('first');
    expect(second.content).toBe('first');
    expect(inner.calls).toBe(1);
    expect(cached.hits).toBe(1);
    expect(cached.misses).toBe(1);
    await cached.chat({ messages: [{ role: 'user', content: 'different' }] });
    expect(inner.calls).toBe(2);
  });

  it('evicts least-recently-used entries when capacity is reached', async () => {
    const inner = stubProvider([
      { content: 'one', model: 'm', provider: 'stub', usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 } },
      { content: 'two', model: 'm', provider: 'stub', usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 } },
      { content: 'three', model: 'm', provider: 'stub', usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 } },
    ]);
    const cached = new CachingLLMProvider(inner, 2);
    const a: LLMRequest = { messages: [{ role: 'user', content: 'a' }] };
    const b: LLMRequest = { messages: [{ role: 'user', content: 'b' }] };
    await cached.chat(a);
    await cached.chat(b);
    // Touch a so b becomes least-recently used
    await cached.chat(a);
    expect(cached.hits).toBe(1);
    await cached.chat({ messages: [{ role: 'user', content: 'c' }] });
    await cached.chat(a);
    expect(inner.calls).toBe(3);
    // b was evicted and must refetch
    await cached.chat(b);
    expect(inner.calls).toBe(4);
  });
});

// ── Embedding provider ──────────────────────────────────────────────────

describe('OpenAICompatibleEmbeddingProvider', () => {
  it('resolves Zhipu embedding defaults from environment', () => {
    clearEnv();
    process.env['ZHIPU_API_KEY'] = 'zk';
    const provider = createEmbeddingProvider();
    expect(provider.provider).toBe('zhipu');
    expect(provider.model).toBe('embedding-3');
    expect(provider.dimensions).toBeNull();
    expect(provider.isConfigured).toBe(true);
    expect(provider.id).toBe('zhipu:embedding-3');
  });

  it('embeds inputs, sorts by index, and forwards dimensions', async () => {
    let capturedUrl = '';
    let capturedBody: Record<string, unknown> = {};
    const provider = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'zk',
      baseUrl: 'https://embed.test/v4',
      dimensions: 256,
      fetchImpl: async (url, init) => {
        capturedUrl = String(url);
        capturedBody = JSON.parse(init.body as string) as Record<string, unknown>;
        return jsonResponse({
          model: 'embedding-3',
          data: [
            { index: 1, embedding: [0.2, 0.3] },
            { index: 0, embedding: [0.1, 0.4] },
          ],
          usage: { prompt_tokens: 4, total_tokens: 4 },
        });
      },
    });
    const res = await provider.embed({ input: ['a', 'b'] });
    expect(capturedUrl).toBe('https://embed.test/v4/embeddings');
    expect(capturedBody['dimensions']).toBe(256);
    expect(capturedBody['model']).toBe('embedding-3');
    expect(res.vectors).toEqual([[0.1, 0.4], [0.2, 0.3]]);
    expect(res.usage.totalTokens).toBe(4);
  });

  it('short-circuits empty input and rejects when unconfigured', async () => {
    let called = false;
    const provider = new OpenAICompatibleEmbeddingProvider({
      provider: 'openai-compatible',
      fetchImpl: async () => { called = true; return jsonResponse({}); },
    });
    expect(provider.isConfigured).toBe(false);
    const empty = await provider.embed({ input: [] });
    expect(empty.vectors).toEqual([]);
    expect(called).toBe(false);
    await expect(provider.embed({ input: ['x'] })).rejects.toMatchObject({ code: 'NO_API_KEY' });
  });

  it('rejects malformed responses and HTTP failures', async () => {
    const malformed = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu', apiKey: 'k',
      fetchImpl: async () => jsonResponse({ data: [{ index: 0 }] }),
    });
    await expect(malformed.embed({ input: ['x'] })).rejects.toMatchObject({ code: 'INVALID_RESPONSE' });

    const failing = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu', apiKey: 'k', maxRetries: 0,
      fetchImpl: async () => new Response('nope', { status: 401 }),
    });
    await expect(failing.embed({ input: ['x'] })).rejects.toMatchObject({ code: 'HTTP_ERROR', status: 401 });
  });

  it('retries retryable errors and maps network/timeout failures', async () => {
    let calls = 0;
    const retry = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu', apiKey: 'k', maxRetries: 1,
      fetchImpl: async () => {
        calls++;
        if (calls === 1) return new Response('busy', { status: 503 });
        return jsonResponse({ data: [{ index: 0, embedding: [1] }], usage: { prompt_tokens: 1, total_tokens: 1 } });
      },
    });
    const res = await retry.embed({ input: ['x'] });
    expect(res.vectors).toEqual([[1]]);
    expect(calls).toBe(2);

    const timeout = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu', apiKey: 'k', maxRetries: 0,
      fetchImpl: async () => { const e = new Error('t'); e.name = 'AbortError'; throw e; },
    });
    await expect(timeout.embed({ input: ['x'] })).rejects.toMatchObject({ code: 'TIMEOUT' });
  });

  it('LLMError carries structured metadata', () => {
    const err = new LLMError('HTTP_ERROR', 'failed', 'deepseek', 500);
    expect(err.name).toBe('LLMError');
    expect(err.code).toBe('HTTP_ERROR');
    expect(err.status).toBe(500);
    expect(err.provider).toBe('deepseek');
  });
});

// ── Injection into higher-level components ──────────────────────────────

const sampleRca: RCAResult = {
  rootCauses: [{
    name: 'DB', score: 0.9, confidence: 0.8, rank: 1,
    evidence: [{ type: 'regression_residual', description: 'high', value: 0.9 }],
  }],
  paths: [],
};

function injectingProvider(content: string, configured = true): LLMProvider & { calls: number } {
  const provider = {
    calls: 0,
    id: 'injected:model',
    provider: 'injected',
    model: 'model',
    isConfigured: configured,
    chat: async (): Promise<LLMResponse> => {
      provider.calls++;
      return { content, model: 'model', provider: 'injected', usage: { promptTokens: 1, completionTokens: 1, totalTokens: 2 } };
    },
  };
  return provider;
}

describe('provider injection', () => {
  it('explainRCAWithLLM uses an injected provider and falls back when unconfigured', async () => {
    const provider = injectingProvider('1. Summary text\nReasoning line\nhigh confidence');
    const result = await explainRCAWithLLM(sampleRca, 'heuristic', 3, { provider });
    expect(provider.calls).toBe(1);
    expect(result.confidence).toBe('high');

    const disabled = injectingProvider('x', false);
    const fallback = await explainRCAWithLLM(sampleRca, 'heuristic', 3, { provider: disabled });
    expect(disabled.calls).toBe(0);
    expect(fallback.summary.length).toBeGreaterThan(0);
  });

  it('sensitivity and estimate explainers use injected providers', async () => {
    const sensProvider = injectingProvider('E-value summary line\nmore detail');
    const sens = await explainSensitivityWithLLM(2.5, 0.4, 0.3, 1.2, { provider: sensProvider });
    expect(sens.summary).toContain('E-value');
    expect(sensProvider.calls).toBe(1);

    const estProvider = injectingProvider('ATE summary line\nmore detail');
    const est = await explainEstimateWithLLM('backdoor', 1.5, 0.2, ['C'], { provider: estProvider });
    expect(est.summary).toContain('ATE');
    expect(estProvider.calls).toBe(1);
  });

  it('explainAnalysis routes through the injected provider', async () => {
    const provider = injectingProvider('Summary\ninterpretation text\nrecommendation');
    const out = await explainAnalysis(
      { type: 'rca', rcaResult: sampleRca, rcaMethod: 'heuristic', nodeCount: 4 },
      { provider },
    );
    expect(out.llmEnhanced).toBe(true);
    expect(provider.calls).toBeGreaterThanOrEqual(1);
  });

  it('RCAgent.reason uses the injected provider and parses JSON', async () => {
    const provider = injectingProvider('{"root_cause_component":"DB","root_cause_reason":"spike"}');
    const agent = new RCAgent({ provider });
    expect(agent.llmProvider).toBe(provider);
    const prescription = await agent.reason({
      graph: { nodes: [{ name: 'DB' }, { name: 'API' }], edges: [{ source: 'DB', target: 'API', weight: 1 }] },
      ranking: [{ component: 'DB', score: 1, isRoot: true }],
      anomalousServices: ['DB'],
    }, 'latency spike on DB');
    expect(prescription.component).toBe('DB');
    expect(prescription.reason).toBe('spike');
    expect(provider.calls).toBe(1);
  });

  it('RCAgent.reason reports LLM_UNAVAILABLE when the provider is not configured', async () => {
    const disabled = injectingProvider('unused', false);
    const agent = new RCAgent({ provider: disabled });
    const prescription = await agent.reason({
      graph: { nodes: [], edges: [] },
      ranking: [],
      anomalousServices: [],
    }, 'none');
    expect(prescription.component).toBe('LLM_UNAVAILABLE');
    expect(disabled.calls).toBe(0);
  });
});

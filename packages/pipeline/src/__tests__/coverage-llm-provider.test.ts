/**
 * Additional coverage tests for the pluggable LLM/embedding provider layer.
 * All network I/O is routed through injected fetch/stub implementations.
 */
import { describe, it, expect, afterEach, vi } from 'vitest';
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
  vi.useRealTimers();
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

function completion(content: string): Response {
  return jsonResponse({
    model: 'served-model',
    choices: [{ message: { content }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  });
}

function stubProvider(responses: Partial<LLMResponse>[]): LLMProvider & { calls: number } {
  let i = 0;
  const provider = {
    calls: 0,
    id: 'stub:model',
    provider: 'stub',
    model: 'model',
    isConfigured: true,
    chat: async (): Promise<LLMResponse> => {
      provider.calls++;
      const r = responses[Math.min(i, responses.length - 1)]!;
      i++;
      return {
        content: r.content ?? 'ok',
        model: r.model ?? 'model',
        provider: r.provider ?? 'stub',
        usage: r.usage ?? { promptTokens: 1, completionTokens: 1, totalTokens: 2 },
      };
    },
  };
  return provider;
}

describe('provider configuration extras', () => {
  it('ignores empty environment keys and applies config overrides', () => {
    clearEnv();
    process.env['DEEPSEEK_API_KEY'] = '';
    expect(detectLLMProvider()).toBe('openai-compatible');

    const cfg = resolveLLMConfig({
      provider: 'openai-compatible',
      apiKey: 'k',
      baseUrl: 'https://example.test/v1/',
      model: 'custom',
      tier: 'strong',
      timeoutMs: 1234,
      maxRetries: 0,
      temperature: 0.4,
      maxTokens: 42,
      headers: { 'X-Test': '1' },
      extraBody: { top_p: 0.8 },
    });
    expect(cfg.baseUrl).toBe('https://example.test/v1');
    expect(cfg.model).toBe('custom');
    expect(cfg.modelPinned).toBe(true);
    expect(cfg.timeoutMs).toBe(1234);
    expect(cfg.maxRetries).toBe(0);
    expect(cfg.temperature).toBe(0.4);
    expect(cfg.maxTokens).toBe(42);
    expect(cfg.headers).toEqual({ 'X-Test': '1' });
    expect(cfg.extraBody).toEqual({ top_p: 0.8 });
    expect(cfg.tier).toBe('strong');
  });

  it('resolves legacy provider fields and keeps an empty legacy config unconfigured', () => {
    clearEnv();
    const built = resolveLLMProvider(undefined, {
      apiKey: 'k', baseUrl: 'https://legacy.test/v1', model: 'm', tier: 'strong', reasoning: false,
    });
    expect(built.id).toBe('openai-compatible:m');
    expect(built.config.baseUrl).toBe('https://legacy.test/v1');

    const empty = resolveLLMProvider(undefined, { apiKey: '', baseUrl: '', model: '' });
    expect(empty.isConfigured).toBe(false);
  });

  it('toProviderConfig keeps every defined field including baseUrl', () => {
    const cfg = toProviderConfig({
      apiKey: 'k',
      baseUrl: 'https://x.test',
      model: 'm',
      timeoutMs: 10,
      maxTokens: 20,
      temperature: 0.2,
    });
    expect(cfg).toEqual({
      apiKey: 'k',
      baseUrl: 'https://x.test',
      model: 'm',
      timeoutMs: 10,
      maxTokens: 20,
      temperature: 0.2,
    });
  });

  it('treats a missing process global as an empty environment', () => {
    clearEnv();
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'process');
    try {
      Object.defineProperty(globalThis, 'process', {
        value: undefined,
        configurable: true,
        writable: true,
      });
      const resolved = resolveLLMConfig({ provider: 'deepseek' });
      expect(resolved.apiKey).toBe('');
      expect(resolved.baseUrl).toBe('https://api.deepseek.com/v1');
      expect(resolved.model).toBe('deepseek-chat');
      expect(detectLLMProvider()).toBe('openai-compatible');
    } finally {
      if (descriptor) Object.defineProperty(globalThis, 'process', descriptor);
    }
  });

  it('resolveModel honors tier and explicit models', () => {
    const strongTier = createLLMProvider({ provider: 'deepseek', apiKey: 'k', tier: 'strong' });
    expect(strongTier.resolveModel({ messages: [], reasoning: true })).toBe('deepseek-reasoner');
    expect(strongTier.resolveModel({ messages: [] })).toBe('deepseek-reasoner');

    const weak = createLLMProvider({ provider: 'deepseek', apiKey: 'k', tier: 'weak' });
    expect(weak.resolveModel({ messages: [] })).toBe('deepseek-chat');
    expect(weak.resolveModel({ messages: [], reasoning: true, model: 'override' })).toBe('override');

    const pinned = createLLMProvider({ provider: 'deepseek', apiKey: 'k', model: 'deepseek-chat' });
    expect(pinned.resolveModel({ messages: [], reasoning: true })).toBe('deepseek-chat');
  });

  it('LLMError omits optional status when undefined', () => {
    const err = new LLMError('TIMEOUT', 'slow', 'deepseek');
    expect(err.status).toBeUndefined();
    expect(err.name).toBe('LLMError');
  });
});

describe('OpenAICompatibleLLMProvider extra error paths', () => {
  it('aborts hanging requests through the timeout controller', async () => {
    vi.useFakeTimers();
    const provider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      timeoutMs: 10,
      maxRetries: 0,
      fetchImpl: (_url, init) => new Promise<Response>((_resolve, reject) => {
        init.signal?.addEventListener('abort', () => {
          const err = new Error('aborted');
          err.name = 'AbortError';
          reject(err);
        });
      }),
    });
    const pending = provider.chat({ messages: [{ role: 'user', content: 'x' }] });
    const assertion = expect(pending).rejects.toMatchObject({ code: 'TIMEOUT' });
    await vi.advanceTimersByTimeAsync(20);
    await assertion;
  });

  it('retries after a thrown retryable LLMError from fetch', async () => {
    vi.useFakeTimers();
    let calls = 0;
    const provider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 1,
      fetchImpl: async () => {
        calls++;
        if (calls === 1) throw new LLMError('NETWORK_ERROR', 'transient', 'deepseek');
        return completion('recovered-after-throw');
      },
    });
    const pending = provider.chat({ messages: [{ role: 'user', content: 'x' }] });
    await vi.advanceTimersByTimeAsync(600);
    const res = await pending;
    expect(res.content).toBe('recovered-after-throw');
    expect(calls).toBe(2);
  });

  it('handles non-ok responses whose body cannot be read', async () => {
    const provider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => ({
        ok: false,
        status: 500,
        text: async () => { throw new Error('unreadable'); },
      }) as unknown as Response,
    });
    await expect(provider.chat({ messages: [] })).rejects.toMatchObject({
      code: 'HTTP_ERROR',
      status: 500,
      message: expect.stringContaining('HTTP 500'),
    });
  });

  it('maps thrown non-Error values from fetch to NETWORK_ERROR', async () => {
    const provider = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => { throw 'raw socket failure'; },
    });
    await expect(provider.chat({ messages: [] })).rejects.toMatchObject({
      code: 'NETWORK_ERROR',
      message: expect.stringContaining('raw socket failure'),
    });
  });

  it('rejects null content and omits optional response fields when absent', async () => {
    const nullContent = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => jsonResponse({ choices: [{ message: { content: null } }] }),
    });
    await expect(nullContent.chat({ messages: [] })).rejects.toMatchObject({ code: 'INVALID_RESPONSE' });

    const minimal = createLLMProvider({
      provider: 'deepseek',
      apiKey: 'k',
      fetchImpl: async () => jsonResponse({ choices: [{ message: { content: 'ok' } }] }),
    });
    const res = await minimal.chat({ messages: [] });
    expect(res.content).toBe('ok');
    expect(res.finishReason).toBeUndefined();
    expect(res.reasoningContent).toBeUndefined();
    expect(res.model).toBe('deepseek-chat');
    expect(res.usage).toEqual({ promptTokens: 0, completionTokens: 0, totalTokens: 0 });
  });
});

describe('Metered and caching provider getters', () => {
  it('exposes passthrough metadata on wrappers', async () => {
    const inner = stubProvider([{ content: 'x', model: 'model' }]);
    const metered = new MeteredLLMProvider(inner);
    expect([metered.id, metered.provider, metered.model, metered.isConfigured])
      .toEqual(['stub:model', 'stub', 'model', true]);

    const cached = new CachingLLMProvider(inner, 1);
    expect([cached.id, cached.provider, cached.model, cached.isConfigured])
      .toEqual(['stub:model', 'stub', 'model', true]);
  });

  it('clamps cache capacity to at least one entry', async () => {
    const inner = stubProvider([{ content: 'one' }, { content: 'two' }, { content: 'three' }]);
    const cached = new CachingLLMProvider(inner, 0);
    const reqA: LLMRequest = { messages: [{ role: 'user', content: 'a' }] };
    const reqB: LLMRequest = { messages: [{ role: 'user', content: 'b' }] };
    expect((await cached.chat(reqA)).content).toBe('one');
    expect((await cached.chat(reqA)).content).toBe('one');
    expect(cached.hits).toBe(1);
    expect((await cached.chat(reqB)).content).toBe('two');
    // A was evicted because capacity is clamped to 1.
    expect((await cached.chat(reqA)).content).toBe('three');
  });
});

describe('OpenAICompatibleEmbeddingProvider extra paths', () => {
  it('resolves defaults, environment overrides and explicit config', () => {
    clearEnv();
    const fallback = createEmbeddingProvider();
    expect(fallback.provider).toBe('openai-compatible');
    expect(fallback.model).toBe('text-embedding-3-small');
    expect(fallback.dimensions).toBeNull();
    expect(fallback.isConfigured).toBe(false);

    process.env['ZHIPU_API_KEY'] = 'zk';
    process.env['ZHIPU_EMBEDDING_API_KEY'] = 'zk-embed';
    process.env['ZHIPU_EMBEDDING_MODEL'] = 'embed-custom';
    process.env['ZHIPU_EMBEDDING_BASE_URL'] = 'https://embed.test/v4/';
    const envZhipu = createEmbeddingProvider();
    expect(envZhipu.provider).toBe('zhipu');
    expect(envZhipu.model).toBe('embed-custom');
    expect(envZhipu.isConfigured).toBe(true);

    const explicit = createEmbeddingProvider({
      provider: 'openai-compatible',
      apiKey: 'ok',
      baseUrl: 'https://explicit.test/v1/',
      model: 'm',
      dimensions: 128,
      timeoutMs: 50,
      maxRetries: 0,
      headers: { 'X-A': 'b' },
    });
    expect(explicit.id).toBe('openai-compatible:m');
    expect(explicit.dimensions).toBe(128);
    expect(explicit.isConfigured).toBe(true);

    // OpenAI-compatible env overrides when no Zhipu key is set.
    delete process.env['ZHIPU_EMBEDDING_API_KEY'];
    delete process.env['ZHIPU_API_KEY'];
    delete process.env['ZHIPUAI_API_KEY'];
    process.env['OPENAI_API_KEY'] = 'oa';
    process.env['EMBEDDING_MODEL'] = 'embed-openai';
    process.env['EMBEDDING_BASE_URL'] = 'https://oa.test/v1';
    const openai = createEmbeddingProvider();
    expect(openai.provider).toBe('openai-compatible');
    expect(openai.model).toBe('embed-openai');
    expect(openai.isConfigured).toBe(true);
  });

  it('embeds with request model override and tolerates missing usage', async () => {
    let body: Record<string, unknown> = {};
    const provider = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      fetchImpl: async (_url, init) => {
        body = JSON.parse(init.body as string) as Record<string, unknown>;
        return jsonResponse({ data: [{ index: 0, embedding: [1, 2] }] });
      },
    });
    const res = await provider.embed({ input: ['x'], model: 'custom-embed' });
    expect(body['model']).toBe('custom-embed');
    expect(res.model).toBe('custom-embed');
    expect(res.usage).toEqual({ promptTokens: 0, completionTokens: 0, totalTokens: 0 });

    const emptyRes = await provider.embed({ input: [], model: 'empty-embed' });
    expect(emptyRes.model).toBe('empty-embed');
    expect(emptyRes.vectors).toEqual([]);
  });

  it('rejects missing data and incomplete embedding vectors', async () => {
    const missingData = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => jsonResponse({}),
    });
    await expect(missingData.embed({ input: ['x'] })).rejects.toMatchObject({ code: 'INVALID_RESPONSE' });

    const missingEmbedding = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => jsonResponse({ data: [{}, { embedding: [1] }] }),
    });
    await expect(missingEmbedding.embed({ input: ['a', 'b'] })).rejects.toMatchObject({ code: 'INVALID_RESPONSE' });

    // Missing index defaults to 0 and keeps a deterministic order.
    const noIndex = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      fetchImpl: async () => jsonResponse({ data: [{ embedding: [1] }, { embedding: [2] }] }),
    });
    const out = await noIndex.embed({ input: ['a', 'b'] });
    expect(out.vectors).toEqual([[1], [2]]);
  });

  it('aborts hanging embedding requests via timeout', async () => {
    vi.useFakeTimers();
    const provider = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      timeoutMs: 10,
      maxRetries: 0,
      fetchImpl: (_url, init) => new Promise<Response>((_resolve, reject) => {
        init.signal?.addEventListener('abort', () => {
          const err = new Error('aborted');
          err.name = 'AbortError';
          reject(err);
        });
      }),
    });
    const pending = provider.embed({ input: ['x'] });
    const assertion = expect(pending).rejects.toMatchObject({ code: 'TIMEOUT' });
    await vi.advanceTimersByTimeAsync(20);
    await assertion;
  });

  it('retries embedding retryable failures and maps network errors', async () => {
    vi.useFakeTimers();
    let calls = 0;
    const retry = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      maxRetries: 1,
      fetchImpl: async () => {
        calls++;
        if (calls === 1) throw new LLMError('NETWORK_ERROR', 'transient', 'zhipu');
        return jsonResponse({ data: [{ index: 0, embedding: [7] }] });
      },
    });
    const pending = retry.embed({ input: ['x'] });
    await vi.advanceTimersByTimeAsync(600);
    const res = await pending;
    expect(res.vectors).toEqual([[7]]);
    expect(calls).toBe(2);

    const network = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => { throw new Error('ECONNRESET'); },
    });
    await expect(network.embed({ input: ['x'] })).rejects.toMatchObject({ code: 'NETWORK_ERROR' });

    const stringThrow = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      maxRetries: 0,
      fetchImpl: async () => { throw 'string failure'; },
    });
    await expect(stringThrow.embed({ input: ['x'] })).rejects.toMatchObject({
      code: 'NETWORK_ERROR',
      message: expect.stringContaining('string failure'),
    });
  });

  it('retries non-LLM embedding network failures before giving up', async () => {
    vi.useFakeTimers();
    let calls = 0;
    const provider = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      maxRetries: 1,
      fetchImpl: async () => {
        calls++;
        throw new Error('transient-network');
      },
    });
    const pending = provider.embed({ input: ['x'] });
    const assertion = expect(pending).rejects.toMatchObject({
      code: 'NETWORK_ERROR',
      message: expect.stringContaining('transient-network'),
    });
    await vi.advanceTimersByTimeAsync(600);
    await assertion;
    expect(calls).toBe(2);
  });

  it('exhausts retryable HTTP statuses with backoff', async () => {
    vi.useFakeTimers();
    let calls = 0;
    const provider = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      maxRetries: 1,
      fetchImpl: async () => {
        calls++;
        return new Response('busy', { status: 503 });
      },
    });
    const pending = provider.embed({ input: ['x'] });
    const assertion = expect(pending).rejects.toMatchObject({ code: 'HTTP_ERROR', status: 503 });
    await vi.advanceTimersByTimeAsync(600);
    await assertion;
    expect(calls).toBe(2);
  });

  it('rejects HTTP 401 without retry', async () => {
    let calls = 0;
    const provider = new OpenAICompatibleEmbeddingProvider({
      provider: 'zhipu',
      apiKey: 'k',
      maxRetries: 2,
      fetchImpl: async () => {
        calls++;
        return new Response('forbidden', { status: 401 });
      },
    });
    await expect(provider.embed({ input: ['x'] })).rejects.toMatchObject({ code: 'HTTP_ERROR', status: 401 });
    expect(calls).toBe(1);
  });
});

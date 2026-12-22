/**
 * Pluggable LLM and Embedding Provider Abstraction.
 *
 * Every LLM-dependent component accepts an `LLMProvider` rather than a
 * hardcoded endpoint and model. Two first-class providers ship built in —
 * DeepSeek and Zhipu (GLM) — and both speak the OpenAI-compatible
 * `/chat/completions` protocol, so custom providers can be injected either
 * as configuration (`provider: 'openai-compatible'`, `baseUrl`, `apiKey`,
 * `model`) or as a full implementation of the `LLMProvider` interface.
 *
 * Capability tiers:
 *   - `weak`   → non-reasoning chat model (e.g. deepseek-chat, glm-4-flash)
 *   - `strong` → reasoning-capable model (e.g. deepseek-reasoner, glm-4-plus)
 *
 * Reasoning models spend extra hidden tokens; `LLMTokenMeter` records usage
 * per call and can enforce a hard token budget so evaluation runs stay
 * predictable.
 *
 * API keys are read from environment variables only:
 *   DEEPSEEK_API_KEY, ZHIPU_API_KEY (or ZHIPUAI_API_KEY)
 * and are never written to disk or included in thrown error messages.
 *
 * @packageDocumentation
 */

// ── Types ──────────────────────────────────────────────────────────────

export type ChatRole = 'system' | 'user' | 'assistant';

export interface ChatMessage {
  role: ChatRole;
  content: string;
}

export type ModelTier = 'weak' | 'strong';

export type BuiltInProvider = 'deepseek' | 'zhipu' | 'openai-compatible';

export type LLMProviderKind = BuiltInProvider | 'custom';

export interface TokenUsage {
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
}

export interface LLMRequest {
  /** Conversation messages in chronological order. */
  messages: readonly ChatMessage[];
  /** Overrides the provider's default model for this call. */
  model?: string;
  temperature?: number;
  maxTokens?: number;
  /** Ask the provider for a JSON object response where supported. */
  json?: boolean;
  /** Hint that the call benefits from stronger reasoning. */
  reasoning?: boolean;
  /** Arbitrary provider-specific parameters merged into the request body. */
  extraBody?: Readonly<Record<string, unknown>>;
}

export interface LLMResponse {
  content: string;
  /** Model that actually served the request. */
  model: string;
  /** Provider identifier (e.g. `deepseek`, `zhipu`). */
  provider: string;
  usage: TokenUsage;
  finishReason?: string;
  /** Hidden reasoning trace when the model exposes one (e.g. deepseek-reasoner). */
  reasoningContent?: string;
  raw?: unknown;
}

export interface LLMProvider {
  /** Stable identifier, e.g. `deepseek:deepseek-chat`. */
  readonly id: string;
  readonly provider: string;
  readonly model: string;
  /** True when credentials/config allow requests to be attempted. */
  readonly isConfigured: boolean;
  chat(request: LLMRequest): Promise<LLMResponse>;
}

export interface LLMProviderConfig {
  /** Built-in provider kind; defaults to auto-detection from environment keys. */
  provider?: BuiltInProvider;
  apiKey?: string;
  baseUrl?: string;
  model?: string;
  /** Default model tier when `model` is not set (default: `weak`). */
  tier?: ModelTier;
  temperature?: number;
  maxTokens?: number;
  timeoutMs?: number;
  maxRetries?: number;
  /** Extra headers sent with every request. */
  headers?: Readonly<Record<string, string>>;
  /** Custom fetch implementation (defaults to global fetch). */
  fetchImpl?: typeof fetch;
  /** Extra body fields merged into every request. */
  extraBody?: Readonly<Record<string, unknown>>;
}

export interface ResolvedLLMProviderConfig {
  provider: BuiltInProvider;
  apiKey: string;
  baseUrl: string;
  model: string;
  /** True when the model was explicitly pinned by config or environment. */
  modelPinned: boolean;
  tier: ModelTier;
  timeoutMs: number;
  maxRetries: number;
  temperature: number;
  maxTokens: number;
  headers: Readonly<Record<string, string>>;
  fetchImpl: typeof fetch;
  extraBody: Readonly<Record<string, unknown>>;
}

export interface EmbeddingRequest {
  input: readonly string[];
  model?: string;
}

export interface EmbeddingResponse {
  vectors: number[][];
  model: string;
  provider: string;
  usage: TokenUsage;
}

export interface EmbeddingProvider {
  readonly id: string;
  readonly provider: string;
  readonly model: string;
  readonly dimensions: number | null;
  readonly isConfigured: boolean;
  embed(request: EmbeddingRequest): Promise<EmbeddingResponse>;
}

export interface EmbeddingProviderConfig {
  provider?: 'zhipu' | 'openai-compatible';
  apiKey?: string;
  baseUrl?: string;
  model?: string;
  dimensions?: number;
  timeoutMs?: number;
  maxRetries?: number;
  headers?: Readonly<Record<string, string>>;
  fetchImpl?: typeof fetch;
}

// ── Errors ─────────────────────────────────────────────────────────────

export type LLMErrorCode =
  | 'NO_API_KEY'
  | 'HTTP_ERROR'
  | 'NETWORK_ERROR'
  | 'TIMEOUT'
  | 'INVALID_RESPONSE'
  | 'BUDGET_EXCEEDED';

export class LLMError extends Error {
  readonly code: LLMErrorCode;
  readonly status?: number;
  readonly provider: string;

  constructor(code: LLMErrorCode, message: string, provider: string, status?: number) {
    super(message);
    this.name = 'LLMError';
    this.code = code;
    this.provider = provider;
    if (status !== undefined) this.status = status;
  }
}

// ── Provider defaults ──────────────────────────────────────────────────

interface ProviderPreset {
  baseUrl: string;
  weakModel: string;
  strongModel: string;
  envKey: readonly string[];
  envModel?: string;
  envBaseUrl?: string;
}

const PROVIDER_PRESETS: Record<BuiltInProvider, ProviderPreset> = {
  deepseek: {
    baseUrl: 'https://api.deepseek.com/v1',
    weakModel: 'deepseek-chat',
    strongModel: 'deepseek-reasoner',
    envKey: ['DEEPSEEK_API_KEY'],
    envModel: 'DEEPSEEK_MODEL',
    envBaseUrl: 'DEEPSEEK_BASE_URL',
  },
  zhipu: {
    baseUrl: 'https://open.bigmodel.cn/api/paas/v4',
    weakModel: 'glm-4-flash',
    strongModel: 'glm-4-plus',
    envKey: ['ZHIPU_API_KEY', 'ZHIPUAI_API_KEY'],
    envModel: 'ZHIPU_MODEL',
    envBaseUrl: 'ZHIPU_BASE_URL',
  },
  'openai-compatible': {
    baseUrl: 'https://api.openai.com/v1',
    weakModel: 'gpt-4o-mini',
    strongModel: 'gpt-4o',
    envKey: ['OPENAI_API_KEY', 'LLM_API_KEY'],
    envModel: 'LLM_MODEL',
    envBaseUrl: 'LLM_BASE_URL',
  },
};

const DEFAULT_TIMEOUT_MS = 30000;
const DEFAULT_MAX_RETRIES = 2;
const DEFAULT_TEMPERATURE = 0;
const DEFAULT_MAX_TOKENS = 1024;

function envValue(name: string): string | undefined {
  if (typeof process === 'undefined' || !process.env) return undefined;
  const value = process.env[name];
  return value !== undefined && value.length > 0 ? value : undefined;
}

/** Detect which built-in provider has credentials configured in the environment. */
export function detectLLMProvider(): BuiltInProvider {
  if (envValue('DEEPSEEK_API_KEY')) return 'deepseek';
  if (envValue('ZHIPU_API_KEY') || envValue('ZHIPUAI_API_KEY')) return 'zhipu';
  return 'openai-compatible';
}

/**
 * Resolve a partial provider config against environment variables and
 * provider presets. Explicit config always wins over environment values.
 */
export function resolveLLMConfig(config: LLMProviderConfig = {}): ResolvedLLMProviderConfig {
  const provider = config.provider ?? detectLLMProvider();
  const preset = PROVIDER_PRESETS[provider];

  const apiKey = config.apiKey ?? preset.envKey.map(envValue).find(v => v !== undefined) ?? '';
  const baseUrl = (config.baseUrl ?? (preset.envBaseUrl ? envValue(preset.envBaseUrl) : undefined) ?? preset.baseUrl)
    .replace(/\/+$/, '');
  const tier: ModelTier = config.tier ?? 'weak';
  const envModel = preset.envModel ? envValue(preset.envModel) : undefined;
  const model = config.model ?? envModel ?? (tier === 'strong' ? preset.strongModel : preset.weakModel);

  return {
    provider,
    apiKey,
    baseUrl,
    model,
    modelPinned: config.model !== undefined || envModel !== undefined,
    tier,
    timeoutMs: config.timeoutMs ?? DEFAULT_TIMEOUT_MS,
    maxRetries: config.maxRetries ?? DEFAULT_MAX_RETRIES,
    temperature: config.temperature ?? DEFAULT_TEMPERATURE,
    maxTokens: config.maxTokens ?? DEFAULT_MAX_TOKENS,
    headers: config.headers ?? {},
    fetchImpl: config.fetchImpl ?? fetch,
    extraBody: config.extraBody ?? {},
  };
}

// ── OpenAI-compatible LLM provider ─────────────────────────────────────

interface RawUsage {
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  input_tokens?: number;
  output_tokens?: number;
}

interface RawCompletion {
  choices?: Array<{
    message?: { content?: string | null; reasoning_content?: string | null };
    finish_reason?: string | null;
  }>;
  usage?: RawUsage;
  model?: string;
}

function parseUsage(raw: RawUsage | undefined, messages: readonly ChatMessage[]): TokenUsage {
  const promptTokens = raw?.prompt_tokens ?? raw?.input_tokens ?? 0;
  const completionTokens = raw?.completion_tokens ?? raw?.output_tokens ?? 0;
  const totalTokens = raw?.total_tokens ?? (promptTokens + completionTokens);
  // Guard against providers that omit usage entirely.
  if (totalTokens === 0 && promptTokens === 0 && completionTokens === 0) {
    const estimated = messages.reduce((s, m) => s + Math.ceil(m.content.length / 4), 0);
    return { promptTokens: estimated, completionTokens: 0, totalTokens: estimated };
  }
  return { promptTokens, completionTokens, totalTokens };
}

function isRetryableStatus(status: number): boolean {
  return status === 429 || status >= 500;
}

async function sleep(ms: number): Promise<void> {
  return new Promise(resolve => setTimeout(resolve, ms));
}

/**
 * LLM provider speaking the OpenAI-compatible `/chat/completions` protocol.
 * Serves DeepSeek, Zhipu GLM, and any custom OpenAI-compatible endpoint.
 */
export class OpenAICompatibleLLMProvider implements LLMProvider {
  readonly provider: string;
  readonly model: string;
  readonly config: ResolvedLLMProviderConfig;

  constructor(config: LLMProviderConfig = {}) {
    this.config = resolveLLMConfig(config);
    this.provider = this.config.provider;
    this.model = this.config.model;
  }

  get id(): string {
    return `${this.provider}:${this.model}`;
  }

  get isConfigured(): boolean {
    return this.config.apiKey.length > 0;
  }

  /** Resolve the model for one request. */
  resolveModel(request: LLMRequest): string {
    if (request.model) return request.model;
    if (request.reasoning && this.config.tier !== 'strong' && !this.config.modelPinned) {
      return PROVIDER_PRESETS[this.config.provider].strongModel;
    }
    return this.model;
  }

  async chat(request: LLMRequest): Promise<LLMResponse> {
    const cfg = this.config;
    if (!cfg.apiKey) {
      throw new LLMError('NO_API_KEY', `${this.provider} API key is not configured`, this.provider);
    }

    const model = this.resolveModel(request);
    const body: Record<string, unknown> = {
      ...cfg.extraBody,
      ...request.extraBody,
      model,
      messages: request.messages.map(m => ({ role: m.role, content: m.content })),
      temperature: request.temperature ?? cfg.temperature,
      max_tokens: request.maxTokens ?? cfg.maxTokens,
    };
    if (request.json) body['response_format'] = { type: 'json_object' };

    const url = `${cfg.baseUrl}/chat/completions`;
    let lastError: LLMError | null = null;

    for (let attempt = 0; attempt <= cfg.maxRetries; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), cfg.timeoutMs);

      try {
        const response = await cfg.fetchImpl(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${cfg.apiKey}`,
            ...cfg.headers,
          },
          body: JSON.stringify(body),
          signal: controller.signal,
        });
        clearTimeout(timer);

        if (!response.ok) {
          let detail = '';
          try {
            detail = (await response.text()).slice(0, 200);
          } catch {
            detail = '';
          }
          lastError = new LLMError(
            'HTTP_ERROR',
            `${this.provider} request failed with HTTP ${response.status}${detail ? `: ${detail}` : ''}`,
            this.provider,
            response.status,
          );
          if (!isRetryableStatus(response.status) || attempt === cfg.maxRetries) throw lastError;
        } else {
          let parsed: RawCompletion;
          try {
            parsed = (await response.json()) as RawCompletion;
          } catch {
            throw new LLMError('INVALID_RESPONSE', `${this.provider} returned non-JSON body`, this.provider);
          }
          const choice = parsed.choices?.[0];
          if (!choice || typeof choice.message?.content !== 'string') {
            throw new LLMError('INVALID_RESPONSE', `${this.provider} response has no message content`, this.provider);
          }
          const content = choice.message.content;
          const result: LLMResponse = {
            content,
            model: parsed.model ?? model,
            provider: this.provider,
            usage: parseUsage(parsed.usage, request.messages),
            raw: parsed,
          };
          if (choice.finish_reason) result.finishReason = choice.finish_reason;
          if (typeof choice.message.reasoning_content === 'string') {
            result.reasoningContent = choice.message.reasoning_content;
          }
          return result;
        }
      } catch (error) {
        clearTimeout(timer);
        if (error instanceof LLMError) {
          lastError = error;
          const fatal = error.code === 'INVALID_RESPONSE'
            || (error.code === 'HTTP_ERROR' && (error.status === undefined || !isRetryableStatus(error.status)));
          if (fatal || attempt === cfg.maxRetries) throw error;
        } else {
          const aborted = error instanceof Error && error.name === 'AbortError';
          lastError = new LLMError(
            aborted ? 'TIMEOUT' : 'NETWORK_ERROR',
            `${this.provider} ${aborted ? 'request timed out' : 'request failed'}: ${error instanceof Error ? error.message : String(error)}`,
            this.provider,
          );
          if (attempt === cfg.maxRetries) throw lastError;
        }
      }

      // Exponential backoff before retrying (500ms, 1000ms, ...).
      await sleep(Math.min(8000, 500 * Math.pow(2, attempt)));
    }

    throw lastError ?? new LLMError('NETWORK_ERROR', `${this.provider} request failed`, this.provider);
  }
}

/** Build a provider config from optional flat fields (drops undefined entries). */
export function toProviderConfig(input: {
  apiKey?: string | undefined;
  baseUrl?: string | undefined;
  model?: string | undefined;
  timeoutMs?: number | undefined;
  maxTokens?: number | undefined;
  temperature?: number | undefined;
}): LLMProviderConfig {
  const cfg: LLMProviderConfig = {};
  if (input.apiKey !== undefined) cfg.apiKey = input.apiKey;
  if (input.baseUrl !== undefined) cfg.baseUrl = input.baseUrl;
  if (input.model !== undefined) cfg.model = input.model;
  if (input.timeoutMs !== undefined) cfg.timeoutMs = input.timeoutMs;
  if (input.maxTokens !== undefined) cfg.maxTokens = input.maxTokens;
  if (input.temperature !== undefined) cfg.temperature = input.temperature;
  return cfg;
}

/** Factory for a built-in or OpenAI-compatible LLM provider. */
export function createLLMProvider(config: LLMProviderConfig = {}): OpenAICompatibleLLMProvider {
  return new OpenAICompatibleLLMProvider(config);
}

/**
 * Resolve a provider for callers that also support dependency injection:
 * returns `config.provider` when it is already an `LLMProvider`-like object,
 * otherwise constructs one from the legacy flat fields.
 */
export function resolveLLMProvider(
  injected: LLMProvider | undefined,
  legacy: { apiKey?: string; baseUrl?: string; model?: string; tier?: ModelTier; reasoning?: boolean },
): LLMProvider {
  if (injected) return injected;
  const config: LLMProviderConfig = {};
  if (legacy.apiKey) config.apiKey = legacy.apiKey;
  if (legacy.baseUrl) config.baseUrl = legacy.baseUrl;
  if (legacy.model) config.model = legacy.model;
  else if (legacy.reasoning) config.tier = 'strong';
  if (legacy.tier) config.tier = legacy.tier;
  return createLLMProvider(config);
}

// ── Token metering & caching ───────────────────────────────────────────

export interface TokenMeterRecord {
  calls: number;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  byModel: Record<string, TokenUsage>;
}

export interface TokenMeterOptions {
  /** Hard total-token ceiling; requests that would exceed it throw BUDGET_EXCEEDED. */
  maxTotalTokens?: number;
}

/** Provider wrapper that accounts token usage and enforces an optional budget. */
export class MeteredLLMProvider implements LLMProvider {
  readonly inner: LLMProvider;
  private readonly options: TokenMeterOptions;
  private _record: TokenMeterRecord = { calls: 0, promptTokens: 0, completionTokens: 0, totalTokens: 0, byModel: {} };

  constructor(inner: LLMProvider, options: TokenMeterOptions = {}) {
    this.inner = inner;
    this.options = options;
  }

  get id(): string { return this.inner.id; }
  get provider(): string { return this.inner.provider; }
  get model(): string { return this.inner.model; }
  get isConfigured(): boolean { return this.inner.isConfigured; }

  get usage(): Readonly<TokenMeterRecord> {
    return this._record;
  }

  async chat(request: LLMRequest): Promise<LLMResponse> {
    const max = this.options.maxTotalTokens;
    if (max !== undefined && this._record.totalTokens >= max) {
      throw new LLMError(
        'BUDGET_EXCEEDED',
        `Token budget exhausted: ${this._record.totalTokens}/${max} tokens used`,
        this.inner.provider,
      );
    }
    const response = await this.inner.chat(request);
    const prior = this._record.byModel[response.model] ?? { promptTokens: 0, completionTokens: 0, totalTokens: 0 };
    this._record = {
      calls: this._record.calls + 1,
      promptTokens: this._record.promptTokens + response.usage.promptTokens,
      completionTokens: this._record.completionTokens + response.usage.completionTokens,
      totalTokens: this._record.totalTokens + response.usage.totalTokens,
      byModel: {
        ...this._record.byModel,
        [response.model]: {
          promptTokens: prior.promptTokens + response.usage.promptTokens,
          completionTokens: prior.completionTokens + response.usage.completionTokens,
          totalTokens: prior.totalTokens + response.usage.totalTokens,
        },
      },
    };
    return response;
  }
}

/** Provider wrapper caching deterministic responses keyed by full request payload. */
export class CachingLLMProvider implements LLMProvider {
  readonly inner: LLMProvider;
  private readonly maxEntries: number;
  private readonly cache = new Map<string, LLMResponse>();
  private _hits = 0;
  private _misses = 0;

  constructor(inner: LLMProvider, maxEntries = 256) {
    this.inner = inner;
    this.maxEntries = Math.max(1, maxEntries);
  }

  get id(): string { return this.inner.id; }
  get provider(): string { return this.inner.provider; }
  get model(): string { return this.inner.model; }
  get isConfigured(): boolean { return this.inner.isConfigured; }
  get hits(): number { return this._hits; }
  get misses(): number { return this._misses; }

  async chat(request: LLMRequest): Promise<LLMResponse> {
    const key = JSON.stringify({
      m: request.messages,
      model: request.model,
      t: request.temperature,
      x: request.maxTokens,
      j: request.json,
      r: request.reasoning,
      e: request.extraBody,
    });
    const cached = this.cache.get(key);
    if (cached) {
      this._hits++;
      // Refresh recency for LRU eviction.
      this.cache.delete(key);
      this.cache.set(key, cached);
      return cached;
    }
    this._misses++;
    const response = await this.inner.chat(request);
    if (this.cache.size >= this.maxEntries) {
      const oldest = this.cache.keys().next().value;
      if (oldest !== undefined) this.cache.delete(oldest);
    }
    this.cache.set(key, response);
    return response;
  }
}

// ── Embedding provider ─────────────────────────────────────────────────

const EMBEDDING_PRESETS = {
  zhipu: {
    baseUrl: 'https://open.bigmodel.cn/api/paas/v4',
    model: 'embedding-3',
    envKey: ['ZHIPU_EMBEDDING_API_KEY', 'ZHIPU_API_KEY', 'ZHIPUAI_API_KEY'],
    envModel: 'ZHIPU_EMBEDDING_MODEL',
    envBaseUrl: 'ZHIPU_EMBEDDING_BASE_URL',
  },
  'openai-compatible': {
    baseUrl: 'https://api.openai.com/v1',
    model: 'text-embedding-3-small',
    envKey: ['OPENAI_API_KEY', 'LLM_API_KEY'],
    envModel: 'EMBEDDING_MODEL',
    envBaseUrl: 'EMBEDDING_BASE_URL',
  },
} as const;

interface RawEmbeddingResponse {
  data?: Array<{ embedding?: number[]; index?: number }>;
  usage?: RawUsage;
  model?: string;
}

/** OpenAI-compatible embedding provider (Zhipu `embedding-3` by default). */
export class OpenAICompatibleEmbeddingProvider implements EmbeddingProvider {
  readonly provider: string;
  readonly model: string;
  readonly dimensions: number | null;
  readonly isConfigured: boolean;
  private readonly config: Required<Omit<EmbeddingProviderConfig, 'dimensions' | 'headers' | 'fetchImpl'>> & {
    headers: Readonly<Record<string, string>>;
    fetchImpl: typeof fetch;
  };

  constructor(config: EmbeddingProviderConfig = {}) {
    const provider = config.provider ?? (envValue('ZHIPU_API_KEY') || envValue('ZHIPUAI_API_KEY') ? 'zhipu' : 'openai-compatible');
    const preset = EMBEDDING_PRESETS[provider];
    const apiKey = config.apiKey ?? preset.envKey.map(envValue).find(v => v !== undefined) ?? '';
    this.provider = provider;
    this.model = config.model ?? (preset.envModel ? envValue(preset.envModel) : undefined) ?? preset.model;
    this.dimensions = config.dimensions ?? null;
    this.isConfigured = apiKey.length > 0;
    this.config = {
      provider,
      apiKey,
      baseUrl: (config.baseUrl ?? (preset.envBaseUrl ? envValue(preset.envBaseUrl) : undefined) ?? preset.baseUrl).replace(/\/+$/, ''),
      model: this.model,
      timeoutMs: config.timeoutMs ?? DEFAULT_TIMEOUT_MS,
      maxRetries: config.maxRetries ?? DEFAULT_MAX_RETRIES,
      headers: config.headers ?? {},
      fetchImpl: config.fetchImpl ?? fetch,
    };
  }

  get id(): string {
    return `${this.provider}:${this.model}`;
  }

  async embed(request: EmbeddingRequest): Promise<EmbeddingResponse> {
    const cfg = this.config;
    if (request.input.length === 0) {
      return { vectors: [], model: request.model ?? cfg.model, provider: this.provider, usage: { promptTokens: 0, completionTokens: 0, totalTokens: 0 } };
    }
    if (!cfg.apiKey) {
      throw new LLMError('NO_API_KEY', `${this.provider} embedding API key is not configured`, this.provider);
    }

    const model = request.model ?? cfg.model;
    const body: Record<string, unknown> = { model, input: [...request.input] };
    if (this.dimensions !== null) body['dimensions'] = this.dimensions;
    const url = `${cfg.baseUrl}/embeddings`;
    let lastError: LLMError | null = null;

    for (let attempt = 0; attempt <= cfg.maxRetries; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), cfg.timeoutMs);
      try {
        const response = await cfg.fetchImpl(url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: `Bearer ${cfg.apiKey}`,
            ...cfg.headers,
          },
          body: JSON.stringify(body),
          signal: controller.signal,
        });
        clearTimeout(timer);

        if (!response.ok) {
          lastError = new LLMError('HTTP_ERROR', `${this.provider} embedding request failed with HTTP ${response.status}`, this.provider, response.status);
          if (!isRetryableStatus(response.status) || attempt === cfg.maxRetries) throw lastError;
        } else {
          const parsed = (await response.json()) as RawEmbeddingResponse;
          const vectors = (parsed.data ?? [])
            .slice()
            .sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
            .map(item => item.embedding ?? []);
          if (vectors.length !== request.input.length || vectors.some(v => v.length === 0)) {
            throw new LLMError('INVALID_RESPONSE', `${this.provider} returned malformed embeddings`, this.provider);
          }
          return {
            vectors,
            model: parsed.model ?? model,
            provider: this.provider,
            usage: parseUsage(parsed.usage, []),
          };
        }
      } catch (error) {
        clearTimeout(timer);
        if (error instanceof LLMError) {
          lastError = error;
          const fatal = error.code === 'INVALID_RESPONSE'
            || (error.code === 'HTTP_ERROR' && (error.status === undefined || !isRetryableStatus(error.status)));
          if (fatal || attempt === cfg.maxRetries) throw error;
        } else {
          const aborted = error instanceof Error && error.name === 'AbortError';
          lastError = new LLMError(
            aborted ? 'TIMEOUT' : 'NETWORK_ERROR',
            `${this.provider} embedding ${aborted ? 'timed out' : 'failed'}: ${error instanceof Error ? error.message : String(error)}`,
            this.provider,
          );
          if (attempt === cfg.maxRetries) throw lastError;
        }
      }
      await sleep(Math.min(8000, 500 * Math.pow(2, attempt)));
    }
    throw lastError ?? new LLMError('NETWORK_ERROR', `${this.provider} embedding failed`, this.provider);
  }
}

export function createEmbeddingProvider(config: EmbeddingProviderConfig = {}): OpenAICompatibleEmbeddingProvider {
  return new OpenAICompatibleEmbeddingProvider(config);
}

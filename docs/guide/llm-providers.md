# Pluggable LLM and Embedding Providers

Every LLM-dependent component in `@agentix-e/causality-analyzer-pipeline` accepts
an `LLMProvider` instead of a hardcoded endpoint. Built-in presets cover
DeepSeek and Zhipu (GLM), and any OpenAI-compatible endpoint can be configured
or injected as a custom implementation.

API keys are read from environment variables only (`DEEPSEEK_API_KEY`,
`ZHIPU_API_KEY` / `ZHIPUAI_API_KEY`). They are never persisted or included in
error messages.

## Built-in providers

| Provider | Base URL | Weak model | Strong (reasoning) model |
|----------|----------|------------|--------------------------|
| `deepseek` | `https://api.deepseek.com/v1` | `deepseek-chat` | `deepseek-reasoner` |
| `zhipu` | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-flash` | `glm-4-plus` |
| `openai-compatible` | custom `baseUrl` | `model` | `model` |

```typescript
import {
  createLLMProvider,
  MeteredLLMProvider,
  CachingLLMProvider,
} from '@agentix-e/causality-analyzer-pipeline';

// Auto-detect provider from environment keys, or select explicitly:
const provider = new CachingLLMProvider(
  new MeteredLLMProvider(
    createLLMProvider({ provider: 'deepseek', tier: 'strong', maxRetries: 3 }),
    { maxTotalTokens: 50_000 },
  ),
);

const response = await provider.chat({
  messages: [{ role: 'user', content: 'Summarize the anomaly evidence.' }],
  json: true,
});
console.log(response.content, response.usage.totalTokens);
```

### Weak and strong models

`tier: 'weak'` uses the non-reasoning chat model; `tier: 'strong'` selects the
reasoning-capable model (deepseek-reasoner, glm-4-plus). For reasoning models,
reasoning tokens are exposed through `response.reasoningContent` and billed in
`response.usage`. Components request stronger reasoning per call with
`reasoning: true`; explicit `model` values always pin the request.
`LLMServiceAdjudicator` defaults to 1,024 completion tokens for reasoning
calls (220 for chat calls) and retries once at up to 2x when a reply is
truncated (`finish_reason=length`), so reasoning models have room for both
their hidden trace and the JSON decision. Its fault-aware prompt treats
`loss`/`delay` latency evidence separately from `cpu`/`mem`/`diskio`
own-resource shifts, includes latency-hierarchy summaries (baseline, p50/p90
medians with absolute deltas), and overrides must clear a combined guard:
when the leader has rising-median evidence the chosen candidate's strongest
rising single-metric raw score must match it (`minEvidenceRatio`, default
`1`); when the leader has none, the chosen candidate needs either rising
evidence or peak-raw dominance; for `loss`/`delay` faults a `tail` candidate
cannot displace a `broad` leader without a larger absolute p50 increase. `reasoning:
true` adds a propose-and-audit pass that compares the leader against a
challenger (the first-pass pick when it differs, otherwise the strongest
rising-evidence candidate clearing the guard) and confirms or revises the
choice; the audit is skipped when no challenger could change the guarded
decision.

## Custom providers

Inject any object implementing `LLMProvider`:

```typescript
import type { LLMProvider, LLMRequest, LLMResponse } from '@agentix-e/causality-analyzer-pipeline';

const myProvider: LLMProvider = {
  id: 'internal:my-model',
  provider: 'internal',
  model: 'my-model',
  isConfigured: true,
  async chat(request: LLMRequest): Promise<LLMResponse> {
    // call your gateway and return content, model, provider, usage
  },
};

const agent = new RCAgent({ provider: myProvider, reasoning: true });
```

`LLMProviderConfig` also accepts `baseUrl`, `apiKey`, `model`, `headers`,
`extraBody`, `timeoutMs`, `maxRetries`, and a custom `fetchImpl` for testing or
gateway routing. Environment overrides (`DEEPSEEK_BASE_URL`, `ZHIPU_MODEL`,
`LLM_BASE_URL`, ...) let CI and hosted runners switch gateways without code changes.

## Embedding providers

```typescript
import { createEmbeddingProvider } from '@agentix-e/causality-analyzer-pipeline';

const embedder = createEmbeddingProvider({
  provider: 'zhipu',
  model: 'embedding-3',
  dimensions: 1024,
});
const { vectors, usage } = await embedder.embed({ input: ['cpu saturation'] });
```

The pipeline also ships `@agentix-e/causality-analyzer-embed-code-node`, an
offline ONNX-based fallback that requires no API key. Use it when the remote
embedding quota is exhausted or network access is restricted.

## Cost control

- `MeteredLLMProvider` records calls/tokens overall and per model, and enforces
  a hard `maxTotalTokens` ceiling (`BUDGET_EXCEEDED`).
- `CachingLLMProvider` keys responses by full request payload to avoid duplicate
  benchmark calls.
- Benchmark runners accept provider/model overrides and report token usage so
  evaluation cost stays predictable and comparable.

import { describe, it, expect } from 'vitest';
import {
  LLMServiceAdjudicator,
  buildAdjudicationMessages,
  type AdjudicationCandidate,
} from '../agent/llm-adjudicator.js';
import type { LLMProvider, LLMRequest, LLMResponse } from '../llm/provider.js';

const edge = (caller: string, callee: string) => ({ caller, callee });

function candidate(service: string, score: number, extra?: Partial<AdjudicationCandidate>): AdjudicationCandidate {  return {
    service,
    score,
    confidence: 0.5,
    topMetrics: [
      { column: `${service}_cpu`, score: score / 2, rawScore: score * 2, scaleSource: 'iqr' },
    ],
    ...extra,
  };
}

class StubProvider implements LLMProvider {
  readonly id = 'stub:model';
  readonly provider = 'stub';
  readonly model = 'model';
  readonly isConfigured: boolean;
  requests: LLMRequest[] = [];
  private readonly impl: (req: LLMRequest) => Promise<LLMResponse>;

  constructor(impl: (req: LLMRequest) => Promise<LLMResponse>, configured = true) {
    this.impl = impl;
    this.isConfigured = configured;
  }

  chat(request: LLMRequest): Promise<LLMResponse> {
    this.requests.push(request);
    return this.impl(request);
  }
}

function reply(content: string, total = 100): LLMResponse {
  return {
    content,
    model: 'model',
    provider: 'stub',
    usage: { promptTokens: total - 10, completionTokens: 10, totalTokens: total },
  };
}

describe('buildAdjudicationMessages', () => {
  it('renders candidates, metrics and optional context', () => {
    const input = {
      system: 'Online Boutique',
      faultHint: 'loss',
      candidates: [
        candidate('a', 4.2, {
          confidence: 0.4,
          topMetrics: [
            { column: 'a_cpu', score: 2.1, rawScore: 4.2, scaleSource: 'iqr' },
            { column: 'a_mem', score: 1.1, rawScore: 2.2, scaleSource: 'floor' },
          ],
        }),
        candidate('b', 3.1),
      ],
    };
    const out = buildAdjudicationMessages(input, 5, 3);
    expect(out.system).toContain('root cause analysis expert');
    expect(out.user).toContain('System: Online Boutique');
    expect(out.user).toContain('Fault hint: loss');
    expect(out.user).toContain('1. a score=4.20 share=0.40');
    expect(out.user).toContain('a_cpu (raw=4.20, score=2.10, scale=iqr)');
    expect(out.user).toContain('a_mem (raw=2.20, score=1.10, scale=floor)');
    expect(out.user).toContain('2. b score=3.10 share=0.50');
    expect(out.user).toContain('Keep candidate 1 unless');
    expect(out.user).toContain('loss or delay faults');
    expect(out.user).toContain('cpu, mem or diskio faults');
    expect(out.user).toContain('Do not assume a call direction you cannot verify');
    expect(out.user).not.toContain('risingRaw=');
    expect(out.user).not.toContain('Call topology (caller');
    expect(out.user).not.toContain('Code-level fault hint');
    expect(out.shown.map(c => c.service)).toEqual(['a', 'b']);
  });

  it('renders verified candidate call topology edges and ignores malformed ones', () => {
    const out = buildAdjudicationMessages(
      {
        faultHint: 'f1',
        candidates: [
          candidate('frontendservice', 5),
          candidate('checkout', 4),
          candidate('paymentservice', 3),
        ],
        traceTopology: [
          edge('frontend', 'checkout'),
          edge('checkout', 'payment'),
          edge('frontend', 'checkout'),
          edge('checkout', 'frontend'),
          edge('frontend', 'unknown'),
          edge('', 'checkout'),
          edge('checkout', 'checkout'),
          null as never,
          { caller: 1, callee: 'checkout' } as never,
          { caller: 'checkout', callee: 2 } as never,
        ],
      },
      5,
      3,
    );
    const line = out.user.split('\n').find(l => l.startsWith('Call topology (caller'));
    expect(line).toBe('Call topology (caller -> callee among candidates): checkout -> frontendservice; checkout -> paymentservice; frontendservice -> checkout');
    expect(out.user).not.toContain('unknown');
  });

  it('omits topology lines without usable candidate edges', () => {
    const candidates = [candidate('a', 5), candidate('b', 4)];
    const empty = buildAdjudicationMessages({ candidates, traceTopology: [] }, 5, 3);
    expect(empty.user).not.toContain('Call topology (caller');
    const nonArray = buildAdjudicationMessages({ candidates, traceTopology: 'bad' as never }, 5, 3);
    expect(nonArray.user).not.toContain('Call topology (caller');
    const single = buildAdjudicationMessages({ candidates: [candidate('a', 5)], traceTopology: [edge('a', 'b')] }, 5, 3);
    expect(single.user).not.toContain('Call topology (caller');
    const aliasOnly = buildAdjudicationMessages(
      { candidates: [candidate('frontendservice', 5), candidate('checkout', 4)], traceTopology: [edge('frontend', 'frontend')] },
      5,
      3,
    );
    expect(aliasOnly.user).not.toContain('Call topology (caller');
    const unknownOnly = buildAdjudicationMessages({ candidates, traceTopology: [edge('a', 'z')] }, 5, 3);
    expect(unknownOnly.user).not.toContain('Call topology (caller');
    const blankKeys = buildAdjudicationMessages(
      { candidates: [candidate('---', 5), candidate('b', 4)], traceTopology: [edge('---', 'b')] },
      5,
      3,
    );
    expect(blankKeys.user).not.toContain('Call topology (caller');
    const noEdges = buildAdjudicationMessages({ faultHint: 'f1', candidates, traceTopology: [edge('b', 'a')] }, 5, 3);
    expect(noEdges.user).toContain('Call topology (caller -> callee among candidates): b -> a');
  });

  it('adds the code-fault rule for f-number and code hints only', () => {
    const candidates = [candidate('a', 5), candidate('b', 4)];
    for (const faultHint of ['f1', 'f4', ' F12 ', 'code', 'CODE', 'code-fault', 'code_fault']) {
      const out = buildAdjudicationMessages({ candidates, faultHint }, 5, 3);
      expect(out.user).toContain('Code-level fault hint: upstream callers often show propagated errors');
      expect(out.user).toContain('risingRaw=');
      expect(out.user.indexOf('Code-level fault hint')).toBeLessThan(out.user.indexOf('- Output exactly:'));
    }
    for (const faultHint of ['loss', 'cpu', 'f', 'fault', 'codex', 'code.fault']) {
      const out = buildAdjudicationMessages({ candidates, faultHint }, 5, 3);
      expect(out.user).not.toContain('Code-level fault hint');
      expect(out.user).not.toContain('risingRaw=');
    }
  });

  it('omits optional context and caps candidates and metrics', () => {
    const many = ['a', 'b', 'c', 'd'].map((s, i) =>
      candidate(s, 10 - i, {
        topMetrics: [
          { column: `${s}_1`, score: 1, rawScore: 1, scaleSource: 'iqr' },
          { column: `${s}_2`, score: 1, rawScore: 1, scaleSource: 'iqr' },
          { column: `${s}_3`, score: 1, rawScore: 1, scaleSource: 'iqr' },
          { column: `${s}_4`, score: 1, rawScore: 1, scaleSource: 'iqr' },
        ],
      }),
    );
    const out = buildAdjudicationMessages({ candidates: many }, 2, 2);
    expect(out.user).not.toContain('System:');
    expect(out.user).not.toContain('Fault hint:');
    expect(out.shown).toHaveLength(2);
    expect(out.user).not.toContain('d_');
    expect(out.user).toContain('a_2');
    expect(out.user).not.toContain('a_3');
    // Non-finite numbers render as 0.00 rather than NaN.
    const nan = buildAdjudicationMessages(
      { candidates: [candidate('x', Number.NaN, { topMetrics: [] })] },
      5,
      3,
    );
    expect(nan.user).toContain('score=0.00');
  });

  it('renders median transitions when pre/post values are supplied', () => {
    const out = buildAdjudicationMessages(
      {
        candidates: [
          candidate('a', 4.2, {
            topMetrics: [
              { column: 'a_latency-90', score: 2.1, rawScore: 4.2, scaleSource: 'floor', preMedian: 0.0082, postMedian: 0.0954, preScale: 0.00246 },
              { column: 'a_mem', score: 1.1, rawScore: 2.2, scaleSource: 'iqr', preMedian: 9.1e6, postMedian: 1.19e7 },
              { column: 'a_cpu', score: 0.1, rawScore: 0.2, scaleSource: 'none', preMedian: Number.NaN, postMedian: 1 },
              { column: 'a_latency-50', score: 9.6, rawScore: 9.6, scaleSource: 'floor', preMedian: 0.00042, postMedian: 0.00164 },
              { column: 'a_error', score: 0, rawScore: 0, scaleSource: 'none', preMedian: 0, postMedian: 0 },
            ],
          }),
        ],
      },
      5,
      5,
    );
    expect(out.user).toContain('a_latency-90 0.0082->0.0954 (raw=4.20, score=2.10, scale=floor)');
    expect(out.user).toContain('a_mem 9.1e+6->1.2e+7 (raw=2.20, score=1.10, scale=iqr)');
    expect(out.user).toContain('a_latency-50 4.2e-4->0.00164 (raw=9.60, score=9.60, scale=floor)');
    expect(out.user).toContain('a_error 0->0 (raw=0.00, score=0.00, scale=none)');
    expect(out.user).not.toContain('a_cpu NaN');
    expect(out.user).toContain('a_cpu (raw=0.20, score=0.10, scale=none)');
    expect(out.user).toContain('median before->after');
  });

  it('renders latency hierarchy evidence with absolute deltas and pattern', () => {
    const out = buildAdjudicationMessages(
      {
        candidates: [
          candidate('orders', 5, {
            latency: {
              baseline: 0.35,
              baselinePercentile: 0.8,
              p50Pre: 0.35,
              p50Post: 1.57,
              p50RawScore: 11.6,
              p90Pre: 1.6353,
              p90Post: 2.3315,
              p90RawScore: 1.4,
              pattern: 'broad',
            },
          }),
          candidate('payment', 6, {
            latency: {
              baseline: 0.00264,
              baselinePercentile: Number.NaN,
              p50Pre: 0.01,
              p50Post: 0.00264,
              p90RawScore: 153,
              p50RawScore: 0,
              pattern: 'tail',
            },
          }),
          candidate('plain', 3),
        ],
      },
      5,
      3,
    );
    expect(out.user).toContain(
      'latency: baseline=0.35, pct=0.80, ' +
      'p50 0.35->1.57 (d=+1.22, raw=11.60), ' +
      'p90 1.64->2.33 (d=+0.696, raw=1.40), pattern=broad',
    );
    // Non-finite percentile is omitted; missing p90 pre/post falls back to raw only;
    // a downward median delta keeps the explicit minus sign.
    expect(out.user).toContain(
      'latency: baseline=0.00264, p50 0.01->0.00264 (d=-0.00736, raw=0.00), ' +
      'p90 (raw=153.00), pattern=tail',
    );
    expect(out.user).not.toContain('pct=NaN');
    expect(out.user).toContain('3. plain score=3.00 share=0.50 | metrics:');
    expect(out.user).not.toContain('plain | metrics: plain | latency');
    expect(out.user).toContain('Callers inherit callee latency');
  });

  it('treats zero caps as at least one candidate and one metric', () => {
    const out = buildAdjudicationMessages(
      { candidates: [candidate('a', 1), candidate('b', 2)] },
      0,
      0,
    );
    expect(out.shown).toHaveLength(1);
    expect(out.user).toContain('a_cpu');
    expect(out.user).not.toContain('2. b');
  });
});

describe('LLMServiceAdjudicator', () => {
  it('rejects empty candidate lists and exposes provider configuration', async () => {
    const provider = new StubProvider(async () => reply('{}'));
    const adj = new LLMServiceAdjudicator({ provider });
    expect(adj.isConfigured).toBe(true);
    await expect(adj.adjudicate({ candidates: [] })).rejects.toThrow(/at least one candidate/);
  });

  it('returns the statistical top candidate when the provider is not configured', async () => {
    const provider = new StubProvider(async () => reply('{}'), false);
    const adj = new LLMServiceAdjudicator({ provider });
    expect(adj.isConfigured).toBe(false);
    const decision = await adj.adjudicate({ candidates: [candidate('a', 2), candidate('b', 1)] });
    expect(decision.service).toBe('a');
    expect(decision.usedFallback).toBe(true);
    expect(decision.error).toBe('provider not configured');
    expect(decision.usage.totalTokens).toBe(0);
    expect(provider.requests).toHaveLength(0);
  });

  it('parses a JSON answer, normalizes the service name and forwards request options', async () => {
    const provider = new StubProvider(async () =>
      reply('Here you go:\n```json\n{"service":"  BETA ","confidence":0.83,"reason":" cpu   spike on beta "}\n```', 120),
    );
    const adj = new LLMServiceAdjudicator({
      provider,
      maxCandidates: 3,
      maxMetricsPerCandidate: 2,
      maxTokens: 180,
      reasoning: true,
      temperature: 0.2,
    });
    const decision = await adj.adjudicate({
      system: 'Sock Shop',
      candidates: [
        candidate('alpha', 3, { confidence: 0.6 }),
        candidate('Beta', 2, {
          confidence: 0.4,
          topMetrics: [{ column: 'Beta_cpu', score: 2, rawScore: 6, scaleSource: 'iqr' }],
        }),
      ],
    });
    expect(decision).toMatchObject({
      service: 'Beta',
      confidence: 0.83,
      rationale: 'cpu spike on beta',
      usedFallback: false,
      // Reasoning-tier overrides run a second confirmation call.
      usage: { promptTokens: 220, completionTokens: 20, totalTokens: 240 },
    });
    expect(decision.error).toBeUndefined();
    expect(decision.latencyMs).toBeGreaterThanOrEqual(0);
    expect(provider.requests).toHaveLength(2);
    const req = provider.requests[0]!;
    expect(req.reasoning).toBe(true);
    expect(req.json).toBe(true);
    expect(req.temperature).toBe(0.2);
    expect(req.maxTokens).toBe(180);
    expect(req.messages[0]!.role).toBe('system');
    expect(req.messages[1]!.content).toContain('1. alpha score=3.00');
  });

  it('falls back on provider errors including non-Error throws', async () => {
    const provider = new StubProvider(async () => {
      throw 'boom';
    });
    const adj = new LLMServiceAdjudicator({ provider });
    const decision = await adj.adjudicate({ candidates: [candidate('a', 2, { confidence: 0.7 })] });
    expect(decision.usedFallback).toBe(true);
    expect(decision.service).toBe('a');
    expect(decision.confidence).toBe(0.7);
    expect(decision.rationale).toContain('boom');
    expect(decision.error).toContain('boom');
    expect(decision.usage.totalTokens).toBe(0);
  });

  it('records Error messages from rejected providers', async () => {
    const provider = new StubProvider(async () => {
      throw new Error('TIMEOUT after 30000ms');
    });
    const adj = new LLMServiceAdjudicator({ provider });
    const decision = await adj.adjudicate({ candidates: [candidate('a', 2)] });
    expect(decision.usedFallback).toBe(true);
    expect(decision.error).toContain('TIMEOUT');
  });

  it('falls back on non-JSON, non-object and empty-service replies', async () => {
    const cases: Array<[string, RegExp]> = [
      ['no braces here', /invalid JSON response/],
      ['[1,2,3]', /invalid JSON response/],
      ['{"service":', /invalid JSON response/],
      ['{bad json}', /invalid JSON response/],
      ['{"confidence": 0.9}', /service not in candidate list: \(empty\)/],
      ['{"service": "unknown-service"}', /service not in candidate list: unknown-service/],
    ];
    for (const [content, pattern] of cases) {
      const provider = new StubProvider(async () => reply(content));
      const adj = new LLMServiceAdjudicator({ provider });
      const decision = await adj.adjudicate({ candidates: [candidate('a', 2), candidate('b', 1)] });
      expect(decision.usedFallback).toBe(true);
      expect(decision.service).toBe('a');
      expect(decision.error).toMatch(pattern);
      expect(decision.usage.totalTokens).toBe(100);
    }
  });

  it('clamps confidence and defaults missing confidence to the candidate share', async () => {
    for (const [conf, expected] of [
      [2.5, 1],
      [-3, 0],
      ['high', 0.6],
      [Number.NaN, 0.6],
    ] as const) {
      const provider = new StubProvider(async () =>
        reply(JSON.stringify({ service: 'a', confidence: conf, reason: 'x' })),
      );
      const adj = new LLMServiceAdjudicator({ provider });
      const decision = await adj.adjudicate({ candidates: [candidate('a', 1, { confidence: 0.6 })] });
      expect(decision.confidence).toBe(expected);
    }
  });

  it('drops non-string rationales and truncates long ones', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'a', confidence: 0.5, reason: 42 })),
    );
    const adj = new LLMServiceAdjudicator({ provider });
    const none = await adj.adjudicate({ candidates: [candidate('a', 1)] });
    expect(none.rationale).toBe('');

    const long = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'a', confidence: 0.5, reason: 'x'.repeat(500) })),
    );
    const truncated = await new LLMServiceAdjudicator({ provider: long, maxRationaleChars: 10 })
      .adjudicate({ candidates: [candidate('a', 1)] });
    expect(truncated.rationale).toHaveLength(10);
    expect(truncated.usedFallback).toBe(false);
  });

  it('uses documented defaults when optional fields are omitted', async () => {
    const provider = new StubProvider(async () => reply('{"service":"s5","confidence":0.5,"reason":"ok"}'));
    const candidates = Array.from({ length: 7 }, (_, i) =>
      candidate(`s${i + 1}`, 10 - i, {
        topMetrics: Array.from({ length: 4 }, (_, j) => ({
          column: `s${i + 1}_m${j}`,
          score: 1,
          rawScore: 1,
          scaleSource: 'iqr',
        })),
      }),
    );
    const adj = new LLMServiceAdjudicator({ provider });
    const decision = await adj.adjudicate({ candidates });
    expect(decision.service).toBe('s5');
    const req = provider.requests[0]!;
    expect(req.maxTokens).toBe(220);
    expect(req.temperature).toBe(0);
    expect(req.reasoning).toBe(false);
    expect(req.messages[1]!.content).not.toContain('s6');
    expect(req.messages[1]!.content).toContain('s1_m2');
    expect(req.messages[1]!.content).not.toContain('s1_m3');
  });

  it('uses a larger default completion budget for reasoning models', async () => {
    const provider = new StubProvider(async () => ({
      ...reply('{"service":"a","confidence":0.5,"reason":"ok"}'),
      finishReason: 'length',
    }));
    const decision = await new LLMServiceAdjudicator({ provider, reasoning: true })
      .adjudicate({ candidates: [candidate('a', 2)] });
    expect(decision.usedFallback).toBe(false);
    expect(provider.requests).toHaveLength(1);
    expect(provider.requests[0]!.maxTokens).toBe(1024);
  });

  it('retries once with a bounded larger cap when a reasoning reply is truncated', async () => {
    let calls = 0;
    const provider = new StubProvider(async () => {
      calls += 1;
      if (calls === 1) {
        return {
          content: '{"service":"b","conf',
          model: 'model',
          provider: 'stub',
          usage: { promptTokens: 100, completionTokens: 220, totalTokens: 320 },
          finishReason: 'length',
        };
      }
      return {
        content: '{"service":"b","confidence":0.8,"reason":"ok"}',
        model: 'model',
        provider: 'stub',
        usage: { promptTokens: 110, completionTokens: 40, totalTokens: 150 },
        finishReason: 'stop',
      };
    });
    const decision = await new LLMServiceAdjudicator({ provider, reasoning: true })
      .adjudicate({
        candidates: [
          candidate('a', 2),
          candidate('b', 1, {
            topMetrics: [{ column: 'b_cpu', score: 1, rawScore: 4, scaleSource: 'iqr' }],
          }),
        ],
      });
    expect(decision.service).toBe('b');
    expect(decision.usedFallback).toBe(false);
    // Truncated first call (320) + retry (150) + audit (150).
    expect(decision.usage).toEqual({ promptTokens: 320, completionTokens: 300, totalTokens: 620 });
    expect(provider.requests).toHaveLength(3);
    expect(provider.requests[0]!.maxTokens).toBe(1024);
    expect(provider.requests[1]!.maxTokens).toBe(2048);
    expect(provider.requests[2]!.maxTokens).toBe(1024);
    expect(provider.requests[2]!.messages[1]!.content).toContain('Audit:');
  });

  it('reports retry failures with accumulated usage', async () => {
    let calls = 0;
    const provider = new StubProvider(async () => {
      calls += 1;
      if (calls === 1) {
        return {
          content: '{"service":',
          model: 'model',
          provider: 'stub',
          usage: { promptTokens: 50, completionTokens: 120, totalTokens: 170 },
          finishReason: 'length',
        };
      }
      throw new Error('rate limited');
    });
    const decision = await new LLMServiceAdjudicator({ provider, maxTokens: 512 })
      .adjudicate({ candidates: [candidate('a', 2)] });
    expect(decision.usedFallback).toBe(true);
    expect(decision.service).toBe('a');
    expect(decision.error).toContain('rate limited');
    expect(decision.usage).toEqual({ promptTokens: 50, completionTokens: 120, totalTokens: 170 });
    expect(provider.requests).toHaveLength(2);
    expect(provider.requests[1]!.maxTokens).toBe(1024);
  });

  it('does not retry once the completion cap reaches the retry ceiling', async () => {
    const provider = new StubProvider(async () => ({
      content: 'still not json',
      model: 'model',
      provider: 'stub',
      usage: { promptTokens: 10, completionTokens: 10, totalTokens: 20 },
      finishReason: 'length',
    }));
    const decision = await new LLMServiceAdjudicator({ provider, maxTokens: 2048 })
      .adjudicate({ candidates: [candidate('a', 2)] });
    expect(decision.usedFallback).toBe(true);
    expect(decision.error).toBe('invalid JSON response');
    expect(provider.requests).toHaveLength(1);
  });

  it('rejects an override that contradicts the peak raw metric evidence', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.9, reason: 'guess' })),
    );
    const adj = new LLMServiceAdjudicator({ provider });
    const decision = await adj.adjudicate({
      candidates: [
        candidate('a', 4, { topMetrics: [{ column: 'a_latency-90', score: 4, rawScore: 9, scaleSource: 'floor' }] }),
        candidate('b', 3, { topMetrics: [{ column: 'b_latency-90', score: 3, rawScore: 5, scaleSource: 'floor' }] }),
      ],
    });
    expect(decision.service).toBe('a');
    expect(decision.usedFallback).toBe(true);
    expect(decision.error).toContain('override rejected: b peak raw 5.00 is below a peak raw 9.00');
    expect(decision.usage.totalTokens).toBe(100);
  });

  it('accepts an override supported by an equal or stronger peak raw score', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'larger raw spike' })),
    );
    const decisions = [];
    for (const raw of [9, 12]) {
      decisions.push(await new LLMServiceAdjudicator({ provider }).adjudicate({
        candidates: [
          candidate('a', 4, { topMetrics: [{ column: 'a_latency-90', score: 4, rawScore: 9, scaleSource: 'floor' }] }),
          candidate('b', 3, { topMetrics: [{ column: 'b_latency-90', score: 3, rawScore: raw, scaleSource: 'floor' }] }),
        ],
      }));
    }
    for (const decision of decisions) {
      expect(decision.service).toBe('b');
      expect(decision.usedFallback).toBe(false);
      expect(decision.confidence).toBe(0.8);
    }
  });

  it('keeps the peak-raw guard even when latency evidence is attached', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'orders', confidence: 0.72, reason: 'median shift' })),
    );
    const base = candidate('payment', 6, {
      topMetrics: [{ column: 'payment_latency-90', score: 153, rawScore: 153, scaleSource: 'floor' }],
      latency: {
        baseline: 0.00264,
        p50Pre: 0.00264,
        p50Post: 0.01,
        p50RawScore: 9.3,
        p90RawScore: 153,
        pattern: 'tail',
      },
    });
    const broad = candidate('orders', 5, {
      topMetrics: [{ column: 'orders_latency-50', score: 11.6, rawScore: 11.6, scaleSource: 'floor' }],
      latency: {
        baseline: 0.35,
        p50Pre: 0.35,
        p50Post: 1.57,
        p50RawScore: 11.6,
        p90RawScore: 1.4,
        pattern: 'broad',
      },
    });
    const rejected = await new LLMServiceAdjudicator({ provider }).adjudicate({
      candidates: [base, broad],
    });
    expect(rejected.service).toBe('payment');
    expect(rejected.usedFallback).toBe(true);
    expect(rejected.error).toContain('override rejected');
    expect(provider.requests).toHaveLength(1);
  });

  it('confirms reasoning-tier overrides through a propose-and-audit call', async () => {
    const confirm = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (user.includes('Audit:')) {
        return { ...reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'confirmed' }), 140) };
      }
      return reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'stronger raw spike' }), 120);
    });
    const decision = await new LLMServiceAdjudicator({ provider: confirm, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_latency-90', score: 4, rawScore: 9, scaleSource: 'floor' }],
          latency: { baseline: 0.2, p50RawScore: 1, p90RawScore: 9, pattern: 'tail' },
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_latency-90', score: 3, rawScore: 12, scaleSource: 'floor' }],
          latency: { baseline: 0.01, p50RawScore: 1, p90RawScore: 12, pattern: 'tail' },
        }),
      ],
    });
    expect(decision.service).toBe('b');
    expect(decision.usedFallback).toBe(false);
    expect(decision.usage.totalTokens).toBe(260);
    expect(confirm.requests).toHaveLength(2);
    const auditPrompt = confirm.requests[1]!.messages[1]!.content;
    expect(auditPrompt).toContain('Audit: initial selection is b');
    expect(auditPrompt).toContain('Compare a and b directly using effective scores and rising metric shifts: keep a unless b shows clearly stronger rising direct evidence');
    expect(confirm.requests[1]!.maxTokens).toBe(1024);
  });

  it('retries a truncated audit verdict once at a bounded larger cap', async () => {
    const provider = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (!user.includes('Audit:')) {
        return reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'first pass' }), 80);
      }
      if (req.maxTokens === 1024) {
        return {
          content: '{"service":"b","co',
          model: 'model',
          provider: 'stub',
          usage: { promptTokens: 60, completionTokens: 40, totalTokens: 100 },
          finishReason: 'length',
        };
      }
      return reply(JSON.stringify({ service: 'b', confidence: 0.9, reason: 'confirmed' }), 120);
    });
    const decision = await new LLMServiceAdjudicator({ provider, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, { topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }] }),
        candidate('b', 3, { topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' }] }),
      ],
    });
    expect(decision.service).toBe('b');
    expect(decision.usedFallback).toBe(false);
    // first pass 80 + truncated audit 100 + retried audit 120
    expect(decision.usage.totalTokens).toBe(300);
    expect(provider.requests).toHaveLength(3);
    expect(provider.requests[1]!.maxTokens).toBe(1024);
    expect(provider.requests[2]!.maxTokens).toBe(2048);
  });

  it('applies audit verdicts and falls back on malformed or failed audits', async () => {
    const votes = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (!user.includes('Audit:')) {
        return reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'first pass' }), 80);
      }
      return reply(JSON.stringify({ service: 'a', confidence: 0.9, reason: 'keep leader' }), 70);
    });
    const revised = await new LLMServiceAdjudicator({ provider: votes, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }],
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' }],
        }),
      ],
    });
    expect(revised.service).toBe('a');
    expect(revised.usedFallback).toBe(false);
    expect(revised.confidence).toBe(0.9);
    expect(revised.rationale).toBe('keep leader');
    expect(revised.usage.totalTokens).toBe(150);

    const invalid = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (user.includes('Audit:')) return reply('not json', 50);
      return reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'first pass' }), 60);
    });
    const invalidVerdict = await new LLMServiceAdjudicator({ provider: invalid, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }],
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' }],
        }),
      ],
    });
    expect(invalidVerdict.service).toBe('a');
    expect(invalidVerdict.usedFallback).toBe(true);
    expect(invalidVerdict.error).toBe('audit rejected: invalid response');
    expect(invalidVerdict.usage.totalTokens).toBe(110);

    const outsider = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (user.includes('Audit:')) {
        return reply(JSON.stringify({ service: 'zeta', confidence: 0.9, reason: 'out of pair' }), 50);
      }
      return reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'first pass' }), 60);
    });
    const outsiderVerdict = await new LLMServiceAdjudicator({ provider: outsider, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }],
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' }],
        }),
      ],
    });
    expect(outsiderVerdict.service).toBe('a');
    expect(outsiderVerdict.usedFallback).toBe(true);
    expect(outsiderVerdict.error).toBe('audit rejected: zeta');

    const failing = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (user.includes('Audit:')) throw new Error('verifier down');
      return reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'first pass' }), 60);
    });
    const verifyError = await new LLMServiceAdjudicator({ provider: failing, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }],
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' }],
        }),
      ],
    });
    expect(verifyError.service).toBe('a');
    expect(verifyError.usedFallback).toBe(true);
    expect(verifyError.error).toBe('audit error: verifier down');
    expect(verifyError.usage.totalTokens).toBe(60);
  });

  it('skips audit for chat-tier decisions but audits reasoning-tier leader selections', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'stronger raw spike' })),
    );
    const chat = await new LLMServiceAdjudicator({ provider }).adjudicate({
      candidates: [
        candidate('a', 4, { topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }] }),
        candidate('b', 3, { topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' }] }),
      ],
    });
    expect(chat.service).toBe('b');
    expect(chat.usedFallback).toBe(false);
    expect(provider.requests).toHaveLength(1);

    const same = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'a', confidence: 0.9, reason: 'agree' })),
    );
    const keep = await new LLMServiceAdjudicator({ provider: same, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, { topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }] }),
        candidate('b', 3, { topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' }] }),
      ],
    });
    expect(keep.service).toBe('a');
    expect(keep.usedFallback).toBe(false);
    expect(same.requests).toHaveLength(2);
    expect(same.requests[1]!.messages[1]!.content).toContain('Audit: initial selection is a');
    expect(same.requests[1]!.messages[1]!.content).toContain('Compare a and b directly');

    const flip = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (user.includes('Audit:')) {
        return reply(JSON.stringify({ service: 'b', confidence: 0.85, reason: 'runner-up wins' }), 70);
      }
      return reply(JSON.stringify({ service: 'a', confidence: 0.9, reason: 'leader' }), 60);
    });
    const flipped = await new LLMServiceAdjudicator({ provider: flip, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, { topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }] }),
        candidate('b', 3, { topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' }] }),
      ],
    });
    expect(flipped.service).toBe('b');
    expect(flipped.usedFallback).toBe(false);
    expect(flipped.confidence).toBe(0.85);
    expect(flipped.rationale).toBe('runner-up wins');
  });

  it('skips the audit call when the runner-up cannot clear the peak-raw guard', async () => {
    const provider = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      expect(user).not.toContain('Audit:');
      return reply(JSON.stringify({ service: 'a', confidence: 0.9, reason: 'leader' }), 60);
    });
    const decision = await new LLMServiceAdjudicator({ provider, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 4, { topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 9, scaleSource: 'iqr' }] }),
        candidate('b', 3, { topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 5, scaleSource: 'iqr' }] }),
      ],
    });
    expect(decision.service).toBe('a');
    expect(decision.usedFallback).toBe(false);
    expect(provider.requests).toHaveLength(1);
  });

  it('selects the strongest rising-evidence challenger for the audit', async () => {
    const provider = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (user.includes('Audit:')) {
        return reply(JSON.stringify({ service: 'c', confidence: 0.8, reason: 'rising evidence' }), 70);
      }
      return reply(JSON.stringify({ service: 'a', confidence: 0.9, reason: 'leader' }), 60);
    });
    const decision = await new LLMServiceAdjudicator({ provider, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 5, {
          topMetrics: [
            { column: 'a_cpu', score: 5, rawScore: 5, scaleSource: 'floor', preMedian: 10, postMedian: 12 },
          ],
        }),
        candidate('b', 4, {
          topMetrics: [
            { column: 'b_cpu', score: 4, rawScore: 9, scaleSource: 'floor', preMedian: 10, postMedian: 5 },
          ],
        }),
        candidate('c', 3, {
          topMetrics: [
            { column: 'c_cpu', score: 3, rawScore: 7, scaleSource: 'floor', preMedian: 10, postMedian: 15 },
          ],
        }),
      ],
    });
    expect(decision.service).toBe('c');
    expect(decision.usedFallback).toBe(false);
    const auditPrompt = provider.requests[1]!.messages[1]!.content;
    expect(auditPrompt).toContain('2. c');
    expect(auditPrompt).not.toContain('2. b');
  });

  it('skips the audit when no challenger has rising evidence above the guard', async () => {
    const provider = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      expect(user).not.toContain('Audit:');
      return reply(JSON.stringify({ service: 'a', confidence: 0.9, reason: 'leader' }), 60);
    });
    const decision = await new LLMServiceAdjudicator({ provider, reasoning: true }).adjudicate({
      candidates: [
        candidate('a', 5, {
          topMetrics: [
            { column: 'a_cpu', score: 5, rawScore: 5, scaleSource: 'floor', preMedian: 10, postMedian: 12 },
          ],
        }),
        candidate('b', 4, {
          topMetrics: [
            { column: 'b_cpu', score: 4, rawScore: 9, scaleSource: 'floor', preMedian: 10, postMedian: 5 },
          ],
        }),
      ],
    });
    expect(decision.service).toBe('a');
    expect(decision.usedFallback).toBe(false);
    expect(provider.requests).toHaveLength(1);
  });

  it('honours a custom evidence ratio and ignores non-finite raw scores', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.7, reason: 'x' })),
    );
    const strict = await new LLMServiceAdjudicator({ provider, minEvidenceRatio: 1.5 }).adjudicate({
      candidates: [
        candidate('a', 4, { topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 10, scaleSource: 'iqr' }] }),
        candidate('b', 3, {
          topMetrics: [
            { column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr' },
            { column: 'b_mem', score: 1, rawScore: Number.NaN, scaleSource: 'none' },
          ],
        }),
      ],
    });
    expect(strict.service).toBe('a');
    expect(strict.usedFallback).toBe(true);
    expect(strict.error).toContain('override rejected');

    const noEvidence = await new LLMServiceAdjudicator({ provider }).adjudicate({
      candidates: [
        candidate('a', 1, { topMetrics: [] }),
        candidate('b', 0.5, { topMetrics: [] }),
      ],
    });
    expect(noEvidence.service).toBe('b');
    expect(noEvidence.usedFallback).toBe(false);

    const invalidRatio = await new LLMServiceAdjudicator({ provider, minEvidenceRatio: -2 }).adjudicate({
      candidates: [
        candidate('a', 4, { topMetrics: [{ column: 'a_cpu', score: 4, rawScore: 8, scaleSource: 'iqr' }] }),
        candidate('b', 3, { topMetrics: [{ column: 'b_cpu', score: 3, rawScore: 8, scaleSource: 'iqr' }] }),
      ],
    });
    expect(invalidRatio.service).toBe('b');
    expect(invalidRatio.usedFallback).toBe(false);
  });
  it('rejects an override whose rising evidence is weaker than the leader', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'big raw fall' })),
    );
    const decision = await new LLMServiceAdjudicator({ provider }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [
            { column: 'a_cpu', score: 4, rawScore: 10, scaleSource: 'iqr', preMedian: 10, postMedian: 20 },
          ],
        }),
        candidate('b', 3, {
          topMetrics: [
            { column: 'b_mem', score: 3, rawScore: 12, scaleSource: 'iqr', preMedian: 10, postMedian: 5 },
            { column: 'b_cpu', score: 1, rawScore: 4, scaleSource: 'iqr', preMedian: 5, postMedian: 8 },
          ],
        }),
      ],
    });
    expect(decision.service).toBe('a');
    expect(decision.usedFallback).toBe(true);
    expect(decision.error).toContain('override rejected: b rising evidence 4.00 is below a rising evidence 10.00');
  });

  it('allows a rising challenger when the leader has no rising evidence', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'leader only fell' })),
    );
    const decision = await new LLMServiceAdjudicator({ provider }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [
            { column: 'a_mem', score: 4, rawScore: 20, scaleSource: 'iqr', preMedian: 10, postMedian: 5 },
          ],
        }),
        candidate('b', 3, {
          topMetrics: [
            { column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr', preMedian: 5, postMedian: 8 },
          ],
        }),
      ],
    });
    expect(decision.service).toBe('b');
    expect(decision.usedFallback).toBe(false);
  });

  it('rejects a tail override of a broad leader when the p50 increase is not larger', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'tail amplification' })),
    );
    const decision = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'loss',
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_latency-50', score: 4, rawScore: 10, scaleSource: 'floor', preMedian: 1, postMedian: 5 }],
          latency: { baseline: 1, p50Pre: 1, p50Post: 5, p50RawScore: 10, p90RawScore: 4, pattern: 'broad' },
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_latency-90', score: 3, rawScore: 20, scaleSource: 'floor', preMedian: 5, postMedian: 8 }],
          latency: { baseline: 0.01, p50Pre: 0.01, p50Post: 1.5, p50RawScore: 1, p90RawScore: 20, pattern: 'tail' },
        }),
      ],
    });
    expect(decision.service).toBe('a');
    expect(decision.usedFallback).toBe(true);
    expect(decision.error).toBe(
      'override rejected: b tail latency lacks a larger median increase than a',
    );
  });

  it('rejects a tail override with missing p50 windows and allows a larger median increase', async () => {
    const missingPre = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'unknown median' })),
    );
    const rejected = await new LLMServiceAdjudicator({ provider: missingPre }).adjudicate({
      faultHint: 'delay',
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_latency-50', score: 4, rawScore: 10, scaleSource: 'floor' }],
          latency: { baseline: 1, p50Pre: 1, p50Post: 5, p50RawScore: 10, p90RawScore: 4, pattern: 'broad' },
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_latency-90', score: 3, rawScore: 20, scaleSource: 'floor' }],
          latency: { baseline: 0.01, p50RawScore: 1, p90RawScore: 20, pattern: 'tail' },
        }),
      ],
    });
    expect(rejected.service).toBe('a');
    expect(rejected.usedFallback).toBe(true);
    expect(rejected.error).toContain('tail latency lacks a larger median increase');

    const larger = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'larger median' })),
    );
    const allowed = await new LLMServiceAdjudicator({ provider: larger }).adjudicate({
      faultHint: 'loss',
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_latency-50', score: 4, rawScore: 10, scaleSource: 'floor' }],
          latency: { baseline: 1, p50Pre: 1, p50Post: 2, p50RawScore: 10, p90RawScore: 4, pattern: 'broad' },
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_latency-90', score: 3, rawScore: 20, scaleSource: 'floor' }],
          latency: { baseline: 0.01, p50Pre: 0.01, p50Post: 3, p50RawScore: 1, p90RawScore: 20, pattern: 'tail' },
        }),
      ],
    });
    expect(allowed.service).toBe('b');
    expect(allowed.usedFallback).toBe(false);
  });

  it('ignores the broad-tail latency guard when the leader median did not increase', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'flat median' })),
    );
    const decision = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'delay',
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_latency-50', score: 4, rawScore: 10, scaleSource: 'floor' }],
          latency: { baseline: 1, p50Pre: 5, p50Post: 5, p50RawScore: 10, p90RawScore: 4, pattern: 'broad' },
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_latency-90', score: 3, rawScore: 20, scaleSource: 'floor' }],
          latency: { baseline: 0.01, p50Pre: 0.01, p50Post: 0.02, p50RawScore: 1, p90RawScore: 20, pattern: 'tail' },
        }),
      ],
    });
    expect(decision.service).toBe('b');
    expect(decision.usedFallback).toBe(false);
  });
  it('lets stronger rising evidence override a leader with a larger downward peak raw', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'leader peak fell' })),
    );
    const decision = await new LLMServiceAdjudicator({ provider }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [
            { column: 'a_mem', score: 4, rawScore: 30, scaleSource: 'iqr', preMedian: 10, postMedian: 5 },
            { column: 'a_cpu', score: 2, rawScore: 10, scaleSource: 'iqr', preMedian: 5, postMedian: 8 },
          ],
        }),
        candidate('b', 3, {
          topMetrics: [
            { column: 'b_cpu', score: 3, rawScore: 12, scaleSource: 'iqr', preMedian: 5, postMedian: 8 },
          ],
        }),
      ],
    });
    expect(decision.service).toBe('b');
    expect(decision.usedFallback).toBe(false);
  });
  it('falls back to the peak-raw guard when neither candidate has rising evidence', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'b', confidence: 0.8, reason: 'both fell' })),
    );
    const rejected = await new LLMServiceAdjudicator({ provider }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_mem', score: 4, rawScore: 20, scaleSource: 'iqr', preMedian: 10, postMedian: 5 }],
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_mem', score: 3, rawScore: 10, scaleSource: 'iqr', preMedian: 10, postMedian: 5 }],
        }),
      ],
    });
    expect(rejected.service).toBe('a');
    expect(rejected.usedFallback).toBe(true);
    expect(rejected.error).toContain('override rejected: b peak raw 10.00 is below a peak raw 20.00');

    const allowed = await new LLMServiceAdjudicator({ provider }).adjudicate({
      candidates: [
        candidate('a', 4, {
          topMetrics: [{ column: 'a_mem', score: 4, rawScore: 10, scaleSource: 'iqr', preMedian: 10, postMedian: 5 }],
        }),
        candidate('b', 3, {
          topMetrics: [{ column: 'b_mem', score: 3, rawScore: 10, scaleSource: 'iqr', preMedian: 10, postMedian: 5 }],
        }),
      ],
    });
    expect(allowed.service).toBe('b');
    expect(allowed.usedFallback).toBe(false);
  });

  it('rejects an upstream caller override of a rising downstream callee for network faults', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'orders', confidence: 0.8, reason: 'caller tail larger' })),
    );
    const topology = [edge('orders', 'paymentservice')];
    const candidates = [
      candidate('paymentservice', 5, {
        topMetrics: [{ column: 'paymentservice_p90_latency', score: 5, rawScore: 6, scaleSource: 'iqr', preMedian: 0.02, postMedian: 0.05 }],
      }),
      candidate('orders', 4, {
        topMetrics: [{ column: 'orders_p90_latency', score: 4, rawScore: 60, scaleSource: 'iqr', preMedian: 0.01, postMedian: 0.09 }],
      }),
    ];
    const rejected = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'loss',
      candidates,
      traceTopology: topology,
    });
    expect(rejected.service).toBe('paymentservice');
    expect(rejected.usedFallback).toBe(true);
    expect(rejected.error).toContain('override rejected: orders is an upstream caller');

    // Without a rising leader the caller may still be proposed when its raw
    // evidence clears the guard (the leader is downward-dominated).
    const fell = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'loss',
      candidates: [
        candidate('paymentservice', 5, {
          topMetrics: [{ column: 'paymentservice_p90_latency', score: 5, rawScore: 10, scaleSource: 'iqr', preMedian: 0.2, postMedian: 0.05 }],
        }),
        candidate('orders', 4, {
          topMetrics: [{ column: 'orders_p90_latency', score: 4, rawScore: 60, scaleSource: 'iqr', preMedian: 0.01, postMedian: 0.09 }],
        }),
      ],
      traceTopology: topology,
    });
    expect(fell.service).toBe('orders');
    expect(fell.usedFallback).toBe(false);

    // A reverse call direction (choosing the downstream callee of the leader)
    // is not blocked by the upstream-caller guard.
    const allowedTopology = [edge('paymentservice', 'orders')];
    const allowed = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'loss',
      candidates,
      traceTopology: allowedTopology,
    });
    expect(allowed.service).toBe('orders');
    expect(allowed.usedFallback).toBe(false);
  });

  it('rejects a code-fault downstream override with latency-only rising evidence', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'paymentservice', confidence: 0.8, reason: 'callee latency tail' })),
    );
    const topology = [edge('front-end', 'paymentservice')];
    const rejected = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'f3',
      candidates: [
        candidate('front-end', 5, {
          topMetrics: [{ column: 'front-end_socket', score: 5, rawScore: 9, scaleSource: 'iqr', preMedian: 6, postMedian: 52 }],
        }),
        candidate('paymentservice', 4, {
          topMetrics: [{ column: 'paymentservice_latency-50', score: 4, rawScore: 5.6, scaleSource: 'iqr', preMedian: 0.001, postMedian: 0.003 }],
        }),
      ],
      traceTopology: topology,
    });
    expect(rejected.service).toBe('front-end');
    expect(rejected.usedFallback).toBe(true);
    expect(rejected.error).toContain('lacks rising direct own-service evidence');
  });

  it('rejects a downstream code-fault override that lacks rising symptom evidence', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'orders', confidence: 0.8, reason: 'resource counters only' })),
    );
    const topology = [edge('front-end', 'orders')];
    const rejected = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'f1',
      candidates: [
        candidate('front-end', 5, {
          topMetrics: [{
            column: 'front-end_error', score: 4.83, rawScore: 4.83, scaleSource: 'iqr',
            preMedian: 0.267, postMedian: 2.2,
          }],
        }),
        candidate('orders', 1.3, {
          topMetrics: [
            {
              column: 'orders-db_socket', score: 0.67, rawScore: 0.67, scaleSource: 'iqr',
              preMedian: 5, postMedian: 6,
            },
            {
              column: 'orders-db_diskio', score: 0.21, rawScore: 0.21, scaleSource: 'iqr',
              preMedian: 1, postMedian: 1.5,
            },
          ],
        }),
      ],
      traceTopology: topology,
    });
    expect(rejected.service).toBe('front-end');
    expect(rejected.usedFallback).toBe(true);
    expect(rejected.error).toContain('lacks rising error or latency evidence');
  });

  it('rejects a code-fault override from an upstream caller', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'orders', confidence: 0.8, reason: 'caller errors larger' })),
    );
    const topology = [edge('orders', 'paymentservice')];
    const rejected = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'f1',
      candidates: [
        candidate('paymentservice', 5, {
          topMetrics: [{ column: 'paymentservice_socket', score: 5, rawScore: 4, scaleSource: 'iqr', preMedian: 10, postMedian: 20 }],
        }),
        candidate('orders', 4, {
          topMetrics: [{ column: 'orders_error', score: 4, rawScore: 8, scaleSource: 'iqr', preMedian: 0.2, postMedian: 2 }],
        }),
      ],
      traceTopology: topology,
    });
    expect(rejected.service).toBe('paymentservice');
    expect(rejected.usedFallback).toBe(true);
    expect(rejected.error).toContain('override rejected: orders is an upstream caller');
  });

  it('requires substantial direct rising evidence to override a downward-dominated leader', async () => {
    const provider = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'ts-auth-service', confidence: 0.8, reason: 'own resource rise' })),
    );
    const leader = candidate('ts-admin-travel-service', 5, {
      topMetrics: [{ column: 'ts-admin-travel-service_latency-90', score: 5, rawScore: 3.3, scaleSource: 'iqr', preMedian: 0.4, postMedian: 0.004 }],
    });
    const strong = candidate('ts-auth-service', 4, {
      topMetrics: [{ column: 'ts-auth-service_cpu', score: 4, rawScore: 2.78, scaleSource: 'iqr', preMedian: 4.5, postMedian: 8 }],
    });
    const weak = candidate('ts-auth-service', 4, {
      topMetrics: [{ column: 'ts-auth-service_cpu', score: 4, rawScore: 0.4, scaleSource: 'iqr', preMedian: 4.5, postMedian: 5 }],
    });
    const accepted = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'f1',
      candidates: [leader, strong],
    });
    expect(accepted.service).toBe('ts-auth-service');
    expect(accepted.usedFallback).toBe(false);

    const rejected = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'f1',
      candidates: [leader, weak],
    });
    expect(rejected.service).toBe('ts-admin-travel-service');
    expect(rejected.usedFallback).toBe(true);
    expect(rejected.error).toContain('direct rising evidence');

    const latencyOnly = candidate('ts-auth-service', 4, {
      topMetrics: [{ column: 'ts-auth-service_latency-50', score: 4, rawScore: 4, scaleSource: 'iqr', preMedian: 0.001, postMedian: 0.003 }],
    });
    const noDirect = await new LLMServiceAdjudicator({ provider }).adjudicate({
      faultHint: 'f1',
      candidates: [leader, latencyOnly],
    });
    expect(noDirect.service).toBe('ts-admin-travel-service');
    expect(noDirect.error).toContain('lacks rising direct own-service evidence');

    // A ratio below the threshold keeps the override; 0.9 rejects the 0.84 ratio.
    const strict = await new LLMServiceAdjudicator({ provider, codeFaultDownwardLeaderMinRatio: 0.9 }).adjudicate({
      faultHint: 'f1',
      candidates: [leader, strong],
    });
    expect(strict.service).toBe('ts-admin-travel-service');
    // Invalid ratios fall back to the default 0.75.
    const invalid = await new LLMServiceAdjudicator({ provider, codeFaultDownwardLeaderMinRatio: -1 }).adjudicate({
      faultHint: 'f1',
      candidates: [leader, strong],
    });
    expect(invalid.service).toBe('ts-auth-service');
  });

  it('allows a downstream code-fault override with rising evidence and rejects others', async () => {
    const chosenReply = new StubProvider(async () =>
      reply(JSON.stringify({ service: 'orders', confidence: 0.8, reason: 'downstream rising' })),
    );
    const topology = [edge('frontend', 'orders'), edge('orders', 'paymentservice')];
    const candidates = [
      candidate('frontend', 5, {
        topMetrics: [{ column: 'frontend_error', score: 5, rawScore: 100, scaleSource: 'iqr', preMedian: 1, postMedian: 5 }],
      }),
      candidate('orders', 4, {
        topMetrics: [{ column: 'orders_error', score: 4, rawScore: 20, scaleSource: 'iqr', preMedian: 1, postMedian: 4 }],
      }),
    ];
    const allowed = await new LLMServiceAdjudicator({ provider: chosenReply }).adjudicate({
      faultHint: 'f1',
      candidates,
      traceTopology: topology,
    });
    expect(allowed.service).toBe('orders');
    expect(allowed.usedFallback).toBe(false);

    // Below 10% of the leader's rising evidence the exception no longer applies.
    const weak = await new LLMServiceAdjudicator({ provider: chosenReply }).adjudicate({
      faultHint: 'f1',
      candidates: [
        candidate('frontend', 5, {
          topMetrics: [{ column: 'frontend_error', score: 5, rawScore: 100, scaleSource: 'iqr', preMedian: 1, postMedian: 5 }],
        }),
        candidate('orders', 4, {
          topMetrics: [{ column: 'orders_error', score: 4, rawScore: 5, scaleSource: 'iqr', preMedian: 1, postMedian: 4 }],
        }),
      ],
      traceTopology: topology,
    });
    expect(weak.service).toBe('frontend');
    expect(weak.usedFallback).toBe(true);
    expect(weak.error).toContain('override rejected');

    // A leader without rising evidence also permits a downstream rising callee.
    const leaderFell = await new LLMServiceAdjudicator({ provider: chosenReply }).adjudicate({
      faultHint: 'code',
      candidates: [
        candidate('frontend', 5, {
          topMetrics: [{ column: 'frontend_error', score: 5, rawScore: 100, scaleSource: 'iqr', preMedian: 10, postMedian: 5 }],
        }),
        candidate('orders', 4, {
          topMetrics: [{ column: 'orders_error', score: 4, rawScore: 8, scaleSource: 'iqr', preMedian: 1, postMedian: 4 }],
        }),
      ],
      traceTopology: topology,
    });
    expect(leaderFell.service).toBe('orders');
    expect(leaderFell.usedFallback).toBe(false);

    // Wrong direction, no topology or non-code fault hints keep the normal guard.
    const guarded: Array<{
      faultHint?: string;
      traceTopology?: ReturnType<typeof edge>[] | null;
      chosenPeak?: number;
      chosenPost?: number;
    }> = [
      { traceTopology: [edge('orders', 'frontend')] },
      { traceTopology: null },
      { faultHint: 'cpu' },
      { faultHint: 'f1', traceTopology: [edge('frontend', 'orders')], chosenPeak: 20, chosenPost: 0 },
    ];
    for (const extra of guarded) {
      const decision = await new LLMServiceAdjudicator({ provider: chosenReply }).adjudicate({
        ...(extra.faultHint !== undefined ? { faultHint: extra.faultHint } : {}),
        ...(extra.traceTopology !== undefined ? { traceTopology: extra.traceTopology } : {}),
        candidates: [
          candidates[0]!,
          candidate('orders', 4, {
            topMetrics: [{
              column: 'orders_error',
              score: 4,
              rawScore: extra.chosenPeak ?? 20,
              scaleSource: 'iqr',
              preMedian: 1,
              postMedian: extra.chosenPost ?? 4,
            }],
          }),
        ],
      });
      expect(decision.service).toBe('frontend');
      expect(decision.usedFallback).toBe(true);
      expect(decision.error).toContain('override rejected');
    }
  });

  it('audits downstream code-fault challengers with the direct-evidence rule', async () => {
    const provider = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (user.includes('Audit:')) {
        return reply(JSON.stringify({ service: 'orders', confidence: 0.85, reason: 'downstream direct' }), 70);
      }
      return reply(JSON.stringify({ service: 'frontend', confidence: 0.9, reason: 'leader' }), 60);
    });
    const decision = await new LLMServiceAdjudicator({ provider, reasoning: true }).adjudicate({
      faultHint: 'f4',
      traceTopology: [edge('frontend', 'orders')],
      candidates: [
        candidate('frontend', 5, {
          topMetrics: [{ column: 'frontend_error', score: 5, rawScore: 100, scaleSource: 'iqr', preMedian: 1, postMedian: 5 }],
        }),
        candidate('orders', 4, {
          topMetrics: [{ column: 'orders_error', score: 4, rawScore: 20, scaleSource: 'iqr', preMedian: 1, postMedian: 4 }],
        }),
      ],
    });
    expect(decision.service).toBe('orders');
    expect(decision.usedFallback).toBe(false);
    expect(provider.requests).toHaveLength(2);
    const auditPrompt = provider.requests[1]!.messages[1]!.content;
    expect(auditPrompt).toContain('Audit: initial selection is frontend');
    expect(auditPrompt).toContain('keep frontend only if its rising own-service evidence exceeds orders');
    expect(auditPrompt).toContain('a downstream callee with rising direct and error/latency symptom evidence is the likely root cause');
    expect(auditPrompt).toContain('Call topology (caller -> callee among candidates): frontend -> orders');
  });

  it('uses the standard audit rule when a code-fault challenger is not downstream', async () => {
    const provider = new StubProvider(async (req: LLMRequest) => {
      const user = req.messages[1]?.content ?? '';
      if (user.includes('Audit:')) {
        return reply(JSON.stringify({ service: 'frontend', confidence: 0.9, reason: 'keep' }), 70);
      }
      return reply(JSON.stringify({ service: 'frontend', confidence: 0.9, reason: 'leader' }), 60);
    });
    const decision = await new LLMServiceAdjudicator({ provider, reasoning: true }).adjudicate({
      faultHint: 'f4',
      traceTopology: [edge('frontend', 'paymentservice')],
      candidates: [
        candidate('frontend', 5, {
          topMetrics: [{ column: 'frontend_error', score: 5, rawScore: 100, scaleSource: 'iqr', preMedian: 1, postMedian: 5 }],
        }),
        candidate('orders', 4, {
          topMetrics: [{ column: 'orders_error', score: 4, rawScore: 120, scaleSource: 'iqr', preMedian: 1, postMedian: 4 }],
        }),
      ],
    });
    expect(decision.service).toBe('frontend');
    expect(provider.requests).toHaveLength(2);
    const auditPrompt = provider.requests[1]!.messages[1]!.content;
    expect(auditPrompt).toContain('keep frontend unless orders shows clearly stronger rising direct evidence');
  });
});

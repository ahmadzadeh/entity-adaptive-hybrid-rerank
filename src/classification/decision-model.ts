import type {
  Experimental_DecisionModelV4 as DecisionModelV4,
  Experimental_DecisionModelV4Answer as DecisionModelV4Answer,
  Experimental_DecisionModelV4CallOptions as DecisionModelV4CallOptions,
  Experimental_DecisionModelV4Result as DecisionModelV4Result,
} from '@ai-sdk/provider';
import { z } from 'zod';
import type { Env } from '../env';

const answerSchema = z.discriminatedUnion('type', [
  z.object({
    type: z.literal('choice'),
    choice: z.string(),
    confidence: z.number().optional(),
    probabilities: z.record(z.string(), z.number()).optional(),
  }),
  z.object({
    type: z.literal('score'),
    score: z.number(),
    confidence: z.number().optional(),
    probabilities: z.record(z.string(), z.number()).optional(),
  }),
  z.object({ type: z.literal('boolean'), probability: z.number(), confidence: z.number().optional() }),
  z.object({ type: z.literal('refusal') }),
]);

const responseSchema = z.object({
  model: z.string().optional(),
  answers: z.record(z.string(), answerSchema),
  usage: z.object({ input_tokens: z.number().optional(), output_tokens: z.number().optional() }).optional(),
});

export interface SystemOneDecisionModelOptions {
  /** Full endpoint URL, e.g. {LLM_BASE_URL}/v1/systemone. */
  url: string;
  modelId: string;
  headers: Record<string, string>;
  fetch?: typeof fetch;
}

/** Decision model for the gateway's SystemOne endpoint, which takes the `{ model, state, questions }` request as-is. */
export class SystemOneDecisionModel implements DecisionModelV4 {
  readonly specificationVersion = 'v4';
  readonly provider = 'systemone';
  readonly supportedQuestionTypes = ['choice', 'score', 'boolean'] as const;

  constructor(private readonly options: SystemOneDecisionModelOptions) {}

  get modelId(): string {
    return this.options.modelId;
  }

  async doDecide({ state, questions, abortSignal, headers }: DecisionModelV4CallOptions): Promise<DecisionModelV4Result> {
    const response = await (this.options.fetch ?? fetch)(this.options.url, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        ...this.options.headers,
        ...Object.fromEntries(Object.entries(headers ?? {}).filter(([, v]) => v !== undefined)),
      },
      body: JSON.stringify({ model: this.options.modelId, state: toStateText(state), questions }),
      signal: abortSignal,
    });
    const body = await response.json().catch(() => undefined);
    if (!response.ok) {
      const message = (body as { error?: { message?: string }; detail?: unknown } | undefined)?.error?.message;
      throw new Error(`SystemOne responded with HTTP ${response.status}${message ? `: ${message}` : ''}`);
    }

    const parsed = responseSchema.parse(body);
    const confidence: Record<string, number> = {};
    const answers = Object.fromEntries(
      Object.entries(parsed.answers).map(([id, answer]): [string, DecisionModelV4Answer] => {
        if ('confidence' in answer && answer.confidence !== undefined) confidence[id] = answer.confidence;
        const { confidence: _, ...rest } = answer as typeof answer & { confidence?: number };
        return [id, rest as DecisionModelV4Answer];
      }),
    );

    return {
      answers,
      usage: { inputTokens: parsed.usage?.input_tokens, outputTokens: parsed.usage?.output_tokens },
      warnings: [],
      providerMetadata: { systemone: { confidence } },
      response: { modelId: parsed.model ?? this.options.modelId },
    };
  }
}

// The spec sends the query itself as `state`; JSON parts are serialized.
function toStateText(state: DecisionModelV4CallOptions['state']): string {
  return state
    .map(part => {
      if (part.type === 'text') return part.text;
      if (part.type === 'json') return JSON.stringify(part.value);
      throw new Error(`SystemOne does not support ${part.type} state parts`);
    })
    .join('\n');
}

export function createDecisionModel(env: Env): SystemOneDecisionModel {
  return new SystemOneDecisionModel({
    url: `${env.LLM_BASE_URL.replace(/\/+$/, '')}/v1/systemone`,
    modelId: env.DECISION_MODEL_ID,
    headers: env.LLM_API_KEY_HEADER
      ? { [env.LLM_API_KEY_HEADER]: env.LLM_API_KEY }
      : { authorization: `Bearer ${env.LLM_API_KEY}` },
  });
}

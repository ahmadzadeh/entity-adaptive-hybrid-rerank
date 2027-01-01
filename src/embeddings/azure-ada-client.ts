import { z } from 'zod';
import type { EmbedOptions, TextEmbedding, TextEmbedder } from './bge-m3-client';
import { cleanLabel } from './short-label-embedder';

export const ADA_MODEL = 'text-embedding-ada-002';
export const ADA_DIMENSIONS = 1536;

const responseSchema = z.object({
  model: z.string(),
  data: z.array(z.object({ index: z.number().int(), embedding: z.array(z.number()) })),
});

export interface AzureAdaClientOptions {
  /** Azure OpenAI resource URL without a path, e.g. https://<resource>.openai.azure.com */
  endpoint: string;
  apiKey: string;
  deployment?: string;
  timeoutMs?: number;
  fetch?: typeof fetch;
}

/** Port of contact_search/azure_ada.py, so query vectors match the stored embedding_azure_ada columns. */
export class AzureAdaClient {
  readonly #url: string;

  constructor(private readonly options: AzureAdaClientOptions) {
    const url = new URL(options.endpoint);
    if (url.protocol !== 'https:' || url.username || url.password || url.pathname.replace(/\/+$/, '') || url.search || url.hash) {
      throw new Error('OpenAI embedding endpoint must be an HTTPS resource URL without a path or query');
    }
    const deployment = encodeURIComponent(options.deployment ?? 'embedding_dp1');
    this.#url = `${url.origin}/openai/deployments/${deployment}/embeddings?api-version=2023-05-15`;
  }

  async embed(texts: string[], abortSignal?: AbortSignal): Promise<number[][]> {
    const timeoutSignal = AbortSignal.timeout(this.options.timeoutMs ?? 30_000);
    const signal = abortSignal ? AbortSignal.any([timeoutSignal, abortSignal]) : timeoutSignal;
    const response = await (this.options.fetch ?? fetch)(this.#url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'api-key': this.options.apiKey },
      body: JSON.stringify({ input: texts }),
      signal,
      redirect: 'error',
    });
    if (!response.ok) throw new Error(`OpenAI embedding request failed (HTTP ${response.status})`);

    const body = responseSchema.parse(await response.json());
    if (body.model !== ADA_MODEL) throw new Error(`embedding deployment did not return ${ADA_MODEL} embeddings`);
    const records = [...body.data].sort((a, b) => a.index - b.index);
    if (records.length !== texts.length || records.some((record, i) => record.index !== i)) {
      throw new Error('OpenAI embedding returned unexpected embedding indices');
    }
    return records.map(({ embedding }) => {
      if (embedding.length !== ADA_DIMENSIONS) throw new Error(`OpenAI embedding did not return ${ADA_DIMENSIONS}-dimensional embeddings`);
      const norm = Math.hypot(...embedding);
      if (!Number.isFinite(norm) || norm === 0) throw new Error('OpenAI embedding returned a non-finite or zero embedding');
      return embedding.map(value => value / norm);
    });
  }
}

/** OpenAI embedding as the workflow's dense query embedder, matching embedding_azure_ada[_cleaned]. */
export class AdaDenseEmbedder implements TextEmbedder {
  constructor(private readonly client: Pick<AzureAdaClient, 'embed'>, private readonly cleaned: boolean) {}

  async embed(texts: string[], options: EmbedOptions): Promise<TextEmbedding[]> {
    if (options.multiVector) throw new Error(`${ADA_MODEL} does not produce multi-vectors`);
    if (texts.length === 0) return [];
    const labels = texts.map(text => (this.cleaned ? cleanLabel(text) : text));
    if (labels.some(label => !label.trim())) throw new Error('Cannot embed a blank label');
    const vectors = await this.client.embed(labels, options.abortSignal);
    return vectors.map(dense => ({ dense }));
  }
}

import { z } from 'zod';
import { l2Normalize } from '../scoring/vector-math';
import type { EmbedOptions, TextEmbedder, TextEmbedding } from './bge-m3-client';
import { formatQwenQuery } from './qwen-query-format';

const embedResponseSchema = z.object({ dense_vecs: z.array(z.array(z.number())) });

export interface QwenClientOptions {
  baseUrl: string;
  apiKey?: string;
  timeoutMs: number;
  expectedDimension: number;
  instruction: string;
  fetch?: typeof fetch;
}

/**
 * Client for a Qwen3-Embedding HTTP service: POST {baseUrl}/embed { texts } -> { dense_vecs }.
 * The service embeds texts as given, so queries are wrapped with the instruction here and documents are not.
 */
export class QwenEmbeddingClient implements TextEmbedder {
  readonly #options: QwenClientOptions;
  readonly #fetch: typeof fetch;

  constructor(options: QwenClientOptions) {
    this.#options = options;
    this.#fetch = options.fetch ?? fetch;
  }

  /** Dense query embeddings only; `texts` are raw user queries. */
  async embed(texts: string[], options: EmbedOptions): Promise<TextEmbedding[]> {
    if (texts.length === 0) return [];
    if (!options.dense) throw new Error('Qwen embeddings are dense only');
    if (options.multiVector) throw new Error('Qwen embeddings do not produce multi-vectors');

    const inputs = texts.map(text => formatQwenQuery(text, this.#options.instruction));
    const timeoutSignal = AbortSignal.timeout(this.#options.timeoutMs);
    const signal = options.abortSignal ? AbortSignal.any([timeoutSignal, options.abortSignal]) : timeoutSignal;
    const response = await this.#fetch(new URL('embed', withTrailingSlash(this.#options.baseUrl)), {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        ...(this.#options.apiKey && { authorization: `Bearer ${this.#options.apiKey}` }),
      },
      body: JSON.stringify({ texts: inputs }),
      signal,
    });
    if (!response.ok) throw new Error(`Qwen embedding service responded with HTTP ${response.status}`);

    const body = embedResponseSchema.parse(await response.json());
    if (body.dense_vecs.length !== texts.length) throw new Error('Qwen response is missing dense vectors');
    return body.dense_vecs.map(vector => {
      if (vector.length !== this.#options.expectedDimension) {
        throw new Error(`Expected embedding dimension ${this.#options.expectedDimension}, received ${vector.length}`);
      }
      return { dense: l2Normalize(vector) };
    });
  }
}

function withTrailingSlash(url: string): string {
  return url.endsWith('/') ? url : `${url}/`;
}

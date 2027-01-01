import { z } from 'zod';
import { l2Normalize } from '../scoring/vector-math';

export interface EmbedOptions {
  dense: boolean;
  multiVector: boolean;
  abortSignal?: AbortSignal;
}

export interface TextEmbedding {
  dense?: number[];
  multiVector?: number[][];
}

export interface TextEmbedder {
  embed(texts: string[], options: EmbedOptions): Promise<TextEmbedding[]>;
}

const embedResponseSchema = z.object({
  dense_vecs: z.array(z.array(z.number())).optional(),
  colbert_vecs: z.array(z.array(z.array(z.number()))).optional(),
});

export interface BgeM3ClientOptions {
  baseUrl: string;
  apiKey?: string;
  timeoutMs: number;
  expectedDimension: number;
  fetch?: typeof fetch;
}

/**
 * Client for a BGE-M3 HTTP service (FlagEmbedding-style contract):
 * POST {baseUrl}/embed { texts, return_dense, return_colbert_vecs } -> { dense_vecs?, colbert_vecs? }
 */
export class BgeM3Client implements TextEmbedder {
  readonly #options: BgeM3ClientOptions;
  readonly #fetch: typeof fetch;

  constructor(options: BgeM3ClientOptions) {
    this.#options = options;
    this.#fetch = options.fetch ?? fetch;
  }

  async embed(texts: string[], options: EmbedOptions): Promise<TextEmbedding[]> {
    if (texts.length === 0) return [];
    if (!options.dense && !options.multiVector) throw new Error('Request at least one embedding type');

    const timeoutSignal = AbortSignal.timeout(this.#options.timeoutMs);
    const signal = options.abortSignal ? AbortSignal.any([timeoutSignal, options.abortSignal]) : timeoutSignal;
    const response = await this.#fetch(new URL('embed', withTrailingSlash(this.#options.baseUrl)), {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        ...(this.#options.apiKey && { authorization: `Bearer ${this.#options.apiKey}` }),
      },
      body: JSON.stringify({ texts, return_dense: options.dense, return_colbert_vecs: options.multiVector }),
      signal,
    });
    if (!response.ok) {
      throw new Error(`BGE-M3 service responded with HTTP ${response.status}`);
    }

    const body = embedResponseSchema.parse(await response.json());
    const dimension = this.#options.expectedDimension;

    if (options.dense && body.dense_vecs?.length !== texts.length) {
      throw new Error('BGE-M3 response is missing dense vectors');
    }
    if (options.multiVector && body.colbert_vecs?.length !== texts.length) {
      throw new Error('BGE-M3 response is missing multi-vectors');
    }

    return texts.map((_, i) => ({
      dense: options.dense ? checkedNormalize(body.dense_vecs![i], dimension) : undefined,
      multiVector: options.multiVector ? body.colbert_vecs![i].map(v => checkedNormalize(v, dimension)) : undefined,
    }));
  }
}

function checkedNormalize(vector: number[], dimension: number): number[] {
  if (vector.length !== dimension) {
    throw new Error(`Expected embedding dimension ${dimension}, received ${vector.length}`);
  }
  return l2Normalize(vector);
}

function withTrailingSlash(url: string): string {
  return url.endsWith('/') ? url : `${url}/`;
}

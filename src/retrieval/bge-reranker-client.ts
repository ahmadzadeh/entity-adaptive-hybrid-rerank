import { z } from 'zod';
import { formatEntityLabel } from '../embeddings/short-label-embedder';
import type { CrossEncoderReranker, DenseHit } from './types';

export const RERANKER_MODEL = 'BAAI/bge-reranker-v2-m3';

const responseSchema = z.object({
  model: z.literal(RERANKER_MODEL),
  scores: z.array(z.number().finite().min(0).max(1)),
});

export class BgeRerankerClient implements CrossEncoderReranker {
  constructor(private readonly options: { baseUrl: string; timeoutMs: number; fetch?: typeof fetch }) {}

  /** Sigmoid cross-encoder scores in input order. */
  async score(query: string, hits: readonly { text: string }[], options: { abortSignal?: AbortSignal } = {}): Promise<number[]> {
    if (!hits.length) return [];
    const timeoutSignal = AbortSignal.timeout(this.options.timeoutMs);
    const signal = options.abortSignal ? AbortSignal.any([timeoutSignal, options.abortSignal]) : timeoutSignal;
    const response = await (this.options.fetch ?? fetch)(new URL('/rerank', this.options.baseUrl), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: formatEntityLabel(query), texts: hits.map(hit => formatEntityLabel(hit.text)) }),
      signal,
    });
    if (!response.ok) throw new Error(`BGE reranker failed (HTTP ${response.status})`);
    const body = responseSchema.parse(await response.json());
    if (body.scores.length !== hits.length) throw new Error('BGE reranker returned an incorrect score count');
    return body.scores;
  }

  /** Keeps results scoring at least `minRelativeScore` × the top score; the top result always survives. */
  async rerank(query: string, hits: DenseHit[], topK: number, minRelativeScore = 0) {
    if (!hits.length) return [];
    const scores = await this.score(query, hits);
    const minScore = minRelativeScore * Math.max(...scores);
    return hits.map((hit, index) => ({
      id: hit.id,
      text: hit.text,
      metadata: hit.metadata,
      score: scores[index],
      adaScore: hit.rawDenseScore,
      adaRank: index + 1,
    })).filter(hit => hit.score >= minScore)
      .sort((left, right) => right.score - left.score || left.adaRank - right.adaRank).slice(0, topK);
  }
}

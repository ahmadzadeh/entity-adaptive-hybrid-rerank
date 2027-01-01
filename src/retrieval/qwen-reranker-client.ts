import { z } from 'zod';
import { formatEntityLabel } from '../embeddings/short-label-embedder';
import { withBusinessProcess } from './business-process';
import { contactCompany, findCompanies, removeCompanyNames } from './company-filter';
import type { CrossEncoderReranker, DenseHit } from './types';

export const QWEN_RERANKER_MODEL = 'Qwen/Qwen3-Reranker-0.6B';

/**
 * Chosen with `npm run eval:qwen-rerank` (43 queries, company-neutral input with business-process context, contacts of
 * the queried company first): at 0.1 the list shrinks from 9.4 to 5.0 results on average, the unlabeled share of the
 * top 10 drops from 0.77 to 0.48, and 5.6% of labeled candidates are removed, with nDCG@10 0.90 against 0.91 dense.
 * At 0.5, 26% of labeled candidates are removed. The instruction names no business process: that biases every query.
 */
export const QWEN_DEFAULT_RERANK_INSTRUCTION =
  'Given a request for a business contact, judge whether the contact role is responsible for the requested ' +
  'business function or for the same business process';
export const QWEN_DEFAULT_RERANK_MIN_SCORE = 0.1;

export type QwenRerankOrder = 'score' | 'company-first';

const responseSchema = z.object({
  model: z.string(),
  scores: z.array(z.number().finite().min(0).max(1)),
});

export interface QwenRerankerClientOptions {
  baseUrl: string;
  timeoutMs: number;
  /** Task description sent with every query, in the model's "<Instruct>: ..." slot. */
  instruction: string;
  /**
   * Removes company names from the query and contact types before scoring, so the model judges only the business
   * function. Companies are enforced by the deterministic company filter instead.
   */
  companyNeutral?: boolean;
  /** Appends each contact type's business process (see business-process.ts) to the document text, not the query. */
  processContext?: boolean;
  fetch?: typeof fetch;
}

export interface QwenRerankedHit {
  id: string;
  text: string;
  metadata?: Record<string, unknown>;
  /** Probability that the model answers "yes" to "does this contact type meet the request". */
  score: number;
  denseScore: number;
  denseRank: number;
}

/** Client for qwen/reranker.py: POST {baseUrl}/rerank { query, texts, instruction } -> { model, scores }. */
export class QwenRerankerClient implements CrossEncoderReranker {
  constructor(private readonly options: QwenRerankerClientOptions) {}

  /** The text the model sees for a query. */
  modelText(text: string): string {
    return formatEntityLabel(this.options.companyNeutral ? removeCompanyNames(text) : text);
  }

  /** The text the model sees for a contact type. */
  documentText(text: string): string {
    const label = this.modelText(text);
    return this.options.processContext ? withBusinessProcess(label) : label;
  }

  /** P("yes") per hit, in input order. */
  async score(query: string, hits: readonly { text: string }[], options: { abortSignal?: AbortSignal } = {}): Promise<number[]> {
    if (!hits.length) return [];
    const timeoutSignal = AbortSignal.timeout(this.options.timeoutMs);
    const signal = options.abortSignal ? AbortSignal.any([timeoutSignal, options.abortSignal]) : timeoutSignal;
    const response = await (this.options.fetch ?? fetch)(new URL('/rerank', this.options.baseUrl), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: this.modelText(query),
        texts: hits.map(hit => this.documentText(hit.text)),
        instruction: this.options.instruction,
      }),
      signal,
    });
    if (!response.ok) throw new Error(`Qwen3 reranker failed (HTTP ${response.status})`);
    const body = responseSchema.parse(await response.json());
    if (body.scores.length !== hits.length) throw new Error('Qwen3 reranker returned an incorrect score count');
    return body.scores;
  }

  /** Scores hits, removes those below the absolute `minScore` and orders the rest. */
  async rerank(query: string, hits: readonly DenseHit[], topK: number, minScore = 0, order: QwenRerankOrder = 'score') {
    const scores = await this.score(query, hits);
    return selectReranked(query, hits, scores, topK, minScore, order);
  }
}

/**
 * P("yes") is comparable across queries, so hits below `minScore` are removed even if that empties the list.
 * 'company-first' lists contacts of the queried company before generic ones, each by score.
 */
export function selectReranked(
  query: string,
  hits: readonly DenseHit[],
  scores: readonly number[],
  topK: number,
  minScore: number,
  order: QwenRerankOrder,
) {
  const queryCompanies = new Set(findCompanies(query));
  const tier = (text: string) => {
    if (order !== 'company-first' || queryCompanies.size === 0) return 0;
    const company = contactCompany(text);
    return company !== undefined && queryCompanies.has(company) ? 0 : 1;
  };
  const ranked: QwenRerankedHit[] = hits
    .map((hit, index) => ({
      id: hit.id,
      text: hit.text,
      metadata: hit.metadata,
      score: scores[index],
      denseScore: hit.rawDenseScore,
      denseRank: index + 1,
    }))
    .sort((left, right) => tier(left.text) - tier(right.text) || right.score - left.score || left.denseRank - right.denseRank);
  return {
    results: ranked.filter(hit => hit.score >= minScore).slice(0, topK),
    removed: ranked.filter(hit => hit.score < minScore).sort((left, right) => right.score - left.score),
  };
}

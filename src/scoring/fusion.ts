import type { RerankerMode } from '../config';

export interface RankingWeights {
  dense: number;
  multiVector: number;
  crossEncoder?: number;
  lexical?: number;
}

export const DENSE_ONLY_WEIGHTS: RankingWeights = Object.freeze({ dense: 1, multiVector: 0 });

/** The second signal's weight scales with the entity score; it goes to whichever reranker the mode selects. */
export function calculateWeights(
  entityScore: number,
  maxRerankWeight: number,
  mode: RerankerMode = 'multi-vector',
): RankingWeights {
  const clampedEntityScore = Math.min(1, Math.max(0, entityScore));
  const rerankWeight = maxRerankWeight * clampedEntityScore;
  if (mode === 'cross-encoder') return { dense: 1 - rerankWeight, multiVector: 0, crossEncoder: rerankWeight };
  if (mode === 'lexical') return { dense: 1 - rerankWeight, multiVector: 0, lexical: rerankWeight };
  return { dense: 1 - rerankWeight, multiVector: rerankWeight };
}

export function fuseScores(denseScore: number, multiVectorScore: number, weights: RankingWeights): number {
  return weights.dense * denseScore + weights.multiVector * multiVectorScore;
}

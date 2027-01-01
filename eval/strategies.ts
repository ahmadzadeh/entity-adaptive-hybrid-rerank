import type { AdaptiveRetrievalConfig } from '../src/config';
import { calculateWeights, DENSE_ONLY_WEIGHTS, type RankingWeights } from '../src/scoring/fusion';
import { createNormalizer } from '../src/scoring/normalization';
import { fuseCrossEncoderCandidates, rankDenseOnly, rankHybrid, type ScoredCandidate } from '../src/scoring/ranking';
import { selectStrategy } from '../src/scoring/strategy';

/** Candidates retrieved once per query (sorted by dense score), shared by every strategy for a fair comparison. */
export interface CandidatePool {
  candidates: ScoredCandidate[];
  /** undefined when classification failed. */
  entityScore?: number;
}

export interface StrategyOptions {
  config: AdaptiveRetrievalConfig;
  staticMultiVectorWeight: number;
  rrfK: number;
}

export type StrategyName =
  | 'dense-only'
  | 'multi-vector-only'
  | 'static-linear'
  | 'adaptive-linear'
  | 'weighted-rrf'
  | 'cross-encoder-only'
  | 'adaptive-cross-encoder';

export interface StrategyOutput {
  ranked: ScoredCandidate[];
  usesClassifier: boolean;
  usesMultiVector: boolean;
  usesCrossEncoder?: boolean;
}

export const strategyNames: StrategyName[] = [
  'dense-only',
  'multi-vector-only',
  'static-linear',
  'adaptive-linear',
  'weighted-rrf',
  'cross-encoder-only',
  'adaptive-cross-encoder',
];

function adaptiveWeights(
  pool: CandidatePool,
  config: AdaptiveRetrievalConfig,
  mode: AdaptiveRetrievalConfig['rerankerMode'] = 'multi-vector',
): RankingWeights | undefined {
  if (pool.entityScore === undefined) return undefined;
  if (selectStrategy(pool.entityScore, config.entityThreshold) !== 'HYBRID') return undefined;
  return calculateWeights(pool.entityScore, config.maxMultiVectorWeight, mode);
}

/** Candidates the cross-encoder scored (the dense head), in dense order. */
function crossEncoded(candidates: readonly ScoredCandidate[]) {
  return candidates.flatMap(c =>
    c.rawCrossEncoderScore === undefined ? [] : [{ ...c, rawCrossEncoderScore: c.rawCrossEncoderScore }],
  );
}

function rankIndex(candidates: readonly ScoredCandidate[], score: (c: ScoredCandidate) => number): Map<string, number> {
  const sorted = [...candidates].sort((a, b) => score(b) - score(a));
  return new Map(sorted.map((c, i) => [c.id, i + 1]));
}

/** Weighted RRF: evaluation baseline only; it discards score magnitudes by design. */
function weightedRrf(candidates: readonly ScoredCandidate[], weights: RankingWeights, k: number): ScoredCandidate[] {
  const denseRanks = rankIndex(candidates, c => c.rawDenseScore);
  const multiRanks = rankIndex(candidates, c => c.rawMultiVectorScore ?? -Infinity);
  const score = (c: ScoredCandidate) =>
    weights.dense / (k + denseRanks.get(c.id)!) + weights.multiVector / (k + multiRanks.get(c.id)!);
  return [...candidates].sort((a, b) => score(b) - score(a));
}

export function runStrategy(name: StrategyName, pool: CandidatePool, options: StrategyOptions): StrategyOutput {
  const { config } = options;
  const normalizer = createNormalizer(config.normalization);
  const candidates = pool.candidates.slice(0, config.candidateCount);
  const staticWeights = { dense: 1 - options.staticMultiVectorWeight, multiVector: options.staticMultiVectorWeight };

  switch (name) {
    case 'dense-only':
      return { ranked: rankDenseOnly(candidates, normalizer), usesClassifier: false, usesMultiVector: false };
    case 'multi-vector-only':
      return {
        ranked: [...candidates].sort(
          (a, b) => (b.rawMultiVectorScore ?? -Infinity) - (a.rawMultiVectorScore ?? -Infinity),
        ),
        usesClassifier: false,
        usesMultiVector: true,
      };
    case 'static-linear':
      return { ranked: rankHybrid(candidates, normalizer, staticWeights), usesClassifier: false, usesMultiVector: true };
    case 'adaptive-linear': {
      const weights = adaptiveWeights(pool, config);
      return weights
        ? { ranked: rankHybrid(candidates, normalizer, weights), usesClassifier: true, usesMultiVector: true }
        : { ranked: rankDenseOnly(candidates, normalizer), usesClassifier: true, usesMultiVector: false };
    }
    case 'weighted-rrf': {
      const weights = adaptiveWeights(pool, config) ?? DENSE_ONLY_WEIGHTS;
      return {
        ranked: weightedRrf(candidates, weights, options.rrfK),
        usesClassifier: true,
        usesMultiVector: weights.multiVector > 0,
      };
    }
    case 'cross-encoder-only': {
      const scored = crossEncoded(candidates);
      return {
        ranked: [...scored].sort((a, b) => b.rawCrossEncoderScore - a.rawCrossEncoderScore),
        usesClassifier: false,
        usesMultiVector: false,
        usesCrossEncoder: true,
      };
    }
    case 'adaptive-cross-encoder': {
      const weights = adaptiveWeights(pool, config, 'cross-encoder');
      const scored = crossEncoded(candidates);
      return weights && scored.length
        ? {
            ranked: fuseCrossEncoderCandidates(scored, normalizer, config.normalization, weights, config.rerankMinRelativeScore),
            usesClassifier: true,
            usesMultiVector: false,
            usesCrossEncoder: true,
          }
        : { ranked: rankDenseOnly(candidates, normalizer), usesClassifier: true, usesMultiVector: false };
    }
  }
}

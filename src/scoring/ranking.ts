import type { NormalizationKind } from '../config';
import { maxSim } from './maxsim';
import { NormalizationError, type ScoreNormalizer } from './normalization';
import { DENSE_ONLY_WEIGHTS, fuseScores, type RankingWeights } from './fusion';

export interface ScoredCandidate {
  id: string;
  text: string;
  rawDenseScore: number;
  rawMultiVectorScore?: number;
  rawCrossEncoderScore?: number;
  metadata?: Record<string, unknown>;
}

export interface SearchResult {
  id: string;
  text: string;
  rawDenseScore: number;
  rawMultiVectorScore?: number;
  rawCrossEncoderScore?: number;
  rawLexicalScore?: number;
  normalizedDenseScore: number;
  normalizedMultiVectorScore?: number;
  normalizedCrossEncoderScore?: number;
  normalizedLexicalScore?: number;
  finalScore: number;
  metadata?: Record<string, unknown>;
}

export interface NormalizedScores {
  normalizedDense: number[];
  /** null where the candidate has no valid multi-vector score. */
  normalizedMultiVector: (number | null)[];
}

export interface MultiVectorScoringReport {
  scored: number;
  missing: string[];
  invalid: { id: string; reason: string }[];
}

export function scoreMultiVector<T extends { id: string }>(
  queryVectors: number[][],
  candidates: readonly T[],
  documentVectors: ReadonlyMap<string, number[][]>,
): { candidates: (T & { rawMultiVectorScore?: number })[]; report: MultiVectorScoringReport } {
  const report: MultiVectorScoringReport = { scored: 0, missing: [], invalid: [] };
  const scored = candidates.map(candidate => {
    const vectors = documentVectors.get(candidate.id);
    if (!vectors || vectors.length === 0) {
      report.missing.push(candidate.id);
      return { ...candidate, rawMultiVectorScore: undefined };
    }
    try {
      const rawMultiVectorScore = maxSim(queryVectors, vectors);
      report.scored++;
      return { ...candidate, rawMultiVectorScore };
    } catch (error) {
      report.invalid.push({ id: candidate.id, reason: (error as Error).message });
      return { ...candidate, rawMultiVectorScore: undefined };
    }
  });
  return { candidates: scored, report };
}

/** Normalizes each signal independently; raw scores are left untouched on the candidates. */
export function normalizeCandidateScores(
  candidates: readonly ScoredCandidate[],
  normalizer: ScoreNormalizer,
): NormalizedScores {
  const normalizedDense = normalizer.normalize(candidates.map(c => c.rawDenseScore));
  const indexes = candidates.flatMap((c, i) => (c.rawMultiVectorScore === undefined ? [] : [i]));
  const normalized = normalizer.normalize(indexes.map(i => candidates[i].rawMultiVectorScore!));
  const normalizedMultiVector: (number | null)[] = candidates.map(() => null);
  indexes.forEach((candidateIndex, j) => (normalizedMultiVector[candidateIndex] = normalized[j]));
  return { normalizedDense, normalizedMultiVector };
}

/**
 * Linear fusion over normalized scores. A candidate without a multi-vector score uses its
 * normalized dense score in its place, so it is neither boosted nor penalized.
 */
export function fuseCandidates(
  candidates: readonly ScoredCandidate[],
  scores: NormalizedScores,
  weights: RankingWeights,
): SearchResult[] {
  if (scores.normalizedDense.length !== candidates.length || scores.normalizedMultiVector.length !== candidates.length) {
    throw new Error('Normalized score arrays do not match the candidate count');
  }
  return sortByFinalScore(
    candidates.map((candidate, i) => {
      const normalizedDenseScore = scores.normalizedDense[i];
      const normalizedMultiVectorScore = scores.normalizedMultiVector[i] ?? undefined;
      return {
        id: candidate.id,
        text: candidate.text,
        rawDenseScore: candidate.rawDenseScore,
        rawMultiVectorScore: candidate.rawMultiVectorScore,
        normalizedDenseScore,
        normalizedMultiVectorScore,
        finalScore: fuseScores(normalizedDenseScore, normalizedMultiVectorScore ?? normalizedDenseScore, weights),
        metadata: candidate.metadata,
      };
    }),
  );
}

export function rankHybrid(
  candidates: readonly ScoredCandidate[],
  normalizer: ScoreNormalizer,
  weights: RankingWeights,
): SearchResult[] {
  return fuseCandidates(candidates, normalizeCandidateScores(candidates, normalizer), weights);
}

export function rankDenseOnly(candidates: readonly ScoredCandidate[], normalizer: ScoreNormalizer): SearchResult[] {
  const denseOnly = candidates.map(({ rawMultiVectorScore: _m, rawCrossEncoderScore: _c, ...candidate }) => candidate);
  return rankHybrid(denseOnly, normalizer, DENSE_ONLY_WEIGHTS);
}

/**
 * Cross-encoder sigmoid scores are not on the cosine [-1, 1] scale and are often tiny (0.02 vs 0.002),
 * so fixed-range divides by the top score instead; min-max and identity behave as for the other signals.
 */
export function normalizeCrossEncoderScores(scores: readonly number[], kind: NormalizationKind): number[] {
  const index = scores.findIndex(score => !Number.isFinite(score));
  if (index !== -1) throw new NormalizationError(`Cross-encoder score at index ${index} is not finite: ${scores[index]}`);
  if (scores.length === 0 || kind === 'identity') return [...scores];
  const max = Math.max(...scores);
  if (kind === 'min-max') {
    const min = Math.min(...scores);
    return max === min ? scores.map(() => 1) : scores.map(score => (score - min) / (max - min));
  }
  return max > 0 ? scores.map(score => score / max) : scores.map(() => 1);
}

/**
 * Linear fusion of dense and cross-encoder scores over the candidates that were reranked.
 * Candidates below `minRelativeScore` × the top cross-encoder score are dropped; the best one always stays.
 */
export function fuseCrossEncoderCandidates(
  candidates: readonly (ScoredCandidate & { rawCrossEncoderScore: number })[],
  denseNormalizer: ScoreNormalizer,
  kind: NormalizationKind,
  weights: RankingWeights,
  minRelativeScore = 0,
): SearchResult[] {
  const normalizedDense = denseNormalizer.normalize(candidates.map(c => c.rawDenseScore));
  const rawCrossEncoder = candidates.map(c => c.rawCrossEncoderScore);
  const normalizedCrossEncoder = normalizeCrossEncoderScores(rawCrossEncoder, kind);
  const minScore = minRelativeScore * Math.max(...rawCrossEncoder);
  const crossEncoderWeight = weights.crossEncoder ?? 0;
  return sortByFinalScore(
    candidates.flatMap((candidate, i) =>
      candidate.rawCrossEncoderScore < minScore
        ? []
        : [{
            id: candidate.id,
            text: candidate.text,
            rawDenseScore: candidate.rawDenseScore,
            rawCrossEncoderScore: candidate.rawCrossEncoderScore,
            normalizedDenseScore: normalizedDense[i],
            normalizedCrossEncoderScore: normalizedCrossEncoder[i],
            finalScore: weights.dense * normalizedDense[i] + crossEncoderWeight * normalizedCrossEncoder[i],
            metadata: candidate.metadata,
          }],
    ),
  );
}

/** Linear fusion of dense and BM25 scores; BM25 is divided by the top candidate's BM25, names without a query token get 0. */
export function fuseLexicalCandidates(
  candidates: readonly ScoredCandidate[],
  denseNormalizer: ScoreNormalizer,
  weights: RankingWeights,
  lexicalScores: ReadonlyMap<string, number>,
): SearchResult[] {
  const normalizedDense = denseNormalizer.normalize(candidates.map(c => c.rawDenseScore));
  const rawLexical = candidates.map(c => lexicalScores.get(c.id) ?? 0);
  const maxLexical = Math.max(0, ...rawLexical);
  const lexicalWeight = weights.lexical ?? 0;
  return sortByFinalScore(
    candidates.map((candidate, i) => {
      const normalizedLexicalScore = maxLexical > 0 ? rawLexical[i] / maxLexical : 0;
      return {
        id: candidate.id,
        text: candidate.text,
        rawDenseScore: candidate.rawDenseScore,
        rawLexicalScore: rawLexical[i],
        normalizedDenseScore: normalizedDense[i],
        normalizedLexicalScore,
        finalScore: weights.dense * normalizedDense[i] + lexicalWeight * normalizedLexicalScore,
        metadata: candidate.metadata,
      };
    }),
  );
}

function sortByFinalScore(results: SearchResult[]): SearchResult[] {
  return results.sort((a, b) => b.finalScore - a.finalScore || b.rawDenseScore - a.rawDenseScore);
}

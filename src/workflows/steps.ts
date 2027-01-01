import type { IMastraLogger } from '@mastra/core/logger';
import { createStep } from '@mastra/core/workflows';
import { classifyQuery, ClassificationTimeoutError, type QueryClassifier } from '../classification/classifier';
import { resolveConfig } from '../config';
import type { TextEmbedder } from '../embeddings/bge-m3-client';
import type {
  Bm25Retriever,
  CrossEncoderReranker,
  DenseRetriever,
  LexicalRetriever,
  MultiVectorRepository,
} from '../retrieval/types';
import { calculateWeights, DENSE_ONLY_WEIGHTS } from '../scoring/fusion';
import { createNormalizer } from '../scoring/normalization';
import {
  fuseCandidates,
  fuseCrossEncoderCandidates,
  fuseLexicalCandidates,
  normalizeCandidateScores,
  rankDenseOnly,
  scoreMultiVector,
} from '../scoring/ranking';
import { computeDomainTermScore, computeEntityOnlyScore, computeEntityScore, selectStrategy } from '../scoring/strategy';
import {
  branchOutputSchema,
  classifyOutputSchema,
  crossEncoderScoringOutputSchema,
  denseRetrievalOutputSchema,
  multiVectorScoringOutputSchema,
  normalizeOutputSchema,
  rankedOutputSchema,
  retrievalResultSchema,
  strategyBranchOutputSchema,
  strategyOutputSchema,
  workflowInputSchema,
  type Candidate,
} from './schemas';

export interface RetrievalDependencies {
  classifier: QueryClassifier;
  embedder: TextEmbedder;
  denseRetriever: DenseRetriever;
  multiVectorRepository: MultiVectorRepository;
  lexicalRetriever?: LexicalRetriever;
  /** BM25 over names: name-only queries and rerankerMode 'lexical'. Without it both use the dense ranking. */
  bm25Retriever?: Bm25Retriever;
  /** Required only for rerankerMode 'cross-encoder'; without it that branch falls back to dense-only. */
  reranker?: CrossEncoderReranker;
  logger?: IMastraLogger;
}

/** Cross-encoder inference is per pair, so only the dense head plus every lexical match is reranked. */
const MIN_CROSS_ENCODER_POOL = 30;

type MastraLike = { getLogger?: () => IMastraLogger } | undefined;

function loggerFor(mastra: MastraLike, deps: RetrievalDependencies): IMastraLogger | undefined {
  return deps.logger ?? mastra?.getLogger?.();
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? `${error.name}: ${error.message}` : String(error);
}

function elapsed(startedAt: number): number {
  return Math.round((performance.now() - startedAt) * 100) / 100;
}

export function createRetrievalSteps(deps: RetrievalDependencies) {
  const classifyQueryStep = createStep({
    id: 'classify-query',
    description: 'Detects named entities and technical terms with the decision model',
    inputSchema: workflowInputSchema,
    outputSchema: classifyOutputSchema,
    execute: async ({ inputData, mastra, abortSignal }) => {
      const startedAt = performance.now();
      const config = resolveConfig(inputData.config);
      const fallbackReasons: string[] = [];
      let classification = null;
      try {
        classification = await classifyQuery(deps.classifier, inputData.query, {
          timeoutMs: config.decisionModelTimeoutMs,
          abortSignal,
        });
      } catch (error) {
        const reason =
          error instanceof ClassificationTimeoutError ? 'classification-timeout' : 'classification-failed';
        fallbackReasons.push(`${reason}: ${errorMessage(error)}`);
        loggerFor(mastra, deps)?.warn('Query classification failed; falling back to dense-only retrieval', {
          reason,
          error: errorMessage(error),
        });
      }
      return {
        query: inputData.query,
        config,
        classification,
        fallbackReasons,
        timingsMs: { 'classify-query': elapsed(startedAt) },
      };
    },
  });

  const calculateStrategyStep = createStep({
    id: 'calculate-retrieval-strategy',
    description: 'Derives the entity-presence score, retrieval strategy and ranking weights',
    inputSchema: classifyOutputSchema,
    outputSchema: strategyOutputSchema,
    execute: async ({ inputData, mastra }) => {
      const { classification, config } = inputData;
      if (!classification) {
        return {
          ...inputData,
          requestedStrategy: 'DENSE_ONLY' as const,
          strategy: 'DENSE_ONLY' as const,
          weights: { ...DENSE_ONLY_WEIGHTS },
        };
      }
      const entityScore = computeEntityScore(classification);
      const domainTermScore = computeDomainTermScore(classification);
      const entityOnlyScore = computeEntityOnlyScore(classification);
      const nameOnly = Boolean(deps.bm25Retriever) && entityOnlyScore >= config.entityOnlyThreshold;
      const strategy = nameOnly ? ('LEXICAL_ONLY' as const) : selectStrategy(entityScore, config.entityThreshold);
      const weights =
        strategy === 'LEXICAL_ONLY'
          ? { dense: 0, multiVector: 0, lexical: 1 }
          : strategy === 'HYBRID'
            ? calculateWeights(entityScore, config.maxMultiVectorWeight, config.rerankerMode)
            : { ...DENSE_ONLY_WEIGHTS };

      loggerFor(mastra, deps)?.info('Retrieval strategy selected', {
        strategy,
        rerankerMode: config.rerankerMode,
        entityScore,
        domainTermScore,
        entityOnlyScore,
        threshold: config.entityThreshold,
        weights,
      });
      return { ...inputData, entityScore, domainTermScore, entityOnlyScore, requestedStrategy: strategy, strategy, weights };
    },
  });

  const bm25RankingStep = createStep({
    id: 'bm25-ranking',
    description: 'Name-only queries: BM25 over contact type names, without embeddings or reranking',
    inputSchema: strategyOutputSchema,
    outputSchema: rankedOutputSchema,
    execute: async ({ inputData, mastra, abortSignal }) => {
      const startedAt = performance.now();
      const { config, query } = inputData;
      let reason: string;
      try {
        const hits = await deps.bm25Retriever!.search(query, config.candidateCount);
        if (hits.length) {
          const top = hits[0].lexicalScore;
          const retrievalStats: Record<string, number> = { bm25Hits: hits.length };
          return {
            ...inputData,
            results: hits.map(hit => ({
              id: hit.id,
              text: hit.text,
              rawLexicalScore: hit.lexicalScore,
              finalScore: hit.lexicalScore / top,
            })),
            retrievalStats,
            timingsMs: { ...inputData.timingsMs, 'bm25-ranking': elapsed(startedAt) },
          };
        }
        reason = 'bm25-no-match: no contact type name contains a query token';
      } catch (error) {
        reason = `bm25-failed: ${errorMessage(error)}`;
      }

      loggerFor(mastra, deps)?.warn('BM25 found nothing; falling back to dense-only', { reason });
      const [embedding] = await deps.embedder.embed([query], { dense: true, multiVector: false, abortSignal });
      if (!embedding.dense) throw new Error('Embedding service returned no dense query vector');
      const hits = (await deps.denseRetriever.search(embedding.dense, config.topK)).filter(hit =>
        Number.isFinite(hit.rawDenseScore),
      );
      const retrievalStats: Record<string, number> = { bm25Hits: 0, denseHits: hits.length };
      return {
        ...inputData,
        strategy: 'DENSE_ONLY' as const,
        weights: { ...DENSE_ONLY_WEIGHTS },
        fallbackReasons: [...inputData.fallbackReasons, reason],
        results: rankDenseOnly(hits, createNormalizer(config.normalization)),
        retrievalStats,
        timingsMs: { ...inputData.timingsMs, 'bm25-ranking': elapsed(startedAt) },
      };
    },
  });

  const denseRetrievalStep = createStep({
    id: 'dense-retrieval',
    description: 'Embeds the query and retrieves dense (and optionally lexical) candidates',
    inputSchema: strategyOutputSchema,
    outputSchema: denseRetrievalOutputSchema,
    execute: async ({ inputData, mastra, abortSignal }) => {
      const startedAt = performance.now();
      const logger = loggerFor(mastra, deps);
      const { config, query } = inputData;
      const fallbackReasons = [...inputData.fallbackReasons];
      let { strategy, weights } = inputData;

      let embedding;
      if (strategy === 'HYBRID' && config.rerankerMode === 'multi-vector') {
        try {
          [embedding] = await deps.embedder.embed([query], { dense: true, multiVector: true, abortSignal });
          if (!embedding.multiVector?.length) throw new Error('Query multi-vector is empty');
        } catch (error) {
          fallbackReasons.push(`query-multivector-embedding-failed: ${errorMessage(error)}`);
          logger?.warn('Query multi-vector embedding failed; falling back to dense-only', { error: errorMessage(error) });
          strategy = 'DENSE_ONLY';
          weights = { ...DENSE_ONLY_WEIGHTS };
          embedding = undefined;
        }
      }
      embedding ??= (await deps.embedder.embed([query], { dense: true, multiVector: false, abortSignal }))[0];
      const queryDense = embedding.dense;
      if (!queryDense) throw new Error('Embedding service returned no dense query vector');

      const limit = strategy === 'HYBRID' ? config.candidateCount : config.topK;
      const denseHits = await deps.denseRetriever.search(queryDense, limit);
      const candidates = new Map<string, Candidate>();
      let invalidDenseScores = 0;
      for (const hit of denseHits) {
        if (!Number.isFinite(hit.rawDenseScore)) {
          invalidDenseScores++;
          continue;
        }
        candidates.set(hit.id, { ...hit, sources: ['dense'] });
      }

      let lexicalHits = 0;
      let lexicalOnly = 0;
      if (strategy === 'HYBRID' && config.lexicalRetrievalEnabled && deps.lexicalRetriever) {
        try {
          const hits = await deps.lexicalRetriever.search(query, config.candidateCount);
          lexicalHits = hits.length;
          for (const hit of hits) candidates.get(hit.id)?.sources.push('lexical');
          const missingIds = hits.map(h => h.id).filter(id => !candidates.has(id));
          // Lexical-only candidates still need a dense score before fusion.
          for (const hit of await deps.denseRetriever.scoreByIds(queryDense, missingIds)) {
            if (!Number.isFinite(hit.rawDenseScore)) continue;
            candidates.set(hit.id, { ...hit, sources: ['lexical'] });
            lexicalOnly++;
          }
        } catch (error) {
          fallbackReasons.push(`lexical-retrieval-failed: ${errorMessage(error)}`);
          logger?.warn('Lexical retrieval failed; continuing with dense candidates', { error: errorMessage(error) });
        }
      }

      return {
        ...inputData,
        strategy,
        weights,
        fallbackReasons,
        queryMultiVector: strategy === 'HYBRID' && config.rerankerMode === 'multi-vector' ? embedding.multiVector : undefined,
        candidates: [...candidates.values()],
        retrievalStats: { denseHits: denseHits.length, invalidDenseScores, lexicalHits, lexicalOnly },
        timingsMs: { ...inputData.timingsMs, 'dense-retrieval': elapsed(startedAt) },
      };
    },
  });

  const multiVectorScoringStep = createStep({
    id: 'multi-vector-scoring',
    description: 'Loads precomputed document multi-vectors and computes MaxSim scores',
    inputSchema: denseRetrievalOutputSchema,
    outputSchema: multiVectorScoringOutputSchema,
    execute: async ({ inputData, mastra }) => {
      const startedAt = performance.now();
      const logger = loggerFor(mastra, deps);
      const fail = (reason: string) => {
        logger?.warn('Multi-vector scoring failed; falling back to dense-only', { reason });
        return {
          ...inputData,
          multiVectorFailed: true,
          fallbackReasons: [...inputData.fallbackReasons, `multi-vector-scoring-failed: ${reason}`],
          timingsMs: { ...inputData.timingsMs, 'multi-vector-scoring': elapsed(startedAt) },
        };
      };

      if (!inputData.queryMultiVector?.length) return fail('query multi-vector is missing');
      try {
        const documentVectors = await deps.multiVectorRepository.load(inputData.candidates.map(c => c.id));
        const { candidates, report } = scoreMultiVector(inputData.queryMultiVector, inputData.candidates, documentVectors);
        if (report.scored === 0 && candidates.length > 0) {
          return fail(`no candidate has a valid multi-vector (missing=${report.missing.length}, invalid=${report.invalid.length})`);
        }
        if (report.missing.length || report.invalid.length) {
          logger?.warn('Some candidates have no valid multi-vector', {
            missing: report.missing.length,
            invalid: report.invalid.slice(0, 5),
          });
        }
        return {
          ...inputData,
          candidates,
          multiVectorFailed: false,
          retrievalStats: {
            ...inputData.retrievalStats,
            multiVectorScored: report.scored,
            multiVectorMissing: report.missing.length,
            multiVectorInvalid: report.invalid.length,
          },
          timingsMs: { ...inputData.timingsMs, 'multi-vector-scoring': elapsed(startedAt) },
        };
      } catch (error) {
        return fail(errorMessage(error));
      }
    },
  });

  const normalizeScoresStep = createStep({
    id: 'normalize-scores',
    description: 'Maps dense and multi-vector scores onto a compatible scale',
    inputSchema: multiVectorScoringOutputSchema,
    outputSchema: normalizeOutputSchema,
    execute: async ({ inputData, mastra }) => {
      if (inputData.multiVectorFailed) return { ...inputData, normalized: null };
      const startedAt = performance.now();
      try {
        const normalized = normalizeCandidateScores(inputData.candidates, createNormalizer(inputData.config.normalization));
        return {
          ...inputData,
          normalized,
          timingsMs: { ...inputData.timingsMs, 'normalize-scores': elapsed(startedAt) },
        };
      } catch (error) {
        loggerFor(mastra, deps)?.warn('Score normalization failed; falling back to dense-only', {
          error: errorMessage(error),
        });
        return {
          ...inputData,
          normalized: null,
          fallbackReasons: [...inputData.fallbackReasons, `normalization-failed: ${errorMessage(error)}`],
          timingsMs: { ...inputData.timingsMs, 'normalize-scores': elapsed(startedAt) },
        };
      }
    },
  });

  const linearScoreFusionStep = createStep({
    id: 'linear-score-fusion',
    description: 'Fuses normalized scores with query-adaptive weights',
    inputSchema: normalizeOutputSchema,
    outputSchema: rankedOutputSchema,
    execute: async ({ inputData }) => {
      const startedAt = performance.now();
      const { normalized, candidates, queryMultiVector: _q, multiVectorFailed: _m, ...context } = inputData;
      if (!normalized) {
        return {
          ...context,
          strategy: 'DENSE_ONLY' as const,
          weights: { ...DENSE_ONLY_WEIGHTS },
          results: rankDenseOnly(candidates, createNormalizer(context.config.normalization)),
          timingsMs: { ...context.timingsMs, 'linear-score-fusion': elapsed(startedAt) },
        };
      }
      return {
        ...context,
        results: fuseCandidates(candidates, normalized, context.weights),
        timingsMs: { ...context.timingsMs, 'linear-score-fusion': elapsed(startedAt) },
      };
    },
  });

  const crossEncoderScoringStep = createStep({
    id: 'cross-encoder-reranking',
    description: 'Scores the dense head and all lexical matches with the BGE cross-encoder',
    inputSchema: denseRetrievalOutputSchema,
    outputSchema: crossEncoderScoringOutputSchema,
    execute: async ({ inputData, mastra, abortSignal }) => {
      const startedAt = performance.now();
      const fail = (reason: string) => {
        loggerFor(mastra, deps)?.warn('Cross-encoder reranking failed; falling back to dense-only', { reason });
        return {
          ...inputData,
          crossEncoderFailed: true,
          fallbackReasons: [...inputData.fallbackReasons, `cross-encoder-reranking-failed: ${reason}`],
          timingsMs: { ...inputData.timingsMs, 'cross-encoder-reranking': elapsed(startedAt) },
        };
      };
      if (!deps.reranker) return fail('no cross-encoder reranker is configured');

      const poolSize = Math.max(inputData.config.topK, MIN_CROSS_ENCODER_POOL);
      const pool = [...inputData.candidates]
        .sort((a, b) => b.rawDenseScore - a.rawDenseScore)
        .filter((candidate, rank) => rank < poolSize || candidate.sources.includes('lexical'));
      try {
        const scores = await deps.reranker.score(inputData.query, pool, { abortSignal });
        if (scores.length !== pool.length) return fail('cross-encoder returned an incorrect score count');
        return {
          ...inputData,
          candidates: pool.map((candidate, i) => ({ ...candidate, rawCrossEncoderScore: scores[i] })),
          crossEncoderFailed: false,
          retrievalStats: { ...inputData.retrievalStats, crossEncoderScored: pool.length },
          timingsMs: { ...inputData.timingsMs, 'cross-encoder-reranking': elapsed(startedAt) },
        };
      } catch (error) {
        return fail(errorMessage(error));
      }
    },
  });

  const crossEncoderFusionStep = createStep({
    id: 'cross-encoder-fusion',
    description: 'Fuses dense and cross-encoder scores with query-adaptive weights',
    inputSchema: crossEncoderScoringOutputSchema,
    outputSchema: rankedOutputSchema,
    execute: async ({ inputData, mastra }) => {
      const startedAt = performance.now();
      const { candidates, queryMultiVector: _q, crossEncoderFailed, ...context } = inputData;
      const normalizer = createNormalizer(context.config.normalization);
      const denseOnly = (fallbackReasons: string[]) => ({
        ...context,
        fallbackReasons,
        strategy: 'DENSE_ONLY' as const,
        weights: { ...DENSE_ONLY_WEIGHTS },
        results: rankDenseOnly(candidates, normalizer),
        timingsMs: { ...context.timingsMs, 'cross-encoder-fusion': elapsed(startedAt) },
      });
      if (crossEncoderFailed) return denseOnly(context.fallbackReasons);
      try {
        const reranked = candidates.flatMap(c =>
          c.rawCrossEncoderScore === undefined ? [] : [{ ...c, rawCrossEncoderScore: c.rawCrossEncoderScore }],
        );
        return {
          ...context,
          results: fuseCrossEncoderCandidates(
            reranked,
            normalizer,
            context.config.normalization,
            context.weights,
            context.config.rerankMinRelativeScore,
          ),
          timingsMs: { ...context.timingsMs, 'cross-encoder-fusion': elapsed(startedAt) },
        };
      } catch (error) {
        loggerFor(mastra, deps)?.warn('Cross-encoder fusion failed; falling back to dense-only', { error: errorMessage(error) });
        return denseOnly([...context.fallbackReasons, `normalization-failed: ${errorMessage(error)}`]);
      }
    },
  });

  const lexicalScoringStep = createStep({
    id: 'lexical-scoring',
    description: 'Fuses dense similarity with BM25 over contact type names, using query-adaptive weights',
    inputSchema: denseRetrievalOutputSchema,
    outputSchema: rankedOutputSchema,
    execute: async ({ inputData, mastra }) => {
      const startedAt = performance.now();
      const { candidates, queryMultiVector: _q, ...context } = inputData;
      const normalizer = createNormalizer(context.config.normalization);
      try {
        if (!deps.bm25Retriever) throw new Error('no BM25 retriever is configured');
        const scores = await deps.bm25Retriever.scoreAll(context.query);
        return {
          ...context,
          results: fuseLexicalCandidates(candidates, normalizer, context.weights, scores),
          retrievalStats: { ...context.retrievalStats, lexicalMatched: candidates.filter(c => scores.has(c.id)).length },
          timingsMs: { ...context.timingsMs, 'lexical-scoring': elapsed(startedAt) },
        };
      } catch (error) {
        loggerFor(mastra, deps)?.warn('Lexical scoring failed; falling back to dense-only', { error: errorMessage(error) });
        return {
          ...context,
          strategy: 'DENSE_ONLY' as const,
          weights: { ...DENSE_ONLY_WEIGHTS },
          fallbackReasons: [...context.fallbackReasons, `lexical-scoring-failed: ${errorMessage(error)}`],
          results: rankDenseOnly(candidates, normalizer),
          timingsMs: { ...context.timingsMs, 'lexical-scoring': elapsed(startedAt) },
        };
      }
    },
  });

  const denseRankingStep = createStep({
    id: 'dense-ranking',
    description: 'Ranks candidates by dense similarity only',
    inputSchema: denseRetrievalOutputSchema,
    outputSchema: rankedOutputSchema,
    execute: async ({ inputData }) => {
      const startedAt = performance.now();
      const { candidates, queryMultiVector: _q, ...context } = inputData;
      return {
        ...context,
        weights: { ...DENSE_ONLY_WEIGHTS },
        results: rankDenseOnly(candidates, createNormalizer(context.config.normalization)),
        timingsMs: { ...context.timingsMs, 'dense-ranking': elapsed(startedAt) },
      };
    },
  });

  const selectRankedStep = createStep({
    id: 'select-ranked',
    description: 'Passes on the output of whichever embedding-path branch ran',
    inputSchema: branchOutputSchema,
    outputSchema: rankedOutputSchema,
    execute: async ({ inputData }) => {
      const ranked =
        inputData['hybrid-scoring'] ??
        inputData['cross-encoder-scoring'] ??
        inputData['lexical-scoring'] ??
        inputData['dense-ranking'];
      if (!ranked) throw new Error('No retrieval branch produced results');
      return ranked;
    },
  });

  const aggregateResultsStep = createStep({
    id: 'aggregate-results',
    description: 'Selects the executed branch, truncates to topK and records diagnostics',
    inputSchema: strategyBranchOutputSchema,
    outputSchema: retrievalResultSchema,
    execute: async ({ inputData, mastra }) => {
      const ranked = inputData['bm25-ranking'] ?? inputData['embedding-retrieval'];
      if (!ranked) throw new Error('No retrieval branch produced results');

      const results = [...ranked.results]
        .sort((a, b) => b.finalScore - a.finalScore)
        .slice(0, ranked.config.topK);
      const totalMs = Object.values(ranked.timingsMs).reduce((sum, ms) => sum + ms, 0);

      const diagnostics = {
        requestedStrategy: ranked.requestedStrategy,
        effectiveStrategy: ranked.strategy,
        rerankerMode: ranked.config.rerankerMode,
        domainTermScore: ranked.domainTermScore,
        entityOnlyScore: ranked.entityOnlyScore,
        fallbackReason: ranked.fallbackReasons[0],
        fallbackReasons: ranked.fallbackReasons,
        classification: ranked.classification,
        config: ranked.config,
        retrievalStats: { ...ranked.retrievalStats, rankedCandidates: ranked.results.length },
        timingsMs: { ...ranked.timingsMs, total: Math.round(totalMs * 100) / 100 },
      };

      loggerFor(mastra, deps)?.info('Entity-adaptive hybrid rerank completed', {
        requestedStrategy: ranked.requestedStrategy,
        effectiveStrategy: ranked.strategy,
        rerankerMode: ranked.config.rerankerMode,
        entityScore: ranked.entityScore,
        domainTermScore: ranked.domainTermScore,
        weights: ranked.weights,
        resultCount: results.length,
        fallbackReasons: ranked.fallbackReasons,
        timingsMs: diagnostics.timingsMs,
      });

      return {
        query: ranked.query,
        strategy: ranked.strategy,
        rerankerMode: ranked.config.rerankerMode,
        entityScore: ranked.entityScore,
        domainTermScore: ranked.domainTermScore,
        weights: ranked.weights,
        results,
        diagnostics,
      };
    },
  });

  return {
    classifyQueryStep,
    calculateStrategyStep,
    denseRetrievalStep,
    multiVectorScoringStep,
    normalizeScoresStep,
    linearScoreFusionStep,
    crossEncoderScoringStep,
    crossEncoderFusionStep,
    lexicalScoringStep,
    denseRankingStep,
    bm25RankingStep,
    selectRankedStep,
    aggregateResultsStep,
  };
}

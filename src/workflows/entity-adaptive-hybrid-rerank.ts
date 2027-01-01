import { createWorkflow } from '@mastra/core/workflows';
import {
  denseRetrievalOutputSchema,
  rankedOutputSchema,
  retrievalResultSchema,
  strategyOutputSchema,
  workflowInputSchema,
} from './schemas';
import { createRetrievalSteps, type RetrievalDependencies } from './steps';

export const ENTITY_ADAPTIVE_HYBRID_RERANK_WORKFLOW_ID = 'entity-adaptive-hybrid-rerank';

export function createEntityAdaptiveHybridRerankWorkflow(
  deps: RetrievalDependencies,
  id: string = ENTITY_ADAPTIVE_HYBRID_RERANK_WORKFLOW_ID,
) {
  const steps = createRetrievalSteps(deps);

  // Each step degrades to dense-only ranking instead of failing the run.
  const hybridScoringWorkflow = createWorkflow({
    id: 'hybrid-scoring',
    description: 'Multi-vector scoring, normalization and query-adaptive linear score fusion',
    inputSchema: denseRetrievalOutputSchema,
    outputSchema: rankedOutputSchema,
  })
    .then(steps.multiVectorScoringStep)
    .then(steps.normalizeScoresStep)
    .then(steps.linearScoreFusionStep)
    .commit();

  const crossEncoderScoringWorkflow = createWorkflow({
    id: 'cross-encoder-scoring',
    description: 'Cross-encoder reranking and query-adaptive linear score fusion',
    inputSchema: denseRetrievalOutputSchema,
    outputSchema: rankedOutputSchema,
  })
    .then(steps.crossEncoderScoringStep)
    .then(steps.crossEncoderFusionStep)
    .commit();

  const embeddingRetrievalWorkflow = createWorkflow({
    id: 'embedding-retrieval',
    description: 'Dense retrieval, then multi-vector or cross-encoder reranking for named entities',
    inputSchema: strategyOutputSchema,
    outputSchema: rankedOutputSchema,
  })
    .then(steps.denseRetrievalStep)
    .branch([
      [
        async ({ inputData }) => inputData.strategy === 'HYBRID' && inputData.config.rerankerMode === 'multi-vector',
        hybridScoringWorkflow,
      ],
      [
        async ({ inputData }) => inputData.strategy === 'HYBRID' && inputData.config.rerankerMode === 'cross-encoder',
        crossEncoderScoringWorkflow,
      ],
      [
        async ({ inputData }) => inputData.strategy === 'HYBRID' && inputData.config.rerankerMode === 'lexical',
        steps.lexicalScoringStep,
      ],
      [async ({ inputData }) => inputData.strategy === 'DENSE_ONLY', steps.denseRankingStep],
    ])
    .then(steps.selectRankedStep)
    .commit();

  return createWorkflow({
    id,
    description:
      'Query-adaptive retrieval: BM25 for name-only queries, otherwise dense similarity reranked for named entities',
    inputSchema: workflowInputSchema,
    outputSchema: retrievalResultSchema,
  })
    .then(steps.classifyQueryStep)
    .then(steps.calculateStrategyStep)
    .branch([
      [async ({ inputData }) => inputData.strategy === 'LEXICAL_ONLY', steps.bm25RankingStep],
      [async ({ inputData }) => inputData.strategy !== 'LEXICAL_ONLY', embeddingRetrievalWorkflow],
    ])
    .then(steps.aggregateResultsStep)
    .commit();
}

export type EntityAdaptiveHybridRerankWorkflow = ReturnType<typeof createEntityAdaptiveHybridRerankWorkflow>;

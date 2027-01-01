import { createStep, createWorkflow } from '@mastra/core/workflows';
import { resolveConfig } from '../config';
import { DENSE_ONLY_WEIGHTS } from '../scoring/fusion';
import { retrievalResultSchema, strategyOutputSchema, workflowInputSchema } from './schemas';
import { createRetrievalSteps, type RetrievalDependencies } from './steps';

export const INSTRUCTION_DENSE_WORKFLOW_ID = 'instruction-dense';

/**
 * Dense-only retrieval: the embedder's query instruction, then the deterministic candidateFilter,
 * then dense ranking. No query classification, BM25, multi-vector or cross-encoder reranking.
 */
export function createInstructionDenseWorkflow(
  deps: RetrievalDependencies,
  id: string = INSTRUCTION_DENSE_WORKFLOW_ID,
) {
  const steps = createRetrievalSteps(deps);

  const prepareDenseStep = createStep({
    id: 'prepare-dense-retrieval',
    description: 'Resolves config and fixes the strategy to dense-only',
    inputSchema: workflowInputSchema,
    outputSchema: strategyOutputSchema,
    execute: async ({ inputData }) => ({
      query: inputData.query,
      config: resolveConfig(inputData.config),
      classification: null,
      fallbackReasons: [],
      timingsMs: {},
      requestedStrategy: 'DENSE_ONLY' as const,
      strategy: 'DENSE_ONLY' as const,
      weights: { ...DENSE_ONLY_WEIGHTS },
    }),
  });

  return createWorkflow({
    id,
    description: 'Dense retrieval with the query instruction and company filter; no reranking',
    inputSchema: workflowInputSchema,
    outputSchema: retrievalResultSchema,
  })
    .then(prepareDenseStep)
    .then(steps.denseRetrievalStep)
    .then(steps.denseRankingStep)
    .map(async ({ inputData }) => ({ 'embedding-retrieval': inputData }))
    .then(steps.aggregateResultsStep)
    .commit();
}

export type InstructionDenseWorkflow = ReturnType<typeof createInstructionDenseWorkflow>;

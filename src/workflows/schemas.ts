import { z } from 'zod';
import { queryClassificationSchema } from '../classification/schema';
import { adaptiveRetrievalConfigSchema, configOverridesSchema, rerankerModeSchema } from '../config';

export const retrievalStrategySchema = z.enum(['DENSE_ONLY', 'HYBRID', 'LEXICAL_ONLY']);

export const weightsSchema = z.object({
  dense: z.number(),
  multiVector: z.number(),
  crossEncoder: z.number().optional(),
  lexical: z.number().optional(),
});

export const workflowInputSchema = z.object({
  query: z.string().trim().min(1).max(1000),
  config: configOverridesSchema.optional(),
});

/** State carried through every step so diagnostics survive branching. */
const pipelineContextSchema = z.object({
  query: z.string(),
  config: adaptiveRetrievalConfigSchema,
  classification: queryClassificationSchema.nullable(),
  fallbackReasons: z.array(z.string()),
  timingsMs: z.record(z.string(), z.number()),
});

export const classifyOutputSchema = pipelineContextSchema;

export const strategyOutputSchema = pipelineContextSchema.extend({
  entityScore: z.number().optional(),
  domainTermScore: z.number().optional(),
  entityOnlyScore: z.number().optional(),
  requestedStrategy: retrievalStrategySchema,
  strategy: retrievalStrategySchema,
  weights: weightsSchema,
});

export const candidateSchema = z.object({
  id: z.string(),
  text: z.string(),
  rawDenseScore: z.number(),
  rawMultiVectorScore: z.number().optional(),
  rawCrossEncoderScore: z.number().optional(),
  sources: z.array(z.enum(['dense', 'lexical'])),
  metadata: z.record(z.string(), z.unknown()).optional(),
});

export const denseRetrievalOutputSchema = strategyOutputSchema.extend({
  queryMultiVector: z.array(z.array(z.number())).optional(),
  candidates: z.array(candidateSchema),
  retrievalStats: z.record(z.string(), z.number()),
});

export const multiVectorScoringOutputSchema = denseRetrievalOutputSchema.extend({
  multiVectorFailed: z.boolean(),
});

export const crossEncoderScoringOutputSchema = denseRetrievalOutputSchema.extend({
  crossEncoderFailed: z.boolean(),
});

// Dense scores are absent for BM25 (LEXICAL_ONLY) results, which skip embeddings.
export const searchResultSchema = z.object({
  id: z.string(),
  text: z.string(),
  rawDenseScore: z.number().optional(),
  rawMultiVectorScore: z.number().optional(),
  rawCrossEncoderScore: z.number().optional(),
  rawLexicalScore: z.number().optional(),
  normalizedDenseScore: z.number().optional(),
  normalizedMultiVectorScore: z.number().optional(),
  normalizedCrossEncoderScore: z.number().optional(),
  normalizedLexicalScore: z.number().optional(),
  finalScore: z.number(),
  metadata: z.record(z.string(), z.unknown()).optional(),
});

export const normalizedScoresSchema = z.object({
  normalizedDense: z.array(z.number()),
  normalizedMultiVector: z.array(z.number().nullable()),
});

export const normalizeOutputSchema = multiVectorScoringOutputSchema.extend({
  normalized: normalizedScoresSchema.nullable(),
});

export const rankedOutputSchema = strategyOutputSchema.extend({
  results: z.array(searchResultSchema),
  retrievalStats: z.record(z.string(), z.number()),
});

/** Keyed by the id of whichever branch ran. */
export const branchOutputSchema = z.object({
  'hybrid-scoring': rankedOutputSchema.optional(),
  'cross-encoder-scoring': rankedOutputSchema.optional(),
  'lexical-scoring': rankedOutputSchema.optional(),
  'dense-ranking': rankedOutputSchema.optional(),
});

/** Top-level branch: BM25 for name-only queries, otherwise the embedding path. */
export const strategyBranchOutputSchema = z.object({
  'bm25-ranking': rankedOutputSchema.optional(),
  'embedding-retrieval': rankedOutputSchema.optional(),
});

export const retrievalResultSchema = z.object({
  query: z.string(),
  strategy: retrievalStrategySchema,
  rerankerMode: rerankerModeSchema,
  entityScore: z.number().optional(),
  domainTermScore: z.number().optional(),
  weights: weightsSchema,
  results: z.array(searchResultSchema),
  diagnostics: z.record(z.string(), z.unknown()).optional(),
});

export type Candidate = z.infer<typeof candidateSchema>;
export type RetrievalResult = z.infer<typeof retrievalResultSchema>;
export type RankedOutput = z.infer<typeof rankedOutputSchema>;

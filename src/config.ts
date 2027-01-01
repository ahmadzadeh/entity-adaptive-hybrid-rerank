import { z } from 'zod';

export const normalizationKindSchema = z.enum(['identity', 'min-max', 'fixed-range']);
export type NormalizationKind = z.infer<typeof normalizationKindSchema>;

/** Which second signal the HYBRID branch fuses with dense similarity. */
export const rerankerModeSchema = z.enum(['multi-vector', 'cross-encoder', 'lexical']);
export type RerankerMode = z.infer<typeof rerankerModeSchema>;

export const adaptiveRetrievalConfigSchema = z.object({
  entityThreshold: z.number().min(0).max(1),
  /** Name-only queries at or above this score skip embeddings and reranking and use BM25 on names. */
  entityOnlyThreshold: z.number().min(0).max(1),
  maxMultiVectorWeight: z.number().min(0).max(1),
  candidateCount: z.number().int().min(1).max(1000),
  topK: z.number().int().min(1).max(200),
  normalization: normalizationKindSchema,
  decisionModelTimeoutMs: z.number().int().min(1).max(60_000),
  lexicalRetrievalEnabled: z.boolean(),
  rerankerMode: rerankerModeSchema,
  rerankMinRelativeScore: z.number().min(0).max(1),
});

export type AdaptiveRetrievalConfig = z.infer<typeof adaptiveRetrievalConfigSchema>;

export const configOverridesSchema = adaptiveRetrievalConfigSchema.partial();
export type AdaptiveRetrievalConfigOverrides = z.infer<typeof configOverridesSchema>;

// Experimental defaults from the eval sweep (eval/run.ts --sweep); review before production use.
export const defaultAdaptiveRetrievalConfig: AdaptiveRetrievalConfig = {
  entityThreshold: 0.5,
  entityOnlyThreshold: 0.5,
  maxMultiVectorWeight: 0.75,
  candidateCount: 100,
  topK: 10,
  normalization: 'fixed-range',
  decisionModelTimeoutMs: 2000,
  lexicalRetrievalEnabled: true,
  rerankerMode: 'multi-vector',
  // Wrong-company labels mostly score below 5% of the top cross-encoder score on the labeled entity queries.
  rerankMinRelativeScore: 0.05,
};

export function resolveConfig(
  overrides: AdaptiveRetrievalConfigOverrides = {},
  base: AdaptiveRetrievalConfig = defaultAdaptiveRetrievalConfig,
): AdaptiveRetrievalConfig {
  const definedOverrides = Object.fromEntries(Object.entries(overrides).filter(([, value]) => value !== undefined));
  const config = adaptiveRetrievalConfigSchema.parse({ ...base, ...definedOverrides });
  if (config.candidateCount < config.topK) {
    throw new Error(`candidateCount (${config.candidateCount}) must be >= topK (${config.topK})`);
  }
  return config;
}

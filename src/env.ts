import { z } from 'zod';
import { SHORT_LABEL_MODEL_DIMENSIONS, type ShortLabelModel } from './embeddings/short-label-embedder';

const envSchema = z.object({
  // Database of Embedding/gemma4/contact_search, which owns the contact_types table and its vectors.
  DATABASE_URL: z.string().min(1).default('postgresql://postgres:postgres@127.0.0.1:5432/embeddings'),
  CONTACT_TYPES_TABLE: z.string().default('contact_types'),
  // Dense retrieval reuses the stored embedding_<model>[_cleaned] column; queries use Azure Ada or the same model image.
  DENSE_MODEL: z.enum(['azure_ada', ...Object.keys(SHORT_LABEL_MODEL_DIMENSIONS)] as ['azure_ada', ...ShortLabelModel[]]).default('azure_ada'),
  DENSE_VECTORS: z.enum(['raw', 'cleaned']).default('cleaned'),
  DENSE_EMBED_TIMEOUT_MS: z.coerce.number().int().positive().default(180_000),
  // Mastra's own tables live in a separate schema so contact_types' schema stays untouched.
  MASTRA_STORAGE_SCHEMA: z.string().default('mastra'),

  // BGE-M3 provides only the multi-vector (ColBERT) token vectors.
  BGE_M3_URL: z.url(),
  BGE_M3_API_KEY: z.string().optional(),
  BGE_M3_TIMEOUT_MS: z.coerce.number().int().positive().default(5000),
  BGE_M3_DIMENSION: z.coerce.number().int().positive().default(1024),

  // Shared AI gateway settings, normally exported in the shell (~/.bashrc).
  LLM_BASE_URL: z.url(),
  LLM_API_KEY: z.string().min(1),
  LLM_API_KEY_HEADER: z.string().optional(),
  // Microsoft-Decision-1.1 deployment, served at {LLM_BASE_URL}/v1/systemone.
  DECISION_MODEL_ID: z.string().min(1).default('aimodel-decision-1.1-SwedenCentral-Dev-PRD'),

  // Optional Azure Ada baseline (plain cosine search), same variables as contact_search/azure_ada.py.
  SIRUS_OPENAI_ENDPOINT: z.url().optional(),
  AZURE_OPENAI_API_KEY: z.string().min(1).optional(),
  ADA_VECTORS: z.enum(['raw', 'cleaned']).default('cleaned'),

  BGE_RERANKER_URL: z.url().default('http://127.0.0.1:8001'),
  BGE_RERANKER_TIMEOUT_MS: z.coerce.number().int().positive().default(120_000),

  LOG_LEVEL: z.enum(['debug', 'info', 'warn', 'error']).default('info'),
});

export type Env = z.infer<typeof envSchema>;

export function loadEnv(source: NodeJS.ProcessEnv = process.env): Env {
  const result = envSchema.safeParse(source);
  if (!result.success) {
    throw new Error(`Invalid environment configuration:\n${z.prettifyError(result.error)}`);
  }
  return result.data;
}

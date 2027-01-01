import { z } from 'zod';
import { QWEN_DEFAULT_QUERY_INSTRUCTION } from './embeddings/qwen-query-format';
import { SHORT_LABEL_MODEL_DIMENSIONS, type ShortLabelModel } from './embeddings/short-label-embedder';
import { QWEN_DEFAULT_RERANK_INSTRUCTION, QWEN_DEFAULT_RERANK_MIN_SCORE } from './retrieval/qwen-reranker-client';

const envSchema = z.object({
  // Database of Embedding/gemma4/contact_search, which owns the contact_types table and its vectors.
  DATABASE_URL: z.string().min(1).default('postgresql://postgres:postgres@127.0.0.1:5432/embeddings'),
  CONTACT_TYPES_TABLE: z.string().default('contact_types'),
  // Dense retrieval reuses the stored embedding_<model>[_cleaned] column; queries use the OpenAI embedding or the same model image.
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

  // Optional OpenAI embedding baseline (plain cosine search), same variables as contact_search/azure_ada.py.
  SIRUS_OPENAI_ENDPOINT: z.url().optional(),
  AZURE_OPENAI_API_KEY: z.string().min(1).optional(),
  ADA_VECTORS: z.enum(['raw', 'cleaned']).default('cleaned'),

  // Qwen3-Embedding-0.6B (python qwen/server.py). Stored in embedding_qwen3_emb06b_cleaned, separate from other models.
  QWEN_EMBEDDING_URL: z.url().default('http://127.0.0.1:8002'),
  QWEN_EMBEDDING_API_KEY: z.string().optional(),
  QWEN_EMBEDDING_TIMEOUT_MS: z.coerce.number().int().positive().default(120_000),
  QWEN_EMBEDDING_DIMENSION: z.coerce.number().int().positive().default(1024),
  // Set to an empty string to query without the instruction.
  QWEN_QUERY_INSTRUCTION: z.string().default(QWEN_DEFAULT_QUERY_INSTRUCTION),
  // Qwen3-Reranker-0.6B (python qwen/reranker.py) for the Qwen tab's reranked card.
  QWEN_RERANKER_URL: z.url().default('http://127.0.0.1:8003'),
  QWEN_RERANKER_TIMEOUT_MS: z.coerce.number().int().positive().default(120_000),
  QWEN_RERANKER_INSTRUCTION: z.string().min(1).default(QWEN_DEFAULT_RERANK_INSTRUCTION),
  // Candidates scoring below this P("yes") are removed as irrelevant; 0 keeps every candidate.
  QWEN_RERANKER_MIN_SCORE: z.coerce.number().min(0).max(1).default(QWEN_DEFAULT_RERANK_MIN_SCORE),
  // Dense candidates (before the company filter) passed to the reranker.
  QWEN_RERANK_CANDIDATES: z.coerce.number().int().min(1).max(200).default(20),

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

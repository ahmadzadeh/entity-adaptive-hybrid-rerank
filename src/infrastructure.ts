import pg from 'pg';
import { createQueryClassifier } from './classification/classifier';
import { createDecisionModel } from './classification/decision-model';
import { AdaDenseEmbedder, AzureAdaClient } from './embeddings/azure-ada-client';
import { BgeM3Client } from './embeddings/bge-m3-client';
import { CachingEmbedder } from './embeddings/caching-embedder';
import { QwenEmbeddingClient } from './embeddings/qwen-client';
import { CompositeEmbedder, formatEntityLabel, ShortLabelEmbedder } from './embeddings/short-label-embedder';
import type { Env } from './env';
import { contactTypeTables } from './retrieval/contact-types';
import { BgeRerankerClient } from './retrieval/bge-reranker-client';
import { PgBm25Retriever } from './retrieval/bm25-retriever';
import { PgContactTypeDenseRetriever } from './retrieval/pg-contact-type-dense-retriever';
import { PgLexicalRetriever } from './retrieval/pg-lexical-retriever';
import { PgMultiVectorRepository } from './retrieval/pg-multivector-repository';
import { QwenRerankerClient } from './retrieval/qwen-reranker-client';

/** Dense vectors from Qwen/Qwen3-Embedding-0.6B. A distinct column, since the existing embedding_qwen3 columns hold another model. */
export const QWEN_EMBEDDING_COLUMN = 'embedding_qwen3_emb06b_cleaned';

export function createInfrastructure(env: Env) {
  const pool = new pg.Pool({ connectionString: env.DATABASE_URL, max: 10 });
  const cleaned = env.DENSE_VECTORS === 'cleaned';
  const tables = contactTypeTables(
    env.CONTACT_TYPES_TABLE,
    `embedding_${env.DENSE_MODEL}${cleaned ? '_cleaned' : ''}`,
  );
  const multiVectorEmbedder = new BgeM3Client({
    baseUrl: env.BGE_M3_URL,
    apiKey: env.BGE_M3_API_KEY,
    timeoutMs: env.BGE_M3_TIMEOUT_MS,
    expectedDimension: env.BGE_M3_DIMENSION,
  });
  const adaClient =
    env.SIRUS_OPENAI_ENDPOINT && env.AZURE_OPENAI_API_KEY
      ? new AzureAdaClient({ endpoint: env.SIRUS_OPENAI_ENDPOINT, apiKey: env.AZURE_OPENAI_API_KEY })
      : undefined;
  let denseEmbedder;
  if (env.DENSE_MODEL === 'azure_ada') {
    if (!adaClient) throw new Error('DENSE_MODEL=azure_ada requires SIRUS_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY');
    denseEmbedder = new AdaDenseEmbedder(adaClient, cleaned);
  } else {
    denseEmbedder = new ShortLabelEmbedder({
      model: env.DENSE_MODEL,
      cleaned,
      timeoutMs: env.DENSE_EMBED_TIMEOUT_MS,
    });
  }

  // EmbeddingGemma2 (google/embeddinggemma-2), stored as embedding_gemma_cleaned, embedded per query in Docker.
  const gemmaEmbedder = new CachingEmbedder(
    new ShortLabelEmbedder({ model: 'gemma', cleaned: true, timeoutMs: env.DENSE_EMBED_TIMEOUT_MS }),
  );
  const gemmaRetriever = new PgContactTypeDenseRetriever(pool, contactTypeTables(env.CONTACT_TYPES_TABLE, 'embedding_gemma_cleaned'));

  // Qwen3-Embedding-0.6B: queries use the business instruction, documents are stored without one (scripts/embed-qwen.ts).
  const qwenEmbedder = new QwenEmbeddingClient({
    baseUrl: env.QWEN_EMBEDDING_URL,
    apiKey: env.QWEN_EMBEDDING_API_KEY,
    timeoutMs: env.QWEN_EMBEDDING_TIMEOUT_MS,
    expectedDimension: env.QWEN_EMBEDDING_DIMENSION,
    instruction: env.QWEN_QUERY_INSTRUCTION,
  });
  const qwenPlainEmbedder = new QwenEmbeddingClient({
    baseUrl: env.QWEN_EMBEDDING_URL,
    apiKey: env.QWEN_EMBEDDING_API_KEY,
    timeoutMs: env.QWEN_EMBEDDING_TIMEOUT_MS,
    expectedDimension: env.QWEN_EMBEDDING_DIMENSION,
    instruction: '',
  });
  const qwenTables = contactTypeTables(env.CONTACT_TYPES_TABLE, QWEN_EMBEDDING_COLUMN);
  const qwenRetriever = new PgContactTypeDenseRetriever(pool, qwenTables);

  return {
    pool,
    tables,
    classifier: createQueryClassifier(createDecisionModel(env)),
    embedder: new CompositeEmbedder(denseEmbedder, multiVectorEmbedder, formatEntityLabel),
    multiVectorEmbedder,
    denseRetriever: new PgContactTypeDenseRetriever(pool, tables),
    multiVectorRepository: new PgMultiVectorRepository(pool, tables),
    lexicalRetriever: new PgLexicalRetriever(pool, tables),
    bm25Retriever: new PgBm25Retriever(pool, tables),
    reranker: new BgeRerankerClient({ baseUrl: env.BGE_RERANKER_URL, timeoutMs: env.BGE_RERANKER_TIMEOUT_MS }),
    gemma: {
      embedder: new CompositeEmbedder(gemmaEmbedder, multiVectorEmbedder, formatEntityLabel),
      denseRetriever: gemmaRetriever,
      baseline: { embedder: gemmaEmbedder, retriever: gemmaRetriever, cleaned: true, dimensions: 768 },
    },
    qwen: {
      embedder: qwenEmbedder,
      denseRetriever: qwenRetriever,
      queryEmbedder: qwenEmbedder,
      plainEmbedder: qwenPlainEmbedder,
      tables: qwenTables,
      instruction: env.QWEN_QUERY_INSTRUCTION,
      reranker: new QwenRerankerClient({
        baseUrl: env.QWEN_RERANKER_URL,
        timeoutMs: env.QWEN_RERANKER_TIMEOUT_MS,
        instruction: env.QWEN_RERANKER_INSTRUCTION,
        companyNeutral: true,
        processContext: true,
      }),
      rerankInstruction: env.QWEN_RERANKER_INSTRUCTION,
      rerankMinScore: env.QWEN_RERANKER_MIN_SCORE,
      rerankCandidates: env.QWEN_RERANK_CANDIDATES,
    },
    adaBaseline: {
      embedder: adaClient,
      cleaned: env.ADA_VECTORS === 'cleaned',
      retriever: new PgContactTypeDenseRetriever(
        pool,
        contactTypeTables(env.CONTACT_TYPES_TABLE, `embedding_azure_ada${env.ADA_VECTORS === 'cleaned' ? '_cleaned' : ''}`),
      ),
    },
    async close() {
      await pool.end();
    },
  };
}

export type Infrastructure = ReturnType<typeof createInfrastructure>;

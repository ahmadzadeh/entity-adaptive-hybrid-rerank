import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import { registerApiRoute } from '@mastra/core/server';
import { z } from 'zod';
import { cleanLabel } from '../embeddings/short-label-embedder';
import { ADA_DIMENSIONS } from '../embeddings/azure-ada-client';
import type { Infrastructure } from '../infrastructure';
import { RERANKER_MODEL } from '../retrieval/bge-reranker-client';
import { filterByCompany } from '../retrieval/company-filter';
import { QWEN_RERANKER_MODEL, type QwenRerankOrder } from '../retrieval/qwen-reranker-client';
import { workflowInputSchema } from '../workflows/schemas';

const adaInputSchema = z.object({
  query: z.string().trim().min(1).max(1000),
  topK: z.number().int().min(1).max(200).default(10),
});

const adaRerankInputSchema = adaInputSchema.extend({
  minRelativeScore: z.number().min(0).max(1).default(0.05),
});

/** minScore overrides QWEN_RERANKER_MIN_SCORE; 0 keeps every candidate. */
const qwenRerankInputSchema = adaInputSchema.extend({
  minScore: z.number().min(0).max(1).optional(),
});

/** Contacts of the queried company first, then generic contacts, each by reranker score (see eval:qwen-rerank). */
const QWEN_RERANK_ORDER: QwenRerankOrder = 'company-first';

const WORKFLOW_KEYS = {
  openai: 'entityAdaptiveHybridRerank',
  gemma: 'entityAdaptiveHybridRerankGemma',
  qwen: 'instructionDenseQwen',
} as const;
const runInputSchema = workflowInputSchema.extend({ pipeline: z.enum(['openai', 'gemma', 'qwen']).default('openai') });

// Served from src/mastra/public, which `mastra dev` and `mastra build` copy into the server's working directory.
const STATIC_FILES: Record<string, { file: string; type: string }> = {
  '/search': { file: 'index.html', type: 'text/html; charset=utf-8' },
  '/search/app.js': { file: 'app.js', type: 'text/javascript; charset=utf-8' },
  '/search/app.css': { file: 'app.css', type: 'text/css; charset=utf-8' },
  '/search/theme.js': { file: 'theme.js', type: 'text/javascript; charset=utf-8' },
};

const SECURITY_HEADERS = {
  'Cache-Control': 'no-store',
  'X-Content-Type-Options': 'nosniff',
  'Content-Security-Policy': "default-src 'self'; frame-ancestors 'self'",
};

function errorResponse(status: number, message: string): Response {
  return Response.json({ error: message }, { status, headers: SECURITY_HEADERS });
}

export function createUiRoutes(infrastructure: Infrastructure) {
  const { pool, tables } = infrastructure;

  /** Qwen dense candidates with the company filter applied before the cut, so every card can fill its top K. */
  async function qwenCandidates(query: string, topK: number) {
    const { queryEmbedder, denseRetriever, rerankCandidates } = infrastructure.qwen;
    const startedAt = performance.now();
    const [{ dense }] = await queryEmbedder.embed([query], { dense: true, multiVector: false });
    if (!dense) throw new Error('Qwen3-Embedding returned no vector');
    const embeddingMs = performance.now() - startedAt;
    const hits = filterByCompany(await denseRetriever.search(dense, Math.max(topK, rerankCandidates)), query);
    return { hits, embeddingMs };
  }

  const staticRoutes = Object.entries(STATIC_FILES).map(([path, { file, type }]) =>
    registerApiRoute(path, {
      method: 'GET',
      requiresAuth: false,
      handler: async () =>
        new Response(await readFile(join(process.cwd(), file)), {
          headers: { ...SECURITY_HEADERS, 'Content-Type': type },
        }),
    }),
  );

  return [
    ...staticRoutes,

    registerApiRoute('/search/api/contact-types', {
      method: 'GET',
      requiresAuth: false,
      handler: async () => {
        try {
          const { rows } = await pool.query<{ id: number; name: string; occurrences: number }>(
            `SELECT id, name, occurrences FROM ${tables.table} ORDER BY name`,
          );
          return Response.json(rows, { headers: SECURITY_HEADERS });
        } catch {
          return errorResponse(503, 'Database unavailable. Is the pgvector container running?');
        }
      },
    }),

    registerApiRoute('/search/api/run', {
      method: 'POST',
      requiresAuth: false,
      handler: async c => {
        const parsed = runInputSchema.safeParse(await c.req.json().catch(() => undefined));
        if (!parsed.success) return errorResponse(400, parsed.error.issues.map(i => i.message).join('; '));
        const { pipeline, ...inputData } = parsed.data;

        const startedAt = performance.now();
        const run = await c.get('mastra').getWorkflow(WORKFLOW_KEYS[pipeline]).createRun();
        const result = await run.start({ inputData });
        if (result.status !== 'success') {
          const error = (result as { error?: { message?: string } }).error;
          return errorResponse(500, `Workflow ${result.status}: ${error?.message ?? 'unknown error'}`);
        }
        return Response.json(
          { runId: run.runId, pipeline, elapsedMs: Math.round(performance.now() - startedAt), ...result.result },
          { headers: SECURITY_HEADERS },
        );
      },
    }),

    // EmbeddingGemma2 baseline: plain cosine search, sharing the workflow's cached query embedding.
    registerApiRoute('/search/api/gemma', {
      method: 'POST',
      requiresAuth: false,
      handler: async c => {
        const parsed = adaInputSchema.safeParse(await c.req.json().catch(() => undefined));
        if (!parsed.success) return errorResponse(400, parsed.error.issues.map(i => i.message).join('; '));
        const { embedder, retriever, dimensions } = infrastructure.gemma.baseline;
        const embeddingText = cleanLabel(parsed.data.query);
        if (!embeddingText) return errorResponse(400, 'No text remains after replacing underscores with spaces.');
        try {
          const startedAt = performance.now();
          const [{ dense }] = await embedder.embed([parsed.data.query], { dense: true, multiVector: false });
          if (!dense) throw new Error('EmbeddingGemma2 returned no vector');
          const embeddingMs = performance.now() - startedAt;
          const hits = await retriever.search(dense, parsed.data.topK);
          return Response.json(
            {
              query: parsed.data.query,
              embeddingText,
              vectors: 'cleaned',
              dimensions,
              embeddingMs: Math.round(embeddingMs),
              elapsedMs: Math.round(performance.now() - startedAt),
              results: hits.map(hit => ({ id: hit.id, text: hit.text, score: hit.rawDenseScore, metadata: hit.metadata })),
            },
            { headers: SECURITY_HEADERS },
          );
        } catch (error) {
          return errorResponse(502, error instanceof Error ? error.message : 'EmbeddingGemma2 search failed');
        }
      },
    }),

    // Qwen3-Embedding-0.6B baseline: instruction-conditioned query embedding, then the deterministic company rules.
    registerApiRoute('/search/api/qwen', {
      method: 'POST',
      requiresAuth: false,
      handler: async c => {
        const parsed = adaInputSchema.safeParse(await c.req.json().catch(() => undefined));
        if (!parsed.success) return errorResponse(400, parsed.error.issues.map(i => i.message).join('; '));
        try {
          const startedAt = performance.now();
          const { hits, embeddingMs } = await qwenCandidates(parsed.data.query, parsed.data.topK);
          return Response.json(
            {
              query: parsed.data.query,
              embeddingText: parsed.data.query,
              vectors: infrastructure.qwen.tables.embeddingColumn,
              instruction: infrastructure.qwen.instruction,
              embeddingMs: Math.round(embeddingMs),
              elapsedMs: Math.round(performance.now() - startedAt),
              results: hits.slice(0, parsed.data.topK).map(hit => ({ id: hit.id, text: hit.text, score: hit.rawDenseScore, metadata: hit.metadata })),
            },
            { headers: SECURITY_HEADERS },
          );
        } catch (error) {
          return errorResponse(502, error instanceof Error ? error.message : 'Qwen3-Embedding search failed');
        }
      },
    }),

    // The same candidates reranked by Qwen3-Reranker-0.6B; candidates below the minimum P("yes") are removed.
    registerApiRoute('/search/api/qwen-rerank', {
      method: 'POST',
      requiresAuth: false,
      handler: async c => {
        const parsed = qwenRerankInputSchema.safeParse(await c.req.json().catch(() => undefined));
        if (!parsed.success) return errorResponse(400, parsed.error.issues.map(i => i.message).join('; '));
        const { reranker, rerankCandidates, rerankInstruction, rerankMinScore } = infrastructure.qwen;
        const minScore = parsed.data.minScore ?? rerankMinScore;
        try {
          const startedAt = performance.now();
          const { hits, embeddingMs } = await qwenCandidates(parsed.data.query, parsed.data.topK);
          const candidates = hits.slice(0, Math.max(rerankCandidates, parsed.data.topK));
          const rerankStartedAt = performance.now();
          const { results, removed } = await reranker.rerank(parsed.data.query, candidates, parsed.data.topK, minScore, QWEN_RERANK_ORDER);
          const withRerankText = <T extends { text: string }>(hit: T) => ({ ...hit, rerankText: reranker.documentText(hit.text) });
          return Response.json(
            {
              query: parsed.data.query,
              rerankText: reranker.modelText(parsed.data.query),
              vectors: infrastructure.qwen.tables.embeddingColumn,
              model: QWEN_RERANKER_MODEL,
              instruction: rerankInstruction,
              minScore,
              order: QWEN_RERANK_ORDER,
              candidateCount: candidates.length,
              removedCount: removed.length,
              embeddingMs: Math.round(embeddingMs),
              rerankMs: Math.round(performance.now() - rerankStartedAt),
              elapsedMs: Math.round(performance.now() - startedAt),
              results: results.map(withRerankText),
              removed: removed.slice(0, parsed.data.topK).map(withRerankText),
            },
            { headers: SECURITY_HEADERS },
          );
        } catch (error) {
          return errorResponse(502, error instanceof Error ? error.message : 'Qwen3 reranking failed');
        }
      },
    }),

    ...[false, true].map(rerank => registerApiRoute(rerank ? '/search/api/ada-rerank' : '/search/api/ada', {
      method: 'POST',
      requiresAuth: false,
      handler: async c => {
        const { embedder, retriever, cleaned } = infrastructure.adaBaseline;
        if (!embedder) return errorResponse(503, 'OpenAI embedding is not configured. Set SIRUS_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY.');
        const parsed = (rerank ? adaRerankInputSchema : adaInputSchema).safeParse(await c.req.json().catch(() => undefined));
        if (!parsed.success) return errorResponse(400, parsed.error.issues.map(i => i.message).join('; '));

        const minRelativeScore = 'minRelativeScore' in parsed.data && typeof parsed.data.minRelativeScore === 'number'
          ? parsed.data.minRelativeScore : 0;

        const embeddingText = cleaned ? cleanLabel(parsed.data.query) : parsed.data.query;
        if (!embeddingText) return errorResponse(400, 'No text remains after replacing underscores with spaces.');
        try {
          const startedAt = performance.now();
          const [vector] = await embedder.embed([embeddingText]);
          const embeddingMs = performance.now() - startedAt;
          const candidateCount = rerank ? Math.max(20, parsed.data.topK) : parsed.data.topK;
          const hits = await retriever.search(vector, candidateCount);
          const rerankStartedAt = performance.now();
          const results = rerank
            ? await infrastructure.reranker.rerank(parsed.data.query, hits, parsed.data.topK, minRelativeScore)
            : hits.map(hit => ({ id: hit.id, text: hit.text, score: hit.rawDenseScore, metadata: hit.metadata }));
          return Response.json(
            {
              query: parsed.data.query,
              embeddingText,
              vectors: cleaned ? 'cleaned' : 'raw',
              dimensions: ADA_DIMENSIONS,
              embeddingMs: Math.round(embeddingMs),
              elapsedMs: Math.round(performance.now() - startedAt),
              ...(rerank ? {
                model: RERANKER_MODEL,
                minRelativeScore,
                candidateCount: hits.length,
                rerankMs: Math.round(performance.now() - rerankStartedAt),
              } : {}),
              results,
            },
            { headers: SECURITY_HEADERS },
          );
        } catch (error) {
          return errorResponse(502, error instanceof Error ? error.message : 'OpenAI embedding search failed');
        }
      },
    })),
  ];
}

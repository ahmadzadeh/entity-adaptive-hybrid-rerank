import { readFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import pg from 'pg';
import { z } from 'zod';
import { QwenEmbeddingClient } from '../src/embeddings/qwen-client';
import { loadEnv } from '../src/env';
import { QWEN_EMBEDDING_COLUMN } from '../src/infrastructure';
import { filterByCompany } from '../src/retrieval/company-filter';
import { contactTypeTables } from '../src/retrieval/contact-types';
import { PgContactTypeDenseRetriever } from '../src/retrieval/pg-contact-type-dense-retriever';
import { QwenRerankerClient, selectReranked, type QwenRerankOrder } from '../src/retrieval/qwen-reranker-client';
import type { DenseHit } from '../src/retrieval/types';
import { mean, ndcgAtK, recallAtK, reciprocalRank, top1Accuracy, type Relevance } from './metrics';

/**
 * Compares Qwen3-Reranker-0.6B variants (instruction, company-neutral input, business-process context), orderings and
 * minimum scores on top of the Qwen3 instruction embedding. Every variant reranks the same candidates: dense top-N
 * with QWEN_QUERY_INSTRUCTION, then the company filter.
 *   npm run eval:qwen-rerank -- [--variants file.json] [--thresholds 0,0.3,0.5] [--show b01,h22]
 */
const { values: args } = parseArgs({
  options: {
    variants: { type: 'string', default: 'eval/fixtures/qwen-reranker-variants.json' },
    fixture: { type: 'string', default: 'eval/fixtures/qwen-business-queries.json' },
    thresholds: { type: 'string', default: '0,0.1,0.2,0.3,0.5,0.7' },
    show: { type: 'string', default: '' },
  },
});

const queries = z
  .array(z.object({ id: z.string(), query: z.string(), category: z.string(), relevance: z.record(z.string(), z.number()) }))
  .parse(JSON.parse(await readFile(args.fixture, 'utf8')));
const variants = z
  .record(z.string(), z.object({ instruction: z.string().min(1), companyNeutral: z.boolean(), processContext: z.boolean() }))
  .parse(JSON.parse(await readFile(args.variants, 'utf8')));
const env = loadEnv();
const thresholds = args.thresholds.split(',').map(Number);
const show = new Set(args.show.split(',').filter(Boolean));
const TOP_K = 10;
const round = (value: number) => Number(value.toFixed(3));

const pool = new pg.Pool({ connectionString: env.DATABASE_URL, max: 4 });
const retriever = new PgContactTypeDenseRetriever(pool, contactTypeTables(env.CONTACT_TYPES_TABLE, QWEN_EMBEDDING_COLUMN));

/** Quality of a returned list, plus how much of it is unlabeled (irrelevant) and how many labeled hits were dropped. */
function measure(ids: string[], relevance: Relevance, pool: readonly string[]) {
  const returned = ids.slice(0, TOP_K);
  const relevantInPool = pool.filter(id => (relevance[id] ?? 0) > 0);
  return {
    top1: top1Accuracy(ids, relevance),
    recall5: recallAtK(ids, relevance, 5),
    mrr: reciprocalRank(ids, relevance),
    ndcg10: ndcgAtK(ids, relevance, TOP_K),
    returned: returned.length,
    irrelevant: returned.length ? returned.filter(id => !(relevance[id] > 0)).length / returned.length : 0,
    relevantRemoved: relevantInPool.length ? relevantInPool.filter(id => !ids.includes(id)).length / relevantInPool.length : 0,
    empty: ids.length === 0 ? 1 : 0,
  };
}

function summarize(name: string, rows: ReturnType<typeof measure>[], msPerQuery?: number) {
  return {
    variant: name,
    'Top-1': round(mean(rows.map(r => r.top1))),
    'Recall@5': round(mean(rows.map(r => r.recall5))),
    MRR: round(mean(rows.map(r => r.mrr))),
    'nDCG@10': round(mean(rows.map(r => r.ndcg10))),
    'avg returned': Number(mean(rows.map(r => r.returned)).toFixed(1)),
    'irrelevant share': round(mean(rows.map(r => r.irrelevant))),
    'relevant removed': round(mean(rows.map(r => r.relevantRemoved))),
    'empty lists': rows.reduce((sum, r) => sum + r.empty, 0),
    ...(msPerQuery === undefined ? {} : { 'rerank ms/query': Math.round(msPerQuery) }),
  };
}

try {
  const embedder = new QwenEmbeddingClient({
    baseUrl: env.QWEN_EMBEDDING_URL,
    apiKey: env.QWEN_EMBEDDING_API_KEY,
    timeoutMs: env.QWEN_EMBEDDING_TIMEOUT_MS,
    expectedDimension: env.QWEN_EMBEDDING_DIMENSION,
    instruction: env.QWEN_QUERY_INSTRUCTION,
  });
  const embeddings = await embedder.embed(queries.map(q => q.query), { dense: true, multiVector: false });
  const pools: DenseHit[][] = [];
  for (const [i, query] of queries.entries()) {
    pools.push(filterByCompany(await retriever.search(embeddings[i].dense!, env.QWEN_RERANK_CANDIDATES), query.query));
  }

  const summary = [
    summarize(
      'dense only (instruction embedding)',
      queries.map((q, i) => measure(pools[i].map(h => h.id), q.relevance, pools[i].map(h => h.id))),
    ),
  ];
  const orders: QwenRerankOrder[] = ['score', 'company-first'];
  for (const [name, variant] of Object.entries(variants)) {
    const reranker = new QwenRerankerClient({ baseUrl: env.QWEN_RERANKER_URL, timeoutMs: env.QWEN_RERANKER_TIMEOUT_MS, ...variant });
    const startedAt = performance.now();
    const scores: number[][] = [];
    for (const [i, query] of queries.entries()) scores.push(await reranker.score(query.query, pools[i]));
    const msPerQuery = (performance.now() - startedAt) / queries.length;
    for (const order of orders) {
      for (const [i, query] of queries.entries()) {
        if (!show.has(query.id)) continue;
        const { results, removed } = selectReranked(query.query, pools[i], scores[i], 12, 0.5, order);
        console.log(`${name} (${order}) | ${query.id} "${query.query}":`);
        for (const hit of [...results, ...removed].slice(0, 12)) {
          console.log(`  ${hit.score.toFixed(3)} [${query.relevance[hit.id] ?? 0}] ${hit.text}${hit.score < 0.5 ? '  (below 0.5)' : ''}`);
        }
      }
      for (const threshold of thresholds) {
        const rows = queries.map((q, i) => {
          const { results } = selectReranked(q.query, pools[i], scores[i], pools[i].length, threshold, order);
          return measure(results.map(h => h.id), q.relevance, pools[i].map(h => h.id));
        });
        summary.push(summarize(`${name} | ${order} | >= ${threshold}`, rows, msPerQuery));
      }
    }
  }

  console.log(
    `\n${queries.length} queries; dense top ${env.QWEN_RERANK_CANDIDATES} with the query instruction, company filter, then the reranker. ` +
      `"irrelevant share" = unlabeled results in the returned top ${TOP_K}; "relevant removed" = labeled candidates dropped by the threshold.`,
  );
  console.table(summary);
} finally {
  await pool.end();
}

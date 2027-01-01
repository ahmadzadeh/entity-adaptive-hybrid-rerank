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
import { mean, ndcgAtK, recallAtK, reciprocalRank, top1Accuracy } from './metrics';

/**
 * Compares Qwen3-Embedding query instructions with dense retrieval only (no reranking), the same deterministic
 * company filter, and the stored document vectors. Needs Postgres and the Qwen service, not Azure.
 *   npm run eval:qwen-instructions -- [--candidates file.json] [--show b01,h22]
 */
const { values: args } = parseArgs({
  options: {
    candidates: { type: 'string', default: 'eval/fixtures/qwen-instructions.json' },
    fixture: { type: 'string', default: 'eval/fixtures/qwen-business-queries.json' },
    show: { type: 'string', default: '' },
  },
});

const queries = z
  .array(z.object({ id: z.string(), query: z.string(), category: z.string(), relevance: z.record(z.string(), z.number()) }))
  .parse(JSON.parse(await readFile(args.fixture, 'utf8')));
const candidates = z.record(z.string(), z.string()).parse(JSON.parse(await readFile(args.candidates, 'utf8')));
const env = loadEnv();
if (!Object.values(candidates).includes(env.QWEN_QUERY_INSTRUCTION)) {
  candidates['configured (QWEN_QUERY_INSTRUCTION)'] = env.QWEN_QUERY_INSTRUCTION;
}
const show = new Set(args.show.split(',').filter(Boolean));
const CANDIDATE_COUNT = 100;
const round = (value: number) => Number(value.toFixed(3));

const pool = new pg.Pool({ connectionString: env.DATABASE_URL, max: 4 });
const retriever = new PgContactTypeDenseRetriever(pool, contactTypeTables(env.CONTACT_TYPES_TABLE, QWEN_EMBEDDING_COLUMN));

try {
  const summary = [];
  const byCategory = new Map<string, Record<string, unknown>>();
  for (const [name, instruction] of Object.entries(candidates)) {
    const client = new QwenEmbeddingClient({
      baseUrl: env.QWEN_EMBEDDING_URL,
      apiKey: env.QWEN_EMBEDDING_API_KEY,
      timeoutMs: env.QWEN_EMBEDDING_TIMEOUT_MS,
      expectedDimension: env.QWEN_EMBEDDING_DIMENSION,
      instruction,
    });
    const startedAt = performance.now();
    const embeddings = await client.embed(queries.map(q => q.query), { dense: true, multiVector: false });
    const embedMsPerQuery = (performance.now() - startedAt) / queries.length;

    const rows = [];
    for (const [i, query] of queries.entries()) {
      const hits = filterByCompany(await retriever.search(embeddings[i].dense!, CANDIDATE_COUNT), query.query);
      const ids = hits.map(hit => hit.id);
      rows.push({
        category: query.category,
        top1: top1Accuracy(ids, query.relevance),
        recall5: recallAtK(ids, query.relevance, 5),
        mrr: reciprocalRank(ids, query.relevance),
        ndcg10: ndcgAtK(ids, query.relevance, 10),
      });
      if (show.has(query.id)) {
        const top = hits.slice(0, 7).map(h => `${h.text} [${query.relevance[h.id] ?? 0}] ${h.rawDenseScore.toFixed(3)}`);
        console.log(`${name} | ${query.id} "${query.query}":\n  ${top.join('\n  ')}`);
      }
    }
    summary.push({
      instruction: name,
      'Top-1': round(mean(rows.map(r => r.top1))),
      'Recall@5': round(mean(rows.map(r => r.recall5))),
      MRR: round(mean(rows.map(r => r.mrr))),
      'nDCG@10': round(mean(rows.map(r => r.ndcg10))),
      'embed ms/query (batched)': Number(embedMsPerQuery.toFixed(1)),
    });
    for (const category of new Set(queries.map(q => q.category))) {
      const row = byCategory.get(category) ?? { category };
      row[name] = round(mean(rows.filter(r => r.category === category).map(r => r.ndcg10)));
      byCategory.set(category, row);
    }
  }

  console.log(`\n${queries.length} queries from ${args.fixture}; dense only, company filter applied to every instruction`);
  console.table(summary);
  console.log('nDCG@10 by category:');
  console.table([...byCategory.values()]);
} finally {
  await pool.end();
}

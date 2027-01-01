import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { z } from 'zod';
import { classifyQuery } from '../src/classification/classifier';
import { defaultAdaptiveRetrievalConfig, resolveConfig } from '../src/config';
import { loadEnv } from '../src/env';
import { createInfrastructure } from '../src/infrastructure';
import { contactCompany, filterByCompany, findCompanies } from '../src/retrieval/company-filter';
import type { DenseHit } from '../src/retrieval/types';
import type { ScoredCandidate } from '../src/scoring/ranking';
import { computeEntityScore } from '../src/scoring/strategy';
import { mean, ndcgAtK, percentile, recallAtK, reciprocalRank, top1Accuracy } from './metrics';
import { runStrategy, type CandidatePool, type StrategyName, type StrategyOptions } from './strategies';

const fixtureSchema = z.array(
  z.object({
    id: z.string(),
    query: z.string(),
    category: z.string(),
    relevance: z.record(z.string(), z.number().min(0)),
  }),
);

/** Same head size the workflow reranks (see eval/run.ts). */
const CROSS_ENCODER_POOL = 30;
const TOP_K = 5;

const fixturePath = 'eval/fixtures/qwen-business-queries.json';
const queries = fixtureSchema.parse(JSON.parse(await readFile(fixturePath, 'utf8')));
const config = resolveConfig({}, defaultAdaptiveRetrievalConfig);
const options: StrategyOptions = { config, staticMultiVectorWeight: 0.3, rrfK: 60 };
const env = loadEnv();
const infra = createInfrastructure(env);

interface Variant {
  name: string;
  strategy: StrategyName;
  rerank: boolean;
  embed: (query: string) => Promise<number[]>;
  search: (vector: number[], k: number) => Promise<DenseHit[]>;
}

const variants: Variant[] = [
  {
    name: `semantic-baseline (${env.DENSE_MODEL})`,
    strategy: 'dense-only',
    rerank: false,
    embed: async query => {
      const [embedding] = await infra.embedder.embed([query], { dense: true, multiVector: false });
      return embedding.dense!;
    },
    search: (vector, k) => infra.denseRetriever.search(vector, k),
  },
  {
    name: 'qwen3-emb06b no-instruction',
    strategy: 'dense-only',
    rerank: false,
    embed: async query => {
      const [embedding] = await infra.qwen.plainEmbedder.embed([query], { dense: true, multiVector: false });
      return embedding.dense!;
    },
    search: (vector, k) => infra.qwen.denseRetriever.search(vector, k),
  },
  {
    name: 'qwen3-emb06b business-instruction',
    strategy: 'dense-only',
    rerank: false,
    embed: async query => {
      const [embedding] = await infra.qwen.queryEmbedder.embed([query], { dense: true, multiVector: false });
      return embedding.dense!;
    },
    search: (vector, k) => infra.qwen.denseRetriever.search(vector, k),
  },
  {
    name: 'qwen3-emb06b business-instruction + rerank',
    strategy: 'adaptive-cross-encoder',
    rerank: true,
    embed: async query => {
      const [embedding] = await infra.qwen.queryEmbedder.embed([query], { dense: true, multiVector: false });
      return embedding.dense!;
    },
    search: (vector, k) => infra.qwen.denseRetriever.search(vector, k),
  },
];

interface QueryResult {
  id: string;
  query: string;
  category: string;
  variant: string;
  top: { id: string; text: string; company: string }[];
  top1: number;
  recall5: number;
  mrr: number;
  ndcg10: number;
  latencyMs: number;
  /** Top-K results whose company is a different one than the query's; undefined when the query names no company. */
  incorrectCompany?: { count: number; slots: number };
}

const round = (value: number, digits = 3) => (Number.isFinite(value) ? Number(value.toFixed(digits)) : value);

async function classifyEntityScore(query: string): Promise<{ entityScore?: number; ms: number }> {
  const startedAt = performance.now();
  try {
    const classification = await classifyQuery(infra.classifier, query, { timeoutMs: config.decisionModelTimeoutMs });
    return { entityScore: computeEntityScore(classification), ms: performance.now() - startedAt };
  } catch (error) {
    console.warn(`classification failed for "${query}": ${(error as Error).message}`);
    return { ms: performance.now() - startedAt };
  }
}

function incorrectCompany(ranked: readonly ScoredCandidate[], query: string) {
  const queryCompanies = findCompanies(query);
  if (queryCompanies.length === 0) return undefined;
  const top = ranked.slice(0, TOP_K);
  const count = top.filter(c => {
    const company = contactCompany(c.text);
    return company !== undefined && !queryCompanies.includes(company);
  }).length;
  return { count, slots: top.length };
}

try {
  const results: QueryResult[] = [];

  for (const query of queries) {
    const classification = await classifyEntityScore(query.query);

    for (const variant of variants) {
      const startedAt = performance.now();
      const vector = await variant.embed(query.query);
      const hits = filterByCompany(await variant.search(vector, config.candidateCount), query.query);
      let candidates: ScoredCandidate[] = hits.map(hit => ({
        id: hit.id,
        text: hit.text,
        rawDenseScore: hit.rawDenseScore,
        metadata: hit.metadata,
      }));
      let latencyMs = performance.now() - startedAt;

      if (variant.rerank) {
        const head = candidates.slice(0, Math.max(config.topK, CROSS_ENCODER_POOL));
        const crossEncoderStartedAt = performance.now();
        const scores = head.length ? await infra.reranker.score(query.query, head) : [];
        latencyMs += performance.now() - crossEncoderStartedAt + classification.ms;
        candidates = candidates.map((c, i) => (i < scores.length ? { ...c, rawCrossEncoderScore: scores[i] } : c));
      }

      const pool: CandidatePool = { candidates, entityScore: classification.entityScore };
      const { ranked } = runStrategy(variant.strategy, pool, options);
      const ids = ranked.map(c => c.id);
      results.push({
        id: query.id,
        query: query.query,
        category: query.category,
        variant: variant.name,
        top: ranked.slice(0, TOP_K).map(c => ({ id: c.id, text: c.text, company: contactCompany(c.text) ?? 'generic' })),
        top1: top1Accuracy(ids, query.relevance),
        recall5: recallAtK(ids, query.relevance, TOP_K),
        mrr: reciprocalRank(ids, query.relevance),
        ndcg10: ndcgAtK(ids, query.relevance, 10),
        latencyMs,
        incorrectCompany: incorrectCompany(ranked, query.query),
      });
    }
    console.log(`done ${query.id}: ${query.query}`);
  }

  const summary = variants.map(variant => {
    const rows = results.filter(r => r.variant === variant.name);
    const withCompany = rows.filter(r => r.incorrectCompany);
    const bad = withCompany.reduce((sum, r) => sum + r.incorrectCompany!.count, 0);
    const slots = withCompany.reduce((sum, r) => sum + r.incorrectCompany!.slots, 0);
    return {
      variant: variant.name,
      'Top-1': round(mean(rows.map(r => r.top1))),
      'Recall@5': round(mean(rows.map(r => r.recall5))),
      MRR: round(mean(rows.map(r => r.mrr))),
      'nDCG@10': round(mean(rows.map(r => r.ndcg10))),
      'p50 ms': round(percentile(rows.map(r => r.latencyMs), 50), 1),
      'p95 ms': round(percentile(rows.map(r => r.latencyMs), 95), 1),
      'Incorrect company rate': round(slots ? bad / slots : 0),
    };
  });

  const categories = [...new Set(queries.map(q => q.category))];
  const byCategory = categories.map(category => {
    const row: Record<string, unknown> = { category };
    for (const variant of variants) {
      const rows = results.filter(r => r.variant === variant.name && r.category === category);
      row[variant.name] = round(mean(rows.map(r => r.ndcg10)));
    }
    return row;
  });

  console.log(`\nFixture: ${queries.length} queries, company filter applied to every variant`);
  console.table(summary);
  console.log('nDCG@10 by category:');
  console.table(byCategory);

  await mkdir('eval/results', { recursive: true });
  const file = `eval/results/qwen-business-${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
  await writeFile(file, JSON.stringify({ config, fixture: fixturePath, summary, results }, null, 2));
  console.log(`Report written to ${file}`);
} finally {
  await infra.close();
}

import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { z } from 'zod';
import { classifyQuery } from '../src/classification/classifier';
import { defaultAdaptiveRetrievalConfig, normalizationKindSchema, resolveConfig, type AdaptiveRetrievalConfig } from '../src/config';
import { loadEnv } from '../src/env';
import { createInfrastructure } from '../src/infrastructure';
import { scoreMultiVector } from '../src/scoring/ranking';
import { computeEntityScore, selectStrategy } from '../src/scoring/strategy';
import { entityMatch, mean, ndcgAtK, percentile, recallAtK, reciprocalRank, top1Accuracy } from './metrics';
import { runStrategy, strategyNames, type CandidatePool, type StrategyName, type StrategyOptions } from './strategies';

const labeledQuerySchema = z.object({
  id: z.string(),
  query: z.string(),
  type: z.enum(['generic', 'entity']),
  expectedStrategy: z.enum(['DENSE_ONLY', 'HYBRID']).optional(),
  expectedEntities: z.array(z.string()).optional(),
  relevance: z.record(z.string(), z.number().min(0)),
});
type LabeledQuery = z.infer<typeof labeledQuerySchema>;

interface QueryMeasurement {
  query: LabeledQuery;
  pool: CandidatePool;
  classifierTokens: number;
  timingsMs: {
    classify: number;
    embedDense: number;
    embedDenseAndMultiVector: number;
    searchTopK: number;
    searchCandidates: number;
    loadMultiVectors: number;
    maxSim: number;
    crossEncoder: number;
  };
}

/** Same head size the workflow reranks when lexical retrieval adds nothing. */
const CROSS_ENCODER_POOL = 30;

const { values: args } = parseArgs({
  options: {
    queries: { type: 'string', default: 'eval/fixtures/queries.json' },
    'static-weight': { type: 'string', default: '0.3' },
    'rrf-k': { type: 'string', default: '60' },
    sweep: { type: 'boolean', default: false },
  },
});

const time = async <T>(fn: () => Promise<T>): Promise<[T, number]> => {
  const startedAt = performance.now();
  const result = await fn();
  return [result, performance.now() - startedAt];
};

async function measure(query: LabeledQuery, config: AdaptiveRetrievalConfig, infra: ReturnType<typeof createInfrastructure>): Promise<QueryMeasurement> {
  let entityScore: number | undefined;
  let classifierTokens = 0;
  const [, classify] = await time(async () => {
    try {
      const classification = await classifyQuery(infra.classifier, query.query, { timeoutMs: config.decisionModelTimeoutMs });
      entityScore = computeEntityScore(classification);
      classifierTokens = classification.usage.totalTokens;
    } catch (error) {
      console.warn(`[${query.id}] classification failed: ${(error as Error).message}`);
    }
  });

  const [, embedDense] = await time(() => infra.embedder.embed([query.query], { dense: true, multiVector: false }));
  const [[embedding], embedDenseAndMultiVector] = await time(() =>
    infra.embedder.embed([query.query], { dense: true, multiVector: true }),
  );
  const [, searchTopK] = await time(() => infra.denseRetriever.search(embedding.dense!, config.topK));
  const [hits, searchCandidates] = await time(() => infra.denseRetriever.search(embedding.dense!, config.candidateCount));
  const [documentVectors, loadMultiVectors] = await time(() => infra.multiVectorRepository.load(hits.map(h => h.id)));
  const startedAt = performance.now();
  const { candidates } = scoreMultiVector(embedding.multiVector!, hits, documentVectors);
  const maxSim = performance.now() - startedAt;

  const head = candidates.slice(0, Math.max(config.topK, CROSS_ENCODER_POOL));
  let crossEncoderScores: number[] = [];
  const [, crossEncoder] = await time(async () => {
    try {
      crossEncoderScores = await infra.reranker.score(query.query, head);
    } catch (error) {
      console.warn(`[${query.id}] cross-encoder failed: ${(error as Error).message}`);
    }
  });
  const pooled = candidates.map((c, i) => ({ ...c, rawCrossEncoderScore: crossEncoderScores[i] }));

  return {
    query,
    pool: { candidates: pooled, entityScore },
    classifierTokens,
    timingsMs: { classify, embedDense, embedDenseAndMultiVector, searchTopK, searchCandidates, loadMultiVectors, maxSim, crossEncoder },
  };
}

function evaluate(measurements: QueryMeasurement[], options: StrategyOptions) {
  const k = options.config.topK;
  const rows: Record<string, unknown>[] = [];

  for (const name of strategyNames) {
    for (const type of ['all', 'generic', 'entity'] as const) {
      const subset = measurements.filter(m => type === 'all' || m.query.type === type);
      if (subset.length === 0) continue;

      const perQuery = subset.map(m => {
        const startedAt = performance.now();
        const output = runStrategy(name, m.pool, options);
        const rankMs = performance.now() - startedAt;
        const ids = output.ranked.slice(0, k).map(c => c.id);
        const t = m.timingsMs;
        const latency =
          (output.usesClassifier ? t.classify : 0) +
          (output.usesMultiVector
            ? t.embedDenseAndMultiVector + t.searchCandidates + t.loadMultiVectors + t.maxSim
            : t.embedDense + (name === 'dense-only' || name === 'adaptive-linear' ? t.searchTopK : t.searchCandidates)) +
          (output.usesCrossEncoder ? t.crossEncoder : 0) +
          rankMs;
        return {
          ndcg: ndcgAtK(ids, m.query.relevance, 10),
          mrr: reciprocalRank(ids, m.query.relevance),
          recall: recallAtK(ids, m.query.relevance, k),
          top1: top1Accuracy(ids, m.query.relevance),
          entity: m.query.expectedEntities ? entityMatch(output.ranked[0]?.text, m.query.expectedEntities) : undefined,
          latency,
          classifierTokens: output.usesClassifier ? m.classifierTokens : 0,
          multiVectorCandidates: output.usesMultiVector ? m.pool.candidates.length : 0,
          crossEncoderCandidates: output.usesCrossEncoder ? m.pool.candidates.filter(c => c.rawCrossEncoderScore !== undefined).length : 0,
        };
      });

      const entityScores = perQuery.flatMap(q => (q.entity === undefined ? [] : [q.entity]));
      rows.push({
        strategy: name,
        queries: `${type} (${subset.length})`,
        'nDCG@10': round(mean(perQuery.map(q => q.ndcg))),
        MRR: round(mean(perQuery.map(q => q.mrr))),
        [`Recall@${k}`]: round(mean(perQuery.map(q => q.recall))),
        Top1: round(mean(perQuery.map(q => q.top1))),
        EntityMatch: entityScores.length ? round(mean(entityScores)) : '-',
        'p50 ms': round(percentile(perQuery.map(q => q.latency), 50), 1),
        'p95 ms': round(percentile(perQuery.map(q => q.latency), 95), 1),
        'avg tokens': round(mean(perQuery.map(q => q.classifierTokens)), 1),
        'avg MV scored': round(mean(perQuery.map(q => q.multiVectorCandidates)), 1),
        'avg CE scored': round(mean(perQuery.map(q => q.crossEncoderCandidates)), 1),
      });
    }
  }
  return rows;
}

function routingAccuracy(measurements: QueryMeasurement[], config: AdaptiveRetrievalConfig) {
  const labeled = measurements.filter(m => m.query.expectedStrategy);
  const correct = labeled.filter(
    m => m.pool.entityScore !== undefined && selectStrategy(m.pool.entityScore, config.entityThreshold) === m.query.expectedStrategy,
  );
  return {
    accuracy: round(correct.length / labeled.length),
    misrouted: labeled
      .filter(m => !correct.includes(m))
      .map(m => ({ query: m.query.query, expected: m.query.expectedStrategy, entityScore: m.pool.entityScore })),
  };
}

function sweep(measurements: QueryMeasurement[], base: StrategyOptions) {
  const results = [];
  for (const entityThreshold of [0.4, 0.5, 0.6, 0.7, 0.8]) {
    for (const maxMultiVectorWeight of [0.2, 0.4, 0.6, 0.8]) {
      for (const candidateCount of [20, 50, 100]) {
        for (const normalization of normalizationKindSchema.options) {
          const config = resolveConfig({ entityThreshold, maxMultiVectorWeight, candidateCount, normalization }, base.config);
          const score = (type: 'generic' | 'entity' | 'all') => {
            const subset = measurements.filter(m => type === 'all' || m.query.type === type);
            return round(
              mean(subset.map(m => ndcgAtK(runStrategy('adaptive-linear', m.pool, { ...base, config }).ranked.slice(0, config.topK).map(c => c.id), m.query.relevance, 10))),
            );
          };
          results.push({ entityThreshold, maxMultiVectorWeight, candidateCount, normalization, all: score('all'), generic: score('generic'), entity: score('entity') });
        }
      }
    }
  }
  return results.sort((a, b) => b.all - a.all);
}

function round(value: number, digits = 3): number {
  return Number.isFinite(value) ? Number(value.toFixed(digits)) : value;
}

const queries = z.array(labeledQuerySchema).parse(JSON.parse(await readFile(args.queries, 'utf8')));
const config = resolveConfig({}, defaultAdaptiveRetrievalConfig);
const options: StrategyOptions = {
  config,
  staticMultiVectorWeight: Number(args['static-weight']),
  rrfK: Number(args['rrf-k']),
};
const infra = createInfrastructure(loadEnv());

try {
  const measurements: QueryMeasurement[] = [];
  for (const query of queries) measurements.push(await measure(query, config, infra));

  const report = {
    config,
    staticMultiVectorWeight: options.staticMultiVectorWeight,
    rrfK: options.rrfK,
    routing: routingAccuracy(measurements, config),
    strategies: evaluate(measurements, options),
    sweep: args.sweep ? sweep(measurements, options) : undefined,
  };

  console.log('\nRouting accuracy:', report.routing.accuracy);
  if (report.routing.misrouted.length) console.table(report.routing.misrouted);
  console.table(report.strategies);
  if (report.sweep) console.table(report.sweep.slice(0, 15));

  await mkdir('eval/results', { recursive: true });
  const file = `eval/results/${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
  await writeFile(file, JSON.stringify(report, null, 2));
  console.log(`Report written to ${file}`);
} finally {
  await infra.close();
}

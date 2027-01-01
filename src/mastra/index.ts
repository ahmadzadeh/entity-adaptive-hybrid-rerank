import { Mastra } from '@mastra/core';
import { PinoLogger } from '@mastra/loggers';
import { PostgresStore } from '@mastra/pg';
import { loadEnv } from '../env';
import { createInfrastructure } from '../infrastructure';
import { filterByCompany } from '../retrieval/company-filter';
import { createEntityAdaptiveHybridRerankWorkflow } from '../workflows/entity-adaptive-hybrid-rerank';
import { createUiRoutes } from './ui-routes';

const env = loadEnv();
const infrastructure = createInfrastructure(env);

export const entityAdaptiveHybridRerank = createEntityAdaptiveHybridRerankWorkflow(infrastructure);
export const entityAdaptiveHybridRerankGemma = createEntityAdaptiveHybridRerankWorkflow(
  { ...infrastructure, embedder: infrastructure.gemma.embedder, denseRetriever: infrastructure.gemma.denseRetriever },
  'entity-adaptive-hybrid-rerank-gemma',
);
export const entityAdaptiveHybridRerankQwen = createEntityAdaptiveHybridRerankWorkflow(
  {
    ...infrastructure,
    embedder: infrastructure.qwen.embedder,
    denseRetriever: infrastructure.qwen.denseRetriever,
    candidateFilter: filterByCompany,
  },
  'entity-adaptive-hybrid-rerank-qwen',
);

export const mastra = new Mastra({
  workflows: { entityAdaptiveHybridRerank, entityAdaptiveHybridRerankGemma, entityAdaptiveHybridRerankQwen },
  classifiers: { queryEntityClassifier: infrastructure.classifier },
  storage: new PostgresStore({
    id: 'rag-storage',
    connectionString: env.DATABASE_URL,
    schemaName: env.MASTRA_STORAGE_SCHEMA,
  }),
  logger: new PinoLogger({ name: 'entity-adaptive-hybrid-rerank', level: env.LOG_LEVEL }),
  server: { apiRoutes: createUiRoutes(infrastructure) },
});

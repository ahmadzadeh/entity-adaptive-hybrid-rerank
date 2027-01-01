import { Mastra } from '@mastra/core';
import type { ClassifierModel } from '@mastra/core/classifier';
import { InMemoryStore } from '@mastra/core/storage';
import { createQueryClassifier } from '../../src/classification/classifier';
import type { AdaptiveRetrievalConfigOverrides } from '../../src/config';
import type { TextEmbedder } from '../../src/embeddings/bge-m3-client';
import type { Bm25Retriever, CrossEncoderReranker, LexicalRetriever, MultiVectorRepository } from '../../src/retrieval/types';
import { createEntityAdaptiveHybridRerankWorkflow } from '../../src/workflows/entity-adaptive-hybrid-rerank';
import type { RetrievalResult } from '../../src/workflows/schemas';
import {
  createTableDecisionModel,
  distribution,
  FakeEmbedder,
  InMemoryDenseRetriever,
  InMemoryMultiVectorRepository,
  none,
  type FakeDocument,
  type QueryProbabilities,
} from './fakes';

// Labels from contact_types. Axes: e0 = account/sales-manager semantics, e1 = Bosch, e2 = ZF, e3 = unrelated.
export const documents: FakeDocument[] = [
  { id: 'bosch', text: 'Account Manager for Bosch', dense: [1, 0.3, 0, 0], multiVector: [[1, 0, 0, 0], [0, 1, 0, 0]] },
  { id: 'zf', text: 'Account Manager for ZF', dense: [1, 0, 0.25, 0], multiVector: [[1, 0, 0, 0], [0, 0, 1, 0]] },
  { id: 'quality', text: 'Director Quality', dense: [0.1, 0, 0, 1], multiVector: [[0, 0, 0, 1]] },
];

// Dense similarity alone slightly prefers ZF for this query.
export const queryEmbeddings = {
  'Vertriebsleiter Bosch': { dense: [1, 0.05, 0.1, 0], multiVector: [[1, 0, 0, 0], [0, 1, 0, 0]] },
};

const named = (probability: number) => distribution('named_entity', probability, ['generic_reference', 'not_present']);
const generic = (probability: number) => distribution('generic_reference', probability, ['named_entity', 'not_present']);

export const classificationTable: Record<string, QueryProbabilities> = {
  'Sales Manager': none,
  Vertriebsleiter: none,
  'Sales Manager certification': { ...none, certification: generic(0.85) },
  'Sales Manager Bosch': { ...none, company: named(0.95) },
  'Vertriebsleiter ZF': { ...none, company: named(0.9) },
  'Vertriebsleiter Bosch': { ...none, company: named(0.9) },
  'Supplier ISO 9001': { ...none, company: generic(0.8), certification: named(0.95) },
  'CNC machining supplier': {
    ...none,
    company: generic(0.8),
    special_term: distribution('specific_term', 0.9, ['generic_reference', 'not_present']),
  },
  Bosch: { ...none, company: named(0.95), query_scope: distribution('entity_only', 0.9, ['with_context', 'no_entity']) },
  Siemens: { ...none, company: named(0.95), query_scope: distribution('entity_only', 0.9, ['with_context', 'no_entity']) },
};

export interface HarnessOptions {
  decisionModel?: ClassifierModel;
  embedder?: TextEmbedder;
  multiVectorRepository?: MultiVectorRepository;
  lexicalRetriever?: LexicalRetriever;
  bm25Retriever?: Bm25Retriever;
  reranker?: CrossEncoderReranker;
}

export function createHarness(options: HarnessOptions = {}) {
  const denseRetriever = new InMemoryDenseRetriever(documents);
  const multiVectorRepository = options.multiVectorRepository ?? new InMemoryMultiVectorRepository(documents);
  const embedder = options.embedder ?? new FakeEmbedder(queryEmbeddings);
  const workflow = createEntityAdaptiveHybridRerankWorkflow({
    classifier: createQueryClassifier(options.decisionModel ?? createTableDecisionModel(classificationTable)),
    embedder,
    denseRetriever,
    multiVectorRepository,
    lexicalRetriever: options.lexicalRetriever,
    bm25Retriever: options.bm25Retriever,
    reranker: options.reranker,
  });
  const mastra = new Mastra({
    workflows: { entityAdaptiveHybridRerank: workflow },
    storage: new InMemoryStore(),
    logger: false,
  });

  async function retrieve(query: string, config?: AdaptiveRetrievalConfigOverrides): Promise<RetrievalResult> {
    const run = await mastra.getWorkflow('entityAdaptiveHybridRerank').createRun();
    const result = await run.start({ inputData: { query, config } });
    if (result.status !== 'success') {
      throw new Error(`Workflow ${result.status}: ${JSON.stringify((result as { error?: unknown }).error)}`);
    }
    return result.result as RetrievalResult;
  }

  return { retrieve, denseRetriever, multiVectorRepository, embedder };
}

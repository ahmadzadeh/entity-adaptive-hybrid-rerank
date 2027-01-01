import { Experimental_DecisionMockModelV4 } from 'ai/test';
import type { TextEmbedder, TextEmbedding } from '../../src/embeddings/bge-m3-client';
import type {
  CrossEncoderReranker,
  DenseHit,
  DenseRetriever,
  LexicalHit,
  LexicalRetriever,
  MultiVectorRepository,
} from '../../src/retrieval/types';
import { dotProduct, l2Normalize } from '../../src/scoring/vector-math';

type Distribution = Record<string, number>;

export interface QueryProbabilities {
  company: Distribution;
  certification: Distribution;
  special_term: Distribution;
  query_scope?: Distribution;
}

const choiceOf = (distribution: Distribution) =>
  Object.entries(distribution).sort(([, a], [, b]) => b - a)[0][0];

export function distribution(selected: string, probability: number, others: string[]): Distribution {
  const rest = (1 - probability) / others.length;
  return Object.fromEntries([[selected, probability], ...others.map(o => [o, rest])]);
}

export const none = {
  company: distribution('not_present', 0.9, ['named_entity', 'generic_reference']),
  certification: distribution('not_present', 0.9, ['named_entity', 'generic_reference']),
  special_term: distribution('not_present', 0.9, ['specific_term', 'generic_reference']),
} satisfies QueryProbabilities;

const withContext = distribution('with_context', 0.9, ['entity_only', 'no_entity']);

function stateText(state: readonly unknown[]): string {
  return state
    .map(part => (part as { type: string; text?: string }).text ?? '')
    .join('')
    .trim();
}

/** Decision model that answers from a per-query probability table. */
export function createTableDecisionModel(table: Record<string, QueryProbabilities>) {
  return new Experimental_DecisionMockModelV4({
    modelId: 'mock-decision',
    supportedQuestionTypes: ['choice'],
    doDecide: async ({ state }) => {
      const probabilities = { query_scope: withContext, ...(table[stateText(state)] ?? none) };
      return {
        answers: Object.fromEntries(
          Object.entries(probabilities).map(([id, dist]) => [
            id,
            { type: 'choice' as const, choice: choiceOf(dist), probabilities: dist },
          ]),
        ),
        usage: { inputTokens: 10, outputTokens: 3 },
        warnings: [],
      };
    },
  });
}

export function createHangingDecisionModel() {
  return new Experimental_DecisionMockModelV4({
    supportedQuestionTypes: ['choice'],
    doDecide: ({ abortSignal }) =>
      new Promise((_, reject) => abortSignal?.addEventListener('abort', () => reject(abortSignal.reason))),
  });
}

export function createFailingDecisionModel(message = 'gateway unavailable') {
  return new Experimental_DecisionMockModelV4({
    supportedQuestionTypes: ['choice'],
    doDecide: async () => {
      throw new Error(message);
    },
  });
}

export interface FakeDocument {
  id: string;
  text: string;
  dense: number[];
  multiVector?: number[][];
}

export class InMemoryDenseRetriever implements DenseRetriever {
  readonly searches: { topK: number }[] = [];
  constructor(private readonly documents: FakeDocument[]) {}

  async search(queryVector: number[], topK: number): Promise<DenseHit[]> {
    this.searches.push({ topK });
    return this.score(queryVector, this.documents).slice(0, topK);
  }

  async scoreByIds(queryVector: number[], ids: string[]): Promise<DenseHit[]> {
    return this.score(queryVector, this.documents.filter(d => ids.includes(d.id)));
  }

  private score(queryVector: number[], documents: FakeDocument[]): DenseHit[] {
    return documents
      .map(d => ({ id: d.id, text: d.text, rawDenseScore: dotProduct(queryVector, l2Normalize(d.dense)) }))
      .sort((a, b) => b.rawDenseScore - a.rawDenseScore);
  }
}

export class InMemoryMultiVectorRepository implements MultiVectorRepository {
  loads = 0;
  constructor(private readonly documents: FakeDocument[]) {}

  async load(ids: string[]): Promise<Map<string, number[][]>> {
    this.loads++;
    return new Map(
      this.documents
        .filter(d => ids.includes(d.id) && d.multiVector)
        .map(d => [d.id, d.multiVector!.map(v => l2Normalize(v))]),
    );
  }
}

export class InMemoryLexicalRetriever implements LexicalRetriever {
  constructor(private readonly documents: FakeDocument[]) {}

  async search(query: string, limit: number): Promise<LexicalHit[]> {
    const tokens = query.toLowerCase().split(/\s+/);
    return this.documents
      .map(d => ({ id: d.id, text: d.text, lexicalScore: tokens.filter(t => d.text.toLowerCase().includes(t)).length }))
      .filter(hit => hit.lexicalScore > 0)
      .sort((a, b) => b.lexicalScore - a.lexicalScore)
      .slice(0, limit);
  }
}

/** Cross-encoder stand-in: the share of query tokens that appear in the document text. */
export class FakeReranker implements CrossEncoderReranker {
  readonly calls: { query: string; texts: string[] }[] = [];

  async score(query: string, hits: readonly { text: string }[]): Promise<number[]> {
    this.calls.push({ query, texts: hits.map(h => h.text) });
    const tokens = query.toLowerCase().split(/\s+/);
    return hits.map(h => tokens.filter(t => h.text.toLowerCase().includes(t)).length / tokens.length);
  }
}

export class FakeEmbedder implements TextEmbedder {
  readonly calls: { texts: string[]; dense: boolean; multiVector: boolean }[] = [];
  constructor(
    private readonly queries: Record<string, { dense: number[]; multiVector: number[][] }>,
    private readonly fallback = { dense: [1, 0, 0, 0], multiVector: [[1, 0, 0, 0]] },
  ) {}

  async embed(texts: string[], options: { dense: boolean; multiVector: boolean }): Promise<TextEmbedding[]> {
    this.calls.push({ texts, dense: options.dense, multiVector: options.multiVector });
    return texts.map(text => {
      const query = this.queries[text] ?? this.fallback;
      return {
        dense: options.dense ? l2Normalize(query.dense) : undefined,
        multiVector: options.multiVector ? query.multiVector.map(v => l2Normalize(v)) : undefined,
      };
    });
  }
}

import { describe, expect, it } from 'vitest';
import { bm25Scores, rankBm25 } from '../../src/retrieval/bm25-retriever';
import { searchResultSchema } from '../../src/workflows/schemas';
import { FakeEmbedder, FakeReranker, InMemoryLexicalRetriever, InMemoryMultiVectorRepository } from '../helpers/fakes';
import { createHarness, documents } from '../helpers/harness';

const bm25Retriever = {
  search: async (query: string, limit: number) => rankBm25(query, documents, limit),
  scoreAll: async (query: string) => bm25Scores(query, documents),
};

describe('name-only queries', () => {
  it('rank by BM25 on names without embeddings or reranking', async () => {
    const reranker = new FakeReranker();
    const harness = createHarness({ bm25Retriever, reranker });
    const result = await harness.retrieve('Bosch', { rerankerMode: 'cross-encoder' });

    expect(result.strategy).toBe('LEXICAL_ONLY');
    expect(result.weights).toMatchObject({ dense: 0, lexical: 1 });
    expect(result.results.map(r => r.id)).toEqual(['bosch']);
    expect(result.results[0]).toMatchObject({ finalScore: 1 });
    expect(result.results[0].rawLexicalScore).toBeGreaterThan(0);
    expect(result.results[0].rawDenseScore).toBeUndefined();
    expect((harness.embedder as FakeEmbedder).calls).toEqual([]);
    expect(reranker.calls).toEqual([]);
    expect(result.diagnostics).toMatchObject({ entityOnlyScore: 0.9, fallbackReasons: [] });
  });

  it('fall back to dense similarity when no name matches', async () => {
    const result = await createHarness({ bm25Retriever }).retrieve('Siemens');
    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.diagnostics?.fallbackReasons).toEqual([expect.stringMatching(/^bm25-no-match/)]);
    expect(result.results.length).toBeGreaterThan(0);
  });

  it('use the embedding path when no BM25 retriever is configured', async () => {
    const result = await createHarness().retrieve('Bosch');
    expect(result.strategy).toBe('HYBRID');
  });
});

describe('lexical reranker mode', () => {
  it('fuses dense similarity with BM25 on names for named-entity queries', async () => {
    const reranker = new FakeReranker();
    const harness = createHarness({ bm25Retriever, reranker });
    const result = await harness.retrieve('Vertriebsleiter Bosch', { rerankerMode: 'lexical' });

    expect(result.strategy).toBe('HYBRID');
    expect(result.weights.lexical).toBeCloseTo(0.675);
    expect(result.results.map(r => r.id).slice(0, 2)).toEqual(['bosch', 'zf']);
    expect(result.results[0]).toMatchObject({ normalizedLexicalScore: 1 });
    expect(result.results[1]).toMatchObject({ rawLexicalScore: 0, normalizedLexicalScore: 0 });
    expect(result.results[0].finalScore).toBeCloseTo(
      result.weights.dense * result.results[0].normalizedDenseScore! + result.weights.lexical!,
    );
    expect(reranker.calls).toEqual([]);
    expect(result.diagnostics).toMatchObject({ retrievalStats: { lexicalMatched: 1 } });
  });

  it('falls back to dense-only without a BM25 retriever', async () => {
    const result = await createHarness().retrieve('Vertriebsleiter Bosch', { rerankerMode: 'lexical' });
    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.diagnostics?.fallbackReasons).toEqual([expect.stringMatching(/^lexical-scoring-failed/)]);
  });
});

describe('entity-adaptive-hybrid-rerank workflow', () => {
  it.each([
    ['Sales Manager', 'DENSE_ONLY'],
    ['Vertriebsleiter', 'DENSE_ONLY'],
    ['Sales Manager certification', 'DENSE_ONLY'],
    ['Sales Manager Bosch', 'HYBRID'],
    ['Vertriebsleiter ZF', 'HYBRID'],
    ['Supplier ISO 9001', 'HYBRID'],
    // Domain-specific terms stay on dense similarity.
    ['CNC machining supplier', 'DENSE_ONLY'],
  ] as const)('routes "%s" to %s', async (query, expected) => {
    const harness = createHarness();
    const result = await harness.retrieve(query);
    const embedder = harness.embedder as FakeEmbedder;
    const repository = harness.multiVectorRepository as InMemoryMultiVectorRepository;

    expect(result.strategy).toBe(expected);
    expect(result.rerankerMode).toBe('multi-vector');
    expect(result.diagnostics?.fallbackReasons).toEqual([]);
    expect(result.results.length).toBeGreaterThan(0);
    for (const item of result.results) expect(searchResultSchema.safeParse(item).success).toBe(true);

    if (expected === 'HYBRID') {
      expect(result.weights.multiVector).toBeGreaterThan(0);
      expect(result.weights.dense + result.weights.multiVector).toBeCloseTo(1);
      expect(embedder.calls).toEqual([{ texts: [query], dense: true, multiVector: true }]);
      expect(harness.denseRetriever.searches[0].topK).toBe(100);
      expect(result.results[0].rawMultiVectorScore).toBeDefined();
    } else {
      expect(result.weights).toEqual({ dense: 1, multiVector: 0 });
      expect(embedder.calls).toEqual([{ texts: [query], dense: true, multiVector: false }]);
      expect(harness.denseRetriever.searches[0].topK).toBe(10);
      expect(repository.loads).toBe(0);
      expect(result.results[0].rawMultiVectorScore).toBeUndefined();
    }
  });

  it('reports the domain-term score without reranking', async () => {
    const result = await createHarness().retrieve('CNC machining supplier');
    expect(result.domainTermScore).toBeCloseTo(0.9);
    expect(result.strategy).toBe('DENSE_ONLY');
  });

  it('ranks "Account Manager for Bosch" above "Account Manager for ZF" for "Vertriebsleiter Bosch"', async () => {
    const { retrieve } = createHarness();

    const denseOnly = await retrieve('Vertriebsleiter Bosch', { entityThreshold: 1 });
    const adaptive = await retrieve('Vertriebsleiter Bosch');

    expect(adaptive.strategy).toBe('HYBRID');
    expect(adaptive.entityScore).toBeCloseTo(0.9);
    expect(adaptive.weights.multiVector).toBeCloseTo(0.675);
    expect(adaptive.results.map(r => r.id).slice(0, 2)).toEqual(['bosch', 'zf']);
    expect(denseOnly.strategy).toBe('DENSE_ONLY');
    expect(denseOnly.results.map(r => r.id).slice(0, 2)).toEqual(['zf', 'bosch']);

    const bosch = adaptive.results[0];
    expect(bosch.normalizedDenseScore).toBeCloseTo((bosch.rawDenseScore! + 1) / 2);
    expect(bosch.finalScore).toBeCloseTo(
      adaptive.weights.dense * bosch.normalizedDenseScore! + adaptive.weights.multiVector * bosch.normalizedMultiVectorScore!,
    );
  });

  it('reranks named-entity queries with the cross-encoder without computing multi-vectors', async () => {
    const reranker = new FakeReranker();
    const harness = createHarness({ reranker });
    const result = await harness.retrieve('Vertriebsleiter Bosch', { rerankerMode: 'cross-encoder' });
    const embedder = harness.embedder as FakeEmbedder;
    const repository = harness.multiVectorRepository as InMemoryMultiVectorRepository;

    expect(result.strategy).toBe('HYBRID');
    expect(result.rerankerMode).toBe('cross-encoder');
    expect(result.weights).toMatchObject({ multiVector: 0 });
    expect(result.weights.crossEncoder).toBeCloseTo(0.675);
    // The default cutoff (0.05 x top score) drops ZF, whose cross-encoder score is 0.
    expect(result.results.map(r => r.id)).toEqual(['bosch']);
    expect(result.results[0]).toMatchObject({ rawCrossEncoderScore: 0.5, normalizedCrossEncoderScore: 1 });
    expect(embedder.calls).toEqual([{ texts: ['Vertriebsleiter Bosch'], dense: true, multiVector: false }]);
    expect(repository.loads).toBe(0);
    expect(reranker.calls).toHaveLength(1);
    expect(result.diagnostics).toMatchObject({ retrievalStats: { crossEncoderScored: 3 } });

    const uncut = await harness.retrieve('Vertriebsleiter Bosch', { rerankerMode: 'cross-encoder', rerankMinRelativeScore: 0 });
    expect(uncut.results.map(r => r.id).slice(0, 2)).toEqual(['bosch', 'zf']);
  });

  it('does not call the cross-encoder for dense-only queries', async () => {
    const reranker = new FakeReranker();
    const result = await createHarness({ reranker }).retrieve('CNC machining supplier', { rerankerMode: 'cross-encoder' });
    expect(result.strategy).toBe('DENSE_ONLY');
    expect(reranker.calls).toHaveLength(0);
  });

  it('applies the relative cross-encoder cutoff', async () => {
    const result = await createHarness({ reranker: new FakeReranker() })
      .retrieve('Vertriebsleiter Bosch', { rerankerMode: 'cross-encoder', rerankMinRelativeScore: 0.5 });
    expect(result.results.map(r => r.id)).toEqual(['bosch']);
  });

  it('honors topK and records diagnostics', async () => {
    const result = await createHarness().retrieve('Sales Manager Bosch', { topK: 2, candidateCount: 3 });
    expect(result.results).toHaveLength(2);
    expect(result.diagnostics).toMatchObject({
      requestedStrategy: 'HYBRID',
      effectiveStrategy: 'HYBRID',
      rerankerMode: 'multi-vector',
      retrievalStats: { denseHits: 3, multiVectorScored: 3, rankedCandidates: 3 },
    });
    expect(Object.keys(result.diagnostics!.timingsMs as object)).toEqual(
      expect.arrayContaining(['classify-query', 'dense-retrieval', 'multi-vector-scoring', 'linear-score-fusion', 'total']),
    );
  });

  it('recovers candidates missed by dense retrieval through lexical retrieval', async () => {
    const harness = createHarness({ lexicalRetriever: new InMemoryLexicalRetriever(documents) });
    const config = { candidateCount: 1, topK: 1 };

    const withoutLexical = await harness.retrieve('Vertriebsleiter Bosch', { ...config, lexicalRetrievalEnabled: false });
    const withLexical = await harness.retrieve('Vertriebsleiter Bosch', { ...config, lexicalRetrievalEnabled: true });

    expect(withoutLexical.results.map(r => r.id)).toEqual(['zf']);
    expect(withLexical.results.map(r => r.id)).toEqual(['bosch']);
    expect(withLexical.diagnostics?.retrievalStats).toMatchObject({ lexicalOnly: 1 });
  });

  it('reranks lexical-only candidates with the cross-encoder', async () => {
    const harness = createHarness({ lexicalRetriever: new InMemoryLexicalRetriever(documents), reranker: new FakeReranker() });
    const result = await harness.retrieve('Vertriebsleiter Bosch', { candidateCount: 1, topK: 1, rerankerMode: 'cross-encoder' });
    expect(result.results.map(r => r.id)).toEqual(['bosch']);
  });

  it('ignores lexical retrieval for dense-only queries', async () => {
    const harness = createHarness({ lexicalRetriever: new InMemoryLexicalRetriever(documents) });
    const result = await harness.retrieve('Sales Manager', { lexicalRetrievalEnabled: true });
    expect(result.diagnostics?.retrievalStats).toMatchObject({ lexicalHits: 0 });
  });
});

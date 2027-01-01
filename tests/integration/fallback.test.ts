import { describe, expect, it } from 'vitest';
import type { TextEmbedder } from '../../src/embeddings/bge-m3-client';
import type { MultiVectorRepository } from '../../src/retrieval/types';
import { createFailingDecisionModel, createHangingDecisionModel, FakeEmbedder } from '../helpers/fakes';
import { createHarness, queryEmbeddings } from '../helpers/harness';

const QUERY = 'Vertriebsleiter Bosch';
const DENSE_ORDER = ['zf', 'bosch', 'quality'];

function repository(load: MultiVectorRepository['load']): MultiVectorRepository {
  return { load };
}

describe('fallbacks', () => {
  it('falls back to dense-only when the decision model times out', async () => {
    const { retrieve } = createHarness({ decisionModel: createHangingDecisionModel() });
    const result = await retrieve(QUERY, { decisionModelTimeoutMs: 30 });

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.entityScore).toBeUndefined();
    expect(result.weights).toEqual({ dense: 1, multiVector: 0 });
    expect(result.diagnostics?.fallbackReason).toMatch(/^classification-timeout/);
    expect(result.results.map(r => r.id)).toEqual(DENSE_ORDER);
  });

  it('falls back to dense-only when the decision model fails', async () => {
    const { retrieve } = createHarness({ decisionModel: createFailingDecisionModel() });
    const result = await retrieve(QUERY);

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.diagnostics?.fallbackReason).toMatch(/^classification-failed: .*gateway unavailable/);
    expect(result.diagnostics?.classification).toBeNull();
  });

  it('falls back to dense-only when loading multi-vectors fails', async () => {
    const { retrieve } = createHarness({
      multiVectorRepository: repository(async () => {
        throw new Error('connection reset');
      }),
    });
    const result = await retrieve(QUERY);

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.weights).toEqual({ dense: 1, multiVector: 0 });
    expect(result.diagnostics).toMatchObject({ requestedStrategy: 'HYBRID', effectiveStrategy: 'DENSE_ONLY' });
    expect(result.diagnostics?.fallbackReason).toMatch(/^multi-vector-scoring-failed: .*connection reset/);
    expect(result.results.map(r => r.id)).toEqual(DENSE_ORDER);
    expect(result.results[0].rawMultiVectorScore).toBeUndefined();
  });

  it('falls back to dense-only when document multi-vector dimensions do not match', async () => {
    const { retrieve } = createHarness({
      multiVectorRepository: repository(async ids => new Map(ids.map(id => [id, [[1, 0, 0]]]))),
    });
    const result = await retrieve(QUERY);

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.diagnostics?.fallbackReason).toMatch(/invalid=3/);
  });

  it('falls back to dense-only when multi-vectors contain invalid numbers', async () => {
    const { retrieve } = createHarness({
      multiVectorRepository: repository(async ids => new Map(ids.map(id => [id, [[Number.NaN, 0, 0, 0]]]))),
    });
    const result = await retrieve(QUERY);

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.results.every(r => Number.isFinite(r.finalScore))).toBe(true);
  });

  it('falls back to dense-only when no candidate has stored multi-vectors', async () => {
    const { retrieve } = createHarness({ multiVectorRepository: repository(async () => new Map()) });
    const result = await retrieve(QUERY);

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.diagnostics?.fallbackReason).toMatch(/missing=3/);
  });

  it('falls back to dense-only when the cross-encoder fails', async () => {
    const { retrieve } = createHarness({
      reranker: {
        score: async () => {
          throw new Error('reranker offline');
        },
      },
    });
    const result = await retrieve(QUERY, { rerankerMode: 'cross-encoder' });

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.weights).toEqual({ dense: 1, multiVector: 0 });
    expect(result.diagnostics).toMatchObject({ requestedStrategy: 'HYBRID', effectiveStrategy: 'DENSE_ONLY' });
    expect(result.diagnostics?.fallbackReason).toMatch(/^cross-encoder-reranking-failed: .*reranker offline/);
    expect(result.results.map(r => r.id)).toEqual(DENSE_ORDER);
  });

  it('falls back to dense-only when no cross-encoder is configured', async () => {
    const result = await createHarness().retrieve(QUERY, { rerankerMode: 'cross-encoder' });
    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.diagnostics?.fallbackReason).toMatch(/no cross-encoder reranker is configured/);
  });

  it('falls back to dense-only when the query multi-vector embedding fails', async () => {
    const fake = new FakeEmbedder(queryEmbeddings);
    const embedder: TextEmbedder = {
      embed: async (texts, options) => {
        if (options.multiVector) throw new Error('colbert head unavailable');
        return fake.embed(texts, options);
      },
    };
    const { retrieve, denseRetriever } = createHarness({ embedder });
    const result = await retrieve(QUERY);

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.diagnostics?.fallbackReason).toMatch(/^query-multivector-embedding-failed/);
    expect(denseRetriever.searches[0].topK).toBe(10);
    expect(result.results.map(r => r.id)).toEqual(DENSE_ORDER);
  });
});

import { describe, expect, it, vi } from 'vitest';
import { BgeRerankerClient, RERANKER_MODEL } from '../../src/retrieval/bge-reranker-client';

const hits = [
  { id: '1', text: 'ZFLifetec_Logistics', rawDenseScore: 0.9 },
  { id: '2', text: 'ZFLifetec_Account_Manager', rawDenseScore: 0.8 },
  { id: '3', text: 'ZFLifetec_RnD', rawDenseScore: 0.7 },
];

describe('BgeRerankerClient', () => {
  it('ranks by cross-encoder score, preserving Ada scores and candidate ranks', async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json({ model: RERANKER_MODEL, scores: [0.2, 0.8, 0.2] }));
    const client = new BgeRerankerClient({ baseUrl: 'http://localhost:8001', timeoutMs: 1000, fetch: fetchMock });
    const result = await client.rerank('Kundenbetreuer_ZF Lifetec', hits, 2);
    expect(result.map(hit => hit.id)).toEqual(['2', '1']);
    expect(result[0]).toMatchObject({ score: 0.8, adaScore: 0.8, adaRank: 2 });
    expect(hits.map(hit => hit.id)).toEqual(['1', '2', '3']);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toBe('http://localhost:8001/rerank');
    expect(JSON.parse(init!.body as string)).toEqual({
      query: 'Kundenbetreuer ZF Lifetec',
      texts: ['ZF Lifetec Logistics', 'ZF Lifetec Account Manager', 'ZF Lifetec RnD'],
    });
    expect(await client.rerank('query', [], 10)).toEqual([]);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('returns raw scores in input order and splits compound company names in the query', async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json({ model: RERANKER_MODEL, scores: [0.2, 0.8, 0.1] }));
    const client = new BgeRerankerClient({ baseUrl: 'http://localhost:8001', timeoutMs: 1000, fetch: fetchMock });
    expect(await client.score('Kundenbetreuer ZFLifetech', hits)).toEqual([0.2, 0.8, 0.1]);
    expect(JSON.parse(fetchMock.mock.calls[0][1]!.body as string).query).toBe('Kundenbetreuer ZF Lifetech');
    expect(await client.score('query', [])).toEqual([]);
  });

  it('filters relative to the top score and always keeps the top result', async () => {
    const client = new BgeRerankerClient({ baseUrl: 'http://localhost:8001', timeoutMs: 1000,
      fetch: async () => Response.json({ model: RERANKER_MODEL, scores: [0.1, 0.8, 0.4] }) });
    const result = await client.rerank('query', hits, 10, 0.5);
    expect(result.map(hit => hit.id)).toEqual(['2', '3']);
    expect(result.map(hit => hit.adaRank)).toEqual([2, 3]);
    expect((await client.rerank('query', hits, 10, 1)).map(hit => hit.id)).toEqual(['2']);
    expect(await client.rerank('query', hits, 10, 0)).toHaveLength(3);
    expect(await client.rerank('query', hits, 1, 0.5)).toHaveLength(1);
  });

  it('keeps the top result even when every absolute score is low', async () => {
    const client = new BgeRerankerClient({ baseUrl: 'http://localhost:8001', timeoutMs: 1000,
      fetch: async () => Response.json({ model: RERANKER_MODEL, scores: [0.002, 0.018, 0.009] }) });
    expect((await client.rerank('query', hits, 10, 0.9)).map(hit => hit.id)).toEqual(['2']);
  });

  it.each([
    { model: RERANKER_MODEL, scores: [0.1] },
    { model: 'wrong-model', scores: [0.1, 0.2, 0.3] },
    { model: RERANKER_MODEL, scores: [0.1, null, 0.3] },
    { model: RERANKER_MODEL, scores: [0.1, 1.2, 0.3] },
  ])('rejects invalid responses: %j', async body => {
    const client = new BgeRerankerClient({ baseUrl: 'http://localhost:8001', timeoutMs: 1000,
      fetch: async () => Response.json(body) });
    await expect(client.rerank('query', hits, 10)).rejects.toThrow();
  });

  it('surfaces service failures instead of silently returning dense results', async () => {
    const client = new BgeRerankerClient({ baseUrl: 'http://localhost:8001', timeoutMs: 1000,
      fetch: async () => new Response(null, { status: 503 }) });
    await expect(client.rerank('query', hits, 10)).rejects.toThrow('HTTP 503');
  });
});
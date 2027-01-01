import { describe, expect, it, vi } from 'vitest';
import { QwenRerankerClient, selectReranked } from '../../src/retrieval/qwen-reranker-client';
import type { DenseHit } from '../../src/retrieval/types';

const hit = (id: string, text: string, rawDenseScore = 0.5): DenseHit => ({ id, text, rawDenseScore });

describe('QwenRerankerClient', () => {
  it('sends the instruction and company-neutral texts, and returns scores in input order', async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json({ model: 'Qwen/Qwen3-Reranker-0.6B', scores: [0.9, 0.1] }));
    const client = new QwenRerankerClient({
      baseUrl: 'http://localhost:8003', timeoutMs: 1000, instruction: 'Judge', companyNeutral: true, fetch: fetchMock,
    });
    const scores = await client.score('Rechnungskontakt Bosch', [
      hit('52', 'Invoice Responsible for Bosch'),
      hit('69', 'ZFLifetec_Logistics'),
    ]);
    expect(scores).toEqual([0.9, 0.1]);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toBe('http://localhost:8003/rerank');
    expect(JSON.parse(String(init?.body))).toEqual({
      query: 'Rechnungskontakt',
      texts: ['Invoice Responsible', 'Logistics'],
      instruction: 'Judge',
    });
  });

  it('adds the business process to contact types, not to the query', async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json({ model: 'm', scores: [0.6] }));
    const client = new QwenRerankerClient({
      baseUrl: 'http://localhost:8003', timeoutMs: 1000, instruction: 'Judge', companyNeutral: true, processContext: true, fetch: fetchMock,
    });
    await client.score('Rechnungskontakt Bosch', [hit('17', 'Additional Purchase Order Responsible for Bosch')]);
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body))).toMatchObject({
      query: 'Rechnungskontakt',
      texts: ['Additional Purchase Order Responsible (procure-to-pay: purchase orders, invoices, payments)'],
    });
  });

  it('keeps company names when not company-neutral', async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json({ model: 'm', scores: [0.5] }));
    const client = new QwenRerankerClient({ baseUrl: 'http://localhost:8003', timeoutMs: 1000, instruction: 'Judge', fetch: fetchMock });
    await client.score('Rechnungskontakt Bosch', [hit('52', 'Invoice Responsible for Bosch')]);
    expect(JSON.parse(String(fetchMock.mock.calls[0][1]?.body)).texts).toEqual(['Invoice Responsible for Bosch']);
  });

  it('rejects a response with the wrong number of scores', async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json({ model: 'm', scores: [0.5] }));
    const client = new QwenRerankerClient({ baseUrl: 'http://localhost:8003', timeoutMs: 1000, instruction: 'Judge', fetch: fetchMock });
    await expect(client.score('q', [hit('1', 'a'), hit('2', 'b')])).rejects.toThrow('incorrect score count');
  });
});

describe('selectReranked', () => {
  const hits = [
    hit('29', 'Contact Person for Logistics Quality (LOQ) for Bosch'),
    hit('44', 'Director Finance'),
    hit('52', 'Invoice Responsible for Bosch'),
    hit('2', 'Account Manager for Bosch'),
  ];
  const scores = [0.05, 0.89, 0.99, 0.62];

  it('removes candidates below the absolute minimum score, even if the list empties', () => {
    const { results, removed } = selectReranked('Rechnungskontakt Bosch', hits, scores, 10, 0.5, 'score');
    expect(results.map(r => r.id)).toEqual(['52', '44', '2']);
    expect(removed.map(r => r.id)).toEqual(['29']);
    expect(selectReranked('Rechnungskontakt Bosch', hits, scores, 10, 0.995, 'score').results).toEqual([]);
  });

  it('lists the queried company before generic contacts when ordering company-first', () => {
    const { results } = selectReranked('Rechnungskontakt Bosch', hits, scores, 10, 0.5, 'company-first');
    expect(results.map(r => r.id)).toEqual(['52', '2', '44']);
    expect(results[0]).toMatchObject({ score: 0.99, denseRank: 3 });
  });

  it('orders by score alone when the query names no company', () => {
    const { results } = selectReranked('Rechnungskontakt', hits, scores, 2, 0, 'company-first');
    expect(results.map(r => r.id)).toEqual(['52', '44']);
  });
});

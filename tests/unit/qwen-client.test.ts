import { describe, expect, it, vi } from 'vitest';
import { QwenEmbeddingClient } from '../../src/embeddings/qwen-client';
import { formatQwenQuery, QWEN_DEFAULT_QUERY_INSTRUCTION } from '../../src/embeddings/qwen-query-format';

const options = { dense: true, multiVector: false };

describe('formatQwenQuery', () => {
  it('uses the Qwen3-Embedding "Instruct: ... Query: ..." format', () => {
    expect(formatQwenQuery('Rechnungskontakt Bosch', 'Find invoice contacts')).toBe(
      'Instruct: Find invoice contacts\nQuery: Rechnungskontakt Bosch',
    );
  });

  it('defaults to a business-function instruction without few-shot examples or specific business terms', () => {
    expect(QWEN_DEFAULT_QUERY_INSTRUCTION).toContain('business function');
    expect(QWEN_DEFAULT_QUERY_INSTRUCTION).toContain('business process');
    expect(QWEN_DEFAULT_QUERY_INSTRUCTION).not.toMatch(/Examples?:|Relevant:/);
    expect(QWEN_DEFAULT_QUERY_INSTRUCTION).not.toMatch(/invoice|purchase order/i);
  });
});

describe('QwenEmbeddingClient', () => {
  it('wraps queries with the instruction and returns normalized dense vectors', async () => {
    const fetchMock = vi.fn<typeof fetch>(async () => Response.json({ dense_vecs: [[3, 4]] }));
    const client = new QwenEmbeddingClient({
      baseUrl: 'http://localhost:8002', timeoutMs: 1000, expectedDimension: 2, instruction: 'I', fetch: fetchMock,
    });
    const [embedding] = await client.embed(['Bosch'], options);
    expect(embedding.dense).toEqual([0.6, 0.8]);
    expect(embedding.multiVector).toBeUndefined();
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toBe('http://localhost:8002/embed');
    expect(JSON.parse(init!.body as string)).toEqual({ texts: ['Instruct: I\nQuery: Bosch'] });
  });

  it('rejects wrong dimensions and HTTP errors', async () => {
    const wrongDimension = new QwenEmbeddingClient({
      baseUrl: 'http://x', timeoutMs: 1000, expectedDimension: 3, instruction: 'I',
      fetch: async () => Response.json({ dense_vecs: [[1, 2]] }),
    });
    await expect(wrongDimension.embed(['a'], options)).rejects.toThrow('Expected embedding dimension 3, received 2');

    const unavailable = new QwenEmbeddingClient({
      baseUrl: 'http://x', timeoutMs: 1000, expectedDimension: 2, instruction: 'I',
      fetch: async () => new Response('down', { status: 503 }),
    });
    await expect(unavailable.embed(['a'], options)).rejects.toThrow('HTTP 503');
  });

  it('refuses multi-vector requests', async () => {
    const client = new QwenEmbeddingClient({ baseUrl: 'http://x', timeoutMs: 1000, expectedDimension: 2, instruction: 'I' });
    await expect(client.embed(['a'], { dense: true, multiVector: true })).rejects.toThrow('do not produce multi-vectors');
  });
});

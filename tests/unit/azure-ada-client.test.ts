import { describe, expect, it, vi } from 'vitest';
import { ADA_DIMENSIONS, AdaDenseEmbedder, AzureAdaClient } from '../../src/embeddings/azure-ada-client';

const vector = (first: number) => [first, ...Array(ADA_DIMENSIONS - 1).fill(0)];

describe('AzureAdaClient', () => {
  it('calls the embedding_dp1 deployment like contact_search and normalizes vectors', async () => {
    const fetchMock = vi.fn(async (_url: URL | RequestInfo, _init?: RequestInit) =>
      Response.json({ model: 'text-embedding-ada-002', data: [{ index: 1, embedding: vector(2) }, { index: 0, embedding: vector(-3) }] }),
    );
    const client = new AzureAdaClient({ endpoint: 'https://example.openai.azure.com', apiKey: 'k', fetch: fetchMock });
    const [a, b] = await client.embed(['x', 'y']);

    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toBe('https://example.openai.azure.com/openai/deployments/embedding_dp1/embeddings?api-version=2023-05-15');
    expect((init!.headers as Record<string, string>)['api-key']).toBe('k');
    expect(JSON.parse(init!.body as string)).toEqual({ input: ['x', 'y'] });
    expect(a[0]).toBe(-1);
    expect(b[0]).toBe(1);
  });

  it('rejects unsafe endpoints and unexpected responses', async () => {
    expect(() => new AzureAdaClient({ endpoint: 'http://example.openai.azure.com', apiKey: 'k' })).toThrow(/HTTPS/);
    expect(() => new AzureAdaClient({ endpoint: 'https://example.com/path', apiKey: 'k' })).toThrow(/without a path/);

    const respond = (body: unknown) =>
      new AzureAdaClient({ endpoint: 'https://example.openai.azure.com', apiKey: 'k', fetch: async () => Response.json(body) });
    await expect(respond({ model: 'other', data: [{ index: 0, embedding: vector(1) }] }).embed(['x'])).rejects.toThrow(/ada-002/);
    await expect(respond({ model: 'text-embedding-ada-002', data: [{ index: 0, embedding: [1] }] }).embed(['x'])).rejects.toThrow(/1536/);
    await expect(respond({ model: 'text-embedding-ada-002', data: [{ index: 0, embedding: vector(0) }] }).embed(['x'])).rejects.toThrow(/zero/);
  });
});

describe('AdaDenseEmbedder', () => {
  it('embeds cleaned queries as dense vectors and rejects multi-vector or blank requests', async () => {
    const client = { embed: vi.fn(async (texts: string[]) => texts.map(() => vector(1))) };
    const [result] = await new AdaDenseEmbedder(client, true).embed(['Kundenbetreuer_ZF Lifetec'], { dense: true, multiVector: false });
    expect(client.embed).toHaveBeenCalledWith(['Kundenbetreuer ZF Lifetec'], undefined);
    expect(result.dense).toHaveLength(ADA_DIMENSIONS);

    const raw = new AdaDenseEmbedder(client, false);
    await raw.embed(['A_B'], { dense: true, multiVector: false });
    expect(client.embed).toHaveBeenLastCalledWith(['A_B'], undefined);
    await expect(raw.embed(['x'], { dense: true, multiVector: true })).rejects.toThrow(/multi-vectors/);
    await expect(new AdaDenseEmbedder(client, true).embed(['___'], { dense: true, multiVector: false })).rejects.toThrow(/blank/);
  });
});

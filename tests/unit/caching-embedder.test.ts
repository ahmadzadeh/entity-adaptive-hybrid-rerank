import { describe, expect, it, vi } from 'vitest';
import type { TextEmbedder } from '../../src/embeddings/bge-m3-client';
import { CachingEmbedder } from '../../src/embeddings/caching-embedder';

describe('CachingEmbedder', () => {
  it('runs the inner embedder once for concurrent and repeated single-text dense requests', async () => {
    const inner = { embed: vi.fn<TextEmbedder['embed']>(async texts => texts.map(() => ({ dense: [1, 0] }))) };
    const embedder = new CachingEmbedder(inner);
    const options = { dense: true, multiVector: false };
    const [a, b] = await Promise.all([embedder.embed(['q'], options), embedder.embed(['q'], options)]);
    await embedder.embed(['q'], options);
    expect(a).toEqual([{ dense: [1, 0] }]);
    expect(b).toEqual(a);
    expect(inner.embed).toHaveBeenCalledTimes(1);

    await embedder.embed(['a', 'b'], options);
    await embedder.embed(['q'], { dense: true, multiVector: true });
    expect(inner.embed).toHaveBeenCalledTimes(3);
  });

  it('forgets failures and evicts the oldest entry', async () => {
    let fail = true;
    const inner = {
      embed: vi.fn<TextEmbedder['embed']>(async texts => {
        if (fail) throw new Error('container failed');
        return texts.map(() => ({ dense: [1] }));
      }),
    };
    const embedder = new CachingEmbedder(inner, 1);
    const options = { dense: true, multiVector: false };
    await expect(embedder.embed(['q'], options)).rejects.toThrow('container failed');
    fail = false;
    await embedder.embed(['q'], options);
    await embedder.embed(['other'], options);
    await embedder.embed(['q'], options);
    expect(inner.embed).toHaveBeenCalledTimes(4);
  });
});

import type { EmbedOptions, TextEmbedding, TextEmbedder } from './bge-m3-client';

/**
 * Shares single-text dense embeddings across concurrent and repeated calls, so a tab's baseline and
 * workflow requests start the slow per-query model container only once.
 */
export class CachingEmbedder implements TextEmbedder {
  readonly #cache = new Map<string, Promise<TextEmbedding>>();

  constructor(
    private readonly inner: TextEmbedder,
    private readonly maxEntries = 100,
  ) {}

  async embed(texts: string[], options: EmbedOptions): Promise<TextEmbedding[]> {
    if (options.multiVector || !options.dense || texts.length !== 1) return this.inner.embed(texts, options);
    const [text] = texts;
    let entry = this.#cache.get(text);
    if (!entry) {
      // No abort signal: the shared result may still be needed by another request.
      entry = this.inner.embed([text], { dense: true, multiVector: false }).then(([embedding]) => embedding);
      this.#cache.set(text, entry);
      entry.catch(() => this.#cache.delete(text));
      if (this.#cache.size > this.maxEntries) this.#cache.delete(this.#cache.keys().next().value!);
    }
    return [await entry];
  }
}

import { spawn } from 'node:child_process';
import { z } from 'zod';
import { l2Normalize } from '../scoring/vector-math';
import type { EmbedOptions, TextEmbedding, TextEmbedder } from './bge-m3-client';

/** Models baked into the short-label-embeddings images (Embedding/gemma4/models.py). */
export const SHORT_LABEL_MODEL_DIMENSIONS = {
  minilm: 384,
  gemma: 768,
  gemma300m: 768,
  qwen3: 1024,
  jinade: 768,
} as const;

export type ShortLabelModel = keyof typeof SHORT_LABEL_MODEL_DIMENSIONS;

/** Same as contact_search's clean_label: underscores to spaces, collapsed whitespace. */
export function cleanLabel(text: string): string {
  return text.replaceAll('_', ' ').split(/\s+/).filter(Boolean).join(' ');
}

/**
 * cleanLabel plus a split between a leading acronym and a capitalized word (ZFLifetec -> ZF Lifetec),
 * so company names get their own tokens. Mixed-case words such as RnD stay intact.
 * Only for multi-vector and cross-encoder input: stored dense vectors were built with cleanLabel.
 */
export function formatEntityLabel(text: string): string {
  return cleanLabel(text.replace(/(\p{Lu}{2,})(?=\p{Lu}\p{Ll})/gu, '$1 '));
}

const outputSchema = z.array(z.object({ text: z.string(), vector: z.array(z.number()) }));

export interface ShortLabelEmbedderOptions {
  model: ShortLabelModel;
  /** Apply cleanLabel before embedding, to match *_cleaned columns. */
  cleaned: boolean;
  timeoutMs: number;
  image?: string;
  docker?: string;
}

/** Dense query embeddings from the offline short-label-embeddings image, as contact_search does. */
export class ShortLabelEmbedder implements TextEmbedder {
  constructor(private readonly options: ShortLabelEmbedderOptions) {}

  async embed(texts: string[], options: EmbedOptions): Promise<TextEmbedding[]> {
    if (options.multiVector) throw new Error(`${this.options.model} does not produce multi-vectors`);
    if (texts.length === 0) return [];

    // The image reads one label per line, so labels must be single-line and non-blank.
    const labels = texts.map(text => (this.options.cleaned ? cleanLabel(text) : text.split(/\s+/).filter(Boolean).join(' ')));
    if (labels.some(label => !label)) throw new Error('Cannot embed a blank label');

    const stdout = await this.run(labels.join('\n') + '\n', options.abortSignal);
    const rows = outputSchema.parse(JSON.parse(stdout));
    if (rows.length !== labels.length || rows.some((row, i) => row.text !== labels[i])) {
      throw new Error('Embedding container returned labels in an unexpected order');
    }
    const dimension = SHORT_LABEL_MODEL_DIMENSIONS[this.options.model];
    return rows.map(row => {
      if (row.vector.length !== dimension) {
        throw new Error(`Expected ${dimension} dimensions from ${this.options.model}, received ${row.vector.length}`);
      }
      return { dense: l2Normalize(row.vector) };
    });
  }

  private run(input: string, abortSignal?: AbortSignal): Promise<string> {
    const image = this.options.image ?? `short-label-embeddings:${this.options.model}`;
    const args = ['run', '--rm', '-i', '--pull=never', '--network', 'none', '--cpus=4', '--memory=4g', image, '--vectors', '--stdin'];
    const timeoutSignal = AbortSignal.timeout(this.options.timeoutMs);
    const signal = abortSignal ? AbortSignal.any([timeoutSignal, abortSignal]) : timeoutSignal;

    return new Promise((resolve, reject) => {
      const child = spawn(this.options.docker ?? 'docker', args, { signal, stdio: ['pipe', 'pipe', 'pipe'] });
      const stdout: Buffer[] = [];
      const stderr: Buffer[] = [];
      child.stdout.on('data', chunk => stdout.push(chunk));
      child.stderr.on('data', chunk => stderr.push(chunk));
      child.on('error', reject);
      child.on('close', code => {
        if (code === 0) return resolve(Buffer.concat(stdout).toString('utf8'));
        const detail = Buffer.concat(stderr).toString('utf8').trim().split('\n').at(-1) ?? '';
        reject(new Error(`${image} exited with ${code}${detail ? `: ${detail}` : ''}`));
      });
      child.stdin.end(input, 'utf8');
    });
  }
}

/**
 * Routes dense requests to one embedder and multi-vector requests to another, in parallel.
 * `multiVectorText` must match the preprocessing used for the stored document multi-vectors.
 */
export class CompositeEmbedder implements TextEmbedder {
  constructor(
    private readonly denseEmbedder: TextEmbedder,
    private readonly multiVectorEmbedder: TextEmbedder,
    private readonly multiVectorText: (text: string) => string = text => text,
  ) {}

  async embed(texts: string[], options: EmbedOptions): Promise<TextEmbedding[]> {
    const [dense, multi] = await Promise.all([
      options.dense ? this.denseEmbedder.embed(texts, { ...options, multiVector: false }) : undefined,
      options.multiVector
        ? this.multiVectorEmbedder.embed(texts.map(this.multiVectorText), { ...options, dense: false })
        : undefined,
    ]);
    return texts.map((_, i) => ({ dense: dense?.[i].dense, multiVector: multi?.[i].multiVector }));
  }
}

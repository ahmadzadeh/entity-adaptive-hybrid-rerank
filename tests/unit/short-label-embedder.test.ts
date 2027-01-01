import { chmod, mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import type { TextEmbedder } from '../../src/embeddings/bge-m3-client';
import { cleanLabel, CompositeEmbedder, formatEntityLabel, ShortLabelEmbedder } from '../../src/embeddings/short-label-embedder';

// Stands in for `docker run short-label-embeddings:<model> --vectors --stdin`.
const FAKE_DOCKER = `#!/usr/bin/env node
const image = process.argv.find(a => a.startsWith('short-label-embeddings:') || a.startsWith('fail'));
if (image.startsWith('fail')) { console.error('model image missing'); process.exit(3); }
const dim = Number(process.env.FAKE_DIM ?? 4);
let input = '';
process.stdin.on('data', c => (input += c)).on('end', () => {
  const labels = input.split('\\n').filter(Boolean);
  console.log(JSON.stringify(labels.map((text, i) => ({ text, vector: Array.from({ length: dim }, (_, j) => (j === 0 ? 3 : j === 1 ? 4 + i : 0)) }))));
});
`;

describe('ShortLabelEmbedder', () => {
  let docker: string;

  beforeAll(async () => {
    docker = join(await mkdtemp(join(tmpdir(), 'fake-docker-')), 'docker');
    await writeFile(docker, FAKE_DOCKER);
    await chmod(docker, 0o755);
  });

  it('matches contact_search clean_label', () => {
    expect(cleanLabel('  ZFLifetec_RFQ  ')).toBe('ZFLifetec RFQ');
    expect(cleanLabel('Astemo_Account__Manager_1')).toBe('Astemo Account Manager 1');
  });

  it('splits leading acronyms from capitalized words for entity matching, keeping acronyms and mixed case', () => {
    expect(formatEntityLabel('ZFLifetec_Account_Manager_1')).toBe('ZF Lifetec Account Manager 1');
    expect(formatEntityLabel('Kundenbetreuer ZFLifetech')).toBe('Kundenbetreuer ZF Lifetech');
    expect(formatEntityLabel('TE_Account_Manager_1')).toBe('TE Account Manager 1');
    expect(formatEntityLabel('ZFLifetec_RnD')).toBe('ZF Lifetec RnD');
    expect(formatEntityLabel('SON_EDI_Resp')).toBe('SON EDI Resp');
    expect(formatEntityLabel('ZFLifetec_RFQ')).toBe('ZF Lifetec RFQ');
  });

  it('embeds cleaned labels with the model image and L2-normalizes', async () => {
    process.env.FAKE_DIM = '1024';
    const embedder = new ShortLabelEmbedder({ model: 'qwen3', cleaned: true, timeoutMs: 10_000, docker });
    const [first, second] = await embedder.embed(['SON_EDI_Resp', 'Sales Manager'], { dense: true, multiVector: false });

    expect(first.dense).toHaveLength(1024);
    expect(first.dense![0]).toBeCloseTo(0.6);
    expect(second.dense![1]).toBeCloseTo(5 / Math.hypot(3, 5));
  });

  it('rejects wrong dimensions, failing images and multi-vector requests', async () => {
    process.env.FAKE_DIM = '4';
    const qwen = new ShortLabelEmbedder({ model: 'qwen3', cleaned: false, timeoutMs: 10_000, docker });
    await expect(qwen.embed(['x'], { dense: true, multiVector: false })).rejects.toThrow(/Expected 1024 dimensions/);
    await expect(qwen.embed(['x'], { dense: true, multiVector: true })).rejects.toThrow(/multi-vectors/);

    const cleaned = new ShortLabelEmbedder({ model: 'qwen3', cleaned: true, timeoutMs: 10_000, docker });
    await expect(cleaned.embed(['___'], { dense: true, multiVector: false })).rejects.toThrow(/blank/);

    const missing = new ShortLabelEmbedder({ model: 'qwen3', cleaned: false, timeoutMs: 10_000, docker, image: 'fail' });
    await expect(missing.embed(['x'], { dense: true, multiVector: false })).rejects.toThrow(/exited with 3: model image missing/);
  });
});

describe('CompositeEmbedder', () => {
  const dense: TextEmbedder = { embed: async texts => texts.map(() => ({ dense: [1, 0] })) };
  const multi: TextEmbedder = { embed: async texts => texts.map(() => ({ multiVector: [[0, 1]] })) };

  it('takes dense vectors from one model and multi-vectors from another', async () => {
    const embedder = new CompositeEmbedder(dense, multi);
    expect(await embedder.embed(['q'], { dense: true, multiVector: true })).toEqual([{ dense: [1, 0], multiVector: [[0, 1]] }]);
    expect(await embedder.embed(['q'], { dense: true, multiVector: false })).toEqual([{ dense: [1, 0], multiVector: undefined }]);
  });

  it('preprocesses only the multi-vector input', async () => {
    const seen: Record<string, string[]> = {};
    const recording = (name: string, embedding: object): TextEmbedder => ({
      embed: async texts => ((seen[name] = texts), texts.map(() => embedding)),
    });
    const embedder = new CompositeEmbedder(recording('dense', { dense: [1] }), recording('multi', { multiVector: [[1]] }), formatEntityLabel);
    await embedder.embed(['Account Manager ZFLifetech'], { dense: true, multiVector: true });
    expect(seen).toEqual({ dense: ['Account Manager ZFLifetech'], multi: ['Account Manager ZF Lifetech'] });
  });
});

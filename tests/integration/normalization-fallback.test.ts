import { describe, expect, it, vi } from 'vitest';

vi.mock('../../src/scoring/ranking', async importOriginal => {
  const original = await importOriginal<typeof import('../../src/scoring/ranking')>();
  return {
    ...original,
    normalizeCandidateScores: () => {
      throw new Error('calibration table unavailable');
    },
  };
});

const { createHarness } = await import('../helpers/harness');

describe('normalization fallback', () => {
  it('returns dense-only results when score normalization fails', async () => {
    const result = await createHarness().retrieve('Vertriebsleiter Bosch');

    expect(result.strategy).toBe('DENSE_ONLY');
    expect(result.weights).toEqual({ dense: 1, multiVector: 0 });
    expect(result.diagnostics?.fallbackReason).toMatch(/^normalization-failed: .*calibration table unavailable/);
    expect(result.results.map(r => r.id)).toEqual(['zf', 'bosch', 'quality']);
  });
});

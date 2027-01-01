import { describe, expect, it } from 'vitest';
import {
  createFixedRangeNormalizer,
  createNormalizer,
  fixedRangeNormalizer,
  identityNormalizer,
  minMaxNormalizer,
  NormalizationError,
} from '../../src/scoring/normalization';

describe('score normalization', () => {
  it('identity keeps scores and does not mutate input', () => {
    const scores = [0.2, -0.1];
    const normalized = identityNormalizer.normalize(scores);
    expect(normalized).toEqual([0.2, -0.1]);
    expect(normalized).not.toBe(scores);
  });

  it('min-max maps to [0, 1]', () => {
    expect(minMaxNormalizer.normalize([2, 4, 3])).toEqual([0, 1, 0.5]);
  });

  it('min-max handles ties and empty sets', () => {
    expect(minMaxNormalizer.normalize([0.7, 0.7])).toEqual([1, 1]);
    expect(minMaxNormalizer.normalize([])).toEqual([]);
  });

  it('fixed-range maps [-1, 1] to [0, 1] and clamps', () => {
    expect(fixedRangeNormalizer.normalize([-1, 0, 1])).toEqual([0, 0.5, 1]);
    expect(fixedRangeNormalizer.normalize([1.0000001, -2])).toEqual([1, 0]);
    expect(createFixedRangeNormalizer(0, 2).normalize([1])).toEqual([0.5]);
    expect(() => createFixedRangeNormalizer(1, 1)).toThrow(NormalizationError);
  });

  it.each(['identity', 'min-max', 'fixed-range'] as const)('%s rejects non-finite scores', kind => {
    const normalizer = createNormalizer(kind);
    expect(normalizer.kind).toBe(kind);
    expect(() => normalizer.normalize([0.1, Number.NaN])).toThrow(NormalizationError);
    expect(() => normalizer.normalize([Number.POSITIVE_INFINITY])).toThrow(NormalizationError);
  });
});

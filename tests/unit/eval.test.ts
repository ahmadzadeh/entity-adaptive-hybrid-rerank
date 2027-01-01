import { describe, expect, it } from 'vitest';
import { entityMatch, ndcgAtK, percentile, recallAtK, reciprocalRank, top1Accuracy } from '../../eval/metrics';
import { runStrategy, type CandidatePool, type StrategyOptions } from '../../eval/strategies';
import { defaultAdaptiveRetrievalConfig } from '../../src/config';

const relevance = { a: 2, b: 1 };

describe('evaluation metrics', () => {
  it('computes nDCG, MRR, recall and top-1', () => {
    expect(ndcgAtK(['a', 'b'], relevance, 10)).toBeCloseTo(1);
    expect(ndcgAtK(['b', 'a'], relevance, 10)).toBeLessThan(1);
    expect(ndcgAtK(['x'], relevance, 10)).toBe(0);
    expect(reciprocalRank(['x', 'b'], relevance)).toBe(0.5);
    expect(recallAtK(['a', 'x'], relevance, 2)).toBe(0.5);
    expect(top1Accuracy(['a'], relevance)).toBe(1);
    expect(top1Accuracy(['b'], relevance)).toBe(0);
  });

  it('checks entity matches and percentiles', () => {
    expect(entityMatch('Supplier with ISO 9001 certification', ['iso 9001'])).toBe(1);
    expect(entityMatch('Sales Manager ZF', ['Bosch'])).toBe(0);
    expect(percentile([1, 2, 3, 4], 50)).toBe(2);
    expect(percentile([1, 2, 3, 4], 95)).toBe(4);
  });
});

describe('evaluation strategies', () => {
  const pool: CandidatePool = {
    entityScore: 0.9,
    candidates: [
      { id: 'zf', text: 'Sales Manager ZF', rawDenseScore: 0.82, rawMultiVectorScore: 0.5 },
      { id: 'bosch', text: 'Sales Manager Bosch', rawDenseScore: 0.8, rawMultiVectorScore: 1 },
    ],
  };
  const options: StrategyOptions = { config: defaultAdaptiveRetrievalConfig, staticMultiVectorWeight: 0.3, rrfK: 60 };
  const order = (name: Parameters<typeof runStrategy>[0], p = pool) => runStrategy(name, p, options).ranked.map(c => c.id);

  it('ranks the shared candidate pool per strategy', () => {
    expect(order('dense-only')).toEqual(['zf', 'bosch']);
    expect(order('multi-vector-only')).toEqual(['bosch', 'zf']);
    expect(order('adaptive-linear')).toEqual(['bosch', 'zf']);
    expect(order('weighted-rrf')).toEqual(['bosch', 'zf']);
  });

  it('adaptive falls back to dense-only for generic queries', () => {
    expect(order('adaptive-linear', { ...pool, entityScore: 0.1 })).toEqual(['zf', 'bosch']);
    expect(runStrategy('adaptive-linear', { ...pool, entityScore: undefined }, options).usesMultiVector).toBe(false);
  });
});

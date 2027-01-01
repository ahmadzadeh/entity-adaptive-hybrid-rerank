import { describe, expect, it } from 'vitest';
import type { QueryClassification } from '../../src/classification/schema';
import { resolveConfig } from '../../src/config';
import { calculateWeights, DENSE_ONLY_WEIGHTS, fuseScores } from '../../src/scoring/fusion';
import { fixedRangeNormalizer } from '../../src/scoring/normalization';
import {
  fuseCrossEncoderCandidates,
  normalizeCrossEncoderScores,
  rankDenseOnly,
  rankHybrid,
  scoreMultiVector,
} from '../../src/scoring/ranking';
import { computeDomainTermScore, computeEntityScore, selectStrategy } from '../../src/scoring/strategy';

function classification(answers: Partial<QueryClassification['answers']>): QueryClassification {
  const notPresent = { type: 'choice' as const, choice: 'not_present', probabilities: { not_present: 1 } };
  return {
    answers: { company: notPresent, certification: notPresent, special_term: notPresent, query_scope: notPresent, ...answers },
    modelId: 'test',
    usage: { totalTokens: 0 },
    durationMs: 0,
  };
}

describe('weights and fusion', () => {
  it('scales the multi-vector weight with the entity score', () => {
    const weights = calculateWeights(0.9, 0.6);
    expect(weights.multiVector).toBeCloseTo(0.54);
    expect(weights.dense).toBeCloseTo(0.46);
    expect(calculateWeights(1.5, 0.6).multiVector).toBeCloseTo(0.6);
    expect(calculateWeights(-1, 0.6)).toEqual({ dense: 1, multiVector: 0 });
  });

  it('assigns the rerank weight to the cross-encoder in cross-encoder mode', () => {
    const weights = calculateWeights(0.9, 0.6, 'cross-encoder');
    expect(weights.multiVector).toBe(0);
    expect(weights.crossEncoder).toBeCloseTo(0.54);
    expect(weights.dense).toBeCloseTo(0.46);
  });

  it('fuses scores linearly, preserving magnitudes', () => {
    expect(fuseScores(0.8, 0.4, { dense: 0.5, multiVector: 0.5 })).toBeCloseTo(0.6);
    expect(fuseScores(0.8, 0.4, DENSE_ONLY_WEIGHTS)).toBe(0.8);
  });
});

describe('entity score and strategy', () => {
  it('takes the max of company and certification probabilities, ignoring domain-specific terms', () => {
    const answers = classification({
      company: { type: 'choice', choice: 'named_entity', probabilities: { named_entity: 0.7, not_present: 0.3 } },
      certification: { type: 'choice', choice: 'named_entity', probabilities: { named_entity: 0.4, not_present: 0.6 } },
      special_term: { type: 'choice', choice: 'specific_term', probabilities: { specific_term: 0.8, not_present: 0.2 } },
    });
    expect(computeEntityScore(answers)).toBe(0.7);
    expect(computeDomainTermScore(answers)).toBe(0.8);
  });

  it('keeps domain-specific-term queries on dense similarity', () => {
    const answers = classification({
      special_term: { type: 'choice', choice: 'specific_term', probabilities: { specific_term: 0.95, not_present: 0.05 } },
    });
    expect(selectStrategy(computeEntityScore(answers), 0.5)).toBe('DENSE_ONLY');
  });

  it('ignores generic references', () => {
    const score = computeEntityScore(
      classification({
        certification: {
          type: 'choice',
          choice: 'generic_reference',
          probabilities: { generic_reference: 0.95, named_entity: 0.03, not_present: 0.02 },
        },
      }),
    );
    expect(score).toBe(0.03);
    expect(selectStrategy(score, 0.6)).toBe('DENSE_ONLY');
  });

  it('treats refusals as zero and uses the hard choice without a distribution', () => {
    expect(computeEntityScore(classification({ company: { type: 'refusal' } }))).toBe(0);
    expect(computeEntityScore(classification({ company: { type: 'choice', choice: 'named_entity' } }))).toBe(1);
  });

  it('applies the threshold inclusively', () => {
    expect(selectStrategy(0.6, 0.6)).toBe('HYBRID');
    expect(selectStrategy(0.59, 0.6)).toBe('DENSE_ONLY');
  });
});

describe('ranking', () => {
  const candidates = [
    { id: 'zf', text: 'Sales Manager ZF', rawDenseScore: 0.82, rawMultiVectorScore: 0.5 },
    { id: 'bosch', text: 'Sales Manager Bosch', rawDenseScore: 0.8, rawMultiVectorScore: 1 },
  ];

  it('dense-only ranks by dense similarity and ignores multi-vector scores', () => {
    const results = rankDenseOnly(candidates, fixedRangeNormalizer);
    expect(results.map(r => r.id)).toEqual(['zf', 'bosch']);
    expect(results[0].rawMultiVectorScore).toBeUndefined();
    expect(results[0].finalScore).toBeCloseTo(0.91);
  });

  it('hybrid fusion promotes the entity match and keeps raw scores', () => {
    const results = rankHybrid(candidates, fixedRangeNormalizer, calculateWeights(0.9, 0.6));
    expect(results.map(r => r.id)).toEqual(['bosch', 'zf']);
    expect(results[0]).toMatchObject({ rawDenseScore: 0.8, rawMultiVectorScore: 1, normalizedMultiVectorScore: 1 });
  });

  it('uses the dense score in place of a missing multi-vector score', () => {
    const [result] = rankHybrid(
      [{ id: 'x', text: 'x', rawDenseScore: 0.6 }],
      fixedRangeNormalizer,
      calculateWeights(1, 0.6),
    );
    expect(result.normalizedMultiVectorScore).toBeUndefined();
    expect(result.finalScore).toBeCloseTo(0.8);
  });

  it('reports missing and invalid multi-vectors', () => {
    const { candidates: scored, report } = scoreMultiVector(
      [[1, 0]],
      [{ id: 'a' }, { id: 'b' }, { id: 'c' }],
      new Map([
        ['a', [[1, 0]]],
        ['b', [[1, 0, 0]]],
      ]),
    );
    expect(scored.map(c => c.rawMultiVectorScore)).toEqual([1, undefined, undefined]);
    expect(report).toMatchObject({ scored: 1, missing: ['c'], invalid: [{ id: 'b' }] });
  });
});

describe('cross-encoder ranking', () => {
  it('scales small sigmoid scores relative to the top score under fixed-range', () => {
    expect(normalizeCrossEncoderScores([0.02, 0.002, 0.01], 'fixed-range')).toEqual([1, 0.1, 0.5]);
    const minMax = normalizeCrossEncoderScores([0.02, 0.002, 0.011], 'min-max');
    expect(minMax[0]).toBe(1);
    expect(minMax[1]).toBe(0);
    expect(minMax[2]).toBeCloseTo(0.5);
    expect(normalizeCrossEncoderScores([0.3], 'identity')).toEqual([0.3]);
    expect(normalizeCrossEncoderScores([0, 0], 'fixed-range')).toEqual([1, 1]);
    expect(() => normalizeCrossEncoderScores([Number.NaN], 'fixed-range')).toThrow();
  });

  const candidates = [
    { id: 'zf', text: 'Sales Manager ZF', rawDenseScore: 0.82, rawCrossEncoderScore: 0.002 },
    { id: 'bosch', text: 'Sales Manager Bosch', rawDenseScore: 0.8, rawCrossEncoderScore: 0.02 },
    { id: 'other', text: 'Director Quality', rawDenseScore: 0.5, rawCrossEncoderScore: 0.001 },
  ];

  it('fuses dense and cross-encoder scores and promotes the entity match', () => {
    const results = fuseCrossEncoderCandidates(
      candidates, fixedRangeNormalizer, 'fixed-range', calculateWeights(0.9, 0.6, 'cross-encoder'),
    );
    expect(results.map(r => r.id)).toEqual(['bosch', 'zf', 'other']);
    expect(results[0]).toMatchObject({ rawCrossEncoderScore: 0.02, normalizedCrossEncoderScore: 1 });
    expect(results[0].finalScore).toBeCloseTo(0.46 * 0.9 + 0.54);
  });

  it('drops candidates below the relative cutoff but always keeps the best one', () => {
    const weights = calculateWeights(1, 0.6, 'cross-encoder');
    expect(fuseCrossEncoderCandidates(candidates, fixedRangeNormalizer, 'fixed-range', weights, 0.5).map(r => r.id)).toEqual(['bosch']);
    expect(fuseCrossEncoderCandidates(candidates, fixedRangeNormalizer, 'fixed-range', weights, 1)).toHaveLength(1);
  });
});

describe('config', () => {
  it('applies overrides over the defaults and validates them', () => {
    expect(resolveConfig({ topK: 5 })).toMatchObject({
      topK: 5,
      entityThreshold: 0.5,
      candidateCount: 100,
      rerankerMode: 'multi-vector',
      lexicalRetrievalEnabled: true,
    });
    expect(() => resolveConfig({ rerankerMode: 'colbert' as never })).toThrow();
    expect(() => resolveConfig({ entityThreshold: 2 })).toThrow();
    expect(() => resolveConfig({ topK: 50, candidateCount: 10 })).toThrow(/candidateCount/);
  });
});

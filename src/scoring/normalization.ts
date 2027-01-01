import type { NormalizationKind } from '../config';

export class NormalizationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'NormalizationError';
  }
}

export interface ScoreNormalizer {
  readonly kind: NormalizationKind;
  /** Returns normalized scores in input order. Never mutates the input. */
  normalize(scores: readonly number[]): number[];
}

function assertFinite(scores: readonly number[]): void {
  const index = scores.findIndex(score => !Number.isFinite(score));
  if (index !== -1) throw new NormalizationError(`Score at index ${index} is not finite: ${scores[index]}`);
}

export const identityNormalizer: ScoreNormalizer = {
  kind: 'identity',
  normalize(scores) {
    assertFinite(scores);
    return [...scores];
  },
};

export const minMaxNormalizer: ScoreNormalizer = {
  kind: 'min-max',
  normalize(scores) {
    assertFinite(scores);
    if (scores.length === 0) return [];
    const min = Math.min(...scores);
    const max = Math.max(...scores);
    // All candidates tie: the signal carries no ranking information.
    if (max === min) return scores.map(() => 1);
    return scores.map(score => (score - min) / (max - min));
  },
};

export function createFixedRangeNormalizer(min = -1, max = 1): ScoreNormalizer {
  if (!(max > min)) throw new NormalizationError(`Invalid fixed range [${min}, ${max}]`);
  return {
    kind: 'fixed-range',
    normalize(scores) {
      assertFinite(scores);
      return scores.map(score => Math.min(1, Math.max(0, (score - min) / (max - min))));
    },
  };
}

/** Maps cosine / normalized dot-product scores from [-1, 1] to [0, 1]. */
export const fixedRangeNormalizer = createFixedRangeNormalizer(-1, 1);

export function createNormalizer(kind: NormalizationKind): ScoreNormalizer {
  switch (kind) {
    case 'identity':
      return identityNormalizer;
    case 'min-max':
      return minMaxNormalizer;
    case 'fixed-range':
      return fixedRangeNormalizer;
  }
}

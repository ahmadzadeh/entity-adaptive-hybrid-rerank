import { describe, expect, it } from 'vitest';
import { maxSim } from '../../src/scoring/maxsim';
import { dotProduct, l2Normalize, VectorError } from '../../src/scoring/vector-math';

describe('vector math', () => {
  it('computes dot products and rejects dimension mismatches', () => {
    expect(dotProduct([1, 2, 3], [4, 5, 6])).toBe(32);
    expect(() => dotProduct([1, 2], [1, 2, 3])).toThrow(VectorError);
  });

  it('L2-normalizes and rejects degenerate vectors', () => {
    const normalized = l2Normalize([3, 4]);
    expect(normalized[0]).toBeCloseTo(0.6);
    expect(normalized[1]).toBeCloseTo(0.8);
    expect(() => l2Normalize([])).toThrow(VectorError);
    expect(() => l2Normalize([0, 0])).toThrow(VectorError);
    expect(() => l2Normalize([1, Number.NaN])).toThrow(VectorError);
  });
});

describe('maxSim', () => {
  const e0 = [1, 0, 0];
  const e1 = [0, 1, 0];
  const e2 = [0, 0, 1];

  it('averages the best document match per query token', () => {
    expect(maxSim([e0, e1], [e0, e1, e2])).toBeCloseTo(1);
    expect(maxSim([e0, e1], [e0, e2])).toBeCloseTo(0.5);
  });

  it('is asymmetric in the query', () => {
    expect(maxSim([e0], [e0, e1])).toBeCloseTo(1);
    expect(maxSim([e0, e1], [e0])).toBeCloseTo(0.5);
  });

  it('handles negative similarities', () => {
    expect(maxSim([e0], [[-1, 0, 0]])).toBeCloseTo(-1);
  });

  it('rejects empty and inconsistent vectors', () => {
    expect(() => maxSim([], [e0])).toThrow(/Query multi-vector is empty/);
    expect(() => maxSim([e0], [])).toThrow(/Document multi-vector is empty/);
    expect(() => maxSim([e0], [[1, 0]])).toThrow(/dimension/);
    expect(() => maxSim([[]], [[]])).toThrow(/zero dimensions/);
    expect(() => maxSim([e0], [[Number.NaN, 0, 0]])).toThrow(/non-finite/);
  });
});

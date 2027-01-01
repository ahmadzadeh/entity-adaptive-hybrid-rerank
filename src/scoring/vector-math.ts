export class VectorError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'VectorError';
  }
}

export function dotProduct(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new VectorError(`Dimension mismatch: ${a.length} vs ${b.length}`);
  }
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function l2Normalize(vector: readonly number[]): number[] {
  if (vector.length === 0) throw new VectorError('Cannot normalize an empty vector');
  let squared = 0;
  for (const value of vector) {
    if (!Number.isFinite(value)) throw new VectorError('Vector contains a non-finite value');
    squared += value * value;
  }
  const norm = Math.sqrt(squared);
  if (norm === 0) throw new VectorError('Cannot normalize a zero vector');
  return vector.map(value => value / norm);
}

import { dotProduct, VectorError } from './vector-math';

/**
 * BGE-M3 ColBERT-style late interaction: mean over query tokens of the maximum
 * dot product with any document token. Expects L2-normalized token vectors.
 */
export function maxSim(queryVectors: readonly number[][], documentVectors: readonly number[][]): number {
  if (queryVectors.length === 0) throw new VectorError('Query multi-vector is empty');
  if (documentVectors.length === 0) throw new VectorError('Document multi-vector is empty');

  const dimension = queryVectors[0].length;
  if (dimension === 0) throw new VectorError('Query token vector has zero dimensions');
  for (const vector of [...queryVectors, ...documentVectors]) {
    if (vector.length !== dimension) {
      throw new VectorError(`Token vector dimension ${vector.length} does not match ${dimension}`);
    }
  }

  let sum = 0;
  for (const queryVector of queryVectors) {
    let maximum = -Infinity;
    for (const documentVector of documentVectors) {
      const similarity = dotProduct(queryVector, documentVector);
      if (similarity > maximum) maximum = similarity;
    }
    sum += maximum;
  }

  const score = sum / queryVectors.length;
  if (!Number.isFinite(score)) throw new VectorError('MaxSim produced a non-finite score');
  return score;
}

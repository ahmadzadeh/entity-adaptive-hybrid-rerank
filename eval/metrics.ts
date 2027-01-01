export type Relevance = Readonly<Record<string, number>>;

export function dcgAtK(ranked: readonly string[], relevance: Relevance, k: number): number {
  return ranked
    .slice(0, k)
    .reduce((sum, id, i) => sum + (2 ** (relevance[id] ?? 0) - 1) / Math.log2(i + 2), 0);
}

export function ndcgAtK(ranked: readonly string[], relevance: Relevance, k: number): number {
  const ideal = Object.keys(relevance).sort((a, b) => relevance[b] - relevance[a]);
  const idealDcg = dcgAtK(ideal, relevance, k);
  return idealDcg === 0 ? 0 : dcgAtK(ranked, relevance, k) / idealDcg;
}

export function reciprocalRank(ranked: readonly string[], relevance: Relevance): number {
  const index = ranked.findIndex(id => (relevance[id] ?? 0) > 0);
  return index === -1 ? 0 : 1 / (index + 1);
}

export function recallAtK(ranked: readonly string[], relevance: Relevance, k: number): number {
  const relevant = Object.keys(relevance).filter(id => relevance[id] > 0);
  if (relevant.length === 0) return 0;
  const top = new Set(ranked.slice(0, k));
  return relevant.filter(id => top.has(id)).length / relevant.length;
}

/** 1 when the first result has the highest relevance grade among the labels. */
export function top1Accuracy(ranked: readonly string[], relevance: Relevance): number {
  const best = Math.max(0, ...Object.values(relevance));
  return best > 0 && (relevance[ranked[0]] ?? 0) === best ? 1 : 0;
}

/** 1 when the first result's text mentions every expected entity (case-insensitive). */
export function entityMatch(topText: string | undefined, expectedEntities: readonly string[]): number {
  if (!topText) return 0;
  const text = topText.toLowerCase();
  return expectedEntities.every(entity => text.includes(entity.toLowerCase())) ? 1 : 0;
}

export function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return Number.NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[rank];
}

export function mean(values: readonly number[]): number {
  return values.length === 0 ? Number.NaN : values.reduce((sum, v) => sum + v, 0) / values.length;
}

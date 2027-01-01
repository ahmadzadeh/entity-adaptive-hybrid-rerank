import type { QueryClassification, QuestionClassification } from '../classification/schema';

export type RetrievalStrategy = 'DENSE_ONLY' | 'HYBRID' | 'LEXICAL_ONLY';

// Without a distribution, fall back to the hard choice; refusals contribute nothing.
function probabilityOf(answer: QuestionClassification, option: string): number {
  if (answer.type === 'refusal') return 0;
  const probability = answer.probabilities?.[option];
  if (probability !== undefined) return probability;
  return answer.choice === option ? 1 : 0;
}

/**
 * Routing signal only: how likely the query names a specific company or certification.
 * Domain-specific terms are excluded because dense similarity already handles them better.
 */
export function computeEntityScore(classification: QueryClassification): number {
  const { answers } = classification;
  return Math.max(
    probabilityOf(answers.company, 'named_entity'),
    probabilityOf(answers.certification, 'named_entity'),
  );
}

/** Diagnostics only: how likely the query contains a domain-specific term. Never triggers hybrid retrieval. */
export function computeDomainTermScore(classification: QueryClassification): number {
  return probabilityOf(classification.answers.special_term, 'specific_term');
}

/** How likely the query is only a name (company, certification or other entity) with no role or topic. */
export function computeEntityOnlyScore(classification: QueryClassification): number {
  return probabilityOf(classification.answers.query_scope, 'entity_only');
}

export function selectStrategy(entityScore: number, entityThreshold: number): RetrievalStrategy {
  return entityScore >= entityThreshold ? 'HYBRID' : 'DENSE_ONLY';
}

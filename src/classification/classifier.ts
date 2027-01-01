import { Classifier, type ClassifierModel, type ClassifierResult } from '@mastra/core/classifier';
import { queryClassificationQuestions, questionIds, type QueryClassificationQuestions } from './questions';
import { queryClassificationSchema, type QueryClassification, type QuestionClassification } from './schema';

export type QueryClassifier = Classifier<QueryClassificationQuestions>;

export const QUERY_CLASSIFIER_ID = 'query-entity-classifier';

export function createQueryClassifier(model: ClassifierModel): QueryClassifier {
  return new Classifier({
    id: QUERY_CLASSIFIER_ID,
    model,
    questions: queryClassificationQuestions,
  });
}

export class ClassificationTimeoutError extends Error {
  constructor(timeoutMs: number) {
    super(`Decision model did not answer within ${timeoutMs} ms`);
    this.name = 'ClassificationTimeoutError';
  }
}

export async function classifyQuery(
  classifier: QueryClassifier,
  query: string,
  options: { timeoutMs: number; abortSignal?: AbortSignal },
): Promise<QueryClassification> {
  const timeoutSignal = AbortSignal.timeout(options.timeoutMs);
  const abortSignal = options.abortSignal ? AbortSignal.any([timeoutSignal, options.abortSignal]) : timeoutSignal;
  const startedAt = performance.now();

  let result: ClassifierResult<QueryClassificationQuestions>;
  try {
    result = await classifier.decide({ state: query, abortSignal, maxRetries: 1 });
  } catch (error) {
    if (timeoutSignal.aborted) throw new ClassificationTimeoutError(options.timeoutMs);
    throw error;
  }

  const answers = Object.fromEntries(
    questionIds.map(id => [id, toQuestionClassification(id, result.answers[id], result.providerMetadata)]),
  );

  return queryClassificationSchema.parse({
    answers,
    modelId: result.response.modelId,
    usage: result.usage,
    durationMs: performance.now() - startedAt,
  });
}

function toQuestionClassification(
  questionId: string,
  answer: ClassifierResult<QueryClassificationQuestions>['answers'][keyof QueryClassificationQuestions],
  providerMetadata: Record<string, Record<string, unknown>> | undefined,
): QuestionClassification {
  if (answer.type === 'refusal') return { type: 'refusal' };
  const probabilities = answer.probabilities as Record<string, number> | undefined;
  return {
    type: 'choice',
    choice: answer.choice,
    probabilities,
    confidence: providerConfidence(questionId, providerMetadata) ?? probabilities?.[answer.choice],
  };
}

// Providers expose confidence as providerMetadata[provider].confidence[questionId].
function providerConfidence(
  questionId: string,
  providerMetadata: Record<string, Record<string, unknown>> | undefined,
): number | undefined {
  for (const metadata of Object.values(providerMetadata ?? {})) {
    const confidence = (metadata?.confidence as Record<string, unknown> | undefined)?.[questionId];
    if (typeof confidence === 'number' && confidence >= 0 && confidence <= 1) return confidence;
  }
  return undefined;
}

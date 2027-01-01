import { z } from 'zod';

const probabilitySchema = z.number().min(0).max(1);

export const questionClassificationSchema = z.object({
  type: z.enum(['choice', 'refusal']),
  choice: z.string().optional(),
  probabilities: z.record(z.string(), probabilitySchema).optional(),
  // Provider-reported confidence when available, otherwise the selected choice's probability.
  confidence: probabilitySchema.optional(),
});

export type QuestionClassification = z.infer<typeof questionClassificationSchema>;

export const queryClassificationSchema = z.object({
  answers: z.object({
    company: questionClassificationSchema,
    certification: questionClassificationSchema,
    special_term: questionClassificationSchema,
    query_scope: questionClassificationSchema,
  }),
  modelId: z.string(),
  usage: z.object({
    inputTokens: z.number().optional(),
    outputTokens: z.number().optional(),
    totalTokens: z.number(),
  }),
  durationMs: z.number(),
});

export type QueryClassification = z.infer<typeof queryClassificationSchema>;

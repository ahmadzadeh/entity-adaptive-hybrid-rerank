import { describe, expect, it, vi } from 'vitest';
import { ClassificationTimeoutError, classifyQuery, createQueryClassifier } from '../../src/classification/classifier';
import { SystemOneDecisionModel } from '../../src/classification/decision-model';
import { BgeM3Client } from '../../src/embeddings/bge-m3-client';
import { toOrTsQuery } from '../../src/retrieval/pg-lexical-retriever';
import { contactTypeTables } from '../../src/retrieval/contact-types';
import { Experimental_DecisionMockModelV4 } from 'ai/test';
import { createHangingDecisionModel, createTableDecisionModel, distribution, none } from '../helpers/fakes';

describe('classifyQuery', () => {
  it('preserves choices, probabilities and confidence', async () => {
    const classifier = createQueryClassifier(
      createTableDecisionModel({
        'Sales Manager Bosch': { ...none, company: distribution('named_entity', 0.92, ['generic_reference', 'not_present']) },
      }),
    );
    const result = await classifyQuery(classifier, 'Sales Manager Bosch', { timeoutMs: 1000 });
    expect(result.answers.company).toMatchObject({ type: 'choice', choice: 'named_entity', confidence: 0.92 });
    expect(result.answers.company.probabilities?.named_entity).toBe(0.92);
    expect(result.answers.certification.choice).toBe('not_present');
    expect(result.usage.totalTokens).toBe(13);
  });

  it('prefers provider-reported confidence', async () => {
    const model = new Experimental_DecisionMockModelV4({
      supportedQuestionTypes: ['choice'],
      doDecide: async () => ({
        answers: {
          company: { type: 'choice', choice: 'not_present', probabilities: { named_entity: 0.1, generic_reference: 0.1, not_present: 0.8 } },
          certification: { type: 'refusal' },
          special_term: { type: 'choice', choice: 'not_present' },
          query_scope: { type: 'choice', choice: 'no_entity' },
        },
        providerMetadata: { decision: { confidence: { company: 0.66 } } },
        warnings: [],
      }),
    });
    const result = await classifyQuery(createQueryClassifier(model), 'q', { timeoutMs: 1000 });
    expect(result.answers.company.confidence).toBe(0.66);
    expect(result.answers.certification).toEqual({ type: 'refusal' });
    expect(result.answers.special_term.confidence).toBeUndefined();
  });

  it('throws a timeout error when the model does not answer in time', async () => {
    const classifier = createQueryClassifier(createHangingDecisionModel());
    await expect(classifyQuery(classifier, 'q', { timeoutMs: 20 })).rejects.toBeInstanceOf(ClassificationTimeoutError);
  });
});

describe('SystemOneDecisionModel', () => {
  it('sends the spec request shape and maps answers, confidence and usage', async () => {
    const fetchMock = vi.fn(async (_url: URL | RequestInfo, _init?: RequestInit) =>
      Response.json({
        model: 'microsoft-decision-1.1',
        answers: {
          company: { type: 'choice', choice: 'named_entity', confidence: 0.7, probabilities: { named_entity: 0.9, generic_reference: 0.05, not_present: 0.05 } },
          certification: { type: 'choice', choice: 'not_present', confidence: 0.6, probabilities: { named_entity: 0.1, generic_reference: 0.1, not_present: 0.8 } },
          special_term: { type: 'refusal' },
          query_scope: { type: 'choice', choice: 'with_context', probabilities: { entity_only: 0.1, with_context: 0.85, no_entity: 0.05 } },
        },
        usage: { input_tokens: 85, output_tokens: 3 },
      }),
    );
    const model = new SystemOneDecisionModel({
      url: 'https://gateway/ai/v1/systemone',
      modelId: 'aimodel-decision-1.1',
      headers: { 'Ocp-Apim-Subscription-Key': 'k' },
      fetch: fetchMock,
    });
    const result = await classifyQuery(createQueryClassifier(model), 'Sales Manager Bosch', { timeoutMs: 1000 });

    const [url, init] = fetchMock.mock.calls[0];
    const body = JSON.parse(init!.body as string);
    expect(String(url)).toBe('https://gateway/ai/v1/systemone');
    expect((init!.headers as Record<string, string>)['Ocp-Apim-Subscription-Key']).toBe('k');
    expect(body).toMatchObject({ model: 'aimodel-decision-1.1', state: 'Sales Manager Bosch' });
    expect(Object.keys(body.questions)).toEqual(['company', 'certification', 'special_term', 'query_scope']);
    expect(body.questions.company.criteria).toHaveProperty('named_entity');

    expect(result.modelId).toBe('microsoft-decision-1.1');
    expect(result.answers.company).toMatchObject({ choice: 'named_entity', confidence: 0.7 });
    expect(result.answers.special_term).toEqual({ type: 'refusal' });
    expect(result.usage).toMatchObject({ inputTokens: 85, outputTokens: 3, totalTokens: 88 });
  });

  it('surfaces gateway errors', async () => {
    const model = new SystemOneDecisionModel({
      url: 'https://gateway/ai/v1/systemone',
      modelId: 'missing',
      headers: {},
      fetch: async () => Response.json({ error: { message: 'The API deployment missing does not exist.' } }, { status: 404 }),
    });
    await expect(classifyQuery(createQueryClassifier(model), 'q', { timeoutMs: 1000 })).rejects.toThrow(/HTTP 404: The API deployment/);
  });
});

describe('BgeM3Client', () => {
  const okResponse = (body: unknown) => new Response(JSON.stringify(body), { status: 200 });

  it('requests only what is needed and L2-normalizes the result', async () => {
    const fetchMock = vi.fn(async (_url: URL | RequestInfo, _init?: RequestInit) =>
      okResponse({ dense_vecs: [[3, 4]] }),
    );
    const client = new BgeM3Client({ baseUrl: 'http://bge', timeoutMs: 1000, expectedDimension: 2, fetch: fetchMock });
    const [embedding] = await client.embed(['q'], { dense: true, multiVector: false });

    expect(String(fetchMock.mock.calls[0][0])).toBe('http://bge/embed');
    expect(JSON.parse(fetchMock.mock.calls[0][1]!.body as string)).toEqual({
      texts: ['q'],
      return_dense: true,
      return_colbert_vecs: false,
    });
    expect(embedding.dense![0]).toBeCloseTo(0.6);
    expect(embedding.multiVector).toBeUndefined();
  });

  it('rejects wrong dimensions, missing vectors and HTTP errors', async () => {
    const make = (response: Response) =>
      new BgeM3Client({ baseUrl: 'http://bge', timeoutMs: 1000, expectedDimension: 2, fetch: async () => response });

    await expect(make(okResponse({ dense_vecs: [[1, 2, 3]] })).embed(['q'], { dense: true, multiVector: false })).rejects.toThrow(/dimension/);
    await expect(make(okResponse({ dense_vecs: [[1, 2]] })).embed(['q'], { dense: true, multiVector: true })).rejects.toThrow(/multi-vectors/);
    await expect(make(new Response('', { status: 503 })).embed(['q'], { dense: true, multiVector: false })).rejects.toThrow(/503/);
  });
});

describe('toOrTsQuery', () => {
  it('keeps only word tokens so tsquery operators cannot be injected', () => {
    expect(toOrTsQuery("Vertriebsleiter ZF & !x | ISO-9001 ':*")).toBe('vertriebsleiter | zf | x | iso | 9001');
    expect(toOrTsQuery('  !&| ')).toBe('');
  });
});

describe('contactTypeTables', () => {
  it('derives table names and rejects unsafe identifiers', () => {
    expect(contactTypeTables()).toEqual({
      table: 'contact_types',
      embeddingColumn: 'embedding_qwen3_cleaned',
      multiVectorTable: 'contact_types_multivectors',
    });
    expect(() => contactTypeTables('contact_types; DROP TABLE x')).toThrow(/Invalid SQL identifier/);
    expect(() => contactTypeTables('contact_types', 'Embedding')).toThrow(/Invalid SQL identifier/);
  });
});

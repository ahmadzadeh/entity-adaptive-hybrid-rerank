import pg from 'pg';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { contactTypeTables, toPgVector } from '../../src/retrieval/contact-types';
import { PgContactTypeDenseRetriever } from '../../src/retrieval/pg-contact-type-dense-retriever';
import { PgLexicalRetriever } from '../../src/retrieval/pg-lexical-retriever';
import { PgMultiVectorRepository } from '../../src/retrieval/pg-multivector-repository';
import { dotProduct, l2Normalize } from '../../src/scoring/vector-math';

const connectionString = process.env.TEST_DATABASE_URL;
// Throwaway schema in the existing pgvector database, so the shared contact_types table is never touched.
const SCHEMA = `rag_test_${process.pid}`;
const tables = contactTypeTables('contact_types', 'embedding_qwen3_cleaned');

const rows = [
  { name: 'Account Manager for Bosch', dense: l2Normalize([1, 0.3, 0, 0]) },
  { name: 'Account Manager for ZF', dense: l2Normalize([1, 0, 0.25, 0]) },
  { name: 'Astemo_Account_Manager_1', dense: l2Normalize([0.1, 0, 0, 1]) },
  { name: 'Director Quality', dense: null },
  { name: 'TE_Account_Manager_1', dense: null },
  { name: 'ZFLifetec_Account_Manager_1', dense: null },
  { name: 'Technical Director', dense: null },
];

describe.skipIf(!connectionString)('Postgres contact type adapters', () => {
  let pool: pg.Pool;
  const ids = new Map<string, number>();

  beforeAll(async () => {
    pool = new pg.Pool({ connectionString, options: `-c search_path=${SCHEMA},public` });
    await pool.query(`CREATE SCHEMA ${SCHEMA}`);
    await pool.query(`
      CREATE TABLE ${tables.table} (
        id integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        name text NOT NULL UNIQUE,
        occurrences integer NOT NULL,
        ${tables.embeddingColumn} vector(4)
      );
      CREATE TABLE ${tables.multiVectorTable} (
        contact_type_id integer PRIMARY KEY REFERENCES ${tables.table} (id) ON DELETE CASCADE,
        token_count integer NOT NULL, dim integer NOT NULL, vectors real[] NOT NULL
      );`);
    for (const [i, row] of rows.entries()) {
      const { rows: inserted } = await pool.query<{ id: number }>(
        `INSERT INTO ${tables.table} (name, occurrences, ${tables.embeddingColumn}) VALUES ($1, $2, $3::vector) RETURNING id`,
        [row.name, 100 - i, row.dense && toPgVector(row.dense)],
      );
      ids.set(row.name, inserted[0].id);
    }
  });

  afterAll(async () => {
    await pool?.query(`DROP SCHEMA IF EXISTS ${SCHEMA} CASCADE`);
    await pool?.end();
  });

  it('returns cosine similarity and skips rows without a vector', async () => {
    const retriever = new PgContactTypeDenseRetriever(pool, tables);
    const query = l2Normalize([1, 0.05, 0.1, 0]);
    const hits = await retriever.search(query, 10);

    expect(hits.map(h => h.text)).toEqual(['Account Manager for ZF', 'Account Manager for Bosch', 'Astemo_Account_Manager_1']);
    for (const hit of hits) {
      const row = rows.find(r => r.name === hit.text)!;
      expect(hit.id).toBe(String(ids.get(row.name)));
      expect(hit.rawDenseScore).toBeCloseTo(dotProduct(query, row.dense!), 5);
      expect(hit.metadata).toHaveProperty('occurrences');
    }

    const byIds = await retriever.scoreByIds(query, [String(ids.get('Astemo_Account_Manager_1'))]);
    expect(byIds.map(h => h.text)).toEqual(['Astemo_Account_Manager_1']);
  });

  it('round-trips multi-vectors keyed by contact type id', async () => {
    const repository = new PgMultiVectorRepository(pool, tables);
    const id = ids.get('Account Manager for Bosch')!;
    const tokens = [l2Normalize([1, 0, 0, 0]), l2Normalize([0, 1, 1, 0])];
    await repository.upsert(id, tokens);

    const loaded = await repository.load([String(id), '999999']);
    expect(loaded.has('999999')).toBe(false);
    loaded.get(String(id))!.flat().forEach((value, i) => expect(value).toBeCloseTo(tokens.flat()[i], 5));
  });

  it('finds names by token, including underscore-separated labels', async () => {
    const lexical = new PgLexicalRetriever(pool, tables);

    expect((await lexical.search('Vertriebsleiter Bosch', 10)).map(h => h.text)).toEqual(['Account Manager for Bosch']);
    expect((await lexical.search('Astemo', 10)).map(h => h.text)).toEqual(['Astemo_Account_Manager_1']);
    expect(await lexical.search("'; DROP TABLE x; --", 10)).toEqual([]);
  });

  it('matches short acronyms as whole tokens and compound or misspelled company names', async () => {
    const lexical = new PgLexicalRetriever(pool, tables);
    const names = async (query: string) => (await lexical.search(query, 10)).map(h => h.text);

    // TE must not match inside "Technical".
    expect(await names('TE')).toEqual(['TE_Account_Manager_1']);
    // Tokens are OR-ed, so other ZF names match too, ranked below the full match.
    expect(await names('ZF Lifetec')).toEqual(['ZFLifetec_Account_Manager_1', 'Account Manager for ZF']);
    expect(await names('ZFLifetec')).toEqual(['ZFLifetec_Account_Manager_1', 'Account Manager for ZF']);
    const hasTrgm = (await pool.query(`SELECT 1 FROM pg_extension WHERE extname = 'pg_trgm'`)).rowCount;
    if (hasTrgm) expect(await names('Lifetech')).toEqual(['ZFLifetec_Account_Manager_1']);
  });
});

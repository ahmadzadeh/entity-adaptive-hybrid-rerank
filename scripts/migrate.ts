import { loadEnv } from '../src/env';
import { createInfrastructure } from '../src/infrastructure';
import { NAME_TSVECTOR_SQL } from '../src/retrieval/pg-lexical-retriever';

const env = loadEnv();
const infrastructure = createInfrastructure(env);
const { table, embeddingColumn, multiVectorTable } = infrastructure.tables;

try {
  // Dense vectors are reused from contact_search; this only adds the multi-vector table and a name index.
  const { rows } = await infrastructure.pool.query<{ filled: string; total: string }>(
    `SELECT count(${embeddingColumn}) AS filled, count(*) AS total FROM ${table}`,
  );
  console.log(`${table}.${embeddingColumn}: ${rows[0].filled}/${rows[0].total} contact types have stored vectors`);

  await infrastructure.pool.query(`
    CREATE TABLE IF NOT EXISTS ${multiVectorTable} (
      contact_type_id integer PRIMARY KEY REFERENCES ${table} (id) ON DELETE CASCADE,
      token_count     integer NOT NULL CHECK (token_count > 0),
      dim             integer NOT NULL CHECK (dim > 0),
      vectors         real[]  NOT NULL,
      CHECK (cardinality(vectors) = token_count * dim)
    );

    -- The expression changed to split compound names (ZFLifetec -> ZF Lifetec), so the old index is replaced.
    DROP INDEX IF EXISTS ${table}_name_tsv_idx;
    CREATE INDEX IF NOT EXISTS ${table}_name_norm_tsv_idx ON ${table} USING gin (${NAME_TSVECTOR_SQL});
  `);
  console.log(`Migrated ${multiVectorTable} and ${table}_name_norm_tsv_idx`);

  // Fuzzy name matching needs pg_trgm; without it, lexical retrieval uses full-text search only.
  try {
    await infrastructure.pool.query('CREATE EXTENSION IF NOT EXISTS pg_trgm');
    console.log('pg_trgm is available for fuzzy name matching');
  } catch (error) {
    console.warn(`pg_trgm unavailable, fuzzy name matching disabled: ${(error as Error).message}`);
  }
} finally {
  await infrastructure.close();
}

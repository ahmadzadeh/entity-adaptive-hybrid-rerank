import { parseArgs } from 'node:util';
import { formatEntityLabel } from '../src/embeddings/short-label-embedder';
import { loadEnv } from '../src/env';
import { createInfrastructure, QWEN_EMBEDDING_COLUMN } from '../src/infrastructure';
import { toPgVector } from '../src/retrieval/contact-types';

const BATCH_SIZE = 32;

const { values: args } = parseArgs({ options: { all: { type: 'boolean', default: false } } });

const env = loadEnv();
const infrastructure = createInfrastructure(env);
const { table } = infrastructure.tables;

try {
  // Documents are embedded without the query instruction, as the Qwen3-Embedding model card prescribes.
  await infrastructure.pool.query(
    `ALTER TABLE ${table} ADD COLUMN IF NOT EXISTS ${QWEN_EMBEDDING_COLUMN} vector(${env.QWEN_EMBEDDING_DIMENSION})`,
  );
  const { rows } = await infrastructure.pool.query<{ id: number; name: string }>(
    `SELECT id, name FROM ${table} WHERE $1 OR ${QWEN_EMBEDDING_COLUMN} IS NULL ORDER BY id`,
    [args.all],
  );
  console.log(`${rows.length} contact types need Qwen3-Embedding-0.6B vectors`);

  for (let offset = 0; offset < rows.length; offset += BATCH_SIZE) {
    const batch = rows.slice(offset, offset + BATCH_SIZE);
    const embeddings = await infrastructure.qwen.plainEmbedder.embed(
      batch.map(row => formatEntityLabel(row.name)),
      { dense: true, multiVector: false },
    );
    for (const [i, row] of batch.entries()) {
      await infrastructure.pool.query(
        `UPDATE ${table} SET ${QWEN_EMBEDDING_COLUMN} = $1::vector WHERE id = $2`,
        [toPgVector(embeddings[i].dense!), row.id],
      );
    }
    console.log(`Embedded ${Math.min(offset + BATCH_SIZE, rows.length)}/${rows.length}`);
  }
} finally {
  await infrastructure.close();
}

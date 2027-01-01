import { parseArgs } from 'node:util';
import { formatEntityLabel } from '../src/embeddings/short-label-embedder';
import { loadEnv } from '../src/env';
import { createInfrastructure } from '../src/infrastructure';

const BATCH_SIZE = 32;

const { values: args } = parseArgs({ options: { all: { type: 'boolean', default: false } } });

const env = loadEnv();
const infrastructure = createInfrastructure(env);
const { table, multiVectorTable } = infrastructure.tables;

try {
  // Only BGE-M3 token vectors are computed; dense vectors already exist in contact_types.
  const { rows } = await infrastructure.pool.query<{ id: number; name: string }>(
    `SELECT c.id, c.name FROM ${table} c
     LEFT JOIN ${multiVectorTable} m ON m.contact_type_id = c.id
     WHERE $1 OR m.contact_type_id IS NULL
     ORDER BY c.id`,
    [args.all],
  );
  console.log(`${rows.length} contact types need BGE-M3 multi-vectors`);

  for (let offset = 0; offset < rows.length; offset += BATCH_SIZE) {
    const batch = rows.slice(offset, offset + BATCH_SIZE);
    const embeddings = await infrastructure.multiVectorEmbedder.embed(
      batch.map(row => formatEntityLabel(row.name)),
      { dense: false, multiVector: true },
    );
    for (const [i, row] of batch.entries()) {
      await infrastructure.multiVectorRepository.upsert(row.id, embeddings[i].multiVector!);
    }
    console.log(`Embedded ${Math.min(offset + BATCH_SIZE, rows.length)}/${rows.length}`);
  }
} finally {
  await infrastructure.close();
}

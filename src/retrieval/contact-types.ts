const IDENTIFIER = /^[a-z_][a-z0-9_]*$/;

/** Existing contact_types table (from Embedding/gemma4/contact_search) plus the multi-vector table this project adds. */
export interface ContactTypeTables {
  table: string;
  embeddingColumn: string;
  multiVectorTable: string;
}

export function contactTypeTables(table = 'contact_types', embeddingColumn = 'embedding_qwen3_cleaned'): ContactTypeTables {
  const tables = { table, embeddingColumn, multiVectorTable: `${table}_multivectors` };
  for (const name of Object.values(tables)) {
    // Identifiers cannot be bound as query parameters, so only plain lowercase names are accepted.
    if (!IDENTIFIER.test(name)) throw new Error(`Invalid SQL identifier: ${name}`);
  }
  return tables;
}

export function toPgVector(vector: readonly number[]): string {
  return `[${vector.join(',')}]`;
}

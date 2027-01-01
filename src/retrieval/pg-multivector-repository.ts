import type { Pool } from 'pg';
import type { ContactTypeTables } from './contact-types';
import type { MultiVectorRepository } from './types';

interface MultiVectorRow {
  contact_type_id: number;
  token_count: number;
  dim: number;
  vectors: number[];
}

/** Each contact type's token vectors as one flattened real[] (token_count x dim). */
export class PgMultiVectorRepository implements MultiVectorRepository {
  constructor(
    private readonly pool: Pool,
    private readonly tables: ContactTypeTables,
  ) {}

  async load(ids: string[]): Promise<Map<string, number[][]>> {
    const result = new Map<string, number[][]>();
    if (ids.length === 0) return result;

    const { rows } = await this.pool.query<MultiVectorRow>(
      `SELECT contact_type_id, token_count, dim, vectors
       FROM ${this.tables.multiVectorTable} WHERE contact_type_id = ANY($1::int[])`,
      [ids.map(Number)],
    );
    for (const row of rows) {
      if (row.vectors.length !== row.token_count * row.dim) {
        throw new Error(
          `Corrupt multi-vector for ${row.contact_type_id}: ${row.vectors.length} != ${row.token_count}x${row.dim}`,
        );
      }
      const tokens: number[][] = [];
      for (let t = 0; t < row.token_count; t++) {
        tokens.push(row.vectors.slice(t * row.dim, (t + 1) * row.dim));
      }
      result.set(String(row.contact_type_id), tokens);
    }
    return result;
  }

  async upsert(contactTypeId: number, tokenVectors: number[][]): Promise<void> {
    if (tokenVectors.length === 0) throw new Error(`Empty multi-vector for ${contactTypeId}`);
    const dim = tokenVectors[0].length;
    if (tokenVectors.some(v => v.length !== dim)) throw new Error(`Inconsistent token dimensions for ${contactTypeId}`);

    await this.pool.query(
      `INSERT INTO ${this.tables.multiVectorTable} (contact_type_id, token_count, dim, vectors)
       VALUES ($1, $2, $3, $4::real[])
       ON CONFLICT (contact_type_id) DO UPDATE
       SET token_count = EXCLUDED.token_count, dim = EXCLUDED.dim, vectors = EXCLUDED.vectors`,
      [contactTypeId, tokenVectors.length, dim, tokenVectors.flat()],
    );
  }
}

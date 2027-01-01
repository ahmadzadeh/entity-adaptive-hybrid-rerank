import type { Pool } from 'pg';
import { toPgVector, type ContactTypeTables } from './contact-types';
import type { DenseHit, DenseRetriever } from './types';

interface ContactTypeRow {
  id: number;
  name: string;
  occurrences: number;
  score: number;
}

/** Cosine similarity (1 - cosine distance) over vectors already stored by contact_search, using its SQL. */
export class PgContactTypeDenseRetriever implements DenseRetriever {
  constructor(
    private readonly pool: Pool,
    private readonly tables: ContactTypeTables,
  ) {}

  async search(queryVector: number[], topK: number): Promise<DenseHit[]> {
    const { table, embeddingColumn: col } = this.tables;
    const { rows } = await this.pool.query<ContactTypeRow>(
      `SELECT id, name, occurrences, 1 - (${col} <=> $1::vector) AS score
       FROM ${table} WHERE ${col} IS NOT NULL
       ORDER BY ${col} <=> $1::vector, name LIMIT $2`,
      [toPgVector(queryVector), topK],
    );
    return rows.map(toHit);
  }

  async scoreByIds(queryVector: number[], ids: string[]): Promise<DenseHit[]> {
    if (ids.length === 0) return [];
    const { table, embeddingColumn: col } = this.tables;
    const { rows } = await this.pool.query<ContactTypeRow>(
      `SELECT id, name, occurrences, 1 - (${col} <=> $1::vector) AS score
       FROM ${table} WHERE ${col} IS NOT NULL AND id = ANY($2::int[])`,
      [toPgVector(queryVector), ids.map(Number)],
    );
    return rows.map(toHit);
  }
}

function toHit(row: ContactTypeRow): DenseHit {
  return {
    id: String(row.id),
    text: row.name,
    rawDenseScore: Number(row.score),
    metadata: { occurrences: row.occurrences },
  };
}

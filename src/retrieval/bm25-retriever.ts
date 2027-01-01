import type { Pool } from 'pg';
import { formatEntityLabel } from '../embeddings/short-label-embedder';
import type { ContactTypeTables } from './contact-types';
import type { Bm25Retriever, LexicalHit } from './types';

/** Lowercased letter/digit tokens after formatEntityLabel, so ZFLifetec_RnD -> zf, lifetec, rnd. */
export function bm25Tokens(text: string): string[] {
  return formatEntityLabel(text).toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
}

// Legal forms say nothing about which company is meant, but would match every "... AG" name.
const LEGAL_FORMS = new Set(['ag', 'gmbh', 'se', 'kg', 'co', 'inc', 'ltd', 'llc', 'corp', 'plc', 'sa', 'nv', 'bv', 'spa']);

/** Okapi BM25 with Lucene's non-negative IDF for every document that contains a query token. */
function scoreDocuments(
  query: string,
  documents: readonly { id: string; text: string }[],
  { k1 = 1.2, b = 0.75 } = {},
) {
  const allTokens = [...new Set(bm25Tokens(query))];
  const meaningful = allTokens.filter(token => !LEGAL_FORMS.has(token));
  const queryTokens = meaningful.length ? meaningful : allTokens;
  if (queryTokens.length === 0 || documents.length === 0) return [];
  const docs = documents.map(document => ({ ...document, tokens: bm25Tokens(document.text) }));
  const averageLength = docs.reduce((sum, doc) => sum + doc.tokens.length, 0) / docs.length || 1;
  const idf = new Map(
    queryTokens.map(token => {
      const containing = docs.filter(doc => doc.tokens.includes(token)).length;
      return [token, Math.log(1 + (docs.length - containing + 0.5) / (containing + 0.5))];
    }),
  );

  return docs
    .map(doc => {
      let score = 0;
      let matched = 0;
      for (const token of queryTokens) {
        const tf = doc.tokens.filter(t => t === token).length;
        if (tf === 0) continue;
        matched++;
        score += (idf.get(token)! * tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * doc.tokens.length) / averageLength));
      }
      return { hit: { id: doc.id, text: doc.text, lexicalScore: score }, matchesAll: matched === queryTokens.length };
    })
    .filter(({ hit }) => hit.lexicalScore > 0);
}

/** BM25 per document id; names without any query token are absent. */
export function bm25Scores(query: string, documents: readonly { id: string; text: string }[]): Map<string, number> {
  return new Map(scoreDocuments(query, documents).map(({ hit }) => [hit.id, hit.lexicalScore]));
}

/** Ranked BM25 hits; when some names contain every query token (ZF + Lifetec), only those are returned. */
export function rankBm25(
  query: string,
  documents: readonly { id: string; text: string }[],
  limit: number,
  parameters?: { k1?: number; b?: number },
): LexicalHit[] {
  const scored = scoreDocuments(query, documents, parameters);
  const complete = scored.filter(s => s.matchesAll);
  return (complete.length ? complete : scored)
    .map(s => s.hit)
    .sort((a, c) => c.lexicalScore - a.lexicalScore || a.text.localeCompare(c.text))
    .slice(0, limit);
}

/** BM25 over all contact type names; the table is small enough to rank in memory per query. */
export class PgBm25Retriever implements Bm25Retriever {
  constructor(
    private readonly pool: Pool,
    private readonly tables: ContactTypeTables,
  ) {}

  async search(query: string, limit: number): Promise<LexicalHit[]> {
    return rankBm25(query, await this.#documents(), limit);
  }

  async scoreAll(query: string): Promise<Map<string, number>> {
    return bm25Scores(query, await this.#documents());
  }

  async #documents() {
    const { rows } = await this.pool.query<{ id: number; name: string }>(`SELECT id, name FROM ${this.tables.table}`);
    return rows.map(row => ({ id: String(row.id), text: row.name }));
  }
}

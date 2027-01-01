import type { Pool } from 'pg';
import { formatEntityLabel } from '../embeddings/short-label-embedder';
import type { ContactTypeTables } from './contact-types';
import type { LexicalHit, LexicalRetriever } from './types';

/** SQL counterpart of formatEntityLabel: underscores to spaces, ZFLifetec -> ZF Lifetec. */
export const NORMALIZED_NAME_SQL = String.raw`regexp_replace(replace(name, '_', ' '), '([[:upper:]]{2,})(?=[[:upper:]][[:lower:]])', '\1 ', 'g')`;
/** Must match the GIN index created by scripts/migrate.ts. */
export const NAME_TSVECTOR_SQL = `to_tsvector('simple', ${NORMALIZED_NAME_SQL})`;

/** pg_trgm word_similarity a query token needs to count as a fuzzy match (ZFLifetech -> ZFLifetec). */
export const FUZZY_THRESHOLD = 0.6;
/** Shorter tokens (TE, ZF) only match as whole tokens; trigrams on them would hit unrelated names. */
const MIN_FUZZY_TOKEN_LENGTH = 4;
const UNDEFINED_FUNCTION = '42883';

/**
 * Whole-token full-text search over normalized names ('simple' configuration, tokens OR-ed),
 * plus pg_trgm fuzzy matching of longer tokens for compound and misspelled company names.
 * Falls back to full-text search alone when pg_trgm is not installed.
 */
export class PgLexicalRetriever implements LexicalRetriever {
  #fuzzyAvailable = true;

  constructor(
    private readonly pool: Pool,
    private readonly tables: ContactTypeTables,
  ) {}

  async search(query: string, limit: number): Promise<LexicalHit[]> {
    const tsQuery = toOrTsQuery(formatEntityLabel(query));
    const fuzzyTokens = this.#fuzzyAvailable ? toFuzzyTokens(query) : [];
    if (!tsQuery && fuzzyTokens.length === 0) return [];
    try {
      return await this.#search(tsQuery, fuzzyTokens, limit);
    } catch (error) {
      if ((error as { code?: string }).code !== UNDEFINED_FUNCTION || fuzzyTokens.length === 0) throw error;
      this.#fuzzyAvailable = false;
      return tsQuery ? this.#search(tsQuery, [], limit) : [];
    }
  }

  async #search(tsQuery: string, fuzzyTokens: string[], limit: number): Promise<LexicalHit[]> {
    const fuzzy = fuzzyTokens.length
      ? `(SELECT max(greatest(word_similarity(t, lower(${NORMALIZED_NAME_SQL})),
                              word_similarity(t, regexp_replace(lower(name), '[^[:alnum:]]+', '', 'g'))))
          FROM unnest($4::text[]) t)`
      : '0';
    // to_tsquery('') matches nothing, so fuzzy-only queries still work.
    const { rows } = await this.pool.query<{ id: number; name: string; rank: number }>(
      `SELECT id, name, ts_rank(vec, q) + CASE WHEN fuzzy >= $3::float8 THEN fuzzy ELSE 0 END AS rank
       FROM (SELECT id, name, ${NAME_TSVECTOR_SQL} AS vec, coalesce(${fuzzy}, 0)::float8 AS fuzzy FROM ${this.tables.table}) c,
            to_tsquery('simple', $1) q
       WHERE vec @@ q OR fuzzy >= $3::float8
       ORDER BY rank DESC, name
       LIMIT $2`,
      [tsQuery, limit, FUZZY_THRESHOLD, ...(fuzzyTokens.length ? [fuzzyTokens] : [])],
    );
    return rows.map(row => ({ id: String(row.id), text: row.name, lexicalScore: Number(row.rank) }));
  }
}

// Keeps only letter/digit tokens so user input cannot inject tsquery operators.
export function toOrTsQuery(query: string): string {
  const tokens = query.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  return [...new Set(tokens)].join(' | ');
}

/** Lowercased tokens, both as typed (zflifetech) and split (lifetech), long enough for trigram matching. */
export function toFuzzyTokens(query: string): string[] {
  const tokens = `${query} ${formatEntityLabel(query)}`.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  return [...new Set(tokens)].filter(token => token.length >= MIN_FUZZY_TOKEN_LENGTH);
}

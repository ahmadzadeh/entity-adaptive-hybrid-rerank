export interface DenseHit {
  id: string;
  text: string;
  /** Raw similarity on the provider-independent scale (cosine similarity for normalized vectors). */
  rawDenseScore: number;
  metadata?: Record<string, unknown>;
}

export interface DenseRetriever {
  search(queryVector: number[], topK: number): Promise<DenseHit[]>;
  /** Dense scores for specific documents, used for candidates recovered by lexical retrieval. */
  scoreByIds(queryVector: number[], ids: string[]): Promise<DenseHit[]>;
}

export interface LexicalHit {
  id: string;
  text: string;
  lexicalScore: number;
}

export interface LexicalRetriever {
  search(query: string, limit: number): Promise<LexicalHit[]>;
}

export interface Bm25Retriever extends LexicalRetriever {
  /** BM25 per contact type id; names without any query token are absent. */
  scoreAll(query: string): Promise<Map<string, number>>;
}

export interface CrossEncoderReranker {
  /** Relevance scores in [0, 1], in input order. Not calibrated across queries. */
  score(query: string, hits: readonly { text: string }[], options?: { abortSignal?: AbortSignal }): Promise<number[]>;
}

export interface MultiVectorRepository {
  /** Precomputed, L2-normalized token vectors. Missing documents are absent from the map. */
  load(ids: string[]): Promise<Map<string, number[][]>>;
}

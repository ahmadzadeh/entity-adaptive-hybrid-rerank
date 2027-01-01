# Entity-Adaptive Hybrid Rerank: Architecture

Entity-adaptive hybrid reranking for short multilingual business texts. The workflow uses dense retrieval for every query. It reranks only when the query names a specific company or certification (for example TE, ZF, ZFLifetec), using either BGE-M3 multi-vector (ColBERT-style MaxSim) scoring or the `bge-reranker-v2-m3` cross-encoder (`rerankerMode`). Queries with domain-specific terms but no named entity stay on dense similarity, which handles them better.

The corpus is the existing `contact_types` table owned by `Embedding/gemma4/contact_search` (database `embeddings`, container `pgvector-pgvector-1`). This project only adds data to it and never rewrites names, occurrences or stored vectors.

- **Dense vectors are reused.** Retrieval reads the stored `embedding_<DENSE_MODEL>[_cleaned]` column; the default is `embedding_azure_ada_cleaned` (1536 dims), with queries embedded through the OpenAI embedding model. `DENSE_MODEL=qwen3` (or another short-label model) restores the earlier local-model setup.
  - Queries are embedded with the same offline `short-label-embeddings:<model>` image that `contact_search` uses, including its `clean_label` step for cleaned columns.
- **Multi-vectors are new.** No ColBERT data existed, so BGE-M3 token vectors are computed once into `contact_types_multivectors`.

## Workflow `entity-adaptive-hybrid-rerank`

```mermaid
flowchart TD
  A[classify-query<br/>decision model via Mastra Classifier] --> B[calculate-retrieval-strategy<br/>entityScore, domainTermScore, strategy, weights]
  B --> C[dense-retrieval<br/>embed query, contact_types top-K or top-N, lexical and fuzzy name recall]
  C -->|HYBRID, multi-vector| H
  C -->|HYBRID, cross-encoder| X
  C -->|DENSE_ONLY| D[dense-ranking]
  subgraph H [hybrid-scoring nested workflow]
    H1[multi-vector-scoring<br/>load stored token vectors, MaxSim] --> H2[normalize-scores] --> H3[linear-score-fusion]
  end
  subgraph X [cross-encoder-scoring nested workflow]
    X1[cross-encoder-reranking<br/>dense head plus lexical matches] --> X2[cross-encoder-fusion<br/>normalize, fuse, relative cutoff]
  end
  H --> E[aggregate-results<br/>top-K, diagnostics, logs]
  X --> E
  D --> E
```

- Orchestration is deterministic and uses only `createWorkflow`, `createStep` and `.branch()`. No LLM agent is involved.
- The three branch conditions are mutually exclusive, and all branches return `rankedOutputSchema`. Every strategy therefore produces the same `RetrievalResult` shape.
- Each step adds to the pipeline context: `fallbackReasons`, `timingsMs` and `retrievalStats`. This context becomes `diagnostics`.

## Strategy and fusion

| Quantity | Definition |
| --- | --- |
| `entityScore` | `max(P(company=named_entity), P(certification=named_entity))`. A refusal counts as 0. Without a probability distribution, the hard choice is used as 0 or 1. |
| `domainTermScore` | `P(special_term=specific_term)`. Reported in results and diagnostics only; it never triggers reranking. |
| strategy | `LEXICAL_ONLY` if `P(query_scope=entity_only) >= entityOnlyThreshold` (the query is only a name, such as `Schaeffler`, `ZF Lifetec` or `IATF 16949`) and a BM25 retriever is configured. Otherwise `HYBRID` if `entityScore >= entityThreshold`, otherwise `DENSE_ONLY`. Generic references and domain-specific terms never trigger hybrid retrieval. |
| weights | HYBRID: `rerank = maxMultiVectorWeight * entityScore`, assigned to `multiVector` or `crossEncoder` by `rerankerMode`; `dense = 1 - rerank`. DENSE_ONLY: `{1, 0}`. |
| `finalScore` | `dense * normalizedDense + rerank * normalizedRerankScore`. Linear fusion keeps the score magnitudes; this is not RRF. |

The entity score is used only for routing. It never filters documents.

### Entity names

- Multi-vector and cross-encoder input goes through `formatEntityLabel`: underscores become spaces and a leading acronym is split from a capitalized word (`ZFLifetec_Account_Manager_1` becomes `ZF Lifetec Account Manager 1`). Mixed-case words such as `RnD` stay intact. Dense input keeps `cleanLabel`, because the stored OpenAI embedding vectors were built with it.
- BGE-M3 token vectors exclude the trailing `</s>` token. Unlike FlagEmbedding, which keeps it, this stops one shared vector from matching every document and diluting short tokens such as `TE` or `ZF` in MaxSim.
- Lexical recall (on by default for HYBRID) combines whole-token full-text search over normalized names, so `TE` does not match inside `Technical`, with `pg_trgm` `word_similarity` (threshold 0.6) for tokens of 4 or more characters. The fuzzy match catches spelling variants such as `ZFLifetech` for `ZFLifetec`. Without `pg_trgm`, only full-text search is used.

### Cross-encoder fusion

- Only the dense head (`max(topK, 30)` candidates) and every lexical match are reranked, because cross-encoder inference runs once per pair. Candidates outside that set are not ranked in this branch.
- Sigmoid scores are not on the cosine scale and are often tiny (0.02 against 0.002). With `fixed-range` normalization they are divided by the top score instead. `min-max` and `identity` behave as for the other signals.
- `rerankMinRelativeScore` drops candidates scoring below that fraction of the top cross-encoder score; the best candidate always stays. The default 0.05 comes from the labeled entity queries, where other companies' labels mostly scored below 5% of the top score.
- `LEXICAL_ONLY` (step `bm25-ranking`) skips the OpenAI embedding, multi-vectors and the cross-encoder. It ranks contact type names with Okapi BM25 (MiniSearch, k1 1.2, b 0.75, BM25+ delta 0) over `formatEntityLabel` tokens, ignores legal forms such as AG or GmbH, and returns only names containing every query token when any exist. `finalScore` is BM25 divided by the top BM25 score. If no name matches, the step falls back to dense-only ranking with `bm25-no-match`.

## Modules

Each module can be replaced on its own; the workflow depends only on these interfaces.

| Concern | Interface | Default implementation |
| --- | --- | --- |
| Classification | `QueryClassifier` (Mastra `Classifier`) | `SystemOneDecisionModel`, a small `DecisionModelV4` adapter. It posts the spec's `{ model, state, questions }` request to `{LLM_BASE_URL}/v1/systemone` and authenticates with `LLM_API_KEY`, sent in the `LLM_API_KEY_HEADER` header. The default deployment is `aimodel-decision-1.1-SwedenCentral-Dev-PRD`, which serves Microsoft-Decision-1.1. Per-question confidence is kept in `providerMetadata` ([src/classification](../src/classification)). |
| Embeddings | `TextEmbedder` | `CompositeEmbedder`: dense vectors from `ShortLabelEmbedder` (`docker run short-label-embeddings:<model> --vectors --stdin`), multi-vectors from `BgeM3Client` (HTTP `POST /embed`). Both run in parallel, with L2-normalization and dimension checks. |
| Dense search | `DenseRetriever` | `PgContactTypeDenseRetriever`: `1 - (embedding_qwen3_cleaned <=> q)` over `contact_types`, the same SQL as `contact_search/app.py` |
| Multi-vectors | `MultiVectorRepository` | `PgMultiVectorRepository`: `contact_types_multivectors`, keyed by `contact_types.id` (`ON DELETE CASCADE`), one flattened `real[]` per contact type |
| Lexical | `LexicalRetriever` | `PgLexicalRetriever`: `to_tsvector('simple', normalized name)` with OR-ed tokens (GIN expression index) plus `pg_trgm` fuzzy matching |
| Cross-encoder | `CrossEncoderReranker` | `BgeRerankerClient`: `POST /rerank` on [bge-m3/reranker.py](../bge-m3/reranker.py) |
| Normalization | `ScoreNormalizer` | `identity`, `min-max`, `fixed-range` ([-1, 1] mapped to [0, 1]) |
| Scoring | pure functions | `maxSim`, `calculateWeights`, `fuseScores`, `rankHybrid`, `rankDenseOnly` |

The dependencies are injected through `createEntityAdaptiveHybridRerankWorkflow(deps)`. [src/mastra/index.ts](../src/mastra/index.ts) wires the production implementations. The tests wire in-memory fakes and `Experimental_DecisionMockModelV4`.

### Score semantics

- The dense score is computed in SQL as `1 - cosine_distance`, which is raw cosine similarity. The Postgres adapter test checks it against a dot product computed in TypeScript.
- MaxSim over L2-normalized token vectors also lies in [-1, 1]. Fixed-range normalization therefore gives both signals the same range and direction.
- A shared range does not mean the two score distributions are comparable. Calibrate with `npm run eval -- --sweep`.
- When the hybrid branch runs, a candidate that has no stored multi-vector uses its normalized dense score in place of the multi-vector score. This means it is neither boosted nor penalized.

## Fallbacks

| Failure | Behavior | `diagnostics.fallbackReason` prefix |
| --- | --- | --- |
| Decision model timeout (`decisionModelTimeoutMs`) | DENSE_ONLY | `classification-timeout` |
| Decision model error or invalid response | DENSE_ONLY | `classification-failed` |
| Query multi-vector embedding fails | DENSE_ONLY; dense embedding retried alone | `query-multivector-embedding-failed` |
| Multi-vector load fails, or no candidate has a valid multi-vector (missing, wrong dimension, NaN) | dense-only ranking of the candidates | `multi-vector-scoring-failed` |
| Cross-encoder fails, times out or is not configured | dense-only ranking of the candidates | `cross-encoder-reranking-failed` |
| Normalization fails | dense-only ranking | `normalization-failed` |
| Lexical retrieval fails | continues with dense candidates | `lexical-retrieval-failed` |

`diagnostics.requestedStrategy` and `diagnostics.effectiveStrategy` record whether a fallback happened. If dense retrieval itself fails, the run fails, because there is nothing left to fall back to.

## Configuration

`AdaptiveRetrievalConfig` ([src/config.ts](../src/config.ts)) can be overridden per run through `inputData.config`, and every value is validated with Zod.

The defaults come from the eval sweep but are not production-tuned: threshold 0.50, name-only threshold (`entityOnlyThreshold`) 0.50, max rerank weight (`maxMultiVectorWeight`, used for both rerankers) 0.75, 100 candidates, top-K 10, `fixed-range` normalization, 2000 ms classifier timeout, lexical retrieval on, `rerankerMode` `multi-vector`, `rerankMinRelativeScore` 0.05.

Infrastructure settings come from environment variables; see [.env.example](../.env.example).

## Data and operations

- Run `npm run bge-m3`, then `npm run migrate`, then `npm run embed`.
  - `npm run bge-m3` starts [bge-m3/server.py](../bge-m3/server.py), a local process run with `uv` (not a container). It loads `BAAI/bge-m3` on CPU and serves `POST /embed` on port 8000, computing dense and ColBERT vectors like FlagEmbedding, except that ColBERT vectors exclude `</s>`. The first start downloads about 2.3 GB of model weights.
  - The migration adds no columns: it reports how many rows have the configured dense vector, creates the `contact_types_multivectors` table, replaces its own GIN name index with one over normalized names, and installs `pg_trgm` when available.
  - `npm run embed` computes BGE-M3 multi-vectors from `formatEntityLabel(name)` only for contact types that don't have one yet; `--all` recomputes every row. Rerun it with `--all` after changing the label preprocessing or the token extraction. Queries only load the stored vectors.
  - When `contact_search`'s loader deletes a contact type, its multi-vector is deleted by the cascade.
  - Mastra's storage tables are kept in a separate `mastra` schema.
- Query latency: each dense query embedding starts a `docker run` that loads the model, about 7.5 s cold on this machine for qwen3. This is the same approach `contact_search` uses. For production, serve the dense model behind a long-running HTTP endpoint, the same way BGE-M3 is served.
- Run `npm run dev` to start the self-hosted Mastra server and Studio.
  - The search UI is at `http://localhost:4111/search`. It is served from [src/mastra/public](../src/mastra/public) by custom server routes ([ui-routes.ts](../src/mastra/ui-routes.ts)) and uses `contact_search`'s stylesheet.
  - For each run, the UI shows a collapsible routing card (entity score, the decision model's answers, and weights) and two pipeline tabs. Each tab has an "Embedding Only" baseline card and an adaptive card (the "Qwen3: Instruction vs Reranker" tab instead shows an instruction-embedding card and a reranked card), built from the `TABS` config in [app.js](../src/mastra/public/app.js). The Qwen3 tab's first card, `/search/api/qwen`, is instruction-only: no query classification, BM25, BGE-M3 multi-vector or cross-encoder reranking (the `instructionDenseQwen` workflow in `src/workflows/instruction-dense.ts` runs the same pipeline). It uses Qwen3-Embedding-0.6B over `embedding_qwen3_emb06b_cleaned`, with the query instruction applied to queries only, and a deterministic company filter (`filterByCompany`) that excludes contacts of other companies before the top-K cut. The second card, `/search/api/qwen-rerank`, scores the same first `QWEN_RERANK_CANDIDATES` candidates with Qwen3-Reranker-0.6B (see [Qwen3 reranker](#qwen3-reranker)), removes those below `QWEN_RERANKER_MIN_SCORE` and lists the removed ones separately.
    - **OpenAI Embedding + Cross-Encoder ReRanking:** `/search/api/ada` and `/search/api/run` with `rerankerMode` `cross-encoder`. Setting `SHOW_MULTI_VECTOR` adds the BGE-M3 multi-vector card here.
    - **EmbeddingGemma2 + Cross-Encoder ReRanking:** `/search/api/gemma` and `/search/api/run` with `pipeline: 'gemma'`, which runs the `entityAdaptiveHybridRerankGemma` workflow. It is the same workflow, but dense retrieval embeds the query with `short-label-embeddings:gemma` (google/embeddinggemma-2) and searches `embedding_gemma_cleaned` (768-d). A `CachingEmbedder` shares one embedding between the tab's two requests, because each query starts the model in a short-lived Docker container (several seconds).
    - A tab searches only when it is opened, and keeps its results until the search inputs change. Tabs are selected by click, Enter or Space rather than on focus, since opening one starts a search. The selected tab is kept in the URL as `tab`.
  - `/search/api/ada-rerank` (always-on cross-encoder) is not shown in the UI but remains for `eval/compare-ui.ts`. Hovering a row highlights the same contact type in every card. Step timings remain in raw JSON.
  - The workflow is registered as `entityAdaptiveHybridRerank`.
  - The classifier is registered as `queryEntityClassifier`, so its calls appear as `CLASSIFIER_EVALUATION` spans.
- Logging uses structured Pino logs. Each run records the strategy, entity score, weights, fallback reasons and per-step timings.

## Testing and evaluation

### OpenAI embedding cross-encoder comparison

Run `npm run reranker` to start [bge-m3/reranker.py](../bge-m3/reranker.py) on `127.0.0.1:8001`.
It downloads `BAAI/bge-reranker-v2-m3` (568M parameters, about 2.27 GB of weights) on first start,
then runs on CPU without a new container. This is a separate model from the BGE-M3 multi-vector encoder.
`BGE_RERANKER_URL` and `BGE_RERANKER_TIMEOUT_MS` configure the app client; `RERANKER_PORT`
and `RERANKER_THREADS` configure the Python process (defaults 8001 and 4).

`POST /search/api/ada` remains plain cosine retrieval. `POST /search/api/ada-rerank` accepts the
same `{query, topK}` input plus optional `minRelativeScore` (0-1, default 0.05), and independently embeds with the same OpenAI embedding model and searches the same
stored column. It retrieves `max(20, topK)` candidates, formats query and labels with `formatEntityLabel` for
cross-encoder input, drops results scoring below `minRelativeScore` × the top score, and sorts only by
cross-encoder score. Ties preserve OpenAI embedding order. The cutoff is relative because absolute sigmoid scores are
not calibrated: correct top results scored as low as 0.02 for some phrasings. The top result is always kept.
The UI slider applies on the next search to both cross-encoder columns and is preserved as `rerankMinRelative`
in the URL; 0 disables filtering. It does not affect vanilla OpenAI embedding or adaptive multi-vector, nor reduce inference cost.
This endpoint is the always-on baseline: it reranks every query, including domain-term queries that the adaptive
workflow keeps on dense similarity.
Returned results include original `adaScore` and `adaRank`; the response includes the actual
candidate count and reranking duration. Sigmoid-normalized relevance scores are not calibrated
probabilities and are not comparable to cosine scores. Errors stay in the reranker column,
without silently substituting vanilla results. No database changes or re-embedding are needed.

- `npm test` runs:
  - unit tests: MaxSim, normalization, fusion, routing, clients and metrics
  - workflow integration tests: the spec's routing table, plus `Vertriebsleiter Bosch` ranking Bosch above ZF
  - fallback tests
- Setting `TEST_DATABASE_URL` additionally runs the Postgres adapter tests. They run in a throwaway `rag_test_<pid>` schema of the existing pgvector database, which is dropped afterwards.
- `npm run eval` runs the comparison:
  - It compares dense-only, multi-vector-only, static linear, adaptive linear, weighted RRF, cross-encoder-only and adaptive cross-encoder on one shared candidate pool per query.
- `node --import tsx eval/compare-ui.ts` compares the four UI result sets against the running server, on the labeled queries and on entity probes.
  - It reports nDCG@10, MRR, Recall@K, Top-1, entity match, p50/p95 latency, classifier tokens and multi-vector cost. Results are split into generic and entity queries.
  - RRF exists only in [eval/strategies.ts](../eval/strategies.ts).
  - `--sweep` searches over threshold × weight × candidate count × normalization.
  - [eval/fixtures/queries.json](../eval/fixtures/queries.json) holds 25 English and German queries labeled with real `contact_types` ids. The labels are a hand-made starting point; review and extend them before choosing production parameters.

### Qwen3 query instruction

`npm run eval:qwen-instructions` embeds every query in [qwen-business-queries.json](../eval/fixtures/qwen-business-queries.json) once per instruction in [qwen-instructions.json](../eval/fixtures/qwen-instructions.json), plus the configured `QWEN_QUERY_INSTRUCTION`. It ranks by dense similarity over `embedding_qwen3_emb06b_cleaned` with the same `filterByCompany` for every instruction, so only the instruction differs. `--show b01,h22` prints the top results for chosen queries.

Measured on 43 queries (the original 18 plus 25 queries `h01`-`h25` written across all 72 contact types):

| Instruction | Top-1 | Recall@5 | MRR | nDCG@10 |
|---|---|---|---|---|
| none | 0.651 | 0.812 | 0.866 | 0.818 |
| spec-original | 0.721 | 0.856 | 0.861 | 0.843 |
| responsibility-or-process (default) | 0.791 | 0.921 | 0.921 | 0.910 |

- The instruction names no language, since queries can be in any language. Naming German and English scored the same (nDCG@10 0.909).
- The company name must stay in the query. Stripping it before embedding lowered nDCG@10 to 0.60-0.73, because it is what ranks the queried company's contacts above generic ones.
- Business terms in the instruction leak into every query. Naming "invoices and purchase orders" fixed `Rechnungskontakt Bosch` but ranked "Purchase Order Responsible for Bosch" first for `Geschäftsführung`. The default therefore names no business terms, and a unit test enforces that.
- With only seven Bosch contacts, every Bosch contact outranks generic ones for a Bosch query. The instruction can order them, not remove them: for `Rechnungskontakt Bosch` the logistics quality contact stays in the list, and first for `Lieferqualität Bosch`. Removing it is the reranker's job (below).
- The instruction was chosen on these 43 queries, so there is no untouched test set, and the `h` labels are hand-made. Review them and add queries before relying on the margins.

### Qwen3 reranker

[qwen/reranker.py](../qwen/reranker.py) serves `Qwen/Qwen3-Reranker-0.6B` following the model card: each pair is scored as P("yes") that the document meets the query and instruction. Unlike the BGE sigmoid score, P("yes") is comparable across queries, so `/search/api/qwen-rerank` removes candidates below an absolute `QWEN_RERANKER_MIN_SCORE`, even if that empties the list. [QwenRerankerClient](../src/retrieval/qwen-reranker-client.ts) prepares the input:

- **Company-neutral**: `removeCompanyNames` strips company names from the query and the contact types, so the model judges only the business function. With the company kept, every Bosch contact scored at least 0.83 for `Rechnungskontakt Bosch`, including the logistics quality contact. The company filter still enforces companies, and kept results list the queried company's contacts before generic ones (`company-first`).
- **Business process context**: [business-process.ts](../src/retrieval/business-process.ts) appends a process to each contact type, for example `Purchase Order Responsible (procure-to-pay: purchase orders, invoices, payments)`, on the document side only. Without it, the model scored purchase order roles 0.06-0.19 for an invoice request and removed them. Naming processes in the instruction instead made invoice and purchase order roles relevant for `Geschäftsführung`, `Lieferqualität` and `Vertrieb`.

`npm run eval:qwen-rerank` reranks the same candidates (dense top `QWEN_RERANK_CANDIDATES` = 20 with the query instruction, then the company filter) per variant in [qwen-reranker-variants.json](../eval/fixtures/qwen-reranker-variants.json). "Irrelevant share" counts unlabeled results in the returned top 10; "relevant removed" counts labeled candidates below the threshold.

| Variant (company-first) | Min P(yes) | nDCG@10 | MRR | Avg returned | Irrelevant share | Relevant removed | Empty lists |
|---|---|---|---|---|---|---|---|
| Dense only | - | 0.910 | 0.921 | 9.4 | 0.769 | 0 | 0 |
| With company names | 0.1 | 0.870 | 0.891 | 6.1 | 0.572 | 0.081 | 3 |
| Company-neutral | 0.1 | 0.875 | 0.904 | 4.8 | 0.540 | 0.125 | 0 |
| Company-neutral + process (default) | 0.1 | 0.898 | 0.922 | 5.0 | 0.482 | 0.056 | 1 |
| Company-neutral + process | 0.5 | 0.733 | 0.795 | 2.6 | 0.257 | 0.264 | 6 |

- For `Rechnungskontakt Bosch` the default keeps Invoice (0.98), Additional Invoice (0.94), Purchase Order (0.64) and Additional Purchase Order (0.56), and removes the logistics quality contact (0.01).
- Labeled candidates removed at 0.1: fallbacks such as 8D and quality contacts for `Rechnungskontakt TIFS`, Customer Service ASIA for a Europe query, CEO for `Technischer Geschäftsführer`, and CHRO for `Personalchef`. The last is a vocabulary gap of the 0.6B model (0.02 for "Personalchef", 0.93 for "Leiter Personal"), and empties that list.
- Reranking 20 candidates takes about 3-5 s on CPU (`QWEN_RERANKER_THREADS`, default min(16, CPUs)).
- The process rules are hand-written from the 72 current names; new contact types without a recognizable function are scored without a process.

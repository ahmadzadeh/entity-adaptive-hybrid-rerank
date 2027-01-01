# entity-adaptive-hybrid-rerank

Search over short business labels (contact types such as `ZFLifetec_Account_Manager_1` or `Invoice Responsible for Bosch`) that adapts its retrieval strategy to the query, built as a [Mastra](https://mastra.ai) workflow.

## Aim

Dense embeddings handle generic and domain-specific queries well ("Sales Manager", "Qualitätskontakt"), but they are weak at exact names. A query like `Kundenbetreuer ZF Lifetec` often ranks another company's account manager above the right one, and short acronyms such as `TE` or `ZF` barely move the embedding.

This app decides per query how to search:

| Query | Example | Strategy |
| --- | --- | --- |
| Only a name | `Bosch`, `Schaeffler`, `ZF Lifetec` | **BM25** on contact names. No embedding, no reranking. |
| A company or certification plus other words | `Rechnungskontakt Bosch`, `Account Manager TE` | **Hybrid**: dense retrieval, then a reranker (cross-encoder or BGE-M3 multi-vector). The scores are fused with weights that grow with the entity confidence. |
| No named entity | `Sales Manager`, `EDI Ansprechpartner` | **Dense only**: cosine similarity of the query embedding. |

A decision model (Microsoft-Decision-1.1) classifies the query and produces the entity scores that drive this routing. Every step degrades to dense-only ranking instead of failing. The search UI shows the plain embedding ranking next to the adaptive one, so the effect of routing and reranking is visible per query.

See [docs/architecture.md](docs/architecture.md) for the workflow, scoring formulas, fallbacks and configuration.

## Models and services

| Component | Model / service | Runs as |
| --- | --- | --- |
| Query classification | Microsoft-Decision-1.1 (`DECISION_MODEL_ID`) | AI gateway, `{LLM_BASE_URL}/v1/systemone` |
| Dense embeddings (default tab) | Azure OpenAI `text-embedding-ada-002` (1536-d) | Azure OpenAI |
| Dense embeddings (Gemma tab) | `google/embeddinggemma-2` (768-d) | `short-label-embeddings:gemma` Docker image, one `docker run` per query |
| Dense embeddings (Qwen3 tab) | `Qwen/Qwen3-Embedding-0.6B` (1024-d), query instruction from `QWEN_QUERY_INSTRUCTION` | Local Python process, `npm run qwen`, port 8002; vectors in `embedding_qwen3_emb06b_cleaned` (`npm run embed:qwen`) |
| Reranker (Qwen3 tab) | `Qwen/Qwen3-Reranker-0.6B` (about 1.2 GB), instruction from `QWEN_RERANKER_INSTRUCTION` | Local Python process, `npm run qwen:reranker`, port 8003 |
| Cross-encoder reranker | `BAAI/bge-reranker-v2-m3` (about 2.3 GB) | Local Python process, `npm run reranker`, port 8001 |
| Multi-vector reranker | `BAAI/bge-m3` ColBERT token vectors (about 2.3 GB) | Local Python process, `npm run bge-m3`, port 8000 |
| Name-only ranking | Okapi BM25 via [MiniSearch](https://github.com/lucaong/minisearch) | In process |
| Storage | PostgreSQL with `pgvector` (and `pg_trgm` if available) | Existing database |

All Python models run on CPU and are downloaded from Hugging Face on first start.

## Requirements

- Node.js 22.13 or newer
- [uv](https://docs.astral.sh/uv/) for the Python model servers. It installs Python 3.11–3.13, CPU-only PyTorch and `transformers` from the inline script metadata, so no manual `pip install` is needed.
- PostgreSQL with `pgvector`, containing the `contact_types` table and its stored dense vectors from `Embedding/gemma4/contact_search` (`embedding_azure_ada_cleaned`, `embedding_gemma_cleaned`). This project reuses that table and does not load the corpus itself.
- Docker with the `short-label-embeddings:gemma` image, only for the EmbeddingGemma2 tab (or for `DENSE_MODEL` values other than `azure_ada`). The image is built by `Embedding/gemma4`.
- Access to Azure OpenAI (embeddings) and the AI gateway for the decision model.
- About 5 GB of free disk space for the two Hugging Face models.

## Setup

1. Install the Node dependencies:

   ```bash
   npm install
   ```

2. Create `.env` from the template and adjust it:

   ```bash
   cp .env.example .env
   ```

   Set these in `.env` or in your shell (for example `~/.bashrc`):

   | Variable | Purpose |
   | --- | --- |
   | `DATABASE_URL` | Postgres database that holds `contact_types` |
   | `SIRUS_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` | OpenAI embeddings |
   | `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_API_KEY_HEADER` | AI gateway for the decision model |
   | `BGE_M3_URL`, `BGE_RERANKER_URL` | Local model servers (defaults match the npm scripts) |

3. Start the BGE-M3 server. The first start downloads the model:

   ```bash
   npm run bge-m3
   ```

4. In another terminal, prepare the database and compute the multi-vectors once:

   ```bash
   npm run migrate   # creates contact_types_multivectors and the name indexes
   npm run embed     # BGE-M3 token vectors for contact types that have none yet (--all recomputes)
   ```

   The migration never changes existing names or vectors in `contact_types`.

## Running

Start both model servers and the Mastra server together:

```bash
npm run dev:all
```

Or start them separately with `npm run bge-m3`, `npm run reranker` and `npm run dev`. The Qwen3 tab also needs `npm run qwen` and `npm run qwen:reranker`.

- Search UI: <http://localhost:4111/search>
- Mastra Studio (workflow runs, traces, logs): <http://localhost:4111>

In the UI, each tab compares an **Embedding Only** baseline with the adaptive result. The badge on the adaptive card shows what ran: **BM25**, **Reranked** or **Not reranked**. The routing card shows the decision model's answers, the entity score and the fusion weights. The **Qwen3: Instruction vs Reranker** tab instead compares the instruction embedding with the same candidates reranked by Qwen3-Reranker-0.6B, which also lists the candidates it removed as irrelevant.

## Tests and evaluation

```bash
npm run typecheck
npm test          # unit and workflow tests with in-memory fakes
npm run eval      # compares ranking strategies on eval/fixtures/queries.json (--sweep tunes parameters)
npm run eval:qwen-instructions   # compares Qwen3 query instructions (needs Postgres and the Qwen service only)
npm run eval:qwen-rerank         # compares Qwen3-Reranker instructions and minimum scores (also needs npm run qwen:reranker)
```

Setting `TEST_DATABASE_URL` also runs the Postgres adapter tests in a throwaway schema.

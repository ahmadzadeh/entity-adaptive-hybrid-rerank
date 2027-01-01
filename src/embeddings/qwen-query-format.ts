/**
 * Instruction for Qwen/Qwen3-Embedding-0.6B query embeddings. Documents are embedded without an instruction,
 * as the model's documentation prescribes. Override with QWEN_QUERY_INSTRUCTION to tune it without code changes.
 *
 * Chosen with `npm run eval:qwen-instructions` (43 queries, dense only, same company filter): nDCG@10 0.94 against
 * 0.84 for the original spec instruction and 0.82 without an instruction. Stating the company rule (named company
 * or generic, never another company) added 0.02, and asking for business relation rather than similar wording
 * raised Top-1 from 0.84 to 0.91; the company filter still enforces the company rule deterministically.
 * It names no business terms on purpose: terms such as "invoices" or "purchase orders" in the instruction leak into
 * every query's embedding. It names no language either, since queries can be in any language.
 */
export const QWEN_DEFAULT_QUERY_INSTRUCTION =
  'Given a request for a business contact, retrieve contact roles related by business function or business process ' +
  'rather than by similar wording, either for the company named in the request or without any company, ' +
  'never for another company';

/**
 * Qwen3-Embedding query format: "Instruct: {task}\nQuery: {query}". A blank instruction returns the text unchanged,
 * which is how documents (and the no-instruction evaluation variant) are embedded.
 */
export function formatQwenQuery(query: string, instruction: string): string {
  if (!instruction.trim()) return query;
  return `Instruct: ${instruction}\nQuery: ${query}`;
}

/**
 * Instruction for Qwen/Qwen3-Embedding-0.6B query embeddings. Documents are embedded without an instruction,
 * as the model's documentation prescribes. Override with QWEN_QUERY_INSTRUCTION to tune it without code changes.
 *
 * Chosen with `npm run eval:qwen-instructions` (43 queries, dense only, same company filter): nDCG@10 0.91 against
 * 0.84 for the original spec instruction and 0.82 without an instruction. It names no business terms on purpose:
 * terms such as "invoices" or "purchase orders" in the instruction leak into every query's embedding. It names no
 * language either, since queries can be in any language; naming German and English scored the same.
 */
export const QWEN_DEFAULT_QUERY_INSTRUCTION =
  'Given a request for a business contact, retrieve contact roles whose responsibility matches ' +
  'the requested business function or belongs to the same business process';

/**
 * Qwen3-Embedding query format: "Instruct: {task}\nQuery: {query}". A blank instruction returns the text unchanged,
 * which is how documents (and the no-instruction evaluation variant) are embedded.
 */
export function formatQwenQuery(query: string, instruction: string): string {
  if (!instruction.trim()) return query;
  return `Instruct: ${instruction}\nQuery: ${query}`;
}

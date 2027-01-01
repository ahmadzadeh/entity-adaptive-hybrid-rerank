/**
 * Instruction for Qwen/Qwen3-Embedding-0.6B query embeddings. Documents are embedded without an instruction,
 * as the model's documentation prescribes. Override with QWEN_QUERY_INSTRUCTION to tune it without code changes.
 */
export const QWEN_DEFAULT_QUERY_INSTRUCTION =
  'Retrieve multilingual business contact types based on related business functions and processes rather than ' +
  'linguistic similarity, prioritizing contacts associated with the company specified in the query, allowing generic ' +
  'contacts without a company association, and excluding contacts associated with other companies.';

/**
 * Qwen3-Embedding query format: "Instruct: {task}\nQuery: {query}". A blank instruction returns the text unchanged,
 * which is how documents (and the no-instruction evaluation variant) are embedded.
 */
export function formatQwenQuery(query: string, instruction: string): string {
  if (!instruction.trim()) return query;
  return `Instruct: ${instruction}\nQuery: ${query}`;
}

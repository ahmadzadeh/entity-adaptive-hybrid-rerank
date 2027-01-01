/**
 * Business process of a contact type, derived from its name. Added to the document text the reranker sees, so it
 * can relate roles of one process (an invoice request also fits purchase order roles) without naming any process
 * in the instruction, which would bias every query. First match wins, so the order resolves overlaps:
 * "Logistics Quality" is quality, "Chief Financial Officer" is finance.
 */
export const BUSINESS_PROCESSES: ReadonlyArray<{ description: string; pattern: RegExp }> = [
  { description: 'procure-to-pay: purchase orders, invoices, payments', pattern: /\b(invoices?|purchase orders?|payments?|billing)\b/i },
  { description: 'sourcing: requests for quotation', pattern: /\b(RFQs?|RF Qs|quotations?|sourcing)\b/i },
  { description: 'electronic data interchange', pattern: /\bEDI\b/i },
  { description: 'quality: quality assurance, complaints, product safety', pattern: /\b(quality|8D|LOQ|product safety)\b/i },
  { description: 'logistics: deliveries, shipping, capacity planning', pattern: /\b(logistics|capacity)\b/i },
  { description: 'research and development', pattern: /\b(RD|RnD|R&D|research|development|chief technology officer|CTO)\b/i },
  { description: 'order-to-cash: sales, key accounts, customer service', pattern: /\b(account manager|sales|customer service)\b/i },
  { description: 'finance', pattern: /\b(finance|financial|CFO)\b/i },
  { description: 'human resources', pattern: /\b(human resources|CHRO)\b/i },
  { description: 'compliance: supplier declarations, regulations', pattern: /\b(compliance|supplier declaration)\b/i },
  { description: 'sustainability, health, safety and environment', pattern: /\b(carbon|sustainability|HSE|health)\b/i },
  { description: 'IT security', pattern: /\b(cyber ?security|IT security)\b/i },
  { description: 'legal representation', pattern: /\blegal\b/i },
  { description: 'management and governance', pattern: /\b(CEO|COO|chief executive|chief operating|general manager|board|supervisors?)\b/i },
];

/** The business process description for a contact type label, or undefined if no rule matches. */
export function describeBusinessProcess(label: string): string | undefined {
  return BUSINESS_PROCESSES.find(({ pattern }) => pattern.test(label))?.description;
}

/** "Purchase Order Responsible" -> "Purchase Order Responsible (procure-to-pay: purchase orders, invoices, payments)". */
export function withBusinessProcess(label: string): string {
  const description = describeBusinessProcess(label);
  return description ? `${label} (${description})` : label;
}

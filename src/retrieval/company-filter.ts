/**
 * Deterministic company handling for contact types. Company names come from a curated registry, so a query's company
 * and a contact's company are matched by exact alias, never by embedding similarity.
 */

/** Canonical company name and the surface forms that identify it in queries and contact names. */
export const COMPANY_REGISTRY: ReadonlyArray<{ name: string; aliases: readonly string[] }> = [
  { name: 'Bosch', aliases: ['Bosch'] },
  { name: 'Bosch Rexroth', aliases: ['Bosch Rexroth', 'Rexroth'] },
  { name: 'Continental', aliases: ['Continental'] },
  { name: 'Schaeffler', aliases: ['Schaeffler'] },
  { name: 'Vitesco Technologies', aliases: ['Vitesco Technologies', 'Vitesco'] },
  { name: 'ZF', aliases: ['ZF', 'ZF Friedrichshafen'] },
  { name: 'ZFLifetec', aliases: ['ZFLifetec'] },
  { name: 'Siemens', aliases: ['Siemens'] },
  { name: 'TIFS', aliases: ['TIFS'] },
  { name: 'Benteler', aliases: ['Benteler'] },
  { name: 'Johnson Electric', aliases: ['Johnson Electric'] },
  { name: 'SMS Group', aliases: ['SMS Group'] },
  { name: 'Astemo', aliases: ['Astemo'] },
  { name: 'trg-B. Fischer AG', aliases: ['trg-B. Fischer AG'] },
  { name: 'TE', aliases: ['TE'] },
];

interface AliasEntry {
  company: string;
  pattern: RegExp;
  length: number;
}

const ALIASES: readonly AliasEntry[] = COMPANY_REGISTRY.flatMap(({ name, aliases }) =>
  aliases.map(alias => ({
    company: name,
    // Letters and digits delimit a match; underscores do not, so "ZFLifetec_Account_Manager_1" still matches.
    pattern: new RegExp(`(?<![\\p{L}\\p{N}])${escapeRegExp(alias)}(?![\\p{L}\\p{N}])`, 'iu'),
    length: alias.length,
  })),
).sort((a, b) => b.length - a.length);

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/** Companies mentioned in a text, longest alias first, so "Bosch Rexroth" does not also count as "Bosch". */
export function findCompanies(text: string): string[] {
  let remaining = text;
  const found = new Set<string>();
  for (const { company, pattern } of ALIASES) {
    const match = pattern.exec(remaining);
    if (!match) continue;
    found.add(company);
    // Blank out the matched span so a shorter alias inside it cannot match again.
    remaining = remaining.slice(0, match.index) + ' '.repeat(match[0].length) + remaining.slice(match.index + match[0].length);
  }
  return [...found];
}

/** The single company a contact type belongs to, or undefined for generic contacts. */
export function contactCompany(name: string): string | undefined {
  return findCompanies(name)[0];
}

const SEPARATOR = '(?:\\s*(?:\\bfor\\b|[-–—]))?';
const LEGAL_FORM = '(?:\\s+(?:AG|GmbH|SE|Inc\\.?))?';
const COMPANY_MENTIONS: readonly RegExp[] = ALIASES.map(
  ({ pattern }) => new RegExp(`${SEPARATOR}\\s*${pattern.source}${LEGAL_FORM}`, 'giu'),
);

/**
 * Removes company names (and a dangling "for" or dash before them) so a model judges only the business function:
 * "Invoice Responsible for Bosch" -> "Invoice Responsible", "ZFLifetec_Logistics" -> "Logistics". Apply it to raw
 * names, before label formatting splits "ZFLifetec". Returns the text unchanged if nothing else would remain.
 */
export function removeCompanyNames(text: string): string {
  const stripped = COMPANY_MENTIONS.reduce((result, pattern) => result.replace(pattern, ' '), text)
    .replace(/\s+/g, ' ')
    .replace(/^[\s_\-–—]+|[\s_\-–—]+$/g, '');
  return stripped || text;
}

export interface CompanyCandidate {
  text: string;
}

/**
 * Applies the company rules for a query:
 * - query without a company: nothing is excluded;
 * - contact of a queried company: kept;
 * - generic contact (no company association): kept;
 * - contact of any other company: excluded.
 */
export function filterByCompany<T extends CompanyCandidate>(candidates: readonly T[], query: string): T[] {
  const queryCompanies = new Set(findCompanies(query));
  if (queryCompanies.size === 0) return [...candidates];
  return candidates.filter(candidate => {
    const company = contactCompany(candidate.text);
    return company === undefined || queryCompanies.has(company);
  });
}

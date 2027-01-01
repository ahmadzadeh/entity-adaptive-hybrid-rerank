import { describe, expect, it } from 'vitest';
import { contactCompany, filterByCompany, findCompanies, removeCompanyNames } from '../../src/retrieval/company-filter';
import { formatQwenQuery } from '../../src/embeddings/qwen-query-format';

describe('company filter', () => {
  it('finds the company in queries and contact names', () => {
    expect(findCompanies('Rechnungskontakt Bosch')).toEqual(['Bosch']);
    expect(contactCompany('Invoice Responsible for Bosch')).toBe('Bosch');
    expect(contactCompany('Sales Manager')).toBeUndefined();
  });

  it('prefers the longest alias so Bosch Rexroth is not read as Bosch', () => {
    expect(findCompanies('Account Manager for Bosch Rexroth')).toEqual(['Bosch Rexroth']);
    expect(contactCompany('Account Manager for Bosch Rexroth')).toBe('Bosch Rexroth');
  });

  it('removes company names so only the business function remains', () => {
    expect(removeCompanyNames('Rechnungskontakt Bosch')).toBe('Rechnungskontakt');
    expect(removeCompanyNames('Contact Person for Logistics Quality (LOQ) for Bosch')).toBe('Contact Person for Logistics Quality (LOQ)');
    expect(removeCompanyNames('Account Manager for Bosch Rexroth')).toBe('Account Manager');
    expect(removeCompanyNames('ZFLifetec_Logistics')).toBe('Logistics');
    expect(removeCompanyNames('Contact Person for Quality ZF Friedrichshafen AG')).toBe('Contact Person for Quality');
    expect(removeCompanyNames('Board of Supervisors for Schaeffler - Supervisor 1')).toBe('Board of Supervisors - Supervisor 1');
    expect(removeCompanyNames('EDI Responsible - Continental')).toBe('EDI Responsible');
    expect(removeCompanyNames('Sales Manager')).toBe('Sales Manager');
  });

  it('keeps a text that is only a company name', () => {
    expect(removeCompanyNames('Bosch')).toBe('Bosch');
  });

  it('matches company tokens glued to underscores but not inside other words', () => {
    expect(contactCompany('ZFLifetec_Account_Manager_1')).toBe('ZFLifetec');
    expect(contactCompany('TE_Account_Manager_2')).toBe('TE');
    expect(contactCompany('Contact Person for Logistics ZF Friedrichshafen')).toBe('ZF');
    expect(findCompanies('Bosche Standort')).toEqual([]);
  });

  it('keeps the queried company and generic contacts, and excludes other companies', () => {
    const candidates = [
      { text: 'Invoice Responsible for Bosch' },
      { text: 'Invoice Responsible for ZF' },
      { text: 'Purchase Order Responsible for Siemens' },
      { text: 'Sales Manager' },
    ];
    expect(filterByCompany(candidates, 'Rechnungskontakt Bosch').map(c => c.text)).toEqual([
      'Invoice Responsible for Bosch',
      'Sales Manager',
    ]);
  });

  it('excludes nothing when the query names no company', () => {
    const candidates = [{ text: 'Invoice Responsible for ZF' }, { text: 'Sales Manager' }];
    expect(filterByCompany(candidates, 'Rechnungskontakt')).toEqual(candidates);
  });
});

describe('formatQwenQuery', () => {
  it('wraps the query with the instruction', () => {
    expect(formatQwenQuery('Sales Manager Bosch', 'Find contacts')).toBe('Instruct: Find contacts\nQuery: Sales Manager Bosch');
  });

  it('passes the query through unchanged when the instruction is blank', () => {
    expect(formatQwenQuery('Sales Manager Bosch', '')).toBe('Sales Manager Bosch');
    expect(formatQwenQuery('Sales Manager Bosch', '   ')).toBe('Sales Manager Bosch');
  });
});

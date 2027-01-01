import { describe, expect, it } from 'vitest';
import { bm25Scores, bm25Tokens, rankBm25 } from '../../src/retrieval/bm25-retriever';

const labels = [
  { id: '1', text: 'Account Manager for Schaeffler' },
  { id: '2', text: 'Board of Supervisors for Schaeffler - Supervisor 1' },
  { id: '3', text: 'Contact Person for Quality ZF Friedrichshafen AG' },
  { id: '4', text: 'ZFLifetec_RnD' },
  { id: '5', text: 'ZFLifetec_Account_Manager_1' },
  { id: '6', text: 'Account Manager for ZF' },
];

describe('BM25', () => {
  it('tokenizes like formatEntityLabel, splitting compound company names', () => {
    expect(bm25Tokens('ZFLifetec_Account_Manager_1')).toEqual(['zf', 'lifetec', 'account', 'manager', '1']);
  });

  it('returns only names containing a query token', () => {
    expect(rankBm25('Schaeffler', labels, 10).map(h => h.id).sort()).toEqual(['1', '2']);
    expect(rankBm25('Siemens', labels, 10)).toEqual([]);
    expect(rankBm25('  ', labels, 10)).toEqual([]);
  });

  it('weights rare tokens above common ones and shorter names above longer ones', () => {
    expect(rankBm25('Schaeffler', labels, 10)[0].id).toBe('1');
    const partial = rankBm25('ZF Account', labels, 10);
    expect(partial.map(h => h.id).sort()).toEqual(['5', '6']);
    expect(rankBm25('Lifetec Supervisor', labels, 10).map(h => h.id).sort()).toEqual(['2', '4', '5']);
    expect(rankBm25('Lifetec Supervisor', labels, 1)).toHaveLength(1);
  });

  it('returns only names with every query token when some exist', () => {
    expect(rankBm25('ZF Lifetec', labels, 10).map(h => h.id).sort()).toEqual(['4', '5']);
  });

  it('ignores legal forms unless the query is nothing else', () => {
    expect(rankBm25('Schaeffler AG', labels, 10).map(h => h.id).sort()).toEqual(['1', '2']);
    expect(rankBm25('AG', labels, 10).map(h => h.id)).toEqual(['3']);
  });

  it('scores every name with a query token, including partial matches', () => {
    const scores = bm25Scores('ZF Lifetec', labels);
    expect([...scores.keys()].sort()).toEqual(['3', '4', '5', '6']);
    expect(scores.get('4')!).toBeGreaterThan(scores.get('6')!);
  });
});

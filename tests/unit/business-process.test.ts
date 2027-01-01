import { describe, expect, it } from 'vitest';
import { describeBusinessProcess, withBusinessProcess } from '../../src/retrieval/business-process';

describe('business process', () => {
  it('puts invoice and purchase order roles in the same process', () => {
    expect(describeBusinessProcess('Invoice Responsible')).toBe(describeBusinessProcess('Additional Purchase Order Responsible'));
    expect(describeBusinessProcess('Invoice Responsible')).toMatch(/^procure-to-pay/);
  });

  it('resolves overlapping names by rule order', () => {
    expect(describeBusinessProcess('Contact Person for Logistics Quality (LOQ)')).toMatch(/^quality/);
    expect(describeBusinessProcess('Chief Financial Officer (CFO)')).toBe('finance');
    expect(describeBusinessProcess('Chief Technology Officer (CTO)')).toBe('research and development');
    expect(describeBusinessProcess('Chief Executive Officer (CEO)')).toBe('management and governance');
  });

  it('leaves names without a recognizable function unchanged', () => {
    expect(describeBusinessProcess('Contact Person')).toBeUndefined();
    expect(withBusinessProcess('Contact Person')).toBe('Contact Person');
    expect(withBusinessProcess('Sales Manager')).toBe('Sales Manager (order-to-cash: sales, key accounts, customer service)');
  });
});

// Compares the four running UI result sets on labeled and entity-probe queries:
// OpenAI embedding cosine, adaptive multi-vector, adaptive cross-encoder and always-on cross-encoder.
import { readFile } from 'node:fs/promises';
import { ndcgAtK, reciprocalRank } from './metrics';

const BASE = process.env.UI_URL ?? 'http://localhost:4111';
const K = 10;

interface Hit { id: string; text: string }
interface Response { results: Hit[]; strategy?: string; entityScore?: number }
async function post(path: string, body: unknown): Promise<Response> {
  const response = await fetch(`${BASE}${path}`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) });
  const json = await response.json();
  if (!response.ok) throw new Error(json.error);
  return json;
}

const systems = ['ada', 'mv', 'ce', 'ce*'] as const;
type System = (typeof systems)[number];
function searchAll(query: string, topK: number): Promise<Record<System, Response>> {
  return Promise.all([
    post('/search/api/ada', { query, topK }),
    post('/search/api/run', { query, config: { topK, rerankerMode: 'multi-vector' } }),
    post('/search/api/run', { query, config: { topK, rerankerMode: 'cross-encoder' } }),
    post('/search/api/ada-rerank', { query, topK }),
  ]).then(([ada, mv, ce, always]) => ({ ada, mv, ce, 'ce*': always }));
}

const labeled = JSON.parse(await readFile('eval/fixtures/queries.json', 'utf8')) as {
  query: string; type: string; relevance: Record<string, number>; expectedEntities?: string[];
}[];

// Entity probes: the hit is right only if it contains every term (company plus role keyword).
const probes: { query: string; mustContain: string[] }[] = [
  { query: 'Vertriebsleiter Continental', mustContain: ['continental'] },
  { query: 'Vertriebsleiter Schaeffler', mustContain: ['schaeffler'] },
  { query: 'Vertriebsleiter Vitesco', mustContain: ['vitesco'] },
  { query: 'Key Account ZF', mustContain: ['zf'] },
  { query: 'Rechnung Bosch', mustContain: ['bosch', 'invoice'] },
  { query: 'Rechnung TIFS', mustContain: ['tifs', 'invoice'] },
  { query: 'Qualität TIFS', mustContain: ['tifs', 'quality'] },
  { query: 'Qualität ZF Lifetec', mustContain: ['zflifetec', 'quality'] },
  { query: 'Qualität ZFLifetech', mustContain: ['zflifetec', 'quality'] },
  { query: 'Kundenbetreuer ZFLifetech', mustContain: ['zflifetec', 'account'] },
  { query: 'Logistik ZF Friedrichshafen', mustContain: ['zf', 'logistics'] },
  { query: 'EDI Continental', mustContain: ['edi', 'continental'] },
  { query: 'EDI Vitesco', mustContain: ['edi', 'vitesco'] },
  { query: 'Kapazität Vitesco', mustContain: ['capacity', 'vitesco'] },
  { query: 'Kundenservice Nordamerika Continental', mustContain: ['nafta', 'continental'] },
  { query: 'Kundenservice Europa Continental', mustContain: ['europe', 'continental'] },
  { query: 'Aufsichtsrat Schaeffler', mustContain: ['supervisor', 'schaeffler'] },
  { query: 'Gesetzlicher Vertreter Schaeffler', mustContain: ['legal', 'schaeffler'] },
  { query: 'Ansprechpartner Benteler', mustContain: ['benteler'] },
  { query: 'Ansprechpartner SMS Group', mustContain: ['sms'] },
  { query: 'Account Manager Astemo', mustContain: ['astemo'] },
  { query: 'Account Manager TE', mustContain: ['te_account'] },
  { query: 'Bestellung Bosch zusätzlich', mustContain: ['additional', 'purchase', 'bosch'] },
  { query: 'Lieferantenerklärung Fischer', mustContain: ['fischer'] },
];

const pad = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s.padEnd(n));
const ids = (hits: Hit[]) => hits.map(h => h.id);
const header = systems.map(s => pad(s, 11)).join(' ');

console.log(`Labeled queries (nDCG@${K} / MRR)\n${pad('query', 36)} ${pad('type', 7)} ${pad('routed', 10)} ${header}`);
const sums: Record<string, Record<System, number> & { n: number }> = {};
for (const q of process.env.PROBES_ONLY ? [] : labeled) {
  const responses = await searchAll(q.query, K);
  const sum = (sums[q.type] ??= { ada: 0, mv: 0, ce: 0, 'ce*': 0, n: 0 });
  sum.n++;
  const cells = systems.map(s => {
    const hits = ids(responses[s].results);
    const ndcg = ndcgAtK(hits, q.relevance, K);
    sum[s] += ndcg;
    return pad(`${ndcg.toFixed(3)}/${reciprocalRank(hits, q.relevance).toFixed(2)}`, 11);
  });
  console.log(`${pad(q.query, 36)} ${pad(q.type, 7)} ${pad(responses.mv.strategy ?? '', 10)} ${cells.join(' ')}`);
}
for (const [type, s] of Object.entries(sums)) {
  console.log(`  mean ${pad(type, 8)} ${systems.map(name => `${name} ${(s[name] / s.n).toFixed(3)}`).join('  ')}`);
}

console.log(`\nEntity probes (precision@5 = share of top 5 containing all required terms; top-1 per system)`);
const precision: Record<System, number> = { ada: 0, mv: 0, ce: 0, 'ce*': 0 };
for (const p of probes) {
  const responses = await searchAll(p.query, 5);
  const ok = (h: Hit) => p.mustContain.every(t => h.text.toLowerCase().includes(t));
  const cells = systems.map(s => {
    const share = responses[s].results.filter(ok).length / 5;
    precision[s] += share;
    return `${s} ${share.toFixed(1)} ${pad(responses[s].results[0]?.text ?? '', 30)}`;
  });
  console.log(`${pad(p.query, 36)} ${pad(responses.mv.strategy ?? '', 10)} entity=${(responses.mv.entityScore ?? 0).toFixed(2)}  ${cells.join('  ')}`);
}
console.log(`  mean precision@5: ${systems.map(s => `${s} ${(precision[s] / probes.length).toFixed(3)}`).join('  ')}`);

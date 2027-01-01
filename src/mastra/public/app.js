const form = document.querySelector('#search-form');
const queryInput = document.querySelector('#query');
const suggestions = document.querySelector('#suggestions');
const suggestionCount = document.querySelector('#suggestion-count');
const status = document.querySelector('#status');
const activity = document.querySelector('#search-activity');
const routing = document.querySelector('#routing');
const routingChips = document.querySelector('#routing-chips');
const routingCard = document.querySelector('#routing-card');
const comparison = document.querySelector('#comparison');
const tablist = comparison.querySelector('[role="tablist"]');
const tabs = [...tablist.querySelectorAll('[role="tab"]')];
const panels = [...comparison.querySelectorAll('[role="tabpanel"]')];
const activityPhase = document.querySelector('#activity-phase');
// Set to true to show the BGE-M3 multi-vector card in the first tab and request it again.
const SHOW_MULTI_VECTOR = false;
const raw = document.querySelector('#raw');
const rawJson = document.querySelector('#raw-json');
const sliders = [
  [document.querySelector('#entity-threshold'), document.querySelector('#entity-threshold-value')],
  [document.querySelector('#max-weight'), document.querySelector('#max-weight-value')],
  [document.querySelector('#rerank-min-relative'), document.querySelector('#rerank-min-relative-value')],
];

const numberFormat = new Intl.NumberFormat();
const durationFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
let contactTypes = [];

function element(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((child) => child != null));
  return node;
}

function setStatus(message, isError = false) {
  status.textContent = message;
  status.classList.toggle('error', isError);
}

const fixed = (value, digits = 3) => (Number.isFinite(value) ? value.toFixed(digits) : '–');
const duration = (ms) => (ms < 1000 ? `${durationFormat.format(ms)} ms` : `${durationFormat.format(ms / 1000)} s`);

function bar(value, className = '') {
  const track = element('span', { className: `meter ${className}` });
  track.setAttribute('aria-hidden', 'true');
  track.style.setProperty('--value', Math.min(1, Math.max(0, value ?? 0)));
  return track;
}

function syncSliders() {
  for (const [slider, output] of sliders) {
    output.value = Number(slider.value).toFixed(2);
    slider.setAttribute('aria-valuetext', output.value);
    slider.style.setProperty('--attr-min', slider.min);
    slider.style.setProperty('--attr-max', slider.max);
    slider.style.setProperty('--control-value', slider.value);
  }
}

function settings() {
  const { elements } = form;
  return {
    topK: Number(elements.topK.value),
    normalization: elements.normalization.value,
    entityThreshold: Number(elements.entityThreshold.value),
    maxMultiVectorWeight: Number(elements.maxMultiVectorWeight.value),
  };
}

function syncUrl(query) {
  const config = settings();
  const params = new URLSearchParams({ q: query, tab: activeTab, rerankMinRelative: form.elements.rerankMinRelative.value,
    ...Object.fromEntries(Object.entries(config).map(([k, v]) => [k, String(v)])) });
  history.replaceState(null, '', `?${params}`);
}

function restore(params) {
  const { elements } = form;
  for (const name of ['topK', 'normalization']) {
    const input = form.querySelector(`input[name="${name}"][value="${CSS.escape(params.get(name) ?? '')}"]`);
    if (input) input.checked = true;
  }
  for (const name of ['entityThreshold', 'maxMultiVectorWeight', 'rerankMinRelative']) {
    const value = Number.parseFloat(params.get(name));
    if (Number.isFinite(value)) elements[name].value = String(Math.min(1, Math.max(0, value)));
  }
  queryInput.value = params.get('q') ?? '';
  if (params.get('tab') in TABS) selectTab(params.get('tab'));
  syncSliders();
}

// Probability of one decision-model option, as the server's strategy.ts computes it.
function probability(answer, option) {
  if (!answer || answer.type === 'refusal') return 0;
  return answer.probabilities?.[option] ?? (answer.choice === option ? 1 : 0);
}

function decisionRow(label, value, note) {
  return element('li', { className: 'decision' },
    element('div', { className: 'metric-label' }, element('span', {}, label), element('strong', {}, fixed(value, 2))),
    bar(value, 'entity'),
    element('p', { className: 'hint' }, note));
}

function renderRouting(results) {
  const result = results.find((r) => r && !r.pending && !r.error);
  const { diagnostics = {}, weights, entityScore } = result;
  const requested = diagnostics.requestedStrategy ?? result.strategy;
  const nameOnly = requested === 'LEXICAL_ONLY';
  routingCard.dataset.strategy = requested;
  routingChips.replaceChildren(
    element('span', { className: `badge ${requested.toLowerCase()}` },
      nameOnly ? 'BM25 (name only)' : requested === 'HYBRID' ? 'Rerank' : 'Embedding only'),
    ...results.filter((r) => r && !r.pending && !r.error && r.strategy !== (r.diagnostics?.requestedStrategy ?? r.strategy))
      .map((r) => element('span', { className: 'badge warning' }, `${r.rerankerMode} failed, fell back to embedding only`)),
  );

  const threshold = diagnostics.config?.entityThreshold;
  const entity = element('div', { className: 'metric' },
    element('div', { className: 'metric-label' }, element('span', {}, 'Entity score'),
      element('strong', {}, entityScore == null ? 'n/a' : fixed(entityScore, 2))),
    bar(entityScore, 'entity'),
    element('p', { className: 'hint' }, entityScore == null
      ? 'Classification unavailable, so dense-only retrieval was used.'
      : nameOnly
        ? 'The query is only a name, so embeddings and reranking were skipped; ranked by BM25 on contact names.'
        : `Threshold ${fixed(threshold, 2)}: ${entityScore >= threshold ? 'at or above, so the adaptive list is reranked' : 'below, so the adaptive list equals the embedding-only ranking'}.`));
  entity.querySelector('.meter').style.setProperty('--marker', threshold ?? 0);

  const answers = diagnostics.classification?.answers;
  const decisions = answers ? element('div', { className: 'metric' },
    element('div', { className: 'metric-label' }, element('span', {}, 'Decision model')),
    element('ul', { className: 'decisions' },
      decisionRow('Only a name', probability(answers.query_scope, 'entity_only'),
        `At or above ${fixed(diagnostics.config?.entityOnlyThreshold, 2)}: BM25 on names only.`),
      decisionRow('Company named', probability(answers.company, 'named_entity'), 'Counts toward the entity score.'),
      decisionRow('Certification named', probability(answers.certification, 'named_entity'), 'Counts toward the entity score.'),
      decisionRow('Domain-specific term', probability(answers.special_term, 'specific_term'), 'Shown only; dense similarity handles these.'))) : null;

  const rerankWeight = 1 - weights.dense;
  const split = element('div', { className: 'weights' });
  split.setAttribute('aria-hidden', 'true');
  split.style.setProperty('--dense', weights.dense);
  const weightRow = element('div', { className: 'metric' },
    element('div', { className: 'metric-label' }, element('span', {}, 'Ranking weights')),
    split,
    element('div', { className: 'weights-legend' },
      element('span', { className: 'dense' }, `Dense ${fixed(weights.dense, 2)}`),
      element('span', { className: 'multi' }, `Reranker ${fixed(rerankWeight, 2)}`)));

  const reasons = results.flatMap((r) => (r?.diagnostics?.fallbackReasons ?? []).map((reason) => `${r.rerankerMode}: ${reason}`));
  routing.replaceChildren(...[entity, decisions, nameOnly ? null : weightRow, reasons.length
    ? element('div', { className: 'fallbacks' }, element('p', { className: 'label' }, 'Fallbacks'),
      element('ul', {}, ...reasons.map((reason) => element('li', {}, reason))))
    : null].filter(Boolean));
}

function pivotCell(text) {
  const pivot = element('button', { type: 'button', className: 'pivot', title: 'Search for this contact type' }, text);
  pivot.dataset.query = text;
  return element('td', {}, pivot);
}

function scoreCell(score) {
  return element('td', { className: 'final-col' },
    element('span', { className: 'final' }, bar(score), element('strong', { className: 'num' }, fixed(score))));
}

function otherRankCell(rank, index) {
  if (rank == null) return element('td', { className: 'num muted', title: 'Not in the other list' }, '–');
  // Positive: this list ranks the contact type higher than the other list does.
  const delta = rank - (index + 1);
  const cell = element('td', { className: 'num' }, String(rank));
  if (delta) {
    cell.title = `Ranked ${Math.abs(delta)} place${Math.abs(delta) === 1 ? '' : 's'} ${delta > 0 ? 'higher' : 'lower'} here than in the other list`;
    cell.append(element('span', { className: `delta ${delta > 0 ? 'up' : 'down'}` }, ` ${delta > 0 ? '\u25b2' : '\u25bc'}${Math.abs(delta)}`));
  }
  return cell;
}

function emptyRow(columns, message, isError = false) {
  return element('tr', {}, element('td', { colSpan: columns, className: `empty${isError ? ' error' : ''}` }, message));
}

function ranks(items) {
  return new Map(items.map((item, index) => [item.id, index + 1]));
}

const EMBEDDINGS = {
  openai: { url: '/search/api/ada', pipeline: 'openai', label: 'OpenAI embedding', model: 'azure_ada', name: 'Azure OpenAI text-embedding-ada-002' },
  gemma: { url: '/search/api/gemma', pipeline: 'gemma', label: 'Gemma', model: 'gemma', name: 'EmbeddingGemma2 (google/embeddinggemma-2)' },
  qwen: { url: '/search/api/qwen', pipeline: 'qwen', label: 'Qwen', model: 'qwen3_emb06b', name: 'Qwen3-Embedding-0.6B (query instruction)', cardTitle: 'Qwen3 embedding + instruction' },
};

// Reranks the tab's own embedding candidates and removes those the reranker judges irrelevant.
const RERANK_CARDS = {
  qwen: { url: '/search/api/qwen-rerank', model: 'qwen3_reranker', title: 'Qwen3 embedding + Qwen3-Reranker-0.6B', name: 'Qwen3-Reranker-0.6B', short: 'Rerank' },
};

const RERANKERS = {
  'cross-encoder': {
    title: 'Embedding + Reranking (cross-encoder)', column: 'Cross-enc.', short: 'CE', model: 'bge_reranker',
    key: 'rawCrossEncoderScore', weight: 'crossEncoder', signal: 'cross-encoder', digits: 3,
    columnTitle: 'bge-reranker-v2-m3 sigmoid score, not a probability; empty when the query was not reranked',
    fusedWith: 'bge-reranker-v2-m3',
  },
  'multi-vector': {
    title: 'Embedding + BGE-M3 multi-vector', column: 'MaxSim', short: 'MV', model: 'qwen3',
    key: 'rawMultiVectorScore', weight: 'multiVector', signal: 'MaxSim', digits: 3,
    columnTitle: 'BGE-M3 MaxSim over token vectors; empty when the query was not reranked',
    fusedWith: 'BGE-M3 MaxSim',
  },
};

// Each tab: one embedding-only baseline card plus one card per reranker mode.
const TABS = {
  openai: { embedding: 'openai', modes: SHOW_MULTI_VECTOR ? ['cross-encoder', 'multi-vector'] : ['cross-encoder'] },
  gemma: { embedding: 'gemma', modes: ['cross-encoder'] },
  qwen: { embedding: 'qwen', modes: [], rerank: 'qwen' },
};

function headerCell(label, className = '', title = '') {
  const cell = element('th', { scope: 'col', className }, label);
  if (title) cell.title = title;
  return cell;
}

function buildCard(id, { model, eyebrow, title, pipeline, columns }) {
  const heading = element('h2', { id: `${id}-heading` }, title);
  const chips = element('ul', { className: 'chips' });
  const summary = element('p', { className: 'match-count' });
  const body = element('tbody');
  const scroll = element('div', { className: 'table-scroll', tabIndex: 0 },
    element('table', { className: 'results-table' }, element('thead', {}, element('tr', {}, ...columns)), body));
  scroll.setAttribute('role', 'region');
  scroll.setAttribute('aria-labelledby', heading.id);
  const section = element('section', { id, className: 'model card' },
    element('header', { className: 'model-header' },
      element('p', { className: 'eyebrow' }, eyebrow), heading, element('p', { className: 'pipeline' }, pipeline), chips, summary),
    scroll);
  section.dataset.model = model;
  section.setAttribute('aria-labelledby', heading.id);
  return { section, chips, summary, body, columns: columns.length };
}

const cards = Object.fromEntries(Object.entries(TABS).map(([tab, { embedding, modes, rerank }]) => {
  const dense = EMBEDDINGS[embedding];
  const first = RERANKERS[modes[0]] ?? RERANK_CARDS[rerank];
  const baseline = buildCard(`${tab}-baseline`, {
    model: dense.model,
    eyebrow: 'Baseline · every query',
    title: dense.cardTitle ?? 'Embedding Only',
    pipeline: `Ranked by ${dense.name} cosine similarity. No classification, no reranking.`,
    columns: [
      headerCell('#', 'num'),
      headerCell('Contact type'),
      headerCell(`${dense.label} cosine`, 'final-col'),
      ...(first ? [headerCell(`${first.short} #`, 'num', `Rank of the same contact type in the ${first.title} list`)] : []),
    ],
  });
  baseline.hasRankColumn = Boolean(first);
  const rerankConfig = RERANK_CARDS[rerank];
  const rerankCard = rerankConfig && buildCard(`${tab}-rerank`, {
    model: rerankConfig.model,
    eyebrow: 'Reranked · every query',
    title: rerankConfig.title,
    pipeline: `The ${dense.label} list's candidates, scored by ${rerankConfig.name} on business function only: company names are removed (the company filter still applies) and each contact type carries its business process. Candidates below the minimum P(yes) are removed. Hover a row to see the text the reranker saw.`,
    columns: [
      headerCell('#', 'num'),
      headerCell('Contact type'),
      headerCell(`${dense.label} cos.`, 'num', `Cosine similarity of the stored ${dense.name} vectors`),
      headerCell('P(yes)', 'final-col', `${rerankConfig.name} probability that the contact type meets the request; the list is sorted by it, contacts of the queried company first`),
      headerCell(`${dense.label} #`, 'num', `Rank of the same contact type in the ${dense.cardTitle ?? 'Embedding Only'} list`),
    ],
  });
  const adaptive = modes.map((mode) => {
    const reranker = RERANKERS[mode];
    const card = buildCard(`${tab}-${mode}`, {
      model: reranker.model,
      eyebrow: 'Adaptive · named entities only',
      title: reranker.title,
      pipeline: `Only a name (e.g. Schaeffler): BM25 on contact names, no embedding or reranking. Company or certification with more words: ${dense.label} cosine fused with ${reranker.fusedWith}. Otherwise identical to ${dense.label} cosine.`,
      columns: [
        headerCell('#', 'num'),
        headerCell('Contact type'),
        headerCell(`${dense.label} cos.`, 'num', `Cosine similarity of the stored ${dense.name} vectors`),
        headerCell(reranker.column, 'num', reranker.columnTitle),
        headerCell('Fused', 'final-col', `Weighted sum of normalized ${dense.label} and ${reranker.signal} scores; the list is sorted by it. Equals normalized ${dense.label} cosine when not reranked, BM25 ÷ top BM25 for name-only queries`),
        headerCell(`${dense.label} #`, 'num', `Rank of the same contact type in the ${dense.label} Embedding Only list`),
      ],
    });
    card.section.classList.add('adaptive-card');
    return { mode, ...card };
  });
  document.querySelector(`#cards-${tab}`).append(baseline.section, ...(rerankCard ? [rerankCard.section] : []), ...adaptive.map((card) => card.section));
  return [tab, { baseline, rerank: rerankCard, adaptive }];
}));

function renderPlaceholder(card, message, isError = false) {
  card.chips.replaceChildren();
  card.summary.textContent = '';
  card.body.replaceChildren(emptyRow(card.columns, message, isError));
}

function renderBaseline(card, result, otherRanks, removedIds) {
  if (result.pending || result.error) return renderPlaceholder(card, result.error ?? 'Searching...', Boolean(result.error));
  card.chips.replaceChildren(
    ...(result.dimensions ? [element('li', {}, `${result.dimensions}-d`)] : []),
    element('li', {}, `${result.vectors} vectors`),
    element('li', {}, duration(result.elapsedMs)),
  );
  card.summary.textContent = result.embeddingText !== result.query ? `Embedded as “${result.embeddingText}”.` : '';
  card.body.replaceChildren(...(result.results.length ? result.results.map((item, index) => {
    const row = element('tr', {},
      element('td', { className: 'num rank' }, String(index + 1)),
      pivotCell(item.text),
      scoreCell(item.score),
      ...(card.hasRankColumn
        ? [removedIds?.has(item.id)
          ? element('td', { className: 'num muted', title: 'Removed by the reranker as irrelevant' }, 'removed')
          : otherRankCell(otherRanks?.get(item.id), index)]
        : []));
    row.dataset.id = item.id;
    return row;
  }) : [emptyRow(card.columns, 'No results.')]));
}

function renderRerank(card, result) {
  if (result.pending || result.error) return renderPlaceholder(card, result.error ?? 'Searching...', Boolean(result.error));
  card.chips.replaceChildren(
    element('li', {}, `min P(yes) ${fixed(result.minScore, 2)}`),
    element('li', {}, `${result.candidateCount} candidates`),
    element('li', {}, `rerank ${duration(result.rerankMs)}`),
    element('li', {}, duration(result.elapsedMs)),
  );
  card.summary.textContent = [
    result.rerankText !== result.query ? `Reranker sees “${result.rerankText}”.` : '',
    `${result.removedCount} of ${result.candidateCount} candidates scored below ${fixed(result.minScore, 2)} and were removed.`,
  ].filter(Boolean).join(' ');
  const row = (item, index) => {
    const tr = element('tr', {},
      element('td', { className: 'num rank' }, index == null ? '–' : String(index + 1)),
      pivotCell(item.text),
      element('td', { className: 'num' }, fixed(item.denseScore)),
      scoreCell(item.score),
      index == null
        ? element('td', { className: 'num muted' }, String(item.denseRank))
        : otherRankCell(item.denseRank, index));
    tr.dataset.id = item.id;
    if (item.rerankText) tr.title = `Reranker saw: ${item.rerankText}`;
    return tr;
  };
  const removed = result.removed ?? [];
  card.body.replaceChildren(
    ...(result.results.length ? result.results.map(row) : [emptyRow(card.columns, 'No candidate passed the reranker.')]),
    ...(removed.length
      ? [element('tr', { className: 'removed-divider' }, element('td', { colSpan: card.columns },
          `Removed as irrelevant (P(yes) below ${fixed(result.minScore, 2)})`)),
        ...removed.map((item) => {
          const tr = row(item);
          tr.classList.add('removed');
          return tr;
        })]
      : []),
  );
}

function renderAdaptive(card, result, denseRanks, dense) {
  if (result.pending || result.error) return renderPlaceholder(card, result.error ?? 'Searching...', Boolean(result.error));
  const reranker = RERANKERS[card.mode];
  const stats = result.diagnostics?.retrievalStats ?? {};
  card.section.dataset.strategy = result.strategy;
  const reranked = result.strategy === 'HYBRID';
  const nameOnly = result.strategy === 'LEXICAL_ONLY';
  const scored = `${(card.mode === 'cross-encoder' ? stats.crossEncoderScored : stats.multiVectorScored) ?? 0} candidates scored`;
  card.chips.replaceChildren(
    element('li', { className: `badge ${result.strategy.toLowerCase()}` }, nameOnly ? 'BM25' : reranked ? 'Reranked' : 'Not reranked'),
    element('li', {}, duration(result.elapsedMs)),
  );
  card.summary.textContent = nameOnly
    ? 'Only a name was detected, so embeddings and reranking were skipped. Ranked by BM25 on contact names; Fused = BM25 ÷ top BM25.'
    : reranked
      ? [
          `Fused: ${dense.label} ${fixed(result.weights.dense, 2)} + ${reranker.signal} ${fixed(result.weights[reranker.weight], 2)}`,
          scored,
          stats.lexicalOnly ? `${stats.lexicalOnly} added by name matching` : null,
        ].filter(Boolean).join(' · ')
      : `No company or certification detected, so this list is ranked by ${dense.label} cosine alone.`;
  card.body.replaceChildren(...(result.results.length ? result.results.map((item, index) => {
    const row = element('tr', {},
      element('td', { className: 'num rank' }, String(index + 1)),
      pivotCell(item.text),
      element('td', { className: 'num' }, fixed(item.rawDenseScore)),
      element('td', { className: 'num' }, fixed(item[reranker.key], reranker.digits)),
      scoreCell(item.finalScore),
      otherRankCell(denseRanks?.get(item.id), index));
    row.dataset.id = item.id;
    if (nameOnly) row.title = `BM25 ${fixed(item.rawLexicalScore, 2)}`;
    return row;
  }) : [emptyRow(card.columns, 'No results.')]));
}

function renderTab(tab) {
  const state = tabState[tab];
  if (!state) return;
  const [baselineResult, ...rest] = state.results;
  const { baseline, rerank, adaptive } = cards[tab];
  const rerankResult = rerank ? rest.shift() : undefined;
  const adaptiveResults = rest;
  const otherResult = rerankResult ?? adaptiveResults[0];
  renderBaseline(baseline, baselineResult, otherResult?.results ? ranks(otherResult.results) : undefined,
    rerankResult?.removed ? new Set(rerankResult.removed.map((item) => item.id)) : undefined);
  if (rerank) renderRerank(rerank, rerankResult);
  const denseRanks = baselineResult.results ? ranks(baselineResult.results) : undefined;
  adaptive.forEach((card, index) => renderAdaptive(card, adaptiveResults[index], denseRanks, EMBEDDINGS[TABS[tab].embedding]));
  if (tab !== activeTab) return;
  const routed = adaptiveResults.filter((r) => !r.pending && !r.error);
  if (routed.length) renderRouting(routed);
  routingCard.hidden = !routed.length;
  rawJson.textContent = JSON.stringify(
    Object.fromEntries([
      ['embeddingOnly', baselineResult],
      ...(rerank ? [['reranked', rerankResult]] : []),
      ...adaptive.map((card, index) => [card.mode, adaptiveResults[index]]),
    ]),
    null, 2);
}

async function postJson(url, payload, signal) {
  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
    const body = await response.json().catch(() => ({}));
    return response.ok ? body : { error: body.error ?? `Request failed (HTTP ${response.status})` };
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    return { error: error.message };
  }
}

// Each tab searches only when it is open; results are kept per tab until the search inputs change.
const tabState = {};
let activeTab = 'openai';
let searchParams = null;
let searchKey = '';

function updateActivity() {
  const state = tabState[activeTab];
  activity.hidden = !state?.request;
  activityPhase.textContent = TABS[activeTab]?.embedding === 'gemma'
    ? 'Searching… EmbeddingGemma2 starts a Docker container per query, so this takes several seconds.'
    : TABS[activeTab]?.embedding === 'qwen'
      ? 'Searching… Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B run on the local CPU, so this takes several seconds.'
      : 'Searching…';
  const adaptive = state?.results[TABS[activeTab]?.rerank ? 2 : 1];
  if (!state || state.request || !adaptive) return setStatus('');
  setStatus(adaptive.error ? `“${searchParams.query}”` : `“${adaptive.query}” · run ${adaptive.runId}`);
}

async function runTab(tab) {
  if (!searchParams) return;
  // Tabs without a TABS entry (placeholders such as QWen) have no search yet.
  if (!TABS[tab]) return updateActivity();
  const existing = tabState[tab];
  if (existing?.key === searchKey && !existing.results.some((r) => r.error)) {
    renderTab(tab);
    updateActivity();
    return;
  }
  existing?.request?.abort();
  const { query, config, rerankMinRelativeScore } = searchParams;
  const { embedding, modes, rerank } = TABS[tab];
  const dense = EMBEDDINGS[embedding];
  const requests = [
    [dense.url, { query, topK: config.topK }],
    ...(rerank ? [[RERANK_CARDS[rerank].url, { query, topK: config.topK }]] : []),
    ...modes.map((mode) => ['/search/api/run', { query, pipeline: dense.pipeline, config: { ...config, rerankerMode: mode, rerankMinRelativeScore } }]),
  ];
  const state = { key: searchKey, request: new AbortController(), results: requests.map(() => ({ pending: true })) };
  tabState[tab] = state;
  renderTab(tab);
  updateActivity();
  try {
    // Requests run in parallel; one failing does not hide the others.
    await Promise.all(requests.map(async ([url, payload], index) => {
      const result = await postJson(url, payload, state.request.signal);
      if (tabState[tab] !== state) return;
      state.results[index] = result;
      renderTab(tab);
    }));
  } catch (error) {
    if (error.name !== 'AbortError' && tabState[tab] === state) setStatus(error.message, true);
  } finally {
    if (tabState[tab] === state) {
      state.request = null;
      updateActivity();
    }
  }
}

function search() {
  const query = queryInput.value.trim();
  if (!query) {
    setStatus('Enter search text or pick a contact type.', true);
    queryInput.focus();
    return;
  }
  closeSuggestions();
  syncUrl(query);
  searchParams = { query, config: settings(), rerankMinRelativeScore: Number(form.elements.rerankMinRelative.value) };
  searchKey = JSON.stringify(searchParams);
  for (const state of Object.values(tabState)) state.request?.abort();
  comparison.hidden = false;
  raw.hidden = false;
  runTab(activeTab);
}

const nativeFocusgroup = Object.hasOwn(HTMLElement.prototype, 'focusGroup');

// Selection follows activation (click, Enter, Space), not focus, because opening a tab starts a search.
function selectTab(tab, { focus = false } = {}) {
  activeTab = tab;
  for (const button of tabs) {
    const selected = button.dataset.tab === tab;
    button.setAttribute('aria-selected', String(selected));
    button.toggleAttribute('focusgroupstart', selected);
    if (!nativeFocusgroup) button.tabIndex = selected ? 0 : -1;
    if (selected && focus) button.focus();
  }
  for (const panel of panels) panel.hidden = panel.dataset.tab === tab ? false : 'until-found';
  routingCard.hidden = true;
  if (searchParams) {
    syncUrl(searchParams.query);
    runTab(tab);
  }
}

tablist.addEventListener('click', (event) => {
  const tab = event.target.closest('[role="tab"]');
  if (tab) selectTab(tab.dataset.tab);
});

// Find-in-page can reveal a hidden panel; select its tab so the two stay in sync.
for (const panel of panels) panel.addEventListener('beforematch', () => selectTab(panel.dataset.tab));

// Roving tabindex where the browser has no native focusgroup.
if (!nativeFocusgroup) {
  tablist.addEventListener('keydown', (event) => {
    const index = tabs.indexOf(document.activeElement);
    const target = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1 }[event.key];
    if (index < 0 || target === undefined) return;
    event.preventDefault();
    const next = tabs[(target + tabs.length) % tabs.length];
    for (const tab of tabs) tab.tabIndex = tab === next ? 0 : -1;
    next.focus();
  });
  // Tabbing back into the tablist lands on the selected tab.
  tablist.addEventListener('focusout', (event) => {
    if (tablist.contains(event.relatedTarget)) return;
    for (const tab of tabs) tab.tabIndex = tab.getAttribute('aria-selected') === 'true' ? 0 : -1;
  });
  for (const tab of tabs) tab.tabIndex = tab.getAttribute('aria-selected') === 'true' ? 0 : -1;
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  search();
});

for (const [slider] of sliders) slider.addEventListener('input', syncSliders);

comparison.addEventListener('click', (event) => {
  const pivot = event.target.closest('.pivot');
  if (!pivot) return;
  queryInput.value = pivot.dataset.query;
  search();
  queryInput.focus();
});

document.querySelector('#examples').addEventListener('click', (event) => {
  const example = event.target.closest('.example');
  if (!example) return;
  queryInput.value = example.dataset.query;
  search();
});

function link(id) {
  for (const row of comparison.querySelectorAll('tr[data-id]')) row.classList.toggle('linked', row.dataset.id === id);
}
comparison.addEventListener('pointerover', (event) => link(event.target.closest('tr[data-id]')?.dataset.id));
comparison.addEventListener('pointerleave', () => link(undefined));
comparison.addEventListener('focusin', (event) => link(event.target.closest('tr[data-id]')?.dataset.id));
comparison.addEventListener('focusout', () => link(undefined));

// Autocomplete: ARIA combobox with a listbox popup; focus stays on the input.
let activeIndex = -1;
let countTimer;

const normalize = (text) => text.toLowerCase().replaceAll('_', ' ');
const options = () => [...suggestions.querySelectorAll('[role="option"]')];

function highlight(name, term) {
  const at = term ? normalize(name).indexOf(term) : -1;
  if (at < 0) return [name];
  return [name.slice(0, at), element('mark', {}, name.slice(at, at + term.length)), name.slice(at + term.length)];
}

function setActive(index) {
  const items = options();
  items[activeIndex]?.setAttribute('aria-selected', 'false');
  activeIndex = items.length ? (index + items.length) % items.length : -1;
  const item = items[activeIndex];
  if (!item) {
    queryInput.removeAttribute('aria-activedescendant');
    return;
  }
  item.setAttribute('aria-selected', 'true');
  queryInput.setAttribute('aria-activedescendant', item.id);
  item.scrollIntoView({ block: 'nearest' });
}

function closeSuggestions() {
  suggestions.hidden = true;
  queryInput.setAttribute('aria-expanded', 'false');
  queryInput.removeAttribute('aria-activedescendant');
  activeIndex = -1;
}

function openSuggestions() {
  const term = normalize(queryInput.value.trim());
  const matches = contactTypes.filter((type) => normalize(type.name).includes(term));
  activeIndex = -1;
  queryInput.removeAttribute('aria-activedescendant');
  suggestions.replaceChildren(...matches.map((type, index) => {
    const option = element('li', { id: `suggestion-${index}`, className: 'suggestion' },
      element('span', { className: 'suggestion-name' }, ...highlight(type.name, term)),
      element('span', { className: 'suggestion-count' }, numberFormat.format(type.occurrences)));
    option.setAttribute('role', 'option');
    option.setAttribute('aria-selected', 'false');
    option.dataset.name = type.name;
    return option;
  }));
  const open = matches.length > 0 && !(matches.length === 1 && matches[0].name === queryInput.value.trim());
  suggestions.hidden = !open;
  queryInput.setAttribute('aria-expanded', String(open));

  // Debounced so screen readers are not spammed while typing.
  clearTimeout(countTimer);
  countTimer = setTimeout(() => {
    suggestionCount.textContent = open ? `${matches.length} contact type${matches.length === 1 ? '' : 's'} available` : '';
  }, 500);
}

function choose(name) {
  queryInput.value = name;
  closeSuggestions();
  search();
}

queryInput.addEventListener('input', openSuggestions);
queryInput.addEventListener('focus', () => {
  if (contactTypes.length && !queryInput.value.trim()) openSuggestions();
});
queryInput.addEventListener('blur', closeSuggestions);
queryInput.addEventListener('keydown', (event) => {
  const open = !suggestions.hidden;
  switch (event.key) {
    case 'ArrowDown':
    case 'ArrowUp':
      event.preventDefault();
      if (!open) openSuggestions();
      setActive(activeIndex === -1 && event.key === 'ArrowUp' ? -1 : activeIndex + (event.key === 'ArrowDown' ? 1 : -1));
      break;
    case 'Enter':
      if (open && activeIndex >= 0) {
        event.preventDefault();
        choose(options()[activeIndex].dataset.name);
      } else {
        closeSuggestions();
      }
      break;
    case 'Escape':
      if (open) {
        event.preventDefault();
        closeSuggestions();
      }
      break;
    case 'Tab':
      closeSuggestions();
      break;
  }
});

// pointerdown keeps focus in the input, so blur does not close the list before the click lands.
suggestions.addEventListener('pointerdown', (event) => event.preventDefault());
suggestions.addEventListener('click', (event) => {
  const option = event.target.closest('[role="option"]');
  if (option) choose(option.dataset.name);
});

async function init() {
  const params = new URLSearchParams(location.search);
  restore(params);
  try {
    const response = await fetch('/search/api/contact-types');
    const types = await response.json();
    if (!response.ok) throw new Error(types.error ?? `HTTP ${response.status}`);
    contactTypes = types;
    setStatus(`${types.length} contact types loaded.`);
  } catch (error) {
    setStatus(`Could not load contact types: ${error.message}`, true);
  }
  if (queryInput.value.trim()) search();
}

const colorSchemeMeta = document.querySelector('meta[name="color-scheme"]');

function applyColorScheme(stored) {
  colorSchemeMeta.content = stored === 'dark' ? 'dark' : 'light';
}

document.querySelector('#theme-toggle').addEventListener('click', () => {
  const target = colorSchemeMeta.content === 'dark' ? 'light' : 'dark';
  applyColorScheme(target);
  try {
    if (target === 'dark') localStorage.setItem('color-scheme', target);
    else localStorage.removeItem('color-scheme');
  } catch (error) {
    console.warn('Could not save the theme:', error);
  }
});

addEventListener('storage', (event) => {
  if (event.key === 'color-scheme' || event.key === null) applyColorScheme(event.newValue);
});

init();

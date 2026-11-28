// Chats: history, streaming conversation, composer, previewable results.
import { $, api, ApiError, ago, append, clear, clock, diffLines, download, emit, fmtFixed, fmtInt, fmtMs, go, h, headers, icon, on, renderMarkdown, sparkline, state, toast, withKey, saveSettings } from './core.js';

const SUGGESTIONS = [
  ['Write a Rust function', 'Write a Rust function that reads a GGUF v3 header and returns the tensor count.'],
  ['Landing page', 'Make a simple landing page as one HTML file: hero, three numbers, a download button. Light theme.'],
  ['Explain a concept', 'Explain how a KV cache speeds up decoding, in five sentences.'],
  ['Summarize', 'Give me a three-bullet summary of the trade-offs between Q4_K_M and Q8_0 quantization.'],
];

function groupOf(ms) {
  const day = 86400000, start = new Date().setHours(0, 0, 0, 0);
  if (ms >= start) return 'Today';
  if (ms >= start - day) return 'Yesterday';
  if (ms >= start - 7 * day) return 'Previous 7 days';
  return 'Older';
}

function markSnippet(text) {
  const frag = document.createDocumentFragment();
  let on_ = false;
  for (const part of text.split(/([\u0001\u0002])/)) {
    if (part === '\u0001') on_ = true; else if (part === '\u0002') on_ = false;
    else if (part) frag.appendChild(on_ ? h('mark', null, part) : document.createTextNode(part));
  }
  return frag;
}

function chips(stats) {
  if (!stats) return [];
  const out = [];
  if (stats.decode_tps) out.push(h('span', { class: 'chip accent' }, icon('zap'), stats.decode_tps.toFixed(1) + ' t/s'));
  if (stats.ttft_ms) out.push(h('span', { class: 'chip' }, 'TTFT ' + Math.round(stats.ttft_ms) + ' ms'));
  if (stats.output_tokens) out.push(h('span', { class: 'chip' }, fmtInt(stats.output_tokens) + ' tok'));
  if (stats.prompt_tokens) out.push(h('span', { class: 'chip' }, 'prompt ' + fmtInt(stats.prompt_tokens) + (stats.cached_tokens ? ` (${fmtInt(stats.cached_tokens)} cached)` : '')));
  return out;
}

// The turn of conversation `id` in flight now, as the UI's metrics stream reports it (`chats` of the
// tick: the hub's own record of the turn, joined to the engine's `/v1/stats` entry for its request).
// Any tab showing the conversation reads the same record, whichever tab sent the turn.
// Turns whose stored answer a page has already read: a turn is listed live for a moment after its
// answer is stored, and must not be counted twice.
const finished = new Set();
export function liveTurn(id) {
  const turns = (state.snapshot?.chats || []).filter((c) => id != null && c.conversation_id === id && !finished.has(c.request_id));
  return turns.length ? turns.reduce((a, b) => (b.elapsed_ms < a.elapsed_ms ? b : a)) : null;
}

// The chat header: the figures of this conversation only. Engine-wide figures (every chat summed,
// memory, devices) are on the Dashboard.
function chatBar(view) {
  const cell = (key, iconName, label, unit, extra, cls = '') => {
    const value = h('span', { dataset: { v: key } }, '—'), src = h('div', { class: 'sb lb-src', dataset: { src: key } }, '');
    return h('div', { class: 'lb-cell ' + cls, dataset: { cell: key } }, h('div', { class: 'k' }, icon(iconName), label), h('div', { class: 'v' }, value, unit ? h('small', null, unit) : null), extra, src);
  };
  const ctxBar = h('div', { class: 'bar kv' }, h('i', { style: { '--p': 0 } }));
  const sp = h('svg', { class: 'spark', viewBox: '0 0 56 22', style: { color: 'var(--accent-2)' } });
  const more = h('div', { class: 'livebar-more' });
  const root = h('div', { class: 'livebar', id: 'livebar', dataset: { scope: 'conversation' } },
    h('div', { class: 'livebar-main' },
      h('div', { class: 'lb-model', title: 'Models', onclick: () => go('models') }, h('span', { class: 'pdot idle' }), h('div', null, h('div', { class: 'nm' }, 'No model'), h('div', { class: 'sb' }, '—'))),
      cell('decode', 'zap', 'Generation', 't/s', sp, 'hero'),
      cell('prefill', 'bar', 'Prompt', 't/s'),
      cell('ttft', 'timer', 'TTFT', 'ms'),
      cell('out', 'activity', 'Output', 'tok'),
      cell('ctx', 'layers', 'Context', '', ctxBar),
      cell('turns', 'message', 'This chat', 'turns'),
      h('div', { class: 'lb-spacer' }),
      h('div', { class: 'lb-actions' }, h('a', { class: 'btn btn-ghost btn-sm', href: '#/dashboard', title: 'Engine-wide figures: every chat summed, memory, KV pool' }, icon('activity'), 'All chats'),
        h('button', { class: 'ibtn lb-toggle', title: 'More figures of this chat', onclick: () => root.classList.toggle('open') }, icon('chevron-d')))),
    more);
  const row = (key, label) => h('div', null, label, h('b', { dataset: { more: key } }, '—'));
  append(more, [row('tokens', 'Tokens in / out (this chat)'), row('avg-decode', 'Average generation (this chat)'), row('avg-prefill', 'Average prompt rate (this chat)'),
    row('cached', 'Cached prompt tokens (last turn)'), row('spec', 'Speculation (this turn)'), row('blocks', 'KV blocks held (this turn)')]);
  // A figure not known yet says why under it, instead of a bare dash.
  let liveNow = false;
  const set = (key, text, src, title) => {
    const v = $(`[data-v="${key}"]`, root); v.textContent = text; v.closest('.lb-cell').title = title || '';
    const why = text !== '—' ? '' : liveNow ? 'waiting for the engine' : view.id == null ? 'no turn yet' : 'not measured';
    $(`[data-src="${key}"]`, root).textContent = text === '—' ? why : src || '';
  };
  const setMore = (key, text) => { $(`[data-more="${key}"]`, root).textContent = text; };
  let series = [], seriesFor = null;
  root.paint = () => {
    if (seriesFor !== view.id) { series = []; seriesFor = view.id; clear(sp); }
    const live = liveTurn(view.id), sum = view.summary, last = sum?.last || null, window = state.snapshot?.window;
    liveNow = !!live;
    const none = view.id == null ? 'no turn yet' : 'no finished turn yet';
    const busy = live || view.busy;
    // Model and this chat's own state
    const chatModel = (state.engine?.slots || []).flatMap((s) => s.models.filter((m) => m.kind === 'chat'));
    $('.nm', root).textContent = live?.model || view.model || chatModel.find((m) => m.ready)?.name || 'No model';
    const phase = live ? (live.engine_phase === 'queued' ? 'Queued' : live.state === 'generating' ? 'Generating' : 'Reading prompt') : view.id == null ? 'New chat' : 'Idle';
    $('.lb-model .sb', root).textContent = phase;
    $('.lb-model .pdot', root).className = 'pdot ' + (live ? (live.state === 'generating' ? 'gen' : 'read') : 'idle');
    // Generation: this turn's own rate while it streams, else the last turn's.
    if (live?.decode_tps) { series.push(live.decode_tps); if (series.length > 120) series.shift(); }
    const decode = live?.decode_tps ?? (live ? null : last?.decode_tps || null);
    set('decode', decode ? decode.toFixed(1) : '—', live ? (live.decode_tps ? 'live · this turn' : 'this turn') : last ? 'last turn' : '', live ? `${fmtInt(live.tokens)} tokens so far (${live.tokens_source === 'engine' ? 'the engine\'s count' : 'chunks relayed'})` : last ? `last turn: ${fmtInt(last.output_tokens)} tokens in ${fmtMs(last.decode_ms)} after the first` : '');
    $('[data-cell="decode"]', root).classList.toggle('idle', !live);
    sparkline(sp, series);
    const prefill = live ? live.prefill_tps : last?.prefill_tps;
    set('prefill', prefill ? fmtInt(prefill) : '—', live ? 'this turn' : last ? 'last turn' : '', 'Prompt tokens over time to first token' + (last?.cached_tokens ? ` · ${fmtInt(last.cached_tokens)} were cached` : ''));
    const ttft = live ? live.ttft_ms : last?.ttft_ms;
    set('ttft', ttft ? fmtInt(ttft) : live ? fmtInt(live.elapsed_ms) + '…' : '—', live ? (live.ttft_ms ? 'this turn' : 'waiting') : last ? 'last turn' : '', 'Time from sending to the first token, this conversation');
    set('out', live ? fmtInt(live.tokens) : last ? fmtInt(last.output_tokens) : '—', live ? 'this turn' : last ? 'last turn' : '');
    // Context: what this conversation holds of the served window.
    const ctx = live ? live.context.tokens : sum?.context_tokens;
    const exact = live ? live.context.exact : sum?.context_tokens != null;
    const p = ctx != null && window ? Math.min(1, ctx / window) : 0;
    set('ctx', ctx != null ? (exact ? '' : '~') + fmtInt(ctx) : '—', window ? `of ${window >= 1024 ? Math.round(window / 1024) + 'k' : window} window` : '', ctx != null ? `${exact ? 'Exact, the engine\'s count' : 'Estimate: the last exact size plus what was added since'}: ${fmtInt(ctx)} tokens${window ? ' of the ' + fmtInt(window) + '-token served window' : ''}` : 'Not measured yet');
    ctxBar.firstChild.style.setProperty('--p', p.toFixed(3)); ctxBar.classList.toggle('warn', p > 0.8);
    const turns = sum ? sum.turns + (live ? 1 : 0) : view.id == null ? 0 : null;
    set('turns', turns != null ? fmtInt(turns) : '—', sum?.decode_tps ? `avg ${sum.decode_tps.toFixed(1)} t/s` : '');
    $('[data-cell="turns"] .v small', root).textContent = turns === 1 ? 'turn' : 'turns';
    setMore('tokens', sum ? `${fmtInt(sum.prompt_tokens)} / ${fmtInt(sum.output_tokens)}` : none);
    setMore('avg-decode', sum?.decode_tps ? sum.decode_tps.toFixed(1) + ' t/s' : none);
    setMore('avg-prefill', sum?.prefill_tps ? fmtInt(sum.prefill_tps) + ' t/s' : none);
    setMore('cached', last?.prompt_tokens == null ? none : last.cached_tokens == null ? `not reported by the engine (of ${fmtInt(last.prompt_tokens)})` : `${fmtInt(last.cached_tokens)} of ${fmtInt(last.prompt_tokens)}`);
    const sx = live?.speculation;
    setMore('spec', sx?.rounds ? `${sx.tokens_per_round.toFixed(1)} tokens per round · ${Math.round(100 * sx.accepted / Math.max(1, sx.drafted))}% drafts accepted` : live ? 'none reported' : 'idle');
    setMore('blocks', live?.kv_blocks != null ? fmtInt(live.kv_blocks) : live ? 'not listed by the engine yet' : 'no turn running');
    if (busy && !live && view.busy) $('.lb-model .sb', root).textContent = 'Sending…';
  };
  return root;
}

export async function mountChat(root, rest) {
  const view = {
    id: null, title: 'New chat', model: null, summary: null, sent: new Set(), busy: false, abort: null, conversations: [], artifacts: [], openArtifact: null, pvMode: 'preview', device: 'desktop', lastUser: '', filter: '',
  };
  const histList = h('div', { class: 'hist-list' });
  const count = h('span', null, '0 conversations');
  const search = h('input', { placeholder: 'Search chats…', autocomplete: 'off' });
  const titleEl = h('div', { class: 'title' }, 'New chat');
  const headChips = h('span', { style: { display: 'contents' } });
  const inner = h('div', { class: 'chat-inner' });
  const scroll = h('div', { class: 'chat-scroll' }, inner);
  const input = h('textarea', { rows: 1, placeholder: 'Write a message…' });
  const sendBtn = h('button', { type: 'submit', class: 'send', title: 'Send' }, icon('send'));
  const ring = h('div', { class: 'ctx-ring', title: 'Context' }, (() => { const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); s.setAttribute('viewBox', '0 0 28 28'); s.innerHTML = '<circle class="tr" cx="14" cy="14" r="11"/><circle class="fl" cx="14" cy="14" r="11" style="--p:0"/>'; return s; })());
  const thinkBtn = h('button', { type: 'button', class: 'ibtn', title: 'Reasoning effort' }, icon('think'));
  const toolsBtn = h('button', { type: 'button', class: 'ibtn', title: 'Tools' }, icon('zap'));
  const composer = h('form', { class: 'composer' }, input, h('div', { class: 'bar' }, thinkBtn, toolsBtn, h('span', { class: 'hint' }, 'Enter send · Shift+Enter new line · Esc stop'), h('span', { style: { flex: '1' } }), ring, sendBtn));
  const chatCol = h('div', { class: 'chat-col' }, h('div', { class: 'chat-head' }, titleEl, headChips), scroll, h('div', { class: 'composer-wrap' }, composer));
  const pvHost = h('div', { style: { display: 'contents' } });
  const bar = chatBar(view);
  const shell = h('div', { class: 'chat-shell' }, h('div', { class: 'hist' },
    h('div', { class: 'hist-top' },
      h('button', { class: 'btn btn-primary', onclick: () => newChat(true) }, icon('newchat'), 'New chat ', h('span', { class: 'kbd' }, '⌘N')),
      h('div', { class: 'search-box' }, icon('search'), search)),
    histList, h('div', { class: 'hist-foot' }, count, h('span', null, 'SQLite'))), chatCol, pvHost);
  root.append(bar, shell);

  // This conversation's own figures, from the numbers stored with its answers.
  async function refreshSummary() {
    const id = view.id;
    const summary = id == null ? null : await api('conversations/' + id + '/stats').catch(() => null);
    if (id !== view.id) return;
    if (summary?.last?.request_id) finished.add(summary.last.request_id);
    view.summary = summary; bar.paint(); updateRing();
  }

  // ------------------------------------------------------------ history
  async function loadList(q = '') {
    if (q.trim()) {
      const found = await api('search?q=' + encodeURIComponent(q.trim())).catch(() => ({ conversations: [], messages: [] }));
      clear(histList);
      const rows = [...(found.conversations || []), ...(found.messages || [])];
      if (!rows.length) histList.append(h('div', { class: 'empty-hint' }, 'No matches'));
      for (const r of rows) histList.append(h('a', { class: 'hist-item', onclick: () => open(r.conversation_id ?? r.id) }, h('div', { class: 't' }, markSnippet(r.title_marked || r.title || '')), r.snippet ? h('div', { class: 'snip' }, markSnippet(r.snippet)) : null));
      return;
    }
    view.conversations = await api('conversations').catch(() => []);
    paintList();
  }
  function paintList() {
    clear(histList);
    count.textContent = view.conversations.length + (view.conversations.length === 1 ? ' conversation' : ' conversations');
    if (!view.conversations.length) { histList.append(h('div', { class: 'empty-hint' }, 'No conversations yet. Say hello.')); return; }
    let group = null;
    const sorted = [...view.conversations].sort((a, b) => (b.pinned - a.pinned) || (b.updated_at - a.updated_at));
    for (const c of sorted) {
      const g = c.pinned ? 'Pinned' : groupOf(c.updated_at);
      if (g !== group) { group = g; histList.append(h('div', { class: 'hist-grp' }, g)); }
      histList.append(h('a', { class: 'hist-item' + (c.id === view.id ? ' active' : ''), onclick: () => open(c.id) },
        h('div', { class: 't' }, c.pinned ? icon('pin') : null, h('span', { style: { overflow: 'hidden', textOverflow: 'ellipsis' } }, c.title)),
        h('div', { class: 'm' }, h('span', null, c.model || '—'), h('span', null, ago(c.updated_at))),
        h('div', { class: 'acts' },
          h('button', { class: 'ibtn', title: c.pinned ? 'Unpin' : 'Pin', onclick: (e) => { e.stopPropagation(); api('conversations/' + c.id, { method: 'PATCH', body: { pinned: !c.pinned } }).then(() => loadList()); } }, icon('pin', 'icon icon-sm')),
          h('button', { class: 'ibtn', title: 'Rename', onclick: (e) => { e.stopPropagation(); const t = prompt('Rename conversation', c.title); if (t && t.trim()) api('conversations/' + c.id, { method: 'PATCH', body: { title: t.trim() } }).then(() => { if (c.id === view.id) setTitle(t.trim()); loadList(); }); } }, icon('edit', 'icon icon-sm')),
          h('button', { class: 'ibtn', title: 'Delete', onclick: (e) => { e.stopPropagation(); if (confirm('Delete this conversation?')) api('conversations/' + c.id, { method: 'DELETE' }).then(() => { if (c.id === view.id) newChat(false); loadList(); }); } }, icon('trash', 'icon icon-sm')))));
    }
  }
  let searchTimer;
  search.addEventListener('input', () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => loadList(search.value), 160); });

  function setTitle(t) { view.title = t; titleEl.textContent = t; }

  // ------------------------------------------------------------ messages
  function engineStatus() {
    const slots = state.engine?.slots || [];
    const chatModel = slots.flatMap((s) => s.models.filter((m) => m.kind === 'chat').map((m) => ({ ...m, state: s.state, error: s.error })));
    return { chatModel, ready: chatModel.find((m) => m.ready && m.state === 'ready'), external: !!state.engine?.external, managed: !!state.engine?.managed };
  }

  function emptyState() {
    clear(inner);
    const { ready, chatModel, external, managed } = engineStatus();
    const box = h('div', { class: 'empty-chat' });
    const logo = h('div', { style: { width: '56px', height: '56px', borderRadius: '16px', background: 'var(--gradient-accent)', display: 'grid', placeItems: 'center', margin: '0 auto 14px', boxShadow: 'var(--glow-indigo)', color: '#fff' } }, icon('forge', 'icon icon-xl'));
    if (ready || external) {
      box.append(h('div', null, logo, h('h2', { style: { fontSize: '20px', fontWeight: '800' } }, 'What shall we build?'),
        h('div', { class: 'hint', style: { marginTop: '6px' } }, ready ? `Talking to ${ready.name} on this machine.` : 'Talking to the attached engine.'),
        h('div', { class: 'suggest' }, SUGGESTIONS.map(([t, p]) => h('button', { type: 'button', class: 'btn btn-secondary', style: { textAlign: 'left', justifyContent: 'flex-start' }, onclick: () => { input.value = p; grow(); input.focus(); } }, t)))));
    } else if (chatModel.some((m) => m.state === 'starting')) {
      box.append(h('div', null, logo, h('h2', { style: { fontSize: '18px', fontWeight: '800' } }, 'Loading model…'), h('div', { class: 'hint', style: { marginTop: '6px' } }, 'The engine is reading weights. You can follow it in Models.')));
    } else {
      box.append(h('div', null, logo, h('h2', { style: { fontSize: '18px', fontWeight: '800' } }, 'No model loaded'),
        h('div', { class: 'hint', style: { margin: '6px 0 14px' } }, managed ? 'Load a model and this page is ready to chat.' : 'No engine binary was found. Start the UI with --tenta-bin PATH.'),
        h('button', { class: 'btn btn-primary', onclick: () => go('models') }, icon('layers'), 'Open Models')));
    }
    inner.append(box);
  }

  function addMessage(role, data = {}) {
    const msg = h('div', { class: 'msg ' + (role === 'user' ? 'user' : 'ai') + (data.status === 'error' ? ' err' : '') });
    const txt = h('div', { class: 'txt' });
    const think = h('details', { class: 'think', hidden: true }, h('summary', null, icon('think'), h('span', null, 'Reasoning'), icon('chevron-d', 'icon icon-sm chev')), h('div', { class: 'tb' }));
    const meta = h('div', { class: 'msg-meta' });
    const cards = h('div');
    const body = h('div', { class: 'body' }, h('div', { class: 'who' }, role === 'user' ? 'You' : data.model || state.snapshot?.model || 'Assistant'), role === 'user' ? null : think, txt, cards, role === 'user' ? null : meta);
    msg.append(h('div', { class: 'av' }, role === 'user' ? icon('user') : icon('forge')), body);
    inner.appendChild(msg);
    const m = { msg, txt, think, meta, cards, text: '', reasoning: '' };
    if (data.content != null) setText(m, data.content, data);
    if (data.reasoning) setReasoning(m, data.reasoning, false);
    if (role !== 'user') fillMeta(m, data);
    return m;
  }
  function setText(m, text, data = {}) {
    m.text = text;
    if (m.msg.classList.contains('user')) { m.txt.textContent = text; return; }
    renderMarkdown(m.txt, text, { onPreview: (lang, code) => previewSnippet(lang, code) });
  }
  function setReasoning(m, text, live) {
    m.reasoning = text;
    m.think.hidden = !text || state.settings.show_thinking === false;
    $('.tb', m.think).textContent = text;
    m.think.classList.toggle('live', live);
    $('span', m.think).textContent = live ? 'Thinking…' : 'Reasoning';
    if (live) m.think.open = true;
  }
  function fillMeta(m, data) {
    clear(m.meta);
    append(m.meta, chips(data.stats));
    if (data.status === 'cancelled') m.meta.append(h('span', { class: 'chip warning' }, 'stopped'));
    const acts = h('div', { class: 'msg-acts' },
      h('button', { class: 'ibtn', title: 'Copy', onclick: () => navigator.clipboard?.writeText(m.text).then(() => toast('Copied')) }, icon('copy')),
      h('button', { class: 'ibtn', title: 'Regenerate', onclick: () => regenerate() }, icon('refresh')),
      data.request_id ? h('button', { class: 'ibtn', title: 'Inspect request', onclick: () => go('requests/' + data.request_id) }, icon('code')) : null);
    if (m.text || data.request_id) m.meta.append(acts);
  }
  function artifactCards(m, list) {
    clear(m.cards);
    for (const a of list || []) {
      m.cards.append(h('div', { class: 'result-card', style: { cursor: 'pointer' }, onclick: () => openArtifact(a.id) },
        h('div', { class: 'ri' }, icon(a.kind === 'svg' ? 'image' : 'monitor')),
        h('div', null, h('div', { class: 'rn' }, a.kind === 'svg' ? 'image.svg' : 'page.html'), h('div', { class: 'rs' }, `${a.kind.toUpperCase()} · version ${a.version}`)),
        h('span', { class: 'go' }, icon('chevron-r'))));
    }
  }
  const nearBottom = () => scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 140;
  const toBottom = (force) => { if (force || nearBottom()) scroll.scrollTop = scroll.scrollHeight; };

  async function open(id) {
    if (view.busy) return;
    view.id = id;
    location.hash = '#/chat/' + id;
  }
  async function load(id) {
    view.id = id;
    closePreview();
    const [c, msgs, arts] = await Promise.all([api('conversations/' + id), api('conversations/' + id + '/messages'), api('conversations/' + id + '/artifacts').catch(() => [])]).catch((e) => { toast(e.message, 'error'); return []; });
    if (!c) { newChat(false); return; }
    view.artifacts = arts;
    view.model = c.model || null;
    setTitle(c.title);
    clear(inner);
    for (const m of msgs) {
      const mm = addMessage(m.role, { ...m, model: c.model });
      if (m.role === 'user') view.lastUser = m.content;
      if (m.artifacts?.length) artifactCards(mm, m.artifacts);
    }
    toBottom(true);
    paintList();
    refreshSummary();
    if (arts.length) openArtifact(arts.at(-1).id);
  }
  function newChat(navigate) {
    view.id = null; view.model = null; view.summary = null; bar.paint(); updateRing(); setTitle('New chat'); view.artifacts = []; closePreview(); emptyState(); paintList();
    if (navigate && location.hash !== '#/chat/new') location.hash = '#/chat/new';
    input.focus();
  }

  // ------------------------------------------------------------ sending
  function params() {
    const s = state.settings, p = {};
    for (const k of ['temperature', 'top_p', 'top_k', 'repetition_penalty', 'max_tokens', 'seed']) if (s[k] !== undefined && s[k] !== null && s[k] !== '') p[k] = s[k];
    if (s.reasoning_effort && s.reasoning_effort !== 'default') p.reasoning_effort = s.reasoning_effort;
    return p;
  }
  function setBusy(b) { view.busy = b; sendBtn.classList.toggle('stop', b); sendBtn.replaceChildren(icon(b ? 'stop' : 'send')); sendBtn.title = b ? 'Stop (Esc)' : 'Send'; }
  async function send(content) {
    content = content.trim();
    if (!content || view.busy) return;
    if (!inner.querySelector('.msg')) clear(inner);
    view.lastUser = content;
    addMessage('user', { content });
    input.value = ''; grow();
    const ai = addMessage('ai', { model: engineStatus().ready?.name });
    ai.txt.classList.add('caret-blink');
    toBottom(true);
    setBusy(true); bar.paint();
    view.abort = new AbortController();
    let acc = '', think = '', meta = null, final = null, failure = null;
    try {
      const response = await fetch(withKey('/ui/api/chat'), { method: 'POST', headers: headers(), signal: view.abort.signal, body: JSON.stringify({ conversation_id: view.id, content, params: params(), tools: !!state.settings.tools }) });
      if (!response.ok) {
        const body = await response.json().catch(() => ({}));
        throw new ApiError(body.error || response.statusText, response.status, body);
      }
      const reader = response.body.getReader(), decoder = new TextDecoder();
      let buffer = '', frame = 0;
      const paint = () => { frame = 0; if (think) setReasoning(ai, think, !acc); if (acc) { setReasoning(ai, think, false); ai.txt.classList.add('caret-blink'); renderMarkdown(ai.txt, acc, { onPreview: previewSnippet }); ai.text = acc; } toBottom(false); };
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let cut;
        while ((cut = buffer.indexOf('\n\n')) >= 0) {
          const raw = buffer.slice(0, cut); buffer = buffer.slice(cut + 2);
          const name = /^event: (.*)$/m.exec(raw)?.[1], data = /^data: (.*)$/m.exec(raw)?.[1];
          if (!name || !data) continue;
          const payload = JSON.parse(data);
          if (name === 'meta') { meta = payload; view.sent.add(payload.request_id); if (!view.id) { view.id = payload.conversation_id; history.replaceState(null, '', '#/chat/' + view.id); refreshSummary(); loadList(search.value); api('conversations/' + view.id).then((c) => { if (c && view.id === c.id) setTitle(c.title); }).catch(() => {}); } $('.who', ai.msg).textContent = payload.model; }
          else if (name === 'delta') { if (payload.kind === 'reasoning') think += payload.text; else acc += payload.text; if (!frame) frame = requestAnimationFrame(paint); }
          else if (name === 'error') failure = payload;
          else if (name === 'done') final = payload;
        }
      }
      cancelAnimationFrame(frame); paint();
    } catch (e) {
      if (e.name !== 'AbortError') failure = failure || { message: e.message, kind: e.body?.kind || 'client' };
    }
    ai.txt.classList.remove('caret-blink');
    setBusy(false);
    if (failure) {
      ai.msg.classList.add('err');
      if (!acc) ai.txt.textContent = failure.message || 'The request failed.';
      else toast(failure.message || 'The stream was interrupted.', 'error');
      if (failure.kind === 'no_model') ai.txt.append(' ', h('a', { href: '#/models', style: { color: 'var(--accent-2)' } }, 'Open Models'));
    }
    if (final) {
      fillMeta(ai, { stats: final.stats, status: final.status, request_id: final.request_id });
      if (final.artifacts?.length) { artifactCards(ai, final.artifacts); view.artifacts = await api('conversations/' + view.id + '/artifacts').catch(() => view.artifacts); openArtifact(final.artifacts.at(-1).id); }
    } else if (!failure) fillMeta(ai, { status: 'cancelled', stats: null });
    if (meta && !view.title.length) setTitle(content.slice(0, 60));
    if (meta) { const c = await api('conversations/' + view.id).catch(() => null); if (c) setTitle(c.title); }
    loadList(search.value);
    await refreshSummary();
  }
  function regenerate() { if (view.lastUser && !view.busy) send(view.lastUser); }
  function stop() { view.abort?.abort(); }

  composer.addEventListener('submit', (e) => { e.preventDefault(); view.busy ? stop() : send(input.value); });
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!view.busy) send(input.value); } });
  const onKey = (e) => { if (e.key === 'Escape' && view.busy) stop(); };
  document.addEventListener('keydown', onKey);
  function grow() { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 200) + 'px'; }
  input.addEventListener('input', grow);

  thinkBtn.addEventListener('click', async () => {
    const order = ['default', 'low', 'medium', 'high'];
    const next = order[(order.indexOf(state.settings.reasoning_effort || 'default') + 1) % order.length];
    await saveSettings({ reasoning_effort: next });
    paintThink();
  });
  function paintThink() { const v = state.settings.reasoning_effort || 'default'; thinkBtn.classList.toggle('on', v !== 'default'); thinkBtn.title = 'Reasoning effort: ' + v; }
  paintThink();
  toolsBtn.addEventListener('click', async () => { await saveSettings({ tools: !state.settings.tools }); paintTools(); });
  function paintTools() { const on = !!state.settings.tools; toolsBtn.classList.toggle('on', on); toolsBtn.title = on ? 'Tools on: the model can read the time and calculate' : 'Tools off (click to let the model read the time and calculate)'; }
  paintTools();

  // The composer's ring: what this conversation holds of the served window.
  function updateRing() {
    const live = liveTurn(view.id), window = state.snapshot?.window;
    const ctx = live ? live.context.tokens : view.summary?.context_tokens;
    const p = ctx != null && window ? Math.min(1, ctx / window) : 0;
    $('.fl', ring).style.setProperty('--p', p.toFixed(3));
    ring.title = ctx != null ? `This chat's context: ${live && !live.context.exact ? '~' : ''}${fmtInt(ctx)}${window ? ' / ' + fmtInt(window) : ''} tokens` : 'This chat\'s context: not measured yet';
  }
  // A turn of this conversation that ended (in this tab or another) brings its stored figures and,
  // when another tab sent it, its messages.
  function onReq(e) {
    // A conversation another tab has just started appears in this tab's list at once.
    if (e?.phase === 'queued' && e.conversation_id != null && !view.conversations.some((c) => c.id === e.conversation_id) && !search.value.trim()) loadList();
    if (e?.conversation_id == null || e.conversation_id !== view.id) return;
    if (e.phase === 'done' || e.phase === 'aborted') {
      if (view.sent.has(e.request_id) || view.busy) refreshSummary(); else load(view.id);
    }
  }
  const offs = [on('tick', () => { bar.paint(); updateRing(); }), on('snapshot', () => bar.paint()), on('req', onReq), on('engine', () => { bar.paint(); if (!inner.querySelector('.msg')) emptyState(); })];

  // ------------------------------------------------------------ preview panel
  function closePreview() { clear(pvHost); shell.classList.remove('preview'); view.openArtifact = null; }
  function previewSnippet(lang, code) {
    const a = { id: null, kind: lang === 'svg' ? 'svg' : 'html', content: code, version: 0 };
    showPreview(a, [a]);
  }
  async function openArtifact(id) {
    const list = view.artifacts.length ? view.artifacts : await api('conversations/' + view.id + '/artifacts').catch(() => []);
    view.artifacts = list;
    const a = list.find((x) => x.id === id);
    if (a) showPreview(a, list.filter((x) => x.kind === a.kind));
  }
  function showPreview(a, versions) {
    view.openArtifact = a;
    shell.classList.add('preview');
    const idx = versions.findIndex((v) => v === a || (v.id != null && v.id === a.id));
    const prev = idx > 0 ? versions[idx - 1] : null;
    const seg = (items, active, set) => h('div', { class: 'segmented' }, items.map(([k, label, title]) => h('button', { class: active === k ? 'active' : '', title, onclick: () => { set(k); showPreview(a, versions); } }, label)));
    const body = h('div', { class: 'pv-body' });
    if (view.pvMode === 'preview') {
      const frame = h('div', { class: 'pv-frame' + (view.device === 'phone' ? ' phone' : '') });
      if (a.id != null) {
        // A one-artifact token, never the UI key: the frame's scripts can read its own address.
        const preview = h('iframe', { sandbox: 'allow-scripts', title: 'Result preview' });
        frame.append(preview);
        api('artifact-token/' + a.id).then((r) => { preview.src = '/ui/artifact/' + a.id + '?t=' + encodeURIComponent(r.token); }).catch(() => {});
      }
      else frame.append(h('iframe', { sandbox: 'allow-scripts', srcdoc: a.content, title: 'Result preview' }));
      body.append(frame);
    } else if (view.pvMode === 'code') body.append(h('div', { class: 'codeblk', style: { margin: '0', height: '100%' } }, h('pre', { style: { height: '100%', overflow: 'auto' } }, a.content)));
    else {
      const d = h('div', { class: 'diff' });
      if (!prev) d.append(h('span', { class: 'same' }, 'This is the first version: nothing to compare with.'));
      else for (const l of diffLines(prev.content, a.content)) d.append(h('span', { class: l.t === '+' ? 'add' : l.t === '-' ? 'del' : 'same' }, (l.t === ' ' ? '  ' : l.t + ' ') + l.s));
      body.append(d);
    }
    const name = a.kind === 'svg' ? 'image.svg' : 'page.html';
    clear(pvHost).append(h('div', { class: 'pv' },
      h('div', { class: 'pv-head' }, h('div', { class: 'nm' }, icon(a.kind === 'svg' ? 'image' : 'monitor'), name),
        seg([['preview', 'Preview'], ['code', 'Code'], ['diff', 'Diff']], view.pvMode, (k) => { view.pvMode = k; }),
        h('span', { style: { flex: '1' } }),
        view.pvMode === 'preview' ? seg([['desktop', icon('monitor'), 'Desktop'], ['phone', icon('panel'), 'Phone']], view.device, (k) => { view.device = k; }) : null,
        h('button', { class: 'ibtn', title: 'Refresh', onclick: () => showPreview(a, versions) }, icon('refresh')),
        h('button', { class: 'ibtn', title: 'Save', onclick: () => download(name, a.content, a.kind === 'svg' ? 'image/svg+xml' : 'text/html') }, icon('download')),
        h('button', { class: 'ibtn', title: 'Close', onclick: closePreview }, icon('x'))),
      body,
      h('div', { class: 'pv-foot' }, h('div', { class: 'pv-ver' }, versions.map((v, i) => h('span', { class: v === a || (v.id != null && v.id === a.id) ? 'on' : '', onclick: () => showPreview(v, versions) }, 'v' + (i + 1)))),
        h('span', { style: { flex: '1' } }), h('span', null, 'sandbox · no network'), h('span', null, 'rendered locally'))));
  }

  // ------------------------------------------------------------ boot
  await loadList();
  const target = rest[0];
  if (target && target !== 'new' && /^\d+$/.test(target)) await load(Number(target));
  else if (target === 'new') newChat(false);
  else emptyState();
  if (!target && view.conversations.length === 0) emptyState();
  input.focus();
  return () => { offs.forEach((f) => f()); document.removeEventListener('keydown', onKey); view.abort?.abort(); };
}

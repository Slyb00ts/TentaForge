// Requests inspector: every chat request with its timings, tokens, input and output.
import { $, api, clear, clock, fmtFixed, fmtInt, fmtMs, go, h, icon, toast } from './core.js';

const chip = (s) => ({ ok: h('span', { class: 'chip success' }, h('span', { class: 'dot' }), 'ok'), error: h('span', { class: 'chip danger' }, h('span', { class: 'dot' }), 'error'), cancelled: h('span', { class: 'chip warning' }, h('span', { class: 'dot' }), 'stopped') }[s] || h('span', { class: 'chip' }, s));
const tps = (r) => (r.decode_ms > 0 && r.output_tokens > 1 ? (r.output_tokens - 1) / (r.decode_ms / 1000) : null);

export async function mountRequests(root, rest) {
  let list = [], filter = 'all', query = '', selected = rest[0] || null, tab = 'input';
  const listEl = h('div', { class: 'insp-list' }), detail = h('div', { style: { padding: '20px 26px', overflowY: 'auto' } });
  const search = h('input', { placeholder: 'Search by ID, model, text…' });
  const chips = h('div', { style: { display: 'contents' } });
  const matches = (r) => (filter === 'all' || (filter === 'errors' ? r.status === 'error' : filter === 'stopped' ? r.status === 'cancelled' : r.status === 'ok')) && (!query || (r.id + ' ' + r.model).toLowerCase().includes(query));
  const paintChips = () => { clear(chips); for (const [k, l] of [['all', 'All'], ['ok', 'OK'], ['errors', 'Errors'], ['stopped', 'Stopped']]) chips.append(h('button', { class: 'filter-chip' + (filter === k ? ' active' : ''), onclick: () => { filter = k; paintChips(); paintList(); } }, l)); };

  function paintList() {
    clear(listEl);
    const rows = list.filter(matches);
    if (!rows.length) listEl.append(h('div', { class: 'empty-hint' }, list.length ? 'No request matches' : 'No requests yet. Send a message in Chats.'));
    for (const r of rows) listEl.append(h('div', { class: 'req' + (r.id === selected ? ' active' : ''), onclick: () => { selected = r.id; history.replaceState(null, '', '#/requests/' + r.id); paintList(); showDetail(); } },
      h('div', { class: 'r1' }, h('span', { class: 'mono', style: { fontFamily: 'var(--mono)' } }, r.id), chip(r.status), h('span', { style: { marginLeft: 'auto', color: 'var(--text-3)', fontWeight: 500, fontSize: '11px' } }, clock(r.started_at))),
      h('div', { class: 'r2' }, h('span', null, r.model), h('span', null, 'prompt ', h('b', null, fmtInt(r.prompt_tokens))), h('span', null, 'out ', h('b', null, fmtInt(r.output_tokens))), h('span', null, h('b', null, fmtFixed(tps(r))), ' t/s'))));
  }

  async function showDetail() {
    clear(detail);
    if (!selected) { detail.append(h('div', { class: 'state-box' }, h('b', null, 'Select a request'), 'Its timeline, input and output appear here.')); return; }
    const r = await api('requests/' + selected).catch((e) => { detail.append(h('div', { class: 'err-box' }, e.message)); return null; });
    if (!r) return;
    const total = r.total_ms || 1, ttft = Math.min(r.ttft_ms || 0, total), decode = r.decode_ms || 0, queue = Math.max(0, total - ttft - decode);
    const pct = (v) => Math.max(0, (v / total) * 100).toFixed(1) + '%';
    const fact = (k, v) => h('div', null, h('span', null, k), h('b', null, v));
    const input = r.input || {};
    const curl = `curl -N http://127.0.0.1:PORT/v1/chat/completions \\\n  -H "Authorization: Bearer $TENTA_KEY" -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(input).replace(/'/g, "'\\''")}'`;
    const tabBody = h('div');
    const paintTab = () => {
      clear(tabBody);
      const code = (label, text) => tabBody.append(h('div', { class: 'codeblk', style: { marginTop: '0' } }, h('div', { class: 'ch' }, h('span', null, label)), h('pre', null, text)));
      if (tab === 'input') for (const m of input.messages || []) code(`${m.role}`, typeof m.content === 'string' ? m.content : JSON.stringify(m.content, null, 2));
      else if (tab === 'output') code('assistant', r.output || r.error || '(empty)');
      else if (tab === 'params') { const { messages, ...rest_ } = input; code('parameters', JSON.stringify(rest_, null, 2)); }
      else code('raw request', JSON.stringify(r, null, 2));
    };
    detail.append(
      h('div', { style: { display: 'flex', alignItems: 'center', gap: '10px' } }, h('h3', { style: { font: '800 16px var(--mono)' } }, r.id), chip(r.status), h('span', { style: { flex: '1' } }),
        h('button', { class: 'btn btn-secondary btn-sm', onclick: () => navigator.clipboard?.writeText(curl).then(() => toast('Copied as curl')) }, icon('copy'), 'Copy as curl'),
        r.conversation_id ? h('button', { class: 'btn btn-secondary btn-sm', onclick: () => go('chat/' + r.conversation_id) }, icon('message'), 'Open in chat') : null),
      h('div', { class: 'hint', style: { marginTop: '3px' } }, `POST /v1/chat/completions · ${r.model} · ${new Date(r.started_at).toLocaleString('en-GB')}`),
      h('div', { style: { marginTop: '16px', fontSize: '10.5px', textTransform: 'uppercase', letterSpacing: '.09em', color: 'var(--text-3)', fontWeight: 700 } }, 'Request timeline'),
      h('div', { class: 'tl' }, h('i', { class: 'q', style: { width: pct(queue) } }, ''), h('i', { class: 'p', style: { width: pct(ttft) }, title: 'Queue and prefill: ' + fmtMs(r.ttft_ms) }, ttft / total > 0.12 ? 'prefill ' + fmtMs(r.ttft_ms) : ''), h('i', { class: 'd', style: { width: pct(decode) } }, 'decode ' + fmtMs(decode))),
      h('div', { class: 'legend', style: { display: 'flex', gap: '16px' } }, h('span', null, h('i', { style: { background: 'var(--text-3)' } }), 'other'), h('span', null, h('i', { style: { background: 'var(--info)' } }), 'queue + prefill'), h('span', null, h('i', { style: { background: 'var(--accent-1)' } }), 'decode')),
      h('div', { class: 'facts' }, fact('Total time', fmtMs(r.total_ms)), fact('TTFT', fmtMs(r.ttft_ms)), fact('Decode', fmtFixed(tps(r)) + ' t/s'), fact('Prefill', r.ttft_ms > 0 && r.prompt_tokens ? fmtInt(r.prompt_tokens / (r.ttft_ms / 1000)) + ' t/s' : '—'),
        fact('Prompt', fmtInt(r.prompt_tokens) + ' tok'), fact('From cache', r.cached_tokens != null ? `${fmtInt(r.cached_tokens)} (${r.prompt_tokens ? Math.round((r.cached_tokens / r.prompt_tokens) * 100) : 0}%)` : 'not reported'), fact('Output', fmtInt(r.output_tokens) + ' tok'), fact('Status', r.status)),
      r.error ? h('div', { class: 'err-box' }, r.error) : null,
      h('div', { class: 'tabs-bar' }, [['input', 'Input'], ['output', 'Output'], ['params', 'Parameters'], ['raw', 'Raw JSON']].map(([k, l]) => h('button', { class: 'tab' + (tab === k ? ' active' : ''), onclick: (e) => { tab = k; [...e.target.parentNode.children].forEach((b) => b.classList.toggle('active', b === e.target)); paintTab(); } }, l))),
      tabBody);
    paintTab();
  }

  async function refresh() { list = await api('requests').catch(() => list); if (!selected && list[0]) selected = list[0].id; paintList(); }
  root.append(h('div', { class: 'page', style: { padding: '0', display: 'flex', flexDirection: 'column' } },
    h('div', { style: { padding: '18px 26px 12px' } }, h('div', { class: 'breadcrumb' }, h('span', { class: 'crumb current' }, 'Requests')),
      h('div', { style: { display: 'flex', gap: '10px', alignItems: 'center', flexWrap: 'wrap' } }, h('div', { class: 'search-box', style: { flex: '1', maxWidth: '420px' } }, icon('search'), search), chips, h('span', { style: { flex: '1' } }), h('span', { class: 'hint' }, 'latest 500 · SQLite'))),
    h('div', { class: 'insp', style: { borderTop: '1px solid var(--border)', flex: '1', minHeight: 0 } }, listEl, detail)));
  search.addEventListener('input', () => { query = search.value.trim().toLowerCase(); paintList(); });
  paintChips(); await refresh(); await showDetail();
  const timer = setInterval(refresh, 4000);
  return () => clearInterval(timer);
}

// Settings: sampling, engine, API access, data, appearance. Saved to SQLite the moment they change.
import { $, api, clear, download, emit, h, icon, saveSettings, state, toast, loadSettings } from './core.js';

export async function mountSettings(root) {
  const S = () => state.settings;
  let section = 'sampling';
  const body = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '14px' } });
  const nav = h('div', { class: 'set-nav' });

  const toggle = (key, dflt = true) => { const t = h('div', { class: 'toggle' + ((S()[key] ?? dflt) ? ' on' : ''), role: 'switch', tabindex: 0 }); const flip = () => { const v = !(S()[key] ?? dflt); t.classList.toggle('on', v); saveSettings({ [key]: v }); }; t.addEventListener('click', flip); t.addEventListener('keydown', (e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); flip(); } }); return t; };
  const seg = (key, options, dflt) => h('div', { class: 'segmented' }, options.map(([v, l]) => { const b = h('button', { class: (S()[key] ?? dflt) === v ? 'active' : '', onclick: () => { saveSettings({ [key]: v }); [...b.parentNode.children].forEach((x) => x.classList.toggle('active', x === b)); } }, l); return b; }));
  const slider = (key, label, hint, min, max, step, dflt, dec) => { const out = h('output'); const rng = h('input', { class: 'rng', type: 'range', min, max, step, value: S()[key] ?? dflt }); const show = () => { out.textContent = Number(rng.value).toFixed(dec); }; show(); rng.addEventListener('input', show); rng.addEventListener('change', () => saveSettings({ [key]: Number(rng.value) })); return h('div', { class: 'slider-row' }, h('div', null, label, h('small', null, hint)), rng, out); };
  const numberRow = (key, label, hint, placeholder) => { const i = h('input', { class: 'input mono', style: { width: '140px' }, type: 'number', placeholder, value: S()[key] ?? '' }); i.addEventListener('change', () => saveSettings({ [key]: i.value === '' ? null : Number(i.value) })); return h('div', { class: 'row-set' }, h('div', { class: 'l' }, label, h('small', null, hint)), i); };
  const rowT = (label, hint, ctrl) => h('div', { class: 'row-set' }, h('div', { class: 'l' }, label, h('small', null, hint)), ctrl);
  const card = (ic, title, sub, ...kids) => h('div', { class: 'section-card' }, h('h3', null, icon(ic), title), h('div', { class: 'section-sub' }, sub), ...kids);

  const sections = {
    sampling: () => [
      card('think', 'Reasoning', 'How much the model may think before it answers. Models without reasoning ignore this.', seg('reasoning_effort', [['default', 'Default'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High']], 'default'), h('div', { style: { marginTop: '12px' } }, rowT('Show reasoning', 'Open while streaming, then collapsible', toggle('show_thinking', true)))),
      card('sliders', 'Sampling', 'Applied to new messages. Unset values use the model default.',
        slider('temperature', 'Temperature', '0 = always the most likely token', 0, 1.5, 0.05, 0.8, 2), slider('top_p', 'Top-p', 'nucleus probability', 0.05, 1, 0.05, 0.95, 2), slider('top_k', 'Top-k', 'number of candidates', 1, 100, 1, 40, 0), slider('repetition_penalty', 'Repetition penalty', '1.0 = none', 1, 1.5, 0.01, 1.0, 2),
        numberRow('max_tokens', 'Max tokens', 'Empty = until the answer ends', 'no limit'), numberRow('seed', 'Seed', 'Empty = random; set for repeatability', 'random'),
        h('div', { style: { marginTop: '10px' } }, h('button', { class: 'btn btn-ghost btn-sm', onclick: async () => { await saveSettings({ temperature: null, top_p: null, top_k: null, repetition_penalty: null, max_tokens: null, seed: null }); render(); } }, 'Reset sampling to model defaults'))),
    ],
    engine: () => {
      const e = state.engine;
      return [card('cpu', 'Engine', 'The UI starts and stops TentaForge engine processes itself, one per backend.',
        rowT('Engine binary', e?.managed ? 'Used to start `tenta serve`' : 'Not configured', h('code', { class: 'mono' }, e?.tenta_bin || (e?.external ? 'external ' + e.external : 'none'))),
        ...(e?.backends || []).map((b) => rowT(b.backend, b.available ? 'Available on this machine' : (b.note || 'Not available'), h('span', { class: 'chip ' + (b.available ? 'success' : '') }, b.probed ? (b.available ? 'ready' : 'unavailable') : 'probing'))),
        h('div', { style: { marginTop: '10px' } }, h('button', { class: 'btn btn-secondary btn-sm', onclick: () => api('engine/refresh', { method: 'POST' }).then(() => toast('Probing devices…')) }, icon('refresh'), 'Probe devices again')))];
    },
    api: () => [card('globe', 'API and access', 'This UI is a client of the engine, which has its own HTTP API.',
      rowT('UI address', 'Where this page is served', h('code', { class: 'mono' }, location.host)),
      rowT('Access key', state.settings ? 'Set with --ui-key when starting the UI; required beyond loopback' : '', h('span', { class: 'chip' }, new URLSearchParams(location.search).get('key') ? 'in use' : 'not required locally')),
      rowT('Engine API', 'OpenAI-compatible streaming at /v1/chat/completions on each engine process', h('span', { class: 'chip accent' }, 'SSE')))],
    data: () => [card('archive', 'Data and history', 'Everything is stored locally in one SQLite file.',
      rowT('Export all conversations', 'One Markdown file per conversation', h('button', { class: 'btn btn-secondary btn-sm', onclick: async () => { const list = await api('conversations'); for (const c of list.slice(0, 50)) { const r = await fetch(`/ui/api/conversations/${c.id}/export` + location.search); download(`${c.title.replace(/[^\w-]+/g, '_')}.md`, await r.text(), 'text/markdown'); } } }, icon('download'), 'Export')),
      rowT('Delete all history', 'Conversations, messages, artifacts and request log. Settings stay.', h('button', { class: 'btn btn-danger btn-sm', onclick: async () => { if (confirm('Delete every conversation and request? This cannot be undone.')) { await api('data', { method: 'DELETE' }); toast('History deleted'); } } }, icon('trash'), 'Delete')))],
    appearance: () => [card('eye', 'Appearance', 'The live metrics bar and motion.',
      rowT('Animations', 'Turn off on slower machines (the system reduced-motion setting is always respected)', toggle('animations', true)),
      rowT('Fonts', 'Manrope and JetBrains Mono are bundled in the app; nothing is fetched from the internet', h('span', { class: 'chip' }, 'embedded')))],
  };
  const labels = [['sampling', 'sliders', 'Sampling'], ['engine', 'cpu', 'Engine and memory'], ['api', 'globe', 'API and access'], ['data', 'archive', 'Data and history'], ['appearance', 'eye', 'Appearance']];
  function render() {
    clear(nav).append(...labels.map(([k, ic, l]) => h('div', { class: 'nav-item' + (section === k ? ' active' : ''), onclick: () => { section = k; render(); } }, icon(ic), l)));
    clear(body).append(...sections[section]());
  }
  root.append(h('div', { class: 'page' }, h('div', { class: 'breadcrumb' }, h('span', { class: 'crumb current' }, 'Settings')), h('div', { class: 'set-grid' }, nav, body)));
  render();
}

// Catalogue: every model, voice and vision graph TentaForge can download, with its size, its licence (shown, never gated), its state in the cache, and a button to
// download or remove it. The engine binary does the work (`tenta models …`); this page only asks the UI server (TF-P02-137).
import { api, clear, fmtBytes, h, icon, toast } from './core.js';

const ROLE = { chat: 'chat', embedding: 'embedding', rerank: 'rerank', 'speech-to-text': 'speech to text', 'text-to-speech': 'text to speech', 'vision-detect': 'vision', ocr: 'OCR', 'vision-tower': 'vision tower', drafter: 'drafter' };

export function createCatalog() {
  const el = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '10px' } });
  let data = { available: true, cache: '', entries: [], error: '' };
  let filter = '', timer = null;

  const busy = (e) => !!e.job && !e.job.done;

  async function refresh() {
    const before = JSON.stringify([data.available, data.error, data.cache]);
    const wasBusy = (data.entries || []).some(busy);
    try { data = await api('catalog'); } catch (error) { data = { ...data, error: error.message }; }
    // the header is rebuilt only when it changes, so a filter being typed keeps its focus while the table moves
    if (el.querySelector('#catalog-list') && before === JSON.stringify([data.available, data.error, data.cache])) paintList(); else paint();
    // the table moves by itself while something downloads
    clearTimeout(timer);
    const nowBusy = (data.entries || []).some(busy);
    // when the last download has just ended, read the list once more: the entry's state is read from the cache a moment after the job is done
    timer = nowBusy || wasBusy ? setTimeout(() => { if (el.isConnected) refresh(); }, nowBusy ? 900 : 700) : null;
  }

  async function pull(e) {
    try { await api('catalog/pull', { method: 'POST', body: { id: e.id } }); toast(`Downloading ${e.id}…`); } catch (error) { toast(error.message, 'error'); }
    refresh();
  }

  async function cancel(e) {
    try { await api(`catalog/jobs/${e.job.job}/cancel`, { method: 'POST', body: {} }); toast(`Cancelled ${e.id}; the next download resumes`); } catch (error) { toast(error.message, 'error'); }
    refresh();
  }

  async function remove(e) {
    if (!window.confirm(`Remove ${e.id} from the model cache${e.bytes ? ` (${fmtBytes(e.bytes)})` : ''}?`)) return;
    try { await api(`catalog/${encodeURIComponent(e.id)}`, { method: 'DELETE', body: {} }); toast(`Removed ${e.id}`); } catch (error) { toast(error.message, 'error'); }
    refresh();
  }

  function stateCell(e) {
    const job = e.job;
    if (job && !job.done) {
      const total = job.total || 0, pct = total ? Math.min(100, Math.round((job.bytes / total) * 100)) : 0;
      const what = job.state === 'verifying' ? 'verifying' : job.state === 'fetching' ? 'downloading' : job.state || 'starting';
      return h('div', { style: { minWidth: '220px' } },
        h('div', { class: 'pl-bar' }, h('i', { class: 'g', style: { width: pct + '%' } })),
        h('div', { class: 'hint', style: { marginTop: '4px' } }, `${what} ${pct}% · ${fmtBytes(job.bytes)} of ${fmtBytes(total)}${job.files_total > 1 ? ` · file ${Math.min(job.files_done + 1, job.files_total)}/${job.files_total}` : ''}`));
    }
    if (job && job.state === 'failed') return h('div', { class: 'err-box' }, `${job.refusal || 'failed'}: ${job.detail || ''}`);
    if (e.state === 'verified') return h('span', { class: 'status-pill ok' }, 'Downloaded');
    if (e.state === 'unpinned') return h('span', { class: 'status-pill idle', title: 'Its files are not pinned yet, so it cannot be downloaded safely' }, 'Not available yet');
    if (e.state.startsWith('partial')) return h('span', { class: 'status-pill idle' }, 'Partly downloaded');
    return h('span', { class: 'status-pill idle' }, 'Not downloaded');
  }

  function actions(e) {
    if (!data.available) return null;
    if (busy(e)) return h('button', { class: 'btn btn-secondary btn-sm', onclick: () => cancel(e) }, icon('stop'), 'Cancel');
    const buttons = [];
    if (e.state === 'absent' || e.state.startsWith('partial')) buttons.push(h('button', { class: 'btn btn-primary btn-sm', onclick: () => pull(e) }, icon('download'), e.state.startsWith('partial') ? 'Resume' : 'Download'));
    if (e.role !== 'drafter' && (e.state === 'verified' || e.state.startsWith('partial'))) buttons.push(h('button', { class: 'btn btn-ghost btn-sm', onclick: () => remove(e) }, icon('trash'), 'Remove'));
    return h('div', { style: { display: 'flex', gap: '8px' } }, ...buttons);
  }

  function row(e, i) {
    return h('div', { class: 'model-card', style: { '--i': i } },
      h('div', { class: 'mi' }, icon('layers', 'icon icon-lg')),
      h('div', null,
        h('div', { class: 'mn' }, e.id),
        h('div', { class: 'ms' }, [e.bytes ? fmtBytes(e.bytes) : 'size unknown', `licence: ${e.license}`].join(' · ')),
        e.role === 'drafter' && e.cache ? h('div', { class: 'hint' }, `kept in the drafter cache: ${e.cache}`) : null,
        h('div', { class: 'mt' }, h('span', { class: 'chip' }, ROLE[e.role] || e.role), h('span', { class: 'chip' }, e.family))),
      h('div', { style: { display: 'flex', gap: '12px', alignItems: 'center' } }, stateCell(e), actions(e)));
  }

  function paint() {
    clear(el);
    const search = h('input', { class: 'input', placeholder: 'Filter by name, family or kind', value: filter, style: { maxWidth: '360px' }, oninput: (ev) => { filter = ev.target.value; paintList(); } });
    el.append(h('div', { style: { display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' } }, search,
      h('span', { class: 'hint' }, data.cache ? `Downloaded models are kept in ${data.cache}` : ''),
      h('span', { class: 'hint' }, 'Licences are shown for information; you decide what you may use.')));
    if (!data.available) el.append(h('div', { class: 'state-box' }, h('b', null, 'Downloads need the engine binary'), 'Start the UI with --tenta-bin PATH (or set TENTA_BIN) to download models from here.'));
    if (data.error && data.available) el.append(h('div', { class: 'err-box' }, data.error));
    el.append(h('div', { id: 'catalog-list', style: { display: 'flex', flexDirection: 'column', gap: '12px' } }));
    paintList();
  }

  function paintList() {
    const host = el.querySelector('#catalog-list');
    if (!host) return;
    const q = filter.trim().toLowerCase();
    const shown = (data.entries || []).filter((e) => !q || [e.id, e.family, e.role, ROLE[e.role]].some((v) => (v || '').toLowerCase().includes(q)));
    clear(host);
    if (!shown.length && data.available) host.append(h('div', { class: 'state-box' }, h('b', null, 'Nothing matches'), 'Try another word.'));
    shown.forEach((e, i) => host.append(row(e, i)));
  }

  return { el, refresh, count: () => (data.entries || []).length };
}

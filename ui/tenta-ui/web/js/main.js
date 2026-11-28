// Entry: hash router, sidebar engine card, global shortcuts.
import { $, $$, go, h, state, on, connectEvents, loadSettings, api, fmtDuration, clear, toast, uptimeNow } from './core.js';
import { mountChat } from './chat.js';
import { mountDashboard } from './dashboard.js';
import { mountModels } from './models.js';
import { mountRequests } from './requests.js';
import { mountSettings } from './settings.js';
import { initPalette, openPalette } from './palette.js';

const routes = { chat: mountChat, dashboard: mountDashboard, models: mountModels, requests: mountRequests, settings: mountSettings };
let cleanup = null, current = null;


async function render() {
  const [name, ...rest] = (location.hash.replace(/^#\/?/, '') || 'chat').split('/');
  const route = routes[name] ? name : 'chat';
  $$('.nav-item[data-route]').forEach((a) => a.classList.toggle('active', a.dataset.route === route));
  if (cleanup) { try { cleanup(); } catch { /* a view's teardown must not block navigation */ } cleanup = null; }
  const view = clear($('#view'));
  current = route;
  cleanup = (await routes[route](view, rest)) || null;
}

function paintEngineCard() {
  const e = state.engine, s = state.snapshot, card = $('#engine-card');
  if (!card) return;
  const slots = e?.slots || [];
  const ready = slots.filter((x) => x.state === 'ready'), starting = slots.filter((x) => x.state === 'starting'), failed = slots.filter((x) => x.state === 'failed');
  const dot = failed.length ? 'err' : starting.length ? 'read' : ready.length ? (s?.state === 'generating' ? 'gen' : 'idle') : 'idle';
  const title = ready.length ? ready.flatMap((x) => x.models.map((m) => m.name)).join(', ') : starting.length ? 'Loading…' : failed.length ? 'Engine failed' : e?.external ? 'External engine' : 'No model loaded';
  const row = (k, v) => h('div', { class: 'row' }, h('span', null, k), h('b', null, v));
  clear(card).append(
    h('div', { class: 'top' }, h('span', { class: 'pdot ' + dot }), h('span', { style: { overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' } }, title)),
    row('Backend', ready[0]?.backend || starting[0]?.backend || '—'),
    // Running now and finished, through this UI; the engine's own uptime where it is attached.
    row('Requests', s ? `${s.totals.requests} done` + (s.active ? ` · ${s.active} now` : '') : 'not connected'),
    row('Uptime', ready[0]?.uptime_s != null ? fmtDuration(uptimeNow(ready[0])) : ready[0]?.backend === 'attached' ? 'not reported' : '—'));
}

async function boot() {
  await loadSettings();
  connectEvents();
  try { state.engine = await api('engine'); } catch { /* the stream delivers it */ }
  on('engine', paintEngineCard); on('tick', paintEngineCard); on('snapshot', paintEngineCard);
  paintEngineCard();
  initPalette({ go });
  window.addEventListener('hashchange', render);
  document.addEventListener('keydown', (e) => {
    const mod = e.metaKey || e.ctrlKey;
    if (mod && e.key.toLowerCase() === 'k') { e.preventDefault(); openPalette(); }
    else if (mod && e.key.toLowerCase() === 'm') { e.preventDefault(); go('models'); }
    else if (mod && e.key.toLowerCase() === 'd') { e.preventDefault(); go('dashboard'); }
    else if (mod && e.key.toLowerCase() === 'n') { e.preventDefault(); go('chat/new'); }
  });
  await render();
}
boot().catch((e) => toast('Startup failed: ' + e.message, 'error'));

// Models: the library on disk, loading into the engine with real parameters, live loading progress and engine log.
import { $, api, clear, fmtBytes, fmtComposition, fmtDrafter, fmtDuration, fmtInt, go, h, icon, on, state, toast, uptimeNow } from './core.js';
import { createCatalog } from './catalog.js';

const KIND = { chat: ['accent', 'chat'], encoder: ['info', 'embedding'], rerank: ['info', 'rerank'], vision: ['', 'vision'] };

export async function mountModels(root) {
  let lib = { dirs: [], models: [] }, tab = 'all', openLog = null, logLines = [], scanned = false;
  const list = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '12px' } });
  const tabs = h('div', { class: 'tabs-bar' });
  const sub = h('div', { class: 'd-sub' }, 'Scanning the models folders…'), chip = h('span', { class: 'chip' }, 'scanning…');
  const slotsBox = h('div', { style: { display: 'flex', flexDirection: 'column', gap: '12px', marginBottom: '16px' } });
  const dialogHost = h('div');
  const catalog = createCatalog();
  const dirsInput = h('input', { class: 'input mono', placeholder: '~/models', style: { width: '320px' } });

  async function rescan() {
    lib = await api('models').catch((e) => { toast(e.message, 'error'); return lib; });
    scanned = true;
    paint();
  }
  const engineOf = (m) => { const slots = state.engine?.slots || []; for (const s of slots) { const x = s.models.find((q) => q.path === m.path); if (x) return { slot: s, model: x }; } return null; };
  const count = (k) => lib.models.filter((m) => k === 'all' || (k === 'chat' ? m.kind === 'chat' : k === 'embedding' ? m.kind === 'encoder' : k === 'rerank' ? m.kind === 'rerank' : m.kind === 'vision')).length;

  function paintTabs() {
    clear(tabs);
    for (const [k, l] of [['all', 'All'], ['chat', 'Chat'], ['embedding', 'Embeddings'], ['rerank', 'Rerank'], ['vision', 'Vision']]) if (k === 'all' || count(k)) tabs.append(h('button', { class: 'tab' + (tab === k ? ' active' : ''), onclick: () => { tab = k; paint(); } }, l, ' ', h('span', { class: 'count' }, scanned ? count(k) : '…')));
    // the catalogue: what can be downloaded (TF-P02-137)
    tabs.append(h('button', { class: 'tab' + (tab === 'catalogue' ? ' active' : ''), onclick: () => { tab = 'catalogue'; catalog.refresh(); paint(); } }, icon('download'), ' Catalogue'));
  }

  function placement(model, slotState) {
    // Unknown is not zero: until the engine's first /v1/stats answer lists the model, say so.
    if (model?.figures === 'loading') return slotState === 'ready' ? h('div', { class: 'hint figures-loading', style: { marginTop: '4px' } }, 'Loading figures…') : null;
    if (!model?.placement_reported || model.weights == null) return null;
    const total = model.weights_on_card + model.weights_in_host + model.weights_on_disk || 1, pct = (v) => ((v / total) * 100).toFixed(0);
    return h('div', null, h('div', { class: 'pl-bar' }, h('i', { class: 'g', style: { width: pct(model.weights_on_card) + '%' } }), h('i', { class: 'r', style: { width: pct(model.weights_in_host) + '%' } }), h('i', { class: 'd', style: { width: pct(model.weights_on_disk) + '%' } })),
      h('div', { style: { fontSize: '10.5px', color: 'var(--text-3)', marginTop: '4px', fontFamily: 'var(--mono)' } }, `card ${pct(model.weights_on_card)}% · host ${pct(model.weights_in_host)}% · disk ${pct(model.weights_on_disk)}% · KV ${fmtBytes(model.cache_bytes)}`),
      model.drafter ? h('div', { style: { fontSize: '10.5px', color: 'var(--text-3)', marginTop: '2px', fontFamily: 'var(--mono)' } }, 'drafter ' + fmtDrafter(model.drafter)) : null,
      fmtComposition(model.composition) ? h('div', { style: { fontSize: '10.5px', color: 'var(--text-3)', marginTop: '2px', fontFamily: 'var(--mono)' } }, fmtComposition(model.composition)) : null);
  }

  function card(m, i) {
    const e = engineOf(m), st = e?.slot.state, loaded = !!e;
    const [kc, kl] = KIND[m.kind] || ['', m.kind];
    const meta = [m.file, fmtBytes(m.size), m.context_length ? 'context ' + (m.context_length >= 1024 ? Math.round(m.context_length / 1024) + 'k' : m.context_length) : null].filter(Boolean).join(' · ');
    const pill = !loaded ? h('span', { class: 'status-pill idle' }, 'On disk') : st === 'ready' ? h('span', { class: 'status-pill ok' }, 'Loaded') : st === 'failed' ? h('span', { class: 'status-pill err' }, 'Failed') : h('span', { class: 'status-pill' }, st === 'starting' ? 'Loading…' : st);
    return h('div', { class: 'model-card' + (loaded && st === 'ready' ? ' loaded' : ''), style: { '--i': i } },
      h('div', { class: 'mi' }, icon('brain', 'icon icon-lg')),
      h('div', null, h('div', { class: 'mn' }, m.title || m.name, m.thinks ? h('span', { class: 'chip', style: { marginLeft: '8px' } }, 'reasoning') : null), h('div', { class: 'ms' }, meta),
        h('div', { class: 'mt' }, h('span', { class: 'chip ' + kc }, kl), h('span', { class: 'chip' }, m.format.toUpperCase()), m.quantization ? h('span', { class: 'chip' }, m.quantization) : null, m.arch ? h('span', { class: 'chip' }, m.arch) : null, m.layers ? h('span', { class: 'chip' }, m.layers + ' layers') : null, loaded ? h('span', { class: 'chip success' }, e.slot.backend) : null),
        m.error ? h('div', { class: 'err-box' }, 'Cannot read this file: ' + m.error) : null, loaded ? placement(e.model, st) : null),
      h('div', { style: { display: 'flex', gap: '8px', alignItems: 'center' } }, pill,
        loaded ? (state.engine?.managed ? h('button', { class: 'btn btn-secondary btn-sm', onclick: () => unload(e.model.name) }, icon('stop'), 'Unload') : null) : (m.error || !state.engine?.managed) ? null : h('button', { class: 'btn btn-primary btn-sm', onclick: () => loadDialog(m) }, icon('play'), 'Load')));
  }

  function slotPanel(s) {
    const failed = s.state === 'failed', models = s.models.map((m) => m.name).join(', ');
    return h('div', { class: 'section-card', style: failed ? { borderColor: 'var(--danger)' } : {} },
      h('div', { style: { display: 'flex', alignItems: 'center', gap: '10px' } }, h('span', { class: 'pdot ' + (s.state === 'ready' ? 'idle' : failed ? 'err' : 'read') }), h('b', null, `${s.backend} · ${models || '—'}`), h('span', { class: 'chip ' + (s.state === 'ready' ? 'success' : failed ? 'danger' : 'accent') }, s.state), h('span', { style: { flex: '1' } }),
        s.uptime_s != null ? h('span', { class: 'hint' }, fmtDuration(uptimeNow(s))) : null,
        // An attached engine is not this UI's process: its output and its stop belong to whoever started it.
        s.backend === 'attached' ? h('span', { class: 'hint' }, 'attached: its log is its own output; stop it where it was started') : [
          h('button', { class: 'btn btn-ghost btn-sm', onclick: () => { openLog = openLog === s.backend ? null : s.backend; refreshLog(); paint(); } }, icon('code'), openLog === s.backend ? 'Hide log' : 'Engine log'),
          h('button', { class: 'btn btn-secondary btn-sm', onclick: () => api('engine/stop', { method: 'POST', body: { backend: s.backend } }).catch((e) => toast(e.message, 'error')) }, icon('stop'), 'Stop')]),
      s.state === 'starting' ? h('div', { class: 'hint', style: { marginTop: '8px' } }, 'The engine is reading weights and allocating the KV pool. This can take a minute for large models.') : null,
      failed && s.error ? h('div', { class: 'err-box' }, s.error) : null,
      s.precision ? h('div', { class: 'hint', style: { marginTop: '8px' } }, 'Precision: ' + s.precision) : null,
      openLog === s.backend ? h('div', { class: 'logbox', id: 'logbox', style: { marginTop: '10px' } }, logLines.map((l) => h('div', { class: l.startsWith('!') ? 'e' : '' }, l))) : null);
  }

  async function refreshLog() { if (openLog) { logLines = await api('engine/log?backend=' + openLog + '&n=300').catch(() => logLines); const b = $('#logbox'); if (b) { clear(b); logLines.forEach((l) => b.append(h('div', { class: l.startsWith('!') ? 'e' : '' }, l))); b.scrollTop = b.scrollHeight; } } }

  async function unload(name) { await api('engine/unload', { method: 'POST', body: { name } }).catch((e) => toast(e.message, 'error')); }

  function loadDialog(m) {
    const engine = state.engine || { backends: [] };
    const usable = engine.backends.filter((b) => b.available && (m.format !== 'onnx' || b.backend === 'cpu'));
    const preferred = m.kind !== 'chat' ? 'cpu' : (usable.find((b) => b.backend !== 'cpu') || usable[0])?.backend;
    const ctx = m.context_length || 8192;
    const f = {
      name: h('input', { class: 'input mono', value: m.name }),
      kind: h('select', { class: 'select' }, [['chat', 'Chat (generates text)'], ['encoder', 'Embedding'], ['rerank', 'Reranker']].map(([v, l]) => h('option', { value: v, selected: v === m.kind }, l))),
      backend: h('select', { class: 'select' }, engine.backends.map((b) => h('option', { value: b.backend, disabled: !b.available, selected: b.backend === preferred }, b.backend + (b.available ? (b.total ? ` · ${fmtBytes(b.total)}` : '') : ' · unavailable'))) ),
      positions: h('input', { class: 'input', type: 'number', min: 128, value: Math.min(ctx, m.kind === 'chat' ? 32768 : 8192) }),
      max: h('input', { class: 'input', type: 'number', min: 1, placeholder: 'engine default' }),
      precision: h('select', { class: 'select' }, ['', 'auto', 'exact', 'fp8'].map((v) => h('option', { value: v }, v || 'engine default'))),
      kv: h('select', { class: 'select' }, ['', 'f16', 'fp8'].map((v) => h('option', { value: v }, v || 'engine default'))),
      devices: h('input', { class: 'input mono', placeholder: 'e.g. 0,1 (AMD only)' }),
    };
    const err = h('div');
    const close = () => clear(dialogHost);
    const submit = async () => {
      clear(err);
      const params = { positions: Number(f.positions.value) || undefined, max_output_tokens: Number(f.max.value) || undefined, precision: f.precision.value, kv_cache: f.kv.value, devices: f.devices.value.trim() };
      try { await api('engine/load', { method: 'POST', body: { path: m.path, name: f.name.value.trim(), backend: f.backend.value, kind: f.kind.value, params } }); close(); toast(`Loading ${f.name.value}…`); }
      catch (e) { err.append(h('div', { class: 'err-box' }, e.message)); }
    };
    const field = (label, el, hint) => [h('label', null, label, hint ? h('div', { class: 'hint' }, hint) : null), el];
    clear(dialogHost).append(h('div', { class: 'window-backdrop', onclick: (e) => { if (e.target === e.currentTarget) close(); } }, h('div', { class: 'window', style: { width: '560px', maxWidth: '94vw' } },
      h('div', { class: 'window-head' }, h('div', { class: 'window-title' }, icon('layers'), 'Load ' + (m.title || m.name)), h('button', { class: 'window-close', onclick: close }, icon('x'))),
      h('div', { class: 'window-body' }, h('div', { class: 'form-grid' },
        field('Served as', f.name, 'The model name clients request'), field('Model type', f.kind, 'Detected from the file; change it only if it is wrong'), field('Backend', f.backend),
        field('Context positions', f.positions, `Model supports ${fmtInt(ctx)}`), field('Max output tokens', f.max), field('Precision', f.precision), field('KV cache', f.kv), field('Devices', f.devices)),
        h('div', { class: 'hint', style: { marginTop: '12px' } }, 'Loading starts a dedicated engine process for the backend. Models on one backend share it, and loading another restarts it.'), err),
      h('div', { class: 'window-foot' }, h('button', { class: 'btn btn-ghost', onclick: close }, 'Cancel'), h('button', { class: 'btn btn-primary', onclick: submit }, icon('play'), 'Load model')))));
    f.name.focus();
  }

  function paint() {
    paintTabs();
    const slots = (state.engine?.slots || []).filter((s) => s.state !== 'stopped');
    clear(slotsBox).append(...slots.map(slotPanel));
    if (tab === 'catalogue') {
      clear(list).append(catalog.el);
      if (!catalog.el.firstChild) catalog.refresh();
      return;
    }
    const shown = lib.models.filter((m) => tab === 'all' || (tab === 'chat' ? m.kind === 'chat' : tab === 'embedding' ? m.kind === 'encoder' : tab === 'rerank' ? m.kind === 'rerank' : m.kind === 'vision'));
    clear(list);
    if (!state.engine?.managed && state.engine?.external) list.append(h('div', { class: 'state-box' }, h('b', null, 'Attached to a running engine'), 'This engine serves the models it was started with. To change them, restart tenta with other --model arguments.'));
    if (!state.engine?.managed && !state.engine?.external) list.append(h('div', { class: 'state-box' }, h('b', null, 'No engine binary found'), 'Start the UI with --tenta-bin PATH (or set TENTA_BIN) to load models from here.'));
    if (!scanned) list.append(h('div', { class: 'state-box' }, h('b', null, 'Scanning…'), 'Reading the headers of the model files in the folders.'));
    else if (!shown.length) list.append(h('div', { class: 'state-box' }, h('b', null, lib.dirs.length ? 'No model files found' : 'No models folder yet'), lib.dirs.length ? 'Put .gguf or .onnx files in ' + lib.dirs.join(', ') + ' and rescan.' : 'Set a folder below.'));
    shown.forEach((m, i) => list.append(card(m, i)));
    const ready = slots.filter((s) => s.state === 'ready').reduce((a, s) => a + s.models.length, 0);
    chip.className = 'chip ' + (ready ? 'accent' : ''); chip.textContent = ready + ' loaded';
    const disk = lib.models.reduce((a, m) => a + m.size, 0), free = (state.engine?.backends || []).filter((b) => b.total).map((b) => `${b.backend} free ${fmtBytes(b.free)}`).join(' · ');
    if (scanned) sub.textContent = `${lib.dirs.join(', ') || 'no folder'} · ${lib.models.length} files · ${fmtBytes(disk)} on disk${free ? ' · ' + free : ''}`;
  }

  dirsInput.value = '';
  root.append(h('div', { class: 'page' }, h('div', { class: 'breadcrumb' }, h('span', { class: 'crumb current' }, 'Models')),
    h('div', { class: 'detail-header', style: { marginBottom: '16px' } }, h('div', { class: 'big-ico' }, icon('layers', 'icon icon-xl')), h('div', { class: 'd-meta' }, h('div', { class: 'd-name' }, 'Models ', chip), sub),
      h('div', { class: 'd-actions' }, h('button', { class: 'btn btn-secondary', onclick: () => { api('engine/refresh', { method: 'POST' }); rescan(); } }, icon('refresh'), 'Rescan'))),
    slotsBox, tabs, list,
    h('div', { class: 'section-card', style: { marginTop: '18px' } }, h('h3', null, icon('folder'), 'Models folder'), h('div', { class: 'section-sub' }, 'Where .gguf and .onnx files are looked for (up to five levels deep).'),
      h('div', { style: { display: 'flex', gap: '8px' } }, dirsInput, h('button', { class: 'btn btn-secondary', onclick: async () => { const dirs = dirsInput.value.split(',').map((d) => d.trim()).filter(Boolean); if (!dirs.length) return; try { lib = await api('models/dirs', { method: 'PUT', body: { dirs } }); paint(); toast('Folder saved'); } catch (e) { toast(e.message, 'error'); } } }, 'Save folder'))),
    dialogHost));
  paint(); // the engine's slots at once, the files when the scan answers
  await rescan();
  dirsInput.value = lib.dirs.join(', ');
  // The files are scanned again only when what the engine holds changes (a load, an unload, a
  // state), not on every live-stats frame, which arrives several times a second while requests run.
  let held = '';
  const onEngine = () => {
    paint(); refreshLog();
    const now = JSON.stringify((state.engine?.slots || []).map((s) => [s.backend, s.state, s.models.map((m) => [m.path, m.ready])]));
    if (now !== held) { held = now; if (scanned) rescan(); }
  };
  const offs = [on('engine', onEngine), on('log', (l) => { if (l.backend === openLog) { logLines.push(l.stderr ? '! ' + l.line : l.line); const b = $('#logbox'); if (b) { b.append(h('div', { class: l.stderr ? 'e' : '' }, (l.stderr ? '! ' : '') + l.line)); b.scrollTop = b.scrollHeight; } } })];
  return () => offs.forEach((f) => f());
}

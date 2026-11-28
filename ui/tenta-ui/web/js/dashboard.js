// Dashboard: live engine numbers, memory placement, devices and recent requests. Only reported values are shown.
import { $, api, clear, clock, download, fmtBytes, fmtComposition, fmtDrafter, fmtDuration, fmtFixed, fmtInt, fmtMs, go, h, icon, on, state, toast, uptimeNow } from './core.js';
import { poolCells, requestColour, seatCells } from './pool.js';
import { createTimeChart } from './timechart.js';

const statusChip = (s) => ({ ok: h('span', { class: 'chip success' }, h('span', { class: 'dot' }), 'ok'), error: h('span', { class: 'chip danger' }, h('span', { class: 'dot' }), 'error'), cancelled: h('span', { class: 'chip warning' }, h('span', { class: 'dot' }), 'stopped') }[s] || h('span', { class: 'chip' }, s));

export async function mountDashboard(root) {
  const page = h('div', { class: 'page' });
  root.append(page);
  const els = {};
  const stat = (key, iconName, label, unit, i, sub) => {
    els[key] = h('span', null, '—');
    els[key + 'Sub'] = h('span', { class: 'delta flat' }, sub || '');
    return h('div', { class: 'card c3', style: { '--i': i } }, h('div', { class: 'stat-lbl' }, icon(iconName), label), h('div', { class: 'stat-big' }, els[key], els[key + 'Unit'] = h('small', null, unit)), h('div', { style: { marginTop: '8px' } }, els[key + 'Sub']));
  };
  els.head = h('div', { class: 'd-sub' }, '—');
  els.chip = h('span', { class: 'chip' }, 'No model');
  // Generation over the last minute, and the GPU's load in its own strip on the same time axis.
  const chart = createTimeChart({ series: [
    { key: 'decode', name: 'Generation, all chats', unit: 't/s', colour: '--series-decode', format: (v) => v.toFixed(1) + ' t/s' },
    { key: 'gpu', name: 'GPU load (OS)', unit: '%', colour: '--series-gpu', fixedMax: 100, ticks: [0, 50, 100], tickSuffix: '%', format: (v) => Math.round(v) + ' %' },
  ] });
  els.mem = h('div'); els.tiers = h('div'); els.kvBody = h('div'); els.dev = h('div'); els.proc = h('div'); els.reqs = h('tbody');
  els.kvChip = h('span', { class: 'chip accent' }, '—');
  let requests = [];

  const header = h('div', { class: 'detail-header', style: { marginBottom: '16px' } }, h('div', { class: 'big-ico' }, icon('activity', 'icon icon-xl')),
    h('div', { class: 'd-meta' }, h('div', { class: 'd-name' }, 'Engine dashboard ', els.chip), els.head),
    h('div', { class: 'd-actions' }, h('button', { class: 'btn btn-secondary', onclick: () => exportCsv() }, icon('download'), 'Export CSV')));
  const grid = h('div', { class: 'dash' },
    stat('decode', 'zap', 'Generation · all chats', 't/s', 0), stat('prefill', 'bar', 'Prefill · last request', 't/s', 1), stat('ttft', 'timer', 'Time to first token · last request', 'ms', 2),
    stat('hit', 'check', 'Prefix cache hits', '%', 3, ''),
    h('div', { class: 'card c8 chart-card', style: { '--i': 4 } }, h('div', { class: 'card-h' }, h('h3', null, icon('zap'), 'Throughput · last minute'), h('span', { class: 'sp' }),
      h('div', { class: 'tchart-legend' }, h('span', null, h('i', { style: { background: 'var(--series-decode)' } }), 'Generation t/s'), h('span', null, h('i', { style: { background: 'var(--series-gpu)' } }), 'GPU load %'))), chart.el),
    h('div', { class: 'card c4', style: { '--i': 5 } }, h('div', { class: 'card-h' }, h('h3', null, icon('cpu'), 'Engine process')), els.proc),
    h('div', { class: 'card c5', style: { '--i': 6 } }, h('div', { class: 'card-h' }, h('h3', null, icon('memory'), 'Memory · where the model lives')), els.mem, els.tiers),
    h('div', { class: 'card c4', style: { '--i': 7 } }, h('div', { class: 'card-h' }, h('h3', null, icon('layers'), 'KV pool & prefix cache'), h('span', { class: 'sp' }), els.kvChip), els.kvBody),
    h('div', { class: 'card c3', style: { '--i': 8 } }, h('div', { class: 'card-h' }, h('h3', null, icon('server'), 'Devices')), els.dev),
    h('div', { class: 'card c12', style: { '--i': 9 } }, h('div', { class: 'card-h' }, h('h3', null, icon('clock'), 'Recent requests'), h('span', { class: 'sp' }), h('a', { class: 'btn btn-ghost btn-sm', href: '#/requests' }, 'All', icon('arrow-r'))),
      h('table', { class: 'tf-table' }, h('thead', null, h('tr', null, ['Time', 'Model', 'Status', 'Prompt', 'Output', 't/s', 'TTFT'].map((t) => h('th', null, t)))), els.reqs)));
  page.append(header, grid);

  const row = (k, v) => h('div', { class: 'row', style: { display: 'flex', justifyContent: 'space-between', gap: '14px', fontSize: '12.5px', padding: '5px 0', color: 'var(--text-2)' } }, h('span', { style: { flexShrink: '0' } }, k), h('b', { class: 'mono', style: { color: 'var(--text)', textAlign: 'right' } }, v));
  // The bar's fill is its width: the grow-in animation ends at `transform: none`, which a scale would lose.
  const tier = (name, p, text) => h('div', { class: 'tier-row' }, h('span', { class: 'tn' }, name), h('div', { class: 'bar' }, h('i', { class: 'fill', style: { width: (Math.min(1, Math.max(0, p || 0)) * 100).toFixed(1) + '%' } })), h('span', { class: 'tv' }, text));

  function paintLive(s) {
    if (!s) return;
    // Every chat summed: the tokens the UI relayed in the last second, across all conversations.
    // What every chat generates now: 0 while none does; the last finished request's rate is named below.
    els.decode.textContent = s.state === 'generating' ? (s.decode_tps || 0).toFixed(1) : '0';
    els.prefill.textContent = s.prefill_tps ? fmtInt(s.prefill_tps) : '—';
    els.ttft.textContent = s.ttft_ms ? fmtInt(s.ttft_ms) : '—';
    const chats = s.chats || [], generating = chats.filter((c) => c.state === 'generating').length, reading = chats.length - generating;
    els.decodeSub.textContent = chats.length ? `● ${generating} generating · ${reading} reading` + (generating > 1 ? ` · sum of ${generating} chats` : '') : '● idle' + (s.decode_tps ? ` · last request ${s.decode_tps.toFixed(1)} t/s` : '');
    els.prefillSub.textContent = s.prefill_tps ? 'prompt tokens / TTFT, the latest first token' : s.ttft_ms ? 'waiting for the engine to name its prompt size' : 'no request yet';
    // The engine's prefix cache: hits over lookups, every served model summed. 0 of N is 0 %.
    const caches = (s.engine_stats?.models || []).map((m) => m.prefix_cache).filter(Boolean);
    const lookups = caches.reduce((a, c) => a + c.lookups, 0), hits = caches.reduce((a, c) => a + c.hits, 0), reused = caches.reduce((a, c) => a + c.reused_tokens, 0);
    els.hit.textContent = !caches.length ? '—' : lookups ? Math.round((100 * hits) / lookups) : '0';
    els.hitUnit.textContent = caches.length ? '%' : '';
    els.hitSub.textContent = !caches.length ? (s.engine_stats ? 'the served model shares no prefix cache' : 'not reported: the engine has no /v1/stats') : lookups ? `${fmtInt(hits)} of ${fmtInt(lookups)} lookups · ${fmtInt(reused)} tokens reused` : 'no lookups yet';
    els.ttftSub.textContent = 'the last request of any chat';
    chart.update(state.seriesT, [state.series, state.gpuSeries]);
    paintPool(s);
  }

  // ---------------------------------------------------------------- KV pool, seats, prefix cache
  // Built once per model and updated in place, so a square under the pointer keeps its tooltip.
  const pools = new Map();
  let hovered = null;
  function describe(cell, per) {
    const range = per > 1 ? `Blocks ${fmtInt(cell.from + 1)}–${fmtInt(cell.to + 1)}` : `Block ${fmtInt(cell.from + 1)}`;
    const x = cell.holder;
    if (x.kind === 'free') return `${range}: free`;
    if (x.kind === 'cached') return `${range}: used, held by no running request (cached prefixes and the idle seats that wrote them)`;
    const r = x.request, c = x.chat;
    return `${range}: request ${r.id}${c ? ` · chat “${c.title}”` : ' · not from this UI'} · ${fmtInt(r.kv_blocks)} blocks · ${fmtInt(r.prompt_tokens)} in, ${fmtInt(r.generated_tokens)} out · ${r.phase}` + (c?.decode_tps ? ` · ${c.decode_tps.toFixed(1)} t/s` : '');
  }
  function describeSeat(cell) {
    if (!cell.busy) return `Seat ${cell.seat + 1}: free`;
    const r = cell.request, c = cell.chat;
    return r ? `Seat ${cell.seat + 1}: request ${r.id}${c ? ` · chat “${c.title}”` : ' · not from this UI'} · ${r.phase} · ${fmtInt(r.prompt_tokens)} in, ${fmtInt(r.generated_tokens)} out` : `Seat ${cell.seat + 1}: busy`;
  }
  const openChat = (c) => { if (c) go('chat/' + c.conversation_id); else toast('This request did not come from this UI: there is no chat to open.'); };
  function poolSection(name) {
    const grid = h('div', { class: 'kv-grid', role: 'list', 'aria-label': 'KV pool blocks by holder' });
    const seats = h('div', { class: 'kv-grid seats', role: 'list', 'aria-label': 'Seats' });
    const info = h('div', { class: 'kv-info mono' }, 'Point at a square to see who holds it.');
    const legend = h('div', { class: 'kv-legend' }), rows = h('div'), title = h('div', { class: 'kv-title' });
    const node = h('div', { class: 'kv-model', dataset: { model: name } }, title, h('div', { class: 'kv-lbl' }, 'Pool blocks'), grid, h('div', { class: 'kv-lbl' }, 'Seats'), seats, info, legend, rows);
    const hover = (kind) => (e) => {
      const i = e.target.dataset?.i;
      if (i == null) return;
      hovered = { name, kind, i: Number(i) };
      info.textContent = e.target.title;
    };
    const click = (kind) => (e) => {
      const i = e.target.dataset?.i, p = pools.get(name);
      if (i == null || !p) return;
      const cell = (kind === 'pool' ? p.pool.cells : p.seat.cells)[Number(i)];
      const chat = kind === 'pool' ? cell?.holder?.chat : cell?.chat;
      if (cell && (cell.holder?.kind === 'request' || cell.request)) openChat(chat);
    };
    grid.addEventListener('mouseover', hover('pool')); seats.addEventListener('mouseover', hover('seat'));
    grid.addEventListener('click', click('pool')); seats.addEventListener('click', click('seat'));
    node.addEventListener('mouseleave', () => { hovered = null; info.textContent = 'Point at a square to see who holds it.'; });
    return { node, grid, seats, info, legend, rows, title };
  }
  const fill = (container, n) => { while (container.children.length < n) container.appendChild(h('i', { dataset: { i: container.children.length }, role: 'listitem' })); while (container.children.length > n) container.lastChild.remove(); };
  function paintPool(s) {
    const models = (s.engine_stats?.models || []).filter((m) => m.kv);
    const chats = s.chats || [];
    if (!models.length) {
      pools.clear();
      const ready = (state.engine?.slots || []).some((x) => x.state === 'ready');
      clear(els.kvBody).append(h('div', { class: 'state-box' }, h('b', null, ready ? 'Loading figures' : 'No chat model'), ready ? 'Waiting for the engine\'s first /v1/stats report of its pool.' : 'The pool appears when a chat model is ready.'));
      els.kvChip.textContent = ready ? 'loading' : 'no model';
      return;
    }
    for (const name of [...pools.keys()]) if (!models.some((m) => m.name === name)) pools.delete(name);
    // Leaving the empty state: the sections are built afresh.
    if ([...els.kvBody.children].some((c) => !c.classList.contains('kv-model') && !c.classList.contains('kv-note'))) { clear(els.kvBody); pools.clear(); }
    for (const m of models) {
      let entry = pools.get(m.name);
      if (!entry) { entry = { view: poolSection(m.name) }; pools.set(m.name, entry); els.kvBody.insertBefore(entry.view.node, els.kvBody.querySelector('.kv-note')); }
      const v = entry.view, pool = poolCells(m, chats, 192), seat = seatCells(m, chats, 256);
      entry.pool = pool; entry.seat = seat;
      v.title.textContent = models.length > 1 ? m.name : '';
      fill(v.grid, pool.cells.length);
      pool.cells.forEach((cell, i) => {
        const sq = v.grid.children[i], x = cell.holder;
        sq.className = x.kind === 'free' ? 'f' : x.kind === 'cached' ? 'u' : 'r';
        sq.style.background = x.kind === 'request' ? requestColour(x.index) : '';
        sq.title = describe(cell, pool.per);
      });
      fill(v.seats, seat.cells.length);
      seat.cells.forEach((cell, i) => {
        const sq = v.seats.children[i];
        sq.className = cell.busy ? 'r' : 'f';
        sq.style.background = cell.busy && cell.index != null ? requestColour(cell.index) : '';
        sq.title = describeSeat(cell);
      });
      if (hovered?.name === m.name) { const sq = (hovered.kind === 'pool' ? v.grid : v.seats).children[hovered.i]; if (sq) v.info.textContent = sq.title; }
      // Legend: every holder, a running request with its chat (click opens it).
      clear(v.legend).append(
        ...pool.holders.filter((x) => x.kind === 'request').map((x) => h('button', { type: 'button', class: 'kv-key', title: x.chat ? 'Open this chat' : 'Not a chat of this UI', onclick: () => openChat(x.chat) },
          h('i', { style: { background: requestColour(x.index) } }), x.chat ? `“${x.chat.title}”` : `request ${x.request.id}`, h('b', null, `${fmtInt(x.blocks)} blocks` + (x.chat?.decode_tps ? ` · ${x.chat.decode_tps.toFixed(1)} t/s` : '')))),
        h('span', { class: 'kv-key' }, h('i', { class: 'u' }), 'cached / idle seats', h('b', null, fmtInt(pool.holders.find((x) => x.kind === 'cached').blocks) + ' blocks')),
        h('span', { class: 'kv-key' }, h('i', { class: 'f' }), 'free', h('b', null, fmtInt(pool.free) + ' blocks')));
      const pl = m.start?.placement, perBlock = pl?.cache_bytes && pool.total ? pl.cache_bytes / pool.total : null;
      const pc = m.prefix_cache;
      clear(v.rows).append(
        row('Pool blocks used', `${fmtInt(pool.used)} / ${fmtInt(pool.total)} (${fmtInt(pool.free)} free)`),
        row('KV pool size (placement cache=)', pl ? fmtBytes(pl.cache_bytes) + (pl.cache_on_card != null && pl.cache_on_card !== pl.cache_bytes ? ` · ${fmtBytes(pl.cache_on_card)} on card` : '') : 'not reported'),
        row('KV in use ≈ blocks used × bytes a block', perBlock ? `${fmtBytes(pool.used * perBlock)} (${fmtBytes(perBlock)} a block)` : '—'),
        row('Held by running requests', `${fmtInt(pool.held)} blocks · ${pool.holders.filter((x) => x.kind === 'request').length} requests`),
        row('Held by no running request', `${fmtInt(pool.holders.find((x) => x.kind === 'cached').blocks)} blocks (cached prefixes, idle seats)`),
        row('Seats', `${fmtInt(seat.busy)} busy / ${fmtInt(seat.total)}` + (seat.queued ? ` · ${seat.queued} queued` : '') + (seat.shown < seat.total ? ` · first ${seat.shown} drawn` : '')),
        row('Prefix cache hits', pc ? `${fmtInt(pc.hits)} of ${fmtInt(pc.lookups)} lookups${pc.lookups ? ` (${Math.round((100 * pc.hits) / pc.lookups)}%)` : ''}` : 'not shared by this model'),
        pc ? row('Prefix cache tokens reused', fmtInt(pc.reused_tokens)) : null,
        pc ? row('Prefixes cached now', `${fmtInt(pc.live)} · ${fmtInt(pc.published)} published · ${fmtInt(pc.evicted)} evicted`) : null,
        row('Served window (one request)', fmtInt(m.kv.window_tokens) + ' tokens'));
      if (m === models[0]) {
        els.kvChip.textContent = `${Math.round((100 * pool.used) / Math.max(1, pool.total))}% · ${fmtInt(pool.used)} / ${fmtInt(pool.total)} blocks`;
        els.kvChip.title = 'Pool occupancy, from the engine\'s /v1/stats';
      }
    }
    if (!els.kvBody.querySelector('.kv-note')) els.kvBody.append(h('div', { class: 'hint kv-note', style: { marginTop: '8px' } }, 'Live from the engine\'s /v1/stats. Each pool square is a share of the blocks, grouped by holder (the engine publishes no block addresses); blocks a prefix shares are counted under each holder. Click a coloured square to open its chat.'));
  }

  function paintEngine(e) {
    if (!e) return;
    const models = e.slots.flatMap((s) => s.models.map((m) => ({ ...m, backend: s.backend, state: s.state })));
    const chat = models.filter((m) => m.kind === 'chat');
    const ready = models.filter((m) => m.ready);
    els.chip.className = 'chip ' + (ready.length ? 'success' : e.slots.some((s) => s.state === 'failed') ? 'danger' : e.slots.some((s) => s.state === 'starting') ? 'accent' : '');
    els.chip.textContent = ready.length ? ready.length + ' loaded' : e.slots.some((s) => s.state === 'starting') ? 'Loading' : 'No model';
    els.head.textContent = ready.length ? ready.map((m) => `${m.name} · ${m.backend}`).join('  |  ') : e.managed ? 'Load a model in Models to see live numbers.' : e.external ? `Attached to ${e.external}` : 'No engine configured.';

    // Memory: what the engine's /v1/stats reports, the figures its start-up lines printed.
    clear(els.mem); clear(els.tiers);
    if (!ready.length) els.mem.append(h('div', { class: 'state-box' }, h('b', null, 'Nothing loaded'), 'Placement appears here when a model is ready.'));
    else if (ready.some((m) => m.figures === 'loading')) els.mem.append(h('div', { class: 'state-box' }, h('b', null, 'Loading figures'), 'The model is ready; its placement arrives with the engine\'s first /v1/stats answer.'));
    else if (!ready.some((m) => m.placement_reported)) els.mem.append(h('div', { class: 'state-box' }, h('b', null, 'Placement not available'), 'The engine\'s /v1/stats has not reported placement for the loaded models yet (an older engine build does not report it).'));
    else {
      // A figure one model does not report is unknown for the sum too: '—', never a zero.
      const placed = ready.filter((m) => m.placement_reported), sum = (key) => (placed.some((m) => m[key] == null) ? null : placed.reduce((a, m) => a + m[key], 0));
      const weightsCard = sum('weights_on_card'), weightsHost = sum('weights_in_host'), weightsDisk = sum('weights_on_disk');
      // The placement ledger's on-card total is weights on card + KV cache on card + the working set
      // (activations and scratch); the drafter is a model of its own, beside that total.
      const cache = sum('cache_on_card'), cacheHost = sum('cache_bytes') != null && cache != null ? sum('cache_bytes') - cache : null;
      const working = placed.some((m) => m.on_card_total == null || m.weights_on_card == null || m.cache_on_card == null) ? null : placed.reduce((a, m) => a + Math.max(0, m.on_card_total - m.weights_on_card - m.cache_on_card), 0);
      const drafter = ready.reduce((a, m) => a + (m.drafter?.device_bytes || 0), 0);
      const onCards = weightsCard != null && cache != null && working != null ? weightsCard + cache + working + drafter : null;
      const total = onCards || 1;
      const seg = (cls, v, title) => h('i', { class: cls, title, style: { width: ((v || 0) / total * 100) + '%' } });
      const key = (colour, label, v, title) => h('div', { title }, h('i', { style: { background: colour } }), label, h('b', null, fmtBytes(v)));
      els.mem.append(h('div', { class: 'mem-stack' }, seg('w', weightsCard, 'Weights on the cards'), seg('k', cache, 'KV cache pool on the cards'), seg('o', working, 'Working set'), drafter ? seg('d', drafter, 'Drafter') : null),
        h('div', { class: 'mem-legend' },
          key('var(--accent-1)', 'Weights', weightsCard, 'weights_on_card of the placement ledger'),
          key('var(--kv)', 'KV cache', cache, 'cache_on_card of the placement ledger (the pool, used or not)'),
          key('var(--text-3)', 'Working set', working, 'on_card_total − weights_on_card − cache_on_card: activations, scratch and the pass workspace'),
          drafter ? key('var(--warning)', 'Drafter', drafter, 'the drafter model\'s planned device bytes (start.drafter.device_bytes), beside the target\'s ledger') : null),
        onCards != null ? h('div', { class: 'hint', style: { marginTop: '6px' } }, `${fmtBytes(onCards)} on the cards in all` + (cacheHost ? ` · ${fmtBytes(cacheHost)} of KV cache in host memory` : '') + '. From the engine\'s /v1/stats (start.placement, start.drafter).') : null);
      const dev = e.backends.find((b) => ready.some((m) => m.backend === b.backend && b.backend !== 'cpu'));
      const host = state.snapshot?.host_ram_gb, os = state.snapshot?.vram_gb;
      els.tiers.append(h('div', { style: { marginTop: '14px', borderTop: '1px solid var(--border)', paddingTop: '12px' } },
        dev?.total && onCards != null ? tier('Card', onCards / dev.total, `${fmtBytes(onCards)} / ${fmtBytes(dev.total)}`)
          : os ? tier('Cards (OS)', os[0] / os[1], `${os[0].toFixed(1)} / ${os[1].toFixed(0)} GB used, every card`) : null,
        host ? tier('Host RAM', host[0] / host[1], `${host[0].toFixed(1)} / ${host[1].toFixed(0)} GB`) : null,
        weightsHost == null || weightsDisk == null ? row('Spill', '—') : tier('Spill', weightsHost + weightsDisk ? (weightsHost + weightsDisk) / (weightsCard + weightsHost + weightsDisk) : 0, weightsHost + weightsDisk ? `${fmtBytes(weightsHost)} host · ${fmtBytes(weightsDisk)} disk` : 'no spill'),
        ...ready.filter((m) => m.drafter).map((m) => row('Drafter' + (ready.length > 1 ? ' · ' + m.name : ''), fmtDrafter(m.drafter))),
        ...ready.filter((m) => fmtComposition(m.composition)).map((m) => row('Composition' + (ready.length > 1 ? ' · ' + m.name : ''), fmtComposition(m.composition)))));
    }

    clear(els.dev);
    // The cards the operating system lists (sysfs, never opened), then each backend's probe.
    for (const c of e.cards || []) {
      els.dev.append(h('div', { class: 'dev', title: `${c.node} · PCI ${c.pci_slot} · device ${c.device_id}` }, h('div', { class: 'di' }, icon('gpu')),
        h('div', null, h('div', { class: 'dn' }, c.name || `AMD device ${c.device_id}`), h('div', { class: 'ds' }, [c.node, c.pci_slot, c.vram_total != null ? `${fmtBytes(c.vram_used)} / ${fmtBytes(c.vram_total)} used` : null].filter(Boolean).join(' · '))),
        h('div', { class: 'dm' }, c.busy_percent != null ? h('span', { class: 'chip' + (c.busy_percent > 5 ? ' accent' : '') }, Math.round(c.busy_percent) + '%') : null)));
    }
    for (const b of e.backends) {
      const inUse = e.slots.find((s) => s.backend === b.backend && s.state !== 'stopped');
      const status = b.probe === 'not-run' ? 'not probed: the UI runs no probe beside an attached engine' : !b.probed ? 'probing…' : b.available ? (b.total ? `${fmtBytes(b.total)} · ${fmtBytes(b.free)} free` : 'available') : 'not available' + (b.note ? ': ' + b.note : '');
      els.dev.append(h('div', { class: 'dev' }, h('div', { class: 'di' }, icon(b.backend === 'cpu' ? 'cpu' : 'server')), h('div', null, h('div', { class: 'dn' }, 'backend ' + b.backend), h('div', { class: 'ds' }, status)), h('div', { class: 'dm' }, inUse ? h('span', { class: 'chip accent' }, inUse.state) : null)));
    }

    clear(els.proc);
    const p = e.slots.find((s) => s.state === 'ready' || s.state === 'starting');
    const g = state.snapshot?.gpu;
    const gpuRows = g ? [row('GPU load', g.util != null ? Math.round(g.util) + '%' : '—'), row(g.temp_scope === 'SoC die' ? 'SoC die temperature' : 'GPU temperature', g.temp_c != null ? Math.round(g.temp_c) + ' °C' : 'no sensor found'), row('GPU power', g.power_w != null ? g.power_w.toFixed(1) + ' W' : 'no sensor found'), g.clock_mhz != null ? row('GPU clock', Math.round(g.clock_mhz) + ' MHz') : null] : [row('GPU', 'no source on this system')];
    if (!p) els.proc.append(h('div', { class: 'state-box' }, h('b', null, 'No engine process'), 'Load a model to see its process.'), ...gpuRows);
    else {
      // An attached engine's figures come from the OS (its process, found by its port) and its own
      // /v1/stats (uptime); what neither gives is said, not dashed.
      const unknown = p.backend === 'attached' ? 'not reported by the attached engine' : '—';
      els.proc.append(row('Backend', p.backend), row('PID', p.pid != null ? String(p.pid) : unknown), row('Address', p.address), row('Uptime', p.uptime_s != null ? fmtDuration(uptimeNow(p)) : unknown), row('CPU', p.cpu_percent != null ? p.cpu_percent.toFixed(0) + '%' : unknown), row('Resident memory', p.rss_mb != null ? fmtBytes(p.rss_mb * 1048576) : unknown), p.precision ? row('Precision', p.precision) : null, ...gpuRows,
      h('div', { class: 'hint', style: { marginTop: '8px' } }, (p.backend === 'attached' && p.pid != null ? 'PID, CPU and memory: ' + p.pid_source + '. Uptime: the engine\'s /v1/stats. ' : '') + 'GPU figures are read from the operating system, not the engine' + (g ? ' (' + g.source + ').' : '.')));
    }
  }

  function paintRequests() {
    clear(els.reqs);
    if (!requests.length) els.reqs.append(h('tr', null, h('td', { colspan: 7 }, h('div', { class: 'empty-hint' }, 'No requests yet'))));
    for (const r of requests.slice(0, 8)) {
      const tps = r.decode_ms > 0 && r.output_tokens > 1 ? (r.output_tokens - 1) / (r.decode_ms / 1000) : null;
      els.reqs.append(h('tr', { style: { cursor: 'pointer' }, onclick: () => go('requests/' + r.id) }, h('td', { class: 'mono' }, clock(r.started_at)), h('td', null, r.model), h('td', null, statusChip(r.status)), h('td', { class: 'mono' }, fmtInt(r.prompt_tokens)), h('td', { class: 'mono' }, fmtInt(r.output_tokens)), h('td', { class: 'mono' }, fmtFixed(tps)), h('td', { class: 'mono' }, fmtMs(r.ttft_ms))));
    }
  }
  async function refreshRequests() { requests = await api('requests').catch(() => requests); paintRequests(); }
  function exportCsv() {
    const lines = [['id', 'started_at', 'model', 'status', 'prompt_tokens', 'cached_tokens', 'output_tokens', 'ttft_ms', 'decode_ms', 'total_ms'].join(',')];
    for (const r of requests) lines.push([r.id, new Date(r.started_at).toISOString(), r.model, r.status, r.prompt_tokens, r.cached_tokens ?? '', r.output_tokens, r.ttft_ms ?? '', r.decode_ms ?? '', r.total_ms ?? ''].join(','));
    download('tentaforge-requests.csv', lines.join('\n'), 'text/csv');
  }

  paintLive(state.snapshot); paintEngine(state.engine); await refreshRequests();
  let ticks = 0;
  const offs = [on('tick', (s) => { paintLive(s); if (++ticks % 4 === 0) paintEngine(state.engine); }), on('snapshot', paintLive), on('engine', paintEngine), on('req', () => refreshRequests())];
  const timer = setInterval(refreshRequests, 5000);
  return () => { offs.forEach((f) => f()); clearInterval(timer); chart.destroy(); };
}

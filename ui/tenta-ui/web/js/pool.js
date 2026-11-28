// The KV pool and the seats of one served model as squares: who holds what, from the engine's
// `/v1/stats` (`kv`, `seats`, each request's `kv_blocks`) joined to the UI's chats in flight
// (`chats` of the metrics stream, matched by the engine's request number). No DOM here.

// Who holds the pool's blocks: each running request, then what is used but held by no running
// request (cached prefixes and the idle seats that wrote them), then the free blocks.
export function poolHolders(model, chats = []) {
  const kv = model.kv;
  const total = kv.blocks_total, free = kv.blocks_free, used = kv.blocks_used ?? total - free;
  // `index` is the request's place in the report, so its pool squares and its seat share a colour.
  const holders = (model.requests || []).map((r, index) => ({
    kind: 'request', blocks: r.kv_blocks || 0, request: r, index,
    chat: chats.find((c) => c.engine_request === r.id && (c.model == null || c.model === model.name)) || null,
  })).filter((x) => x.blocks > 0);
  const held = holders.reduce((a, x) => a + x.blocks, 0);
  holders.push({ kind: 'cached', blocks: Math.max(0, used - held) });
  holders.push({ kind: 'free', blocks: free });
  return { total, used, free, held, holders };
}

// The pool cut into at most `maxCells` squares of `per` blocks each, grouped by holder (the engine
// publishes no block addresses, so the order is by holder, not by address). Every holder with a
// block gets at least one square; the rounding is taken from the free and cached squares first.
export function poolCells(model, chats = [], maxCells = 192) {
  const pool = poolHolders(model, chats);
  if (!pool.total) return { ...pool, per: 0, cells: [] };
  const per = Math.max(1, Math.ceil(pool.total / maxCells)), n = Math.ceil(pool.total / per);
  const counts = pool.holders.map((x) => (x.blocks > 0 ? Math.max(1, Math.round(x.blocks / per)) : 0));
  let diff = n - counts.reduce((a, c) => a + c, 0);
  for (const i of [counts.length - 1, counts.length - 2]) {
    if (!diff) break;
    const floor = pool.holders[i].blocks > 0 ? 1 : 0, next = Math.max(floor, counts[i] + diff);
    diff -= next - counts[i]; counts[i] = next;
  }
  while (diff < 0) { // requests sharing blocks can hold more than the pool between them
    const i = counts.indexOf(Math.max(...counts));
    if (counts[i] <= 1) break;
    counts[i]--; diff++;
  }
  const cells = [];
  let start = 0;
  pool.holders.forEach((holder, i) => {
    for (let k = 0; k < counts[i]; k++) {
      const from = start + Math.floor((k * holder.blocks) / counts[i]), to = start + Math.floor(((k + 1) * holder.blocks) / counts[i]) - 1;
      cells.push({ holder, from, to: Math.max(from, to) });
    }
    start += holder.blocks;
  });
  return { ...pool, per, cells };
}

// One square per seat, at most `max`: a seat holding a request first (with its chat), then the
// free seats. Queued requests hold no seat and are counted apart.
export function seatCells(model, chats = [], max = 256) {
  const total = model.seats?.total || 0;
  const seated = (model.requests || []).filter((r) => r.phase !== 'queued');
  const queued = (model.requests || []).filter((r) => r.phase === 'queued').length;
  const busy = Math.max(model.seats?.busy || 0, seated.length);
  const cells = [];
  for (let i = 0; i < Math.min(total, max); i++) {
    const request = seated[i] || null;
    cells.push(i < busy ? { seat: i, busy: true, request, index: request ? model.requests.indexOf(request) : null, chat: request ? chats.find((c) => c.engine_request === request.id) || null : null } : { seat: i, busy: false });
  }
  return { total, busy, queued, shown: cells.length, cells };
}

// A distinct colour for the n-th running request.
export const requestColour = (index) => `hsl(${(index * 67 + 200) % 360} 72% 62%)`;

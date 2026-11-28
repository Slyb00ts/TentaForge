// Shared plumbing: DOM helpers, API client, the live event stream, formatting, Markdown renderer.
// Text from users and from models reaches the DOM only through text nodes, never innerHTML.

// The native append() turns null and false into the text "null" / "false". Views build children with
// conditionals (`cond ? node : null`), so append() is taught to skip them, as h() already does.
const nativeAppend = Element.prototype.append;
Element.prototype.append = function (...kids) {
  nativeAppend.apply(this, kids.flat(Infinity).filter((k) => k != null && k !== false));
};

const SVG_NS = 'http://www.w3.org/2000/svg';
export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

/** Hyperscript: h('div', {class: 'a', onclick: fn, dataset: {x: 1}}, 'text', childNode, [more]) */
export function h(tag, props, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value == null || value === false) continue;
    if (key === 'class') node.className = value;
    else if (key === 'dataset') Object.assign(node.dataset, value);
    // Custom properties (`--p`, `--i`) are set with setProperty: Object.assign drops them silently.
    else if (key === 'style' && typeof value === 'object') for (const [k, v] of Object.entries(value)) { if (k.startsWith('--')) node.style.setProperty(k, String(v)); else node.style[k] = v; }
    else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
    else if (value === true) node.setAttribute(key, '');
    else node.setAttribute(key, value);
  }
  append(node, kids);
  return node;
}
export function append(node, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    node.appendChild(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}
export function icon(name, cls = 'icon') {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', cls);
  const use = document.createElementNS(SVG_NS, 'use');
  use.setAttribute('href', '#i-' + name);
  svg.appendChild(use);
  return svg;
}
export const clear = (node) => { node.textContent = ''; return node; };

// ---------------------------------------------------------------- API
const keyParam = new URLSearchParams(location.search).get('key');
export const withKey = (url) => (keyParam ? url + (url.includes('?') ? '&' : '?') + 'key=' + encodeURIComponent(keyParam) : url);
export const headers = () => ({ 'Content-Type': 'application/json', ...(keyParam ? { Authorization: 'Bearer ' + keyParam } : {}) });

export class ApiError extends Error {
  constructor(message, status, body) { super(message); this.status = status; this.body = body; }
}
export async function api(path, { method = 'GET', body, signal } = {}) {
  const response = await fetch(withKey('/ui/api/' + path), { method, headers: headers(), signal, body: body === undefined ? undefined : JSON.stringify(body) });
  if (!response.ok) {
    const parsed = await response.json().catch(() => ({}));
    throw new ApiError(typeof parsed.error === 'string' ? parsed.error : response.statusText, response.status, parsed);
  }
  return response.status === 204 ? null : response.json();
}

// ---------------------------------------------------------------- event bus + live stream
const bus = new EventTarget();
export const emit = (name, detail) => bus.dispatchEvent(new CustomEvent(name, { detail }));
export const on = (name, fn) => { const l = (e) => fn(e.detail); bus.addEventListener(name, l); return () => bus.removeEventListener(name, l); };

// `seriesT` holds each sample's time (seconds, the hub's clock): the metrics stream ticks at 4 Hz.
export const state = { snapshot: null, engine: null, series: [], gpuSeries: [], seriesT: [], settings: {}, connected: false };

// One tab holds the stream; the others get its frames over a BroadcastChannel. A browser allows about six
// HTTP/1.1 connections to one address, and a stream held open by every tab left no connection for a chat: with
// four tabs two chats waited for the others to finish, with six none started. The tab that holds the Web Lock
// `tenta-events` owns the EventSource; when it closes, another tab's request for the lock is granted and takes over.
const EVENT_NAMES = ['snapshot', 'tick', 'req', 'engine', 'log'];

function handleFrame(name, data) {
  if (name === 'connection') { state.connected = data; emit('connection', data); return; }
  const value = JSON.parse(data);
  if (name === 'snapshot') {
    state.series = value.series?.decode_tps || [];
    state.gpuSeries = value.series?.gpu_util || [];
    // The snapshot's series end at its own time, one sample every 250 ms before it.
    state.seriesT = state.series.map((_, i) => value.t - (state.series.length - 1 - i) * 0.25);
    state.snapshot = value; state.connected = true;
  } else if (name === 'tick') {
    state.snapshot = value;
    // What is generated now: zero while nothing generates (the tile keeps the last request's rate).
    state.series.push(value.state === 'generating' ? value.decode_tps || 0 : 0);
    if (state.series.length > 240) state.series.shift();
    state.gpuSeries.push(value.gpu?.util ?? null);
    if (state.gpuSeries.length > 240) state.gpuSeries.shift();
    state.seriesT.push(value.t);
    if (state.seriesT.length > 240) state.seriesT.shift();
  } else if (name === 'engine') {
    state.engine = value;
    state.engineAt = Date.now();
  }
  emit(name, value);
}

function openStream(relay) {
  const source = new EventSource(withKey('/ui/api/events'));
  const last = {};
  for (const name of EVENT_NAMES) {
    source.addEventListener(name, (e) => {
      if (name === 'snapshot' || name === 'engine') last[name] = e.data;
      handleFrame(name, e.data);
      relay?.postMessage({ name, data: e.data });
    });
  }
  source.onopen = () => { handleFrame('connection', true); relay?.postMessage({ name: 'connection', data: true }); };
  source.onerror = () => { handleFrame('connection', false); relay?.postMessage({ name: 'connection', data: false }); };
  // A tab that joins later asks for what it missed: the newest snapshot and engine frame.
  if (relay) relay.onmessage = (m) => { if (m.data?.hello) for (const name of ['snapshot', 'engine']) if (last[name]) relay.postMessage({ name, data: last[name] }); };
  return source;
}

export function connectEvents() {
  if (!('locks' in navigator) || typeof BroadcastChannel === 'undefined') { openStream(null); return; }
  const channel = new BroadcastChannel('tenta-events');
  channel.onmessage = (m) => { if (m.data?.name) handleFrame(m.data.name, m.data.data); };
  channel.postMessage({ hello: true });
  // The lock is held for as long as this promise is pending, that is until the tab closes.
  navigator.locks.request('tenta-events', () => new Promise(() => {
    channel.onmessage = null;
    openStream(channel);
  }));
}

export async function loadSettings() {
  try { state.settings = await api('settings'); } catch { state.settings = {}; }
  applyAppearance();
  return state.settings;
}
export async function saveSettings(patch) {
  Object.assign(state.settings, patch);
  applyAppearance();
  await api('settings', { method: 'PUT', body: patch });
  emit('settings', state.settings);
}
export function applyAppearance() {
  document.documentElement.dataset.motion = state.settings.animations === false ? 'off' : 'on';
}

// ---------------------------------------------------------------- formatting
export const fmtInt = (v) => (v == null ? '—' : Math.round(v).toLocaleString('en-US'));
export const fmtFixed = (v, d = 1) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));
export function fmtBytes(bytes) {
  if (bytes == null) return '—';
  // Decimal units everywhere (GB = 10^9 bytes, MB = 10^6), as the engine's start lines and the
  // vendors' tools print sizes; the server's GB figures (host memory, the cards) are decimal too.
  const gb = bytes / 1e9;
  if (gb >= 1) return gb.toFixed(gb >= 10 ? 1 : 2) + ' GB';
  const mb = bytes / 1e6;
  return (mb >= 10 ? mb.toFixed(0) : mb.toFixed(1)) + ' MB';
}
// The drafter a model's `/v1/stats` names (`start.drafter`), in one line; null with none.
export function fmtDrafter(d) {
  if (!d) return null;
  const perCard = d.rank_bytes?.length ? ' (' + d.rank_bytes.map(fmtBytes).join(' + ') + ' by card)' : '';
  return [`${d.kind} ${d.id}`, fmtBytes(d.device_bytes) + perCard, d.embedding ? 'embedding ' + d.embedding : null, d.rings != null ? d.rings + ' rings' : null].filter(Boolean).join(' · ');
}
// The composition a model's `/v1/stats` names (`start.composition`), in one line; null with none.
export function fmtComposition(c) {
  if (!c) return null;
  return [c.span && c.span !== 'none' ? `${c.span} span over ${c.devices.join(',')}` : c.devices?.length ? 'card ' + c.devices.join(',') : null,
    c.exchange_precision ? 'exchange ' + c.exchange_precision : null, c.sampler ? `sampler ${c.sampler}, picks ${c.picks}` : null].filter(Boolean).join(' · ') || null;
}
// An engine frame is sent when something changes, not every second: an uptime it carries is aged
// by the time since that frame arrived.
export const uptimeNow = (slot) => (slot?.uptime_s == null ? null : slot.uptime_s + Math.max(0, Math.floor((Date.now() - (state.engineAt || Date.now())) / 1000)));
export const fmtMs = (ms) => (ms == null ? '—' : ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : Math.round(ms) + ' ms');
export function fmtDuration(seconds) {
  if (seconds == null) return '—';
  if (seconds < 90) return Math.round(seconds) + ' s';
  if (seconds < 5400) return Math.round(seconds / 60) + ' min';
  if (seconds < 172800) return (seconds / 3600).toFixed(1) + ' h';
  return Math.round(seconds / 86400) + ' d';
}
export function ago(ms) {
  const s = Math.max(0, (Date.now() - ms) / 1000);
  if (s < 60) return 'just now';
  if (s < 3600) return Math.floor(s / 60) + ' min ago';
  if (s < 86400) return Math.floor(s / 3600) + ' h ago';
  return new Date(ms).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}
export const clock = (ms) => new Date(ms).toLocaleTimeString('en-GB');

export function toast(message, kind = 'info') {
  const box = $('#toasts');
  const node = h('div', { class: 'toast ' + kind }, message);
  box.appendChild(node);
  setTimeout(() => { node.classList.add('out'); setTimeout(() => node.remove(), 300); }, kind === 'error' ? 7000 : 3500);
}

export function sparkline(svg, data, width = 56, height = 22) {
  const points = data.slice(-30);
  if (points.length < 2) return;
  const min = Math.min(...points), max = Math.max(...points), range = max - min || 1, step = width / (points.length - 1);
  const d = points.map((v, i) => (i ? 'L' : 'M') + (i * step).toFixed(1) + ' ' + (height - 2 - ((v - min) / range) * (height - 4)).toFixed(1)).join('');
  if (!svg.firstChild) {
    const path = document.createElementNS(SVG_NS, 'path');
    for (const [k, v] of [['fill', 'none'], ['stroke', 'currentColor'], ['stroke-width', '1.5'], ['stroke-linejoin', 'round'], ['stroke-linecap', 'round']]) path.setAttribute(k, v);
    svg.appendChild(path);
  }
  svg.firstChild.setAttribute('d', d);
}

export function download(filename, text, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h('a', { href: url, download: filename });
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------- Markdown
const INLINE = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*|\[[^\]\n]+\]\(https?:\/\/[^)\s]+\))/g;
export function inline(parent, text) {
  for (const part of text.split(INLINE)) {
    if (!part) continue;
    if (part.length > 2 && part.startsWith('`') && part.endsWith('`')) parent.appendChild(h('code', null, part.slice(1, -1)));
    else if (part.startsWith('**') && part.endsWith('**') && part.length > 4) parent.appendChild(h('strong', null, part.slice(2, -2)));
    else if (part.startsWith('*') && part.endsWith('*') && part.length > 2) parent.appendChild(h('em', null, part.slice(1, -1)));
    else if (part.startsWith('[')) {
      const m = /^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/.exec(part);
      parent.appendChild(m ? h('a', { href: m[2], target: '_blank', rel: 'noopener noreferrer' }, m[1]) : document.createTextNode(part));
    } else parent.appendChild(document.createTextNode(part));
  }
}

function codeBlock(lang, code, onPreview) {
  const copy = h('button', { type: 'button', class: 'ibtn', title: 'Copy', style: { width: '22px', height: '22px' } }, icon('copy', 'icon icon-sm'));
  copy.addEventListener('click', () => navigator.clipboard?.writeText(code).then(() => toast('Copied')));
  const previewable = onPreview && (lang === 'html' || lang === 'svg');
  const preview = previewable ? h('button', { type: 'button', class: 'btn btn-ghost btn-sm', onclick: () => onPreview(lang, code) }, icon('eye'), 'Preview') : null;
  return h('div', { class: 'codeblk' }, h('div', { class: 'ch' }, h('span', null, lang || 'code'), h('span', { class: 'sp' }), preview, copy), h('pre', null, code));
}

function splitRow(line) {
  return line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
}

export function renderMarkdown(root, text, { onPreview } = {}) {
  clear(root);
  const lines = text.split('\n');
  let i = 0, para = [];
  const flush = () => { if (para.length) { const p = h('p'); inline(p, para.join(' ')); root.appendChild(p); para = []; } };
  while (i < lines.length) {
    const line = lines[i];
    const fence = /^```\s*([\w+-]*)\s*$/.exec(line);
    if (fence) {
      flush();
      const body = []; i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) body.push(lines[i++]);
      i++;
      root.appendChild(codeBlock(fence[1].toLowerCase(), body.join('\n'), onPreview));
      continue;
    }
    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    if (heading) { flush(); const e = h('h' + (heading[1].length + 2), { class: 'md-h' }); inline(e, heading[2]); root.appendChild(e); i++; continue; }
    if (/^\s*([-*]|\d+\.)\s+/.test(line)) {
      flush();
      const ordered = /^\s*\d+\./.test(line), list = h(ordered ? 'ol' : 'ul');
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) { const li = h('li'); inline(li, lines[i].replace(/^\s*([-*]|\d+\.)\s+/, '')); list.appendChild(li); i++; }
      root.appendChild(list);
      continue;
    }
    if (line.includes('|') && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1] || '')) {
      flush();
      const head = splitRow(line); i += 2;
      const table = h('table', { class: 'tf-table md-table' }, h('thead', null, h('tr', null, head.map((c) => { const th = h('th'); inline(th, c); return th; }))));
      const bodyEl = h('tbody');
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) { bodyEl.appendChild(h('tr', null, splitRow(lines[i]).map((c) => { const td = h('td'); inline(td, c); return td; }))); i++; }
      table.appendChild(bodyEl);
      root.appendChild(h('div', { class: 'table-wrap' }, table));
      continue;
    }
    if (/^>\s?/.test(line)) { flush(); const q = h('blockquote'); const quoted = []; while (i < lines.length && /^>\s?/.test(lines[i])) quoted.push(lines[i++].replace(/^>\s?/, '')); inline(q, quoted.join(' ')); root.appendChild(q); continue; }
    if (!line.trim()) { flush(); i++; continue; }
    para.push(line.trim()); i++;
  }
  flush();
}

/** Line diff by longest common subsequence: [{t: ' ' | '+' | '-', s}] */
export function diffLines(a, b) {
  const x = a.split('\n'), y = b.split('\n');
  const table = Array.from({ length: x.length + 1 }, () => new Uint16Array(y.length + 1));
  for (let i = x.length - 1; i >= 0; i--) for (let j = y.length - 1; j >= 0; j--) table[i][j] = x[i] === y[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
  const out = []; let i = 0, j = 0;
  while (i < x.length && j < y.length) {
    if (x[i] === y[j]) { out.push({ t: ' ', s: x[i] }); i++; j++; }
    else if (table[i + 1][j] >= table[i][j + 1]) out.push({ t: '-', s: x[i++] });
    else out.push({ t: '+', s: y[j++] });
  }
  while (i < x.length) out.push({ t: '-', s: x[i++] });
  while (j < y.length) out.push({ t: '+', s: y[j++] });
  return out;
}

export const go = (path) => { location.hash = '#/' + path; };

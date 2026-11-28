// Command palette: search conversations and messages, jump anywhere, run commands.
import { $, api, clear, h, icon } from './core.js';

let host, goto_, input, results, items = [], sel = 0, timer;

export function initPalette({ go }) {
  goto_ = go; host = $('#palette');
  host.addEventListener('mousedown', (e) => { if (e.target === host) closePalette(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !host.hidden) closePalette(); });
}
export function closePalette() { host.hidden = true; clear(host); }

const COMMANDS = [
  ['Load a model…', 'layers', '⌘M', 'models'], ['Open dashboard', 'activity', '⌘D', 'dashboard'], ['New chat', 'newchat', '⌘N', 'chat/new'],
  ['Open requests', 'clock', '', 'requests'], ['Open settings', 'settings', '', 'settings'],
];

function mark(text) {
  const frag = document.createDocumentFragment(); let on = false;
  for (const p of text.split(/([\u0001\u0002])/)) { if (p === '\u0001') on = true; else if (p === '\u0002') on = false; else if (p) frag.append(on ? h('mark', null, p) : p); }
  return frag;
}

export function openPalette() {
  input = h('input', { 'aria-label': 'Search', placeholder: 'Search chats, messages, commands…', autocomplete: 'off' });
  results = h('div', { class: 'cmd-r' });
  clear(host).append(h('div', { class: 'cmd-box' }, h('div', { class: 'cmd-in' }, icon('search'), input, h('span', { class: 'kbd' }, 'esc')), results));
  host.hidden = false; input.focus();
  input.addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(update, 120); });
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { sel = Math.min(items.length - 1, sel + 1); paint(); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { sel = Math.max(0, sel - 1); paint(); e.preventDefault(); }
    else if (e.key === 'Enter') { items[sel]?.run(); }
  });
  update();
}

async function update() {
  const q = input.value.trim().toLowerCase();
  items = [];
  if (q) {
    const found = await api('search?q=' + encodeURIComponent(q)).catch(() => ({ conversations: [], messages: [] }));
    for (const c of found.conversations.slice(0, 5)) items.push({ g: 'Chats', icon: 'message', label: c.title, hint: c.model, run: () => { closePalette(); goto_('chat/' + c.id); } });
    for (const m of found.messages.slice(0, 5)) items.push({ g: 'Messages', icon: 'file', label: m.snippet, hint: m.title, run: () => { closePalette(); goto_('chat/' + m.conversation_id); } });
  }
  for (const [label, ic, hint, route] of COMMANDS) if (!q || label.toLowerCase().includes(q)) items.push({ g: 'Commands', icon: ic, label, hint, run: () => { closePalette(); goto_(route); } });
  sel = 0; paint();
}
function paint() {
  clear(results);
  if (!items.length) results.append(h('div', { class: 'empty-hint' }, 'Nothing found'));
  let g = null;
  items.forEach((it, i) => {
    if (it.g !== g) { g = it.g; results.append(h('div', { class: 'g' }, g)); }
    results.append(h('div', { class: 'it' + (i === sel ? ' sel' : ''), onmousemove: () => { if (sel !== i) { sel = i; paint(); } }, onclick: it.run }, icon(it.icon), h('span', null, mark(it.label)), h('span', { style: { marginLeft: 'auto', font: '500 10.5px var(--mono)', color: 'var(--text-3)' } }, it.hint || '')));
  });
}

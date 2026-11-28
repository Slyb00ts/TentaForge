// The dashboard's throughput chart: generation t/s over the last minute, with the GPU's load in a
// strip of its own below it. Two measures of different units get two panels on one time axis,
// never two y-scales on one plot. The SVG is drawn at the container's own size (ResizeObserver),
// so its text is never stretched and its hairlines are snapped to device pixels.
// Hover, touch and the arrow keys move a crosshair that snaps to the nearest sample and reads
// out every series there.

const NS = 'http://www.w3.org/2000/svg';
const WINDOW_S = 60;

function el(tag, attrs = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

// A round step (1, 2, 2.5 or 5 times a power of ten) giving at most `count` intervals up to `max`.
// The caller passes the data's maximum with 10 % headroom, so a series never runs along the top line.
export function niceScale(max, count = 4) {
  const top = Math.max(max, 1e-9);
  const raw = top / count, power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw);
  const niceMax = Math.ceil(top / step - 1e-9) * step;
  const ticks = [];
  for (let v = 0; v <= niceMax + step / 2; v += step) ticks.push(+v.toFixed(6));
  return { max: niceMax, step, ticks };
}

const fmtTick = (v) => (v >= 10000 ? Math.round(v / 1000) + 'K' : v.toLocaleString('en-US', { maximumFractionDigits: 1 }));

export function createTimeChart({ series }) {
  // series: [{ key, name, unit, colour (CSS var), fixedMax?, format(v) }] — the first is the main panel.
  const root = document.createElement('div');
  root.className = 'tchart';
  root.tabIndex = 0;
  root.setAttribute('role', 'img');
  const svg = el('svg', { class: 'tchart-svg' });
  root.appendChild(svg);
  const tip = document.createElement('div');
  tip.className = 'tchart-tip';
  tip.hidden = true;
  root.appendChild(tip);

  let data = { t: [], values: series.map(() => []) };
  let size = { w: 0, h: 0 };
  let hoverT = null; // the hovered sample's time, kept while new samples arrive
  let geometry = null;

  const dpr = () => window.devicePixelRatio || 1;
  // A 1px hairline lands on a device pixel row, never blurred across two.
  const crisp = (v) => (Math.round(v * dpr()) + 0.5) / dpr();

  function layout() {
    const { w, h } = size;
    const left = 44, right = 12, axis = 22, gap = 14, titleH = 16;
    const strip = Math.max(44, Math.round((h - axis) * 0.24));
    const main = Math.max(60, h - axis - strip - gap - titleH * 2);
    const panels = [
      { top: titleH, height: main },
      { top: titleH + main + gap + titleH, height: strip },
    ];
    return { left, right, plotW: Math.max(10, w - left - right), axisY: panels[1].top + panels[1].height, panels };
  }

  function draw() {
    const { w, h } = size;
    if (w < 40 || h < 80) return;
    svg.setAttribute('width', w);
    svg.setAttribute('height', h);
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    svg.textContent = '';
    const g = layout();
    const tEnd = data.t.length ? data.t.at(-1) : Date.now() / 1000, tStart = tEnd - WINDOW_S;
    const x = (t) => g.left + ((t - tStart) / WINDOW_S) * g.plotW;
    geometry = { g, x, tStart, tEnd, scales: [] };

    series.forEach((s, si) => {
      const panel = g.panels[si];
      const values = data.values[si];
      const visible = values.filter((v, i) => v != null && data.t[i] >= tStart);
      const scale = s.fixedMax != null ? { max: s.fixedMax, ticks: s.ticks } : niceScale(Math.max(10, ...visible) * 1.1, panel.height < 100 ? 2 : 4);
      const y = (v) => panel.top + panel.height - (v / scale.max) * panel.height;
      geometry.scales.push({ y, scale });
      // Panel title, which is also the axis's unit label.
      const title = el('text', { x: g.left, y: panel.top - 5, class: 'tchart-title' }, svg);
      title.textContent = `${s.name} · ${s.unit}`;
      // Gridlines and y ticks: hairline, solid, recessive.
      for (const v of scale.ticks) {
        const yy = crisp(y(v));
        el('line', { x1: g.left, x2: g.left + g.plotW, y1: yy, y2: yy, class: v === 0 ? 'tchart-base' : 'tchart-grid' }, svg);
        const label = el('text', { x: g.left - 8, y: y(v) + 3.5, class: 'tchart-tick', 'text-anchor': 'end' }, svg);
        label.textContent = fmtTick(v) + (s.tickSuffix || '');
      }
      // The line (gaps where a sample is unknown) and, for the main panel, its 10 % wash.
      const runs = [];
      let run = [];
      values.forEach((v, i) => {
        if (v == null || data.t[i] < tStart - 1) { if (run.length) runs.push(run); run = []; return; }
        run.push([x(data.t[i]), y(Math.min(v, scale.max))]);
      });
      if (run.length) runs.push(run);
      for (const r of runs) {
        const d = r.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join('');
        if (si === 0 && r.length > 1) el('path', { d: d + `L${r.at(-1)[0].toFixed(1)} ${panel.top + panel.height}L${r[0][0].toFixed(1)} ${panel.top + panel.height}Z`, class: 'tchart-area', style: `fill: var(${s.colour})` }, svg);
        el('path', { d, class: 'tchart-line', style: `stroke: var(${s.colour})` }, svg);
      }
    });

    // Time axis: seconds before the newest sample, every 15 s (30 s when narrow).
    const every = g.plotW < 360 ? 30 : 15;
    for (let ago = 0; ago <= WINDOW_S; ago += every) {
      const xx = x(tEnd - ago);
      el('line', { x1: crisp(xx), x2: crisp(xx), y1: g.axisY, y2: g.axisY + 4, class: 'tchart-base' }, svg);
      const label = el('text', { x: xx, y: g.axisY + 16, class: 'tchart-tick', 'text-anchor': ago === 0 ? 'end' : ago === WINDOW_S ? 'start' : 'middle' }, svg);
      label.textContent = ago === 0 ? 'now' : `−${ago} s`;
    }

    // The hover layer: crosshair, a ringed dot on each line, one tooltip for every series.
    const i = nearestIndex(hoverT);
    if (i != null && data.t[i] >= tStart) {
      const xx = crisp(x(data.t[i]));
      el('line', { x1: xx, x2: xx, y1: g.panels[0].top, y2: g.axisY, class: 'tchart-cross' }, svg);
      series.forEach((s, si) => {
        const v = data.values[si][i];
        if (v == null) return;
        el('circle', { cx: x(data.t[i]), cy: geometry.scales[si].y(Math.min(v, geometry.scales[si].scale.max)), r: 4, class: 'tchart-dot', style: `fill: var(${s.colour})` }, svg);
      });
      showTip(i, x(data.t[i]));
    } else tip.hidden = true;
    root.setAttribute('aria-label', summary());
  }

  function nearestIndex(t) {
    if (t == null || !data.t.length) return null;
    let best = null, bestD = Infinity;
    data.t.forEach((ti, i) => { const d = Math.abs(ti - t); if (d < bestD) { bestD = d; best = i; } });
    return bestD <= 1 ? best : null;
  }

  function showTip(i, px) {
    tip.textContent = '';
    const when = document.createElement('div');
    when.className = 'tchart-tip-t';
    when.textContent = new Date(data.t[i] * 1000).toLocaleTimeString('en-GB') + ` · ${Math.max(0, data.t.at(-1) - data.t[i]).toFixed(1)} s ago`;
    tip.appendChild(when);
    series.forEach((s, si) => {
      const row = document.createElement('div');
      row.className = 'tchart-tip-row';
      const key = document.createElement('i');
      key.style.background = `var(${s.colour})`;
      const value = document.createElement('b');
      const v = data.values[si][i];
      value.textContent = v == null ? 'no reading' : s.format(v);
      const name = document.createElement('span');
      name.textContent = s.name;
      row.append(key, value, name);
      tip.appendChild(row);
    });
    tip.hidden = false;
    // Beside the crosshair, on whichever side has room, inside the chart.
    const tw = tip.offsetWidth, room = size.w - px - 14;
    tip.style.left = (room >= tw ? px + 12 : Math.max(0, px - tw - 12)) + 'px';
    tip.style.top = (geometry.g.panels[0].top + 4) + 'px';
  }

  function summary() {
    const s0 = data.values[0].filter((v) => v != null);
    const last = s0.at(-1);
    return `${series[0].name} over the last minute: ${last != null ? series[0].format(last) : 'no reading'} now, peak ${s0.length ? series[0].format(Math.max(...s0)) : 'none'}.`;
  }

  // Pointer: mouse and touch alike. The pointer only has to be near a time, never on a line.
  const fromEvent = (e) => {
    if (!geometry) return null;
    const rect = svg.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const { g, tStart } = geometry;
    // Anywhere over the chart counts: past either end of the plot it clamps to the first or last sample.
    if (px < 0 || px > size.w) return null;
    return tStart + ((Math.min(Math.max(px, g.left), g.left + g.plotW) - g.left) / g.plotW) * WINDOW_S;
  };
  const move = (e) => { const t = fromEvent(e); const i = nearestIndex(t ?? -1); hoverT = i == null ? null : data.t[i]; draw(); };
  root.addEventListener('pointermove', move);
  root.addEventListener('pointerdown', move);
  root.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') { hoverT = null; draw(); } });
  // A tap outside the chart clears a touch reading.
  const outside = (e) => { if (!root.contains(e.target) && hoverT != null) { hoverT = null; draw(); } };
  document.addEventListener('pointerdown', outside);
  // Keyboard: the arrows walk the samples, Escape clears.
  root.addEventListener('keydown', (e) => {
    if (!data.t.length) return;
    let i = nearestIndex(hoverT);
    if (e.key === 'ArrowLeft') i = Math.max(0, (i ?? data.t.length) - 1);
    else if (e.key === 'ArrowRight') i = Math.min(data.t.length - 1, (i ?? data.t.length - 2) + 1);
    else if (e.key === 'Escape') i = null;
    else return;
    e.preventDefault();
    hoverT = i == null ? null : data.t[i];
    draw();
  });
  root.addEventListener('blur', () => { hoverT = null; draw(); });

  const observer = new ResizeObserver((entries) => {
    const box = entries[0].contentRect;
    size = { w: Math.floor(box.width), h: Math.floor(box.height) };
    draw();
  });
  observer.observe(root);
  // A change of zoom or screen changes the device pixel ratio without a resize.
  let mq = null;
  const watchDpr = () => { mq?.removeEventListener('change', onDpr); mq = matchMedia(`(resolution: ${dpr()}dppx)`); mq.addEventListener('change', onDpr); };
  const onDpr = () => { watchDpr(); draw(); };
  watchDpr();

  return {
    el: root,
    update(t, values) { data = { t, values }; draw(); },
    destroy() { observer.disconnect(); mq?.removeEventListener('change', onDpr); document.removeEventListener('pointerdown', outside); },
  };
}

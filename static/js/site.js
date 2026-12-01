/* TRACE project page: reading route, the opening clips and the interactive figures.
   Figures read window.TRACE_DATA (tools/build_data.py), window.TRACE_MEDIA (tools/build_media.py) and window.TRACE_TEASER (tools/build_teaser.py). */
(function () {
  'use strict';
  const D = window.TRACE_DATA, M = window.TRACE_MEDIA;
  const NS = 'http://www.w3.org/2000/svg';
  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const C = { src: css('--c-src'), st: css('--c-st'), ours: css('--c-ours'), other: css('--c-other'), real: css('--c-real'), false: css('--c-false'),
              good: css('--c-good'), ink: css('--text'), muted: css('--muted'), faint: css('--faint'), grid: css('--grid'), bg: css('--bg') };
  const BOX = { tp: '#2cc85a', fp: '#f03c3c', fn: '#ffd728', gt: '#ffffff' };
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ------------------------------------------------------------------ helpers
  function el(tag, attrs, parent, text) {
    const node = document.createElementNS(NS, tag);
    for (const k in attrs) node.setAttribute(k, attrs[k]);
    if (text != null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  function html(tag, cls, parent, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    if (parent) parent.appendChild(node);
    return node;
  }
  function responsive(viz, draw) {
    let w = 0;
    const run = () => { const nw = Math.round(viz.clientWidth); if (nw && nw !== w) { w = nw; draw(w); } };
    new ResizeObserver(run).observe(viz);
    run();
    return () => { if (w) draw(w); };
  }
  function tooltip(viz) {
    const tip = html('div', 'tip', viz);
    return {
      show(x, y, content) {
        tip.innerHTML = content;
        tip.classList.add('is-on');
        const w = tip.offsetWidth, h = tip.offsetHeight, W = viz.clientWidth;
        let left = x + 12;
        if (left + w > W) left = Math.max(0, x - w - 12);
        let top = y - h - 10;
        if (top < 0) top = y + 14;
        tip.style.left = left + 'px'; tip.style.top = top + 'px';
      },
      hide() { tip.classList.remove('is-on'); }
    };
  }
  const row = (k, v) => `<div class="row"><span>${k}</span><span>${v}</span></div>`;
  const f2 = v => v.toFixed(2), f3 = v => v == null ? '–' : v.toFixed(3), f1 = v => v.toFixed(1);
  function seg(group, attr, onChange) {
    group.addEventListener('click', ev => {
      const b = ev.target.closest(`button[data-${attr}]`);
      if (!b || b.classList.contains('is-active')) return;
      group.querySelectorAll('button').forEach(x => x.classList.toggle('is-active', x === b));
      onChange(b.dataset[attr]);
    });
  }
  function animate(ms, step, done) {
    if (reduceMotion) { step(1); if (done) done(); return () => {}; }
    let raf, t0 = null, stopped = false;
    const finish = () => { if (stopped) return; stopped = true; cancelAnimationFrame(raf); step(1); if (done) done(); };
    const tick = t => {
      if (stopped) return;
      if (t0 == null) t0 = t;
      const p = Math.min(1, (t - t0) / ms);
      if (p >= 1) return finish();
      step(p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    const guard = setTimeout(finish, ms + 120);      // a hidden tab pauses animation frames; the end state must still arrive
    return () => { stopped = true; cancelAnimationFrame(raf); clearTimeout(guard); };
  }
  const path = (pts) => pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ');
  function ticks(lo, hi, n) {
    const span = hi - lo, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(s => s >= raw);
    const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
    return out;
  }
  function subText(attrs, parent, a, sub, b) {      // "mAP" + subscript "50" + rest
    const t = el('text', attrs, parent, a);
    el('tspan', { 'baseline-shift': 'sub', 'font-size': '0.75em' }, t, sub);
    if (b) el('tspan', {}, t, b);
    return t;
  }
  function boxes(svg, list) {      // list: [kind, x, y, w, h] in fractions of the frame
    svg.replaceChildren();
    const order = { gt: 0, fn: 1, fp: 2, tp: 3 };
    list.slice().sort((a, b) => order[a[0]] - order[b[0]]).forEach(([k, x, y, w, h]) => {
      el('rect', { x: x * 100, y: y * 100, width: w * 100, height: h * 100, stroke: BOX[k], 'stroke-width': k === 'gt' ? 1.2 : 1.8 }, svg);
    });
  }
  function frame(parent, src, aspect, alt) {
    parent.style.aspectRatio = aspect;
    const img = html('img', '', parent); img.src = src; img.alt = alt; img.loading = 'lazy';
    return el('svg', { viewBox: '0 0 100 100', preserveAspectRatio: 'none', 'aria-hidden': 'true' }, parent);
  }

  // ------------------------------------------------------------------ reading route
  (function route() {
    const nav = document.querySelector('.route');
    if (!nav) return;
    const track = document.getElementById('route-track'), progress = document.getElementById('route-progress');
    const marker = document.getElementById('route-marker'), label = document.getElementById('route-label');
    const stops = [...nav.querySelectorAll('.route-stop')];
    const sections = stops.map(s => document.querySelector(s.getAttribute('href')));
    const n = stops.length, X0 = 16, X1 = 684;
    const ys = [19, 10, 20, 9, 22, 13, 20, 10, 18, 11];
    const pts = stops.map((_, i) => [X0 + (X1 - X0) * i / (n - 1), ys[i % ys.length]]);
    let d = `M ${pts[0][0]} ${pts[0][1]}`;
    for (let i = 1; i < n; i++) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i], h = (x1 - x0) * 0.45;
      d += ` C ${x0 + h} ${y0} ${x1 - h} ${y1} ${x1} ${y1}`;
    }
    track.setAttribute('d', d); progress.setAttribute('d', d);
    stops.forEach((s, i) => { s.style.left = pts[i][0] / 700 * 100 + '%'; s.style.top = 29 + pts[i][1] * 24 / 32 + 'px'; });
    nav.querySelectorAll('.route-parts span').forEach(sp => {
      const a = pts[+sp.dataset.from][0], b = pts[+sp.dataset.to][0];
      if (!sp.style.left) sp.style.left = (a + b) / 2 / 700 * 100 + '%';
    });
    const total = progress.getTotalLength();
    function lengthAtX(x) {
      let lo = 0, hi = total;
      for (let k = 0; k < 22; k++) { const mid = (lo + hi) / 2; if (progress.getPointAtLength(mid).x < x) lo = mid; else hi = mid; }
      return (lo + hi) / 2;
    }
    const stopLen = pts.map(p => lengthAtX(p[0]));
    let active = -2, queued = false;
    function update() {
      queued = false;
      const pos = scrollY + innerHeight * 0.3;
      const tops = sections.map(s => s.getBoundingClientRect().top + scrollY);
      let cur = -1;
      for (let i = 0; i < n; i++) if (pos >= tops[i]) cur = i;
      let dist = 0;
      if (cur >= 0) {
        const end = cur + 1 < n ? tops[cur + 1] : document.documentElement.scrollHeight;
        const f = Math.max(0, Math.min(1, (pos - tops[cur]) / Math.max(1, end - tops[cur])));
        dist = stopLen[cur] + f * ((cur + 1 < n ? stopLen[cur + 1] : total) - stopLen[cur]);
      }
      progress.style.strokeDasharray = `${dist} ${total + 10}`;
      const p = progress.getPointAtLength(dist);
      marker.style.left = p.x / 700 * 100 + '%';
      marker.style.top = 29 + p.y * 24 / 32 + 'px';
      marker.style.opacity = cur < 0 ? '0' : '1';
      stops.forEach((s, i) => {
        s.classList.toggle('is-passed', i <= cur);
        if (i === cur) s.setAttribute('aria-current', 'location'); else s.removeAttribute('aria-current');
      });
      if (cur !== active) {
        active = cur;
        label.hidden = cur < 0;
        label.textContent = cur < 0 ? '' : stops[cur].dataset.title;
      }
      if (cur >= 0) {
        const half = label.offsetWidth / 2, center = p.x / 700 * nav.clientWidth;
        label.style.left = Math.max(half + 2, Math.min(nav.clientWidth - half - 2, center)) + 'px';
      }
    }
    const queue = () => { if (!queued) { queued = true; requestAnimationFrame(update); } };
    addEventListener('scroll', queue, { passive: true });
    addEventListener('resize', queue);
    addEventListener('load', queue);
    update();
  })();

  // ------------------------------------------------------------------ opening figure: one clip per domain
  (function teaser() {
    const host = document.querySelector('[data-role="teaser"]'), T = window.TRACE_TEASER;
    if (!host || !T) return;
    const cap = document.querySelector('[data-role="teaser-caption"]');
    T.rows.forEach(r => {
      const rowEl = html('div', 'teaser-row', host);
      html('p', 'teaser-name', rowEl).innerHTML = `<b>${r.name}</b>`;
      const img = html('img', '', rowEl);
      img.width = r.w; img.height = r.h; img.loading = 'lazy';
      img.alt = `A ${r.name} clip three times, with the boxes of the source detector, of self-training and of our method.`;
      img.src = `static/media/teaser_${r.key}.${reduceMotion ? 'jpg' : 'gif'}?v=4`;      // a still frame when motion is not wanted
      const tags = html('div', 'teaser-caps', rowEl);
      r.panels.forEach(p => { html('div', '', tags).innerHTML = `<b>${p.name}</b>${f1(p.found)} of ${f1(r.gt_per_frame)} ${r.noun} per frame, ${f1(p.false)} false`; });
    });
    if (cap && T.rows.length < 3) cap.append(' Clips from the other domains are being added.');
  })();

  // ------------------------------------------------------------------ figure: one frame per domain
  (function domains() {
    const fig = document.getElementById('fig-domains');
    if (!fig || !D) return;
    const grid = fig.querySelector('[data-role="grid"]');
    const NAME = { cfc22: 'CFC22', hela: 'Fluo-N2DL-HeLa', animaltrack: 'AnimalTrack' };
    const TITLE = { 'Ground Truth': 'Annotated', Ours: 'Ours' };
    html('div', '', grid);
    D.domains[0].panels.forEach(p => html('div', 'dh', grid, TITLE[p.title] || p.title));
    D.domains.forEach(r => {
      html('div', 'dr', grid, NAME[r.key]);
      r.panels.forEach(p => {
        const cell = html('div', 'dc', grid), fr = html('div', 'frame', cell);
        const svg = frame(fr, `static/media/domain_${r.key}.jpg?v=1`, r.aspect, `${NAME[r.key]} frame, ${TITLE[p.title] || p.title}: ${p.count}`);
        boxes(svg, p.boxes);
        html('div', 'dn', cell, p.count);
      });
    });
  })();

  // ------------------------------------------------------------------ figure: epochs
  (function epochs() {
    const fig = document.getElementById('fig-epochs');
    if (!fig || !D || !M) return;
    const E = D.epochs, A = { st: E.arms.selftrain, tr: E.arms.trace_pft }, F = M.epoch;
    const range = fig.querySelector('#ep-range'), epOut = fig.querySelector('[data-role="ep"]'), play = fig.querySelector('[data-role="play"]');
    const svgs = {}, counts = {};
    [['st', 'selftrain', 'self-training'], ['tr', 'trace_pft', 'TRACE']].forEach(([k, arm, nm]) => {
      svgs[k] = frame(fig.querySelector(`[data-role="frame-${k}"]`), 'static/media/epoch_frame.jpg?v=1', `${F.w} / ${F.h}`, `Sonar frame with the boxes of ${nm} above the high gate`);
      counts[k] = fig.querySelector(`[data-role="count-${k}"]`);
      svgs[k].arm = arm;
    });
    let idx = 0;
    const redraws = [];
    function chart(role, key, lo, hi, fmt, ref, tfmt) {
      const viz = fig.querySelector(`[data-role="${role}"]`);
      redraws.push(responsive(viz, W => {
        viz.querySelectorAll('svg').forEach(s => s.remove());
        const H = 170, ML = 40, MR = 44, MT = 8, MB = 26;
        const x = e => ML + e / 30 * (W - ML - MR), y = v => H - MB - (v - lo) / (hi - lo) * (H - MB - MT);
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${key} over thirty epochs for self-training and TRACE` }, viz);
        ticks(lo, hi, 2).forEach(t => { el('line', { x1: ML, x2: W - MR, y1: y(t), y2: y(t), class: 'v-grid' }, svg); el('text', { x: ML - 5, y: y(t) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, (tfmt || fmt)(t)); });
        [0, 6, 12, 18, 24, 30].forEach(e => el('text', { x: x(e), y: H - 9, 'text-anchor': 'middle', class: 'v-tick' }, svg, e));
        el('text', { x: W - MR + 6, y: H - 9, class: 'v-tick' }, svg, 'epoch');
        if (ref != null) el('line', { x1: ML, x2: W - MR, y1: y(ref), y2: y(ref), stroke: C.faint, 'stroke-width': 1.2, 'stroke-dasharray': '2 2' }, svg);
        const cur = A.st[idx].epoch;
        el('line', { x1: x(cur), x2: x(cur), y1: MT - 2, y2: H - MB, stroke: C.ink, 'stroke-width': 1, opacity: 0.35 }, svg);
        const val = r => key === 'boxes' ? r.on + r.off : r[key];
        const ends = [];
        [['st', C.st], ['tr', C.ours]].forEach(([k, col]) => {
          el('path', { d: path(A[k].map(r => [x(r.epoch), y(val(r))])), fill: 'none', stroke: col, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, svg);
          const v = val(A[k][idx]);
          el('circle', { cx: x(cur), cy: y(v), r: 4, fill: col, stroke: C.bg, 'stroke-width': 2 }, svg);
          ends.push({ v, y: y(v), col });
        });
        ends.sort((a, b) => a.y - b.y);
        if (ends[1].y - ends[0].y < 12) { const m = (ends[0].y + ends[1].y) / 2; ends[0].y = m - 6; ends[1].y = m + 6; }
        const lx = x(cur) + 8 + 34 > W ? x(cur) - 8 : x(cur) + 8, anchor = lx < x(cur) ? 'end' : 'start';
        const same = fmt(ends[0].v) === fmt(ends[1].v);
        if (same) ends[0].y = ends[1].y = (ends[0].y + ends[1].y) / 2;
        ends.slice(same ? 1 : 0).forEach(e => {
          const t = el('text', { x: lx, y: e.y + 3.5, 'text-anchor': anchor, class: 'v-label-strong', 'paint-order': 'stroke', stroke: C.bg, 'stroke-width': 3 }, svg, fmt(e.v));
          if (!same) el('circle', { cx: lx + (anchor === 'end' ? -1 : 1) * (t.getComputedTextLength() + 6), cy: e.y, r: 2.5, fill: e.col }, svg);
        });
      }));
    }
    chart('viz-boxes', 'boxes', 0, 8, f1, E.gt_per_frame, t => t);
    const sg = v => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
    function delta(role, k, col) {      // mAP50 and HOTA as change since epoch 0, on one axis
      const viz = fig.querySelector(`[data-role="${role}"]`), R = A[k], lo = -0.11, hi = 0.09;
      redraws.push(responsive(viz, W => {
        viz.querySelectorAll('svg').forEach(s => s.remove());
        const H = 190, ML = 40, MR = 86, MT = 8, MB = 26;
        const x = e => ML + e / 30 * (W - ML - MR), y = v => H - MB - (v - lo) / (hi - lo) * (H - MB - MT);
        const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Change in mAP50 and HOTA since the source detector, over thirty epochs' }, viz);
        [-0.1, -0.05, 0, 0.05].forEach(t => {
          el('line', { x1: ML, x2: W - MR, y1: y(t), y2: y(t), class: t === 0 ? 'v-axis' : 'v-grid' }, svg);
          el('text', { x: ML - 5, y: y(t) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, t === 0 ? '0' : sg(t));
        });
        [0, 10, 20, 30].forEach(e => el('text', { x: x(e), y: H - 9, 'text-anchor': 'middle', class: 'v-tick' }, svg, e));
        el('text', { x: W - MR + 6, y: H - 9, class: 'v-tick' }, svg, 'epoch');
        const cur = R[idx].epoch;
        el('line', { x1: x(cur), x2: x(cur), y1: MT - 2, y2: H - MB, stroke: C.ink, 'stroke-width': 1, opacity: 0.35 }, svg);
        const ends = [['map', 'mAP', '50', null], ['hota', 'HOTA', '', '5 4']].map(([key, nm, sub, dash]) => {
          const d = r => r[key] - R[0][key];
          const a = { d: path(R.map(r => [x(r.epoch), y(d(r))])), fill: 'none', stroke: col, 'stroke-width': 2.2, 'stroke-linejoin': 'round' };
          if (dash) a['stroke-dasharray'] = dash;
          el('path', a, svg);
          el('circle', { cx: x(cur), cy: y(d(R[idx])), r: 4, fill: col, stroke: C.bg, 'stroke-width': 2 }, svg);
          return { nm, sub, y: y(d(R[R.length - 1])), v: d(R[idx]) };
        });
        ends.sort((a, b) => a.y - b.y);
        if (ends[1].y - ends[0].y < 38) { const m = (ends[0].y + ends[1].y) / 2; ends[0].y = m - 19; ends[1].y = m + 19; }
        ends.forEach(e => {
          const t = el('text', { x: W - MR + 6, y: e.y - 1, class: 'v-label-strong' }, svg, e.nm);
          if (e.sub) el('tspan', { 'baseline-shift': 'sub', 'font-size': '0.75em' }, t, e.sub);
          el('text', { x: W - MR + 6, y: e.y + 16, class: 'v-label' }, svg, sg(e.v));
        });
      }));
    }
    delta('viz-d-st', 'st', C.st);
    delta('viz-d-tr', 'tr', C.ours);
    function set(i) {
      idx = i; range.value = i;
      const ep = A.st[i].epoch; epOut.textContent = ep;
      ['st', 'tr'].forEach(k => {
        const d = F.arms[svgs[k].arm][ep];
        const list = d.boxes.map(b => [b[5] ? 'tp' : 'fp', b[0], b[1], b[2] - b[0], b[3] - b[1]]).concat(d.missed.map(b => ['fn', b[0], b[1], b[2] - b[0], b[3] - b[1]]));
        boxes(svgs[k], list);
        const tp = d.boxes.filter(b => b[5]).length, fp = d.boxes.length - tp;
        counts[k].innerHTML = `<b>${d.boxes.length} boxes</b> on this frame, ${tp} on the ${F.gt.length} fish and ${fp} false`;
      });
      redraws.forEach(r => r());
    }
    range.addEventListener('input', () => { stop(); set(+range.value); });
    let timer = null;
    function stop() { if (timer) { clearInterval(timer); timer = null; play.textContent = 'Play'; } }
    play.addEventListener('click', () => {
      if (timer) return stop();
      if (idx >= A.st.length - 1) set(0);
      play.textContent = 'Pause';
      timer = setInterval(() => { if (idx >= A.st.length - 1) return stop(); set(idx + 1); }, 650);
    });
    set(0);
  })();

  // ------------------------------------------------------------------ figure: reliability diagrams
  (function reliability() {
    const fig = document.getElementById('fig-reliability');
    if (!fig || !D) return;
    const multi = fig.querySelector('[data-role="multi"]'), sub = fig.querySelector('[data-role="sub"]');
    let ds = 'CFC22', det = 'YOLOv5';
    const COL = [C.src, C.st, C.ours, C.ours];
    function build() {
      multi.replaceChildren();
      const R = D.reliability.find(r => r.dataset === ds && r.detector === det);
      sub.textContent = `${ds}, ${det}. Precision against score, for boxes scored 0.1 or higher.`;
      R.panels.forEach((p, k) => {
        const cell = html('div', '', multi), title = html('p', 'small-title', cell);
        title.innerHTML = `<b>${p.name}</b>D-ECE ${p.ece.toFixed(3)}`;
        const viz = html('div', 'viz', cell), tip = tooltip(viz);
        responsive(viz, W => {
          viz.querySelectorAll('svg').forEach(s => s.remove());
          const ML = 24, MR = 4, MT = 4, S = W - ML - MR, BH = 30, GAP = 8, MB = 16, H = MT + S + GAP + BH + MB;
          const x = v => ML + v * S, y = v => MT + (1 - v) * S, total = p.bins.reduce((a, b) => a + b[2], 0);
          const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Reliability diagram of ${p.name} on ${ds} with ${det}, D-ECE ${p.ece.toFixed(3)}` }, viz);
          el('rect', { x: ML, y: MT, width: S, height: S, fill: 'none', stroke: C.grid }, svg);
          [0, 0.5, 1].forEach(t => {
            el('text', { x: x(t), y: H - 3, 'text-anchor': t === 0 ? 'start' : t === 1 ? 'end' : 'middle', class: 'v-tick' }, svg, t);
            if (k % 4 === 0 || W > 0) el('text', { x: ML - 4, y: y(t) + (t === 1 ? 8 : t === 0 ? 0 : 3.5), 'text-anchor': 'end', class: 'v-tick' }, svg, t);
          });
          el('line', { x1: x(0), y1: y(0), x2: x(1), y2: y(1), stroke: C.faint, 'stroke-width': 1.2, 'stroke-dasharray': '3 2' }, svg);
          const pts = p.bins.map(b => [x(b[0]), y(b[1])]);
          const area = path(pts) + ' ' + p.bins.slice().reverse().map(b => `L${x(b[0]).toFixed(1)} ${y(b[0]).toFixed(1)}`).join(' ') + ' Z';
          el('path', { d: area, fill: C.muted, opacity: 0.13 }, svg);
          el('path', { d: path(pts), fill: 'none', stroke: COL[k], 'stroke-width': 2, 'stroke-linejoin': 'round' }, svg);
          const dots = pts.map(q => el('circle', { cx: q[0], cy: q[1], r: 2.6, fill: COL[k], stroke: C.bg, 'stroke-width': 1 }, svg));
          const bw = S / 15 - 2, bmax = Math.max(0.3, ...p.bins.map(b => b[2] / total));
          p.bins.forEach(b => { const h = b[2] / total / bmax * BH, c = Math.floor(Math.min(b[0], 0.9999) * 15); el('rect', { x: x((c + 0.5) / 15) - bw / 2, y: MT + S + GAP + BH - h, width: bw, height: h, fill: '#c9cfd2', rx: 1 }, svg); });
          el('line', { x1: ML, x2: ML + S, y1: MT + S + GAP + BH + 0.5, y2: MT + S + GAP + BH + 0.5, class: 'v-axis' }, svg);
          const hit = el('rect', { x: ML, y: MT, width: S, height: S + GAP + BH, fill: 'transparent' }, svg);
          function move(ev) {
            const box = svg.getBoundingClientRect(), px = (ev.clientX - box.left) * (W / box.width);
            let bi = 0; pts.forEach((q, i) => { if (Math.abs(q[0] - px) < Math.abs(pts[bi][0] - px)) bi = i; });
            dots.forEach((d, i) => d.setAttribute('r', i === bi ? 4.2 : 2.6));
            const b = p.bins[bi];
            tip.show(pts[bi][0], pts[bi][1], `<b>${p.name}</b>` + row('mean score', b[0].toFixed(2)) + row('boxes that are real', Math.round(b[1] * 100) + '%') + row('boxes in the bin', b[2].toLocaleString('en-US')));
          }
          hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
          hit.addEventListener('pointerleave', () => { tip.hide(); dots.forEach(d => d.setAttribute('r', 2.6)); });
        });
      });
    }
    seg(fig.querySelector('[data-role="ds"]'), 'ds', v => { ds = v; build(); });
    seg(fig.querySelector('[data-role="det"]'), 'det', v => { det = v; build(); });
    build();
  })();

  // ------------------------------------------------------------------ figure: boxes per frame above a threshold
  (function density() {
    const fig = document.getElementById('fig-density');
    if (!fig || !D) return;
    const N = D.density, viz = fig.querySelector('[data-role="viz"]'), read = fig.querySelector('[data-role="read"]');
    const range = fig.querySelector('#dn-range'), tauOut = fig.querySelector('[data-role="tau"]');
    const S = [{ key: 'source', name: 'Source detector', col: C.src, a: 'source', b: 'source' },
               { key: 'st', name: 'Self-training', col: C.st, a: 'selftrain', b: 'selftrain_gater' },
               { key: 'tr', name: 'TRACE', col: C.ours, a: 'trace', b: 'trace_gater' }];
    let mix = 0, tau = 0.3, stopAnim = () => {}, apply = () => {};
    const at = (s, f, i) => N.curves[s.a][f][i] * (1 - mix) + N.curves[s.b][f][i] * mix;
    const tiles = S.map(s => { const d = html('div', '', read); d.innerHTML = `<b></b><span class="key" style="--k:${s.col}"></span>${s.name}<small></small>`; return d; });
    const YMAX = 12;
    responsive(viz, W => {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const ML = 34, MR = 10, MT = 24, MB = 36, H = Math.round(Math.min(Math.max(W * 0.46, 230), 430));
      const X0 = 0.04, X1 = 0.92, x = v => ML + (v - X0) / (X1 - X0) * (W - ML - MR), y = v => H - MB - Math.min(v, YMAX * 1.2) / YMAX * (H - MB - MT);
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Boxes per frame at or above each score threshold for the source detector, self-training and TRACE.' }, viz);
      const clip = el('clipPath', { id: 'dn-clip' }, el('defs', {}, svg));
      el('rect', { x: ML, y: MT - 4, width: W - ML - MR, height: H - MB - MT + 4 }, clip);
      [0, 3, 6, 9, 12].forEach(t => { el('line', { x1: ML, x2: W - MR, y1: y(t), y2: y(t), class: 'v-grid' }, svg); el('text', { x: ML - 6, y: y(t) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, t); });
      [0.1, 0.3, 0.5, 0.7, 0.9].forEach(t => el('text', { x: x(t), y: H - MB + 15, 'text-anchor': 'middle', class: 'v-tick' }, svg, t.toFixed(1)));
      el('text', { x: (ML + W - MR) / 2, y: H - 4, 'text-anchor': 'middle', class: 'v-axis-title' }, svg, 'score threshold');
      el('text', { x: 0, y: 10, class: 'v-axis-title' }, svg, 'boxes per frame');
      [[N.tau_l, 'τℓ'], [N.tau_h, 'τh']].forEach(([t, nm]) => {
        el('line', { x1: x(t), x2: x(t), y1: MT + 8, y2: H - MB, stroke: '#aab3b8', 'stroke-width': 1 }, svg);
        const tx = el('text', { x: x(t) + 4, y: MT + 16, class: 'v-label' }, svg, nm[0]); el('tspan', { 'baseline-shift': 'sub', 'font-size': 9 }, tx, nm.slice(1));
      });
      el('line', { x1: ML, x2: W - MR, y1: y(N.gt_per_frame), y2: y(N.gt_per_frame), stroke: C.faint, 'stroke-width': 1.2, 'stroke-dasharray': '3 2' }, svg);
      const g = el('g', { 'clip-path': 'url(#dn-clip)' }, svg);
      const lines = S.map(s => el('path', { fill: 'none', stroke: s.col, 'stroke-width': 2, 'stroke-linejoin': 'round' }, g));
      const cursor = el('line', { y1: MT + 8, y2: H - MB, stroke: C.ink, 'stroke-width': 1, opacity: 0.4 }, svg);
      const dots = S.map(s => el('circle', { r: 4.2, fill: s.col, stroke: C.bg, 'stroke-width': 2 }, svg));
      apply = () => {
        const i = Math.max(0, Math.min(N.taus.length - 1, Math.round((tau - N.taus[0]) / 0.02)));
        S.forEach((s, k) => {
          lines[k].setAttribute('d', path(N.taus.map((t, j) => [x(t), y(at(s, 'n', j))])));
          const n = at(s, 'n', i), r = at(s, 'real', i);
          dots[k].setAttribute('cx', x(N.taus[i])); dots[k].setAttribute('cy', y(Math.min(n, YMAX)));
          tiles[k].querySelector('b').textContent = f1(n);
          tiles[k].querySelector('small').textContent = `${f1(r)} real, ${f1(Math.max(0, n - r))} false`;
        });
        cursor.setAttribute('x1', x(N.taus[i])); cursor.setAttribute('x2', x(N.taus[i]));
        tauOut.textContent = N.taus[i].toFixed(2);
      };
      apply();
      const hit = el('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MB - MT, fill: 'transparent', style: 'cursor:ew-resize' }, svg);
      const drag = ev => { if (ev.type === 'pointermove' && !ev.buttons) return; const box = svg.getBoundingClientRect(), px = (ev.clientX - box.left) * (W / box.width); tau = Math.max(0.06, Math.min(0.9, X0 + (px - ML) / (W - ML - MR) * (X1 - X0))); range.value = tau; apply(); };
      hit.addEventListener('pointerdown', drag); hit.addEventListener('pointermove', drag);
    });
    range.addEventListener('input', () => { tau = +range.value; apply(); });
    seg(fig.querySelector('[data-role="mode"]'), 'mode', m => {
      stopAnim();
      const from = mix, to = m === 'gater' ? 1 : 0;
      stopAnim = animate(700, p => { mix = from + (to - from) * p; apply(); });
    });
  })();

  // ------------------------------------------------------------------ shared: bars that start at a reference value
  // rows: [{ name, v, ref, note }]; a bar runs from ref to v and is coloured by whether the change is an improvement
  function deltaPanel(svg, x0, y0, pw, RH, rows, higherBetter, half, opts) {
    const cx = x0 + pw * (opts.centre || 0.5), span = Math.min(cx - x0, x0 + pw - cx) - (opts.room || 0), k = span / half;
    el('line', { x1: cx, x2: cx, y1: y0 - 4, y2: y0 + rows.length * RH + 2, stroke: C.muted, 'stroke-width': 1.6 }, svg);
    rows.forEach((r, i) => {
      if (!r) { el('text', { x: cx + 8, y: y0 + i * RH + RH / 2 + 4, class: 'v-label', fill: C.muted }, svg, opts.none || ''); return; }
      const cy = y0 + i * RH + RH / 2, d = r.v - r.ref, good = higherBetter ? d > 0 : d < 0, flat = Math.abs(d) < 0.0005;
      const w = Math.max(Math.abs(d) * k, flat ? 0 : 1.5), x = d >= 0 ? cx : cx - w, col = flat ? C.faint : good ? C.good : C.false;
      if (r.dot) el('circle', { cx, cy, r: 6, fill: C.muted, stroke: C.bg, 'stroke-width': 2 }, svg);
      else el('rect', { x, y: cy - RH * 0.28, width: w, height: RH * 0.56, fill: col, rx: 2 }, svg);
      const right = d >= 0, lx = right ? cx + w + (r.dot ? 12 : 6) : cx - w - 6;
      const t = el('text', { x: lx, y: cy + 4, 'text-anchor': right ? 'start' : 'end', class: 'v-label-strong' }, svg, r.label);
      if (r.note) el('tspan', { class: 'v-label', 'font-weight': 400, fill: C.muted }, t, '  ' + r.note);
    });
  }
  const signed3 = v => (v > 0.0005 ? '+' : v < -0.0005 ? '−' : '±') + Math.abs(v).toFixed(3);

  // ------------------------------------------------------------------ figure: the component ablation
  (function ablation() {
    const fig = document.getElementById('fig-ablation');
    if (!fig || !D) return;
    const viz = fig.querySelector('[data-role="viz"]'), sub = fig.querySelector('[data-role="sub"]'), table = fig.querySelector('[data-role="table"]');
    let ds = 'CFC22', det = 'Def-DETR', mode = 'gater', redraw = () => {};
    const PANELS = [{ t: 'Detection', m: 'mAP', s: '50', hb: true, raw: 'map_raw', gater: 'map_gater', srcG: 'map_gater' },
                    { t: 'Calibration', m: 'D-ECE', s: '', hb: false, raw: 'ece_raw', gater: 'ece_remap', srcG: 'ece_raw' },
                    { t: 'Tracking', m: 'HOTA', s: '', hb: true, raw: 'hota_fixed', gater: 'hota_matched', srcG: 'hota_matched' }];
    function setTable(R) {
      const best = (r, k) => r.best.includes(k) ? ' class="ours"' : '';
      table.innerHTML = `<table class="data"><thead><tr><th>Experiment</th><th>mAP<sub>50</sub> raw</th><th>+ GATER</th><th>D-ECE raw</th><th>remap</th><th>boxes / frame</th><th>HOTA fixed</th><th>matched</th></tr></thead><tbody>` +
        R.rows.map(r => `<tr><td>${r.name}</td>` + ['map_raw', 'map_gater', 'ece_raw', 'ece_remap'].map(k => `<td${best(r, k)}>${f3(r[k])}</td>`).join('') + `<td>${f1(r.boxes)}</td>` + ['hota_fixed', 'hota_matched'].map(k => `<td${best(r, k)}>${f3(r[k])}</td>`).join('') + '</tr>').join('') + '</tbody></table>';
    }
    redraw = responsive(viz, W => {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const R = D.results.find(r => r.dataset === ds && r.detector === det), src = R.rows[0], rows = R.rows;
      sub.textContent = `${ds}, ${det}. ${mode === 'gater' ? 'Every detector, the source included, is read after GATER.' : 'Scores as adapted, read at the frozen tracker thresholds.'}`;
      setTable(R);
      // one full-width panel per reading, stacked; the first row of each is the source detector before adaptation
      const narrow = W < 620, LAB = narrow ? 0 : 170, MT = 58, RH = narrow ? 46 : 44, PH = MT + rows.length * RH + 16, GAP = 14, H = PANELS.length * PH + (PANELS.length - 1) * GAP;
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `mAP50, D-ECE and HOTA of the source detector and of each experiment on ${ds} with ${det}.` }, viz);
      PANELS.forEach((P, k) => {
        const top = k * (PH + GAP), y0 = top + MT, key = P[mode], ref = src[mode === 'gater' ? P.srcG : P.raw];
        el('rect', { x: 0, y: top, width: W, height: PH, fill: '#f7f8f8', rx: 4 }, svg);
        el('text', { x: 14, y: top + 25, class: 'v-label-strong', 'font-size': 15 }, svg, P.t);
        const m = el('text', { x: 14, y: top + 43, class: 'v-label', 'font-size': 12.5 }, svg, P.m);
        if (P.s) el('tspan', { 'baseline-shift': 'sub', 'font-size': '0.75em' }, m, P.s);
        el('tspan', {}, m, `, ${P.hb ? 'higher' : 'lower'} is better`);
        const data = rows.map((r, i) => i === 0 ? { v: ref, ref, dot: true, label: ref.toFixed(3), note: 'before adaptation' }
                                                : { v: r[key], ref, label: r[key].toFixed(3), note: signed3(r[key] - ref) });
        const half = Math.max(0.02, ...data.map(d => Math.abs(d.v - d.ref)));
        deltaPanel(svg, LAB + 6, y0, W - LAB - 12, RH, data, P.hb, half, { room: narrow ? 96 : 150 });
        rows.forEach((r, i) => {
          const nm = i === 0 ? 'Source detector' : r.name;
          if (narrow) el('text', { x: 12, y: y0 + i * RH + 9, class: 'v-tick' }, svg, nm);
          else el('text', { x: 14, y: y0 + i * RH + RH / 2 + 4, class: /^(TRACE|Trajectory-only)/.test(r.name) ? 'v-label-strong' : 'v-label', 'font-size': 13.5 }, svg, nm);
        });
      });
    });
    seg(fig.querySelector('[data-role="ds"]'), 'ds', v => { ds = v; redraw(); });
    seg(fig.querySelector('[data-role="det"]'), 'det', v => { det = v; redraw(); });
    seg(fig.querySelector('[data-role="mode"]'), 'mode', v => { mode = v; redraw(); });
  })();

  // ------------------------------------------------------------------ figure: other methods on the shared detector
  (function others() {
    const fig = document.getElementById('fig-others');
    if (!fig || !D) return;
    const viz = fig.querySelector('[data-role="viz"]'), sub = fig.querySelector('[data-role="sub"]'), status = fig.querySelector('[data-role="status"]');
    const table = fig.querySelector('[data-role="table"]'), tip = tooltip(viz);
    let ds = 'CFC22', redraw = () => {};
    const count = false;
    const TEXT = {
      'CFC22|0': '<b>TRACE leads detection and tracking.</b> Three of the five other methods track worse than the source.',
      'CFC22|1': '<b>The count loss raises mAP<sub>50</sub> for MIC, TITAN, DDT and AT-SF.</b> MIC and DDT now detect better than TRACE, and TRACE still tracks best. WSCo falls sharply.',
      'Fluo-N2DL-HeLa|0': '<b>Trajectory-only leads detection and tracking.</b> Every other method tracks worse than the source.',
      'AnimalTrack|0': '<b>The other methods lead on both axes.</b> TRACE is the only one of ours above the source on both.',
      'AnimalTrack|1': '<b>The count loss lowers mAP<sub>50</sub> a little for every other method.</b> There is little clutter here for a count to filter.'
    };
    redraw = responsive(viz, W => {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const set = D.others.find(o => o.dataset === ds), use = count && set.has_count;
      sub.innerHTML = `${ds}. mAP<sub>50</sub> against HOTA, one marker per method, all from one Deformable DETR source.`;
      status.innerHTML = TEXT[`${ds}|${use ? 1 : 0}`];
      const ms = set.methods.filter(m => m.name !== 'CGSA').map(m => {
        const c = use && m.kind === 'port' && m.count ? m.count : null;
        return { m, x: (c || m).map_gater, y: (c || m).hota_matched, bx: m.map_gater, by: m.hota_matched, moved: !!c };
      });
      table.innerHTML = `<table class="data"><thead><tr><th>Method</th><th>mAP<sub>50</sub> + GATER</th><th>HOTA matched</th><th>D-ECE raw</th><th>D-ECE + GATER</th></tr></thead><tbody>` +
        ms.map(p => { const v = p.moved ? p.m.count : p.m; return `<tr><td>${p.m.name}${p.moved ? ' + count' : ''}</td><td>${f3(v.map_gater)}</td><td>${f3(v.hota_matched)}</td><td>${f3(v.ece_raw)}</td><td>${f3(v.ece_gater)}</td></tr>`; }).join('') + '</tbody></table>';
      // the axes fit the methods as published; a count-loss run that lands far outside them is drawn as leaving the plot
      const bxs = ms.map(p => p.bx), bys = ms.map(p => p.by), ext = (a, k) => { const lo = Math.min(...a), hi = Math.max(...a), r = (hi - lo) * k; return [lo - r, hi + r]; };
      const [ax0, ax1] = ext(bxs, 0.6), [ay0, ay1] = ext(bys, 0.6);
      ms.forEach(p => { p.off = p.moved && (p.x < ax0 || p.x > ax1 || p.y < ay0 || p.y > ay1); });
      const xs = ms.flatMap(p => p.off ? [p.bx] : [p.x, p.bx]), ys = ms.flatMap(p => p.off ? [p.by] : [p.y, p.by]);
      let xlo = Math.min(...xs), xhi = Math.max(...xs), ylo = Math.min(...ys), yhi = Math.max(...ys);
      const px = (xhi - xlo) * 0.12, py = (yhi - ylo) * 0.14; xlo -= px; xhi += px * 1.6; ylo -= py; yhi += py;
      const ML = 44, MR = 10, MT = 10, MB = 38, H = Math.round(Math.min(Math.max(W * 0.62, 280), 540));
      const x = v => ML + (v - xlo) / (xhi - xlo) * (W - ML - MR), y = v => H - MB - (v - ylo) / (yhi - ylo) * (H - MB - MT);
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Scatter plot of mAP50 against HOTA for every method on ${ds}.` }, viz);
      ticks(xlo, xhi, 5).forEach(t => { el('line', { x1: x(t), x2: x(t), y1: MT, y2: H - MB, class: 'v-grid' }, svg); el('text', { x: x(t), y: H - MB + 15, 'text-anchor': 'middle', class: 'v-tick' }, svg, t.toFixed(2)); });
      ticks(ylo, yhi, 5).forEach(t => { el('line', { x1: ML, x2: W - MR, y1: y(t), y2: y(t), class: 'v-grid' }, svg); el('text', { x: ML - 6, y: y(t) + 3.5, 'text-anchor': 'end', class: 'v-tick' }, svg, t.toFixed(2)); });
      subText({ x: (ML + W - MR) / 2, y: H - 6, 'text-anchor': 'middle', class: 'v-axis-title' }, svg, 'mAP', '50', ' after GATER');
      el('text', { x: 12, y: (MT + H - MB) / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${(MT + H - MB) / 2})`, class: 'v-axis-title' }, svg, 'HOTA after GATER');
      const src = ms.find(p => p.m.kind === 'source');
      el('line', { x1: x(src.x), x2: x(src.x), y1: MT, y2: H - MB, stroke: C.faint, 'stroke-width': 1.2, 'stroke-dasharray': '3 2' }, svg);
      el('line', { x1: ML, x2: W - MR, y1: y(src.y), y2: y(src.y), stroke: C.faint, 'stroke-width': 1.2, 'stroke-dasharray': '3 2' }, svg);
      const clip = el('clipPath', { id: 'oth-clip' }, el('defs', {}, svg));
      el('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MB - MT }, clip);
      ms.filter(p => p.moved).forEach(p => {
        el('line', { x1: x(p.bx), y1: y(p.by), x2: x(p.x), y2: y(p.y), stroke: C.other, 'stroke-width': 1.4, opacity: 0.7, 'clip-path': 'url(#oth-clip)' }, svg);
        if (p.off) {      // where the segment leaves the plot
          let t = 1; const dx = x(p.x) - x(p.bx), dy = y(p.y) - y(p.by);
          if (dx < 0) t = Math.min(t, (ML - x(p.bx)) / dx); if (dx > 0) t = Math.min(t, (W - MR - x(p.bx)) / dx);
          if (dy < 0) t = Math.min(t, (MT - y(p.by)) / dy); if (dy > 0) t = Math.min(t, (H - MB - y(p.by)) / dy);
          p.ex = x(p.bx) + dx * t; p.ey = y(p.by) + dy * t;
        }
        el('circle', { cx: x(p.bx), cy: y(p.by), r: 3.8, fill: C.bg, stroke: C.other, 'stroke-width': 1.6 }, svg);
      });
      ms.forEach(p => { p.px = p.off ? x(p.bx) : x(p.x); p.py = p.off ? y(p.by) : y(p.y); });
      ms.filter(p => !p.off).forEach(p => {
        const cx = p.px, cy = p.py;
        if (p.m.kind === 'source') return el('path', { d: `M${cx - 5} ${cy - 5} L${cx + 5} ${cy + 5} M${cx + 5} ${cy - 5} L${cx - 5} ${cy + 5}`, stroke: C.ink, 'stroke-width': 2.2, 'stroke-linecap': 'round' }, svg);
        if (p.m.kind === 'ours') return el('rect', { x: cx - 5, y: cy - 5, width: 10, height: 10, fill: C.ours, stroke: C.bg, 'stroke-width': 1.5 }, svg);
        return el('circle', { cx, cy, r: 5.2, fill: C.other, stroke: C.bg, 'stroke-width': 1.5 }, svg);
      });
      // direct labels, placed greedily where they do not cover a marker or another label
      const taken = ms.map(p => [p.px - 7, p.py - 7, 14, 14]).concat(ms.filter(p => p.moved).map(p => [x(p.bx) - 5, y(p.by) - 5, 10, 10]));
      const hits = (a, b) => a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3];
      ms.forEach(p => {
        const t = el('text', { class: p.m.kind === 'port' ? 'v-label' : 'v-label-strong', 'paint-order': 'stroke', stroke: C.bg, 'stroke-width': 3 }, svg, p.off ? `${p.m.name}, to ${f2(p.x)} and ${f2(p.y)}` : p.m.name), w = t.getComputedTextLength(), cx = p.px, cy = p.py;
        const cand = [[cx + 9, cy - 6], [cx - 9 - w, cy - 6], [cx - w / 2, cy - 20], [cx - w / 2, cy + 9], [cx + 9, cy - 18], [cx + 9, cy + 6], [cx - 9 - w, cy - 18], [cx - 9 - w, cy + 6]].map(c => [c[0], c[1], w, 13]);
        const ok = cand.find(c => c[0] > ML && c[0] + w < W - MR && c[1] > MT - 4 && c[1] + 13 < H - MB && !taken.some(b => hits(c, b))) || cand[0];
        t.setAttribute('x', ok[0]); t.setAttribute('y', ok[1] + 10.5); taken.push(ok);
      });
      const hit = el('rect', { x: ML, y: MT, width: W - ML - MR, height: H - MB - MT, fill: 'transparent' }, svg);
      const ring = el('circle', { r: 9, fill: 'none', stroke: C.ink, 'stroke-width': 1.2, opacity: 0, 'pointer-events': 'none' }, svg);
      function move(ev) {
        const box = svg.getBoundingClientRect(), k = W / box.width, mx = (ev.clientX - box.left) * k, my = (ev.clientY - box.top) * k;
        let best = null, bd = 26 * 26;
        ms.forEach(p => { const d = (p.px - mx) ** 2 + (p.py - my) ** 2; if (d < bd) { bd = d; best = p; } });
        if (!best) { tip.hide(); ring.setAttribute('opacity', 0); return; }
        const v = best.moved ? best.m.count : best.m;
        ring.setAttribute('cx', best.px); ring.setAttribute('cy', best.py); ring.setAttribute('opacity', 0.6);
        tip.show(best.px, best.py, `<b>${best.m.name}${best.moved ? ' + count loss' : ''}</b>` + row('mAP<sub>50</sub> after GATER', f3(v.map_gater)) + row('HOTA after GATER', f3(v.hota_matched)) + row('HOTA at the frozen gates', f3(v.hota_fixed)) + row('D-ECE raw → GATER', `${f3(v.ece_raw)} → ${f3(v.ece_gater)}`) +
          (best.moved ? row('mAP<sub>50</sub> without the count', f3(best.m.map_gater)) : ''));
      }
      hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => { tip.hide(); ring.setAttribute('opacity', 0); });
    });
    seg(fig.querySelector('[data-role="ds"]'), 'ds', v => { ds = v; redraw(); });
  })();

  // ------------------------------------------------------------------ figure: the count loss added to other methods
  (function countFig() {
    const fig = document.getElementById('fig-count');
    if (!fig || !D) return;
    const viz = fig.querySelector('[data-role="viz"]'), sub = fig.querySelector('[data-role="sub"]');
    let key = 'map_gater', redraw = () => {};
    // count_note marks a panel whose count is not an annotation (Fluo-N2DL-HeLa: the source's own trajectory count)
    const sets = D.others.filter(o => o.has_count).map(o => ({ name: o.dataset, note: o.count_note || '', ms: o.methods.filter(m => m.kind === 'port' && m.count && m.name !== 'CGSA') }));
    const order = sets[0].ms.map(m => m.name);      // one row order for every panel, so the row labels on the left hold for all
    sets.forEach(S => { S.rows = order.map(n => S.ms.find(m => m.name === n) || null); });
    redraw = responsive(viz, W => {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      sub.innerHTML = key === 'map_gater' ? 'Change in mAP<sub>50</sub> when the count loss is added.' : 'Change in HOTA when the count loss is added.';
      const narrow = W < 620, ML = narrow ? 0 : 70, GAP = 18, MT = 46, RH = 40, per = narrow ? 1 : 2, n = order.length;
      const pw = (W - ML - (per - 1) * GAP) / per, PH = MT + n * RH + 14, H = PH * Math.ceil(sets.length / per);
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Change in each method when the count loss is added, on ${sets.map(s => s.name).join(', ')}.` }, viz);
      const half = Math.max(...sets.flatMap(s => s.ms.map(m => Math.abs(m.count[key] - m[key]))));
      sets.forEach((S, k) => {
        const col = k % per, row = Math.floor(k / per), x0 = narrow ? 0 : ML + col * (pw + GAP), y0 = row * PH + MT;
        el('rect', { x: x0, y: y0 - MT + 4, width: pw, height: PH - 8, fill: '#f7f8f8', rx: 4 }, svg);
        const t = el('text', { x: x0 + 10, y: y0 - MT + 25, class: 'v-label-strong', 'font-size': 14 }, svg, S.name);
        if (S.note) el('tspan', { class: 'v-label', 'font-weight': 400, 'font-size': 12, fill: C.muted }, t, '  ' + S.note);
        const data = S.rows.map(m => m && ({ v: m.count[key], ref: m[key], label: signed3(m.count[key] - m[key]), note: `${m[key].toFixed(3)} → ${m.count[key].toFixed(3)}` }));
        deltaPanel(svg, x0 + 6, y0, pw - 12, RH, data, true, half, { room: 150, centre: 0.5, none: 'no reading without the count' });
        order.forEach((name, i) => {
          if (narrow) el('text', { x: x0 + 10, y: y0 + i * RH + 9, class: 'v-tick' }, svg, name);
          else if (col === 0) el('text', { x: 2, y: y0 + i * RH + RH / 2 + 4, class: 'v-label', 'font-size': 13 }, svg, name);
        });
      });
    });
    seg(fig.querySelector('[data-role="mode"]'), 'mode', v => { key = v; redraw(); });
  })();

  // ------------------------------------------------------------------ figure: calibrators
  (function calibrators() {
    const fig = document.getElementById('fig-calibrators');
    if (!fig || !D || !D.calibrators) return;
    const viz = fig.querySelector('[data-role="viz"]'), sub = fig.querySelector('[data-role="sub"]'), expSeg = fig.querySelector('[data-role="exp"]');
    const EXPS = ['Mean of the adapted experiments', 'Self-training', 'Trajectory-only', 'TRACE-U', 'TRACE'];
    const SHORT = { 'Mean of the adapted experiments': 'all adapted, mean' };
    const ROWS = [{ g: null, k: 'raw', n: 'No calibration' },
                  { g: 'Needs no labels', k: 'ours', n: 'GATER remap (ours)', ours: true }, { g: 'Needs no labels', k: 'qmap', n: 'Quantile map to the source' }, { g: 'Needs no labels', k: 'ts_rho', n: 'Matched-density temperature' },
                  { g: 'Fit on target labels (a ceiling)', k: 'ts', n: 'Temperature scaling' }, { g: 'Fit on target labels (a ceiling)', k: 'platt', n: 'Platt scaling' }, { g: 'Fit on target labels (a ceiling)', k: 'isotonic', n: 'Isotonic regression' }];
    let ds = 'CFC22', exp = EXPS[0], redraw = () => {};
    function buttons() {
      const set = D.calibrators.find(c => c.dataset === ds), have = EXPS.filter(e => set.rows.some(r => r.name === e));
      if (!have.includes(exp)) exp = have[0];
      expSeg.replaceChildren();
      have.forEach(e => { const b = html('button', 'btn' + (e === exp ? ' is-active' : ''), expSeg, SHORT[e] || e); b.type = 'button'; b.dataset.exp = e; });
    }
    redraw = responsive(viz, W => {
      viz.querySelectorAll('svg').forEach(s => s.remove());
      const set = D.calibrators.find(c => c.dataset === ds), r = set.rows.find(x => x.name === exp);
      sub.textContent = `${ds}. ${exp === EXPS[0] ? 'Mean over every adapted detector on this dataset, ours and the other methods.' : 'The detector adapted by ' + exp + '.'}`;
      const narrow = W < 560, ML = narrow ? 150 : 230, MR = 54, RH = 34, GH = 26, max = Math.max(0.2, ...ROWS.map(q => r[q.k])) * 1.04;
      let y = 6; const pos = []; let g = '';
      ROWS.forEach(q => { if (q.g !== g) { g = q.g; y += g ? GH : 0; pos.push({ head: g, y }); } pos.push({ q, y }); y += RH; });
      const H = y + 8, x = v => ML + v / max * (W - ML - MR);
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `D-ECE of ${exp} on ${ds} under each calibrator.` }, viz);
      el('line', { x1: ML, x2: ML, y1: 4, y2: H - 6, class: 'v-axis' }, svg);
      pos.forEach(p => {
        if (p.head !== undefined) { if (p.head) el('text', { x: 0, y: p.y - 7, class: 'v-tick', 'font-size': 11 }, svg, p.head.toUpperCase()); return; }
        const v = r[p.q.k], cy = p.y + RH / 2, col = p.q.ours ? C.ours : p.q.k === 'raw' ? C.st : '#aab3b8';
        el('text', { x: narrow ? 0 : 12, y: cy + 4, class: p.q.ours ? 'v-label-strong' : 'v-label', 'font-size': narrow ? 11.5 : 13 }, svg, p.q.n);
        el('rect', { x: ML, y: cy - 9, width: Math.max(x(v) - ML, 1.5), height: 18, fill: col, rx: 2 }, svg);
        el('text', { x: x(v) + 7, y: cy + 4, class: 'v-label-strong' }, svg, v.toFixed(3));
      });
    });
    seg(fig.querySelector('[data-role="ds"]'), 'ds', v => { ds = v; buttons(); redraw(); });
    seg(expSeg, 'exp', v => { exp = v; redraw(); });
    buttons();
  })();

  // ------------------------------------------------------------------ the method diagram, one component at a time
  (function method() {
    const host = document.getElementById('fig-method');
    if (!host) return;
    const fig = host.closest('figure'), stage = host.querySelector('[data-role="stage"]'), cap = fig.querySelector('[data-role="cap"]');
    const stepsEl = fig.querySelector('[data-role="steps"]'), play = fig.querySelector('[data-role="play"]');
    // each step uncovers rectangles of the diagram, as fractions [x0, y0, x1, y1] of its width and height
    const STEPS = [
      { r: [[0, 0, 0.155, 1]], t: '<b>Start with unlabeled target video.</b> No boxes from either domain.' },
      { r: [[0.155, 0, 0.385, 0.44]], t: '<b>The frozen source detector proposes candidates.</b> It runs once on every target frame.' },
      { r: [[0.385, 0, 0.652, 0.345], [0.652, 0.25, 0.668, 0.345]], t: '<b>A tracker links the candidates into trajectories.</b> Long ones are likely objects. Short or unstable ones are likely noise.' },
      { r: [[0.155, 0.44, 0.385, 0.575], [0.385, 0.345, 0.652, 0.575]], t: '<b>Each window of video gets a count.</b> TRACE reads an annotated count. TRACE-U counts the trajectories and needs no annotation.' },
      { r: [[0.652, 0, 1, 0.25], [0.668, 0.25, 1, 0.345], [0.652, 0.345, 1, 0.575]], t: '<b>The count caps the labels.</b> The most confident long trajectories become positives. Short and surplus ones become weak negatives. The labels are then frozen.' },
      { r: [[0.155, 0.575, 0.46, 1]], t: '<b>The detector adapts on the target video.</b> Every epoch it predicts boxes on the same frames.' },
      { r: [[0.46, 0.575, 1, 1]], t: '<b>Two losses train it.</b> The track loss matches the positives and pushes down the negatives. The count loss holds the summed confidence to the count.' }];
    const covers = STEPS.map(st => st.r.map(([x0, y0, x1, y1]) => { const c = html('div', 'cover', stage); c.style.cssText = `left:${x0 * 100}%;top:${y0 * 100}%;width:${(x1 - x0) * 100 + 0.1}%;height:${(y1 - y0) * 100 + 0.1}%`; return c; }));
    const btns = STEPS.map((_, i) => { const b = html('button', 'btn', stepsEl, i + 1); b.type = 'button'; b.setAttribute('aria-label', `Step ${i + 1}`); b.addEventListener('click', () => { stop(); show(i); }); return b; });
    let cur = 0, timer = null, visible = false, wanted = !reduceMotion;
    function show(i) {
      cur = i;
      covers.forEach((cs, k) => cs.forEach(c => c.classList.toggle('is-shown', k <= i)));
      btns.forEach((b, k) => b.classList.toggle('is-active', k === i));
      cap.innerHTML = `${i + 1} of ${STEPS.length}. ${STEPS[i].t}`;
    }
    function stop() { wanted = false; clearInterval(timer); timer = null; play.textContent = 'Play'; }
    function run() { if (timer || !wanted || !visible) return; play.textContent = 'Pause'; timer = setInterval(() => show((cur + 1) % STEPS.length), 3200); }
    play.addEventListener('click', () => { if (timer) return stop(); wanted = true; visible = true; run(); });
    new IntersectionObserver(es => es.forEach(e => { visible = e.isIntersecting; if (visible) run(); else { clearInterval(timer); timer = null; } }), { threshold: 0.4 }).observe(host);
    if (reduceMotion) { show(STEPS.length - 1); play.textContent = 'Play'; } else show(0);
  })();

  // ------------------------------------------------------------------ citation
  (function copy() {
    const btn = document.getElementById('copy-bib'), pre = document.getElementById('bibtex');
    if (!btn || !pre) return;
    btn.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(pre.textContent); } catch (e) { const r = document.createRange(); r.selectNodeContents(pre); const s = getSelection(); s.removeAllRanges(); s.addRange(r); return; }
      btn.textContent = 'Copied'; btn.classList.add('is-copied');
      setTimeout(() => { btn.textContent = 'Copy'; btn.classList.remove('is-copied'); }, 1600);
    });
  })();
})();

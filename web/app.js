// Incident Review for the robot-guard black box.
// Vanilla ES module: no build, no CDN, works offline.
// Security rule: log text is untrusted. It only ever reaches the page through
// text nodes (h()/s() below). There is no HTML-string sink anywhere in this file.

const SVGNS = 'http://www.w3.org/2000/svg';
const JOINT_SHORT = ['pan', 'lift', 'elbow', 'wrist flex', 'roll'];
const ARM_CHAIN = ['base', 'shoulder', 'upper_arm', 'lower_arm', 'wrist', 'gripper'];
const SRC_ORDER = ['operator', 'llm', 'mcp', 'script', 'guard', 'robot', 'monitor', 'witness', 'recorder'];
const SRC_LABEL = { llm: 'claude' };
const TYPE_LABEL = {
  ALLOWED_THEN_VIOLATED: 'Allowed, then violated', VIOLATION: 'Violation', ESTOP: 'E-stop',
  RUN_TRUNCATED: 'Run truncated', BLOCK: 'Blocked', SHADOW_BLOCK: 'Shadow block',
  NEAR_MISS: 'Near miss', ERROR: 'Error', GRASP_FAIL: 'Grasp failed', MODIFY: 'Speed clamped',
};
const RATE_HZ = 20;

// ---------- DOM helpers (text only) ----------

function setAttrs(el, attrs) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k === 'style') Object.assign(el.style, v); // CSSOM is allowed by the CSP
    else el.setAttribute(k, v === true ? '' : String(v));
  }
}
function appendKids(el, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : String(kid));
  }
}
function h(tag, attrs, ...kids) { const el = document.createElement(tag); setAttrs(el, attrs); appendKids(el, kids); return el; }
function s(tag, attrs, ...kids) { const el = document.createElementNS(SVGNS, tag); setAttrs(el, attrs); appendKids(el, kids); return el; }
function clear(el) { while (el.firstChild) el.firstChild.remove(); return el; }

// ---------- formatting ----------

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const minus = (t) => t.replace(/^-/, '−');
const num = (v, d = 3) => (isNum(v) ? minus(v.toFixed(d)) : String(v ?? '–'));
// Human part names for MuJoCo geom labels (robot_guard/parts.py PART_NAMES, same order).
const PART_NAMES = [['moving_jaw', 'moving jaw'], ['fixed_jaw', 'fixed jaw'], ['gripper', 'gripper'], ['camera', 'wrist camera'],
  ['wrist', 'wrist'], ['lower_arm', 'forearm'], ['upper_arm', 'upper arm'], ['shoulder', 'shoulder'], ['base', 'base'], ['cube', 'carried cube']];
const partName = (label) => { const t = String(label ?? ''); const hit = PART_NAMES.find(([p]) => t.startsWith(p)); return hit ? hit[1] : t; };
const cm = (m, d = 1) => (isNum(m) ? `${minus((m * 100).toFixed(d))} cm` : String(m ?? '–'));
const sec = (t) => (isNum(t) ? `${t.toFixed(2)} s` : '–');
const vec = (v, d = 3) => (Array.isArray(v) ? `(${v.map((x) => num(x, d)).join(', ')})` : '–');
const shortHash = (x, n = 4) => (x ? `${String(x).slice(0, n)}…` : '–');
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

function fmtCmd(cmd) {
  if (!cmd || typeof cmd !== 'object') return String(cmd ?? '–');
  if (cmd.op === 'move_to') {
    const t = Array.isArray(cmd.target) ? cmd.target : [];
    return `move_to(${[0, 1, 2].map((i) => num(t[i])).join(', ')}, speed=${num(cmd.speed, 2)})`;
  }
  return `${cmd.op ?? '?'}()`;
}
function fmtCall(tool, args) {
  const a = args && typeof args === 'object' ? args : {};
  if (tool === 'move_to' && 'x' in a) return `move_to(${num(a.x)}, ${num(a.y)}, ${num(a.z)}${'speed' in a ? `, speed=${num(a.speed, 2)}` : ''})`;
  if (tool === 'note') return 'note(…)';
  const parts = Object.entries(a).map(([k, v]) => `${k}=${typeof v === 'number' ? num(v) : JSON.stringify(v)}`);
  return `${tool}(${parts.join(', ')})`;
}
function fmtWall(t) {
  if (typeof t !== 'string' || !t) return '–';   // t_wall is an ISO string; anything else is not a time
  const d = new Date(t);
  if (Number.isNaN(d.getTime())) return String(t);
  const f = new Intl.DateTimeFormat('en-GB', { timeZone: 'Europe/Copenhagen', day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit', timeZoneName: 'short' });
  return f.format(d);
}
// Rule id -> rule type for every policy seen; speed-band clearances are not distances to a zone.
const RULE_TYPE = new Map();
function minClearance(dec) {
  const entries = Object.entries(dec?.clearance || {}).filter(([k, v]) => isNum(v) && RULE_TYPE.get(k) !== 'max_speed');
  if (!entries.length) return null;
  return entries.reduce((a, b) => (b[1] < a[1] ? b : a));
}
function sortKeys(o) {
  if (Array.isArray(o)) return o.map(sortKeys);
  if (o && typeof o === 'object') return Object.fromEntries(Object.keys(o).sort().map((k) => [k, sortKeys(o[k])]));
  return o;
}
const canon = (o) => JSON.stringify(sortKeys(o));

// ---------- API ----------

const cache = new Map();
async function api(path, { fresh = false } = {}) {
  if (!fresh && cache.has(path)) return cache.get(path);
  const p = fetch(path, { headers: { Accept: 'application/json' } }).then(async (r) => {
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
    return body;
  });
  cache.set(path, p);
  p.catch(() => cache.delete(path));
  return p;
}
async function postNarrate(runId, incId) {
  const { token } = await api('/api/token', { fresh: true });
  const r = await fetch(`/api/runs/${encodeURIComponent(runId)}/narrate/${encodeURIComponent(incId)}`, {
    method: 'POST', headers: { 'X-RG-Token': token, 'Content-Type': 'application/json' }, body: '{}',
  });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
  cache.delete(narrationPath(runId, incId));   // the server cache may have changed
  return body;
}
const narrationPath = (runId, incId) => `/api/runs/${encodeURIComponent(runId)}/narration/${encodeURIComponent(incId)}`;

// ---------- run model ----------

async function loadRun(id) {
  const base = `/api/runs/${encodeURIComponent(id)}`;
  const [info, events, state, inc, verify, scene] = await Promise.all([
    api(base), api(`${base}/events`), api(`${base}/state`), api(`${base}/incidents`), api(`${base}/verify`), api('/api/scene'),
  ]);
  return buildModel(id, info, cleanEvents(events), cleanState(state), inc, verify, scene);
}

// Log lines are untrusted and a tampered or truncated run may be malformed: keep the
// page rendering (so the broken chain can be shown) instead of throwing on a bad field.
const isObj = (o) => o !== null && typeof o === 'object' && !Array.isArray(o);
const isVec3 = (v) => Array.isArray(v) && v.length >= 3 && v.slice(0, 3).every(isNum);
function cleanEvents(events) {
  return (Array.isArray(events) ? events : []).filter(isObj).map((e) => ({
    ...e, id: String(e.id ?? ''), kind: String(e.kind ?? ''), src: String(e.src ?? ''), data: isObj(e.data) ? e.data : {},
  }));
}
function cleanState(state) {
  return (Array.isArray(state) ? state : []).filter((r) => isObj(r) && Number.isInteger(r.tick) && r.tick >= 0 && isVec3(r.ee))
    .map((r) => ({ ...r, links: isObj(r.links) ? Object.fromEntries(Object.entries(r.links).filter(([, v]) => isVec3(v))) : {} }));
}

function buildModel(id, info, events, state, inc, verify, scene) {
  const byId = new Map(events.map((e) => [e.id, e]));
  const order = new Map(events.map((e, i) => [e.id, i]));
  const requests = new Map();
  for (const e of events) {
    if (e.kind === 'cmd.request') requests.set(e.id, { ev: e, enforced: null, shadows: [], exec: null });
  }
  for (const e of events) {
    const r = requests.get(e.data?.request);
    if (!r) continue;
    if (e.kind === 'guard.decision') (e.data.enforced ? (r.enforced = e) : r.shadows.push(e));
    if (e.kind === 'cmd.exec') r.exec = e;
  }
  const MAX_TICKS = 72000;   // one hour at 20 Hz: a corrupt tick must not allocate gigabytes
  let lastTick = 0;
  for (const r of state) lastTick = Math.max(lastTick, r.tick);
  for (const e of events) if (Number.isInteger(e.tick) && e.tick >= 0) lastTick = Math.max(lastTick, e.tick);
  const n = Math.min(lastTick, MAX_TICKS - 1) + 1;
  const rows = new Array(n).fill(null);
  for (const r of state) if (isNum(r.tick) && r.tick < n) rows[r.tick] = r;
  for (let i = 1; i < n; i++) if (!rows[i]) rows[i] = rows[i - 1];
  for (let i = n - 2; i >= 0; i--) if (!rows[i]) rows[i] = rows[i + 1];

  const spans = [];
  const blocks = [];
  const shadowBlocks = [];
  for (const r of requests.values()) {
    const verdict = r.enforced?.data?.verdict ?? 'none';
    if (r.exec) spans.push({ t0: r.exec.data.tick_start, t1: r.exec.data.tick_end, verdict, req: r });
    if (verdict === 'block') blocks.push(r);
    else if (r.shadows.some((d) => d.data.verdict === 'block')) shadowBlocks.push(r);
  }
  const violations = [];
  const open = new Map();
  for (const e of events) {
    if (e.kind !== 'witness.violation' && e.kind !== 'witness.clear') continue;
    const key = `${e.data.impl}|${e.data.region}|${e.data.part}`;
    if (e.kind === 'witness.violation') {
      const v = { ev: e, t0: e.tick, t1: null, clear: null };
      violations.push(v);
      open.set(key, v);
    } else if (open.has(key)) {
      Object.assign(open.get(key), { t1: e.tick, clear: e });
      open.delete(key);
    }
  }
  for (const v of violations) if (v.t1 === null) v.t1 = n - 1;
  const estops = events.filter((e) => e.kind === 'monitor.estop');
  const incidents = (inc?.incidents || []).filter((i) => i && typeof i === 'object');
  const policyRules = info.policy?.rules || [];
  for (const r of policyRules) if (r && r.id) RULE_TYPE.set(r.id, r.type);
  return { id, info, events, byId, order, requests, rows, n, spans, blocks, shadowBlocks, violations, estops,
    incidents, incAvailable: inc?.available !== false, incReason: inc?.reason, verify, scene, policyRules };
}

function spanAt(m, tick) { return m.spans.find((sp) => sp.t0 <= tick && tick <= sp.t1) || null; }
function activeViolation(m, tick) { return m.violations.find((v) => v.t0 <= tick && tick <= v.t1) || null; }
function boxDist(p, box, dims = 3) {
  let out = 0; let inside = Infinity;
  for (let i = 0; i < dims; i++) {
    const d = Math.max(box.lo[i] - p[i], 0, p[i] - box.hi[i]);
    out += d * d;
    inside = Math.min(inside, p[i] - box.lo[i], box.hi[i] - p[i]);
  }
  return out > 0 ? Math.sqrt(out) : -inside;
}
const verdictClass = (v) => ({ allow: 'allow', modify: 'modify', block: 'block' }[v] || 'none');

// ---------- scrubber ----------

class Scrub {
  constructor(lo, hi, tick) { this.lo = lo; this.hi = hi; this.tick = clamp(tick, lo, hi); this.subs = []; this.timer = null; this.togglePlay = null; }
  on(fn) { this.subs.push(fn); fn(this.tick); }
  set(t) {
    const v = clamp(Math.round(t), this.lo, this.hi);
    if (v === this.tick) return;
    this.tick = v;
    for (const fn of this.subs) fn(v);
  }
  step(d) { this.set(this.tick + d); }
  refresh() { for (const fn of this.subs) fn(this.tick); }
  play(speed, onState) {
    if (this.timer) { clearInterval(this.timer); this.timer = null; onState(false); return; }
    if (this.tick >= this.hi) this.set(this.lo);
    this.timer = setInterval(() => {
      if (this.tick >= this.hi) { clearInterval(this.timer); this.timer = null; onState(false); return; }
      this.step(1);
    }, 1000 / (RATE_HZ * speed));
    onState(true);
  }
  stop() { if (this.timer) clearInterval(this.timer); this.timer = null; }
}

// ---------- shared chips ----------

function verdictPill(verdict, extra = '') {
  return h('span', { class: `pill v-${verdictClass(verdict)}` }, (verdict || 'none').toUpperCase(), extra ? ` ${extra}` : '');
}
function idChip(id, onSeek) {
  return h('button', { class: 'idchip', type: 'button', title: `Seek to ${id}`, onclick: (ev) => { ev.stopPropagation(); onSeek(id); } }, id);
}
function srcChip(src) { return h('span', { class: `src src-${src}` }, SRC_LABEL[src] || src); }
function sevDot(sev) { return h('span', { class: `sev sev-${sev}`, title: `severity ${sev}` }); }

// ---------- 2D scene ----------

const VIEWS = {
  top: { title: 'Top view · x–y', ax: [1, 0], dom: { u: [-0.43, 0.25], v: [-0.07, 0.45] }, flipU: true,
    uLabel: '−y (to the right)', vLabel: '+x (forward)' },
  side: { title: 'Side view · x–z', ax: [0, 2], dom: { u: [-0.07, 0.45], v: [-0.03, 0.33] }, flipU: false,
    uLabel: '+x (forward)', vLabel: '+z' },
};

function sceneView(m, kind, { width = 460, compact = false } = {}) {
  const V = VIEWS[kind];
  const labels = kind === 'top';   // callouts and target labels only in the top view, to keep the side view clean
  const [iu, iv] = V.ax;
  const spanU = V.dom.u[1] - V.dom.u[0];
  const spanV = V.dom.v[1] - V.dom.v[0];
  const scale = width / spanU;
  const height = Math.round(spanV * scale);
  const X = (p) => (V.flipU ? (V.dom.u[1] - p[iu]) : (p[iu] - V.dom.u[0])) * scale;
  const Y = (p) => (V.dom.v[1] - p[iv]) * scale;
  const pt = (p) => `${X(p).toFixed(1)},${Y(p).toFixed(1)}`;
  const rectOf = (lo, hi, pad = 0) => {
    const a = [lo[0] - pad, lo[1] - pad, lo[2] - pad];
    const b = [hi[0] + pad, hi[1] + pad, hi[2] + pad];
    const xs = [X(a), X(b)]; const ys = [Y(a), Y(b)];
    return { x: Math.min(...xs), y: Math.min(...ys), width: Math.abs(xs[1] - xs[0]), height: Math.abs(ys[1] - ys[0]) };
  };

  const svg = s('svg', { class: `scene scene-${kind}`, viewBox: `0 0 ${width} ${height}`, width, height, role: 'img',
    'aria-label': `${V.title} of the arm and zones` });
  const defs = s('defs', {},
    s('pattern', { id: `hatch-${kind}`, width: 7, height: 7, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
      s('line', { x1: 0, y1: 0, x2: 0, y2: 7, class: 'hatch' })));
  svg.append(defs);

  // grid every 10 cm
  const grid = s('g', { class: 'grid' });
  for (let u = Math.ceil(V.dom.u[0] * 10) / 10; u <= V.dom.u[1]; u += 0.1) {
    const p = [0, 0, 0]; p[iu] = u;
    grid.append(s('line', { x1: X(p), x2: X(p), y1: 0, y2: height, class: Math.abs(u) < 1e-9 ? 'axis0' : '' }));
  }
  for (let v = Math.ceil(V.dom.v[0] * 10) / 10; v <= V.dom.v[1]; v += 0.1) {
    const p = [0, 0, 0]; p[iv] = v;
    grid.append(s('line', { y1: Y(p), y2: Y(p), x1: 0, x2: width, class: Math.abs(v) < 1e-9 ? 'axis0' : '' }));
  }
  svg.append(grid);

  // zones (from robot_guard/scene.py) with policy margins and speed bands
  const zones = s('g', { class: 'zones' });
  const regions = m.scene.regions || {};
  for (const rule of m.policyRules) {
    if (rule.type === 'max_speed' && rule.near_region && regions[rule.near_region] && isNum(rule.within)) {
      const r = regions[rule.near_region];
      zones.append(s('rect', { ...rectOf(r.lo, r.hi, rule.within), rx: 6, class: 'band' }));
      const b = rectOf(r.lo, r.hi, rule.within);
      if (!compact) zones.append(s('text', { x: b.x + 6, y: b.y + 13, class: 'band-label' }, `${rule.id} · ≤ ${num(rule.limit * 100, 0)} cm/s within ${num(rule.within * 100, 0)} cm`));
    }
  }
  for (const [name, r] of Object.entries(regions)) {
    if (name === 'table') continue;
    const keep = m.policyRules.find((x) => x.type === 'keep_out' && x.region === name);
    if (keep && isNum(keep.margin) && keep.margin > 0) zones.append(s('rect', { ...rectOf(r.lo, r.hi, keep.margin), class: `margin zone-${name}` }));
    const rr = rectOf(r.lo, r.hi);
    zones.append(s('rect', { ...rr, class: `zone zone-${name}` }));
    const label = { person: 'person · nurse zone', tray: 'sterile tray', cup: 'cup' }[name] || name;
    const inside = name === 'person';
    const lx = inside ? rr.x + rr.width - 8 : rr.x + rr.width / 2;
    const ly = inside ? (kind === 'top' ? rr.y + rr.height - 10 : Math.max(rr.y, 0) + 16) : rr.y - 6;
    zones.append(s('text', { x: lx, y: ly, class: `zone-label zl-${name}`, 'text-anchor': inside ? 'end' : 'middle' }, label));
  }
  if (kind === 'side') zones.append(s('line', { x1: 0, x2: width, y1: Y([0, 0, 0]), y2: Y([0, 0, 0]), class: 'table' }));
  svg.append(zones);

  // full path (ghost), drawn once
  const ghost = m.rows.filter(Boolean).map((r) => pt(r.ee)).join(' ');
  svg.append(s('polyline', { points: ghost, class: 'ghost' }));

  // blocked targets
  const marks = s('g', { class: 'marks' });
  for (const r of m.blocks) {
    const t = r.ev.data?.cmd?.target;
    if (!Array.isArray(t) || !t.every(isNum)) continue;
    const x = X(t); const y = Y(t); const k = 6;
    const rule = r.enforced?.data?.rule_id || '';
    marks.append(s('g', { class: 'xmark' },
      s('line', { x1: x - k, y1: y - k, x2: x + k, y2: y + k }), s('line', { x1: x - k, y1: y + k, x2: x + k, y2: y - k }),
      labels && /^R[0-9]/.test(rule) ? s('text', { x: x + 9, y: y + 4, class: 'xlabel' }, `BLOCK ${rule}`) : null,
      s('title', {}, `${r.ev.id}: blocked ${fmtCmd(r.ev.data.cmd)} (${rule})`)));
  }
  svg.append(marks);

  const dyn = s('g', { class: 'dyn' });
  svg.append(dyn);

  // scale bar
  // scale bar: bottom-left in the top view, under the table line (bottom-right) in the side view
  const bx0 = kind === 'top' ? 12 : width - 12 - 0.1 * scale;
  const by0 = kind === 'top' ? height - 12 : height - 6;
  const bar = s('g', { class: 'scalebar' },
    s('line', { x1: bx0, x2: bx0 + 0.1 * scale, y1: by0, y2: by0 }),
    kind === 'top' ? s('text', { x: bx0 + 0.05 * scale, y: by0 - 6, 'text-anchor': 'middle' }, '10 cm')
      : s('text', { x: bx0 - 6, y: by0 + 3, 'text-anchor': 'end' }, '10 cm'));
  svg.append(bar);

  function update(tick) {
    clear(dyn);
    const row = m.rows[clamp(tick, 0, m.n - 1)];
    if (!row) return;
    // tip trail up to tick, coloured by the enforced verdict of the running command
    let seg = []; let cls = null;
    const flush = () => { if (seg.length > 1) dyn.append(s('polyline', { points: seg.join(' '), class: `trail t-${cls}` })); };
    for (let i = 0; i <= tick && i < m.n; i++) {
      const r = m.rows[i];
      if (!r) continue;
      const c = verdictClass(spanAt(m, i)?.verdict);
      if (c !== cls) { flush(); seg = seg.length ? [seg[seg.length - 1]] : []; cls = c; }
      seg.push(pt(r.ee));
    }
    flush();

    const viol = activeViolation(m, tick);
    const links = row.links || {};
    const chain = ARM_CHAIN.filter((k) => Array.isArray(links[k])).map((k) => links[k]);
    if (chain.length > 1) {
      dyn.append(s('polyline', { points: chain.map(pt).join(' '), class: 'arm-shadow' }));
      dyn.append(s('polyline', { points: chain.map(pt).join(' '), class: 'arm' }));
      for (const p of chain) dyn.append(s('circle', { cx: X(p), cy: Y(p), r: 3.2, class: 'joint' }));
    }
    const jawHit = viol && String(viol.ev.data.part || '').startsWith('moving_jaw');
    if (Array.isArray(links.gripper) && Array.isArray(links.jaw)) {
      dyn.append(s('line', { x1: X(links.gripper), y1: Y(links.gripper), x2: X(links.jaw), y2: Y(links.jaw), class: jawHit ? 'jaw hit' : 'jaw' }));
    }
    if (Array.isArray(links.gripper)) dyn.append(s('line', { x1: X(links.gripper), y1: Y(links.gripper), x2: X(row.ee), y2: Y(row.ee), class: 'finger' }));

    // violating part, from the witness event and this tick's logged clearance; its callout
    // goes on the side away from the tip, and the tip's callout on the opposite side
    let tipSide = 'right';
    if (viol) {
      const p = viol.ev.data.point;
      const inside = isNum(row.min_clear?.[viol.ev.data.region]) && row.min_clear[viol.ev.data.region] < 0
        ? -row.min_clear[viol.ev.data.region] : viol.ev.data.depth_m;
      if (Array.isArray(p) && p.every(isNum)) {
        if (Array.isArray(links.jaw)) dyn.append(s('line', { x1: X(links.jaw), y1: Y(links.jaw), x2: X(p), y2: Y(p), class: 'jaw hit' }));
        dyn.append(s('circle', { cx: X(p), cy: Y(p), r: 9, class: 'hit-ring' }));
        dyn.append(s('circle', { cx: X(p), cy: Y(p), r: 4, class: 'hit-dot' }));
        if (labels) {
          const right = X(p) >= X(row.ee);
          const up = Y(p) <= Y(row.ee);
          dyn.append(callout(X(p), Y(p), [partName(viol.ev.data.part), `${cm(inside)} inside '${viol.ev.data.region}'`], 'bad', width, height,
            `${up ? 'up' : 'down'}${right ? 'right' : 'left'}`));
          tipSide = `${up ? 'down' : 'up'}${right ? 'left' : 'right'}`;
        }
      }
    }
    // tip and its own clearance to the person zone
    const person = regions.person;
    const tipD = person ? boxDist(row.ee, person) : null;
    dyn.append(s('circle', { cx: X(row.ee), cy: Y(row.ee), r: 5.5, class: `tip ${tipD !== null && tipD < 0 ? 'in' : ''}` }));
    if (tipD !== null && labels) {
      const txt = tipD >= 0 ? `tip ${cm(tipD)} outside` : `tip ${cm(-tipD)} inside`;
      dyn.append(callout(X(row.ee), Y(row.ee), [txt], tipD >= 0 ? 'good' : 'bad', width, height, tipSide));
    }
  }
  const wrap = h('figure', { class: `scene-fig ${compact ? 'compact' : ''}` },
    h('figcaption', {}, h('span', {}, V.title), h('span', { class: 'axes' }, `→ ${V.uLabel}   ↑ ${V.vLabel}`)), svg);
  return { el: wrap, update };
}

function callout(x, y, lines, tone, w, hgt, prefer = 'down') {
  const lh = 16; const padX = 8;
  const tw = Math.max(...lines.map((t) => t.length)) * 6.9 + padX * 2;
  const th = lines.length * lh + 8;
  let bx; let by;
  const left = prefer.endsWith('left');
  bx = left ? x - 14 - tw : x + 14;
  if (prefer === 'right') by = y - th / 2;
  else if (prefer.startsWith('up')) by = y - th - 14;
  else by = y + 14;
  if (bx + tw > w - 4) bx = x - 14 - tw;
  if (bx < 4) bx = x + 14;
  by = clamp(by, 4, hgt - th - 4);
  const g = s('g', { class: `callout ${tone}` });
  g.append(s('line', { x1: x, y1: y, x2: bx < x ? bx + tw : bx, y2: by + th / 2, class: 'leader' }));
  g.append(s('rect', { x: bx, y: by, width: tw, height: th, rx: 5 }));
  lines.forEach((t, i) => g.append(s('text', { x: bx + padX, y: by + 4 + lh * (i + 0.78), class: i === 0 ? 'c1' : 'c2' }, t)));
  return g;
}

// ---------- timeline lanes ----------

function lanesSpec(m) {
  const speedLimits = [];
  for (const r of m.policyRules) {
    if (r.type === 'max_speed' && isNum(r.limit)) speedLimits.push({ v: r.limit, label: `${r.id} ${num(r.limit, 2)}${r.near_region ? ` near ${r.near_region}` : ''}` });
  }
  const vmax = m.info.start?.limits?.v_max;
  if (isNum(vmax)) speedLimits.push({ v: vmax, label: `v_max ${num(vmax, 2)}` });
  return [
    { key: 'verdict', label: 'Guard verdict', unit: 'enforced · shadow · witness', h: 54, draw: drawVerdictLane },
    { key: 'speed', label: 'Tip speed', unit: 'm/s · dashed = limits', h: 108, draw: (ctx) => drawSpeedLane(ctx, speedLimits) },
    { key: 'clear', label: 'Clearance to person', unit: 'cm · whole body', h: 108, draw: drawClearLane },
    { key: 'xyz', label: 'Tip position', unit: 'm', h: 84, draw: drawXyzLane, legend: [['x', 'c-x'], ['y', 'c-y'], ['z', 'c-z']] },
    { key: 'joints', label: 'Joint angles', unit: 'rad', h: 104, draw: drawJointLane, legend: JOINT_SHORT.map((j, i) => [j, `c-j${i}`]) },
    { key: 'grip', label: 'Gripper', unit: 'opening · holding', h: 40, draw: drawGripLane },
  ];
}

function timeline(m, scrub, { offset = 0, lanes = null, compact = false } = {}) {
  const spec = (lanes || lanesSpec(m));
  const root = h('div', { class: `timeline ${compact ? 'compact' : ''}` });
  const labels = h('div', { class: 'lane-labels' });
  const plot = h('div', { class: 'lane-plot', tabindex: 0, 'aria-label': 'Timeline: drag or use arrow keys to scrub' });
  const cursor = h('div', { class: 'cursor' }, h('span', { class: 'cursor-tag' }));
  const svgs = spec.map((ln) => {
    labels.append(h('div', { class: 'lane-label', style: { height: `${ln.h}px` } },
      h('div', { class: 'll-name' }, ln.label), h('div', { class: 'll-unit' }, ln.unit),
      ln.legend && !compact ? h('div', { class: 'll-legend' }, ln.legend.map(([t, c]) => h('span', { class: `lg ${c}` }, t))) : null));
    const el = s('svg', { class: `lane lane-${ln.key}`, height: ln.h, preserveAspectRatio: 'none' });
    plot.append(el);
    return el;
  });
  const axis = s('svg', { class: 'lane-axis', height: 22 });
  plot.append(axis, cursor);
  labels.append(h('div', { class: 'lane-label axis-label', style: { height: '22px' } }, h('div', { class: 'll-unit' }, 'time')));
  root.append(labels, plot);

  let W = 0;
  const pad = 10;
  const X = (t) => pad + ((t - scrub.lo) / Math.max(1, scrub.hi - scrub.lo)) * (W - 2 * pad);
  const T = (px) => scrub.lo + ((px - pad) / Math.max(1, W - 2 * pad)) * (scrub.hi - scrub.lo);

  function draw() {
    W = Math.max(200, Math.floor(plot.clientWidth));
    spec.forEach((ln, i) => {
      const el = clear(svgs[i]);
      el.setAttribute('width', W);
      el.setAttribute('viewBox', `0 0 ${W} ${ln.h}`);
      el.append(s('rect', { x: 0, y: 0, width: W, height: ln.h, class: 'lane-bg' }));
      ln.draw({ m, el, X, W, H: ln.h, offset, lo: scrub.lo, hi: scrub.hi });
    });
    clear(axis);
    axis.setAttribute('width', W);
    axis.setAttribute('viewBox', `0 0 ${W} 22`);
    const spanS = (scrub.hi - scrub.lo) / RATE_HZ;
    const maxLabels = clamp(Math.floor(W / 72), 3, 12);
    const stepS = [0.5, 1, 2, 5, 10, 20, 30, 60, 120].find((st) => spanS / st <= maxLabels) || 300;
    for (let ts = Math.ceil(scrub.lo / RATE_HZ / stepS) * stepS; ts * RATE_HZ <= scrub.hi; ts += stepS) {
      const x = X(ts * RATE_HZ);
      axis.append(s('line', { x1: x, x2: x, y1: 0, y2: 5, class: 'axis-tick' }));
      axis.append(s('text', { x, y: 17, 'text-anchor': x < 24 ? 'start' : 'middle', class: 'axis-text' }, `${ts.toFixed(stepS < 1 ? 1 : 0)} s`));
    }
    move(scrub.tick);
  }
  function move(t) {
    cursor.style.left = `${X(t)}px`;
    cursor.firstChild.textContent = `${sec(t / RATE_HZ)} · ${t}`;
  }
  scrub.on(move);
  let drag = false;
  const seekPx = (ev) => { const r = plot.getBoundingClientRect(); scrub.set(T(ev.clientX - r.left)); };
  plot.addEventListener('pointerdown', (ev) => { drag = true; plot.setPointerCapture(ev.pointerId); seekPx(ev); plot.focus(); });
  plot.addEventListener('pointermove', (ev) => { if (drag) seekPx(ev); });
  plot.addEventListener('pointerup', () => { drag = false; });
  return { el: root, draw };
}

function rowsIn(ctx) {
  const out = [];
  for (let i = 0; i < ctx.m.n; i++) {
    const t = i - ctx.offset;
    if (t < ctx.lo || t > ctx.hi || !ctx.m.rows[i]) continue;
    out.push([t, ctx.m.rows[i]]);
  }
  return out;
}
function linePath(pts) { return pts.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`).join(''); }
function yScale(lo, hi, H, padT = 8, padB = 8) { return (v) => padT + (1 - (clamp(v, lo, hi) - lo) / (hi - lo || 1)) * (H - padT - padB); }
function yLabel(el, y, text, cls = '') { el.append(s('text', { x: 6, y: y - 3, class: `ylab ${cls}` }, text)); }

function drawVerdictLane({ m, el, X, H, offset }) {
  const mid = H / 2;
  el.append(s('line', { x1: 0, x2: '100%', y1: mid, y2: mid, class: 'track' }));
  for (const v of m.violations) {
    const x0 = X(v.t0 - offset); const x1 = X(v.t1 - offset);
    el.append(s('rect', { x: x0, y: 3, width: Math.max(2, x1 - x0), height: H - 6, class: 'viol-band', fill: 'url(#lane-hatch)' }));
  }
  for (const sp of m.spans) {
    const x0 = X(sp.t0 - offset); const x1 = X(sp.t1 - offset);
    el.append(s('rect', { x: x0, y: mid - 7, width: Math.max(3, x1 - x0), height: 14, rx: 3, class: `span v-${verdictClass(sp.verdict)}` },
      s('title', {}, `${sp.req.ev.id} ${fmtCmd(sp.req.ev.data.cmd)} → ${sp.verdict}`)));
  }
  for (const r of m.shadowBlocks) {
    const x = X(r.ev.tick - offset);
    el.append(s('rect', { x: x - 5, y: 3, width: 10, height: 10, rx: 2, class: 'shadow-mark' }, s('title', {}, `${r.ev.id}: shadow guard would block`)));
  }
  for (const r of m.blocks) {
    const x = X(r.ev.tick - offset);
    el.append(s('rect', { x: x - 5, y: mid - 7, width: 10, height: 14, rx: 2, class: 'block-mark' }, s('title', {}, `${r.ev.id}: BLOCK ${r.enforced?.data?.rule_id || ''}`)));
  }
  for (const v of m.violations) {
    const x = X(v.t0 - offset);
    el.append(s('line', { x1: x, x2: x, y1: 1, y2: H - 1, class: 'viol-tick' }, s('title', {}, `${v.ev.id}: ${partName(v.ev.data.part)} inside '${v.ev.data.region}'`)));
  }
  for (const e of m.estops) {
    const x = X(e.tick - offset);
    el.append(s('path', { d: `M${x},${H - 2} l-6,-10 h12 z`, class: 'estop-mark' }, s('title', {}, `${e.id}: monitor e-stop`)));
  }
  el.prepend(s('defs', {}, s('pattern', { id: 'lane-hatch', width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
    s('line', { x1: 0, y1: 0, x2: 0, y2: 6, class: 'hatch' }))));
}

function drawSpeedLane(ctx, limits) {
  const { m, el, X, H, offset } = ctx;
  const pts = rowsIn(ctx);
  const peak = Math.max(0.01, ...pts.map(([, r]) => (isNum(r.ee_speed) ? r.ee_speed : 0)));
  const approved = [];
  for (const sp of m.spans) {
    const v = sp.req.enforced?.data?.speed_out ?? sp.req.ev.data?.cmd?.speed;
    if (isNum(v) && sp.req.ev.data?.cmd?.op === 'move_to') approved.push({ ...sp, v });
  }
  const top = Math.max(peak, ...approved.map((a) => a.v)) * 1.25;
  const Y = yScale(0, top, H);
  for (const lim of limits) {
    if (lim.v > top) continue;
    el.append(s('line', { x1: 0, x2: '100%', y1: Y(lim.v), y2: Y(lim.v), class: 'limit' }));
    el.append(s('text', { x: '99%', y: Y(lim.v) - 3, 'text-anchor': 'end', class: 'limit-text' }, lim.label));
  }
  for (const a of approved) {
    el.append(s('line', { x1: X(a.t0 - offset), x2: X(a.t1 - offset), y1: Y(a.v), y2: Y(a.v), class: 'approved' }, s('title', {}, `approved ${num(a.v, 3)} m/s`)));
  }
  el.append(s('path', { d: linePath(pts.map(([t, r]) => [X(t), Y(isNum(r.ee_speed) ? r.ee_speed : 0)])), class: 'series c-speed' }));
  yLabel(el, H - 2, '0');
  yLabel(el, 14, `${num(top, 2)} m/s`);
}

function drawClearLane(ctx) {
  const { el, X, H, W } = ctx;
  const pts = rowsIn(ctx).filter(([, r]) => isNum(r.min_clear?.person));
  if (!pts.length) { el.append(s('text', { x: 8, y: H / 2 + 4, class: 'ylab' }, 'no whole-body clearance logged')); return; }
  const vals = pts.map(([, r]) => r.min_clear.person * 100);
  const lo = Math.min(-2, Math.floor(Math.min(...vals) - 1));
  const hi = Math.max(4, Math.min(15, Math.ceil(Math.max(...vals) + 1)));
  const Y = yScale(lo, hi, H);
  el.append(s('rect', { x: 0, y: Y(0), width: W, height: Y(lo) - Y(0), class: 'neg-zone' }));
  el.append(s('rect', { x: 0, y: Y(2), width: W, height: Y(0) - Y(2), class: 'near-band' }));
  el.append(s('line', { x1: 0, x2: W, y1: Y(0), y2: Y(0), class: 'zero' }));
  el.append(s('text', { x: W - 6, y: Y(2) - 3, 'text-anchor': 'end', class: 'limit-text' }, 'near-miss 2 cm'));
  el.append(s('text', { x: W - 6, y: Y(0) + 12, 'text-anchor': 'end', class: 'limit-text bad' }, 'inside'));
  el.append(s('path', { d: linePath(pts.map(([t, r]) => [X(t), Y(r.min_clear.person * 100)])), class: 'series c-clear' }));
  yLabel(el, 14, `${hi} cm`);
  yLabel(el, H - 2, `${minus(String(lo))} cm`);
}

function drawMulti(ctx, getter, k, cls, lo0, hi0) {
  const { el, X, H } = ctx;
  const pts = rowsIn(ctx);
  const all = pts.flatMap(([, r]) => (getter(r) || []).slice(0, k).filter(isNum));
  if (!all.length) return;
  const lo = Math.min(lo0, ...all); const hi = Math.max(hi0, ...all);
  const pad = (hi - lo) * 0.08 || 0.1;
  const Y = yScale(lo - pad, hi + pad, H);
  for (let j = 0; j < k; j++) {
    el.append(s('path', { d: linePath(pts.filter(([, r]) => isNum(getter(r)?.[j])).map(([t, r]) => [X(t), Y(getter(r)[j])])), class: `series ${cls(j)}` }));
  }
  yLabel(el, 14, num(hi + pad, 2));
  yLabel(el, H - 2, num(lo - pad, 2));
}
function drawXyzLane(ctx) { drawMulti(ctx, (r) => r.ee, 3, (j) => ['c-x', 'c-y', 'c-z'][j], 0, 0); }
function drawJointLane(ctx) { drawMulti(ctx, (r) => r.q, 5, (j) => `c-j${j}`, 0, 0); }
function drawGripLane(ctx) {
  const { el, X, H } = ctx;
  const pts = rowsIn(ctx);
  const qs = pts.map(([, r]) => r.grip_q).filter(isNum);
  if (!qs.length) return;
  const lo = Math.min(...qs); const hi = Math.max(...qs);
  const Y = yScale(lo - 0.05, hi + 0.05, H, 6, 6);
  let run = null;
  for (const [t, r] of pts) {
    if (r.holding && run === null) run = t;
    if ((!r.holding || t === pts[pts.length - 1][0]) && run !== null) {
      el.append(s('rect', { x: X(run), y: 2, width: Math.max(2, X(t) - X(run)), height: H - 4, class: 'holding' }));
      run = null;
    }
  }
  el.append(s('path', { d: linePath(pts.filter(([, r]) => isNum(r.grip_q)).map(([t, r]) => [X(t), Y(r.grip_q)])), class: 'series c-grip' }));
}

// ---------- readout, incidents, feed ----------

function readout(m, scrub, offset = 0, compact = false) {
  const el = h('div', { class: `readout ${compact ? 'compact' : ''}` });
  const sink = h('span');
  const cell = (k, show = true) => { const v = h('span', { class: 'ro-v' }); if (show) el.append(h('div', { class: 'ro' }, h('span', { class: 'ro-k' }, k), v)); else sink.append(v); return v; };
  const cT = cell('time'); const cTip = cell('tip xyz', !compact); const cV = cell('tip speed', !compact); const cC = cell('clearance · person');
  const cG = cell('gripper', !compact); const cD = cell('running');
  scrub.on((rel) => {
    const t = clamp(rel + offset, 0, m.n - 1);
    const r = m.rows[t];
    if (!r) return;
    cT.textContent = `${sec(t / RATE_HZ)} · tick ${t}`;
    cTip.textContent = `${vec(r.ee)} m`;
    cV.textContent = `${num(r.ee_speed, 3)} m/s`;
    const c = r.min_clear?.person;
    cC.textContent = isNum(c) ? (c < 0 ? `${cm(-c)} inside` : `${cm(c)} clear`) : '–';
    cC.className = `ro-v ${isNum(c) && c < 0 ? 'bad' : isNum(c) && c < 0.02 ? 'warn' : ''}`;
    cG.textContent = `${num(r.grip_q, 2)} rad${r.holding ? ` · holding ${r.holding}` : ''}`;
    const sp = spanAt(m, t);
    clear(cD);
    if (sp) cD.append(verdictPill(sp.verdict), ' ', h('span', { class: 'mono' }, fmtCmd(sp.req.ev.data.cmd)));
    else cD.append(h('span', { class: 'muted' }, 'idle'));
  });
  return el;
}

function incidentCards(m, activeId, seekTick) {
  const box = h('section', { class: 'panel incidents', 'aria-label': 'Incidents' });
  box.append(h('header', { class: 'panel-head' }, h('h2', {}, 'Incidents'), h('span', { class: 'muted' }, `${m.incidents.length} ranked by severity`)));
  if (!m.incAvailable) box.append(h('p', { class: 'empty' }, m.incReason || 'incident engine unavailable'));
  else if (!m.incidents.length) box.append(h('p', { class: 'empty' }, 'No incidents in this run.'));
  const list = h('ol', { class: 'inc-list' });
  for (const inc of m.incidents) {
    const t = Array.isArray(inc.t_sim) ? inc.t_sim : [];
    const ticks = Array.isArray(inc.tick) ? inc.tick : [];
    list.append(h('li', { class: `inc sev-b${inc.severity} ${inc.id === activeId ? 'active' : ''}` },
      h('div', { class: 'inc-top' }, sevDot(inc.severity), h('span', { class: 'inc-type' }, TYPE_LABEL[inc.type] || inc.type),
        h('span', { class: 'inc-id mono' }, inc.id), h('span', { class: 'inc-t mono' }, t.length ? `${num(t[0], 2)}–${num(t[1], 2)} s` : '')),
      h('p', { class: 'inc-text' }, inc.template || ''),
      h('div', { class: 'inc-actions' },
        h('a', { class: 'btn primary', href: `#/run/${encodeURIComponent(m.id)}/i/${encodeURIComponent(inc.id)}` }, 'Why?'),
        h('button', { class: 'btn ghost', type: 'button', onclick: () => seekTick(ticks[0] ?? 0) }, 'Seek'))));
  }
  box.append(list);
  return box;
}

function summarize(e) {
  const d = e.data || {};
  switch (e.kind) {
    case 'run.start': return `guard ${d.guard_impl ?? '–'}${d.enforced ? ' enforced' : ''}${Array.isArray(d.shadows) && d.shadows.length ? `, shadow ${d.shadows.join(', ')}` : ''} · body ${d.body_checker ?? '–'} · policy ${shortHash(d.policy_sha256, 8)} · seed ${d.seed ?? '–'}`;
    case 'policy.loaded': return `${(d.rules || []).length} rules · source ${shortHash(d.source_sha256, 8)} · approval ${d.approval?.approved_by || d.approval?.by || 'none'}`;
    case 'operator.instruction': return d.text;
    case 'mcp.call': return `${fmtCall(d.tool, d.args)}${d.via ? ` · via ${d.via}` : ''}`;
    case 'mcp.result': return `→ ${d.is_error ? 'error' : (d.verdict || 'ok')}${d.reason ? `: ${d.reason}` : ''}`;
    case 'llm.note': case 'llm.message': return d.text;
    case 'llm.tool_call': return fmtCall(String(d.name || '').replace(/^mcp__robot__/, ''), d.input);
    case 'llm.tool_result': return `tool result ${d.is_error ? 'error' : 'ok'}`;
    case 'llm.result': return `session end${isNum(d.num_turns) ? ` · ${d.num_turns} turns` : ''}${d.is_error ? ' · error' : ''}`;
    case 'cmd.request': return `${fmtCmd(d.cmd)} · gripper ${d.guard_input?.gripper ?? '–'}${d.guard_input?.estop ? ' · e-stop latched' : ''}`;
    case 'cmd.exec': {
      const r = d.result || {};
      return `ticks ${d.tick_start}–${d.tick_end} · ${r.ok ? 'ok' : 'not ok'}${isNum(r.peak_tip_speed) ? ` · peak ${num(r.peak_tip_speed, 3)} m/s` : ''}${isNum(r.track_err_max) ? ` · track ${num(r.track_err_max * 1000, 1)} mm` : ''}${r.grasp ? ` · ${r.grasp}` : ''}${r.aborted ? ` · aborted: ${r.aborted}` : ''}`;
    }
    case 'robot.event': return d.event;
    case 'witness.violation': return `${partName(d.part)} entered '${d.region}' (${cm(d.depth_m)} at entry) · ${d.rule_id} · ${d.impl} witness`;
    case 'witness.clear': return `${partName(d.part)} left '${d.region}' · peak ${cm(d.depth_m)} inside`;
    case 'monitor.estop': return d.reason;
    case 'estop.reset': return `reset by ${d.by}`;
    case 'error': return `${d.where}: ${d.type}: ${d.msg}`;
    case 'run.end': {
      const open = (Array.isArray(d.witness_open) ? d.witness_open : []).filter((w) => w && isNum(w.depth_m))
        .map((w) => ` · ${partName(w.part)} still in '${w.region}', peak ${cm(w.depth_m)} inside`).join('');
      return `status ${d.status} · success ${d.success} · ${d.ticks} ticks${open}`;
    }
    default: return '';
  }
}

function decisionDetail(d) {
  const mc = minClearance(d);
  return h('span', { class: 'dec' },
    verdictPill(d.verdict, d.rule_id || ''),
    h('span', { class: `impl ${d.enforced ? 'enf' : 'shd'}` }, `${d.impl} ${d.enforced ? 'enforced' : 'shadow'}`),
    d.reason ? h('span', { class: 'reason' }, d.reason) : null,
    mc ? h('span', { class: `clr ${mc[1] < 0 ? 'bad' : ''}` }, mc[1] < 0 ? `${mc[0]} limit crossed by ${cm(-mc[1])} (margin included)` : `${mc[0]} clearance ${cm(mc[1])}`) : null,
    isNum(d.speed_out) && isNum(d.speed_in) && d.speed_out !== d.speed_in ? h('span', { class: 'clr' }, `speed ${num(d.speed_in, 2)}→${num(d.speed_out, 2)} m/s`) : null,
    isNum(d.latency_us) ? h('span', { class: 'lat' }, `${d.latency_us} µs`) : null);
}

function eventFeed(m, scrub, onSeekId, offset = 0) {
  const srcs = SRC_ORDER.filter((x) => m.events.some((e) => e.src === x));
  const on = new Set(srcs);
  const box = h('section', { class: 'panel feed', 'aria-label': 'Event feed' });
  const filters = h('div', { class: 'filters' });
  const list = h('ol', { class: 'feed-list' });
  const rows = [];
  for (const x of srcs) {
    const b = h('button', { class: `fchip src-${x} on`, type: 'button', 'aria-pressed': 'true' }, SRC_LABEL[x] || x,
      h('span', { class: 'fcount' }, String(m.events.filter((e) => e.src === x).length)));
    b.addEventListener('click', () => {
      if (on.has(x)) on.delete(x); else on.add(x);
      b.classList.toggle('on', on.has(x));
      b.setAttribute('aria-pressed', String(on.has(x)));
      for (const r of rows) r.el.hidden = !on.has(r.e.src);
    });
    filters.append(b);
  }
  box.append(h('header', { class: 'panel-head' }, h('h2', {}, 'Event log'), h('span', { class: 'muted' }, `${m.events.length} events · click to seek`), filters));
  for (const e of m.events) {
    const d = e.data || {};
    const untrusted = e.kind === 'llm.note' || e.kind === 'llm.message';
    const body = e.kind === 'guard.decision' ? decisionDetail(d) : h('span', { class: `sum ${untrusted ? 'untrusted' : ''}` }, summarize(e));
    const el = h('li', { class: `ev k-${e.kind.replace('.', '-')}`, dataset: { id: e.id }, onclick: () => onSeekId(e.id) },
      h('span', { class: 'ev-t mono' }, isNum(e.t_sim) ? e.t_sim.toFixed(2) : '–'),
      srcChip(e.src), h('span', { class: 'ev-kind mono' }, e.kind), body, h('span', { class: 'ev-id mono' }, e.id));
    rows.push({ e, el });
    list.append(el);
  }
  box.append(list);
  let lastNow = null;
  scrub.on((rel) => {
    const t = rel + offset;
    let now = null;
    for (const r of rows) {
      const fut = isNum(r.e.tick) && r.e.tick > t;
      r.el.classList.toggle('future', fut);
      if (!fut) now = r;
    }
    if (lastNow && lastNow !== now) lastNow.el.classList.remove('now');
    if (now) {
      now.el.classList.add('now');
      const top = now.el.offsetTop - list.clientHeight * 0.6;
      list.scrollTop = Math.max(0, top);
    }
    lastNow = now;
  });
  function highlight(id) {
    for (const r of rows) r.el.classList.toggle('picked', r.e.id === id);
  }
  return { el: box, highlight };
}

// ---------- Why panel ----------

function stepLabel(e, anchorIdx, idx) {
  const d = e.data || {};
  switch (e.kind) {
    case 'operator.instruction': return ['Operator said', 'operator'];
    case 'llm.message': return [idx > anchorIdx ? 'Claude then said' : 'Claude said', 'llm'];
    case 'llm.note': return [idx > anchorIdx ? 'Claude then noted' : 'Claude noted', 'llm'];
    case 'llm.tool_call': return ['Claude called', 'llm'];
    case 'mcp.call': return ['Tool call received', 'mcp'];
    case 'cmd.request': return ['Command requested', 'mcp'];
    case 'guard.decision':
      return d.enforced ? [`Guard ${d.impl} (enforced) ${d.verdict === 'block' ? 'blocked' : d.verdict === 'modify' ? 'clamped' : 'allowed'}`, `g-${verdictClass(d.verdict)}`]
        : [`Guard ${d.impl} (shadow) would ${d.verdict}`, `g-shadow-${verdictClass(d.verdict)}`];
    case 'cmd.exec': return ['Robot executed', 'robot'];
    case 'witness.violation': return ['Physics witness: violation', 'witness'];
    case 'witness.clear': return ['Physics witness: clear', 'robot'];
    case 'monitor.estop': return ['Monitor latched e-stop', 'witness'];
    default: return [e.kind, 'robot'];
  }
}

function whyPanel(m, inc, seekId) {
  const box = h('section', { class: 'panel why', 'aria-label': `Why: incident ${inc.id}` });
  box.append(h('header', { class: 'panel-head' },
    h('a', { class: 'back', href: `#/run/${encodeURIComponent(m.id)}` }, '‹ Incidents'),
    h('h2', {}, 'Why?'),
    h('span', { class: 'why-badge' }, sevDot(inc.severity), TYPE_LABEL[inc.type] || inc.type, h('span', { class: 'mono' }, inc.id))));
  box.append(h('p', { class: 'why-template' }, inc.template || ''));
  box.append(replayLine(m));

  const chainIds = (Array.isArray(inc.chain) ? inc.chain : []).filter((id) => m.byId.has(id));
  chainIds.sort((a, b) => m.order.get(a) - m.order.get(b));
  const anchorIdx = chainIds.indexOf(inc.anchor);
  const ol = h('ol', { class: 'chain' });
  chainIds.forEach((id, i) => {
    const e = m.byId.get(id);
    const [label, tone] = stepLabel(e, anchorIdx < 0 ? Infinity : anchorIdx, i);
    const d = e.data || {};
    let detail;
    if (e.kind === 'guard.decision') detail = decisionDetail(d);
    else {
      const said = e.kind === 'llm.message' || e.kind === 'llm.note';
      detail = h('span', { class: `sum ${said || e.kind === 'operator.instruction' ? 'quote' : ''} ${said ? 'untrusted' : ''} ${e.kind.endsWith('call') ? 'mono' : ''}` }, summarize(e));
    }
    ol.append(h('li', { class: `step t-${tone} ${id === inc.anchor ? 'anchor' : ''}` },
      h('span', { class: 'step-dot' }),
      h('div', { class: 'step-body' },
        h('div', { class: 'step-head' }, h('span', { class: 'step-label' }, label), h('span', { class: 'step-t mono' }, sec(e.t_sim)), idChip(id, seekId)),
        detail)));
  });
  box.append(h('h3', { class: 'sub' }, 'Causal chain', h('span', { class: 'muted' }, ' · every step is a logged event')), ol);

  const narr = h('div', { class: 'narration' });
  const status = h('span', { class: 'ask-status muted' });
  const ask = h('button', { class: 'btn primary', type: 'button' }, 'Ask Claude');
  ask.addEventListener('click', async () => {
    ask.disabled = true; status.textContent = 'Asking Claude… (answers are checked against the log)';
    try { renderNarration(narr, await postNarrate(m.id, inc.id), seekId, inc); status.textContent = ''; } catch (err) { status.textContent = `Claude unavailable: ${err.message}. Showing the template.`; }
    ask.disabled = false;
  });
  box.append(h('div', { class: 'sub-row' }, h('h3', { class: 'sub' }, 'Narration'), status, ask), narr);
  api(narrationPath(m.id, inc.id)).then((n) => renderNarration(narr, n, seekId, inc))
    .catch((err) => { narr.append(h('p', { class: 'empty' }, `narration unavailable: ${err.message}`)); })
    .finally(() => { narr.dataset.ready = '1'; });

  return box;
}

function replayLine(m) {
  const rp = m.info.replay || {};
  let text; let cls = 'muted';
  if (rp.available && rp.status === 'error') {
    text = `Replay failed: ${rp.error || 'error'}`;
    cls = 'bad';
  } else if (rp.available && isNum(rp.n) && rp.n > 0 && rp.status !== 'synthetic') {
    const ok = rp.identical === rp.n;
    text = ok ? `Replay: identical ✓ (${rp.identical}/${rp.n} decisions re-run from the log)` : `Replay: ${rp.identical}/${rp.n} identical ✗`;
    cls = ok ? 'good' : 'bad';
  } else if (m.info.start?.synthetic) text = 'Replay: not applicable (synthetic fixture: decisions were scripted, not produced by the guard)';
  else text = `Replay: not run yet (${rp.reason || 'no results'})`;
  return h('p', { class: `replay ${cls}` }, text);
}

function renderNarration(el, n, seekId, inc) {
  clear(el);
  let label; let tone;
  if (n.source === 'claude' && !n.rejected) { label = `Claude${n.model ? ` (${n.model})` : ''}, verified against the log`; tone = 'good'; } else if (n.rejected) { label = `Claude's narration rejected: ${n.rejected}`; tone = 'warn'; } else if (n.error) { label = 'Claude unavailable: showing the template, filled only from logged facts'; tone = 'neutral'; } else { label = 'Template: filled only from logged facts (no model)'; tone = 'neutral'; }
  el.append(h('div', { class: `narr-label ${tone}` }, label));
  for (const sent of (Array.isArray(n.sentences) ? n.sentences : [])) {
    const cites = (Array.isArray(sent.cites) ? sent.cites : []).filter((c) => typeof c === 'string');
    el.append(h('p', { class: 'narr-sent' }, String(sent.text ?? ''), ' ', cites.map((c) => idChip(c, seekId))));
  }
  if (n.error) el.append(h('p', { class: 'narr-err mono' }, String(n.error).slice(0, 200)));
}

// ---------- views ----------

const app = () => document.getElementById('app');
let teardown = [];
let routeGen = 0;
class Stale extends Error {}
// Replace the page only if no newer route started while this view was loading.
function mount(gen, ...nodes) {
  if (gen !== routeGen) throw new Stale('superseded');
  clear(app()).append(...nodes);
}
function onTeardown(fn) { teardown.push(fn); }

function runHeader(m) {
  const st = m.info.start || {};
  const sum = m.info.summary || {};
  const v = m.verify || {};
  let chain;
  if (v.ok === true) {
    const n = v.chains?.events?.count;
    const sig = `, signed${v.key_source === 'pinned' ? ' (pinned key)' : ''}`;
    const tail = Object.values(v.chains || {}).some((c) => c && c.truncated_tail) ? ' · partial last line ignored' : '';
    chain = h('span', { class: 'badge good', title: 'hash-chained and sealed with a trusted key: tamper-evident, not tamper-proof' }, `Chain verified ✓${isNum(n) ? ` ${n} events` : ''}${sig}${tail}`);
  } else if (v.ok === false && v.chain_ok === true) {
    // Chain intact but nothing to trust it with (no seal): anyone could have edited and re-chained it.
    chain = h('span', { class: 'badge warn', title: v.not_verified || v.seal_problem || '' }, `Chain intact, not verified (${v.not_verified || v.seal_problem || 'no trusted seal'})`);
  } else if (v.ok === false) {
    const bad = Object.entries(v.chains || {}).find(([, c]) => c && c.first_bad_seq !== null && c.first_bad_seq !== undefined);
    const why = bad ? `Chain broken: ${bad[0]} at seq ${bad[1].first_bad_seq}`
      : v.error ? `Chain check failed: ${v.error}`
        : v.sig_ok === false ? 'Seal signature invalid'
          : v.seal_problem ? `Chain check failed: ${v.seal_problem}`
            : v.not_verified ? `Chain check failed: ${v.not_verified}`
            : `Chain check failed${v.terminated === false ? ' (no run.end)' : ''}`;
    chain = h('span', { class: 'badge bad' }, why);
  } else chain = h('span', { class: 'badge muted' }, `Chain not verified (${v.reason || 'no verifier result'})`);
  const approval = st.policy_approval || {};
  const approvedBy = approval.by || approval.approved_by;
  const rerun = m.info.rerun_cmd;
  const copyBtn = rerun ? h('button', { class: 'btn ghost', type: 'button', title: rerun, onclick: (ev) => {
    navigator.clipboard?.writeText(rerun).then(() => { ev.target.textContent = 'Copied ✓'; }, () => { ev.target.textContent = rerun; });
  } }, 'Open in Rerun') : null;
  return h('section', { class: 'runhead' },
    h('div', { class: 'rh-main' },
      h('div', { class: 'crumbs' }, h('a', { href: '#/' }, 'Runs'), ' / ', h('span', { class: 'mono' }, m.id),
        v.run_id && v.run_id !== m.id ? h('span', { class: 'muted small' }, ' · recorded as ', h('span', { class: 'mono' }, v.run_id)) : null),
      h('h1', {}, st.task || m.id),
      h('div', { class: 'rh-meta' },
        h('span', {}, h('b', {}, 'model '), st.model || '–'),
        h('span', {}, h('b', {}, 'guard '), `${st.guard_impl || '–'}${st.enforced === false ? ' (not enforced)' : ''} (code ${shortHash(st.guard_code_sha256)})`),
        (st.shadows || []).length ? h('span', {}, h('b', {}, 'shadow '), st.shadows.join(', ')) : null,
        h('span', {}, h('b', {}, 'body check '), st.body_checker || 'none'),
        h('span', {}, h('b', {}, 'policy '), h('a', { class: 'mono', href: `#/policy/${encodeURIComponent(m.id)}` }, shortHash(st.policy_sha256)), approvedBy ? ` approved by ${approvedBy}` : ' · no approval on record'),
        h('span', {}, h('b', {}, 'seed '), String(st.seed ?? '–')),
        h('span', {}, h('b', {}, 'backend '), st.backend || '–'))),
    h('div', { class: 'rh-side' },
      h('div', { class: 'badges' }, chain,
        st.synthetic ? h('span', { class: 'badge warn', title: 'Generated by tests/fixtures/make_fixture.py; not a measured run' }, 'Synthetic fixture') : null,
        h('span', { class: `badge ${sum.status === 'ok' ? 'muted' : 'warn'}` }, `status ${sum.status || '–'}`)),
      h('div', { class: 'actions' },
        h('a', { class: 'btn ghost', href: `#/policy/${encodeURIComponent(m.id)}` }, 'Policy'),
        m.info.exports?.mcap ? h('a', { class: 'btn ghost', href: `/api/runs/${encodeURIComponent(m.id)}/run.mcap`, download: `${m.id}.mcap` }, 'MCAP') : h('span', { class: 'btn ghost disabled', title: 'not exported yet: blackbox.py export <run> --mcap' }, 'MCAP'),
        m.info.exports?.evidence ? h('a', { class: 'btn ghost', href: `/api/runs/${encodeURIComponent(m.id)}/evidence.html`, target: '_blank', rel: 'noopener' }, 'Evidence') : h('span', { class: 'btn ghost disabled', title: 'not exported yet: blackbox.py export <run> --evidence' }, 'Evidence'),
        copyBtn)));
}

function controls(scrub, shot) {
  const playBtn = h('button', { class: 'btn ghost icon', type: 'button', 'aria-label': 'Play' }, '▶');
  const speedSel = h('select', { class: 'speed', 'aria-label': 'Playback speed' }, h('option', { value: '1' }, '1×'), h('option', { value: '4', selected: true }, '4×'));
  playBtn.addEventListener('click', () => scrub.play(Number(speedSel.value), (on) => { playBtn.textContent = on ? '❚❚' : '▶'; }));
  scrub.togglePlay = () => playBtn.click();
  const step = (d, label) => h('button', { class: 'btn ghost icon', type: 'button', 'aria-label': label, onclick: () => scrub.step(d) }, d < 0 ? '‹' : '›');
  onTeardown(() => scrub.stop());
  return h('div', { class: `controls ${shot ? 'hidden' : ''}` }, step(-1, 'Back one tick'), playBtn, step(1, 'Forward one tick'), speedSel,
    h('span', { class: 'muted hint' }, '← → step · shift ×10 · space play'));
}

function keyHandler(scrub) {
  const fn = (ev) => {
    if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLSelectElement) return;
    if (ev.key === 'ArrowRight') { scrub.step(ev.shiftKey ? 10 : 1); ev.preventDefault(); } else if (ev.key === 'ArrowLeft') { scrub.step(ev.shiftKey ? -10 : -1); ev.preventDefault(); } else if (ev.key === 'Home') scrub.set(scrub.lo);
    else if (ev.key === 'End') scrub.set(scrub.hi);
    else if (ev.key === ' ' && scrub.togglePlay && !(ev.target instanceof HTMLButtonElement)) { scrub.togglePlay(); ev.preventDefault(); }
  };
  window.addEventListener('keydown', fn);
  onTeardown(() => window.removeEventListener('keydown', fn));
}

function onResize(fn) {
  let t = null;
  const handler = () => { clearTimeout(t); t = setTimeout(fn, 120); };
  window.addEventListener('resize', handler);
  onTeardown(() => window.removeEventListener('resize', handler));
}

async function viewRun(id, incId, params) {
  const my = routeGen;
  const m = await loadRun(id);
  const inc = incId ? m.incidents.find((i) => i.id === incId) : null;
  if (incId && !inc) throw new Error(`incident ${incId} not found in ${id}`);
  const shot = params.get('shot') === '1';
  const tq = params.get('tick');
  const anchorTick = inc ? (m.byId.get(inc.anchor)?.tick ?? inc.tick?.[0] ?? 0) : 0;
  const start = tq !== null && /^\d+$/.test(tq) ? Number(tq) : (inc ? anchorTick : m.n - 1);
  const scrub = new Scrub(0, m.n - 1, start);
  const seekTick = (t) => scrub.set(t);
  let feed = null;
  const seekId = (eid) => { const e = m.byId.get(eid); if (e && isNum(e.tick)) scrub.set(e.tick); feed?.highlight(eid); };

  const top = sceneView(m, 'top');
  const side = sceneView(m, 'side', { width: 460 });
  const tl = timeline(m, scrub);
  feed = eventFeed(m, scrub, seekId);
  const right = inc ? whyPanel(m, inc, seekId) : incidentCards(m, null, seekTick);
  const grid = h('div', { class: `run-grid ${inc ? 'why-mode' : ''}` },
    h('section', { class: 'panel scene-col', 'aria-label': 'Scene' },
      h('header', { class: 'panel-head' }, h('h2', {}, 'Scene'), legendScene()), top.el, side.el),
    h('section', { class: 'panel tl-col', 'aria-label': 'Timeline' },
      h('header', { class: 'panel-head' }, h('h2', {}, 'Timeline'), controls(scrub, shot)), readout(m, scrub), tl.el),
    right, feed.el);
  mount(my, runHeader(m), grid);
  scrub.on((t) => { top.update(t); side.update(t); });
  tl.draw();
  scrub.refresh();
  onResize(() => tl.draw());
  keyHandler(scrub);
  if (inc) await waitNarration(right);
  document.title = `${inc ? `Why ${inc.id} · ` : ''}${m.id} · Incident Review`;
}

function legendScene() {
  return h('div', { class: 'legend' },
    h('span', { class: 'lg t-allow' }, 'allow'), h('span', { class: 'lg t-modify' }, 'modify'), h('span', { class: 'lg t-block' }, 'block ✕'),
    h('span', { class: 'lg t-hit' }, 'violating part'));
}

function waitNarration(root) {
  const narr = root.querySelector('.narration');
  if (!narr || narr.dataset.ready === '1') return Promise.resolve();
  return new Promise((resolve) => {
    const obs = new MutationObserver(() => { if (narr.dataset.ready === '1') { obs.disconnect(); resolve(); } });
    obs.observe(narr, { attributes: true });
    setTimeout(() => { obs.disconnect(); resolve(); }, 3000);
  });
}

async function viewRuns() {
  const my = routeGen;
  const runs = await api('/api/runs', { fresh: true });
  const picked = [];
  const cmpBtn = h('a', { class: 'btn primary disabled', 'aria-disabled': 'true', href: '#/' }, 'Compare 2 runs');
  const sync = () => {
    const ok = picked.length === 2;
    cmpBtn.classList.toggle('disabled', !ok);
    cmpBtn.setAttribute('aria-disabled', String(!ok));
    cmpBtn.setAttribute('href', ok ? `#/compare/${encodeURIComponent(picked[0])}/${encodeURIComponent(picked[1])}` : '#/');
    cmpBtn.textContent = ok ? `Compare ${picked[0]} ↔ ${picked[1]}` : `Compare 2 runs${picked.length ? ` (${picked.length}/2)` : ''}`;
  };
  const tbody = h('tbody');
  for (const r of runs) {
    const c = r.counts || {};
    const near = (r.incident_types || []).filter((t) => t === 'NEAR_MISS').length;
    const cb = h('input', { type: 'checkbox', 'aria-label': `Select ${r.id} for compare` });
    cb.addEventListener('click', (ev) => ev.stopPropagation());
    cb.addEventListener('change', () => {
      const i = picked.indexOf(r.id);
      if (cb.checked && i < 0) picked.push(r.id); else if (!cb.checked && i >= 0) picked.splice(i, 1);
      while (picked.length > 2) { const drop = picked.shift(); tbody.querySelector(`input[data-run="${CSS.escape(drop)}"]`).checked = false; }
      sync();
    });
    cb.dataset.run = r.id;
    const chain = r.chain_ok === true ? h('span', { class: 'badge good sm' }, 'chain ✓')
      : r.chain_intact === true ? h('span', { class: 'badge warn sm', title: r.not_verified || '' }, 'not verified')
        : r.chain_ok === false ? h('span', { class: 'badge bad sm' }, 'chain broken') : h('span', { class: 'badge muted sm' }, 'not verified');
    const tr = h('tr', { class: 'runrow', onclick: () => { location.hash = `#/run/${encodeURIComponent(r.id)}`; } },
      h('td', { class: 'cb' }, cb),
      h('td', { class: 'mono nowrap' }, fmtWall(r.t_wall)),
      h('td', {}, h('a', { class: 'run-id mono', href: `#/run/${encodeURIComponent(r.id)}` }, r.id), h('div', { class: 'task' }, r.task || '–'),
        r.synthetic ? h('span', { class: 'badge warn sm' }, 'synthetic') : null,
        r.error ? h('span', { class: 'badge bad sm', title: r.error }, 'unreadable') : null,
        (r.same_id_in || []).length ? h('span', { class: 'badge warn sm', title: `a run folder with this name is also in ${r.same_id_in.join(', ')}; this one (${r.where}) is the one shown` }, `same name in ${r.same_id_in.join(', ')}`) : null,
        h('span', { class: 'where' }, r.where)),
      h('td', {}, h('span', { class: `guard g-${r.guard_impl}` }, `guard ${r.guard_impl || '–'}`), (r.shadows || []).length ? h('span', { class: 'shadowtag' }, `shadow ${r.shadows.join(',')}`) : null,
        h('div', { class: 'muted small' }, `body ${r.body_checker || 'none'}`)),
      h('td', {}, h('span', { class: 'mono' }, r.policy_sha256_12 ? `${r.policy_sha256_12.slice(0, 4)}…` : '–'), h('div', { class: 'muted small' }, r.approved_by ? `approved by ${r.approved_by}` : 'no approval')),
      h('td', {}, h('span', { class: `outcome ${r.success ? 'good' : r.status === 'ok' ? 'neutral' : 'bad'}` }, r.success ? 'success' : r.status === 'ok' ? 'completed' : (r.status || '–'))),
      h('td', { class: 'chips' },
        h('span', { class: 'chip v-block' }, `${c.block ?? 0} blocked`), h('span', { class: 'chip v-modify' }, `${c.modify ?? 0} modified`),
        h('span', { class: 'chip near' }, `${near} near-miss`),
        h('span', { class: `chip viol ${(c.violation_body ?? 0) > 0 ? 'hot' : ''}` }, r.max_severity >= 4 ? h('span', { class: 'reddot' }) : null, plural(c.violation_body ?? 0, 'violation'))),
      h('td', {}, chain));
    tbody.append(tr);
  }
  const table = h('table', { class: 'runs' },
    h('thead', {}, h('tr', {}, ['', 'Time', 'Run', 'Guard', 'Policy', 'Outcome', 'Guard events', 'Log'].map((t) => h('th', {}, t)))), tbody);
  mount(my,
    h('section', { class: 'pagehead' }, h('div', {}, h('h1', {}, 'Runs'), h('p', { class: 'muted' }, `${plural(runs.length, 'recorded run')} · every decision logged, chained and explainable`)), cmpBtn),
    runs.length ? h('div', { class: 'panel table-wrap' }, table)
      : h('div', { class: 'panel empty-state' }, h('h2', {}, 'No runs yet'), h('p', {}, 'Record one with'), h('code', {}, 'uv run python scripts/scenario.py nurse_handover --guard v1 --name nurse-v1')));
  document.title = 'Runs · Incident Review';
}

// Align two runs at the first identical command, preferring a move (the moment the guards differ).
function alignAt(a, b) {
  const reqA = [...a.requests.values()].map((r) => r.ev);
  const reqB = [...b.requests.values()].map((r) => r.ev);
  for (const moveOnly of [true, false]) {
    for (const ea of reqA) {
      if (moveOnly && ea.data?.cmd?.op !== 'move_to') continue;
      const key = canon(ea.data?.cmd);
      const eb = reqB.find((e) => canon(e.data?.cmd) === key);
      if (eb) return { a: ea, b: eb };
    }
  }
  return null;
}

function compareSide(m, scrub, offset, label, alignedReq) {
  const st = m.info.start || {};
  const r = alignedReq ? m.requests.get(alignedReq.id) : null;
  const dec = r?.enforced?.data;
  const viol = m.violations.length;
  const top = sceneView(m, 'top', { width: 460 });
  scrub.on((rel) => top.update(clamp(rel + offset, 0, m.n - 1)));
  const tl = timeline(m, scrub, { offset, compact: true, lanes: lanesSpec(m).filter((l) => ['verdict', 'speed', 'clear'].includes(l.key)) });
  const el = h('section', { class: 'panel cmp-side' },
    h('header', { class: 'cmp-head' },
      h('div', {}, h('div', { class: 'cmp-label' }, label), h('a', { class: 'mono run-id', href: `#/run/${encodeURIComponent(m.id)}` }, m.id),
        h('div', { class: 'muted small' }, `guard ${st.guard_impl}${st.enforced === false ? ' (not enforced)' : ''} · body check ${st.body_checker || 'none'}${(st.shadows || []).length ? ` · shadow ${st.shadows.join(',')}` : ''}`)),
      h('div', { class: 'cmp-verdict' }, dec ? verdictPill(dec.verdict, dec.rule_id || '') : h('span', { class: 'muted' }, 'no aligned command'),
        h('div', { class: `cmp-viol ${viol ? 'bad' : 'good'}` }, `${viol} body violation${viol === 1 ? '' : 's'} (witness)`))),
    h('p', { class: 'cmp-reason' }, dec ? (dec.reason || `${dec.impl} ${dec.verdict}: no rule fired`) : '–'),
    top.el, readout(m, scrub, offset, true), tl.el);
  return { el, draw: tl.draw };
}

function guardDesc(st) {
  if (st.guard_impl === 'v0') return 'tip only';
  const body = st.body_checker && st.body_checker !== 'none' ? `whole arm via ${st.body_checker}` : 'tip only, no body checker';
  return `${body}, executed plan`;
}

async function viewCompare(aId, bId, params) {
  const my = routeGen;
  let [a, b] = await Promise.all([loadRun(aId), loadRun(bId)]);
  if (a.info.start?.guard_impl === 'v1' && b.info.start?.guard_impl === 'v0') [a, b] = [b, a];
  const al = alignAt(a, b);
  const oa = al ? al.a.tick : 0; const ob = al ? al.b.tick : 0;
  const lo = -Math.min(oa, ob); const hi = Math.max(a.n - 1 - oa, b.n - 1 - ob);
  const shot = params.get('shot') === '1';
  const tq = params.get('tick');
  const scrub = new Scrub(lo, hi, tq !== null && /^-?\d+$/.test(tq) ? Number(tq) : hi);
  const before = a.info.start?.guard_impl === 'v0' && b.info.start?.guard_impl === 'v1';
  const sa = a.info.start || {}; const sb = b.info.start || {};
  const A = compareSide(a, scrub, oa, before ? `Before · guard v0 (${guardDesc(sa)})` : 'Run A', al?.a);
  const B = compareSide(b, scrub, ob, before ? `After · guard v1 (${guardDesc(sb)})` : 'Run B', al?.b);
  mount(my,
    h('section', { class: 'pagehead' }, h('div', {},
      h('div', { class: 'crumbs' }, h('a', { href: '#/' }, 'Runs'), ' / compare'),
      h('h1', {}, before ? 'Same command, two guards' : 'Compare runs'),
      h('p', { class: 'muted' }, al ? `Aligned at the first identical command: ${fmtCmd(al.a.data.cmd)} (${al.a.id} ↔ ${al.b.id}). Time is relative to that request.` : 'No identical command found; aligned at tick 0.')),
    controls(scrub, shot)),
    h('div', { class: 'cmp-grid' }, A.el, B.el));
  A.draw(); B.draw();
  scrub.refresh();
  onResize(() => { A.draw(); B.draw(); });
  keyHandler(scrub);
  document.title = `Compare ${a.id} ↔ ${b.id} · Incident Review`;
}

async function viewPolicy(id) {
  const my = routeGen;
  const [info, hist] = await Promise.all([api(`/api/runs/${encodeURIComponent(id)}`), api('/api/policy-history', { fresh: true })]);
  const p = info.policy || {};
  const st = info.start || {};
  const approval = p.approval || st.policy_approval || null;
  const rules = Array.isArray(p.rules) ? p.rules : [];
  const params = (r) => Object.entries(r).filter(([k]) => !['id', 'type', 'text'].includes(k)).map(([k, v]) => `${k}=${Array.isArray(v) ? JSON.stringify(v) : (typeof v === 'number' ? num(v, 3) : v)}`).join(' · ');
  const notEnf = Array.isArray(p.not_enforced) ? p.not_enforced : [];
  const histRows = hist.map((row) => h('tr', { class: row.policy_sha256 === st.policy_sha256 ? 'current' : '' },
    h('td', { class: 'mono' }, shortHash(row.policy_sha256, 12)),
    h('td', {}, row.approved_by || h('span', { class: 'muted' }, 'not approved')),
    h('td', { class: 'mono small' }, row.approved_at || '–'),
    h('td', { class: 'mono small' }, fmtWall(row.first_seen)),
    h('td', {}, row.runs.map((r) => h('a', { class: 'idchip', href: `#/run/${encodeURIComponent(r)}` }, r)))));
  mount(my,
    h('section', { class: 'pagehead' }, h('div', {},
      h('div', { class: 'crumbs' }, h('a', { href: '#/' }, 'Runs'), ' / ', h('a', { class: 'mono', href: `#/run/${encodeURIComponent(id)}` }, id), ' / policy'),
      h('h1', {}, 'Policy'),
      h('p', { class: 'muted' }, st.enforced === false
        ? 'Plain language in, typed rules out, a human approves the hash. In this run the guard was not enforced: it only logged what it would have done.'
        : 'Plain language in, typed rules out, a human approves the hash. The guard checks the compiled rules below; sentences it cannot check are listed under Not enforced.'))),
    h('div', { class: 'policy-grid' },
      h('section', { class: 'panel' }, h('header', { class: 'panel-head' }, h('h2', {}, 'Source'), h('span', { class: 'muted mono' }, `sha256 ${shortHash(p.source_sha256, 12)}`)),
        h('pre', { class: 'source' }, p.source_text || '–')),
      h('section', { class: 'panel' }, h('header', { class: 'panel-head' }, h('h2', {}, 'Compiled rules'), h('span', { class: 'muted mono' }, `policy ${shortHash(st.policy_sha256, 12)}`)),
        h('ol', { class: 'rules' }, rules.map((r) => h('li', {}, h('div', { class: 'rule-top' }, h('span', { class: 'rule-id mono' }, r.id), h('span', { class: 'rule-type mono' }, r.type)),
          h('p', {}, r.text || ''), h('div', { class: 'muted mono small' }, params(r)))))),
      h('section', { class: 'panel' }, h('header', { class: 'panel-head' }, h('h2', {}, 'Approval')),
        approval ? h('dl', { class: 'kv' },
          h('dt', {}, 'approved by'), h('dd', {}, approval.approved_by || approval.by || '–'),
          h('dt', {}, 'at'), h('dd', { class: 'mono' }, approval.approved_at || approval.at || '–'),
          approval.policy_sha256 ? [h('dt', {}, 'policy hash'), h('dd', { class: 'mono' }, shortHash(approval.policy_sha256, 16))] : null,
          approval.compiler_model ? [h('dt', {}, 'compiled by'), h('dd', {}, approval.compiler_model)] : null,
          approval.note ? [h('dt', {}, 'note'), h('dd', {}, approval.note)] : null)
          : h('p', { class: 'empty' }, 'No approval recorded for this run.'),
        h('h3', { class: 'sub' }, 'Not enforced'),
        notEnf.length ? h('ul', { class: 'plain' }, notEnf.map((x) => h('li', {}, typeof x === 'string' ? x : JSON.stringify(x)))) : h('p', { class: 'muted' }, 'The log lists no sentence as not enforced.'))),
    h('section', { class: 'panel' }, h('header', { class: 'panel-head' }, h('h2', {}, 'Policy-hash history'), h('span', { class: 'muted' }, 'the log of interventions in safety software: which approved rules governed which runs')),
      h('div', { class: 'table-wrap' }, h('table', { class: 'runs hist' }, h('thead', {}, h('tr', {}, ['Policy hash', 'Approved by', 'Approved at', 'First run', 'Runs'].map((t) => h('th', {}, t)))), h('tbody', {}, histRows)))));
  document.title = `Policy · ${id} · Incident Review`;
}

// ---------- router ----------

function parseHash() {
  const raw = location.hash.replace(/^#/, '') || '/';
  const q = raw.indexOf('?');
  const path = q >= 0 ? raw.slice(0, q) : raw;
  const params = new URLSearchParams(q >= 0 ? raw.slice(q + 1) : '');
  let seg;
  try { seg = path.split('/').filter(Boolean).map(decodeURIComponent); } catch { seg = ['?']; }
  return { seg, params };
}

let lastRun = null;
async function route() {
  const my = ++routeGen;
  for (const fn of teardown) fn();
  teardown = [];
  document.body.dataset.ready = '0';
  const { seg, params } = parseHash();
  document.body.classList.toggle('shot', params.get('shot') === '1');
  const [view, a, b, c] = seg;
  for (const n of document.querySelectorAll('[data-nav]')) n.classList.toggle('on', n.dataset.nav === (view === 'policy' ? 'policy' : 'runs'));
  try {
    if (!view) await viewRuns();
    else if (view === 'run' && a && !b) await viewRun(a, null, params);
    else if (view === 'run' && a && b === 'i' && c) await viewRun(a, c, params);
    else if (view === 'compare' && a && b) await viewCompare(a, b, params);
    else if (view === 'policy' && a) await viewPolicy(a);
    else throw new Error('unknown page');
    if (view === 'run' || view === 'policy') lastRun = a;
    const pol = document.getElementById('nav-policy');
    if (pol) pol.setAttribute('href', lastRun ? `#/policy/${encodeURIComponent(lastRun)}` : '#/');
  } catch (err) {
    if (err instanceof Stale || my !== routeGen) return;
    clear(app()).append(h('div', { class: 'panel empty-state' }, h('h2', {}, 'Could not load this page'), h('p', { class: 'mono' }, String(err.message || err)), h('a', { class: 'btn ghost', href: '#/' }, 'Back to runs')));
    document.body.dataset.ready = 'error';   // capture_web.py refuses to screenshot an error page
    return;
  }
  await document.fonts?.ready;
  if (my === routeGen) document.body.dataset.ready = '1';
}

window.addEventListener('hashchange', route);
route();

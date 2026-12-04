// Mirage dashboard — talks to /api/meta, /api/result, /api/sample, /api/generate, /api/reset, /api/sweep.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];

const LINE_COLORS = {
  fidelity_1way: '#3987e5', fidelity_2way: '#a78bfa',
  utility_accuracy: '#2fb344', singling_out: '#d03b3b', linkage_match: '#fab219',
};
const LINE_LABELS = {
  fidelity_1way: '1-way fidelity (TVD, lower is better)', fidelity_2way: '2-way fidelity (TVD, lower is better)',
  utility_accuracy: 'utility accuracy (TSTR)', singling_out: 'singling-out exposed rate', linkage_match: 'linkage match rate',
};

const state = {
  meta: null, result: null, sample: { real: [], synth: [] }, sweep: null, sweepComputing: false,
  epsilon: 1.0, seed: 1, sweepSeeds: 6, tab: 'generate', busy: false,
};

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || res.statusText);
  }
  return res.json();
}

function toast(msg, bad = false) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.remove('hidden');
  t.classList.toggle('bad', bad);
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add('hidden'), 3200);
}

const pct = x => (x == null ? '—' : (x * 100).toFixed(1) + '%');
const num = (x, d = 4) => (x == null ? '—' : Number(x).toFixed(d));
const esc = s => String(s).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

async function loadSamples() {
  state.sample.real = await api('/api/sample?which=real&limit=10');
  state.sample.synth = state.result ? await api('/api/sample?which=synth&limit=10') : [];
}

async function pollSweep() {
  const r = await api('/api/sweep');
  state.sweep = r.sweep;
  state.sweepComputing = r.computing;
  if (r.computing) {
    setTimeout(async () => { await pollSweep(); if (state.tab === 'tradeoff') renderView(); }, 2500);
  }
}

async function loadAll() {
  state.meta = await api('/api/meta');
  try { state.result = await api('/api/result'); state.epsilon = state.result.epsilon_requested; } catch { state.result = null; }
  await loadSamples();
  await pollSweep();
  renderView();
}

async function doGenerate(epsilon, seed) {
  state.busy = true; renderView();
  try {
    state.result = await api('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ epsilon, seed }) });
    state.epsilon = epsilon; state.seed = seed;
    await loadSamples();
    toast(`generated at ε=${epsilon}`);
  } catch (e) { toast(e.message, true); }
  state.busy = false; renderView();
}

async function doReset(seed) {
  state.busy = true; renderView();
  try {
    await api('/api/reset?seed=' + seed, { method: 'POST' });
    state.meta = await api('/api/meta');
    state.result = await api('/api/result');
    state.epsilon = state.result.epsilon_requested; state.seed = seed;
    await loadSamples();
    toast(`reset to seed ${seed}`);
  } catch (e) { toast(e.message, true); }
  state.busy = false; renderView();
}

async function doSweep(nSeeds) {
  state.sweepComputing = true; renderView();
  try {
    state.sweep = await api('/api/sweep?n_seeds=' + nSeeds, { method: 'POST' });
    toast(`sweep done (${nSeeds} seeds)`);
  } catch (e) { toast(e.message, true); }
  state.sweepComputing = false; renderView();
}

// ---------- tab bodies ----------

function rowTable(rows, cols) {
  if (!rows.length) return '<p class="muted small">no rows yet</p>';
  const head = cols.map(c => `<th>${esc(c)}</th>`).join('');
  const body = rows.map(r => `<tr>${cols.map(c => `<td class="cell">${esc(r[c])}</td>`).join('')}</tr>`).join('');
  return `<div class="scroll rowtable"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function viewGenerate() {
  const m = state.meta, r = state.result, presets = m.epsilon_presets;
  const chips = presets.map(e => `<button class="sm" data-act="preset" data-eps="${e}">${e}</button>`).join(' ');
  const tiles = r ? `
    <div class="tiles">
      <div class="tile"><div class="v">${num(r.epsilon_total, 2)}</div><div class="l">ε actually spent</div></div>
      <div class="tile"><div class="v">${num(r.fidelity.mean_one_way)}</div><div class="l">mean 1-way TVD</div></div>
      <div class="tile"><div class="v">${num(r.fidelity.mean_two_way)}</div><div class="l">mean 2-way TVD</div></div>
      <div class="tile"><div class="v">${pct(r.utility.accuracy)}</div><div class="l">TSTR accuracy (ceiling ${pct(r.baseline_accuracy)})</div></div>
      <div class="tile"><div class="v">${pct(r.privacy.singling_out.exposed_rate)}</div><div class="l">unique real rows exposed</div></div>
    </div>` : '<p class="muted">nothing generated yet — press Generate.</p>';
  return `
    <div class="panel">
      <h2>Generate a DP synthetic release</h2>
      <p class="lede">Pick a total privacy budget ε. It is split 1:2 between the first column's 1-way marginal and the
        ${m.columns.length - 1} chain-edge 2-way marginals (which carry the correlations, so they get the bigger share) — see <a data-tab="how">How it works</a>.</p>
      <div class="epsrow">
        <label>Total epsilon (ε)<input type="number" id="eps-input" min="0.01" max="1000" step="0.01" value="${state.epsilon}"></label>
        <label>Quick presets<span>${chips}</span></label>
        <label>Seed<input type="number" id="seed-input" min="0" max="999999" step="1" value="${state.seed}"></label>
        <label>&nbsp;<button class="primary" id="btn-generate" ${state.busy ? 'disabled' : ''}>${state.busy ? 'Generating…' : 'Generate'}</button></label>
        <label>&nbsp;<button class="ghost" id="btn-reset" ${state.busy ? 'disabled' : ''}>New real data (reset)</button></label>
      </div>
      ${r ? `<div class="budgetline">1-way ε ≈ ${num(state.epsilon / 3, 3)} · 2-way ε ≈ ${num(state.epsilon * 2 / 3, 3)} total across ${m.columns.length - 1} chain edges</div>` : ''}
    </div>
    ${tiles}
    <div class="samplewrap">
      <div class="panel"><h3>Real data (sample of ${state.sample.real.length})</h3>${rowTable(state.sample.real, m.columns)}</div>
      <div class="panel"><h3>Synthetic data (sample of ${state.sample.synth.length})</h3>${rowTable(state.sample.synth, m.columns)}</div>
    </div>`;
}

function viewFidelity() {
  const r = state.result;
  if (!r) return '<div class="panel"><p class="muted">generate a release first.</p></div>';
  const chain = Object.keys(r.fidelity.one_way_tvd);
  const ones = Object.entries(r.fidelity.one_way_tvd).map(([c, v]) => `
    <div class="tvdrow"><span>${esc(c)}</span><div class="tvdbar"><i style="width:${Math.min(v / 0.4, 1) * 100}%"></i></div><span class="mono">${num(v)}</span></div>`).join('');
  const pairs = Object.entries(r.fidelity.two_way_tvd).map(([c, v]) => `
    <div class="edgerow"><span>${esc(c)}</span><div class="tvdbar"><i style="width:${Math.min(v / 0.6, 1) * 100}%"></i></div><span class="mono">${num(v)}</span></div>`).join('');
  const chainviz = chain.map((c, i) => `<span class="node">${esc(c)}</span>${i < chain.length - 1 ? '<span class="ar">→</span>' : ''}`).join('');
  return `
    <div class="panel">
      <h2>Fidelity — do the shapes match?</h2>
      <p class="lede">Total variation distance between the real and synthetic distribution of each column (1-way) and each
        chain edge (2-way), measured against noised Laplace marginals. 0 = identical, 1 = no shared mass.</p>
      <div class="chainviz">${chainviz}</div>
      <div class="dpnote">The chain order above is <b>fixed</b>, not learned from the data — learning a dependency
        structure (as PrivBayes does) would itself cost privacy budget. This project spends it only on the marginals.</div>
    </div>
    <div class="split2">
      <div class="panel"><h3>1-way marginals (mean ${num(r.fidelity.mean_one_way)})</h3>${ones}</div>
      <div class="panel"><h3>2-way chain edges (mean ${num(r.fidelity.mean_two_way)})</h3>${pairs}</div>
    </div>`;
}

function viewUtility() {
  const r = state.result;
  if (!r) return '<div class="panel"><p class="muted">generate a release first.</p></div>';
  const ceil = r.baseline_accuracy, acc = r.utility.accuracy;
  return `
    <div class="panel">
      <h2>Utility — train on synthetic, test on real</h2>
      <p class="lede">A logistic regression trained on the synthetic data, then scored against a real, held-out test
        set (TSTR). Compared against the ceiling: the same classifier trained directly on real data (TRTR).</p>
      <div class="utilbars">
        <span>TSTR accuracy</span><div class="utilbar"><i class="ceil" style="width:${ceil * 100}%"></i><i class="fill" style="width:${acc * 100}%"></i></div><span class="mono">${pct(acc)}</span>
        <span>TRTR ceiling</span><div class="utilbar"><i class="fill" style="width:${ceil * 100}%;background:var(--text-muted)"></i></div><span class="mono">${pct(ceil)}</span>
      </div>
      <div class="tiles">
        <div class="tile"><div class="v">${num(r.utility.loss)}</div><div class="l">log loss (synthetic-trained model)</div></div>
        <div class="tile"><div class="v">${pct(ceil - acc >= 0 ? ceil - acc : 0)}</div><div class="l">utility gap vs. real-trained ceiling</div></div>
      </div>
      <div class="dpnote">The gap at any single ε is one seed's draw — see the <a data-tab="tradeoff">Trade-off</a> tab for
        the multi-seed picture, including why the gap plateaus rather than closing to zero as ε grows.</div>
    </div>`;
}

function viewAttack() {
  const r = state.result;
  if (!r) return '<div class="panel"><p class="muted">generate a release first.</p></div>';
  const lk = r.privacy.linkage, so = r.privacy.singling_out;
  return `
    <div class="panel">
      <h2>Privacy attack — against this release's own output</h2>
      <p class="lede">The Laplace mechanism gives a provable noise bound on each marginal; it says nothing about
        what the resulting synthetic table actually exposes. These two attacks run against the synthetic rows just generated.</p>
    </div>
    <div class="privcards">
      <div class="privcard">
        <h3>Linkage (exact row match)</h3>
        <div class="big">${pct(lk.match_rate)}</div><div class="lbl">of real rows have an exact match in the synthetic table</div>
        <div class="note muted small">chance floor if the synthesizer only reproduced independent marginals: ${pct(lk.chance_rate)}</div>
        <div class="note small">${lk.match_rate <= lk.chance_rate * 1.3 ? 'Close to the chance floor — most matches here are harmless common-combination collisions, not re-identification.' : 'Above the chance floor — the synthetic table is reproducing more than independent marginals.'}</div>
      </div>
      <div class="privcard">
        <h3>Singling out (unique real rows)</h3>
        <div class="big">${pct(so.exposed_rate)}</div><div class="lbl">of the ${so.n_unique_real} uniquely-identifying real rows (of ${so.n_real}) reappear in the synthetic table</div>
        <div class="note small">This is the more meaningful number: a unique combination is a fact about one specific
          person, not a coincidence with a common combination. It should rise with ε and fall as ε shrinks.</div>
      </div>
    </div>`;
}

function sweepSVG(sweep) {
  const W = 760, H = 320, PAD = { l: 46, r: 14, t: 14, b: 32 };
  const pts = sweep.points;
  const xs = pts.map(p => Math.log10(p.epsilon_total));
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const xOf = x => PAD.l + (x - xmin) / (xmax - xmin) * (W - PAD.l - PAD.r);
  const yOf = y => PAD.t + (1 - y) * (H - PAD.t - PAD.b);
  const keys = ['fidelity_1way', 'fidelity_2way', 'utility_accuracy', 'singling_out', 'linkage_match'];
  let svg = '';
  for (let gy = 0; gy <= 1; gy += 0.25) {
    svg += `<line x1="${PAD.l}" y1="${yOf(gy)}" x2="${W - PAD.r}" y2="${yOf(gy)}" stroke="var(--border)" stroke-width="1"/>`;
    svg += `<text class="axislabel" x="4" y="${yOf(gy) + 4}">${gy.toFixed(2)}</text>`;
  }
  pts.forEach(p => svg += `<text class="axislabel" x="${xOf(Math.log10(p.epsilon_total)) - 10}" y="${H - 8}">${p.epsilon_total}</text>`);
  svg += `<line x1="${PAD.l}" y1="${yOf(sweep.baseline_accuracy)}" x2="${W - PAD.r}" y2="${yOf(sweep.baseline_accuracy)}" stroke="var(--text-muted)" stroke-width="1.5" stroke-dasharray="4 3"/>`;
  keys.forEach(k => {
    const vals = pts.map(p => p[k] && p[k].mean);
    if (vals.some(v => v == null)) return;
    const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(xs[i]).toFixed(1)},${yOf(vals[i]).toFixed(1)}`).join(' ');
    svg += `<path d="${d}" fill="none" stroke="${LINE_COLORS[k]}" stroke-width="2.2"/>`;
    pts.forEach((p, i) => svg += `<circle cx="${xOf(xs[i]).toFixed(1)}" cy="${yOf(vals[i]).toFixed(1)}" r="3" fill="${LINE_COLORS[k]}"/>`);
  });
  return `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">${svg}</svg>`;
}

function viewTradeoff() {
  const s = state.sweep;
  const legend = Object.entries(LINE_LABELS).map(([k, l]) => `<span><i style="background:${LINE_COLORS[k]}"></i>${l}</span>`).join('');
  const controls = `
    <div class="epsrow">
      <label>Seeds per epsilon<input type="number" id="sweep-seeds" min="2" max="30" step="1" value="${state.sweepSeeds}"></label>
      <label>&nbsp;<button class="primary" id="btn-sweep" ${state.sweepComputing ? 'disabled' : ''}>${state.sweepComputing ? 'Running…' : 'Run sweep'}</button></label>
    </div>`;
  if (!s) return `<div class="panel"><h2>Privacy-utility trade-off</h2>${controls}<p class="muted">${state.sweepComputing ? 'computing the startup sweep…' : 'no sweep yet.'}</p></div>`;
  return `
    <div class="panel">
      <h2>Privacy-utility trade-off across ε (${s.n_seeds} seeds each)</h2>
      <p class="lede">x-axis is log(ε). Dashed grey line is the TRTR ceiling (${pct(s.baseline_accuracy)}) — the
        accuracy a classifier gets training on real data directly, which TSTR utility never needs to exceed.</p>
      ${controls}
    </div>
    <div class="sweepchart">${sweepSVG(s)}<div class="sweeplegend">${legend}</div></div>`;
}

function viewHow() {
  return `
    <div class="panel prose">
      <h2>How Mirage works</h2>
      <h3>1. Noise the marginals</h3>
      <p>Every column gets a 1-way histogram; every adjacent pair in a fixed chain gets a 2-way histogram. Each
      histogram's counts get independent Laplace noise, scale 1/ε<sub>edge</sub>. Releasing a full count vector
      (every bin at once) has L1-sensitivity exactly 1 under "add or remove one row" — removing a row only ever
      moves one count by 1 — so this is the correct, not approximate, sensitivity analysis for this release shape.</p>
      <h3>2. Spend the budget 1:2, not evenly</h3>
      <p>Total ε splits into a third for the first column's 1-way marginal and two-thirds for the five chain-edge
      2-way marginals, split evenly across those five edges. The 2-way marginals are what let the generator
      reproduce correlations between columns — the single 1-way marginal only ever describes the first column
      in isolation, so it gets the smaller share.</p>
      <h3>3. Sample via a fixed chain, not a learned one</h3>
      <p>The column order (age → region → employment → income → credit → defaulted) is fixed in code, not learned
      from the data the way PrivBayes learns a Bayesian network structure. Learning that structure from real data
      would itself consume privacy budget this project chooses not to spend, at the cost of a lower utility
      ceiling than a learned structure could reach — see the Trade-off tab's plateau.</p>
      <h3>4. Score it honestly, on three different axes</h3>
      <p><b>Fidelity</b> (do the shapes match — TVD against the noisy marginals), <b>utility</b> (is it still useful
      for the actual downstream task — TSTR vs. the TRTR ceiling), and <b>privacy</b> (what does the released table
      itself expose — a linkage attack, and the more meaningful singling-out attack against real rows that are
      unique to begin with). A DP guarantee on the mechanism says nothing about any one of these three on its own.</p>
    </div>`;
}

const VIEWS = { generate: viewGenerate, fidelity: viewFidelity, utility: viewUtility, attack: viewAttack, tradeoff: viewTradeoff, how: viewHow };

function renderView() {
  $$('#tabs button').forEach(b => b.classList.toggle('active', b.dataset.tab === state.tab));
  $('#view').innerHTML = VIEWS[state.tab]();
  $('#wschip').textContent = state.meta ? `${state.meta.n_rows} rows · seed ${state.meta.seed} · v${state.meta.version}` : '';
}

function switchTab(tab) { state.tab = tab; renderView(); }

$('#tabs').addEventListener('click', e => {
  const b = e.target.closest('button[data-tab]');
  if (b) switchTab(b.dataset.tab);
});

$('#view').addEventListener('click', e => {
  const a = e.target.closest('a[data-tab]'); if (a) { switchTab(a.dataset.tab); return; }
  const preset = e.target.closest('button[data-act="preset"]');
  if (preset) { $('#eps-input').value = preset.dataset.eps; return; }
  if (e.target.id === 'btn-generate') { doGenerate(parseFloat($('#eps-input').value), parseInt($('#seed-input').value, 10)); return; }
  if (e.target.id === 'btn-reset') { doReset(parseInt($('#seed-input').value, 10) + 1); return; }
  if (e.target.id === 'btn-sweep') { state.sweepSeeds = parseInt($('#sweep-seeds').value, 10); doSweep(state.sweepSeeds); return; }
});

loadAll().catch(e => toast('load failed: ' + e.message, true));

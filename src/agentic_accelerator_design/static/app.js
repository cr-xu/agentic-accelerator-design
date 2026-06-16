const state = {
  runId: null,
  sseSource: null,
  lastPrompt: '',
  mode: 'edit',
};

const STEPS = [
  'step-prompt', 'step-parser', 'step-confirm',
  'step-planner', 'step-sim', 'step-optimizer', 'step-reporter',
];

const SECTIONS = [
  'sec-prompt', 'sec-requirements', 'sec-lattice',
  'sec-optimization', 'sec-results',
];

function showSection(id) {
  document.getElementById(id).classList.add('visible');
  document.getElementById(id).classList.remove('hidden');
}

function hideSection(id) {
  document.getElementById(id).classList.remove('visible');
  document.getElementById(id).classList.add('hidden');
}

function stepRunning(id) { _stepClass(id, 'running'); }
function stepDone(id)    { _stepClass(id, 'done'); }
function stepError(id)   { _stepClass(id, 'error'); }
function stepReset(id)   { _stepClass(id, ''); }

function _stepClass(id, cls) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = 'pipe-step' + (cls ? ' ' + cls : '');
}

const THINKING_VERBS = [
  'Thinking', 'Pondering', 'Cogitating', 'Reasoning', 'Reflecting',
  'Considering', 'Brainstorming', 'Computing', 'Deliberating', 'Musing',
  'Contemplating', 'Analyzing', 'Evaluating', 'Processing', 'Mulling',
  'Crunching', 'Tracking beams', 'Tuning quads', 'Solving Twiss',
];

let _thinkingInterval = null;

function showThinking() {
  document.querySelectorAll('.thinking-indicator').forEach(el => el.classList.remove('hidden'));
  _cycleThinkingWord();
  if (_thinkingInterval) clearInterval(_thinkingInterval);
  _thinkingInterval = setInterval(_cycleThinkingWord, 2500);
}

function hideThinking() {
  document.querySelectorAll('.thinking-indicator').forEach(el => el.classList.add('hidden'));
  if (_thinkingInterval) {
    clearInterval(_thinkingInterval);
    _thinkingInterval = null;
  }
}

function _cycleThinkingWord() {
  const verb = THINKING_VERBS[Math.floor(Math.random() * THINKING_VERBS.length)];
  document.querySelectorAll('.thinking-word').forEach(el => el.textContent = verb);
}

function showError(msg) {
  document.getElementById('error-msg').textContent = msg;
  document.getElementById('error-banner').classList.remove('hidden');
}

function clearError() {
  document.getElementById('error-banner').classList.add('hidden');
}

function setRunning(running) {
  document.getElementById('btn-run').disabled = running;
  document.getElementById('btn-stop').disabled = !running;
  document.getElementById('btn-example').classList.toggle('hidden', running);
  document.getElementById('btn-edit').classList.toggle('hidden', !running);
}

function setPromptLocked(locked) {
  document.getElementById('prompt-input').readOnly = locked;
}

function toggleRunsPanel() {
  const panel = document.getElementById('runs-panel');
  const opening = panel.classList.contains('hidden');
  panel.classList.toggle('hidden');
  if (opening) fetchRuns();
}

async function fetchRuns() {
  try {
    const res = await fetch('/api/runs');
    populateRunsTable(await res.json());
  } catch {
    console.error('Failed to load past runs.');
  }
}

function populateRunsTable(runs) {
  const tbody = document.getElementById('runs-table-body');
  if (!runs.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="runs-empty">No past runs found.</td></tr>';
    return;
  }
  tbody.innerHTML = runs.map(r => {
    const badge = r.status === 'success'
      ? '<span class="badge badge-success">Success</span>'
      : '<span class="badge badge-failure">Failure</span>';
    const loss = r.best_loss != null ? r.best_loss.toFixed(4) : '—';
    return `<tr data-run-id="${r.id}">
      <td>${r.name || r.id}</td>
      <td>${badge}</td>
      <td>${loss}</td>
      <td>${r.date || '—'}</td>
    </tr>`;
  }).join('');

  tbody.querySelectorAll('tr[data-run-id]').forEach(row => {
    row.addEventListener('click', () => loadRun(row.dataset.runId));
  });
}

async function loadRun(runId) {
  try {
    const res = await fetch(`/api/run/${runId}`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    toggleRunsPanel();
    console.log('Loaded run:', data);
  } catch {
    showError('Could not load run.');
  }
}

async function startRun() {
  const prompt = document.getElementById('prompt-input').value.trim();
  if (!prompt) return;
  state.lastPrompt = prompt;
  clearError();
  setRunning(true);
  setPromptLocked(true);
  stepRunning('step-prompt');

  try {
    const res = await fetch('/api/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt }),
    });
    if (!res.ok) throw new Error(await res.text());
    state.runId = (await res.json()).run_id;
    connectSSE(state.runId);
  } catch (e) {
    showError(e.message || 'Failed to start run.');
    onPipelineEnd();
  }
}

async function stopRun() {
  if (!state.runId) return;
  await fetch('/api/stop', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ run_id: state.runId }),
  });
}

function applyMode() {
  const editing = state.mode === 'edit';
  const done = state.mode === 'done';
  document.getElementById('btn-confirm').classList.toggle('hidden', !editing);
  document.getElementById('btn-edit-parsed').classList.toggle('hidden', editing);
  document.getElementById('btn-scrap').classList.toggle('hidden', done);
  document
    .querySelectorAll('#requirements-body input, #requirements-body select, #requirements-body textarea')
    .forEach(el => { el.disabled = !editing; });
}

async function editParsed() {
  if (state.sseSource) {
    state.sseSource.close();
    state.sseSource = null;
  }
  const runId = state.runId;
  state.runId = null;
  if (runId) {
    await fetch('/api/stop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id: runId }),
    });
  }
  setRunning(false);
  hideThinking();
  hideSection('sec-lattice');
  stepReset('step-confirm');
  stepReset('step-planner');
  state.mode = 'edit';
  applyMode();
}

async function confirmRun() {
  clearError();
  state.mode = 'run';
  applyMode();
  setRunning(true);
  stepDone('step-parser');
  stepRunning('step-confirm');

  try {
    const res = await fetch('/api/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt: state.lastPrompt, requirements: collectEdits() }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Confirm failed (HTTP ${res.status})`);
    }
    state.runId = (await res.json()).run_id;
    connectSSE(state.runId);
  } catch (e) {
    showError(e.message || 'Failed to confirm.');
    setRunning(false);
    state.mode = 'edit';
    applyMode();
  }
}

async function scrapRun() {
  if (state.runId) {
    await stopRun();
    return;
  }
  resetUI();
  document.getElementById('prompt-input').value = state.lastPrompt;
}

function resetUI() {
  if (state.sseSource) {
    state.sseSource.close();
    state.sseSource = null;
  }
  state.runId = null;
  setRunning(false);
  setPromptLocked(false);
  clearError();
  hideThinking();
  state.mode = 'edit';
  applyMode();
  STEPS.forEach(stepReset);
  SECTIONS.forEach(s => s === 'sec-prompt' ? showSection(s) : hideSection(s));
  stepRunning('step-prompt');
}

function onPipelineEnd() {
  if (state.sseSource) {
    state.sseSource.close();
    state.sseSource = null;
  }
  state.runId = null;
  setRunning(false);
  setPromptLocked(false);
  hideThinking();
}

function connectSSE(runId) {
  if (state.sseSource) state.sseSource.close();
  const src = new EventSource(`/api/events?run_id=${encodeURIComponent(runId)}`);
  state.sseSource = src;

  src.addEventListener('step', e => {
    const { step, status } = JSON.parse(e.data);
    if (status === 'running') stepRunning(step);
    else if (status === 'done') stepDone(step);
    else if (status === 'error') stepError(step);
    if (step === 'step-confirm' && status === 'done') {
      state.mode = 'run';
      applyMode();
    }
  });

  src.addEventListener('thinking', e => {
    JSON.parse(e.data).active ? showThinking() : hideThinking();
  });

  src.addEventListener('section', e => {
    showSection(JSON.parse(e.data).id);
  });

  src.addEventListener('requirements', e => {
    renderRequirements(JSON.parse(e.data));
    setPromptLocked(false);
    applyMode();
    document.getElementById('btn-edit').classList.add('hidden');
  });

  src.addEventListener('lattice', e => {
    renderLattice(JSON.parse(e.data));
  });

  src.addEventListener('restart', e => {
    const data = JSON.parse(e.data);
    resetUI();
    document.getElementById('prompt-input').value = data.prompt || state.lastPrompt;
  });

  src.addEventListener('error_msg', e => {
    showError(JSON.parse(e.data).message || 'An error occurred.');
    onPipelineEnd();
  });

  src.addEventListener('done', () => {
    if (state.mode === 'run') {
      state.mode = 'done';
      applyMode();
    }
    onPipelineEnd();
  });

  src.onerror = () => {
    if (state.runId) showError('Connection to server lost.');
    onPipelineEnd();
  };
}

const UNIT_PRESETS = {
  energy: [
    { label: 'eV',  scale: 1 },
    { label: 'keV', scale: 1e3 },
    { label: 'MeV', scale: 1e6 },
    { label: 'GeV', scale: 1e9 },
    { label: 'TeV', scale: 1e12 },
  ],
  charge: [
    { label: 'C',  scale: 1 },
    { label: 'nC', scale: 1e-9 },
    { label: 'pC', scale: 1e-12 },
  ],
  bunchLength: [
    { label: 'm',  scale: 1 },
    { label: 'mm', scale: 1e-3 },
    { label: 'μm', scale: 1e-6 },
  ],
  emittance: [
    { label: 'm·rad',  scale: 1 },
    { label: 'μm·rad', scale: 1e-6 },
    { label: 'nm·rad', scale: 1e-9 },
  ],
  beta: [
    { label: 'm',  scale: 1 },
    { label: 'cm', scale: 1e-2 },
    { label: 'mm', scale: 1e-3 },
  ],
};

const FIELD_UNITS = {
  'beam.energy_eV': 'energy',
  'beam.bunch_charge_C': 'charge',
  'beam.bunch_length_m': 'bunchLength',
  'beam.emittance_x_normalized_m_rad': 'emittance',
  'beam.emittance_y_normalized_m_rad': 'emittance',
  'beam.twiss_x.beta_m': 'beta',
  'beam.twiss_y.beta_m': 'beta',
  'beam.twiss_x.dispersion_m': 'beta',
  'beam.twiss_y.dispersion_m': 'beta',
  'target.beta_x_m': 'beta',
  'target.beta_y_m': 'beta',
  'target.dispersion_x_m': 'beta',
  'target.dispersion_y_m': 'beta',
};

const REQ = '<span class="req-required" title="required">*</span>';

function pickUnit(valueSI, units) {
  if (valueSI == null || valueSI === 0) return units[0];
  const abs = Math.abs(valueSI);
  const desc = [...units].sort((a, b) => b.scale - a.scale);
  for (const u of desc) {
    if (abs / u.scale >= 1) return u;
  }
  return desc[desc.length - 1];
}

function renderRequirements(reqs) {
  const body = document.getElementById('requirements-body');
  const beam = reqs.beam || {};
  const tx = beam.twiss_x || {};
  const ty = beam.twiss_y || {};
  const target = reqs.target || {};
  const notes = reqs.notes || {};

  // Optional flag fades unfilled fields; user can still click in to edit.
  const num = (path, value, opt = false) => {
    const preset = FIELD_UNITS[path] ? UNIT_PRESETS[FIELD_UNITS[path]] : null;
    const isEmpty = value == null;
    const cls = (opt && isEmpty) ? 'opt' : '';
    if (!preset) {
      return `<input data-path="${path}" data-type="number" type="number" step="any" value="${isEmpty ? '' : value}" class="${cls}">`;
    }
    const picked = pickUnit(value, preset);
    const displayed = isEmpty ? '' : value / picked.scale;
    const opts = preset
      .map(u => `<option value="${u.scale}"${u === picked ? ' selected' : ''}>${u.label}</option>`)
      .join('');
    return `<span class="num-with-unit"><input data-path="${path}" data-type="number" type="number" step="any" value="${displayed}" class="${cls}"><select data-unit-for="${path}" class="unit-select">${opts}</select></span>`;
  };
  const sel = (path, value, options) => {
    const opts = options.map(o => `<option value="${o}"${o === value ? ' selected' : ''}>${o}</option>`).join('');
    return `<select data-path="${path}" data-type="text">${opts}</select>`;
  };
  const notesBox = (path, value, label, placeholder) => `
    <section class="req-notes-section">
      <h5>${label}</h5>
      <textarea data-path="${path}" data-type="text" placeholder="${esc(placeholder)}">${esc(value ?? '')}</textarea>
    </section>
  `;

  body.innerHTML = `
    <input data-path="summary" data-type="text" class="req-summary-input" value="${esc(reqs.summary ?? '')}">
    <div class="req-grid">
      <section>
        <h4>Beam</h4>
        <dl>
          <dt>Particle</dt><dd>${sel('beam.particle', beam.particle || 'proton', ['proton', 'electron', 'positron'])}</dd>
          <dt>Energy${REQ}</dt><dd>${num('beam.energy_eV', beam.energy_eV)}</dd>
          <dt>σ_E / E</dt><dd>${num('beam.energy_spread', beam.energy_spread, true)}</dd>
          <dt>Bunch charge</dt><dd>${num('beam.bunch_charge_C', beam.bunch_charge_C, true)}</dd>
          <dt>σ_z</dt><dd>${num('beam.bunch_length_m', beam.bunch_length_m, true)}</dd>
          <dt>ε_x norm${REQ}</dt><dd>${num('beam.emittance_x_normalized_m_rad', beam.emittance_x_normalized_m_rad)}</dd>
          <dt>ε_y norm${REQ}</dt><dd>${num('beam.emittance_y_normalized_m_rad', beam.emittance_y_normalized_m_rad)}</dd>
        </dl>
      </section>
      <section>
        <h4>Twiss (incoming)</h4>
        <dl>
          <dt>β_x${REQ}</dt><dd>${num('beam.twiss_x.beta_m', tx.beta_m)}</dd>
          <dt>α_x</dt><dd>${num('beam.twiss_x.alpha', tx.alpha)}</dd>
          <dt>β_y${REQ}</dt><dd>${num('beam.twiss_y.beta_m', ty.beta_m)}</dd>
          <dt>α_y</dt><dd>${num('beam.twiss_y.alpha', ty.alpha)}</dd>
          <dt>η_x</dt><dd>${num('beam.twiss_x.dispersion_m', tx.dispersion_m, true)}</dd>
          <dt>η_y</dt><dd>${num('beam.twiss_y.dispersion_m', ty.dispersion_m, true)}</dd>
        </dl>
      </section>
      <section>
        <h4>Target</h4>
        <dl>
          <dt>β_x</dt><dd>${num('target.beta_x_m', target.beta_x_m, true)}</dd>
          <dt>α_x</dt><dd>${num('target.alpha_x', target.alpha_x, true)}</dd>
          <dt>β_y</dt><dd>${num('target.beta_y_m', target.beta_y_m, true)}</dd>
          <dt>α_y</dt><dd>${num('target.alpha_y', target.alpha_y, true)}</dd>
          <dt>η_x</dt><dd>${num('target.dispersion_x_m', target.dispersion_x_m, true)}</dd>
          <dt>η_y</dt><dd>${num('target.dispersion_y_m', target.dispersion_y_m, true)}</dd>
        </dl>
      </section>
    </div>
    <div class="req-notes">
      ${notesBox('notes.beam', notes.beam, 'Beam', 'Anything about the incoming beam that did not fit above — source, jitter, halo, etc.')}
      ${notesBox('notes.lattice', notes.lattice, 'Lattice', 'Topology hints, available space, magnet inventory, mechanical constraints.')}
      ${notesBox('notes.goal', notes.goal, 'Goal', 'What success looks like — e.g. "minimize ε_x growth" or "match β_x = 3 m". Leave Target empty if the goal is not a specific Twiss value.')}
    </div>
  `;
  setupUnitDropdowns();
}

function setupUnitDropdowns() {
  document.querySelectorAll('#requirements-body select[data-unit-for]').forEach(sel => {
    sel.dataset.currentScale = sel.value;
    sel.addEventListener('change', () => {
      const newScale = parseFloat(sel.value);
      const oldScale = parseFloat(sel.dataset.currentScale);
      const input = document.querySelector(
        `#requirements-body [data-path="${sel.dataset.unitFor}"]`,
      );
      if (input && input.value.trim() !== '') {
        const v = parseFloat(input.value);
        if (!Number.isNaN(v)) input.value = String(v * oldScale / newScale);
      }
      sel.dataset.currentScale = String(newScale);
    });
  });
}

const ELEMENT_CLASS = {
  drift: 'lat-drift',
  quadrupole: 'lat-quad',
  sextupole: 'lat-sext',
  octupole: 'lat-oct',
  dipole: 'lat-dipole',
  solenoid: 'lat-solenoid',
  cavity: 'lat-cavity',
  hcor: 'lat-corrector',
  vcor: 'lat-corrector',
  monitor: 'lat-monitor',
  marker: 'lat-marker',
};

const ELEMENT_LABEL = {
  drift: 'Drift', quadrupole: 'Quad', sextupole: 'Sext', octupole: 'Oct',
  dipole: 'Dipole', solenoid: 'Solenoid', cavity: 'Cavity',
  hcor: 'H-cor', vcor: 'V-cor', monitor: 'BPM', marker: 'Marker',
};

function elementKeyParam(el) {
  switch (el.kind) {
    case 'quadrupole': return `k1 = ${el.k1_1_per_m2} m⁻²`;
    case 'sextupole':  return `k2 = ${el.k2_1_per_m3} m⁻³`;
    case 'octupole':   return `k3 = ${el.k3_1_per_m4} m⁻⁴`;
    case 'dipole':     return `θ = ${(el.bend_angle_rad * 1000).toFixed(2)} mrad`;
    case 'solenoid':   return `k = ${el.k_1_per_m} m⁻¹`;
    case 'cavity':     return `${(el.voltage_V / 1e6).toFixed(2)} MV @ ${(el.frequency_Hz / 1e6).toFixed(1)} MHz`;
    case 'hcor':
    case 'vcor':       return `${(el.angle_rad * 1e6).toFixed(1)} μrad`;
    default:           return '—';
  }
}

function elementBlockClass(el) {
  if (el.kind === 'quadrupole') {
    return el.k1_1_per_m2 >= 0 ? 'lat-quad-f' : 'lat-quad-d';
  }
  return ELEMENT_CLASS[el.kind] || 'lat-drift';
}

function renderLattice(design) {
  const body = document.getElementById('lattice-diagram');
  const total = design.elements.reduce((s, e) => s + (e.length_m || 0), 0);

  const strip = design.elements.map(el => {
    const len = el.length_m || 0;
    const widthPct = total > 0 ? (len / total) * 100 : (100 / design.elements.length);
    const minPx = len === 0 ? 6 : 24;
    return `<div class="lat-elem ${elementBlockClass(el)}"
                 style="flex: ${len.toFixed(4)} 0 ${minPx}px; min-width: ${minPx}px;"
                 title="${esc(el.name)} · ${ELEMENT_LABEL[el.kind] || el.kind} · ${len} m · ${elementKeyParam(el)}">
              <span class="lat-elem-name">${esc(el.name)}</span>
            </div>`;
  }).join('');

  const rows = design.elements.map(el => `
    <tr>
      <td><code>${esc(el.name)}</code></td>
      <td><span class="lat-tag ${elementBlockClass(el)}">${ELEMENT_LABEL[el.kind] || el.kind}</span></td>
      <td>${(el.length_m || 0).toFixed(3)}</td>
      <td>${elementKeyParam(el)}</td>
    </tr>
  `).join('');

  body.innerHTML = `
    <div class="lat-header">
      <div class="lat-name">${esc(design.name || 'Lattice')}</div>
      <div class="lat-meta">
        ${design.elements.length} elements · total ${total.toFixed(3)} m
      </div>
    </div>
    ${design.description ? `<p class="lat-desc">${esc(design.description)}</p>` : ''}
    <div class="lat-strip">${strip}</div>
    <table class="lat-table">
      <thead><tr><th>Name</th><th>Kind</th><th>Length (m)</th><th>Key parameter</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function collectEdits() {
  const result = {};
  document.querySelectorAll('#requirements-body [data-path]').forEach(el => {
    const path = el.dataset.path;
    const type = el.dataset.type;
    if (type === 'bool') {
      setByPath(result, path, el.checked);
      return;
    }
    const raw = el.value.trim();
    if (raw === '') return;  // omit empty fields so Pydantic uses schema defaults
    if (type === 'number') {
      const num = parseFloat(raw);
      if (Number.isNaN(num)) return;
      const unitSel = document.querySelector(
        `#requirements-body [data-unit-for="${path}"]`,
      );
      const scale = unitSel ? parseFloat(unitSel.value) : 1;
      setByPath(result, path, num * scale);
    } else {
      setByPath(result, path, raw);
    }
  });
  return result;
}

function setByPath(obj, path, value) {
  const parts = path.split('.');
  let cur = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (cur[parts[i]] == null) cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = value;
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
}

function fmtEnergy(eV) {
  if (eV == null) return null;
  if (eV >= 1e9) return (eV / 1e9).toFixed(2) + ' GeV';
  if (eV >= 1e6) return (eV / 1e6).toFixed(2) + ' MeV';
  if (eV >= 1e3) return (eV / 1e3).toFixed(2) + ' keV';
  return eV + ' eV';
}

function fmtEmittance(e) {
  if (e == null) return null;
  if (e < 1e-6) return (e * 1e9).toFixed(2) + ' nm·rad';
  if (e < 1e-3) return (e * 1e6).toFixed(2) + ' μm·rad';
  return e + ' m·rad';
}

const EXAMPLE_PROMPTS = [
  'I need a FODO lattice to transport a 100 MeV proton beam with final beta functions matched to 3 m in both planes.',
  'Design a periodic FODO cell for a 1 GeV electron beam with chromaticity correction. Match β_x = 5 m and β_y = 2 m.',
  'Build an achromatic transport for a 250 MeV electron beam with 1 μm-rad normalized emittance. Total bend 30°, suppress dispersion at the exit.',
  'Bunch compression chicane for a 100 MeV electron beam, compressing σ_z from 1 mm to 100 μm. Match β = 4 m in both planes at exit.',
  'Triplet matching section for a 50 MeV proton beam: β_x = 8 m, α_x = -0.5, β_y = 4 m, α_y = 0.2 in. Match to β = 1 m, α = 0 in both planes.',
  'Periodic cell for a 3 GeV positron storage ring — FODO with sextupoles, normalized emittance 50 nm·rad in both planes.',
  'Quick FODO test: 200 MeV proton, β = 2 m in, target β = 3 m out, max |k1| = 5 m⁻².',
  'Quadrupole triplet for a 10 GeV proton beam, focus to β_x = β_y = 0.5 m for a fixed-target experiment.',
];

document.getElementById('btn-example').addEventListener('click', () => {
  const current = document.getElementById('prompt-input').value;
  const choices = EXAMPLE_PROMPTS.filter(p => p !== current);
  const prompt = choices[Math.floor(Math.random() * choices.length)];
  document.getElementById('prompt-input').value = prompt;
});

document.getElementById('btn-past-runs').addEventListener('click', toggleRunsPanel);
document.getElementById('btn-close-runs').addEventListener('click', toggleRunsPanel);
document.getElementById('btn-run').addEventListener('click', startRun);
document.getElementById('btn-stop').addEventListener('click', stopRun);
document.getElementById('btn-edit').addEventListener('click', stopRun);
document.getElementById('btn-new').addEventListener('click', resetUI);
document.getElementById('btn-edit-parsed').addEventListener('click', editParsed);
document.getElementById('btn-confirm').addEventListener('click', confirmRun);
document.getElementById('btn-scrap').addEventListener('click', scrapRun);

stepRunning('step-prompt');

const state = {
  runId: null,
  runMeta: null,     // {mode, autonomous, primary_backend, ...} — first event of every run
  runStartedAt: null, // wall-clock ms at connect time — feeds the activity time chip + run header elapsed
  sseSource: null,
  lastPrompt: '',
  lastLattice: null,
  lastSimulation: null,
  lastBestSolution: null,
  lastRequirements: null,
  mode: 'edit',
  optimizationProblem: null,
  optimizationResult: null,
  optimizationIterations: [],
  sparseIterations: [],
  sparseResult: null,
  sparseVerdict: null,
  retryHistory: [],
  winnerAttemptIndex: null,
  // Multi-stage orchestrator (step 3 commit 5). stages is a map
  // stage_id → {spec, status, result, iterations}. Legacy runs
  // (no stage_ids) leave this empty and sec-stages stays hidden.
  stages: {},
  stageOrder: [],
  // Fast-path upload paths — set by wireUploadInput handlers after
  // /api/upload returns; threaded into StartRequest by startRun.
  uploadedLatticePath: null,
  uploadedBeamPath: null,
};

const STEPS = [
  'step-prompt', 'step-parser',
  'step-planner', 'step-preeval', 'step-budget', 'step-optimizer', 'step-best', 'step-reporter',
];

const STEP_LABELS = {
  'step-prompt':    'Prompt',
  'step-parser':    'Requirements',
  'step-planner':   'Design',
  'step-preeval':   'Pre-eval',
  'step-budget':    'Budget',
  'step-optimizer': 'Optimize',
  'step-best':      'Best',
  'step-reporter':  'Report',
};

const STEP_TO_SECTION = {
  'step-prompt':    'sec-prompt',
  'step-parser':    'sec-requirements',
  'step-planner':   'sec-lattice',
  'step-preeval':   'sec-preeval',
  'step-budget':    'sec-opt-budget',
  'step-optimizer': 'sec-optimization',
  'step-best':      'sec-best-solution',
  'step-reporter':  'sec-results',
};

const SECTIONS = [
  'sec-prompt', 'sec-requirements',
  'sec-preeval', 'sec-retries', 'sec-lattice', 'sec-opt-budget', 'sec-stages', 'sec-optimization', 'sec-best-solution', 'sec-results',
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
  if (el) el.className = 'pipe-step' + (cls ? ' ' + cls : '');
  // Mirror onto the left-rail tree row so the vertical stepper stays in
  // sync with the horizontal pipeline bar. C4 added the tree; the mirror
  // is intentionally additive so existing pipe-step handling is unchanged.
  const twin = document.querySelector(`.tree-step[data-step-id="${id}"]`);
  if (twin) twin.className = 'tree-step' + (cls ? ' ' + cls : '');
}

// Fast-path: the server bypassed this step because the user supplied its
// input as a file. Grey the corresponding section, hide any action buttons
// the user would normally see, and inject a banner naming the source path.
function markStepSkipped(step, payload) {
  _stepClass(step, 'skipped');
  const sectionId = STEP_TO_SECTION[step];
  if (!sectionId) return;
  const section = document.getElementById(sectionId);
  if (!section) return;
  showSection(sectionId);
  section.classList.add('skipped');
  const card = section.querySelector('.card');
  if (card && !card.querySelector('.skipped-banner')) {
    const banner = document.createElement('div');
    banner.className = 'skipped-banner';
    const label = document.createElement('span');
    label.className = 'skipped-banner-label';
    label.textContent = 'Skipped';
    const reason = document.createElement('span');
    reason.textContent = payload.reason || 'input supplied by upload';
    banner.appendChild(label);
    banner.appendChild(reason);
    if (payload.path) {
      const path = document.createElement('span');
      path.className = 'skipped-banner-path';
      path.textContent = payload.path;
      banner.appendChild(path);
    }
    card.insertBefore(banner, card.firstChild);
  }
  // sec-requirements normally waits for the user to Confirm/Scrap — on the
  // fast path there is nothing to confirm, so hide those actions.
  const actions = section.querySelector('.card-actions');
  if (actions) actions.classList.add('hidden');
}

const STEP_TO_BODY = {
  'step-parser':   'requirements-body',
  'step-preeval':  'preeval-body',
  'step-reporter': 'results-body',
};

function showThinkingFor(step) {
  // Signal LLM activity on the pipeline pill by toggling a class that
  // triggers a subtle pulsing animation on the pill's border. Kept
  // width-neutral on purpose — an earlier design appended a spinner +
  // rotating verb inside the pill, which widened the pill enough to
  // cover the step name on narrower layouts.
  const pill = document.getElementById(step);
  if (pill) pill.classList.add('thinking');
  const twin = document.querySelector(`.tree-step[data-step-id="${step}"]`);
  if (twin) twin.classList.add('thinking');
}

function clearThinkingPlaceholders(step) {
  // Strip the pill's thinking class, plus sweep any legacy in-body
  // .thinking-placeholder spinners in case anything else still injects
  // them (defensive — nothing does today).
  if (step) {
    const pill = document.getElementById(step);
    if (pill) pill.classList.remove('thinking');
    const twin = document.querySelector(`.tree-step[data-step-id="${step}"]`);
    if (twin) twin.classList.remove('thinking');
    const bodyId = STEP_TO_BODY[step];
    const body = bodyId ? document.getElementById(bodyId) : null;
    if (body) body.querySelectorAll('.thinking-placeholder').forEach(el => el.remove());
  } else {
    document.querySelectorAll('.pipe-step.thinking, .tree-step.thinking').forEach(el => {
      el.classList.remove('thinking');
    });
    document.querySelectorAll('.thinking-placeholder').forEach(el => el.remove());
  }
}

function showError(msg) {
  document.getElementById('error-msg').textContent = msg;
  document.getElementById('error-banner').classList.remove('hidden');
}

function clearError() {
  document.getElementById('error-banner').classList.add('hidden');
}

// -----------------------------------------------------------------------
// Right-rail activity feed
// -----------------------------------------------------------------------
// Every SSE handler that produces user-visible activity calls pushActivity
// with a short human sentence in agent voice ("Judge decided to retry
// stage-2 — β_x still 4.2 m"). The feed is capped at ACTIVITY_MAX rows
// with FIFO eviction so a week-long run doesn't grow the DOM without
// bound; full history stays queryable via /api/run/{id}.
// -----------------------------------------------------------------------
// SSE reconnection + active-run persistence
// -----------------------------------------------------------------------
// A key HPC requirement: runs can span days or weeks. The user closes
// the browser, reopens it a week later, and expects to see the run
// still in progress. Two mechanisms:
//   1. localStorage stashes the active run id, so page load can auto-
//      reconnect to it.
//   2. On EventSource error, retry with exponential backoff instead of
//      declaring the run dead. Server-side Run.subscribe() replays the
//      full event history on reconnect, so every handler re-fires and
//      state re-derives deterministically.

const ACTIVE_RUN_LOCAL_KEY = 'aad.activeRunId';
const RECONNECT_DELAYS = [1000, 2000, 4000, 8000, 16000, 30000];
const MAX_RECONNECT_ATTEMPTS = 15;
const HEARTBEAT_STALL_MS = 45_000;
let _reconnectAttempt = 0;
let _reconnectTimer = null;
let _heartbeatStallTimer = null;

function _rememberActiveRun(runId) {
  try { localStorage.setItem(ACTIVE_RUN_LOCAL_KEY, runId); } catch { /* private mode */ }
}
function _forgetActiveRun() {
  try { localStorage.removeItem(ACTIVE_RUN_LOCAL_KEY); } catch { /* private mode */ }
}
function _readActiveRun() {
  try { return localStorage.getItem(ACTIVE_RUN_LOCAL_KEY); } catch { return null; }
}

function _resetReconnectState() {
  _reconnectAttempt = 0;
  if (_reconnectTimer) { clearTimeout(_reconnectTimer); _reconnectTimer = null; }
  if (_heartbeatStallTimer) { clearTimeout(_heartbeatStallTimer); _heartbeatStallTimer = null; }
}

function _armHeartbeatStallWatcher() {
  // A stalled socket doesn't always trigger onerror — the server keeps
  // sending heartbeats every 15s IFF the SSE queue is idle. During a
  // busy optimization phase, optimization_iter events fire so fast that
  // the server-side heartbeat comment never gets a slot, so the client
  // sees no heartbeat for the whole optimization. To avoid a false
  // positive here, EVERY incoming event bumps this watcher via
  // _bumpAlive() below, not just heartbeats. If nothing at all comes
  // in for >45s, the socket really is wedged and we force-reconnect.
  if (_heartbeatStallTimer) clearTimeout(_heartbeatStallTimer);
  _heartbeatStallTimer = setTimeout(() => {
    if (!state.runId) return;
    pushActivity({ level: 'warn', text: 'Connection stalled — forcing reconnect.' });
    if (state.sseSource) {
      state.sseSource.close();
      state.sseSource = null;
    }
    _scheduleReconnect(state.runId);
  }, HEARTBEAT_STALL_MS);
}

// Cheap alias — called from every high-frequency handler so a run that
// emits events every 100 ms doesn't accidentally look stalled.
function _bumpAlive() {
  setConnectionPill('connected');
  _armHeartbeatStallWatcher();
}

function _scheduleReconnect(runId) {
  if (_reconnectAttempt >= MAX_RECONNECT_ATTEMPTS) {
    setConnectionPill('disconnected');
    showError('Connection to server lost. Reload the page to try again.');
    pushActivity({ level: 'error', text: `Gave up reconnecting after ${MAX_RECONNECT_ATTEMPTS} attempts.` });
    onPipelineEnd();
    return;
  }
  const delay = RECONNECT_DELAYS[Math.min(_reconnectAttempt, RECONNECT_DELAYS.length - 1)];
  _reconnectAttempt += 1;
  setConnectionPill('reconnecting');
  pushActivity({
    level: 'warn',
    text: `Reconnecting… (attempt ${_reconnectAttempt} of ${MAX_RECONNECT_ATTEMPTS}, in ${Math.round(delay / 1000)}s).`,
  });
  _reconnectTimer = setTimeout(() => {
    if (state.runId !== runId) return; // user started a different run
    connectSSE(runId);
  }, delay);
}

const ACTIVITY_MAX = 200;
const ACTIVITY_LEVEL_ICON = {
  agent:    '🤖',
  thinking: '💭',
  ok:       '✓',
  warn:     '!',
  error:    '✕',
  info:     '·',
};

function _fmtActivityTime(elapsedMs) {
  if (elapsedMs == null || !Number.isFinite(elapsedMs)) return '';
  const s = Math.floor(elapsedMs / 1000);
  if (s < 60)  return `${s}s`;
  const m = Math.floor(s / 60);
  const rs = s % 60;
  if (m < 60)  return `${m}m ${rs.toString().padStart(2, '0')}s`;
  const h = Math.floor(m / 60);
  const rm = m % 60;
  if (h < 24)  return `${h}h ${rm.toString().padStart(2, '0')}m`;
  const d = Math.floor(h / 24);
  const rh = h % 24;
  return `${d}d ${rh}h`;
}

function pushActivity({ level, text, sectionId, stageId, title }) {
  const feed = document.getElementById('activity-feed');
  if (!feed) return;
  const empty = document.getElementById('activity-empty');
  if (empty) empty.classList.add('hidden');
  const startedAt = state.runStartedAt || Date.now();
  const elapsed = Date.now() - startedAt;
  const li = document.createElement('li');
  li.className = `activity-row activity-level-${level || 'info'}`;
  if (title) li.title = title;
  const time = document.createElement('span');
  time.className = 'activity-time';
  time.textContent = _fmtActivityTime(elapsed);
  const icon = document.createElement('span');
  icon.className = 'activity-icon';
  icon.textContent = ACTIVITY_LEVEL_ICON[level] || ACTIVITY_LEVEL_ICON.info;
  const msg = document.createElement('span');
  msg.className = 'activity-text';
  msg.textContent = text;
  li.appendChild(time);
  li.appendChild(icon);
  li.appendChild(msg);
  const targetId = stageId
    ? `stage:${stageId}`
    : sectionId;
  if (sectionId || stageId) {
    li.tabIndex = 0;
    li.style.cursor = 'pointer';
    const jump = () => {
      if (stageId) scrollToStage(stageId);
      else if (sectionId) {
        const sec = document.getElementById(sectionId);
        if (sec && sec.classList.contains('visible')) sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    };
    li.addEventListener('click', jump);
    li.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); jump(); }
    });
    li.dataset.target = targetId;
  }
  feed.insertBefore(li, feed.firstChild);
  while (feed.childElementCount > ACTIVITY_MAX) {
    feed.removeChild(feed.lastElementChild);
  }
}

function resetActivityFeed() {
  const feed = document.getElementById('activity-feed');
  if (feed) feed.innerHTML = '';
  const empty = document.getElementById('activity-empty');
  if (empty) empty.classList.remove('hidden');
}

// -----------------------------------------------------------------------
// Run header pill strip
// -----------------------------------------------------------------------
// The strip appears under the pipeline bar once run_meta lands, showing
// mode + backend + elapsed time + heartbeat + SSE connection state. The
// elapsed timer scales from mm:ss up to weeks and months so HPC runs
// that go for days remain legible instead of overflowing an mm:ss field.

let _elapsedInterval = null;
let _heartbeatTimeout = null;
const HEARTBEAT_AMBER_MS = 25_000;

function formatElapsed(ms) {
  if (ms == null || !Number.isFinite(ms)) return '00:00';
  const s = Math.max(0, Math.floor(ms / 1000));
  if (s < 3600) {
    const m = Math.floor(s / 60);
    const rs = s % 60;
    return `${m.toString().padStart(2, '0')}:${rs.toString().padStart(2, '0')}`;
  }
  if (s < 86_400) {
    const h = Math.floor(s / 3600);
    const rm = Math.floor((s % 3600) / 60);
    return `${h.toString().padStart(2, '0')}:${rm.toString().padStart(2, '0')}`;
  }
  const d = Math.floor(s / 86_400);
  if (d < 7) {
    const rh = Math.floor((s % 86_400) / 3600);
    return `${d}d ${rh}h`;
  }
  const w = Math.floor(d / 7);
  if (d < 30) {
    const rd = d % 7;
    return `${w}w ${rd}d`;
  }
  const mo = Math.floor(d / 30);
  return `${mo}mo`;
}

function _setPillText(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text;
}

function _showPill(id) {
  const el = document.getElementById(id);
  if (el) el.hidden = false;
}

function backendLabel(meta) {
  const primary = meta.primary_backend || '—';
  if (meta.verifier_backend && primary !== meta.verifier_backend) {
    return `${primary} (verifier: ${meta.verifier_backend})`;
  }
  return primary;
}

function renderRunHeaderStrip() {
  const strip = document.getElementById('run-header-strip');
  const meta = state.runMeta;
  if (!strip || !meta) return;
  strip.hidden = false;
  // The 🤖 Autonomous pill was removed — mode is already displayed via the
  // mode pill, and adding a redundant "autonomous" badge in hpc runs
  // muddled the UI. hpc's auto-confirm-on-parse behavior is still gated
  // on _mode_is_autonomous(config) server-side.
  _setPillText('run-pill-mode-value', meta.mode || '—');
  _showPill('run-pill-mode');
  _setPillText('run-pill-backend-value', backendLabel(meta));
  _showPill('run-pill-backend');
  _showPill('run-pill-elapsed');
  _showPill('run-pill-heartbeat');
  _showPill('run-pill-connection');
  // Fast-path source chips inside the strip (only when at least one is set).
  // Reuse `strip` declared at the top of this fn — a second `const strip`
  // here was the C11 regression that killed every button (whole app.js
  // failed to parse). Left this comment as a landmine flag.
  if (strip && meta.fast_path) {
    strip.querySelectorAll('.run-pill-fp').forEach(el => el.remove());
    if (meta.fast_path.lattice) {
      const p = document.createElement('span');
      p.className = 'run-pill run-pill-fp run-pill-fp-lattice';
      p.textContent = 'lattice from file';
      strip.appendChild(p);
    }
    if (meta.fast_path.beam) {
      const p = document.createElement('span');
      p.className = 'run-pill run-pill-fp run-pill-fp-beam';
      p.textContent = 'beam from file';
      strip.appendChild(p);
    }
  }
  updateElapsedNow();
  startElapsedTicker();
  setConnectionPill('connecting');
}

function updateElapsedNow() {
  if (!state.runStartedAt) return;
  const startedAt = state.runMeta && state.runMeta.started_at
    ? Date.parse(state.runMeta.started_at)
    : state.runStartedAt;
  const anchor = Number.isFinite(startedAt) ? startedAt : state.runStartedAt;
  _setPillText('run-pill-elapsed-value', formatElapsed(Date.now() - anchor));
}

function startElapsedTicker() {
  stopElapsedTicker();
  _elapsedInterval = setInterval(updateElapsedNow, 1000);
}

function stopElapsedTicker() {
  if (_elapsedInterval) {
    clearInterval(_elapsedInterval);
    _elapsedInterval = null;
  }
}

function setConnectionPill(stateName) {
  // stateName ∈ {'connecting', 'connected', 'reconnecting', 'disconnected'}
  const pill = document.getElementById('run-pill-connection');
  const value = document.getElementById('run-pill-connection-value');
  if (!pill || !value) return;
  pill.dataset.state = stateName;
  value.textContent = stateName;
}

function pulseHeartbeatPill() {
  const pill = document.getElementById('run-pill-heartbeat');
  if (!pill) return;
  pill.classList.remove('is-amber');
  pill.classList.add('pulse');
  // The animation is short — remove the class after one cycle so the
  // NEXT heartbeat re-triggers it cleanly instead of leaving the pill
  // in a permanently-pulsing state.
  setTimeout(() => pill.classList.remove('pulse'), 500);
  if (_heartbeatTimeout) clearTimeout(_heartbeatTimeout);
  _heartbeatTimeout = setTimeout(() => {
    pill.classList.add('is-amber');
  }, HEARTBEAT_AMBER_MS);
}

function hideRunHeaderStrip() {
  const strip = document.getElementById('run-header-strip');
  if (strip) strip.hidden = true;
  ['run-pill-mode','run-pill-backend','run-pill-elapsed','run-pill-heartbeat','run-pill-connection']
    .forEach(id => { const el = document.getElementById(id); if (el) el.hidden = true; });
  stopElapsedTicker();
  if (_heartbeatTimeout) { clearTimeout(_heartbeatTimeout); _heartbeatTimeout = null; }
}

// -----------------------------------------------------------------------
// Header mode picker (dev / test / hpc)
// -----------------------------------------------------------------------
// The mode is a PROCESS-wide toggle: switching it here changes what
// happens on the NEXT /api/start (budget cap, retry cap, autonomy).
// hpc is confirmed via a modal since it uncorks the 100 000 budget cap
// and disables the human-in-the-loop gates — that's meant for cluster
// runs, not accidental local clicks.

let _currentMode = 'dev';
const MODE_LOCAL_KEY = 'aad.currentMode';

async function initModePicker() {
  const btn = document.getElementById('mode-picker-button');
  const pop = document.getElementById('mode-picker-popover');
  if (!btn || !pop) return;
  try {
    const res = await fetch('/api/mode');
    if (res.ok) {
      const data = await res.json();
      _setModeUI(data.mode || 'dev');
    }
  } catch { /* server unreachable — leave the pill at its default */ }
  btn.addEventListener('click', () => {
    const expanded = btn.getAttribute('aria-expanded') === 'true';
    btn.setAttribute('aria-expanded', String(!expanded));
    pop.hidden = expanded;
  });
  document.addEventListener('click', (e) => {
    if (!btn.contains(e.target) && !pop.contains(e.target)) {
      btn.setAttribute('aria-expanded', 'false');
      pop.hidden = true;
    }
  });
  pop.querySelectorAll('.mode-option').forEach(opt => {
    opt.addEventListener('click', () => selectMode(opt.dataset.mode));
  });
}

function _setModeUI(mode) {
  _currentMode = mode;
  const value = document.getElementById('mode-picker-value');
  if (value) value.textContent = mode;
  const picker = document.getElementById('mode-picker');
  if (picker) picker.dataset.mode = mode;
  document.querySelectorAll('.mode-option').forEach(opt => {
    opt.classList.toggle('active', opt.dataset.mode === mode);
  });
  try { localStorage.setItem(MODE_LOCAL_KEY, mode); } catch { /* private mode */ }
}

// -----------------------------------------------------------------------
// VOCS override + fast-path source badges
// -----------------------------------------------------------------------
// The VocsOverride schema (models.py) lets the user pin the exact
// tunable variables + objectives instead of having the LLM planner
// derive them. Empty variables + empty objectives ⇒ no override.

function _addVocsVariableRow(row = { name: '', lower: '', upper: '', initial: '' }) {
  const tbody = document.getElementById('vocs-var-tbody');
  const empty = document.getElementById('vocs-var-empty');
  if (!tbody) return;
  const tr = document.createElement('tr');
  tr.className = 'vocs-var-row';
  tr.innerHTML = `
    <td><input type="text" class="vocs-var-name" placeholder="QF.k1_1_per_m2" value="${esc(row.name)}"></td>
    <td><input type="number" step="any" class="vocs-var-lower" placeholder="-2" value="${row.lower ?? ''}"></td>
    <td><input type="number" step="any" class="vocs-var-upper" placeholder="2" value="${row.upper ?? ''}"></td>
    <td><input type="number" step="any" class="vocs-var-initial" placeholder="(auto)" value="${row.initial ?? ''}"></td>
    <td><button type="button" class="vocs-remove" aria-label="Remove variable">✕</button></td>
  `;
  tr.querySelector('.vocs-remove').addEventListener('click', () => {
    tr.remove();
    if (!tbody.children.length && empty) empty.hidden = false;
  });
  tbody.appendChild(tr);
  if (empty) empty.hidden = true;
}

function _addVocsObjectiveRow(text = '') {
  const list = document.getElementById('vocs-obj-list');
  const empty = document.getElementById('vocs-obj-empty');
  if (!list) return;
  const li = document.createElement('li');
  li.className = 'vocs-obj-row';
  li.innerHTML = `
    <input type="text" class="vocs-obj-text" placeholder="e.g. match beta_x = 3.0 m" value="${esc(text)}">
    <button type="button" class="vocs-remove" aria-label="Remove objective">✕</button>
  `;
  li.querySelector('.vocs-remove').addEventListener('click', () => {
    li.remove();
    if (!list.children.length && empty) empty.hidden = false;
  });
  list.appendChild(li);
  if (empty) empty.hidden = true;
}

function initVocsOverride() {
  const addVar = document.getElementById('vocs-add-var');
  const addObj = document.getElementById('vocs-add-obj');
  if (addVar) addVar.addEventListener('click', () => _addVocsVariableRow());
  if (addObj) addObj.addEventListener('click', () => _addVocsObjectiveRow());
}

function collectVocsOverride() {
  const variables = {};
  document.querySelectorAll('#vocs-var-tbody .vocs-var-row').forEach(tr => {
    const name = tr.querySelector('.vocs-var-name').value.trim();
    if (!name) return;
    const lower = parseFloat(tr.querySelector('.vocs-var-lower').value);
    const upper = parseFloat(tr.querySelector('.vocs-var-upper').value);
    const initialRaw = tr.querySelector('.vocs-var-initial').value.trim();
    if (!Number.isFinite(lower) || !Number.isFinite(upper)) return;
    const entry = { lower, upper };
    if (initialRaw !== '') {
      const initial = parseFloat(initialRaw);
      if (Number.isFinite(initial)) entry.initial = initial;
    }
    variables[name] = entry;
  });
  const objectives = [];
  document.querySelectorAll('#vocs-obj-list .vocs-obj-row .vocs-obj-text').forEach(inp => {
    const v = inp.value.trim();
    if (v) objectives.push(v);
  });
  if (!Object.keys(variables).length && !objectives.length) return null;
  return { variables, objectives };
}

function renderFastPathPreview() {
  const el = document.getElementById('fast-path-preview');
  if (!el) return;
  const hasLattice = Boolean(state.uploadedLatticePath);
  const hasBeam = Boolean(state.uploadedBeamPath);
  if (!hasLattice && !hasBeam) {
    el.hidden = true;
    el.innerHTML = '';
    return;
  }
  const chips = [];
  if (hasLattice) chips.push(`<span class="fast-path-chip fast-path-chip-lattice">Starting lattice from file</span>`);
  if (hasBeam) chips.push(`<span class="fast-path-chip fast-path-chip-beam">Beam from file</span>`);
  if (hasLattice) chips.push("The stage judge may request a redesign. Changes appear in the activity feed and report.");
  el.innerHTML = chips.join('');
  el.hidden = false;
}

// -----------------------------------------------------------------------
// Long-run polish (C14)
// -----------------------------------------------------------------------
// The user can walk away for hours or days; these helpers keep the tab
// useful when hidden and legible when returned to.

const DEFAULT_TITLE = 'Agentic Accelerator Design';
const ITERATION_HARD_CAP = 5000;

function updateTabTitle() {
  if (state.runId && state.runStartedAt) {
    const elapsed = formatElapsed(Date.now() - state.runStartedAt);
    document.title = `⏱ ${elapsed} · ${DEFAULT_TITLE}`;
  } else if (document.title.startsWith('✓') || document.title.startsWith('!')) {
    // Leave the terminal marker until the user starts a new run.
  } else {
    document.title = DEFAULT_TITLE;
  }
}

function markTabTitleTerminal(status /* 'done' | 'error' */) {
  const label = status === 'done' ? '✓ Done' : '! Error';
  document.title = `${label} · ${DEFAULT_TITLE}`;
}

function _requestNotifyPermission() {
  if (typeof Notification === 'undefined') return;
  if (Notification.permission === 'default') {
    try { Notification.requestPermission(); } catch { /* Safari sync-throw */ }
  }
}

function notifyIfHidden(title, body) {
  if (typeof Notification === 'undefined') return;
  if (document.visibilityState === 'visible') return;
  if (Notification.permission !== 'granted') return;
  try { new Notification(title, { body }); } catch { /* platform */ }
}

// Cap the in-memory iteration arrays so a 30-day HPC run can't OOM the
// tab. Past the cap we decimate — keep every (N/cap)th entry — which
// preserves the shape of the loss curve while bounding memory.
function _capIterations(arr, cap = ITERATION_HARD_CAP) {
  if (arr.length <= cap) return arr;
  const stride = Math.ceil(arr.length / cap);
  const out = [];
  for (let i = 0; i < arr.length; i += stride) out.push(arr[i]);
  // Always keep the most recent point so the tail of the curve is real.
  if (out[out.length - 1] !== arr[arr.length - 1]) out.push(arr[arr.length - 1]);
  return out;
}

// Wall-clock ticker for the tab title.
let _tabTitleInterval = null;
function startTabTitleTicker() {
  if (_tabTitleInterval) clearInterval(_tabTitleInterval);
  _tabTitleInterval = setInterval(updateTabTitle, 1000);
}
function stopTabTitleTicker() {
  if (_tabTitleInterval) { clearInterval(_tabTitleInterval); _tabTitleInterval = null; }
}

// Idle-tab throttling: while the tab is hidden, stop the once-a-second
// elapsed timer (the user can't see it anyway); on visibility restore,
// update once immediately so the pill isn't stale for a beat.
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') {
    stopElapsedTicker();
    stopTabTitleTicker();
  } else if (state.runId) {
    updateElapsedNow();
    updateTabTitle();
    startElapsedTicker();
    startTabTitleTicker();
  }
});

async function selectMode(mode) {
  if (!mode || mode === _currentMode) {
    // Close the popover on repeated click anyway.
    const pop = document.getElementById('mode-picker-popover');
    const btn = document.getElementById('mode-picker-button');
    if (pop) pop.hidden = true;
    if (btn) btn.setAttribute('aria-expanded', 'false');
    return;
  }
  if (mode === 'hpc') {
    const ok = window.confirm(
      'HPC mode lets the AI run unattended for hours, days, or weeks with a 100 000-evaluation budget cap and no human confirmation gates. Meant for cluster runs.\n\nSwitch to HPC mode?'
    );
    if (!ok) return;
  }
  try {
    const res = await fetch('/api/mode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      showError(body.detail || `Mode switch failed (HTTP ${res.status})`);
      return;
    }
    const data = await res.json();
    _setModeUI(data.mode);
    pushActivity({ level: 'agent', text: `Mode switched to ${data.mode}.` });
  } catch (e) {
    showError(e.message || 'Failed to switch mode.');
  }
  const pop = document.getElementById('mode-picker-popover');
  const btn = document.getElementById('mode-picker-button');
  if (pop) pop.hidden = true;
  if (btn) btn.setAttribute('aria-expanded', 'false');
}

function showRetryBanner(attempt, max, prior) {
  const reason = prior?.verdict_reason || '';
  const wasFeasible = prior?.was_feasible === true;
  document.getElementById('retry-banner-pill').textContent = `Attempt ${attempt} of ${max}`;
  let text;
  if (!reason) {
    text = 'Re-planning the design…';
  } else if (wasFeasible) {
    const loss = Number.isFinite(prior?.sparse_best_loss) ? ` (sparse loss ${fmtLoss(prior.sparse_best_loss)})` : '';
    text = `Looking for a better topology — prior attempt was feasible${loss} but the verdict asked for an alternative: ${reason}`;
  } else {
    text = `Re-planning the design — prior attempt was infeasible: ${reason}`;
  }
  document.getElementById('retry-banner-text').textContent = text;
  document.getElementById('retry-banner').classList.remove('hidden');
}

function hideRetryBanner() {
  document.getElementById('retry-banner').classList.add('hidden');
}

function renderRetryHistory() {
  const body = document.getElementById('retries-body');
  if (!body) return;
  const items = state.retryHistory || [];
  const winnerIdx = state.winnerAttemptIndex;
  if (!items.length) {
    body.innerHTML = '';
    hideSection('sec-retries');
    return;
  }
  const rows = items.map(a => {
    const isWinner = winnerIdx != null && a.attempt_index === winnerIdx;
    const conf = a.verdict_confidence
      ? `<span class="retry-confidence">confidence: ${esc(a.verdict_confidence)}</span>`
      : '';
    const simBadge = a.sim_status === 'ok'
      ? '<span class="badge badge-success">Sim ok</span>'
      : '<span class="badge badge-failure">Sim failed</span>';
    let feasibleBadge = '';
    if (a.sim_status === 'ok') {
      feasibleBadge = a.was_feasible
        ? '<span class="badge badge-success">Feasible</span>'
        : '<span class="badge badge-warning">Infeasible</span>';
    }
    const lossText = Number.isFinite(a.sparse_best_loss)
      ? `<span class="retry-loss">sparse loss ${fmtLoss(a.sparse_best_loss)}</span>`
      : '';
    const elementCount = a.lattice && a.lattice.elements ? a.lattice.elements.length : '?';
    const winnerPill = isWinner
      ? '<span class="retry-winner-pill">✓ Selected for full optimization</span>'
      : '';
    return `
      <div class="retry-row${isWinner ? ' retry-row-winner' : ''}">
        <div class="retry-row-head">
          <span class="retry-attempt-label">Attempt ${a.attempt_index}</span>
          ${simBadge}
          ${feasibleBadge}
          ${lossText}
          ${conf}
          <span class="retry-elements">${elementCount} elements</span>
          ${winnerPill}
        </div>
        <p class="retry-reason">${esc(a.verdict_reason)}</p>
      </div>
    `;
  }).join('');
  const winnerSentence = winnerIdx != null
    ? ` The winning lattice (attempt ${winnerIdx}) was selected for full optimization based on lowest sparse-pass loss.`
    : '';
  body.innerHTML = `
    <p class="retry-summary">${items.length} candidate design${items.length === 1 ? '' : 's'} considered.${winnerSentence}</p>
    ${rows}
  `;
}

function setRunning(running) {
  document.getElementById('btn-run').disabled = running;
  document.getElementById('btn-stop').disabled = !running;
  document.getElementById('btn-example').classList.toggle('hidden', running);
  document.getElementById('btn-edit').classList.toggle('hidden', !running);
}

function setPromptLocked(locked) {
  document.getElementById('prompt-input').readOnly = locked;
  for (const id of ['upload-lattice', 'upload-lattice-clear', 'upload-beam', 'upload-beam-clear', 'lattice-line']) {
    document.getElementById(id).disabled = locked;
  }
}

const selectedRunIds = new Set();
const expandedRunGroups = new Set();
let selectionMode = false;
let _latestRunsList = [];

function toggleRunsPanel() {
  const panel = document.getElementById('runs-panel');
  const opening = panel.classList.contains('hidden');
  panel.classList.toggle('hidden');
  if (opening) fetchRuns();
  else exitSelectionMode();
}

function enterSelectionMode() {
  selectionMode = true;
  document.getElementById('runs-panel').classList.add('selecting');
  document.getElementById('btn-select-runs').classList.add('hidden');
  document.getElementById('btn-delete-runs').classList.remove('hidden');
  document.getElementById('btn-cancel-select').classList.remove('hidden');
  updateRunsSelectionUI();
}

function exitSelectionMode() {
  selectionMode = false;
  selectedRunIds.clear();
  document.getElementById('runs-panel').classList.remove('selecting');
  document.getElementById('btn-select-runs').classList.remove('hidden');
  document.getElementById('btn-delete-runs').classList.add('hidden');
  document.getElementById('btn-cancel-select').classList.add('hidden');
  document
    .querySelectorAll('#runs-table-body .run-check')
    .forEach(cb => { cb.checked = false; });
  const master = document.getElementById('runs-select-all');
  if (master) { master.checked = false; master.indeterminate = false; }
}

async function fetchRuns() {
  try {
    const res = await fetch('/api/runs');
    populateRunsTable(await res.json());
  } catch {
    console.error('Failed to load past runs.');
  }
}

function statusBadge(status) {
  if (status === 'ok' || status === 'success') return '<span class="badge badge-success">Success</span>';
  if (status === 'partial')                    return '<span class="badge badge-warning">Partial</span>';
  if (status === 'incomplete')                 return '<span class="badge badge-running">Incomplete</span>';
  if (status === 'infeasible')                 return '<span class="badge badge-warning">Infeasible</span>';
  return '<span class="badge badge-failure">Failure</span>';
}

function _runRowHTML(r, options = {}) {
  const indent = options.indent ? ' run-row-child' : '';
  const badge = statusBadge(r.status);
  const loss = r.best_loss != null ? r.best_loss.toFixed(4) : '—';
  const checked = selectedRunIds.has(r.id) ? ' checked' : '';
  return `<tr data-run-id="${r.id}" class="run-row${indent}">
    <td class="run-select"><input type="checkbox" class="run-check" value="${r.id}"${checked} aria-label="Select run"></td>
    <td>${esc(r.name || r.id)}</td>
    <td>${badge}</td>
    <td>${loss}</td>
    <td>${esc(r.date || '—')}</td>
  </tr>`;
}

function _groupRunsByPrompt(runs) {
  const groups = new Map();
  for (const r of runs) {
    const key = (r.prompt || '').trim() || '__no_prompt__';
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  return [...groups.entries()].map(([prompt, items]) => ({ prompt, runs: items }));
}

function _groupHeaderHTML(group) {
  const isExpanded = expandedRunGroups.has(group.prompt);
  const promptPreview = group.prompt === '__no_prompt__'
    ? '(no prompt)'
    : group.prompt.length > 100 ? group.prompt.slice(0, 100) + '…' : group.prompt;
  const latest = group.runs[0]; // server returns runs sorted by date desc
  const latestBadge = statusBadge(latest.status);
  const chevron = isExpanded ? '▾' : '▸';
  return `<tr data-group-key="${esc(group.prompt)}" class="run-group-header${isExpanded ? ' expanded' : ''}">
    <td class="run-select"></td>
    <td class="run-group-prompt">
      <span class="run-group-chevron">${chevron}</span>
      <span class="run-group-prompt-text">${esc(promptPreview)}</span>
    </td>
    <td>${latestBadge}</td>
    <td><span class="run-group-count">${group.runs.length} runs</span></td>
    <td>${esc(latest.date || '—')}</td>
  </tr>`;
}

function populateRunsTable(runs) {
  _latestRunsList = runs;
  const tbody = document.getElementById('runs-table-body');
  const knownIds = new Set(runs.map(r => r.id));
  for (const id of [...selectedRunIds]) if (!knownIds.has(id)) selectedRunIds.delete(id);

  if (!runs.length) {
    tbody.innerHTML = '<tr><td colspan="5" class="runs-empty">No past runs found.</td></tr>';
    updateRunsSelectionUI();
    return;
  }

  const groups = _groupRunsByPrompt(runs);
  const knownGroupKeys = new Set(groups.map(g => g.prompt));
  for (const key of [...expandedRunGroups]) if (!knownGroupKeys.has(key)) expandedRunGroups.delete(key);

  const html = groups.map(group => {
    if (group.runs.length === 1) {
      return _runRowHTML(group.runs[0]);
    }
    const header = _groupHeaderHTML(group);
    if (!expandedRunGroups.has(group.prompt)) return header;
    const children = group.runs.map(r => _runRowHTML(r, { indent: true })).join('');
    return header + children;
  }).join('');
  tbody.innerHTML = html;

  tbody.querySelectorAll('tr[data-run-id]').forEach(row => {
    row.addEventListener('click', (e) => {
      if (e.target.closest('.run-select')) return;
      if (selectionMode) {
        const cb = row.querySelector('.run-check');
        if (cb) {
          cb.checked = !cb.checked;
          cb.dispatchEvent(new Event('change', { bubbles: true }));
        }
        return;
      }
      loadRun(row.dataset.runId);
    });
  });
  tbody.querySelectorAll('tr[data-group-key]').forEach(row => {
    row.addEventListener('click', () => {
      const key = row.dataset.groupKey;
      if (expandedRunGroups.has(key)) expandedRunGroups.delete(key);
      else expandedRunGroups.add(key);
      populateRunsTable(runs);
    });
  });
  tbody.querySelectorAll('.run-check').forEach(cb => {
    cb.addEventListener('click', (e) => e.stopPropagation());
    cb.addEventListener('change', (e) => {
      const id = e.target.value;
      if (e.target.checked) selectedRunIds.add(id);
      else selectedRunIds.delete(id);
      updateRunsSelectionUI();
    });
  });
  updateRunsSelectionUI();
}

function updateRunsSelectionUI() {
  const btn = document.getElementById('btn-delete-runs');
  const master = document.getElementById('runs-select-all');
  const totalRuns = _latestRunsList.length;
  const n = selectedRunIds.size;
  btn.disabled = n === 0;
  btn.textContent = n === 0 ? 'Delete' : `Delete (${n})`;
  if (master) {
    if (totalRuns === 0 || n === 0) {
      master.checked = false;
      master.indeterminate = false;
    } else if (n === totalRuns) {
      master.checked = true;
      master.indeterminate = false;
    } else {
      master.checked = false;
      master.indeterminate = true;
    }
  }
}

function toggleSelectAllRuns(checked) {
  if (checked) {
    for (const r of _latestRunsList) selectedRunIds.add(r.id);
  } else {
    selectedRunIds.clear();
  }
  populateRunsTable(_latestRunsList);
}

async function deleteSelectedRuns() {
  const ids = [...selectedRunIds];
  if (!ids.length) return;
  const msg = ids.length === 1
    ? 'Delete 1 past run? This cannot be undone.'
    : `Delete ${ids.length} past runs? This cannot be undone.`;
  if (!window.confirm(msg)) return;
  try {
    const res = await fetch('/api/runs/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_ids: ids }),
    });
    if (!res.ok) throw new Error(await res.text());
    const data = await res.json();
    data.deleted.forEach(id => selectedRunIds.delete(id));
    if (data.failed && data.failed.length) {
      const first = data.failed[0];
      showError(`Failed to delete ${data.failed.length} run(s): ${first.error}`);
    }
  } catch (e) {
    showError(e.message || 'Failed to delete runs.');
  }
  exitSelectionMode();
  fetchRuns();
}

async function loadRun(runId) {
  try {
    const res = await fetch(`/api/run/${runId}`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    // Only toggle the runs panel if it's open. Without this guard, the
    // `?autoload=<id>` URL path (which never opened the panel) ends up
    // toggling it OPEN over the just-hydrated run.
    const panel = document.getElementById('runs-panel');
    if (panel && !panel.classList.contains('hidden')) toggleRunsPanel();
    hydrateFromRun(data);
  } catch {
    showError('Could not load run.');
  }
}

function hydrateFromRun(data) {
  if (state.sseSource) {
    state.sseSource.close();
    state.sseSource = null;
  }
  const priorRunId = state.runId;
  state.runId = null;
  if (priorRunId) {
    fetch('/api/stop', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id: priorRunId }),
    }).catch(() => {});
  }
  clearThinkingPlaceholders();
  clearError();
  STEPS.forEach(stepReset);
  SECTIONS.forEach(s => hideSection(s));
  state.optimizationProblem = null;
  state.optimizationResult = null;
  state.optimizationIterations = [];
  state.sparseIterations = [];
  state.sparseResult = null;
  state.sparseVerdict = null;
  state.retryHistory = [];
  state.winnerAttemptIndex = null;
  state.lastLattice = null;
  state.lastSimulation = null;
  state.lastBestSolution = null;
  state.lastRequirements = null;
  state.stages = {};
  state.stageOrder = [];

  // Populate sec-stages from /api/run's per-stage bundles when this is
  // a multi-stage past run; legacy runs (synthetic 'legacy' bundle only)
  // leave sec-stages hidden.
  hydrateStagesFromRun(data);

  const a = data.artifacts || {};
  if (!a.requirements) {
    showError('This run is from an older version and cannot be re-displayed.');
    return;
  }

  state.lastPrompt = data.prompt || (typeof a.prompt === 'string' ? a.prompt : '');
  document.getElementById('prompt-input').value = state.lastPrompt;
  showSection('sec-prompt');
  stepDone('step-prompt');

  // Seed the activity feed retrospectively so a re-opened past run
  // still tells the "what happened" story instead of an empty rail.
  resetActivityFeed();
  state.runStartedAt = Date.now();
  const isReplay = true;
  const replay = (text, level = 'info') => pushActivity({ level, text: `[replay] ${text}` });
  if (data.run_meta) {
    const mm = data.run_meta;
    replay(`Ran in ${mm.mode}${mm.autonomous ? ' (autonomous)' : ''} — ${backendLabel(mm)}`, 'agent');
  }
  for (const change of a.redesigns || []) replay(change.message + ' Reason: ' + change.reason, 'warn');
  if (a.requirements && a.requirements.goal) {
    replay(`Parsed requirements: "${(a.requirements.goal || '').slice(0, 80)}"`, 'agent');
  }
  if (a.lattice) {
    const n = a.lattice.elements ? a.lattice.elements.length : 0;
    replay(`Lattice: ${a.lattice.name || 'design'} (${n} elements)`, 'agent');
  }
  if (data.stages && Array.isArray(data.stages)) {
    for (const bundle of data.stages) {
      if (bundle.id === 'legacy') continue;
      const r = bundle.artifacts && bundle.artifacts.result;
      const status = r && r.status;
      if (!status) continue;
      const level = status === 'ok' ? 'ok' : (status === 'aborted' ? 'warn' : (status === 'error' ? 'error' : 'info'));
      const loss = r && r.optimization_result && r.optimization_result.best_loss;
      const lossText = Number.isFinite(loss) ? ` (best loss ${fmtLoss(loss)})` : '';
      replay(`Stage ${bundle.id} ${status}${lossText}`, level);
      if (r && r.verdict && r.verdict.confidence > 0 && r.verdict.reason) {
        replay(`Judge on ${bundle.id}: ${r.verdict.feasible ? 'feasible' : 'infeasible'} — ${r.verdict.reason.slice(0, 100)}`, r.verdict.feasible ? 'ok' : 'warn');
      }
    }
  }
  if (a.report) replay('Report ready', 'ok');

  // If this past run has a persisted run_meta, render the header pills
  // so the mode/backend info is visible on replay too. The elapsed timer
  // won't tick (the run is over) — we replace it with a static "loaded"
  // marker; heartbeat/connection pills are hidden since neither is live.
  if (data.run_meta) {
    state.runMeta = data.run_meta;
    applyMode();
    renderRunHeaderStrip();
    stopElapsedTicker();
    _setPillText('run-pill-elapsed-value', 'loaded');
    const hb = document.getElementById('run-pill-heartbeat'); if (hb) hb.hidden = true;
    const conn = document.getElementById('run-pill-connection'); if (conn) conn.hidden = true;
  }

  state.lastRequirements = a.requirements;
  renderRequirements(a.requirements);
  showSection('sec-requirements');
  stepDone('step-parser');

  if (a.lattice) {
    state.lastLattice = a.lattice;
    renderLattice(a.lattice);
    showSection('sec-lattice');
    stepDone('step-planner');
  }

  if (a.simulation) {
    state.lastSimulation = a.simulation;
  }

  if (a.optimization_problem?.variables_skipped) {
    state.lastSkippedVariables = a.optimization_problem.variables_skipped;
  }

  if (a.sparse_eval) {
    state.sparseResult = a.sparse_eval;
    state.sparseIterations = a.sparse_eval.iterations || [];
    state.sparseVerdict = a.sparse_verdict || null;
    renderSparseEval({ status: 'final' });
    showSection('sec-preeval');
    if (a.sparse_verdict && !a.sparse_verdict.feasible) {
      _stepClass('step-preeval', 'warning');
    } else {
      stepDone('step-preeval');
    }
  }

  if (Array.isArray(a.retries) && a.retries.length) {
    state.retryHistory = a.retries;
    renderRetryHistory();
    showSection('sec-retries');
  }

  if (a.optimization) {
    if (a.optimization_problem) state.optimizationProblem = a.optimization_problem;
    state.optimizationResult = a.optimization;
    state.optimizationIterations = a.optimization.iterations || [];
    renderOptimization({ status: 'final', result: a.optimization });
    showSection('sec-optimization');
    stepDone('step-budget');
    stepDone('step-optimizer');
  }

  if (a.best_solution) {
    state.lastBestSolution = a.best_solution;
    renderBestSolution(a.best_solution);
    showSection('sec-best-solution');
    stepDone('step-best');
  }

  if (a.report) {
    renderReport(a.report);
    showSection('sec-results');
    stepDone('step-reporter');
  }

  lockPromptAsCompleted();
  state.mode = 'done';
  applyMode();

  const scrollTarget = ['sec-results', 'sec-best-solution', 'sec-optimization', 'sec-lattice', 'sec-preeval', 'sec-requirements']
    .find(id => document.getElementById(id).classList.contains('visible'));
  if (scrollTarget) {
    document.getElementById(scrollTarget).scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
}

function startRequestBody(prompt, previewMeta = null) {
  const body = { prompt };
  if (state.uploadedLatticePath) {
    body.lattice_file_path = state.uploadedLatticePath;
    body.lattice_line = document.getElementById('lattice-line').value || null;
  }
  if (state.uploadedBeamPath) body.beam_file_path = state.uploadedBeamPath;
  if (previewMeta?.input_files) {
    body.lattice_file_path = previewMeta.input_files.lattice;
    body.lattice_line = previewMeta.lattice_line;
    body.beam_file_path = previewMeta.input_files.beam;
  }
  const vocs = collectVocsOverride();
  if (vocs) body.vocs = vocs;
  return body;
}

async function startRun() {
  const prompt = document.getElementById('prompt-input').value.trim();
  // A prompt is only required when no fast-path files are supplied.
  // With both files uploaded the pipeline can proceed prompt-less.
  const lattice = state.uploadedLatticePath;
  const beam = state.uploadedBeamPath;
  if (pendingUploads) return showError('Wait for the upload to finish.');
  if (lattice && !document.getElementById('lattice-line').value) {
    return showError('Select an Elegant beamline before parsing the request.');
  }
  if (!prompt && !lattice && !beam) return;
  state.lastPrompt = prompt;
  clearError();
  setRunning(true);
  setPromptLocked(true);
  stepRunning('step-prompt');

  const body = startRequestBody(prompt);

  try {
    const res = await fetch('/api/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(await res.text());
    state.runId = (await res.json()).run_id;
    _rememberActiveRun(state.runId);
    _resetReconnectState();
    _requestNotifyPermission();
    startTabTitleTicker();
    connectSSE(state.runId);
  } catch (e) {
    showError(e.message || 'Failed to start run.');
    onPipelineEnd();
  }
}

// Upload helpers. Uploads happen on file-input change and stash the
// server-returned path in state.uploaded{Lattice,Beam}Path; startRun
// threads those paths into the StartRequest so the backend hits the
// same fast-path code the CLI/API tests exercise.
let pendingUploads = 0;

async function uploadFile(kind, file) {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`/api/upload?kind=${encodeURIComponent(kind)}`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function wireUploadInput(kind, inputId, statusId, clearId, stateKey) {
  const input = document.getElementById(inputId);
  const status = document.getElementById(statusId);
  const clear = document.getElementById(clearId);
  if (!input || !status || !clear) return;
  input.addEventListener('change', async () => {
    const file = input.files?.[0];
    if (!file) return;
    pendingUploads++;
    input.disabled = true;
    status.textContent = `uploading ${file.name}…`;
    status.hidden = false;
    clear.hidden = true;
    try {
      const upload = await uploadFile(kind, file);
      state[stateKey] = upload.path;
      if (kind === 'lattice') {
        const select = document.getElementById('lattice-line');
        select.replaceChildren(new Option('Select a line…', ''));
        for (const line of upload.lines) {
          const option = new Option(line, line);
          select.add(option);
          if (line.toUpperCase() === upload.default_line?.toUpperCase()) option.selected = true;
        }
        document.getElementById('line-picker').hidden = false;
      }
      status.textContent = `✓ ${file.name}`;
      clear.hidden = false;
      renderFastPathPreview();
    } catch (e) {
      state[stateKey] = null;
      if (kind === 'lattice') document.getElementById('line-picker').hidden = true;
      status.textContent = `✗ upload failed: ${e.message || 'unknown error'}`;
      renderFastPathPreview();
    } finally {
      pendingUploads--;
      input.disabled = false;
    }
  });
  clear.addEventListener('click', () => {
    if (kind === 'lattice') document.getElementById('line-picker').hidden = true;
    state[stateKey] = null;
    input.value = '';
    status.hidden = true;
    clear.hidden = true;
    renderFastPathPreview();
  });
}

wireUploadInput('lattice', 'upload-lattice', 'upload-lattice-status', 'upload-lattice-clear', 'uploadedLatticePath');
wireUploadInput('beam', 'upload-beam', 'upload-beam-status', 'upload-beam-clear', 'uploadedBeamPath');

async function stopRun() {
  if (!state.runId) return;
  await fetch('/api/stop', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ run_id: state.runId }),
  });
}

function applyMode() {
  // Autonomous run (hpc/prod): no confirm gate — the pipeline auto-adopts
  // the parsed requirements and runs downstream unattended, so all three
  // buttons stay hidden. Inputs become read-only, but there is no submit
  // path so the disabled state is cosmetic.
  const autonomous = Boolean(state.runMeta && state.runMeta.autonomous);
  const btnConfirm = document.getElementById('btn-confirm');
  const btnEdit = document.getElementById('btn-edit-parsed');
  const btnScrap = document.getElementById('btn-scrap');
  if (autonomous) {
    if (btnConfirm) btnConfirm.classList.add('hidden');
    if (btnEdit) btnEdit.classList.add('hidden');
    if (btnScrap) btnScrap.classList.add('hidden');
    document
      .querySelectorAll('#requirements-body input, #requirements-body select, #requirements-body textarea')
      .forEach(el => { el.disabled = true; });
    return;
  }
  const editing = state.mode === 'edit';
  const done = state.mode === 'done';
  if (btnConfirm) btnConfirm.classList.toggle('hidden', !editing);
  if (btnEdit) btnEdit.classList.toggle('hidden', editing);
  if (btnScrap) btnScrap.classList.toggle('hidden', done);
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
  clearThinkingPlaceholders();
  hideSection('sec-lattice');
  hideSection('sec-opt-budget');
  hideSection('sec-optimization');
  hideSection('sec-best-solution');
  hideSection('sec-results');
  stepReset('step-planner');
  stepReset('step-budget');
  stepReset('step-optimizer');
  stepReset('step-best');
  stepReset('step-reporter');
  state.optimizationProblem = null;
  state.optimizationResult = null;
  state.optimizationIterations = [];
  state.sparseIterations = [];
  state.sparseResult = null;
  state.sparseVerdict = null;
  state.retryHistory = [];
  state.winnerAttemptIndex = null;
  state.lastSimulation = null;
  state.lastBestSolution = null;
  state.mode = 'edit';
  applyMode();
}

async function confirmRun() {
  clearError();
  state.mode = 'run';
  applyMode();
  setRunning(true);
  stepDone('step-parser');
  showThinkingFor('step-preeval');

  try {
    const res = await fetch('/api/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...startRequestBody(state.lastPrompt, state.runMeta), requirements: collectEdits() }),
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
  state.runMeta = null;
  state.runStartedAt = null;
  hideRunHeaderStrip();
  resetActivityFeed();
  stopTabTitleTicker();
  document.title = DEFAULT_TITLE;
  setRunning(false);
  setPromptLocked(false);
  clearError();
  hideRetryBanner();
  clearThinkingPlaceholders();
  state.mode = 'edit';
  state.optimizationProblem = null;
  state.optimizationResult = null;
  state.optimizationIterations = [];
  state.sparseIterations = [];
  state.sparseResult = null;
  state.sparseVerdict = null;
  state.retryHistory = [];
  state.winnerAttemptIndex = null;
  state.lastSimulation = null;
  state.lastBestSolution = null;
  state.lastRequirements = null;
  state.stages = {};
  state.stageOrder = [];
  document.getElementById('line-picker').hidden = true;
  state.uploadedLatticePath = null;
  state.uploadedBeamPath = null;
  ['upload-lattice', 'upload-beam'].forEach(id => {
    const input = document.getElementById(id);
    if (input) input.value = '';
    const status = document.getElementById(`${id}-status`);
    if (status) status.hidden = true;
    const clear = document.getElementById(`${id}-clear`);
    if (clear) clear.hidden = true;
  });
  applyMode();
  STEPS.forEach(stepReset);
  SECTIONS.forEach(s => s === 'sec-prompt' ? showSection(s) : hideSection(s));
  stepRunning('step-prompt');
}

function onPipelineEnd({ unlockPrompt = true } = {}) {
  if (state.sseSource) {
    state.sseSource.close();
    state.sseSource = null;
  }
  state.runId = null;
  _forgetActiveRun();
  _resetReconnectState();
  clearThinkingPlaceholders();
  hideRetryBanner();
  stopElapsedTicker();
  if (_heartbeatTimeout) { clearTimeout(_heartbeatTimeout); _heartbeatTimeout = null; }
  const hbPill = document.getElementById('run-pill-heartbeat');
  if (hbPill) hbPill.classList.remove('pulse', 'is-amber');
  if (unlockPrompt) {
    setRunning(false);
    setPromptLocked(false);
  } else {
    lockPromptAsCompleted();
  }
}

function lockPromptAsCompleted() {
  setPromptLocked(true);
  document.getElementById('btn-run').disabled = true;
  document.getElementById('btn-stop').disabled = true;
  document.getElementById('btn-example').classList.add('hidden');
  document.getElementById('btn-edit').classList.add('hidden');
  clearThinkingPlaceholders();
}

function connectSSE(runId) {
  if (state.sseSource) state.sseSource.close();
  const src = new EventSource(`/api/events?run_id=${encodeURIComponent(runId)}`);
  state.sseSource = src;
  if (!state.runStartedAt) state.runStartedAt = Date.now();

  // Fires first on every run — carries {mode, autonomous, backends,
  // caps, seed, fast_path}. applyMode() reads state.runMeta.autonomous
  // to keep the confirm/scrap buttons hidden on hpc/prod runs.
  src.addEventListener('run_meta', e => {
    state.runMeta = JSON.parse(e.data);
    applyMode();
    renderRunHeaderStrip();
    setConnectionPill('connected');
    const modeLabel = state.runMeta.autonomous
      ? `${state.runMeta.mode} (autonomous)`
      : state.runMeta.mode;
    pushActivity({
      level: 'agent',
      text: `Run started in ${modeLabel} mode. Backend: ${backendLabel(state.runMeta)}.`,
    });
  });

  src.addEventListener('heartbeat', () => {
    pulseHeartbeatPill();
    setConnectionPill('connected');
    _resetReconnectState();  // successful heartbeat clears retry backoff
    _armHeartbeatStallWatcher();
  });

  src.addEventListener('open', () => {
    setConnectionPill('connected');
    _resetReconnectState();
    _armHeartbeatStallWatcher();
  });

  src.addEventListener('step', e => {
    _bumpAlive();
    const payload = JSON.parse(e.data);
    const { step, status } = payload;
    if (status === 'running') stepRunning(step);
    else if (status === 'done') stepDone(step);
    else if (status === 'error') stepError(step);
    else if (status === 'warning') _stepClass(step, 'warning');
    else if (status === 'skipped') {
      markStepSkipped(step, payload);
      pushActivity({
        level: 'info',
        text: `${STEP_LABELS[step] || step} skipped — ${payload.reason || 'not applicable'}.`,
        sectionId: STEP_TO_SECTION[step],
      });
    }
    // When objectives get translated to a Python program, surface the
    // rationale so the physicist can see how their free-text objective
    // became executable code — 'regex_fallback' means the LLM path didn't
    // fire, otherwise the LLM generated fresh source.
    if (step === 'step-objectives' && status === 'done' && payload.program_rationale) {
      const via = payload.program_name === 'regex_fallback'
        ? 'via deterministic fallback'
        : 'via LLM';
      pushActivity({
        level: 'agent',
        text: `Objective translated to Python (${via}): ${payload.program_rationale}`,
        sectionId: STEP_TO_SECTION[step],
      });
    }
  });

  src.addEventListener('thinking', e => {
    const { active, step } = JSON.parse(e.data);
    if (active) showThinkingFor(step);
    else clearThinkingPlaceholders(step);
  });

  src.addEventListener('section', e => {
    const id = JSON.parse(e.data).id;
    // sec-requirements and sec-results are populated by dedicated data
    // events (requirements / report) that show the section AFTER the
    // form/report content is rendered. Suppress the plain section-show
    // for those so the card doesn't flash blank while the LLM is still
    // thinking; other sections open on this event as before.
    if (id === 'sec-requirements' || id === 'sec-results') return;
    showSection(id);
  });

  src.addEventListener('requirements', e => {
    const reqs = JSON.parse(e.data);
    state.lastRequirements = reqs;
    renderRequirements(reqs);
    // Reveal the card only after the form has been populated, so the
    // user sees the parsed content pop in cleanly instead of an empty
    // section that fills a beat later.
    showSection('sec-requirements');
    setPromptLocked(false);
    applyMode();
    document.getElementById('btn-edit').classList.add('hidden');
    const goal = (reqs && reqs.goal) ? reqs.goal.slice(0, 80) : 'the request';
    pushActivity({
      level: 'agent',
      text: `Parsed requirements: "${goal}${reqs && reqs.goal && reqs.goal.length > 80 ? '…' : ''}".`,
      sectionId: 'sec-requirements',
    });
  });

  src.addEventListener('plan_redesigning', e => {
    const { reason } = JSON.parse(e.data);
    pushActivity({ level: 'warn', text: 'Planner is preparing a lattice redesign. Reason: ' + reason });
  });
  src.addEventListener('redesign_outcome', e => {
    const { message, reason } = JSON.parse(e.data);
    pushActivity({ level: 'warn', text: message + ' Reason: ' + reason, sectionId: 'sec-lattice' });
  });

  src.addEventListener('lattice', e => {
    const design = JSON.parse(e.data);
    state.lastLattice = design;
    renderLattice(design);
    const n = design && design.elements ? design.elements.length : 0;
    pushActivity({
      level: 'agent',
      text: `Lattice proposed: ${design.name || 'design'} (${n} element${n === 1 ? '' : 's'}).`,
      sectionId: 'sec-lattice',
    });
  });

  src.addEventListener('simulation', e => {
    state.lastSimulation = JSON.parse(e.data);
  });

  src.addEventListener('chromaticity', e => {
    state.lastChromaticity = JSON.parse(e.data);
    renderPreEvalChromaticity(state.lastChromaticity);
  });

  src.addEventListener('variables_skipped', e => {
    const data = JSON.parse(e.data);
    renderSkippedVariables(data.skipped || {});
  });

  src.addEventListener('best_solution', e => {
    const best = JSON.parse(e.data);
    state.lastBestSolution = best;
    renderBestSolution(best);
  });

  src.addEventListener('report', e => {
    const payload = JSON.parse(e.data);
    renderReport(payload);
    // Reveal sec-results only after the report is rendered (the
    // section event was suppressed above for the same reason as
    // sec-requirements — no blank flash while the LLM is thinking).
    showSection('sec-results');
    pushActivity({
      level: 'ok',
      text: payload.deterministic
        ? 'Report ready (deterministic — no LLM needed).'
        : 'Report ready.',
      sectionId: 'sec-results',
    });
  });

  src.addEventListener('report_error', e => {
    const message = JSON.parse(e.data).message;
    const body = document.getElementById('results-body');
    if (body) {
      body.innerHTML = `<div class="sim-error">Report generation failed: ${esc(message)}</div>`;
    }
    showSection('sec-results');
    pushActivity({ level: 'error', text: `Report failed — ${(message || '').slice(0, 140)}.`, sectionId: 'sec-results', title: message });
  });

  src.addEventListener('budget_pending', e => {
    renderBudgetCard(JSON.parse(e.data));
  });

  src.addEventListener('budget_set', e => {
    const data = JSON.parse(e.data);
    const card = document.getElementById('budget-body');
    if (card) {
      card.innerHTML = `<div class="opt-budget-locked">Optimization budget set to <strong>${data.budget}</strong> evaluations.</div>`;
    }
  });

  src.addEventListener('optimization_problem', e => {
    state.optimizationProblem = JSON.parse(e.data);
    state.optimizationResult = null;
    state.optimizationIterations = [];
    renderOptimization({ status: 'running' });
  });

  src.addEventListener('optimization_iter', e => {
    _bumpAlive();
    state.optimizationIterations.push(JSON.parse(e.data));
    // Bound memory for very long runs — a 30-day HPC job with 1 Hz iters
    // is 2.6M points; decimate every time we cross the cap.
    if (state.optimizationIterations.length > ITERATION_HARD_CAP) {
      state.optimizationIterations = _capIterations(state.optimizationIterations);
    }
    renderOptimization({ status: 'running' });
  });

  src.addEventListener('optimization', e => {
    state.optimizationResult = JSON.parse(e.data);
    renderOptimization({ status: 'final', result: state.optimizationResult });
  });

  src.addEventListener('optimization_skipped', e => {
    renderOptimizationSkipped(JSON.parse(e.data).reason);
  });

  // Multi-stage orchestrator events (step 3 commit 5). Legacy runs never
  // fire these; sec-stages stays hidden. Multi-stage runs get one card
  // per stage in the accordion under sec-stages.
  src.addEventListener('stage_started', e => {
    const evt = JSON.parse(e.data);
    upsertStage(evt.stage_id, {
      spec: evt.payload.spec,
      status: 'running',
      index: evt.stage_index,
      total: evt.total_stages,
    });
    showSection('sec-stages');
    renderStages();
    const desc = (evt.payload.spec && evt.payload.spec.description) || evt.stage_id;
    pushActivity({
      level: 'agent',
      text: `Starting stage ${evt.stage_index + 1} of ${evt.total_stages}: ${desc}.`,
      stageId: evt.stage_id,
    });
  });

  src.addEventListener('stage_program', e => {
    // Per-stage ObjectiveProgram: fires between stage_started and
    // stage_iter with the LLM- or regex-generated residual function that
    // will define BO's loss surface for THIS stage (may differ from the
    // whole-run program the step-objectives event surfaced). Store on the
    // stage so renderStageCard can show its rationale next to the metrics.
    const evt = JSON.parse(e.data);
    upsertStage(evt.stage_id, {
      program: {
        name: evt.payload.program_name,
        rationale: evt.payload.program_rationale,
        source: evt.payload.program_source,
      },
    });
    renderStages();
    if (evt.payload.program_rationale) {
      const via = evt.payload.program_name === 'regex_fallback'
        ? 'via deterministic fallback'
        : 'via LLM';
      pushActivity({
        level: 'agent',
        text: `Stage ${evt.stage_id} objective (${via}): ${evt.payload.program_rationale}`,
        stageId: evt.stage_id,
      });
    }
  });

  src.addEventListener('stage_iter', e => {
    _bumpAlive();
    const evt = JSON.parse(e.data);
    upsertStage(evt.stage_id, { latestIter: evt.payload });
    renderStages();
  });

  src.addEventListener('stage_done', e => {
    const evt = JSON.parse(e.data);
    upsertStage(evt.stage_id, {
      status: 'done',
      result: evt.payload.result,
    });
    renderStages();
    const r = evt.payload.result || {};
    const loss = r.optimization_result && r.optimization_result.best_loss;
    const lossText = Number.isFinite(loss) ? ` best loss ${fmtLoss(loss)}` : '';
    pushActivity({
      level: 'ok',
      text: `Stage ${evt.stage_id} done.${lossText}`,
      stageId: evt.stage_id,
    });
  });

  src.addEventListener('stage_failed', e => {
    const evt = JSON.parse(e.data);
    upsertStage(evt.stage_id, {
      status: 'error',
      result: evt.payload.result,
      error: evt.payload.error,
    });
    renderStages();
    pushActivity({
      level: 'error',
      text: `Stage ${evt.stage_id} failed — ${(evt.payload.error || 'unknown').slice(0, 140)}.`,
      stageId: evt.stage_id,
      title: evt.payload.error,
    });
  });

  src.addEventListener('stage_aborted', e => {
    const evt = JSON.parse(e.data);
    upsertStage(evt.stage_id, {
      status: 'aborted',
      result: evt.payload.result,
      reason: evt.payload.reason,
    });
    renderStages();
    pushActivity({
      level: 'warn',
      text: `Judge vetoed stage ${evt.stage_id} — ${(evt.payload.reason || '').slice(0, 140) || 'no reason given'}.`,
      stageId: evt.stage_id,
      title: evt.payload.reason,
    });
    notifyIfHidden(
      `Stage ${evt.stage_id} aborted by judge`,
      (evt.payload.reason || '').slice(0, 140),
    );
  });

  src.addEventListener('stage_skipped', e => {
    const evt = JSON.parse(e.data);
    upsertStage(evt.stage_id, {
      status: 'skipped',
      reason: evt.payload.reason,
    });
    renderStages();
    pushActivity({
      level: 'info',
      text: `Stage ${evt.stage_id} skipped — ${(evt.payload.reason || 'not applicable').slice(0, 140)}.`,
      stageId: evt.stage_id,
    });
  });

  src.addEventListener('stage_verdict', e => {
    const evt = JSON.parse(e.data);
    upsertStage(evt.stage_id, { verdict: evt.payload.verdict });
    renderStages();
    const v = evt.payload.verdict || {};
    // Placeholder verdicts (fast-path, no LLM) carry confidence=0 — skip
    // those in the activity feed; they're not a real judgement.
    if (!Number.isFinite(v.confidence) || v.confidence <= 0) return;
    const conf = v.confidence.toFixed(2);
    pushActivity({
      level: v.feasible ? 'ok' : 'warn',
      text: `Judge on ${evt.stage_id}: ${v.feasible ? 'feasible' : 'infeasible'} (conf ${conf}) — ${(v.reason || '').slice(0, 140)}.`,
      stageId: evt.stage_id,
      title: v.reason,
    });
  });

  src.addEventListener('stage_retry_attempting', e => {
    // Step-6 retry: freeze the losing attempt's verdict + loss into a
    // pending pill so the card can show "attempt 2 of 3" even before the
    // next attempt's stage_verdict arrives. The final list of
    // prior_attempts arrives with stage_done via result.prior_attempts,
    // so this only feeds the mid-retry UI.
    const evt = JSON.parse(e.data);
    const existing = state.stages[evt.stage_id] || {};
    const pending = existing.pendingRetries || [];
    pending.push({
      attempt_index: pending.length,
      best_loss: evt.payload.prior_loss,
      verdict: existing.verdict || null,
    });
    upsertStage(evt.stage_id, {
      pendingRetries: pending,
      currentAttempt: evt.payload.attempt,
      maxAttempts: evt.payload.max_attempts,
      // Reset the per-iter buffer so the next attempt's loss chart
      // doesn't stack on the losing attempt's trace.
      latestIter: null,
    });
    renderStages();
    pushActivity({
      level: 'warn',
      text: `Retrying ${evt.payload.stage_id} — attempt ${evt.payload.attempt} of ${evt.payload.max_attempts} (prior loss ${fmtLoss(evt.payload.prior_loss)}).`,
      stageId: evt.payload.stage_id,
    });
  });

  src.addEventListener('sparse_eval_iter', e => {
    _bumpAlive();
    const iter = JSON.parse(e.data);
    if (state.sparseResetPending || iter.i === 0) {
      state.sparseIterations = [];
      state.sparseResult = null;
      state.sparseVerdict = null;
      state.sparseResetPending = false;
    }
    state.sparseIterations.push(iter);
    if (state.sparseIterations.length > ITERATION_HARD_CAP) {
      state.sparseIterations = _capIterations(state.sparseIterations);
    }
    renderSparseEval({ status: 'running' });
  });

  src.addEventListener('preeval_done', e => {
    const data = JSON.parse(e.data);
    state.sparseResult = data.sparse_result;
    state.sparseVerdict = data.verdict;
    renderSparseEval({ status: 'final' });
    const v = data.verdict || {};
    const feasible = v.feasible === true;
    pushActivity({
      level: feasible ? 'ok' : 'warn',
      text: `Pre-eval verdict: ${feasible ? 'feasible' : 'infeasible'} — ${(v.reason || '').slice(0, 120) || 'no reason given'}.`,
      sectionId: 'sec-preeval',
      title: v.reason || undefined,
    });
  });

  src.addEventListener('preeval_skipped', e => {
    const reason = JSON.parse(e.data).reason;
    document.getElementById('preeval-body').innerHTML =
      `<div class="sim-warn">Pre-eval skipped: ${esc(reason)}</div>`;
  });

  src.addEventListener('preeval_error', e => {
    const message = JSON.parse(e.data).message;
    document.getElementById('preeval-body').innerHTML =
      `<div class="sim-error">Pre-eval verdict failed: ${esc(message)}</div>`;
  });

  src.addEventListener('retry_attempting', e => {
    const data = JSON.parse(e.data);
    state.retryHistory.push(data.prior);
    // Lazy reset: keep prior attempt's chart until the next attempt's first
    // sparse iter actually arrives (handled in sparse_eval_iter at index 0).
    state.sparseResetPending = true;
    showRetryBanner(data.attempt, data.max_attempts, data.prior);
    renderRetryHistory();
    showSection('sec-retries');
  });

  src.addEventListener('candidate_history_final', e => {
    const data = JSON.parse(e.data);
    state.retryHistory = data.candidates || [];
    state.winnerAttemptIndex = data.winner_attempt_index ?? null;
    renderRetryHistory();
    hideRetryBanner();
    if (state.retryHistory.length) showSection('sec-retries');
  });

  src.addEventListener('winner_selected', e => {
    const data = JSON.parse(e.data);
    state.winnerAttemptIndex = data.attempt_index ?? null;
    renderRetryHistory();
    hideRetryBanner();
  });

  src.addEventListener('restart', e => {
    const data = JSON.parse(e.data);
    resetUI();
    document.getElementById('prompt-input').value = data.prompt || state.lastPrompt;
  });

  src.addEventListener('error_msg', e => {
    const message = JSON.parse(e.data).message || 'An error occurred.';
    showError(message);
    pushActivity({ level: 'error', text: message, title: message });
    notifyIfHidden('Accelerator run failed', message.slice(0, 140));
    markTabTitleTerminal('error');
    onPipelineEnd();
  });

  src.addEventListener('done', () => {
    if (state.mode === 'run') {
      state.mode = 'done';
      applyMode();
    }
    pushActivity({ level: 'ok', text: 'Pipeline complete.' });
    const bestLoss = state.lastBestSolution && state.lastBestSolution.best_loss;
    const summary = Number.isFinite(bestLoss)
      ? `Best loss: ${fmtLoss(bestLoss)}`
      : 'Run finished — check the report.';
    notifyIfHidden('Accelerator run finished', summary);
    markTabTitleTerminal('done');
    onPipelineEnd({ unlockPrompt: false });
  });

  src.onerror = () => {
    // Do NOT declare the run over on the first transient hiccup — that
    // was fatal for HPC where a wifi blip or proxy timeout is routine
    // over a multi-day run. Instead, close this EventSource and let the
    // reconnection layer retry with backoff. Real terminal events
    // (`done`, `error_msg`) already fire onPipelineEnd on their own.
    if (!state.runId) return;
    if (src.readyState === EventSource.CLOSED) {
      // Browser has definitively given up on this specific socket.
      if (state.sseSource === src) state.sseSource = null;
    }
    _scheduleReconnect(state.runId);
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
  // Loose schema (post-#133 / #139): the source of truth is `goal`,
  // `incoming` (1-of-3 union: described / file / periodic),
  // `objectives[]`, `constraints[]`, `available_elements[]`, `notes`.
  // Legacy top-level `beam` / `target` are gone; the beam form now
  // hangs off `incoming.beam.*` when the discriminator is 'described'.
  const incoming = reqs.incoming || {};
  const beam = (incoming.kind === 'described' && incoming.beam) ? incoming.beam : {};
  const tx = beam.twiss_x || {};
  const ty = beam.twiss_y || {};
  const notes = reqs.notes || {};
  const objectives = Array.isArray(reqs.objectives) ? reqs.objectives : [];
  const constraints = Array.isArray(reqs.constraints) ? reqs.constraints : [];
  const availableElements = Array.isArray(reqs.available_elements) ? reqs.available_elements : [];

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

  const chipRow = (items, label, empty) => {
    if (!items.length) {
      return `
        <section class="req-chip-section">
          <h5>${label}</h5>
          <p class="req-chip-empty">${esc(empty)}</p>
        </section>`;
    }
    const chips = items.map(s => `<span class="req-chip">${esc(s)}</span>`).join('');
    return `
      <section class="req-chip-section">
        <h5>${label} <span class="req-chip-count">${items.length}</span></h5>
        <div class="req-chips">${chips}</div>
      </section>`;
  };

  let incomingBlock = '';
  if (incoming.kind === 'file') {
    incomingBlock = `
      <section class="req-incoming req-incoming-file">
        <h4>Incoming beam <span class="req-incoming-tag">from file</span></h4>
        <p class="req-incoming-path"><code>${esc(incoming.path || '')}</code></p>
      </section>`;
  } else if (incoming.kind === 'gaussian_profile') {
    const field = (label, key) =>
      `<dt>${label}</dt><dd>${num('incoming.' + key, incoming[key], true)}</dd>`;
    incomingBlock = `
      <section class="req-incoming">
        <h4>Incoming beam <span class="req-incoming-tag">Gaussian profile</span></h4>
        <p>Tracking assumes an uncoupled waist. Supply RMS divergences for the angular distribution.</p>
        <dl>
          <dt>Particle</dt><dd>${sel('incoming.particle', incoming.particle || '', ['', 'electron', 'positron', 'proton'])}</dd>
          ${field('Kinetic energy (eV)', 'energy_eV')}
          ${incoming.rms_radius_m != null
            ? field('RMS radius (m), √⟨x² + y²⟩', 'rms_radius_m')
            : field('RMS x (m)', 'sigma_x_m') + field('RMS y (m)', 'sigma_y_m')}
          ${field('RMS x′ (rad)', 'sigma_xp_rad')}
          ${field('RMS y′ (rad)', 'sigma_yp_rad')}
          ${field('RMS bunch length cσₜ (m)', 'bunch_length_m')}
          ${field('Relative energy spread (default 0)', 'energy_spread')}
          ${field('Bunch charge (C)', 'bunch_charge_C')}
        </dl>
      </section>`;
  } else if (incoming.kind === 'periodic') {
    incomingBlock = `
      <section class="req-incoming req-incoming-periodic">
        <h4>Incoming beam <span class="req-incoming-tag req-incoming-tag-warn">periodic solution</span></h4>
        <p class="req-incoming-note">Match-condition solver — not yet implemented in this build.</p>
      </section>`;
  } else {
    // 'described' or missing: render the editable beam form. Paths use
    // the loose-schema shape (incoming.beam.*) so a Confirm round-trip
    // rebuilds a valid ParsedRequirements from collectEdits().
    incomingBlock = `
      <section class="req-incoming req-incoming-described">
        <h4>Incoming beam <span class="req-incoming-tag">described</span></h4>
        <div class="req-grid">
          <section>
            <h5>Beam</h5>
            <dl>
              <dt>Particle</dt><dd>${sel('incoming.beam.particle', beam.particle || 'proton', ['proton', 'electron', 'positron'])}</dd>
              <dt>Energy${REQ}</dt><dd>${num('incoming.beam.energy_eV', beam.energy_eV)}</dd>
              <dt>σ_E / E</dt><dd>${num('incoming.beam.energy_spread', beam.energy_spread, true)}</dd>
              <dt>Bunch charge</dt><dd>${num('incoming.beam.bunch_charge_C', beam.bunch_charge_C, true)}</dd>
              <dt>σ_z</dt><dd>${num('incoming.beam.bunch_length_m', beam.bunch_length_m, true)}</dd>
              <dt>ε_x norm${REQ}</dt><dd>${num('incoming.beam.emittance_x_normalized_m_rad', beam.emittance_x_normalized_m_rad)}</dd>
              <dt>ε_y norm${REQ}</dt><dd>${num('incoming.beam.emittance_y_normalized_m_rad', beam.emittance_y_normalized_m_rad)}</dd>
            </dl>
          </section>
          <section>
            <h5>Twiss (incoming)</h5>
            <dl>
              <dt>β_x${REQ}</dt><dd>${num('incoming.beam.twiss_x.beta_m', tx.beta_m)}</dd>
              <dt>α_x</dt><dd>${num('incoming.beam.twiss_x.alpha', tx.alpha)}</dd>
              <dt>β_y${REQ}</dt><dd>${num('incoming.beam.twiss_y.beta_m', ty.beta_m)}</dd>
              <dt>α_y</dt><dd>${num('incoming.beam.twiss_y.alpha', ty.alpha)}</dd>
              <dt>η_x</dt><dd>${num('incoming.beam.twiss_x.dispersion_m', tx.dispersion_m, true)}</dd>
              <dt>η_y</dt><dd>${num('incoming.beam.twiss_y.dispersion_m', ty.dispersion_m, true)}</dd>
            </dl>
          </section>
        </div>
      </section>`;
  }

  body.innerHTML = `
    <div class="req-header">
      <h3 class="req-goal"><span class="req-goal-label">Goal</span> ${esc(reqs.goal || '—')}</h3>
      <div class="req-chip-grid">
        ${chipRow(objectives, 'Objectives', 'No structured objectives — the AI will minimize final β by default.')}
        ${chipRow(constraints, 'Constraints', 'No structural constraints declared.')}
        ${reqs.tunable_element_kinds?.length ? chipRow(reqs.tunable_element_kinds, 'Requested tuning kinds', '') : ''}
        ${chipRow(availableElements, 'Available elements', 'No inventory declared — the AI can pick any element.')}
      </div>
    </div>
    <p class="req-incoming-note">Optimization backend: <strong>${incoming.kind === 'periodic' ? 'Elegant (matched periodic optics)' : 'Cheetah (particle tracking)'}</strong></p>
    ${incomingBlock}
    <div class="req-notes">
      ${notesBox('notes.beam', notes.beam, 'Beam notes', 'Anything about the incoming beam that did not fit above — source, jitter, halo, etc.')}
      ${notesBox('notes.lattice', notes.lattice, 'Lattice notes', 'Topology hints, available space, magnet inventory, mechanical constraints.')}
      ${notesBox('notes.goal', notes.goal, 'Goal notes', "Success criterion in the user's own words.")}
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
  transverse_deflecting_cavity: 'lat-cavity',
  hcor: 'lat-corrector',
  vcor: 'lat-corrector',
  monitor: 'lat-monitor',
  marker: 'lat-marker',
};

const ELEMENT_LABEL = {
  drift: 'Drift', quadrupole: 'Quad', sextupole: 'Sext', octupole: 'Oct',
  dipole: 'Dipole', solenoid: 'Solenoid', cavity: 'Cavity', transverse_deflecting_cavity: 'Transverse deflecting cavity',
  hcor: 'H-cor', vcor: 'V-cor', monitor: 'BPM', marker: 'Marker',
};

function fmtParam(v) {
  if (v == null || !Number.isFinite(v)) return null;
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a < 0.01 || a >= 10000) return v.toExponential(2);
  return Number(v.toPrecision(4)).toString();
}

function bothOrEither(physical, normalized) {
  const parts = [normalized, physical].filter(Boolean);
  return parts.length ? parts.join(' · ') : '—';
}

function elementKeyParam(el) {
  switch (el.kind) {
    case 'quadrupole': {
      const k1 = fmtParam(el.k1_1_per_m2);
      const g = fmtParam(el.gradient_T_per_m);
      return bothOrEither(
        g  ? `G = ${g} T/m`  : null,
        k1 ? `k1 = ${k1} m⁻²` : null,
      );
    }
    case 'sextupole': {
      const k2 = fmtParam(el.k2_1_per_m3);
      const g2 = fmtParam(el.gradient2_T_per_m2);
      return bothOrEither(
        g2 ? `G'' = ${g2} T/m²` : null,
        k2 ? `k2 = ${k2} m⁻³`   : null,
      );
    }
    case 'octupole': {
      const k3 = fmtParam(el.k3_1_per_m4);
      const g3 = fmtParam(el.gradient3_T_per_m3);
      return bothOrEither(
        g3 ? `G''' = ${g3} T/m³` : null,
        k3 ? `k3 = ${k3} m⁻⁴`    : null,
      );
    }
    case 'dipole': {
      const ang = fmtParam(el.bend_angle_rad != null ? el.bend_angle_rad * 1000 : null);
      const b   = fmtParam(el.field_T);
      return bothOrEither(
        b   ? `B = ${b} T`        : null,
        ang ? `θ = ${ang} mrad`   : null,
      );
    }
    case 'solenoid': {
      const k = fmtParam(el.k_1_per_m);
      const b = fmtParam(el.field_T);
      return bothOrEither(
        b ? `B_z = ${b} T`   : null,
        k ? `k = ${k} m⁻¹`   : null,
      );
    }
    case 'transverse_deflecting_cavity':
    case 'cavity':     return `${(el.voltage_V / 1e6).toFixed(2)} MV @ ${(el.frequency_Hz / 1e6).toFixed(1)} MHz`;
    case 'hcor':
    case 'vcor': {
      const angMicro = fmtParam(el.angle_rad != null ? el.angle_rad * 1e6 : null);
      const bl       = fmtParam(el.field_integral_T_m);
      return bothOrEither(
        bl       ? `B·L = ${bl} T·m`   : null,
        angMicro ? `${angMicro} μrad`  : null,
      );
    }
    default:           return '—';
  }
}

function elementBlockClass(el) {
  if (el.kind === 'quadrupole') {
    const strength = el.k1_1_per_m2 ?? el.gradient_T_per_m;
    return (strength != null && strength >= 0) ? 'lat-quad-f' : 'lat-quad-d';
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

function fmtNum(v, digits = 4) {
  if (v == null || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

function fmtMm(vm, digits = 3) {
  if (vm == null || !Number.isFinite(vm)) return '—';
  return (vm * 1e3).toFixed(digits);
}

const TT = {
  s:     'Longitudinal position along the lattice, from the entrance.',
  betaX: 'Horizontal Twiss β — envelope amplitude in the x plane. Beam size σ_x = √(β_x · ε_x).',
  alphaX:'Horizontal Twiss α — describes whether the x envelope is converging (positive) or diverging (negative). Zero at a waist.',
  betaY: 'Vertical Twiss β — envelope amplitude in the y plane. Beam size σ_y = √(β_y · ε_y).',
  alphaY:'Vertical Twiss α — describes whether the y envelope is converging (positive) or diverging (negative). Zero at a waist.',
  sigX:  'Horizontal 1-sigma beam size (one standard deviation of the x distribution).',
  sigY:  'Vertical 1-sigma beam size (one standard deviation of the y distribution).',
};

function renderBetaPlot(points, elements) {
  const samples = points
    .map(p => ({ s: p.s_m, bx: p.beta_x_m, by: p.beta_y_m }))
    .filter(s => Number.isFinite(s.s) && Number.isFinite(s.bx) && Number.isFinite(s.by));
  if (samples.length < 2) return '';

  const W = 800, H = 280;
  const M = { top: 16, right: 16, bottom: 72, left: 56 };
  const innerW = W - M.left - M.right;
  const innerH = H - M.top - M.bottom;
  const stripH = 18;
  const stripY = H - 44;
  const sAxisY = stripY - 4;

  const sMin = samples[0].s;
  const sMax = samples[samples.length - 1].s;
  const sSpan = Math.max(1e-9, sMax - sMin);
  const betaMax = Math.max(...samples.flatMap(p => [p.bx, p.by]));
  const yTop = niceCeil(betaMax * 1.05);
  const yScale = innerH / Math.max(1e-9, yTop);
  const x = s => M.left + ((s - sMin) / sSpan) * innerW;
  const y = b => M.top + innerH - b * yScale;

  const polyX = samples.map(p => `${x(p.s).toFixed(1)},${y(p.bx).toFixed(1)}`).join(' ');
  const polyY = samples.map(p => `${x(p.s).toFixed(1)},${y(p.by).toFixed(1)}`).join(' ');
  const dotsX = samples.map(p =>
    `<circle cx="${x(p.s).toFixed(1)}" cy="${y(p.bx).toFixed(1)}" r="2.5" class="sim-plot-dot-x"><title>s = ${p.s.toFixed(3)} m · β_x = ${p.bx.toFixed(3)} m</title></circle>`,
  ).join('');
  const dotsY = samples.map(p =>
    `<circle cx="${x(p.s).toFixed(1)}" cy="${y(p.by).toFixed(1)}" r="2.5" class="sim-plot-dot-y"><title>s = ${p.s.toFixed(3)} m · β_y = ${p.by.toFixed(3)} m</title></circle>`,
  ).join('');

  const yTicks = niceTicks(0, yTop, 4);
  const grid = yTicks.map(t =>
    `<line x1="${M.left}" x2="${M.left + innerW}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}"/>`,
  ).join('');
  const yLabels = yTicks.map(t =>
    `<text x="${M.left - 6}" y="${(y(t) + 3).toFixed(1)}" text-anchor="end">${formatTick(t)}</text>`,
  ).join('');

  const sTicks = niceTicks(sMin, sMax, 6);
  const xLabels = sTicks.map(t =>
    `<text x="${x(t).toFixed(1)}" y="${sAxisY}" text-anchor="middle">${formatTick(t)}</text>`,
  ).join('');

  let strip = '';
  let sCursor = sMin;
  for (const el of elements) {
    const len = el.length_m || 0;
    if (len <= 0) { continue; }
    const ex1 = x(sCursor);
    const ex2 = x(sCursor + len);
    const w = Math.max(1, ex2 - ex1);
    strip += `<rect x="${ex1.toFixed(1)}" y="${stripY}" width="${w.toFixed(1)}" height="${stripH}" class="${elementBlockClass(el)}"><title>${esc(el.name)} · ${ELEMENT_LABEL[el.kind] || el.kind} · ${len} m</title></rect>`;
    sCursor += len;
  }

  const yAxisLabel = `<text class="sim-plot-axis-title" x="16" y="${(M.top + innerH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90, 16, ${(M.top + innerH / 2).toFixed(1)})">β (m)</text>`;
  const xAxisLabel = `<text class="sim-plot-axis-title" x="${(M.left + innerW / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle">s (m)</text>`;

  const legend = `
    <g class="sim-plot-legend" transform="translate(${M.left + 8}, ${M.top + 4})">
      <line x1="0" y1="6" x2="14" y2="6" class="sim-plot-betax"/>
      <text x="20" y="9">β_x</text>
      <line x1="48" y1="6" x2="62" y2="6" class="sim-plot-betay"/>
      <text x="68" y="9">β_y</text>
    </g>
  `;

  return `
    <div class="sim-plot">
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Beta function along s">
        <g class="sim-plot-grid">${grid}</g>
        <g class="sim-plot-axis">${yLabels}${xLabels}</g>
        ${yAxisLabel}${xAxisLabel}
        <polyline class="sim-plot-betax" points="${polyX}"/>
        <polyline class="sim-plot-betay" points="${polyY}"/>
        ${dotsX}${dotsY}
        <g class="sim-plot-strip">${strip}</g>
        ${legend}
      </svg>
    </div>
  `;
}

function renderPerElementTable(points, elements) {
  const labelForRow = (i) => {
    if (i === 0) return '<span class="sim-row-label-muted">Entrance</span>';
    const el = elements[i - 1];
    if (!el) return '—';
    const kind = ELEMENT_LABEL[el.kind] || el.kind;
    return `<span class="lat-tag ${elementBlockClass(el)}">${kind}</span> <code>${esc(el.name)}</code>`;
  };
  const rows = points.map((pt, i) => `
    <tr>
      <td>${labelForRow(i)}</td>
      <td>${fmtNum(pt.s_m, 3)}</td>
      <td>${fmtNum(pt.beta_x_m)}</td>
      <td>${fmtNum(pt.alpha_x)}</td>
      <td>${fmtNum(pt.beta_y_m)}</td>
      <td>${fmtNum(pt.alpha_y)}</td>
      <td>${fmtMm(pt.sigma_x_m)}</td>
      <td>${fmtMm(pt.sigma_y_m)}</td>
    </tr>
  `).join('');
  return `
    <table class="sim-table">
      <thead><tr>
        <th>Snapshot</th>
        <th title="${TT.s}">s (m)</th>
        <th title="${TT.betaX}">β<sub>x</sub> (m)</th>
        <th title="${TT.alphaX}">α<sub>x</sub></th>
        <th title="${TT.betaY}">β<sub>y</sub> (m)</th>
        <th title="${TT.alphaY}">α<sub>y</sub></th>
        <th title="${TT.sigX}">σ<sub>x</sub> (mm)</th>
        <th title="${TT.sigY}">σ<sub>y</sub> (mm)</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function renderBudgetCard(payload) {
  const {
    suggested,
    parsed_from_prompt,
    num_variables,
    objective_description,
    autonomous,
    max_budget: maxBudget,
    run_mode: runMode,
  } = payload;
  const body = document.getElementById('budget-body');
  const fromPrompt = parsed_from_prompt != null;
  const source = fromPrompt
    ? `You asked for <strong>${parsed_from_prompt}</strong> evaluations in the prompt.`
    : `AI suggests <strong>${suggested}</strong> evaluations for ${num_variables} tunable variable${num_variables === 1 ? '' : 's'}.`;

  // Autonomous run (hpc-only): the pipeline already adopted the suggested
  // budget and moved on — render as a read-only receipt so the user can
  // see what the AI chose without a stale input field asking for a click
  // that will never come. Gate on runMode too so a stray autonomous flag in
  // dev/test doesn't flash the receipt pill (matches the header autonomy pill).
  if (autonomous && runMode === 'hpc') {
    const modeText = runMode ? ` in <code>${esc(runMode)}</code> mode` : '';
    const capText = maxBudget ? ` (mode cap: ${maxBudget})` : '';
    body.innerHTML = `
      <p class="opt-budget-source">${source}</p>
      <p class="opt-budget-objective"><strong>Objective:</strong> ${esc(objective_description)}</p>
      <p class="opt-budget-auto"><span class="opt-budget-auto-pill">Autonomous</span> AI adopted <strong>${suggested}</strong> evaluations${capText}${modeText} and is running the optimization now.</p>
    `;
    return;
  }

  const cap = maxBudget || 500;
  body.innerHTML = `
    <p class="opt-budget-source">${source}</p>
    <p class="opt-budget-objective"><strong>Objective:</strong> ${esc(objective_description)}</p>
    <div class="opt-budget-form">
      <label for="budget-input">Evaluations</label>
      <input id="budget-input" type="number" min="4" max="${cap}" step="1" value="${suggested}">
      <button class="btn btn-primary" id="btn-start-opt">▶ Start Optimization</button>
    </div>
    <p class="opt-budget-hint">Roughly 20% will be random seed points and 80% Bayesian. More evaluations → tighter convergence but longer runtime.</p>
  `;
  document.getElementById('btn-start-opt').addEventListener('click', submitBudget);
  document.getElementById('budget-input').focus();
  document.getElementById('budget-input').addEventListener('keydown', e => {
    if (e.key === 'Enter') submitBudget();
  });
}

async function submitBudget() {
  const input = document.getElementById('budget-input');
  const btn = document.getElementById('btn-start-opt');
  if (!input || !btn || !state.runId) return;
  const cap = parseInt(input.max, 10) || 500;
  const budget = parseInt(input.value, 10);
  if (!Number.isFinite(budget) || budget < 4 || budget > cap) {
    showError(`Budget must be an integer between 4 and ${cap}.`);
    return;
  }
  btn.disabled = true;
  input.disabled = true;
  try {
    const res = await fetch('/api/set_budget', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_id: state.runId, budget }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `Set budget failed (HTTP ${res.status})`);
    }
  } catch (e) {
    showError(e.message || 'Failed to set budget.');
    btn.disabled = false;
    input.disabled = false;
  }
}

// ---- Multi-stage accordion (step 3 commit 5) --------------------------

function upsertStage(stageId, patch) {
  const existing = state.stages[stageId] || {};
  state.stages[stageId] = { ...existing, ...patch };
  if (!state.stageOrder.includes(stageId)) state.stageOrder.push(stageId);
  renderStageTree();
}

function renderStages() {
  const container = document.getElementById('stages-accordion');
  if (!container) return;
  container.innerHTML = '';
  for (const sid of state.stageOrder) {
    container.appendChild(renderStageCard(sid, state.stages[sid]));
  }
  renderStageTree();
}

// Rebuild the left-rail stage sub-tree from state.stages / stageOrder.
// Rendered as a nested <ol> under the step-optimizer row, one <li> per
// stage. Rebuilt from scratch each call (~5 stages max in practice, so
// diffing would be premature); click on a stage row scrolls to that
// stage's accordion card in main.
function renderStageTree() {
  const optRow = document.querySelector('.tree-step[data-step-id="step-optimizer"]');
  if (!optRow) return;
  let sub = optRow.querySelector('.tree-stages');
  if (!state.stageOrder.length) {
    if (sub) sub.remove();
    return;
  }
  if (!sub) {
    sub = document.createElement('ol');
    sub.className = 'tree-stages';
    optRow.appendChild(sub);
  }
  sub.innerHTML = '';
  for (const sid of state.stageOrder) {
    const stage = state.stages[sid] || {};
    const li = document.createElement('li');
    li.className = 'tree-stage' + (stage.status ? ' ' + stage.status : '');
    li.dataset.stageId = sid;
    li.tabIndex = 0;
    const dot = document.createElement('span');
    dot.className = 'tree-dot';
    const label = document.createElement('span');
    label.className = 'tree-label';
    label.textContent = sid;
    li.appendChild(dot);
    li.appendChild(label);
    if (stage.currentAttempt && stage.maxAttempts) {
      const meta = document.createElement('span');
      meta.className = 'tree-meta';
      meta.textContent = `${stage.currentAttempt}/${stage.maxAttempts}`;
      li.appendChild(meta);
    }
    li.addEventListener('click', () => scrollToStage(sid));
    li.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); scrollToStage(sid); }
    });
    sub.appendChild(li);
  }
}

function scrollToStage(stageId) {
  const card = document.querySelector(`.stage-card[data-stage-id="${CSS.escape(stageId)}"]`);
  if (card && typeof card.scrollIntoView === 'function') {
    card.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
}

// One-time boot builder for the left-rail pipeline tree. Row-per-STEP,
// mirroring the horizontal pipeline-bar so _stepClass / showThinkingFor /
// clearThinkingPlaceholders / markStepSkipped can drive the same status
// classes onto both projections. Click a row → scrolls to that step's
// section (same behavior as clicking a pipe-step pill).
function buildPipelineTree() {
  const tree = document.getElementById('pipeline-tree');
  if (!tree) return;
  tree.innerHTML = '';
  STEPS.forEach((stepId, idx) => {
    const li = document.createElement('li');
    li.className = 'tree-step';
    li.dataset.stepId = stepId;
    li.tabIndex = 0;
    const dot = document.createElement('span');
    dot.className = 'tree-dot';
    const num = document.createElement('span');
    num.className = 'tree-num';
    num.textContent = (idx + 1).toString();
    const label = document.createElement('span');
    label.className = 'tree-label';
    label.textContent = STEP_LABELS[stepId] || stepId;
    li.appendChild(dot);
    li.appendChild(num);
    li.appendChild(label);
    const secId = STEP_TO_SECTION[stepId];
    if (secId) {
      const jump = () => {
        const sec = document.getElementById(secId);
        if (sec && sec.classList.contains('visible') && typeof sec.scrollIntoView === 'function') {
          sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      };
      li.addEventListener('click', jump);
      li.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); jump(); }
      });
    }
    tree.appendChild(li);
  });
}

function renderStageCard(stageId, stage) {
  const card = document.createElement('div');
  card.className = 'stage-card';
  card.dataset.stageId = stageId;
  const isRunning = stage.status === 'running';

  const header = document.createElement('div');
  header.className = 'stage-card-header';
  const idEl = document.createElement('div');
  idEl.className = 'stage-card-id';
  idEl.textContent = stageId;
  const descEl = document.createElement('div');
  descEl.className = 'stage-card-desc';
  descEl.textContent = stage.spec?.description || '';
  const statusEl = document.createElement('div');
  statusEl.className = `stage-card-status ${stage.status || ''}`;
  // Step-6 pill wording, in priority order:
  //  - mid-retry: "attempt N/M" (running, prior attempts recorded)
  //  - retried + accepted: "done (attempt N of M selected)"
  //  - retried + aborted:  "aborted after N attempts (judge veto)"
  //  - single-attempt aborted: "aborted (judge veto)"  [commit 1 wording]
  //  - otherwise: pre-step-6 status text  [byte-parity]
  const priorAttempts =
    stage.result?.prior_attempts?.length ?? stage.pendingRetries?.length ?? 0;
  const totalAttempts = priorAttempts + 1;
  if (stage.status === 'running' && stage.currentAttempt) {
    statusEl.textContent = `attempt ${stage.currentAttempt}/${stage.maxAttempts}`;
  } else if (stage.status === 'aborted' && priorAttempts > 0) {
    statusEl.textContent = `aborted after ${totalAttempts} attempts (judge veto)`;
  } else if (stage.status === 'aborted') {
    statusEl.textContent = 'aborted (judge veto)';
  } else if (stage.status === 'done' && priorAttempts > 0) {
    statusEl.textContent = `done (attempt ${totalAttempts} of ${totalAttempts} selected)`;
  } else {
    statusEl.textContent = stage.status || 'pending';
  }
  header.append(idEl, descEl, statusEl);

  const body = document.createElement('div');
  body.className = 'stage-card-body' + (isRunning ? '' : ' hidden');
  const bestLoss = stage.result?.optimization_result?.best_loss;
  const initialLoss = stage.result?.optimization_result?.initial_loss;
  const iters = stage.result?.optimization_result?.total_iterations
    ?? stage.latestIter?.total
    ?? null;
  if (initialLoss != null) body.appendChild(row('Initial loss', initialLoss.toExponential(3)));
  if (bestLoss != null) body.appendChild(row('Best loss', bestLoss.toExponential(3)));
  if (iters != null) body.appendChild(row('Iterations', String(iters)));
  if (stage.status === 'skipped' && stage.reason) body.appendChild(row('Skipped', stage.reason));
  if (stage.status === 'error' && stage.error) body.appendChild(row('Error', stage.error));
  if (stage.status === 'aborted' && stage.reason) body.appendChild(row('Aborted', stage.reason));

  // Step-6 attempt history. Prefer the finalized list from the winning
  // StageResult (arrives via stage_done); fall back to the in-flight
  // pendingRetries list while a stage is mid-retry. Only render the
  // block when there's actually history — single-attempt cards stay
  // byte-identical to pre-step-6 DOM.
  const attemptList = stage.result?.prior_attempts?.length
    ? stage.result.prior_attempts
    : (stage.pendingRetries?.length ? stage.pendingRetries : null);
  if (attemptList) {
    const wrap = document.createElement('div');
    wrap.className = 'stage-attempts';
    const heading = document.createElement('div');
    heading.className = 'stage-attempts-heading';
    heading.textContent = `Retry history (${attemptList.length} prior)`;
    wrap.appendChild(heading);
    attemptList.forEach((a, i) => wrap.appendChild(renderAttemptRow(a, i)));
    body.appendChild(wrap);
  }

  // Per-stage ObjectiveProgram (f8bb7a5): shows WHICH residual formula
  // this stage's optimizer is minimizing. 'llm_generated' means the LLM
  // wrote it fresh for this stage; 'regex_fallback' means the deterministic
  // template was used (LLM outage OR fast-path). Rendered as a small block
  // with the rationale text and an expandable source view — physicists
  // want to see the actual math BO ran against.
  if (stage.program && stage.program.name) {
    const wrap = document.createElement('div');
    wrap.className = 'stage-program';
    const label = document.createElement('div');
    label.className = 'stage-program-label';
    const via = stage.program.name === 'regex_fallback'
      ? 'via deterministic fallback'
      : 'via LLM';
    label.textContent = `Objective program (${via})`;
    wrap.appendChild(label);
    if (stage.program.rationale) {
      const rat = document.createElement('div');
      rat.className = 'stage-program-rationale';
      rat.textContent = stage.program.rationale;
      wrap.appendChild(rat);
    }
    if (stage.program.source) {
      const details = document.createElement('details');
      details.className = 'stage-program-source';
      const summary = document.createElement('summary');
      summary.textContent = 'Show source';
      const pre = document.createElement('pre');
      pre.textContent = stage.program.source;
      details.append(summary, pre);
      wrap.appendChild(details);
    }
    body.appendChild(wrap);
  }

  // Step-5 verdict chip. Hydrate from live SSE (stage.verdict) or from
  // persisted result.json (stage.result.verdict). Confidence 0.0 is the
  // placeholder emitted when no LLM was configured (fast path) — drop
  // the feasible/infeasible label entirely for those, because a
  // placeholder is not a judgement, and render as a distinct neutral
  // tone with plain "no LLM verdict (fast path)" text.
  const verdict = stage.verdict || stage.result?.verdict;
  if (verdict && verdict.reason) {
    const chip = document.createElement('div');
    const isPlaceholder = !(verdict.confidence > 0.0);
    let tone = 'neutral';
    if (!isPlaceholder) tone = verdict.feasible ? 'pass' : 'fail';
    chip.className = `stage-verdict-chip ${tone}` + (isPlaceholder ? ' stage-verdict-chip-placeholder' : '');
    const label = document.createElement('span');
    label.className = 'stage-verdict-chip-label';
    label.textContent = isPlaceholder
      ? 'no LLM verdict (fast path)'
      : (verdict.feasible ? 'feasible' : 'infeasible');
    chip.appendChild(label);
    if (!isPlaceholder) {
      const conf = document.createElement('span');
      conf.className = 'stage-verdict-chip-conf';
      conf.textContent = ` · ${(verdict.confidence ?? 0).toFixed(2)}`;
      chip.appendChild(conf);
    }
    const reason = document.createElement('div');
    reason.className = 'stage-verdict-chip-reason';
    reason.textContent = verdict.reason;
    chip.appendChild(reason);
    body.appendChild(chip);
  }

  header.addEventListener('click', () => body.classList.toggle('hidden'));
  card.append(header, body);
  return card;

  function row(label, value) {
    const r = document.createElement('div');
    r.className = 'stage-metric-row';
    const l = document.createElement('span');
    l.textContent = label;
    const v = document.createElement('span');
    v.textContent = value;
    r.append(l, v);
    return r;
  }
}

function renderAttemptRow(attempt, index) {
  // Renders one entry in the .stage-attempts list. Accepts the lean
  // shape emitted by orchestrator._dump_stage_result — {attempt_index,
  // best_loss, verdict:{next_action, reason}} — plus the mid-retry
  // pendingRetries shape which has the same three keys.
  const r = document.createElement('div');
  r.className = 'stage-attempt-row';
  const idx = document.createElement('span');
  idx.className = 'stage-attempt-idx';
  idx.textContent = `#${index + 1}`;
  const loss = document.createElement('span');
  loss.className = 'stage-attempt-loss';
  loss.textContent = attempt.best_loss != null
    ? attempt.best_loss.toExponential(3)
    : '—';
  const action = document.createElement('span');
  action.className = 'stage-attempt-action';
  action.textContent = attempt.verdict?.next_action || '—';
  const reason = document.createElement('div');
  reason.className = 'stage-attempt-reason';
  reason.textContent = attempt.verdict?.reason || '';
  const top = document.createElement('div');
  top.className = 'stage-attempt-top';
  top.append(idx, loss, action);
  r.append(top);
  if (reason.textContent) r.appendChild(reason);
  return r;
}

function hydrateStagesFromRun(runData) {
  // Called by loadRun/renderPastRun when a past-run's /api/run response
  // includes a non-legacy stages[] bundle. Populates state.stages so
  // renderStages produces the same accordion for replayed runs.
  const stages = runData?.stages || [];
  if (stages.length === 0 || (stages.length === 1 && stages[0].id === 'legacy')) return;
  state.stages = {};
  state.stageOrder = [];
  for (const bundle of stages) {
    const result = bundle.artifacts?.result || {};
    const spec = bundle.artifacts?.spec || {};
    // Per-stage ObjectiveProgram artifact (f8bb7a5) — hydrate so past-run
    // replay shows the same program block a live run does. The artifact
    // shape matches the stage_program SSE payload's inner fields.
    const objProg = bundle.artifacts?.objective_program;
    const program = objProg && objProg.name
      ? {
          name: objProg.name,
          rationale: objProg.rationale,
          source: objProg.source,
        }
      : undefined;
    // Past-run replay: an aborted stage's reason lives on verdict.reason
    // (persisted inside result.json) rather than on a separate SSE
    // payload. Thread it through so renderStageCard's 'Aborted' row
    // matches what live runs show.
    const reason = result.status === 'aborted'
      ? (result.verdict?.reason || '')
      : undefined;
    upsertStage(bundle.id, {
      spec,
      status: result.status || 'done',
      result,
      ...(program !== undefined ? { program } : {}),
      ...(reason !== undefined ? { reason } : {}),
    });
  }
  showSection('sec-stages');
  renderStages();
}

function renderOptimization({ status, result }) {
  const body = document.getElementById('optimization-body');
  const problem = state.optimizationProblem;
  const iterations = state.optimizationIterations;
  const final = status === 'final' ? result : null;
  const ok = final ? final.status === 'ok' : false;
  const total = final ? final.total_iterations : (iterations[iterations.length - 1]?.total ?? null);
  const bestLoss = final ? final.best_loss : (iterations[iterations.length - 1]?.best_loss ?? null);
  const bestParams = final ? final.best_params : (iterations[iterations.length - 1]?.best_params ?? null);
  const initialLoss = iterations[0]?.loss ?? final?.initial_loss ?? null;

  const badge = final
    ? (ok
        ? '<span class="badge badge-success">Converged</span>'
        : '<span class="badge badge-failure">Failed</span>')
    : '<span class="badge badge-running">Running</span>';

  // Multi-objective indicator — visible from the moment the problem arrives so
  // the user can see "we're optimizing N things at once" before any
  // iterations land.
  const objectives = problem?.objectives ? Object.keys(problem.objectives) : (final?.objective_names || []);
  const isMO = objectives.length >= 2 && !problem?.single_objective_fallback;
  const moBadge = isMO
    ? `<span class="badge badge-mo" title="${esc(objectives.join(', '))}">Multi-objective · ${objectives.length} objectives</span>`
    : '';

  const progress = total && iterations.length
    ? `<span class="opt-progress">${iterations.length} / ${total} evaluations</span>`
    : '';

  const errorBlock = final && final.error
    ? `<div class="sim-error">${esc(final.error)}</div>`
    : '';

  const objective = problem
    ? `<p class="opt-objective"><strong>Objective:</strong> ${esc(problem.objective_description)}</p>`
    : '';

  // Per-objective initial → recommended once the run is final; the live loss
  // chart already shows the Chebyshev scalar over time, which is the right
  // single-number summary for the streaming view.
  const objectiveBlock = (final && final.objective_names && final.best_losses)
    ? renderObjectiveBlock(final)
    : '';

  body.innerHTML = `
    <div class="sim-status">${badge}${moBadge}${progress}</div>
    ${objective}
    ${errorBlock}
    ${renderLossChart(iterations, initialLoss, bestLoss)}
    ${renderOptimizationSummary(initialLoss, bestLoss, iterations.length)}
    ${objectiveBlock}
    ${renderVariableTable(problem, bestParams)}
  `;
}

function renderSparseEval({ status }) {
  const body = document.getElementById('preeval-body');
  if (!body) return;
  const iterations = state.sparseIterations;
  const verdict = state.sparseVerdict;
  const result = state.sparseResult;
  const final = status === 'final';

  const initialLoss = iterations[0]?.loss ?? result?.initial_loss ?? null;
  const bestLoss = result?.best_loss ?? iterations[iterations.length - 1]?.best_loss ?? null;
  const total = iterations[iterations.length - 1]?.total
    ?? result?.total_iterations
    ?? null;

  let verdictBlock = '';
  if (final && verdict) {
    const pillClass = verdict.feasible ? 'preeval-pill preeval-pill-ok' : 'preeval-pill preeval-pill-stop';
    const pillLabel = verdict.feasible ? '✓ Feasible' : '✗ Infeasible';
    verdictBlock = `
      <div class="preeval-verdict">
        <div class="preeval-verdict-head">
          <span class="${pillClass}">${pillLabel}</span>
          <span class="preeval-confidence">confidence: ${esc(verdict.confidence)}</span>
        </div>
        <p class="preeval-reason">${esc(verdict.reason)}</p>
      </div>
    `;
  } else {
    const judging = iterations.length >= 5 && !final
      ? '<span class="badge badge-running">Judging…</span>'
      : '<span class="badge badge-running">Sampling</span>';
    verdictBlock = `<div class="sim-status">${judging}<span>${iterations.length}${total ? ' / ' + total : ''} evaluations</span></div>`;
  }

  const chromBlock = renderChromaticityBlock(state.lastChromaticity);
  const skippedBlock = renderSkippedVariablesBlock(state.lastSkippedVariables);

  body.innerHTML = `
    ${verdictBlock}
    ${chromBlock}
    ${skippedBlock}
    ${renderLossChart(iterations, initialLoss, bestLoss)}
    ${renderOptimizationSummary(initialLoss, bestLoss, iterations.length)}
  `;
}

function renderPreEvalChromaticity(chrom) {
  state.lastChromaticity = chrom;
  renderSparseEval({ status: state.sparseResult ? 'final' : 'live' });
}

function renderSkippedVariables(skipped) {
  state.lastSkippedVariables = skipped;
  renderSparseEval({ status: state.sparseResult ? 'final' : 'live' });
}

function renderSkippedVariablesBlock(skipped) {
  if (!skipped || Object.keys(skipped).length === 0) return '';
  const rows = Object.entries(skipped).map(([name, reason]) =>
    `<li><code>${esc(name)}</code> — ${esc(reason)}</li>`
  ).join('');
  return `<details class="skipped-variables">
    <summary>${Object.keys(skipped).length} variable(s) skipped by the optimizer</summary>
    <ul>${rows}</ul>
  </details>`;
}

function renderOptimizationSkipped(reason) {
  const body = document.getElementById('optimization-body');
  body.innerHTML = `
    <div class="sim-status">
      <span class="badge badge-failure">Skipped</span>
      <span>${esc(reason || 'Nothing to optimize in this lattice.')}</span>
    </div>
  `;
  showSection('sec-optimization');
}

function renderLossChart(iterations, initialLoss, bestLoss) {
  const samples = iterations
    .map(it => ({ i: it.i, loss: it.loss, best: it.best_loss }))
    .filter(p => Number.isFinite(p.i) && Number.isFinite(p.loss));
  if (samples.length < 1) {
    return '<div class="opt-chart-empty">Waiting for first evaluation…</div>';
  }

  const W = 800, H = 240;
  const M = { top: 16, right: 16, bottom: 44, left: 56 };
  const innerW = W - M.left - M.right;
  const innerH = H - M.top - M.bottom;

  const iMax = Math.max(samples[samples.length - 1].i, 1);
  const losses = samples.flatMap(s => [s.loss, s.best].filter(Number.isFinite));
  const lossMax = niceCeil(Math.max(...losses) * 1.05);
  const lossMin = 0;
  const x = i => M.left + (i / iMax) * innerW;
  const y = l => M.top + innerH - ((l - lossMin) / Math.max(1e-12, lossMax - lossMin)) * innerH;

  const lossPoly = samples.map(p => `${x(p.i).toFixed(1)},${y(p.loss).toFixed(1)}`).join(' ');
  const bestSeries = samples.filter(p => Number.isFinite(p.best));
  const bestPoly = bestSeries.map(p => `${x(p.i).toFixed(1)},${y(p.best).toFixed(1)}`).join(' ');

  const lossDots = samples.map(p =>
    `<circle cx="${x(p.i).toFixed(1)}" cy="${y(p.loss).toFixed(1)}" r="2.5" class="opt-plot-dot"><title>iter ${p.i} · loss = ${p.loss.toExponential(3)}</title></circle>`,
  ).join('');

  const yTicks = niceTicks(lossMin, lossMax, 4);
  const grid = yTicks.map(t =>
    `<line x1="${M.left}" x2="${M.left + innerW}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}"/>`,
  ).join('');
  const yLabels = yTicks.map(t =>
    `<text x="${M.left - 6}" y="${(y(t) + 3).toFixed(1)}" text-anchor="end">${formatTick(t)}</text>`,
  ).join('');

  const xTicks = niceTicks(0, iMax, Math.min(8, iMax + 1));
  const xLabels = xTicks.map(t =>
    `<text x="${x(t).toFixed(1)}" y="${(H - 24).toFixed(1)}" text-anchor="middle">${Math.round(t)}</text>`,
  ).join('');

  const initialMarker = Number.isFinite(initialLoss)
    ? `<line x1="${M.left}" x2="${M.left + innerW}" y1="${y(initialLoss).toFixed(1)}" y2="${y(initialLoss).toFixed(1)}" class="opt-plot-initial"><title>Planner's initial loss = ${initialLoss.toExponential(3)}</title></line>`
    : '';

  const yAxisLabel = `<text class="sim-plot-axis-title" x="16" y="${(M.top + innerH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90, 16, ${(M.top + innerH / 2).toFixed(1)})">loss</text>`;
  const xAxisLabel = `<text class="sim-plot-axis-title" x="${(M.left + innerW / 2).toFixed(1)}" y="${H - 4}" text-anchor="middle">iteration</text>`;

  const legend = `
    <g class="sim-plot-legend" transform="translate(${M.left + 8}, ${M.top + 4})">
      <line x1="0" y1="6" x2="14" y2="6" class="opt-plot-loss"/>
      <text x="20" y="9">per iter</text>
      <line x1="74" y1="6" x2="88" y2="6" class="opt-plot-best"/>
      <text x="94" y="9">best so far</text>
      <line x1="160" y1="6" x2="174" y2="6" class="opt-plot-initial"/>
      <text x="180" y="9">initial</text>
    </g>
  `;

  return `
    <div class="sim-plot">
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Optimization loss vs iteration">
        <g class="sim-plot-grid">${grid}</g>
        <g class="sim-plot-axis">${yLabels}${xLabels}</g>
        ${yAxisLabel}${xAxisLabel}
        ${initialMarker}
        <polyline class="opt-plot-loss" points="${lossPoly}"/>
        ${bestPoly ? `<polyline class="opt-plot-best" points="${bestPoly}"/>` : ''}
        ${lossDots}
        ${legend}
      </svg>
    </div>
  `;
}

function renderOptimizationSummary(initialLoss, bestLoss, evals) {
  if (initialLoss == null && bestLoss == null) return '';
  const improvement = Number.isFinite(initialLoss) && Number.isFinite(bestLoss) && initialLoss > 0
    ? (1 - bestLoss / initialLoss) * 100
    : null;
  const cells = [
    { label: 'Evaluations', value: String(evals) },
    { label: 'Initial loss', value: fmtLoss(initialLoss) },
    { label: 'Best loss',    value: fmtLoss(bestLoss) },
    { label: 'Improvement',  value: improvement == null ? '—' : `${improvement.toFixed(1)} %` },
  ];
  return `
    <div class="opt-summary">
      ${cells.map(c => `<div class="opt-summary-cell"><div class="opt-summary-label">${c.label}</div><div class="opt-summary-value">${c.value}</div></div>`).join('')}
    </div>
  `;
}

function renderVariableTable(problem, bestParams) {
  if (!problem) return '';
  const names = Object.keys(problem.variables);
  if (!names.length) return '';
  const rows = names.map(name => {
    const v = problem.variables[name];
    const best = bestParams ? bestParams[name] : null;
    return `<tr>
      <td><code>${esc(name)}</code></td>
      <td>${fmtParam(v.initial)}</td>
      <td>${best == null ? '—' : fmtParam(best)}</td>
      <td>[${fmtParam(v.lower)}, ${fmtParam(v.upper)}] ${boundSourceBadge(v.bound_source)}</td>
    </tr>`;
  }).join('');
  return `
    <details class="sim-details" open>
      <summary>Tuned variables (${names.length})</summary>
      <table class="opt-vars">
        <thead><tr><th>Variable</th><th>Initial</th><th>Best</th><th>Bounds</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </details>
  `;
}

function boundSourceBadge(source) {
  if (source === 'planner') {
    return '<span class="bound-source bound-source-planner" title="Range set by the planner">planner</span>';
  }
  if (source === 'physics-default') {
    return '<span class="bound-source bound-source-physics" title="No planner bounds — derived from beam rigidity and nominal hardware limits">physics default</span>';
  }
  return '';
}

function renderBestSolution(payload) {
  const {
    tuned_lattice, tuned_simulation, initial_loss, best_loss, best_params,
    chromaticity, objective_names, initial_losses, best_losses,
    recommended_point_index, pareto_front_size,
  } = payload;
  const body = document.getElementById('best-solution-body');
  const ok = tuned_simulation.status === 'ok';
  const improvement = (Number.isFinite(initial_loss) && Number.isFinite(best_loss) && initial_loss > 0)
    ? (1 - best_loss / initial_loss) * 100
    : null;
  const statusBadge = ok
    ? '<span class="badge badge-success">Re-simulated</span>'
    : '<span class="badge badge-failure">Re-sim failed</span>';
  const improvementText = improvement == null ? '' : ` · ${improvement.toFixed(1)}% worst-objective reduction`;
  const chromBlock = renderChromaticityBlock(chromaticity);

  const isMO = Array.isArray(objective_names) && objective_names.length >= 2;
  const moBadge = isMO
    ? `<span class="badge badge-mo">Multi-objective · ${objective_names.length} objectives</span>`
    : '';

  // Per-objective initial → recommended table drawn from the best_solution
  // payload directly so it appears even on past-run reload.
  const objectiveBlock = (objective_names && best_losses)
    ? `<div class="obj-block">
         ${renderObjectiveTable(objective_names, initial_losses, best_losses)}
         ${pareto_front_size != null && pareto_front_size > 1
           ? `<div class="obj-pareto-hint">Pareto front contains <strong>${pareto_front_size}</strong> non-dominated point${pareto_front_size === 1 ? '' : 's'} · recommended point <strong>#${recommended_point_index}</strong> picked by L∞ (Chebyshev) distance to the ideal-zero point.</div>`
           : ''}
       </div>`
    : '';

  // Pareto-front visualisation needs the full pareto_front list. The
  // best_solution payload only carries pareto_front_size; the full list lives
  // on state.optimizationResult (the SSE `optimization` event or past-run
  // hydration). If that's missing (older artifacts) we skip the plot but the
  // objective table above still shows the headline tradeoff.
  const paretoBlock = (state.optimizationResult && isMO)
    ? renderParetoFront(state.optimizationResult)
    : '';

  const elements = tuned_lattice.elements || [];
  const overlay = state.lastSimulation
    ? renderOverlayBetaPlot(state.lastSimulation.per_element, tuned_simulation.per_element, elements)
    : renderBetaPlot(tuned_simulation.per_element, elements);

  const compare = state.lastSimulation
    ? renderBestOutgoingCompare(state.lastSimulation.outgoing, tuned_simulation.outgoing)
    : '';

  const errorBlock = tuned_simulation.error
    ? `<div class="sim-error">${esc(tuned_simulation.error)}</div>`
    : '';

  const perElement = ok && Array.isArray(tuned_simulation.per_element)
    ? `<details class="sim-details">
         <summary>Element-by-element snapshots (tuned)</summary>
         ${renderPerElementTable(tuned_simulation.per_element, elements)}
       </details>`
    : '';

  body.innerHTML = `
    <div class="sim-status">${statusBadge}${moBadge}<span>Loss ${fmtLoss(initial_loss)} → ${fmtLoss(best_loss)}${improvementText}</span></div>
    ${errorBlock}
    ${chromBlock}
    ${objectiveBlock}
    ${paretoBlock}
    ${overlay}
    ${compare}
    ${renderBestParamsTable(best_params, state.optimizationProblem)}
    ${perElement}
  `;
}

function renderChromaticityBlock(chrom) {
  if (!chrom) return '';
  if (!chrom.well_defined) {
    return `<div class="chromaticity-row"><span class="muted">Chromaticity undefined — cell unstable at perturbed momentum.</span></div>`;
  }
  const fmt = v => (v == null || !Number.isFinite(v)) ? '—' : (v >= 0 ? '+' : '') + v.toFixed(3);
  return `<div class="chromaticity-row">
    <span>ξ_x = <strong>${fmt(chrom.xi_x)}</strong></span>
    <span>ξ_y = <strong>${fmt(chrom.xi_y)}</strong></span>
  </div>`;
}

function renderOverlayBetaPlot(initialPoints, tunedPoints, elements) {
  const toSamples = pts => pts
    .map(p => ({ s: p.s_m, bx: p.beta_x_m, by: p.beta_y_m }))
    .filter(s => Number.isFinite(s.s) && Number.isFinite(s.bx) && Number.isFinite(s.by));
  const initSamples = toSamples(initialPoints);
  const tunedSamples = toSamples(tunedPoints);
  if (tunedSamples.length < 2) return '';

  const W = 800, H = 280;
  const M = { top: 16, right: 16, bottom: 72, left: 56 };
  const innerW = W - M.left - M.right;
  const innerH = H - M.top - M.bottom;
  const stripH = 18;
  const stripY = H - 44;
  const sAxisY = stripY - 4;

  const allSamples = initSamples.concat(tunedSamples);
  const sMin = Math.min(...allSamples.map(p => p.s));
  const sMax = Math.max(...allSamples.map(p => p.s));
  const sSpan = Math.max(1e-9, sMax - sMin);
  const betaMax = Math.max(...allSamples.flatMap(p => [p.bx, p.by]));
  const yTop = niceCeil(betaMax * 1.05);
  const yScale = innerH / Math.max(1e-9, yTop);
  const x = s => M.left + ((s - sMin) / sSpan) * innerW;
  const y = b => M.top + innerH - b * yScale;

  const poly = (samples, key) =>
    samples.map(p => `${x(p.s).toFixed(1)},${y(p[key]).toFixed(1)}`).join(' ');

  const yTicks = niceTicks(0, yTop, 4);
  const grid = yTicks.map(t =>
    `<line x1="${M.left}" x2="${M.left + innerW}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}"/>`,
  ).join('');
  const yLabels = yTicks.map(t =>
    `<text x="${M.left - 6}" y="${(y(t) + 3).toFixed(1)}" text-anchor="end">${formatTick(t)}</text>`,
  ).join('');
  const sTicks = niceTicks(sMin, sMax, 6);
  const xLabels = sTicks.map(t =>
    `<text x="${x(t).toFixed(1)}" y="${sAxisY}" text-anchor="middle">${formatTick(t)}</text>`,
  ).join('');

  let strip = '';
  let sCursor = sMin;
  for (const el of elements) {
    const len = el.length_m || 0;
    if (len <= 0) continue;
    const ex1 = x(sCursor);
    const ex2 = x(sCursor + len);
    const w = Math.max(1, ex2 - ex1);
    strip += `<rect x="${ex1.toFixed(1)}" y="${stripY}" width="${w.toFixed(1)}" height="${stripH}" class="${elementBlockClass(el)}"><title>${esc(el.name)} · ${ELEMENT_LABEL[el.kind] || el.kind} · ${len} m</title></rect>`;
    sCursor += len;
  }

  const yAxisLabel = `<text class="sim-plot-axis-title" x="16" y="${(M.top + innerH / 2).toFixed(1)}" text-anchor="middle" transform="rotate(-90, 16, ${(M.top + innerH / 2).toFixed(1)})">β (m)</text>`;
  const xAxisLabel = `<text class="sim-plot-axis-title" x="${(M.left + innerW / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle">s (m)</text>`;

  const legend = `
    <g class="sim-plot-legend" transform="translate(${M.left + 8}, ${M.top + 4})">
      <line x1="0" y1="6" x2="14" y2="6" class="sim-plot-betax best-tuned"/>
      <text x="20" y="9">β_x tuned</text>
      <line x1="80" y1="6" x2="94" y2="6" class="sim-plot-betay best-tuned"/>
      <text x="100" y="9">β_y tuned</text>
      <line x1="160" y1="6" x2="174" y2="6" class="sim-plot-betax best-initial"/>
      <text x="180" y="9">β_x initial</text>
      <line x1="244" y1="6" x2="258" y2="6" class="sim-plot-betay best-initial"/>
      <text x="264" y="9">β_y initial</text>
    </g>
  `;

  const initialLines = initSamples.length >= 2
    ? `<polyline class="sim-plot-betax best-initial" points="${poly(initSamples, 'bx')}"/>
       <polyline class="sim-plot-betay best-initial" points="${poly(initSamples, 'by')}"/>`
    : '';

  return `
    <div class="sim-plot">
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Tuned vs initial β functions">
        <g class="sim-plot-grid">${grid}</g>
        <g class="sim-plot-axis">${yLabels}${xLabels}</g>
        ${yAxisLabel}${xAxisLabel}
        ${initialLines}
        <polyline class="sim-plot-betax best-tuned" points="${poly(tunedSamples, 'bx')}"/>
        <polyline class="sim-plot-betay best-tuned" points="${poly(tunedSamples, 'by')}"/>
        <g class="sim-plot-strip">${strip}</g>
        ${legend}
      </svg>
    </div>
  `;
}

function renderBestOutgoingCompare(initialOut, tunedOut) {
  const rows = [
    { label: 'β<sub>x</sub>', unit: 'm',  get: p => p.beta_x_m,  fmt: v => fmtNum(v, 3) },
    { label: 'α<sub>x</sub>', unit: '',   get: p => p.alpha_x,   fmt: v => fmtNum(v, 3) },
    { label: 'β<sub>y</sub>', unit: 'm',  get: p => p.beta_y_m,  fmt: v => fmtNum(v, 3) },
    { label: 'α<sub>y</sub>', unit: '',   get: p => p.alpha_y,   fmt: v => fmtNum(v, 3) },
    { label: 'σ<sub>x</sub>', unit: 'mm', get: p => p.sigma_x_m, fmt: v => fmtMm(v, 3) },
    { label: 'σ<sub>y</sub>', unit: 'mm', get: p => p.sigma_y_m, fmt: v => fmtMm(v, 3) },
  ];
  const body = rows.map(r => {
    const a = r.get(initialOut), b = r.get(tunedOut);
    const dv = Number.isFinite(a) && Number.isFinite(b) ? b - a : NaN;
    const dStr = !Number.isFinite(dv) ? '—' : (dv >= 0 ? '+' : '') + r.fmt(dv);
    const unitCell = r.unit ? `<td class="sim-cmp-unit">${r.unit}</td>` : '<td></td>';
    return `<tr>
      <td class="sim-cmp-label">${r.label}</td>
      ${unitCell}
      <td>${r.fmt(a)}</td>
      <td>${r.fmt(b)}</td>
      <td class="sim-cmp-delta">${dStr}</td>
    </tr>`;
  }).join('');
  return `
    <table class="sim-compare">
      <thead><tr><th></th><th></th><th>Initial Out</th><th>Tuned Out</th><th>Δ</th></tr></thead>
      <tbody>${body}</tbody>
    </table>
  `;
}

function renderBestParamsTable(bestParams, problem) {
  const names = Object.keys(bestParams || {});
  if (!names.length) return '';
  const rows = names.map(name => {
    const initial = problem?.variables?.[name]?.initial;
    const best = bestParams[name];
    const dv = Number.isFinite(initial) && Number.isFinite(best) ? best - initial : null;
    const dPct = (dv != null && initial !== 0)
      ? `${dv >= 0 ? '+' : ''}${(dv / Math.abs(initial) * 100).toFixed(1)}%`
      : '—';
    return `<tr>
      <td><code>${esc(name)}</code></td>
      <td>${fmtParam(initial)}</td>
      <td>${fmtParam(best)}</td>
      <td class="sim-cmp-delta">${dPct}</td>
    </tr>`;
  }).join('');
  return `
    <details class="sim-details" open>
      <summary>Tuned parameters</summary>
      <table class="opt-vars">
        <thead><tr><th>Variable</th><th>Initial</th><th>Best</th><th>Δ</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </details>
  `;
}

// ---------- Multi-objective: per-objective initial → recommended table -----

function fmtObj(v) {
  if (v == null || !Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a < 0.01 || a >= 1000) return v.toExponential(2);
  return v.toFixed(3);
}

function objectiveDeltaCell(initial, best) {
  if (initial == null || best == null || !Number.isFinite(initial) || !Number.isFinite(best)) {
    return '<td class="obj-delta">—</td>';
  }
  if (initial === 0) {
    if (best === 0) return '<td class="obj-delta obj-delta-flat">0</td>';
    return `<td class="obj-delta obj-delta-worse">+∞%</td>`;
  }
  const delta = best - initial;
  const pct = (delta / Math.abs(initial)) * 100;
  if (Math.abs(pct) < 0.5) {
    return `<td class="obj-delta obj-delta-flat">${pct.toFixed(1)}%</td>`;
  }
  // Per-objective residuals are minimize-only — negative delta is improvement.
  const cls = delta < 0 ? 'obj-delta-better' : 'obj-delta-worse';
  const sign = delta > 0 ? '+' : '';
  return `<td class="obj-delta ${cls}">${sign}${pct.toFixed(0)}%</td>`;
}

function renderObjectiveTable(objectiveNames, initialLosses, bestLosses) {
  if (!objectiveNames || !objectiveNames.length || !bestLosses) return '';
  const rows = objectiveNames.map(name => {
    const init = initialLosses?.[name];
    const best = bestLosses?.[name];
    return `<tr>
      <td><code>${esc(name)}</code></td>
      <td>${fmtObj(init)}</td>
      <td>${fmtObj(best)}</td>
      ${objectiveDeltaCell(init, best)}
    </tr>`;
  }).join('');
  return `
    <table class="obj-table">
      <thead><tr><th>Objective</th><th>Seed residual</th><th>Recommended</th><th>Δ</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function renderObjectiveBlock(opt) {
  if (!opt) return '';
  const names = opt.objective_names || [];
  if (!names.length) return '';
  const table = renderObjectiveTable(names, opt.initial_losses, opt.best_losses);
  return `<div class="obj-block">${table}</div>`;
}

// ---------- Pareto-front visualisation: table + scatter + parallel coords --

function renderParetoFrontTable(front, objectiveNames, recommendedIndex) {
  if (!front || !front.length) return '';
  const header = `<tr><th>#</th>${objectiveNames.map(n => `<th>${esc(n)}</th>`).join('')}</tr>`;
  const rows = front.map((pt, i) => {
    const marker = i === recommendedIndex ? '★' : '';
    const cls = i === recommendedIndex ? 'pareto-row pareto-row-recommended' : 'pareto-row';
    const cells = objectiveNames.map(n => `<td>${fmtObj(pt.losses?.[n])}</td>`).join('');
    return `<tr class="${cls}"><td class="pareto-idx">${marker}${i}</td>${cells}</tr>`;
  }).join('');
  return `
    <details class="sim-details">
      <summary>All ${front.length} Pareto-front point(s) <span class="muted">(★ = recommended)</span></summary>
      <table class="pareto-table">
        <thead>${header}</thead>
        <tbody>${rows}</tbody>
      </table>
    </details>
  `;
}

function renderParetoScatter(front, objectiveNames, recommendedIndex) {
  if (!front || front.length < 1 || objectiveNames.length !== 2) return '';
  const [xName, yName] = objectiveNames;
  const pts = front.map((pt, i) => ({
    x: pt.losses?.[xName],
    y: pt.losses?.[yName],
    i,
  })).filter(p => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (pts.length < 1) return '';

  const W = 520, H = 320;
  const M = { top: 16, right: 24, bottom: 48, left: 64 };
  const innerW = W - M.left - M.right;
  const innerH = H - M.top - M.bottom;
  const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
  const xMax = niceCeil(Math.max(...xs) * 1.05 || 1);
  const yMax = niceCeil(Math.max(...ys) * 1.05 || 1);
  const xPx = v => M.left + (v / Math.max(1e-9, xMax)) * innerW;
  const yPx = v => M.top + innerH - (v / Math.max(1e-9, yMax)) * innerH;

  const xTicks = niceTicks(0, xMax, 5);
  const yTicks = niceTicks(0, yMax, 5);
  const grid = [
    ...xTicks.map(t => `<line x1="${xPx(t).toFixed(1)}" x2="${xPx(t).toFixed(1)}" y1="${M.top}" y2="${M.top + innerH}"/>`),
    ...yTicks.map(t => `<line x1="${M.left}" x2="${M.left + innerW}" y1="${yPx(t).toFixed(1)}" y2="${yPx(t).toFixed(1)}"/>`),
  ].join('');
  const xLabels = xTicks.map(t =>
    `<text x="${xPx(t).toFixed(1)}" y="${(M.top + innerH + 14).toFixed(1)}" text-anchor="middle">${formatTick(t)}</text>`,
  ).join('');
  const yLabels = yTicks.map(t =>
    `<text x="${M.left - 6}" y="${(yPx(t) + 3).toFixed(1)}" text-anchor="end">${formatTick(t)}</text>`,
  ).join('');

  const ideal = `<g class="pareto-ideal">
    <circle cx="${xPx(0).toFixed(1)}" cy="${yPx(0).toFixed(1)}" r="5"/>
    <text x="${(xPx(0) + 10).toFixed(1)}" y="${(yPx(0) - 6).toFixed(1)}">ideal</text>
  </g>`;

  const dots = pts.map(p => {
    const isRec = p.i === recommendedIndex;
    const cls = isRec ? 'pareto-dot pareto-dot-recommended' : 'pareto-dot';
    const r = isRec ? 7 : 4;
    const title = `point ${p.i}: ${xName}=${fmtObj(p.x)}, ${yName}=${fmtObj(p.y)}${isRec ? ' ★ recommended' : ''}`;
    return `<circle cx="${xPx(p.x).toFixed(1)}" cy="${yPx(p.y).toFixed(1)}" r="${r}" class="${cls}"><title>${esc(title)}</title></circle>`;
  }).join('');

  return `
    <div class="pareto-plot">
      <div class="pareto-plot-title">Pareto front (${pts.length} point${pts.length === 1 ? '' : 's'}) · ★ recommended (L∞ closest to ideal-zero)</div>
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
        <g class="pareto-grid">${grid}</g>
        <g class="pareto-axes">
          <line x1="${M.left}" x2="${M.left + innerW}" y1="${M.top + innerH}" y2="${M.top + innerH}"/>
          <line x1="${M.left}" x2="${M.left}" y1="${M.top}" y2="${M.top + innerH}"/>
        </g>
        <g class="pareto-tick-labels">${xLabels}${yLabels}</g>
        ${ideal}
        <g class="pareto-dots">${dots}</g>
        <text class="pareto-axis-label" x="${(M.left + innerW / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle">${esc(xName)} residual</text>
        <text class="pareto-axis-label" x="${-(M.top + innerH / 2).toFixed(1)}" y="14" text-anchor="middle" transform="rotate(-90)">${esc(yName)} residual</text>
      </svg>
    </div>
  `;
}

function renderParetoParallelCoords(front, objectiveNames, recommendedIndex) {
  if (!front || front.length < 1 || objectiveNames.length < 2) return '';
  const N = objectiveNames.length;
  const W = 720, H = 320;
  const M = { top: 32, right: 24, bottom: 36, left: 24 };
  const innerW = W - M.left - M.right;
  const innerH = H - M.top - M.bottom;
  const axisX = i => M.left + (N === 1 ? innerW / 2 : (i / (N - 1)) * innerW);

  // Per-axis max independently — objectives live on different scales. Switch
  // each axis to log10(value + 1) when the front's dynamic range on that
  // axis spans more than 20×, so a single outlier Pareto point with residual
  // 5000 doesn't squash the recommended point (residual ~1) onto the
  // baseline. Linear when the spread is mild.
  const axisScales = objectiveNames.map(n => {
    const vals = front.map(pt => pt.losses?.[n]).filter(Number.isFinite);
    if (!vals.length) return { log: false, max: 1 };
    const max = Math.max(...vals);
    const min = Math.min(...vals);
    const log = max > 0 && (max / Math.max(min, 1e-6)) > 20;
    return log
      ? { log: true, max: Math.log10(max + 1) }
      : { log: false, max: niceCeil(max * 1.05 || 1) };
  });
  const yOf = (val, i) => {
    if (!Number.isFinite(val)) return null;
    const s = axisScales[i];
    const norm = s.log ? Math.log10(Math.max(val, 0) + 1) : val;
    return M.top + innerH - (norm / Math.max(1e-9, s.max)) * innerH;
  };

  const axes = objectiveNames.map((n, i) => {
    const x = axisX(i).toFixed(1);
    const yTop = M.top.toFixed(1);
    const yBot = (M.top + innerH).toFixed(1);
    const s = axisScales[i];
    const topLabel = s.log
      ? `${formatTick(Math.pow(10, s.max) - 1)}`
      : `${formatTick(s.max)}`;
    const scaleHint = s.log ? '<tspan class="pc-axis-scale"> (log)</tspan>' : '';
    return `
      <line class="pc-axis" x1="${x}" x2="${x}" y1="${yTop}" y2="${yBot}"/>
      <text class="pc-axis-name" x="${x}" y="${(M.top - 14).toFixed(1)}" text-anchor="middle">${esc(n)}${scaleHint}</text>
      <text class="pc-axis-tick" x="${x}" y="${yTop}" text-anchor="middle" dy="-2">${topLabel}</text>
      <text class="pc-axis-tick" x="${x}" y="${(M.top + innerH + 12).toFixed(1)}" text-anchor="middle">0</text>
    `;
  }).join('');

  const renderLine = (pt, i, isRec) => {
    const points = objectiveNames.map((n, k) => {
      const y = yOf(pt.losses?.[n], k);
      if (y == null) return null;
      return `${axisX(k).toFixed(1)},${y.toFixed(1)}`;
    });
    if (points.some(p => p == null)) return '';
    const cls = isRec ? 'pc-line pc-line-recommended' : 'pc-line';
    const titleParts = objectiveNames.map(n => `${n}=${fmtObj(pt.losses?.[n])}`).join(', ');
    return `<polyline class="${cls}" points="${points.join(' ')}"><title>${esc((isRec ? '★ recommended — ' : `point ${i} — `) + titleParts)}</title></polyline>`;
  };

  // Render non-recommended lines first, then the recommended line LAST so it
  // sits on top of every other polyline in z-order — otherwise it gets
  // covered by the 23 other lines drawn after it.
  const others = front
    .map((pt, i) => (i === recommendedIndex ? '' : renderLine(pt, i, false)))
    .join('');
  const rec = recommendedIndex != null && front[recommendedIndex]
    ? renderLine(front[recommendedIndex], recommendedIndex, true)
    : '';
  const polylines = others + rec;

  const anyLog = axisScales.some(s => s.log);
  const scaleHint = anyLog
    ? ' Axes flagged (log) use log10 because the Pareto front\'s residuals span more than 20× on that objective.'
    : '';

  return `
    <div class="pareto-plot">
      <div class="pareto-plot-title">Pareto front (${front.length} point${front.length === 1 ? '' : 's'}) · parallel coordinates · ★ recommended (L∞ closest to ideal-zero)</div>
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">
        <g class="pc-axes">${axes}</g>
        <g class="pc-lines">${polylines}</g>
      </svg>
      <div class="pareto-plot-hint">Each polyline is one Pareto design. Lines that cross steeply between two axes mean those objectives conflict; parallel lines mean they're aligned. Lower is better on every axis.${scaleHint}</div>
    </div>
  `;
}

function renderParetoFront(result) {
  if (!result || !result.pareto_front || !result.pareto_front.length) return '';
  const names = result.objective_names || [];
  if (!names.length) return '';
  const front = result.pareto_front;
  const recIdx = result.recommended_point_index;
  const plot = names.length === 2
    ? renderParetoScatter(front, names, recIdx)
    : renderParetoParallelCoords(front, names, recIdx);
  return `${plot}${renderParetoFrontTable(front, names, recIdx)}`;
}

// ---------------------------------------------------------------------------

function renderReport({ name, report, stage_reports = [], deterministic = false }) {
  // Also thread per-stage summaries into the accordion (step 4 commit 3).
  if (Array.isArray(stage_reports) && stage_reports.length > 0) {
    for (const sr of stage_reports) {
      const card = document.querySelector(
        `.stage-card[data-stage-id="${CSS.escape(sr.stage_id)}"] .stage-card-body`
      );
      if (!card) continue;
      // Idempotent: drop any prior report block before re-rendering.
      card.querySelectorAll('.stage-report').forEach(el => el.remove());
      const block = document.createElement('div');
      block.className = 'stage-report';
      if (sr.notes) {
        const notes = document.createElement('div');
        notes.className = 'stage-report-notes';
        notes.textContent = sr.notes;
        block.appendChild(notes);
      }
      if (Array.isArray(sr.metrics) && sr.metrics.length > 0) {
        const list = document.createElement('div');
        list.className = 'stage-report-metrics';
        for (const m of sr.metrics) {
          list.appendChild(_renderMetricRow(m));
        }
        block.appendChild(list);
      }
      if (block.children.length > 0) card.appendChild(block);
    }
  }
  _renderReportBody({ name, report, deterministic });
}

// One MetricValue row with sense-aware delta coloring. When the server
// carries `initial`, show `initial → value (Δ)` with the delta cell
// tinted green/red based on `sense`: lower_better wants negative deltas
// (green when Δ<0), higher_better inverts. When there's no initial, we
// show just the value — nothing to compare against.
function _renderMetricRow(m) {
  const row = document.createElement('div');
  row.className = 'stage-metric-row stage-metric-row-full';
  const label = document.createElement('span');
  label.className = 'stage-metric-label';
  label.textContent = m.label || m.name || '';
  row.appendChild(label);
  const values = document.createElement('span');
  values.className = 'stage-metric-values';
  const unit = m.unit ? ' ' + m.unit : '';
  const fmt = (v) => (typeof v === 'number' ? v.toPrecision(4) : String(v));
  const hasInitial = m.initial != null && Number.isFinite(m.initial);
  if (hasInitial) {
    const initSpan = document.createElement('span');
    initSpan.className = 'stage-metric-initial';
    initSpan.textContent = fmt(m.initial) + unit;
    const arrow = document.createElement('span');
    arrow.className = 'stage-metric-arrow';
    arrow.textContent = '→';
    const valSpan = document.createElement('span');
    valSpan.className = 'stage-metric-value';
    valSpan.textContent = fmt(m.value) + unit;
    values.append(initSpan, arrow, valSpan);
    const delta = (typeof m.delta === 'number' && Number.isFinite(m.delta))
      ? m.delta
      : (Number.isFinite(m.value) ? m.value - m.initial : null);
    if (delta != null && Number.isFinite(delta)) {
      const deltaSpan = document.createElement('span');
      const sense = m.sense || 'lower_better';
      const better = sense === 'higher_better' ? (delta > 0) : (delta < 0);
      const worse = sense === 'higher_better' ? (delta < 0) : (delta > 0);
      const tone = better ? 'metric-delta-better' : (worse ? 'metric-delta-worse' : 'metric-delta-neutral');
      deltaSpan.className = `stage-metric-delta ${tone}`;
      const sign = delta > 0 ? '+' : '';
      let deltaText;
      if (Math.abs(m.initial) > 0 && Number.isFinite(m.initial)) {
        const pct = (delta / m.initial) * 100;
        deltaText = `${sign}${pct.toFixed(1)}%`;
      } else {
        deltaText = `${sign}${fmt(delta)}`;
      }
      deltaSpan.textContent = `(${deltaText})`;
      values.appendChild(deltaSpan);
    }
  } else {
    const valSpan = document.createElement('span');
    valSpan.className = 'stage-metric-value';
    valSpan.textContent = fmt(m.value) + unit;
    values.appendChild(valSpan);
  }
  row.appendChild(values);
  return row;
}

function _renderReportBody({ name, report, deterministic = false }) {
  const body = document.getElementById('results-body');
  const best = state.lastBestSolution;
  const target = state.lastRequirements?.target;

  const initial = best?.initial_loss;
  const bestLoss = best?.best_loss;
  const reductionPct = (Number.isFinite(initial) && Number.isFinite(bestLoss) && initial > 0)
    ? (1 - bestLoss / initial) * 100
    : null;
  const iterations = state.optimizationIterations?.length || null;
  // Prefer the server's honest quality verdict (BO improvement + targets met)
  // over the old client-side heuristic (only "did re-sim succeed"). Fall back
  // to the heuristic when an older artifact lacks quality_status.
  let status;
  if (best?.quality_status) {
    status = best.quality_status;
  } else {
    status = best?.tuned_simulation?.status === 'ok' ? 'ok' : (best ? 'partial' : 'none');
  }
  const reason = best?.quality_reason || '';

  body.innerHTML = `
    <div class="report-hero">
      <div class="report-hero-name">${esc(name || 'Run')}</div>
      ${reportStatusPill(status)}
      ${deterministic ? '<span class="report-pill report-pill-deterministic" title="No LLM was used to write this report — every line comes from the persisted artifacts.">📐 deterministic</span>' : ''}
    </div>
    ${reason ? `<div class="report-quality-reason muted">${esc(reason)}</div>` : ''}
    ${renderReportStats(initial, bestLoss, reductionPct, iterations)}
    ${renderReportBetaCompare(target, best?.tuned_simulation?.outgoing)}
    ${renderReportTunedParams(best?.best_params, state.optimizationProblem)}
    <div class="report-narrative">${mdToHtml(report || '')}</div>
  `;
}

function reportStatusPill(status) {
  if (status === 'ok' || status === 'success') return '<span class="report-pill report-pill-ok">✓ Success</span>';
  if (status === 'partial')                    return '<span class="report-pill report-pill-partial">Partial</span>';
  if (status === 'infeasible')                 return '<span class="report-pill report-pill-partial">Infeasible</span>';
  if (status === 'failed')                     return '<span class="report-pill report-pill-partial">Failed</span>';
  return '';
}

function renderReportStats(initial, best, reductionPct, iterations) {
  const items = [];
  if (Number.isFinite(initial))      items.push({ label: 'Initial loss', value: fmtLoss(initial) });
  if (Number.isFinite(best))         items.push({ label: 'Best loss', value: fmtLoss(best), accent: true });
  if (Number.isFinite(reductionPct)) items.push({ label: 'Reduction', value: `${reductionPct.toFixed(1)}%` });
  if (iterations)                    items.push({ label: 'Iterations', value: String(iterations) });
  if (!items.length) return '';
  return `<div class="report-stats">${items.map(s =>
    `<div class="report-stat${s.accent ? ' report-stat-accent' : ''}">
       <div class="report-stat-value">${esc(s.value)}</div>
       <div class="report-stat-label">${esc(s.label)}</div>
     </div>`
  ).join('')}</div>`;
}

function renderReportBetaCompare(target, achieved) {
  if (!target || !achieved) return '';
  const rows = [];
  const row = (label, t, a) => {
    if (t == null && a == null) return;
    const tStr = t == null ? '—' : `${(+t).toFixed(2)} m`;
    const aStr = a == null ? '—' : `${(+a).toFixed(2)} m`;
    rows.push(`<tr><td>${label}</td><td>${tStr}</td><td>${aStr}</td></tr>`);
  };
  row('β<sub>x</sub>', target.beta_x_m, achieved.beta_x_m);
  row('β<sub>y</sub>', target.beta_y_m, achieved.beta_y_m);
  if (!rows.length) return '';
  return `
    <div class="report-section-title">Twiss match</div>
    <table class="report-table">
      <thead><tr><th>Plane</th><th>Target</th><th>Achieved</th></tr></thead>
      <tbody>${rows.join('')}</tbody>
    </table>
  `;
}

function renderReportTunedParams(params, problem) {
  if (!params || !Object.keys(params).length) return '';
  const initials = problem?.variables || {};
  const rows = Object.entries(params).map(([name, value]) => {
    const init = initials[name]?.initial;
    return `<tr>
      <td><code>${esc(name)}</code></td>
      <td>${Number.isFinite(init) ? (+init).toFixed(4) : '—'}</td>
      <td>${Number.isFinite(value) ? (+value).toFixed(4) : '—'}</td>
    </tr>`;
  }).join('');
  return `
    <details class="report-details" open>
      <summary class="report-section-title">Tuned parameters</summary>
      <table class="report-table">
        <thead><tr><th>Variable</th><th>Initial</th><th>Best</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </details>
  `;
}

function mdToHtml(md) {
  const lines = String(md).split(/\r?\n/);
  const out = [];
  let inList = false;
  const closeList = () => { if (inList) { out.push('</ul>'); inList = false; } };
  const inline = s => esc(s)
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');

  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line) { closeList(); continue; }
    let m;
    if ((m = /^###\s+(.+)$/.exec(line))) { closeList(); out.push(`<h4>${inline(m[1])}</h4>`); continue; }
    if ((m = /^##\s+(.+)$/.exec(line)))  { closeList(); out.push(`<h3>${inline(m[1])}</h3>`); continue; }
    if ((m = /^#\s+(.+)$/.exec(line)))   { closeList(); out.push(`<h2>${inline(m[1])}</h2>`); continue; }
    if ((m = /^[-*]\s+(.+)$/.exec(line))) {
      if (!inList) { out.push('<ul>'); inList = true; }
      out.push(`<li>${inline(m[1])}</li>`);
      continue;
    }
    closeList();
    out.push(`<p>${inline(line)}</p>`);
  }
  closeList();
  return out.join('\n');
}

function fmtLoss(v) {
  if (v == null || !Number.isFinite(v)) return '—';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a < 0.001 || a >= 1000) return v.toExponential(3);
  return v.toPrecision(4);
}

function niceTicks(min, max, count) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return [min];
  const step0 = (max - min) / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const norm = step0 / mag;
  let step;
  if (norm < 1.5)      step = 1 * mag;
  else if (norm < 3)   step = 2 * mag;
  else if (norm < 7)   step = 5 * mag;
  else                 step = 10 * mag;
  const start = Math.ceil(min / step) * step;
  const ticks = [];
  for (let t = start; t <= max + step * 1e-6; t += step) ticks.push(t);
  return ticks;
}

function niceCeil(v) {
  if (!Number.isFinite(v) || v <= 0) return 1;
  const mag = Math.pow(10, Math.floor(Math.log10(v)));
  const norm = v / mag;
  if (norm <= 1) return 1 * mag;
  if (norm <= 2) return 2 * mag;
  if (norm <= 5) return 5 * mag;
  return 10 * mag;
}

function formatTick(v) {
  if (v === 0) return '0';
  const abs = Math.abs(v);
  if (abs >= 1000 || abs < 0.01) return v.toExponential(1);
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10)  return v.toFixed(1);
  return v.toFixed(2);
}

function collectEdits() {
  // Seed from the parsed payload so fields the form doesn't render
  // (e.g. chromaticity_x/y) survive the round-trip. Otherwise the parser
  // sets them but the user's Confirm strips them, and the optimizer
  // silently runs without them.
  const result = state.lastRequirements
    ? JSON.parse(JSON.stringify(state.lastRequirements))
    : {};
  document.querySelectorAll('#requirements-body [data-path]').forEach(el => {
    const path = el.dataset.path;
    const type = el.dataset.type;
    if (type === 'bool') {
      setByPath(result, path, el.checked);
      return;
    }
    const raw = el.value.trim();
    if (raw === '') {
      // Now that the seed carries values forward, an empty input must
      // actively clear the seeded value rather than be silently skipped.
      setByPath(result, path, null);
      return;
    }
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

function scrollToSection(secId) {
  const sec = document.getElementById(secId);
  if (!sec || !sec.classList.contains('visible')) return;
  sec.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

STEPS.forEach(stepId => {
  const el = document.getElementById(stepId);
  if (!el) return;
  el.addEventListener('click', () => scrollToSection(STEP_TO_SECTION[stepId]));
});

document.getElementById('btn-past-runs').addEventListener('click', toggleRunsPanel);
document.getElementById('btn-close-runs').addEventListener('click', toggleRunsPanel);
document.getElementById('btn-select-runs').addEventListener('click', enterSelectionMode);
document.getElementById('btn-cancel-select').addEventListener('click', exitSelectionMode);
document.getElementById('btn-delete-runs').addEventListener('click', deleteSelectedRuns);
document.getElementById('runs-select-all').addEventListener('change', (e) => toggleSelectAllRuns(e.target.checked));
document.getElementById('btn-run').addEventListener('click', startRun);
document.getElementById('btn-stop').addEventListener('click', stopRun);
document.getElementById('btn-edit').addEventListener('click', stopRun);
document.getElementById('btn-new').addEventListener('click', resetUI);
document.getElementById('btn-edit-parsed').addEventListener('click', editParsed);
document.getElementById('btn-confirm').addEventListener('click', confirmRun);
document.getElementById('btn-scrap').addEventListener('click', scrapRun);

buildPipelineTree();
initModePicker();
initVocsOverride();
stepRunning('step-prompt');

// QA shortcut: visiting /?autoload=<run_id> hydrates that past run on load
// so headless screenshot tools can verify rendering without click-driving.
const _autoload = new URLSearchParams(location.search).get('autoload');
if (_autoload) {
  loadRun(_autoload);
} else {
  // Days-or-weeks HPC support: if the last active run is still going,
  // auto-reconnect its SSE stream instead of leaving the user staring
  // at an empty prompt. /api/run/{id} tells us whether it finalised.
  const _stashedRun = _readActiveRun();
  if (_stashedRun) {
    (async () => {
      try {
        const res = await fetch(`/api/run/${encodeURIComponent(_stashedRun)}`);
        if (res.ok) {
          const data = await res.json();
          if (!data.status || data.status === 'running') {
            // Not finalised — reopen the live stream. Server replays
            // history on subscribe so every render function re-derives.
            setRunning(true);
            setPromptLocked(true);
            state.runId = _stashedRun;
            state.runStartedAt = Date.now();
            _resetReconnectState();
            connectSSE(_stashedRun);
            pushActivity({ level: 'info', text: `Resumed active run ${_stashedRun}.` });
            return;
          }
          // Finalised — hydrate as a past run and clear the stash.
          _forgetActiveRun();
          hydrateFromRun(data);
        } else {
          _forgetActiveRun();
        }
      } catch { _forgetActiveRun(); }
    })();
  }
}

const state = {
  runId: null,
  sseSource: null,
  autoApprove: false,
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

function showThinking() { document.getElementById('thinking').classList.remove('hidden'); }
function hideThinking() { document.getElementById('thinking').classList.add('hidden'); }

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
  clearError();
  setRunning(true);
  stepRunning('step-prompt');

  try {
    const res = await fetch('/api/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, auto_approve: state.autoApprove }),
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

async function confirmRun() {
  await _sendGate('/api/confirm');
}

async function rejectRun() {
  await _sendGate('/api/reject');
}

async function _sendGate(path) {
  if (!state.runId) return;
  document.getElementById('btn-confirm').disabled = true;
  document.getElementById('btn-reject').disabled = true;
  await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ run_id: state.runId }),
  });
}

function resetUI() {
  if (state.sseSource) {
    state.sseSource.close();
    state.sseSource = null;
  }
  state.runId = null;
  setRunning(false);
  clearError();
  hideThinking();
  document.getElementById('btn-confirm').disabled = false;
  document.getElementById('btn-reject').disabled = false;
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
  });

  src.addEventListener('thinking', e => {
    JSON.parse(e.data).active ? showThinking() : hideThinking();
  });

  src.addEventListener('section', e => {
    showSection(JSON.parse(e.data).id);
  });

  src.addEventListener('error_msg', e => {
    showError(JSON.parse(e.data).message || 'An error occurred.');
    onPipelineEnd();
  });

  src.addEventListener('done', () => onPipelineEnd());

  src.onerror = () => {
    if (state.runId) showError('Connection to server lost.');
    onPipelineEnd();
  };
}

const EXAMPLE_PROMPT =
  'I need a FODO lattice to transport a 100 MeV proton beam ' +
  'with final beta functions matched to 3 m in both planes.';

document.getElementById('btn-example').addEventListener('click', () => {
  document.getElementById('prompt-input').value = EXAMPLE_PROMPT;
});

document.getElementById('chk-auto-approve').addEventListener('change', e => {
  state.autoApprove = e.target.checked;
});
document.getElementById('btn-past-runs').addEventListener('click', toggleRunsPanel);
document.getElementById('btn-close-runs').addEventListener('click', toggleRunsPanel);
document.getElementById('btn-run').addEventListener('click', startRun);
document.getElementById('btn-stop').addEventListener('click', stopRun);
document.getElementById('btn-new').addEventListener('click', resetUI);
document.getElementById('btn-confirm').addEventListener('click', confirmRun);
document.getElementById('btn-reject').addEventListener('click', rejectRun);

stepRunning('step-prompt');

// ── State ──────────────────────────────────────────────────────────────────
const state = {
  runId: null,       // active or most recently completed run ID
  sseSource: null,   // open EventSource connection
  autoApprove: false, // mirrors the auto-approve checkbox
};

// ── Section visibility ─────────────────────────────────────────────────────
function showSection(id) {
  document.getElementById(id).classList.add('visible');
  document.getElementById(id).classList.remove('hidden');
}

function hideSection(id) {
  document.getElementById(id).classList.remove('visible');
  document.getElementById(id).classList.add('hidden');
}

// ── Pipeline step state ────────────────────────────────────────────────────
function stepRunning(id) { _stepClass(id, 'running'); }
function stepDone(id)    { _stepClass(id, 'done'); }
function stepError(id)   { _stepClass(id, 'error'); }
function stepReset(id)   { _stepClass(id, ''); }

function _stepClass(id, cls) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = 'pipe-step' + (cls ? ' ' + cls : '');
}

// ── Thinking indicator ─────────────────────────────────────────────────────
function showThinking() { document.getElementById('thinking').classList.remove('hidden'); }
function hideThinking() { document.getElementById('thinking').classList.add('hidden'); }

// ── Error banner ───────────────────────────────────────────────────────────
function showError(msg) {
  document.getElementById('error-msg').textContent = msg;
  document.getElementById('error-banner').classList.remove('hidden');
}
function clearError() {
  document.getElementById('error-banner').classList.add('hidden');
}

// ── Past runs panel ────────────────────────────────────────────────────────
function toggleRunsPanel() {
  document.getElementById('runs-panel').classList.toggle('hidden');
}

function populateRunsTable(runs) {
  const tbody = document.getElementById('runs-table-body');
  if (!runs.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="runs-empty">No past runs found.</td></tr>';
    return;
  }
  tbody.innerHTML = runs.map(r => {
    const statusBadge = r.status === 'success'
      ? '<span class="badge badge-success">Success</span>'
      : '<span class="badge badge-failure">Failure</span>';
    const loss = r.best_loss != null ? r.best_loss.toFixed(4) : '—';
    const date = r.date || '—';
    return `<tr data-run-id="${r.id}">
      <td>${r.name || r.id}</td>
      <td>${statusBadge}</td>
      <td>${loss}</td>
      <td>${date}</td>
    </tr>`;
  }).join('');

  tbody.querySelectorAll('tr[data-run-id]').forEach(row => {
    row.addEventListener('click', () => loadRun(row.dataset.runId));
  });
}

function loadRun(runId) {
  // Will be wired to /api/run/<id> in a later commit.
  console.log('Load run:', runId);
  toggleRunsPanel();
}

// ── Init ────────────────────────────────────────────────────────────────────
document.getElementById('chk-auto-approve').addEventListener('change', e => {
  state.autoApprove = e.target.checked;
});

document.getElementById('btn-past-runs').addEventListener('click', toggleRunsPanel);
document.getElementById('btn-close-runs').addEventListener('click', toggleRunsPanel);

stepRunning('step-prompt');

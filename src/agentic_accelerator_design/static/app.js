const state = {
  runId: null,
  sseSource: null,
  autoApprove: false,
};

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

function loadRun(runId) {
  console.log('Load run:', runId);
  toggleRunsPanel();
}

document.getElementById('chk-auto-approve').addEventListener('change', e => {
  state.autoApprove = e.target.checked;
});
document.getElementById('btn-past-runs').addEventListener('click', toggleRunsPanel);
document.getElementById('btn-close-runs').addEventListener('click', toggleRunsPanel);

stepRunning('step-prompt');

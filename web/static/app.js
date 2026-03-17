/* ── State ─────────────────────────────────────────────────────────────── */
let latestLogSeq  = 0;
let statusInterval = null;
let logInterval    = null;

/* ── DOM refs ──────────────────────────────────────────────────────────── */
const $ = id => document.getElementById(id);

const btnStart     = $('btn-start');
const btnStop      = $('btn-stop');
const liveCheckbox = $('live-checkbox');
const statusDot    = $('status-dot');
const statusText   = $('status-text');
const modeBadge    = $('mode-badge');
const uptimeEl     = $('uptime-display');
const alertBanner  = $('alert-banner');
const logConsole   = $('log-console');
const posBody      = $('positions-body');
const posCount     = $('pos-count');

/* ── Alert banner ──────────────────────────────────────────────────────── */
function showAlert(msg, type = 'info', ms = 4000) {
  alertBanner.textContent = msg;
  alertBanner.className   = `alert-banner ${type}`;
  if (ms > 0) setTimeout(() => alertBanner.classList.add('hidden'), ms);
}

/* ── Start / Stop ──────────────────────────────────────────────────────── */
btnStart.addEventListener('click', async () => {
  const live = liveCheckbox.checked;

  if (live) {
    const ok = confirm(
      '⚠️  LIVE TRADING MODE\n\n' +
      'This will use REAL money on your Binance account.\n\n' +
      'Make sure you have:\n' +
      '  • Tested thoroughly on testnet\n' +
      '  • Set your risk parameters in config/settings.py\n' +
      '  • Added your REAL Binance API keys to .env\n\n' +
      'Are you absolutely sure you want to start LIVE trading?'
    );
    if (!ok) return;
  }

  btnStart.disabled = true;
  try {
    const res  = await fetch('/api/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ live }),
    });
    const data = await res.json();
    showAlert(data.message, data.success ? 'success' : 'error');
  } catch (e) {
    showAlert('Failed to start bot: ' + e.message, 'error');
    btnStart.disabled = false;
  }
});

btnStop.addEventListener('click', async () => {
  btnStop.disabled = true;
  try {
    const res  = await fetch('/api/stop', { method: 'POST' });
    const data = await res.json();
    showAlert(data.message, data.success ? 'info' : 'error');
  } catch (e) {
    showAlert('Failed to stop bot: ' + e.message, 'error');
    btnStop.disabled = false;
  }
});

/* ── Status polling ────────────────────────────────────────────────────── */
async function fetchStatus() {
  try {
    const res  = await fetch('/api/status');
    const data = await res.json();
    renderStatus(data);
  } catch (_) {}
}

function renderStatus(d) {
  const running = d.running;

  /* Navigation */
  statusDot.className  = `dot ${running ? 'dot-running' : 'dot-stopped'}`;
  statusText.textContent = running ? 'RUNNING' : 'STOPPED';
  statusText.className   = `status-label ${running ? 'running' : ''}`;

  modeBadge.textContent = d.mode === 'live' ? 'LIVE ⚠️' : 'TESTNET';
  modeBadge.className   = `badge ${d.mode === 'live' ? 'badge-live' : 'badge-testnet'}`;

  if (d.uptime) {
    uptimeEl.textContent = '⏱ ' + d.uptime;
    uptimeEl.classList.remove('hidden');
  } else {
    uptimeEl.classList.add('hidden');
  }

  /* Buttons */
  btnStart.disabled = running;
  btnStop.disabled  = !running;

  /* Error banner */
  if (d.error) showAlert('Bot error: ' + d.error, 'error', 0);

  /* Stats */
  const eq = d.equity || 0;
  $('s-equity').textContent = eq > 0 ? '$' + fmt(eq) : '—';

  const perf = d.performance || {};
  setColoured('s-pnl',       perf.total_pnl,    v => (v >= 0 ? '+' : '') + '$' + fmt(v));
  setText('s-trades',        perf.total_trades,  v => v);
  setText('s-winrate',       perf.win_rate,       v => pct(v));
  setText('s-drawdown',      perf.max_drawdown,   v => pct(v));
  $('s-positions').textContent = (d.open_positions || []).length;

  /* Risk */
  const risk = d.risk || {};
  setBool('m-can-trade',    risk.can_trade);
  setText('m-drawdown',     risk.drawdown_pct,   v => v.toFixed(2) + '%');
  setBool('m-daily-limit',  risk.daily_limit_hit, true);
  setText('m-peak-equity',  risk.peak_equity,    v => '$' + fmt(v));

  /* Performance */
  setText('m-pf',           perf.profit_factor,  v => v.toFixed(2));
  setText('m-sharpe',       perf.sharpe,          v => v.toFixed(2));
  setColoured('m-avg-win',  perf.avg_win,        v => '+$' + fmt(v));
  setColoured('m-avg-loss', perf.avg_loss,       v => '$' + fmt(v));

  /* Positions table */
  renderPositions(d.open_positions || []);
}

function renderPositions(positions) {
  posCount.textContent = positions.length;
  posCount.className   = `badge ${positions.length > 0 ? 'badge-green' : 'badge-neutral'}`;

  if (positions.length === 0) {
    posBody.innerHTML = '<tr class="empty-row"><td colspan="6">No open positions</td></tr>';
    return;
  }

  posBody.innerHTML = positions.map(p => {
    const pnlClass = p.pnl >= 0 ? 'positive' : 'negative';
    const pnlSign  = p.pnl >= 0 ? '+' : '';
    return `<tr>
      <td><strong>${p.symbol}</strong></td>
      <td class="side-${p.side.toLowerCase()}">${p.side}</td>
      <td>${p.qty.toFixed(4)}</td>
      <td>$${fmt(p.entry_price)}</td>
      <td>$${fmt(p.mark_price)}</td>
      <td class="${pnlClass}">${pnlSign}$${fmt(p.pnl)}</td>
    </tr>`;
  }).join('');
}

/* ── Log polling ───────────────────────────────────────────────────────── */
async function fetchLogs() {
  try {
    const res  = await fetch(`/api/logs?since=${latestLogSeq}`);
    const data = await res.json();
    if (data.logs && data.logs.length > 0) {
      appendLogs(data.logs);
      latestLogSeq = data.latest_seq;
    }
  } catch (_) {}
}

function appendLogs(records) {
  const autoScroll = $('chk-autoscroll').checked;
  const frag       = document.createDocumentFragment();

  records.forEach(r => {
    const line = document.createElement('div');
    line.className = `log-line log-${r.level}`;
    line.innerHTML =
      `<span class="log-time">${esc(r.time)}</span>` +
      `<span class="log-level">${r.level}</span>` +
      `<span class="log-name">${esc(r.name)}</span>` +
      `<span class="log-msg">${esc(r.msg)}</span>`;
    frag.appendChild(line);
  });

  logConsole.appendChild(frag);

  /* Keep max 800 lines to avoid memory bloat */
  const lines = logConsole.querySelectorAll('.log-line');
  if (lines.length > 800) {
    for (let i = 0; i < lines.length - 800; i++) lines[i].remove();
  }

  if (autoScroll) logConsole.scrollTop = logConsole.scrollHeight;
}

$('btn-clear-log').addEventListener('click', () => {
  logConsole.innerHTML = '';
});

/* ── Helpers ───────────────────────────────────────────────────────────── */
function fmt(n) {
  if (n == null || isNaN(n)) return '—';
  return Number(n).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function pct(v) {
  if (v == null || isNaN(v)) return '—';
  return (v * 100).toFixed(1) + '%';
}

function esc(s) {
  return String(s)
    .replace(/&/g,'&amp;')
    .replace(/</g,'&lt;')
    .replace(/>/g,'&gt;');
}

function setText(id, val, fmt_fn) {
  const el = $(id);
  if (!el) return;
  el.textContent = (val != null && !isNaN(val)) ? fmt_fn(val) : '—';
}

function setColoured(id, val, fmt_fn) {
  const el = $(id);
  if (!el) return;
  if (val == null || isNaN(val)) { el.textContent = '—'; el.className = 'metric-value'; return; }
  el.textContent = fmt_fn(val);
  el.className   = `metric-value ${Number(val) >= 0 ? 'positive' : 'negative'}`;
}

function setBool(id, val, invertRed = false) {
  const el = $(id);
  if (!el) return;
  if (val == null) { el.textContent = '—'; el.className = 'metric-value'; return; }
  if (invertRed) {
    el.textContent = val ? 'YES' : 'NO';
    el.className   = `metric-value ${val ? 'negative' : 'positive'}`;
  } else {
    el.textContent = val ? 'YES' : 'NO';
    el.className   = `metric-value ${val ? 'positive' : 'negative'}`;
  }
}

/* ── Init ──────────────────────────────────────────────────────────────── */
fetchStatus();
fetchLogs();
statusInterval = setInterval(fetchStatus, 3000);
logInterval    = setInterval(fetchLogs,   1200);

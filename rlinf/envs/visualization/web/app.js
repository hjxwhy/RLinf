'use strict';

const $ = id => document.getElementById(id);
const colors = {command: '#2563eb', live: '#0c8a73', input: '#c37b16', raw: '#9333ea'};
const buttons = document.querySelectorAll('[data-command]');
const groups = new Map();
const cameras = new Map();
let frames = [], cursor = 0, runId, lastPreview = 0, busy = false, exiting = false;
let dialog, dialogTimer, lease = '', heartbeatPending = '';
let lastStatus, saving = false, instructionError = '';

function showInstruction(s) {
  const input = $('instruction');
  const editable = s.instruction_revision != null;
  $('instructionEditor').hidden = !editable;
  if (!editable) return false;
  if (!s.can_edit_instruction) input.value = s.instruction;
  const dirty = input.value.trim() !== s.instruction;
  const previewed = s.preview_revision === s.instruction_revision;
  input.disabled = saving || !s.can_edit_instruction;
  $('applyInstruction').disabled = input.disabled || !dirty || !input.value.trim();
  $('instructionHint').textContent = instructionError || (
    !s.can_edit_instruction ? '' :
    saving ? '正在应用…' :
    dirty ? (input.value.trim() ? '修改尚未应用' : '请输入任务指令') :
    previewed ? '已应用' :
    s.phase === 'running' ? '等待预测…' : '');
  return dirty || saving;
}

$('instruction').oninput = () => {
  instructionError = '';
  if (lastStatus) showStatus(lastStatus);
};
$('applyInstruction').onclick = async () => {
  const id = runId, revision = lastStatus.instruction_revision;
  const instruction = $('instruction').value.trim();
  saving = true;
  instructionError = '';
  showStatus(lastStatus);
  try {
    await post('instruction', 'apply', {revision, instruction});
    if (id === runId) clearDialog();
  } catch {
    if (id === runId) instructionError = '未应用，请检查状态后重试';
  } finally {
    if (id === runId) saving = false;
  }
};

function post(path, command, fields = {}) {
  return request('/api/' + path, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({run_id: runId, command, ...fields}),
    keepalive: command === 'disable'
  });
}

function executionCommand(command, key = '') {
  return post('execution', command, {key, revision: lastStatus.instruction_revision,
    hold_after_initialization: lastStatus.hold_after_initialization});
}

function clearDialog() {
  clearTimeout(dialogTimer);
  dialog = null;
  $('checkedRobot').checked = false;
  $('confirm').disabled = true;
  $('confirmation').close();
}

function releaseExecution() {
  const id = runId;
  lease = '';
  clearDialog();
  executionCommand('disable').catch(() => {
    if (id === runId) $('executionHint').textContent = '未收到关闭确认，请检查机器人状态。';
  });
}

function showExecution(s, dirty) {
  const mode = s.execution;
  $('execution').hidden = !mode;
  if (!mode) return;
  const holding = mode === 'holding';
  const moving = ['initializing', 'returning'].includes(s.phase);
  const canEnable = s.can_enable && (!holding || Boolean(lease));
  $('execution').dataset.mode = mode;
  $('executionState').textContent = mode === 'preview' && !moving ? '仅预览' : s.phase_label;
  if (mode === 'preview') $('executionHint').textContent = '';
  $('initialize').hidden = !s.can_initialize;
  $('initialize').disabled = busy || dirty || !s.can_initialize;
  $('poseMessage').hidden = !s.can_initialize || !s.pose_message;
  $('poseMessage').textContent = s.pose_message || '';
  $('enable').hidden = s.phase !== 'running' || !(holding || mode === 'preview');
  $('enable').textContent = holding ? '允许模型接管…' : '开启真机下发…';
  $('enable').disabled = busy || dirty || !canEnable;
  $('disable').hidden = mode === 'preview' || moving;
  $('disable').textContent = holding || mode === 'handoff' ? '停止保持' :
    s.can_return && lease ? '停止下发并回位' : '关闭下发';
  if (dialog && !(dialog.pose ? s.can_initialize : canEnable)) clearDialog();
}

async function requestConfirmation(pose) {
  const {run_id: id, phase, instruction_revision: revision} = lastStatus;
  try {
    const result = await executionCommand(pose ? 'prepare_pose' : 'prepare', pose ? '' : lease);
    if (id !== runId || document.hidden || phase !== lastStatus.phase ||
        revision !== lastStatus.instruction_revision) return;
    clearDialog();
    dialog = {pose, key: result.challenge};
    $('confirmTitle').textContent = pose ? '初始化姿态' : '开启真机下发';
    $('movement').textContent = pose
      ? '双臂和夹爪移至初始姿态并保持。'
      : lastStatus.pivot_enabled ? '双臂、夹爪和底盘' : '双臂和夹爪';
    $('confirmTask').hidden = pose;
    $('confirmTask').textContent = '当前指令 · ' + lastStatus.instruction;
    $('confirm').textContent = pose ? '确认初始化' : '确认下发';
    $('confirmation').showModal();
    dialogTimer = setTimeout(clearDialog, 15000);
  } catch {
    if (id === runId) $('executionHint').textContent = '当前不能授权，请检查推理状态。';
  }
}
$('initialize').onclick = () => requestConfirmation(true);
$('enable').onclick = () => requestConfirmation(false);
$('checkedRobot').onchange = () => { $('confirm').disabled = !$('checkedRobot').checked; };
$('cancel').onclick = clearDialog;
$('confirmation').oncancel = clearDialog;
$('confirm').onclick = () => {
  if (!dialog || !$('checkedRobot').checked || document.hidden) return;
  const {pose, key} = dialog;
  clearDialog();
  return sendCommand(pose ? 'confirm_pose' : 'confirm', key);
};

async function sendCommand(command, key) {
  if (busy) return;
  const id = runId;
  busy = true;
  buttons.forEach(b => b.disabled = true);
  try {
    if (!key) {
      await post('command', command);
      if (id === runId) exiting = command === 'exit';
      return;
    }
    const result = await executionCommand(command, key);
    if (id !== runId) return;
    if (document.hidden) return releaseExecution();
    lease = result.token;
    $('enable').hidden = true;
    $('disable').hidden = command === 'confirm_pose';
    if (command === 'return_pose' || command === 'stop_and_return') {
      await executionCommand('heartbeat', lease);
    }
  } catch (error) {
    if (id !== runId) return;
    if (key) releaseExecution();
    $(key ? 'executionHint' : 'message').textContent = error.message;
  } finally {
    if (id === runId) busy = false;
  }
}

$('disable').onclick = () => lastStatus.can_return && lease
  ? sendCommand('return_pose', lease) : releaseExecution();

function leavePage() {
  if (lease || dialog) releaseExecution();
}
window.addEventListener('pagehide', leavePage);
document.addEventListener('visibilitychange', () => { if (document.hidden) leavePage(); });
setInterval(async () => {
  if (!lease || heartbeatPending === lease || document.hidden) return;
  const key = lease;
  heartbeatPending = key;
  try {
    await executionCommand('heartbeat', key);
  } catch {
    if (key === lease) lease = '';
  } finally {
    if (key === heartbeatPending) heartbeatPending = '';
  }
}, 200);

function resetView(id) {
  clearDialog();
  lease = '';
  runId = id;
  busy = saving = exiting = false;
  frames = [];
  cursor = lastPreview = 0;
  groups.clear();
  cameras.clear();
  $('group').replaceChildren();
  $('cameras').replaceChildren();
  $('preview').hidden = true;
}

for (const button of document.querySelectorAll('[data-outcome]')) {
  button.onclick = async () => {
    const episode = lastStatus.pending_episode;
    try {
      await post('outcome', button.dataset.outcome, {episode});
      if (episode === lastStatus.pending_episode) $('outcome').hidden = true;
    } catch {
      $('message').textContent = '结果提交失败，请检查当前任务。';
    }
  };
}

function showStatus(s) {
  $('outcome').hidden = !s.pending_episode;
  if (s.run_id !== runId) {
    resetView(s.run_id);
    lastStatus = null;
  }
  if (lastStatus?.instruction_revision !== s.instruction_revision) {
    clearDialog();
    $('instruction').value = s.instruction || '';
    instructionError = '';
  }
  lastStatus = s;
  const dirty = showInstruction(s);
  showExecution(s, dirty);
  document.title = $('title').textContent = s.title || 'RLinf 评测控制台';
  $('mode').textContent = ['RLinf', s.mode_label].filter(Boolean).join(' · ');
  $('phase').textContent = $('runTitle').textContent =
    s.prediction_only && s.phase === 'running' ? '正在推理' : s.phase_label || s.phase;
  $('dot').className = 'dot ' + s.phase;
  $('fsm').hidden = s.fsm == null;
  $('fsm').textContent = 'FSM ' + s.fsm;
  $('message').textContent = s.reusable && ['ready', 'running', 'paused'].includes(s.phase) ? '' : s.message || '';
  const preview = Boolean(s.prediction_only || s.execution);
  const verb = preview ? '推理' : '执行';
  $('stepLabel').textContent = preview ? '预测帧数' : '执行帧数';
  showSignalLabels(preview);
  document.querySelector('label.live').hidden = preview;
  for (const button of buttons) {
    button.disabled = busy || !s.commands.includes(button.dataset.command);
    if (button.dataset.command === 'pause') {
      button.textContent = s.phase === 'returning' ? '中止回位' : s.phase === 'initializing' ? '中止初始化' : '暂停';
    } else if (button.dataset.command === 'start') {
      if (dirty) button.disabled = true;
      button.textContent = (s.phase === 'paused' ? '继续' : '开始') + verb;
    } else if (button.dataset.command === 'stop') {
      button.textContent = s.can_return && lease ? '停止推理并回位' : '停止' + verb;
    }
  }
  for (const key of ['steps', 'inferences', 'source', 'server']) $(key).textContent = s[key] ?? '—';
  $('hz').textContent = s.hz ? s.hz + ' Hz' : '—';
  $('progress').hidden = !s.total_steps;
  $('progress').max = s.total_steps || 1;
  $('progress').value = s.steps;
  $('progressLabel').textContent = s.total_steps
    ? s.steps + ' / ' + s.total_steps + ' 帧 · ' + (100 * s.steps / s.total_steps).toFixed(1) + '%'
    : '已' + verb + ' ' + s.steps + ' 帧';
  $('imageNote').textContent = s.phase === 'running' ? verb + '中的输入图像' : '预览';
  $('exports').hidden = !s.exports;
  $('recordPath').textContent = s.trace_path || '';
  document.querySelectorAll('.downloads a').forEach(a => a.classList.toggle('disabled', !s.steps));
  $('events').replaceChildren(...s.events.slice().reverse().map(event => {
    const row = document.createElement('div'), time = document.createElement('time');
    row.className = 'event';
    time.textContent = event.time;
    row.append(time, event.message);
    return row;
  }));
}

function showCameras(names, labels = {}) {
  if (Date.now() - lastPreview < 600) return;
  lastPreview = Date.now();
  for (const name of names) {
    if (!cameras.has(name)) {
      const image = new Image(), figure = document.createElement('figure');
      const wrap = document.createElement('div'), caption = document.createElement('figcaption');
      image.alt = caption.textContent = labels[name] || name;
      wrap.className = 'image-wrap';
      wrap.append(image);
      figure.append(wrap, caption);
      $('cameras').append(figure);
      cameras.set(name, image);
      $('preview').hidden = false;
    }
    cameras.get(name).src = '/api/image/' + encodeURIComponent(name) + '?t=' + lastPreview;
  }
}

// Match input, measured and commanded values by the same signal and component.
function addSignals(values, labels = {}) {
  for (const key of Object.keys(values)) {
    const parts = key.split('.');
    const source = Object.hasOwn(colors, parts[0]) ? parts.shift() : 'input';
    const axis = parts.length > 1 ? parts.pop() : '';
    const group = parts.join('.');
    if (!groups.has(group)) {
      groups.set(group, new Map());
      $('group').add(new Option(labels[group] || group, group));
    }
    const axes = groups.get(group);
    if (!axes.has(axis)) axes.set(axis, new Map());
    axes.get(axis).set(source, key);
  }
}

function showSignalLabels(preview) {
  const axes = groups.get($('group').value);
  const hasRaw = axes && Array.from(axes.values()).some(signals => signals.has('raw'));
  $('rawLegend').hidden = !hasRaw;
  $('commandLabel').textContent = hasRaw ? '衔接后目标' : preview ? '预测动作' : '下发动作';
  $('inputLabel').textContent = hasRaw ? '机器人反馈' : '模型输入状态';
}

function draw() {
  const canvas = $('chart'), axes = groups.get($('group').value);
  if (!axes || !canvas.clientWidth) return;
  showSignalLabels(lastStatus.prediction_only || lastStatus.execution);
  const width = canvas.clientWidth, height = Math.max(310, axes.size * 70 + 24);
  const scale = window.devicePixelRatio || 1;
  canvas.style.height = height + 'px';
  canvas.width = width * scale;
  canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  ctx.fillStyle = 'white';
  ctx.fillRect(0, 0, width, height);
  ctx.font = '11px system-ui';
  $('emptyChart').hidden = frames.length > 0;
  const end = frames.at(-1)?.time || 0, start = Math.max(0, end - Number($('window').value));
  const visible = frames.filter(f => f.time >= start);
  const sources = Array.from(document.querySelectorAll('.legend input[value]:checked'), el => el.value);
  const x = t => 60 + (width - 80) * (t - start) / Math.max(1, end - start);
  const stride = (height - 24) / axes.size;
  let index = 0;
  for (const [axis, signals] of axes) {
    const top = index++ * stride + 22, bottom = top + stride - 32;
    const series = sources.filter(name => signals.has(name));
    const values = visible.flatMap(f => series.map(name => f.values[signals.get(name)]).filter(Number.isFinite));
    const low = values.length ? Math.min(...values) : -1;
    const high = values.length ? Math.max(...values) : 1;
    const pad = Math.max((high - low) * 0.1, 0.025);
    const y = v => bottom - (bottom - top) * (v - low + pad) / (high - low + 2 * pad);
    ctx.fillStyle = '#526976';
    ctx.fillText(axis || $('group').value, 60, top - 7);
    ctx.strokeStyle = '#e0e7ec';
    ctx.setLineDash([]);
    for (const v of [low - pad, high + pad]) {
      ctx.fillText(v.toFixed(2), 3, y(v) + 3);
      ctx.beginPath();
      ctx.moveTo(60, y(v));
      ctx.lineTo(width - 20, y(v));
      ctx.stroke();
    }
    for (const source of series) {
      ctx.strokeStyle = colors[source];
      ctx.setLineDash(source === 'raw' ? [4, 4] :
        source === 'live' ? [6, 3] : source === 'input' ? [2, 3] : []);
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      let connected = false;
      for (const frame of visible) {
        const v = frame.values[signals.get(source)];
        if (!Number.isFinite(v)) { connected = false; continue; }
        if (connected) ctx.lineTo(x(frame.time), y(v));
        else ctx.moveTo(x(frame.time), y(v));
        connected = true;
      }
      ctx.stroke();
    }
  }
  for (let i = 0; i <= 4; i++) {
    const t = start + Math.max(1, end - start) * i / 4;
    ctx.fillText(t.toFixed(1) + 's', x(t) - 15, height - 5);
  }
}

async function request(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw Error('请求失败 ' + response.status);
  return response.json();
}

async function poll() {
  try {
    const status = await request('/api/status');
    showStatus(status);
    const data = await request('/api/telemetry?after=' + cursor);
    cursor = data.last_seq;
    const initial = groups.size === 0;
    for (const frame of data.frames) {
      addSignals(frame.values, status.signal_labels);
      if (frame.executed || status.prediction_only || status.execution) frames.push(frame);
    }
    if (initial && groups.has(status.default_signal)) $('group').value = status.default_signal;
    frames = frames.slice(-1800);
    showCameras(data.cameras, status.camera_labels);
    if (!$('freeze').checked && data.frames.length) draw();
  } catch {
    leavePage();
    $('instruction').disabled = true;
    $('initialize').disabled = true;
    $('applyInstruction').disabled = true;
    $('enable').disabled = true;
    $('phase').textContent = exiting ? '已退出' : '连接中断';
    $('dot').className = exiting ? 'dot' : 'dot error';
    buttons.forEach(b => b.disabled = true);
    if (exiting) {
      $('runTitle').textContent = '已退出';
      $('message').textContent = '本机评测已结束，可以关闭此页面。';
      return;
    }
  }
  setTimeout(poll, 300);
}

for (const button of buttons) {
  const command = button.dataset.command;
  button.onclick = () => command === 'stop' && lastStatus.can_return && lease
    ? sendCommand('stop_and_return', lease) : sendCommand(command);
}
document.querySelector('.charts-panel').onchange = draw;
$('saveChart').onclick = () => {
  const a = document.createElement('a');
  a.download = 'rlinf-tracking.png';
  a.href = $('chart').toDataURL('image/png');
  a.click();
};
new ResizeObserver(draw).observe($('chart'));
poll();

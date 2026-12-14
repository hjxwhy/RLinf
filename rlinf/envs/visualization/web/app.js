'use strict';

const $ = id => document.getElementById(id);
const colors = {command: '#2563eb', live: '#0c8a73', input: '#c37b16'};
const buttons = document.querySelectorAll('[data-command]');
const groups = new Map();
const cameras = new Map();
let frames = [], cursor = 0, runId, lastPreview = 0, busy = false;

function resetView(id) {
  runId = id;
  frames = [];
  cursor = lastPreview = 0;
  groups.clear();
  cameras.clear();
  $('group').replaceChildren();
  $('cameras').replaceChildren();
  $('preview').hidden = true;
}

function showStatus(s) {
  if (s.run_id !== runId) resetView(s.run_id);
  document.title = $('title').textContent = s.title || 'RLinf 评测控制台';
  $('mode').textContent = ['RLinf', s.mode_label].filter(Boolean).join(' · ');
  $('phase').textContent = $('runTitle').textContent = s.phase_label || s.phase;
  $('dot').className = 'dot ' + s.phase;
  $('fsm').hidden = s.fsm == null;
  $('fsm').textContent = 'FSM ' + s.fsm;
  $('message').textContent = s.message || '';
  for (const button of buttons) {
    button.disabled = busy || !s.commands.includes(button.dataset.command);
    if (button.dataset.command === 'start') {
      button.textContent = s.phase === 'paused' ? '继续执行' : '开始执行';
    }
  }
  for (const key of ['steps', 'inferences', 'source', 'server']) $(key).textContent = s[key] ?? '—';
  $('hz').textContent = s.hz ? s.hz + ' Hz' : '—';
  $('progress').hidden = !s.total_steps;
  $('progress').max = s.total_steps || 1;
  $('progress').value = s.steps;
  $('progressLabel').textContent = s.total_steps
    ? s.steps + ' / ' + s.total_steps + ' 帧 · ' + (100 * s.steps / s.total_steps).toFixed(1) + '%'
    : '已执行 ' + s.steps + ' 帧';
  $('imageNote').textContent = s.phase === 'running' ? '执行中的输入图像' : '预览';
  $('exports').hidden = !s.exports;
  $('recordPath').textContent = s.trace_path || '';
  document.querySelectorAll('.downloads a').forEach(a => a.classList.toggle('disabled', !s.steps));
  $('events').replaceChildren(...s.events.reverse().map(event => {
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

function draw() {
  const canvas = $('chart'), axes = groups.get($('group').value);
  if (!axes || !canvas.clientWidth) return;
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
      ctx.setLineDash(source === 'live' ? [6, 3] : source === 'input' ? [2, 3] : []);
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
      if (frame.executed) frames.push(frame);
    }
    if (initial && groups.has(status.default_signal)) $('group').value = status.default_signal;
    frames = frames.slice(-1800);
    showCameras(data.cameras, status.camera_labels);
    if (!$('freeze').checked && data.frames.length) draw();
  } catch {
    $('phase').textContent = '连接中断';
    $('dot').className = 'dot error';
    buttons.forEach(b => b.disabled = true);
  }
  setTimeout(poll, 300);
}

for (const button of buttons) {
  button.onclick = async () => {
    if (busy) return;
    busy = true;
    buttons.forEach(b => b.disabled = true);
    try {
      await request('/api/command', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({command: button.dataset.command})
      });
    } catch (error) {
      $('message').textContent = error.message;
    } finally {
      busy = false;
    }
  };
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

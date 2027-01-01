const MODELS = {
  cve: { id: 'cve300k', label: 'CVE' },
  license: { id: 'licenses300k', label: 'License' },
  se: { id: 'se300k', label: 'Super User' },
};

const DEFAULT_TEMPERATURE = 0.8;

const els = {
  type: document.getElementById('type'),
  temperature: document.getElementById('temperature'),
  seed: document.getElementById('seed'),
  generate: document.getElementById('generate'),
  generateLabel: document.getElementById('generate-label'),
  download: document.getElementById('download'),
  sidebar: document.getElementById('sidebar'),
  sidebarToggle: document.getElementById('sidebar-toggle'),
  status: document.getElementById('status'),
  statusText: document.getElementById('status-text'),
  welcome: document.getElementById('welcome'),
  result: document.getElementById('result'),
  resultInfo: document.getElementById('result-info'),
  resultText: document.getElementById('result-text'),
  copy: document.getElementById('copy'),
};

let worker = null;
let nextId = 0;
const pending = new Map();
let ready = false;
let busy = false;
let currentText = '';

function setStatus(state, text) {
  els.status.dataset.state = state;
  els.statusText.textContent = text;
}

function send(action, payload = {}) {
  return new Promise((resolve, reject) => {
    if (!worker) {
      reject(new Error('Worker unavailable'));
      return;
    }
    const id = ++nextId;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, action, ...payload });
  });
}

function handleWorkerMessage(event) {
  const msg = event.data;
  const entry = pending.get(msg.id);
  if (!entry) return;
  pending.delete(msg.id);
  if (msg.ok) entry.resolve(msg);
  else entry.reject(new Error(msg.error || 'Unknown worker error'));
}

function randomSeed() {
  if (window.crypto && window.crypto.getRandomValues) {
    const buf = new Uint32Array(1);
    window.crypto.getRandomValues(buf);
    return buf[0];
  }
  return Math.floor(Math.random() * 0x100000000) >>> 0;
}

function preloadCurrent() {
  if (!ready) return;
  const model = MODELS[els.type.value];
  if (!model) return;
  send('preload', { modelId: model.id }).catch(() => {});
}

function setSidebar(open) {
  els.sidebar.hidden = !open;
  els.sidebarToggle.setAttribute('aria-expanded', String(open));
}

function readTemperature() {
  let value = Number.parseFloat(els.temperature.value);
  if (!Number.isFinite(value)) value = DEFAULT_TEMPERATURE;
  value = Math.min(2, Math.max(0, Math.round(value * 100) / 100));
  els.temperature.value = String(value);
  return value;
}

function readSeed() {
  const raw = els.seed.value.trim();
  if (!raw) return randomSeed();
  if (!/^\d+$/.test(raw)) throw new Error('Seed must be a whole number between 0 and 4,294,967,295.');
  const value = Number(raw);
  if (!Number.isSafeInteger(value) || value > 0xffffffff) {
    throw new Error('Seed must be a whole number between 0 and 4,294,967,295.');
  }
  return value;
}

function showLoading(model, seed) {
  currentText = '';
  els.welcome.hidden = true;
  els.result.hidden = false;
  els.resultInfo.textContent = `${model.id} · seed ${seed}`;
  els.copy.hidden = true;
  els.resultText.className = 'result-text loading';
  els.resultText.textContent = 'generating';
}

function showResult(model, seed, res) {
  const seconds = (res.elapsedMs / 1000).toFixed(2);
  els.resultInfo.textContent = `${model.id} · ${res.tokens} tokens · seed ${seed} · ${seconds} s`;
  els.resultText.className = 'result-text';
  els.resultText.textContent = res.text;
  currentText = res.text;
  els.copy.hidden = false;
  els.copy.textContent = 'Copy';
}

function showError(model, seed, message) {
  currentText = '';
  els.welcome.hidden = true;
  els.result.hidden = false;
  els.resultInfo.textContent = seed === null ? `${model.id} · seed error` : `${model.id} · seed ${seed} · error`;
  els.copy.hidden = true;
  els.resultText.className = 'result-text error';
  els.resultText.textContent = message || 'Generation failed.';
}

function setBusy(value) {
  busy = value;
  els.generate.disabled = value || !ready;
  els.generateLabel.textContent = value ? 'Generating…' : 'Generate';
  els.generate.setAttribute('aria-busy', value ? 'true' : 'false');
  els.type.disabled = value;
  els.temperature.disabled = value;
  els.seed.disabled = value;
}

async function copyText(text) {
  if (navigator.clipboard && window.isSecureContext) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const area = document.createElement('textarea');
  area.value = text;
  area.style.position = 'fixed';
  area.style.opacity = '0';
  document.body.append(area);
  area.select();
  const ok = document.execCommand('copy');
  area.remove();
  if (!ok) throw new Error('copy failed');
}

function downloadModel() {
  const model = MODELS[els.type.value];
  if (!model) return;
  const link = document.createElement('a');
  link.href = `models/${model.id}/model.bin`;
  link.download = `${model.id}-model.bin`;
  document.body.append(link);
  link.click();
  link.remove();
}

async function onSubmit(event) {
  event.preventDefault();
  if (busy || !ready) return;
  const model = MODELS[els.type.value];
  if (!model) return;
  const temperature = readTemperature();
  let seed;
  try {
    seed = readSeed();
  } catch (err) {
    showError(model, null, err.message);
    return;
  }
  setBusy(true);
  showLoading(model, seed);
  try {
    const res = await send('generate', { modelId: model.id, seed, temperature });
    showResult(model, seed, res);
  } catch (err) {
    showError(model, seed, err && err.message ? err.message : String(err));
  } finally {
    setBusy(false);
  }
}

function showFatal(info, message) {
  els.welcome.hidden = true;
  els.result.hidden = false;
  els.resultInfo.textContent = info;
  els.copy.hidden = true;
  els.resultText.className = 'result-text error';
  els.resultText.textContent = message;
}

function init() {
  if (!('WebAssembly' in window) || !('Worker' in window)) {
    setStatus('error', 'wasm: unavailable');
    showFatal('browser unsupported', 'This browser does not support Web Workers and WebAssembly.');
    return;
  }
  worker = new Worker('worker.js');
  worker.onmessage = handleWorkerMessage;
  worker.onerror = (event) => {
    setStatus('error', 'wasm: failed');
    els.generate.disabled = true;
    for (const { reject } of pending.values()) reject(new Error('Worker failed to load'));
    pending.clear();
    showFatal('worker error', event.message || 'Worker failed to load.');
  };
  send('init')
    .then(() => {
      ready = true;
      setStatus('ready', 'wasm: ready');
      els.generate.disabled = false;
      preloadCurrent();
    })
    .catch((err) => {
      setStatus('error', 'wasm: failed');
      els.generate.disabled = true;
      showFatal('wasm error', err && err.message ? err.message : 'Failed to initialize WASM.');
    });
}

els.generate.addEventListener('click', onSubmit);
els.type.addEventListener('change', preloadCurrent);
els.temperature.addEventListener('blur', readTemperature);
els.sidebarToggle.addEventListener('click', () => setSidebar(els.sidebar.hidden));
els.download.addEventListener('click', downloadModel);
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && !els.sidebar.hidden) setSidebar(false);
});
els.copy.addEventListener('click', async () => {
  try {
    await copyText(currentText);
    els.copy.textContent = 'Copied';
  } catch {
    els.copy.textContent = 'Copy failed';
  }
  setTimeout(() => {
    els.copy.textContent = 'Copy';
  }, 1400);
});

init();

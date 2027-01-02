const MODELS = {
  cve: { id: 'cve300k', label: 'CVE' },
  license: { id: 'licenses300k', label: 'License' },
  se: { id: 'se300k', label: 'Super User' },
  bible: { id: 'bible300k', label: 'Bible' },
  rfc: { id: 'rfc300k', label: 'IETF RFC' },
  kernel: { id: 'kernelcommits300k', label: 'Linux kernel commits' },
  clickbait: { id: 'clickbait300k', label: 'Clickbait' },
};

const DEFAULT_TEMPERATURE = 0.8;

const els = {
  app: document.getElementById('app'),
  type: document.getElementById('type'),
  temperature: document.getElementById('temperature'),
  seed: document.getElementById('seed'),
  generate: document.getElementById('generate'),
  generateLabel: document.getElementById('generate-label'),
  download: document.getElementById('download'),
  sidebar: document.getElementById('sidebar'),
  sidebarToggle: document.getElementById('sidebar-toggle'),
  kernelWarning: document.getElementById('kernel-warning'),
  welcome: document.getElementById('welcome'),
  result: document.getElementById('result'),
  resultText: document.getElementById('result-text'),
  resultStats: document.getElementById('result-stats'),
  copy: document.getElementById('copy'),
};

let worker = null;
let nextId = 0;
const pending = new Map();
let ready = false;
let busy = false;
let currentText = '';

function send(action, payload = {}, onProgress = null) {
  return new Promise((resolve, reject) => {
    if (!worker) {
      reject(new Error('Worker unavailable'));
      return;
    }
    const id = ++nextId;
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, action, ...payload });
  });
}

function handleWorkerMessage(event) {
  const msg = event.data;
  const entry = pending.get(msg.id);
  if (!entry) return;
  if (msg.progress) {
    if (entry.onProgress) entry.onProgress(msg);
    return;
  }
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

function updateModelNotice() {
  els.kernelWarning.hidden = els.type.value !== 'kernel';
}

function setSidebar(open) {
  els.sidebar.hidden = !open;
  els.sidebarToggle.setAttribute('aria-expanded', String(open));
  els.app.classList.toggle('sidebar-open', open);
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

function updateStats(tokens, elapsedMs) {
  const seconds = elapsedMs / 1000;
  const rate = seconds > 0 ? tokens / seconds : 0;
  els.resultStats.textContent = `${Math.max(0, Math.round(tokens)).toLocaleString()} tokens · ${rate.toFixed(1)} tok/s`;
}

function showLoading() {
  currentText = '';
  els.welcome.hidden = true;
  els.result.hidden = false;
  els.copy.hidden = true;
  els.resultText.className = 'result-text streaming';
  els.resultText.textContent = '';
  els.resultStats.hidden = false;
  updateStats(0, 0);
}

function showResult(res) {
  els.resultText.className = 'result-text';
  els.resultText.textContent = res.text;
  currentText = res.text;
  els.copy.hidden = false;
  els.copy.textContent = 'Copy';
  els.resultStats.hidden = false;
  updateStats(res.tokens, res.elapsedMs);
}

function showError(message) {
  currentText = '';
  els.welcome.hidden = true;
  els.result.hidden = false;
  els.copy.hidden = true;
  els.resultStats.hidden = true;
  els.resultText.className = 'result-text error';
  els.resultText.textContent = message || 'Generation failed.';
}

function setBusy(value) {
  busy = value;
  els.generate.disabled = value;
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

async function onGenerate() {
  if (busy || !worker) return;
  const model = MODELS[els.type.value];
  if (!model) return;
  const temperature = readTemperature();
  let seed;
  try {
    seed = readSeed();
  } catch (err) {
    showError(err.message);
    return;
  }
  if (!els.sidebar.hidden) setSidebar(false);
  setBusy(true);
  showLoading();
  try {
    const res = await send(
      'generate',
      { modelId: model.id, seed, temperature },
      (progress) => {
        els.resultText.textContent = progress.text;
        updateStats(progress.tokens, progress.elapsedMs);
      },
    );
    showResult(res);
  } catch (err) {
    showError(err && err.message ? err.message : String(err));
  } finally {
    setBusy(false);
  }
}

function showFatal(message) {
  els.welcome.hidden = true;
  els.result.hidden = false;
  els.copy.hidden = true;
  els.resultStats.hidden = true;
  els.resultText.className = 'result-text error';
  els.resultText.textContent = message;
}

function init() {
  if (!('WebAssembly' in window) || !('Worker' in window)) {
    showFatal('This browser does not support Web Workers and WebAssembly.');
    return;
  }
  worker = new Worker('worker.js?v=20270102-1');
  worker.onmessage = handleWorkerMessage;
  worker.onerror = (event) => {
    els.generate.disabled = true;
    for (const { reject } of pending.values()) reject(new Error('Worker failed to load'));
    pending.clear();
    showFatal(event.message || 'Worker failed to load.');
  };
  send('init')
    .then(() => {
      ready = true;
      els.generate.disabled = false;
      preloadCurrent();
    })
    .catch((err) => {
      els.generate.disabled = true;
      showFatal(err && err.message ? err.message : 'Failed to initialize WASM.');
    });
}

els.generate.addEventListener('click', onGenerate);
els.type.addEventListener('change', () => {
  updateModelNotice();
  preloadCurrent();
});
els.temperature.addEventListener('blur', readTemperature);
els.sidebarToggle.addEventListener('click', () => setSidebar(els.sidebar.hidden));
els.download.addEventListener('click', downloadModel);
for (const input of [els.temperature, els.seed]) {
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      onGenerate();
    }
  });
}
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

updateModelNotice();
init();

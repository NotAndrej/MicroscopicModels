const MODELS = {
  cve: { id: 'cve300k', label: 'CVE' },
  license: { id: 'licenses300k', label: 'License' },
};

const DEFAULT_TOKENS = 500;
const MAX_TOKENS = 2000;

const els = {
  form: document.getElementById('controls'),
  type: document.getElementById('type'),
  tokens: document.getElementById('tokens'),
  generate: document.getElementById('generate'),
  generateLabel: document.getElementById('generate-label'),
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

function clampTokens() {
  let tokens = Number.parseInt(els.tokens.value, 10);
  if (!Number.isFinite(tokens)) tokens = DEFAULT_TOKENS;
  tokens = Math.min(MAX_TOKENS, Math.max(1, Math.round(tokens)));
  els.tokens.value = String(tokens);
  return tokens;
}

function showLoading(model, tokens, seed) {
  els.welcome.hidden = true;
  els.result.hidden = false;
  els.resultInfo.textContent = `${model.id} · ${tokens} tokens · seed ${seed}`;
  els.copy.hidden = true;
  els.resultText.className = 'result-text loading';
  els.resultText.textContent = 'generating';
}

function showResult(model, tokens, seed, res) {
  const seconds = (res.elapsedMs / 1000).toFixed(2);
  els.resultInfo.textContent = `${model.id} · ${tokens} tokens · seed ${seed} · ${seconds} s`;
  els.resultText.className = 'result-text';
  els.resultText.textContent = res.text || '(empty output)';
  currentText = res.text || '';
  els.copy.hidden = false;
  els.copy.textContent = 'Copy';
}

function showError(model, tokens, seed, message) {
  els.resultInfo.textContent = `${model.id} · ${tokens} tokens · seed ${seed} · error`;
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
  els.tokens.disabled = value;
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

async function onSubmit(event) {
  event.preventDefault();
  if (busy || !ready) return;
  const model = MODELS[els.type.value];
  if (!model) return;
  const tokens = clampTokens();
  const seed = randomSeed();
  setBusy(true);
  showLoading(model, tokens, seed);
  try {
    const res = await send('generate', { modelId: model.id, tokens, seed });
    showResult(model, tokens, seed, res);
  } catch (err) {
    showError(model, tokens, seed, err && err.message ? err.message : String(err));
  } finally {
    setBusy(false);
  }
}

function init() {
  if (!('WebAssembly' in window) || !('Worker' in window)) {
    setStatus('error', 'wasm: unavailable');
    els.welcome.hidden = true;
    els.result.hidden = false;
    els.resultInfo.textContent = 'browser unsupported';
    els.resultText.className = 'result-text error';
    els.resultText.textContent = 'This browser does not support Web Workers and WebAssembly.';
    return;
  }
  worker = new Worker('worker.js');
  worker.onmessage = handleWorkerMessage;
  worker.onerror = (event) => {
    setStatus('error', 'wasm: failed');
    els.generate.disabled = true;
    for (const { reject } of pending.values()) reject(new Error('Worker failed to load'));
    pending.clear();
    els.welcome.hidden = true;
    els.result.hidden = false;
    els.resultInfo.textContent = 'worker error';
    els.resultText.className = 'result-text error';
    els.resultText.textContent = event.message || 'Worker failed to load.';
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
      els.welcome.hidden = true;
      els.result.hidden = false;
      els.resultInfo.textContent = 'wasm error';
      els.resultText.className = 'result-text error';
      els.resultText.textContent = err && err.message ? err.message : 'Failed to initialize WASM.';
    });
}

els.form.addEventListener('submit', onSubmit);
els.type.addEventListener('change', preloadCurrent);
els.tokens.addEventListener('blur', clampTokens);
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

let wasmPromise = null;
let activeModelId = null;
let progressHandler = null;
const modelCache = new Map();

const MAX_NEW_TOKENS = 10000;
const TOP_P = 0.9;
const STOP_MODES = { cve300k: 2, licenses300k: 1, se300k: 3, bible300k: 4, rfc300k: 5, kernelcommits300k: 6, clickbait300k: 7 };

async function initWasm() {
  if (!wasmPromise) {
    wasmPromise = (async () => {
      const url = new URL('./wasm/microscopicmodels.wasm', self.location);
      url.searchParams.set('v', '20270102-1');
      const response = await fetch(url, { cache: 'no-store' });
      if (!response.ok) throw new Error(`Failed to load WASM (${response.status})`);
      const imports = {
        env: {
          mm_progress: (outLen) => {
            if (progressHandler) progressHandler(outLen);
          },
        },
      };
      const { instance } = await WebAssembly.instantiate(await response.arrayBuffer(), imports);
      return instance.exports;
    })();
  }
  return wasmPromise;
}

function wasmError(ex) {
  const ptr = ex.mm_error_ptr();
  const bytes = new Uint8Array(ex.memory.buffer);
  let end = ptr;
  while (end < bytes.length && bytes[end] !== 0) end++;
  return new TextDecoder().decode(bytes.slice(ptr, end)) || 'unknown error';
}

async function loadModel(modelId) {
  if (modelCache.has(modelId)) return modelCache.get(modelId);
  const base = new URL(`./models/${encodeURIComponent(modelId)}/`, self.location);
  const [configResponse, modelResponse] = await Promise.all([
    fetch(new URL('config.json', base), { cache: 'no-store' }),
    fetch(new URL('model.bin', base), { cache: 'no-store' }),
  ]);
  if (!configResponse.ok) throw new Error(`Missing config.json for ${modelId} (${configResponse.status})`);
  if (!modelResponse.ok) throw new Error(`Missing model.bin for ${modelId} (${modelResponse.status})`);
  const config = await configResponse.json();
  if (config.format !== 'microscopicmodels-web-fp32') {
    throw new Error(`Unsupported model format for ${modelId}`);
  }
  const bytes = new Uint8Array(await modelResponse.arrayBuffer());
  const entry = { config, bytes };
  modelCache.set(modelId, entry);
  return entry;
}

function ensureLoaded(ex, modelId, entry) {
  if (activeModelId === modelId) return;
  if (entry.bytes.byteLength > ex.mm_model_capacity()) {
    throw new Error(`Model ${modelId} does not fit in the WASM buffer`);
  }
  const arch = entry.config.architecture;
  new Uint8Array(ex.memory.buffer, ex.mm_model_ptr(), entry.bytes.byteLength).set(entry.bytes);
  const rc = ex.mm_load(
    entry.bytes.byteLength,
    arch.vocab_size,
    arch.dim,
    arch.hidden_dim,
    arch.n_layers,
    arch.n_heads,
    arch.n_kv_heads,
    arch.max_seq_len,
    arch.tie_embeddings ? 1 : 0,
  );
  if (rc !== 0) throw new Error(`Model rejected: ${wasmError(ex)}`);
  activeModelId = modelId;
}

function stripCveMarkdown(text) {
  return text
    .replace(/\r\n/g, '\n')
    .replace(/\[([^\]\n]+)\]\([^)\n]*\)?/g, '$1')
    .replace(/^[ \t]*#{1,6}[ \t]*/gm, '')
    .replace(/^[ \t]*[*+-][ \t]+/gm, '')
    .replace(/^[ \t]*([-*_])\1{2,}[ \t]*$/gm, '')
    .replace(/`/g, '')
    .replace(/\*\*/g, '')
    .replace(/\*/g, '')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n');
}

function cleanText(text, modelId) {
  if (modelId === 'bible300k') return text.replace(/^[ \t]*\d+[ \t]+/gm, '');
  if (modelId === 'cve300k') return stripCveMarkdown(text);
  return text;
}

async function generate({ id, modelId, seed, temperature }) {
  const ex = await initWasm();
  const entry = await loadModel(modelId);
  ensureLoaded(ex, modelId, entry);
  const prompt = new TextEncoder().encode(entry.config.prompt || '');
  if (prompt.length > ex.mm_prompt_capacity()) throw new Error('Prompt is too long');
  new Uint8Array(ex.memory.buffer, ex.mm_prompt_ptr(), prompt.length).set(prompt);
  const temp = Number.isFinite(temperature) ? temperature : 0.8;
  const stopMode = STOP_MODES[modelId] || 0;
  const skip = Math.min(prompt.length, entry.config.architecture.max_seq_len);
  const started = performance.now();
  let lastPost = 0;
  const previewDecoder = new TextDecoder('utf-8');
  progressHandler = (outLenNow) => {
    const now = performance.now();
    if (lastPost === 0 || now - lastPost >= 16) {
      lastPost = now;
      const bytes = new Uint8Array(ex.memory.buffer, ex.mm_output_ptr(), outLenNow);
      self.postMessage({
        id,
        progress: true,
        text: cleanText(previewDecoder.decode(bytes), modelId),
        tokens: Math.max(0, outLenNow - skip),
        elapsedMs: now - started,
      });
    }
  };
  let outLen;
  try {
    outLen = ex.mm_generate(prompt.length, MAX_NEW_TOKENS, seed, temp, TOP_P, 0, stopMode);
  } finally {
    progressHandler = null;
  }
  const elapsedMs = performance.now() - started;
  if (outLen < 0) throw new Error(`Generation failed: ${wasmError(ex)}`);
  const bytes = new Uint8Array(ex.memory.buffer, ex.mm_output_ptr(), outLen);
  const text = cleanText(new TextDecoder('utf-8').decode(bytes), modelId);
  return { text, tokens: Math.max(0, outLen - skip), elapsedMs };
}

let chain = Promise.resolve();

self.onmessage = (event) => {
  const msg = event.data;
  chain = chain.then(async () => {
    try {
      if (msg.action === 'init') {
        await initWasm();
        self.postMessage({ id: msg.id, ok: true, action: 'init' });
      } else if (msg.action === 'preload') {
        await initWasm();
        await loadModel(msg.modelId);
        self.postMessage({ id: msg.id, ok: true, action: 'preload', modelId: msg.modelId });
      } else if (msg.action === 'generate') {
        const result = await generate(msg);
        self.postMessage({
          id: msg.id,
          ok: true,
          action: 'generate',
          modelId: msg.modelId,
          seed: msg.seed,
          ...result,
        });
      } else {
        throw new Error('Unknown worker action');
      }
    } catch (err) {
      self.postMessage({
        id: msg.id,
        ok: false,
        action: msg.action,
        modelId: msg.modelId,
        error: err && err.message ? err.message : String(err),
      });
    }
  });
};

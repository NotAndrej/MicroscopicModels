let wasmPromise = null;
let activeModelId = null;
const modelCache = new Map();

async function initWasm() {
  if (!wasmPromise) {
    wasmPromise = (async () => {
      const url = new URL('./wasm/microscopicmodels.wasm', self.location);
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Failed to load WASM (${response.status})`);
      const { instance } = await WebAssembly.instantiate(await response.arrayBuffer(), {});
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
    fetch(new URL('config.json', base)),
    fetch(new URL('model.bin', base)),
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

async function generate({ modelId, tokens, seed }) {
  const ex = await initWasm();
  const entry = await loadModel(modelId);
  ensureLoaded(ex, modelId, entry);
  const prompt = new TextEncoder().encode(entry.config.prompt || '');
  if (prompt.length > ex.mm_prompt_capacity()) throw new Error('Prompt is too long');
  new Uint8Array(ex.memory.buffer, ex.mm_prompt_ptr(), prompt.length).set(prompt);
  const started = performance.now();
  const outLen = ex.mm_generate(prompt.length, tokens, seed, 1.0, 0.9, 0);
  const elapsedMs = performance.now() - started;
  if (outLen < 0) throw new Error(`Generation failed: ${wasmError(ex)}`);
  const skip = Math.min(prompt.length, entry.config.architecture.max_seq_len);
  const bytes = new Uint8Array(ex.memory.buffer, ex.mm_output_ptr() + skip, outLen - skip);
  const text = new TextDecoder('utf-8').decode(bytes).trimStart().replace(/\u0000/g, '');
  return { text, elapsedMs };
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
          tokens: msg.tokens,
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

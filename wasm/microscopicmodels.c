typedef unsigned char u8;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef float f32;

#define MODEL_CAP (4u * 1024u * 1024u)
#define PROMPT_CAP 4096
#define OUTPUT_CAP 16384

#define MAX_VOCAB 256
#define MAX_DIM 64
#define MAX_HIDDEN 192
#define MAX_LAYERS 8
#define MAX_HEADS 8
#define MAX_KV_HEADS 8
#define MAX_SEQ 128
#define MAX_KV_DIM 64
#define MAX_HEAD_DIM 16

#define EXPORT __attribute__((visibility("default")))

static u8 model_buf[MODEL_CAP] __attribute__((aligned(16)));
static u8 prompt_buf[PROMPT_CAP];
static u8 output_buf[OUTPUT_CAP];
static char error_buf[128];

static int loaded;
static int cfg_vocab;
static int cfg_dim;
static int cfg_hidden;
static int cfg_layers;
static int cfg_heads;
static int cfg_kv_heads;
static int cfg_max_seq;
static int cfg_tie;
static int cfg_head_dim;
static int cfg_kv_dim;

static const f32 *p_tok;
static const f32 *p_norm;
static const f32 *p_lm;
static const f32 *p_rope_cos;
static const f32 *p_rope_sin;
static const f32 *p_an[MAX_LAYERS];
static const f32 *p_q[MAX_LAYERS];
static const f32 *p_k[MAX_LAYERS];
static const f32 *p_v[MAX_LAYERS];
static const f32 *p_o[MAX_LAYERS];
static const f32 *p_fn[MAX_LAYERS];
static const f32 *p_w1[MAX_LAYERS];
static const f32 *p_w2[MAX_LAYERS];
static const f32 *p_w3[MAX_LAYERS];

static f32 x_buf[MAX_DIM];
static f32 h_buf[MAX_DIM];
static f32 q_buf[MAX_DIM];
static f32 k_buf[MAX_KV_DIM];
static f32 v_buf[MAX_KV_DIM];
static f32 y_buf[MAX_DIM];
static f32 o_buf[MAX_DIM];
static f32 gate_buf[MAX_HIDDEN];
static f32 up_buf[MAX_HIDDEN];
static f32 act_buf[MAX_HIDDEN];
static f32 logits_buf[MAX_VOCAB];
static f32 probs_buf[MAX_VOCAB];
static f32 scores_buf[MAX_SEQ];
static int idx_buf[MAX_VOCAB];
static f32 k_cache[MAX_LAYERS * MAX_SEQ * MAX_KV_DIM];
static f32 v_cache[MAX_LAYERS * MAX_SEQ * MAX_KV_DIM];
static u64 rng_state;

static void set_error(const char *msg) {
  int i = 0;
  while (msg[i] && i < (int)sizeof(error_buf) - 1) {
    error_buf[i] = msg[i];
    i++;
  }
  error_buf[i] = 0;
}

static f32 mm_expf(f32 x) {
  if (x < -87.0f) return 0.0f;
  if (x > 88.0f) x = 88.0f;
  const f32 inv_ln2 = 1.4426950408889634f;
  f32 z = x * inv_ln2;
  int ni = (int)(z >= 0.0f ? z + 0.5f : z - 0.5f);
  f32 r = x - (f32)ni * 0.6931471805599453f;
  f32 p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f +
          r * (0.008333334f + r * (0.0013888889f + r * 0.0001984127f))))));
  union { u32 u; f32 f; } scale;
  scale.u = (u32)(ni + 127) << 23;
  return p * scale.f;
}

static f32 rng_f32(void) {
  rng_state += 0x9E3779B97F4A7C15ULL;
  u64 z = rng_state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= z >> 31;
  return (f32)((u32)(z >> 40)) * (1.0f / 16777216.0f);
}

static void matvec(const f32 *w, const f32 *x, f32 *out, int out_dim, int in_dim) {
  for (int o = 0; o < out_dim; o++) {
    const f32 *row = w + o * in_dim;
    f32 s = 0.0f;
    for (int i = 0; i < in_dim; i++) s += row[i] * x[i];
    out[o] = s;
  }
}

static void rmsnorm(const f32 *x, const f32 *w, f32 *out, int dim) {
  f32 ss = 0.0f;
  for (int i = 0; i < dim; i++) ss += x[i] * x[i];
  f32 scale = 1.0f / __builtin_sqrtf(ss / (f32)dim + 1e-5f);
  for (int i = 0; i < dim; i++) out[i] = x[i] * scale * w[i];
}

static void rope(f32 *vec, int n_heads, int half, const f32 *cos, const f32 *sin) {
  for (int h = 0; h < n_heads; h++) {
    f32 *v = vec + h * cfg_head_dim;
    for (int j = 0; j < half; j++) {
      f32 x1 = v[2 * j];
      f32 x2 = v[2 * j + 1];
      v[2 * j] = x1 * cos[j] - x2 * sin[j];
      v[2 * j + 1] = x1 * sin[j] + x2 * cos[j];
    }
  }
}

static void forward_token(int tok, int pos) {
  const int dim = cfg_dim;
  const int hidden = cfg_hidden;
  const int head_dim = cfg_head_dim;
  const int kv_dim = cfg_kv_dim;
  const int half = head_dim / 2;
  const f32 inv_sqrt_hd = 1.0f / __builtin_sqrtf((f32)head_dim);
  const int repeat = cfg_heads / cfg_kv_heads;

  for (int i = 0; i < dim; i++) x_buf[i] = p_tok[tok * dim + i];
  const f32 *cos = p_rope_cos + pos * half;
  const f32 *sin = p_rope_sin + pos * half;

  for (int l = 0; l < cfg_layers; l++) {
    rmsnorm(x_buf, p_an[l], h_buf, dim);
    matvec(p_q[l], h_buf, q_buf, dim, dim);
    matvec(p_k[l], h_buf, k_buf, kv_dim, dim);
    matvec(p_v[l], h_buf, v_buf, kv_dim, dim);
    rope(q_buf, cfg_heads, half, cos, sin);
    rope(k_buf, cfg_kv_heads, half, cos, sin);

    f32 *kc = k_cache + (l * MAX_SEQ + pos) * MAX_KV_DIM;
    f32 *vc = v_cache + (l * MAX_SEQ + pos) * MAX_KV_DIM;
    for (int i = 0; i < kv_dim; i++) {
      kc[i] = k_buf[i];
      vc[i] = v_buf[i];
    }

    for (int h = 0; h < cfg_heads; h++) {
      const f32 *qh = q_buf + h * head_dim;
      int kvh = h / repeat;
      for (int j = 0; j <= pos; j++) {
        const f32 *kj = k_cache + ((l * MAX_SEQ + j) * MAX_KV_DIM) + kvh * head_dim;
        f32 s = 0.0f;
        for (int d = 0; d < head_dim; d++) s += qh[d] * kj[d];
        scores_buf[j] = s * inv_sqrt_hd;
      }
      f32 mx = scores_buf[0];
      for (int j = 1; j <= pos; j++) if (scores_buf[j] > mx) mx = scores_buf[j];
      f32 sum = 0.0f;
      for (int j = 0; j <= pos; j++) {
        scores_buf[j] = mm_expf(scores_buf[j] - mx);
        sum += scores_buf[j];
      }
      for (int j = 0; j <= pos; j++) scores_buf[j] /= sum;
      f32 *oh = y_buf + h * head_dim;
      for (int d = 0; d < head_dim; d++) oh[d] = 0.0f;
      for (int j = 0; j <= pos; j++) {
        const f32 *vj = v_cache + ((l * MAX_SEQ + j) * MAX_KV_DIM) + kvh * head_dim;
        f32 w = scores_buf[j];
        for (int d = 0; d < head_dim; d++) oh[d] += w * vj[d];
      }
    }

    matvec(p_o[l], y_buf, o_buf, dim, dim);
    for (int i = 0; i < dim; i++) x_buf[i] += o_buf[i];
    rmsnorm(x_buf, p_fn[l], h_buf, dim);
    matvec(p_w1[l], h_buf, gate_buf, hidden, dim);
    matvec(p_w3[l], h_buf, up_buf, hidden, dim);
    for (int j = 0; j < hidden; j++) {
      f32 g = gate_buf[j];
      act_buf[j] = (g / (1.0f + mm_expf(-g))) * up_buf[j];
    }
    matvec(p_w2[l], act_buf, o_buf, dim, hidden);
    for (int i = 0; i < dim; i++) x_buf[i] += o_buf[i];
  }

  rmsnorm(x_buf, p_norm, h_buf, dim);
  if (p_lm) {
    matvec(p_lm, h_buf, logits_buf, cfg_vocab, dim);
  } else {
    for (int v = 0; v < cfg_vocab; v++) {
      const f32 *row = p_tok + v * dim;
      f32 s = 0.0f;
      for (int i = 0; i < dim; i++) s += row[i] * h_buf[i];
      logits_buf[v] = s;
    }
  }
}

static int sample_next(f32 temperature, f32 top_p, int top_k) {
  const int vocab = cfg_vocab;
  if (temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < vocab; i++) if (logits_buf[i] > logits_buf[best]) best = i;
    return best;
  }
  f32 inv_t = 1.0f / temperature;
  for (int i = 0; i < vocab; i++) logits_buf[i] *= inv_t;

  if (top_k > 0 && top_k < vocab) {
    for (int i = 0; i < vocab; i++) idx_buf[i] = i;
    for (int i = 0; i < top_k; i++) {
      int best = i;
      for (int j = i + 1; j < vocab; j++) {
        if (logits_buf[idx_buf[j]] > logits_buf[idx_buf[best]]) best = j;
      }
      int tmp = idx_buf[i];
      idx_buf[i] = idx_buf[best];
      idx_buf[best] = tmp;
    }
    f32 threshold = logits_buf[idx_buf[top_k - 1]];
    for (int i = 0; i < vocab; i++) {
      if (logits_buf[i] < threshold) logits_buf[i] = -3.402823e38f;
    }
  }

  if (top_p > 0.0f && top_p < 1.0f) {
    for (int i = 0; i < vocab; i++) idx_buf[i] = i;
    for (int i = 0; i < vocab; i++) {
      int best = i;
      for (int j = i + 1; j < vocab; j++) {
        if (logits_buf[idx_buf[j]] > logits_buf[idx_buf[best]]) best = j;
      }
      int tmp = idx_buf[i];
      idx_buf[i] = idx_buf[best];
      idx_buf[best] = tmp;
    }
    f32 mx = logits_buf[idx_buf[0]];
    f32 sum = 0.0f;
    for (int r = 0; r < vocab; r++) {
      f32 p = mm_expf(logits_buf[idx_buf[r]] - mx);
      probs_buf[r] = p;
      sum += p;
    }
    f32 cum = 0.0f;
    f32 kept_sum = 0.0f;
    for (int r = 0; r < vocab; r++) {
      f32 p = probs_buf[r] / sum;
      if (cum <= top_p) {
        probs_buf[r] = p;
        kept_sum += p;
      } else {
        probs_buf[r] = 0.0f;
      }
      cum += p;
    }
    if (kept_sum <= 0.0f) return idx_buf[0];
    f32 u = rng_f32() * kept_sum;
    f32 acc = 0.0f;
    for (int r = 0; r < vocab; r++) {
      acc += probs_buf[r];
      if (u < acc) return idx_buf[r];
    }
    return idx_buf[0];
  }

  f32 mx = logits_buf[0];
  for (int i = 1; i < vocab; i++) if (logits_buf[i] > mx) mx = logits_buf[i];
  f32 sum = 0.0f;
  for (int i = 0; i < vocab; i++) {
    probs_buf[i] = mm_expf(logits_buf[i] - mx);
    sum += probs_buf[i];
  }
  f32 u = rng_f32() * sum;
  f32 acc = 0.0f;
  for (int i = 0; i < vocab; i++) {
    acc += probs_buf[i];
    if (u < acc) return i;
  }
  return vocab - 1;
}

EXPORT u32 mm_model_ptr(void) { return (u32)(unsigned long)model_buf; }
EXPORT u32 mm_model_capacity(void) { return MODEL_CAP; }
EXPORT u32 mm_prompt_ptr(void) { return (u32)(unsigned long)prompt_buf; }
EXPORT u32 mm_prompt_capacity(void) { return PROMPT_CAP; }
EXPORT u32 mm_output_ptr(void) { return (u32)(unsigned long)output_buf; }
EXPORT u32 mm_output_capacity(void) { return OUTPUT_CAP; }
EXPORT u32 mm_error_ptr(void) { return (u32)(unsigned long)error_buf; }

EXPORT int mm_load(int nbytes, int vocab, int dim, int hidden, int layers, int heads,
                   int kv_heads, int max_seq, int tie) {
  loaded = 0;
  if (vocab < 1 || vocab > MAX_VOCAB || dim < 1 || dim > MAX_DIM ||
      hidden < 1 || hidden > MAX_HIDDEN || layers < 1 || layers > MAX_LAYERS ||
      heads < 1 || heads > MAX_HEADS || kv_heads < 1 || kv_heads > MAX_KV_HEADS ||
      max_seq < 2 || max_seq > MAX_SEQ || (tie != 0 && tie != 1)) {
    set_error("model dimensions unsupported");
    return -4;
  }
  if (dim % heads != 0 || heads % kv_heads != 0) {
    set_error("invalid head configuration");
    return -5;
  }
  int head_dim = dim / heads;
  if (head_dim % 2 != 0 || head_dim > MAX_HEAD_DIM) {
    set_error("invalid head dimension");
    return -6;
  }
  int kv_dim = kv_heads * head_dim;
  if (kv_dim > MAX_KV_DIM) {
    set_error("kv dimension too large");
    return -7;
  }
  u64 total = (u64)vocab * dim;
  u64 per_layer = (u64)dim + (u64)dim * dim + (u64)kv_dim * dim * 2ULL +
                  (u64)dim * dim + (u64)dim + (u64)hidden * dim * 3ULL;
  total += (u64)layers * per_layer + (u64)dim;
  if (!tie) total += (u64)vocab * dim;
  total += (u64)max_seq * (head_dim / 2) * 2ULL;
  u64 expected = total * 4ULL;
  if (nbytes < 0 || (u64)nbytes != expected) {
    set_error("model file size mismatch");
    return -8;
  }
  if ((u64)nbytes > MODEL_CAP) {
    set_error("model file too large");
    return -9;
  }

  cfg_vocab = vocab;
  cfg_dim = dim;
  cfg_hidden = hidden;
  cfg_layers = layers;
  cfg_heads = heads;
  cfg_kv_heads = kv_heads;
  cfg_max_seq = max_seq;
  cfg_tie = tie;
  cfg_head_dim = head_dim;
  cfg_kv_dim = kv_dim;

  const f32 *w = (const f32 *)model_buf;
  p_tok = w;
  w += (u64)vocab * dim;
  for (int l = 0; l < layers; l++) {
    p_an[l] = w; w += dim;
    p_q[l] = w; w += (u64)dim * dim;
    p_k[l] = w; w += (u64)kv_dim * dim;
    p_v[l] = w; w += (u64)kv_dim * dim;
    p_o[l] = w; w += (u64)dim * dim;
    p_fn[l] = w; w += dim;
    p_w1[l] = w; w += (u64)hidden * dim;
    p_w2[l] = w; w += (u64)dim * hidden;
    p_w3[l] = w; w += (u64)hidden * dim;
  }
  p_norm = w; w += dim;
  if (tie) {
    p_lm = 0;
  } else {
    p_lm = w; w += (u64)vocab * dim;
  }
  p_rope_cos = w; w += (u64)max_seq * (head_dim / 2);
  p_rope_sin = w;
  loaded = 1;
  return 0;
}

EXPORT int mm_generate(int prompt_len, int max_new_tokens, u32 seed, f32 temperature, f32 top_p, int top_k) {
  if (!loaded) {
    set_error("model not loaded");
    return -1;
  }
  if (prompt_len < 0 || prompt_len > PROMPT_CAP) {
    set_error("invalid prompt length");
    return -2;
  }
  if (max_new_tokens < 0) {
    set_error("invalid token count");
    return -3;
  }
  int n_tokens;
  if (prompt_len == 0) {
    output_buf[0] = 0;
    n_tokens = 1;
  } else {
    int start = prompt_len > cfg_max_seq ? prompt_len - cfg_max_seq : 0;
    n_tokens = prompt_len - start;
    for (int i = 0; i < n_tokens; i++) output_buf[i] = prompt_buf[start + i];
  }
  if (max_new_tokens > OUTPUT_CAP - n_tokens) max_new_tokens = OUTPUT_CAP - n_tokens;

  rng_state = (u64)seed * 0x9E3779B97F4A7C15ULL + 0xD1B54A32D192ED03ULL;
  int generated = 0;
  int prompt_keep = cfg_max_seq / 2;
  if (prompt_keep < 1) prompt_keep = 1;

  while (generated < max_new_tokens) {
    int ctx_start = 0;
    int ctx_len = n_tokens;
    if (n_tokens > prompt_keep) {
      ctx_start = n_tokens - prompt_keep;
      ctx_len = prompt_keep;
    }
    if (ctx_len >= cfg_max_seq) break;
    for (int i = 0; i < ctx_len; i++) forward_token(output_buf[ctx_start + i], i);
    int chunk = cfg_max_seq - ctx_len;
    if (chunk > max_new_tokens - generated) chunk = max_new_tokens - generated;
    for (int i = 0; i < chunk; i++) {
      int nxt = sample_next(temperature, top_p, top_k);
      output_buf[n_tokens++] = (u8)nxt;
      generated++;
      if (generated >= max_new_tokens || i == chunk - 1) break;
      forward_token(nxt, ctx_len + i);
    }
  }
  return n_tokens;
}

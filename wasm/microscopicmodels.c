typedef unsigned char u8;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef float f32;
typedef double f64;
typedef f32 v4f __attribute__((vector_size(16)));

static inline v4f vload(const f32 *p) {
  v4f v;
  __builtin_memcpy(&v, p, sizeof(v));
  return v;
}

static inline void vstore(f32 *p, v4f v) {
  __builtin_memcpy(p, &v, sizeof(v));
}

static inline f32 vhsum(v4f v) {
  return (v[0] + v[1]) + (v[2] + v[3]);
}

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

extern void mm_progress(int out_len);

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

static f32 x_buf[MAX_DIM] __attribute__((aligned(16)));
static f32 h_buf[MAX_DIM] __attribute__((aligned(16)));
static f32 q_buf[MAX_DIM] __attribute__((aligned(16)));
static f32 k_buf[MAX_KV_DIM] __attribute__((aligned(16)));
static f32 v_buf[MAX_KV_DIM] __attribute__((aligned(16)));
static f32 y_buf[MAX_DIM] __attribute__((aligned(16)));
static f32 o_buf[MAX_DIM] __attribute__((aligned(16)));
static f32 gate_buf[MAX_HIDDEN] __attribute__((aligned(16)));
static f32 up_buf[MAX_HIDDEN] __attribute__((aligned(16)));
static f32 act_buf[MAX_HIDDEN] __attribute__((aligned(16)));
static f32 logits_buf[MAX_VOCAB] __attribute__((aligned(16)));
static f32 probs_buf[MAX_VOCAB] __attribute__((aligned(16)));
static f32 scores_buf[MAX_SEQ] __attribute__((aligned(16)));
static int idx_buf[MAX_VOCAB];
static f32 k_cache[MAX_LAYERS * MAX_SEQ * MAX_KV_DIM] __attribute__((aligned(16)));
static f32 v_cache[MAX_LAYERS * MAX_SEQ * MAX_KV_DIM] __attribute__((aligned(16)));

#define MT_N 624
#define MT_M 397
#define MT_MATRIX_A 0x9908b0dfu
#define MT_UMASK 0x80000000u
#define MT_LMASK 0x7fffffffu
static u32 mt_state[MT_N];
static int mt_left;
static int mt_next;

static void set_error(const char *msg) {
  int i = 0;
  while (msg[i] && i < (int)sizeof(error_buf) - 1) {
    error_buf[i] = msg[i];
    i++;
  }
  error_buf[i] = 0;
}

static f64 mm_expd(f64 x) {
  if (x < -745.0) return 0.0;
  if (x > 709.0) return 1.7976931348623157e308;
  const f64 inv_ln2 = 1.4426950408889634074;
  const f64 ln2_hi = 0.693147180369123816490;
  const f64 ln2_lo = 1.90821492927058770002e-10;
  f64 z = x * inv_ln2;
  int n = (int)(z >= 0.0 ? z + 0.5 : z - 0.5);
  f64 r = (x - (f64)n * ln2_hi) - (f64)n * ln2_lo;
  f64 p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 + r * (0.041666666666666664 +
          r * (0.008333333333333333 + r * (0.001388888888888889 + r * (0.0001984126984126984 +
          r * 0.0000248015873015873)))))));
  union { u64 u; f64 f; } scale;
  scale.u = (u64)(n + 1023) << 52;
  return p * scale.f;
}

static f32 mm_expf(f32 x) {
  if (x < -87.0f) return 0.0f;
  if (x > 88.0f) x = 88.0f;
  const f32 inv_ln2 = 1.4426950408889634f;
  const f32 ln2_hi = 0.693145751953125f;
  const f32 ln2_lo = 1.428606765330187e-6f;
  f32 z = x * inv_ln2;
  int n = (int)(z >= 0.0f ? z + 0.5f : z - 0.5f);
  f32 r = (x - (f32)n * ln2_hi) - (f32)n * ln2_lo;
  f32 p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f +
          r * (0.008333334f + r * (0.0013888889f + r * 0.0001984127f))))));
  union { u32 u; f32 f; } scale;
  scale.u = (u32)(n + 127) << 23;
  return p * scale.f;
}

static f32 mm_logf(f32 x) {
  union { u32 u; f32 f; } v;
  v.f = x;
  int e = (int)((v.u >> 23) & 0xffu) - 127;
  v.u = (v.u & 0x007fffffu) | 0x3f800000u;
  f32 m = v.f;
  if (m > 1.41421356f) {
    m *= 0.5f;
    e += 1;
  }
  f32 y = (m - 1.0f) / (m + 1.0f);
  f32 y2 = y * y;
  f32 p = 0.07692308f;
  p = 0.09090909f + y2 * p;
  p = 0.11111111f + y2 * p;
  p = 0.14285714f + y2 * p;
  p = 0.2f + y2 * p;
  p = 0.33333334f + y2 * p;
  p = 1.0f + y2 * p;
  return 2.0f * y * p + (f32)e * 0.69314718056f;
}

static f64 mm_logd(f64 x) {
  union { u64 u; f64 f; } v;
  v.f = x;
  int e = (int)((v.u >> 52) & 0x7ffu) - 1023;
  v.u = (v.u & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
  f64 m = v.f;
  if (m > 1.4142135623730951) {
    m *= 0.5;
    e += 1;
  }
  f64 y = (m - 1.0) / (m + 1.0);
  f64 y2 = y * y;
  static const f64 inv_odd[16] = {
    1.0, 1.0 / 3.0, 1.0 / 5.0, 1.0 / 7.0, 1.0 / 9.0, 1.0 / 11.0, 1.0 / 13.0, 1.0 / 15.0,
    1.0 / 17.0, 1.0 / 19.0, 1.0 / 21.0, 1.0 / 23.0, 1.0 / 25.0, 1.0 / 27.0, 1.0 / 29.0, 1.0 / 31.0
  };
  f64 p = inv_odd[15];
  for (int i = 14; i >= 0; i--) p = inv_odd[i] + y2 * p;
  return 2.0 * y * p + (f64)e * 0.693147180559945309417232121458176568;
}

static u32 mt_twist(u32 u, u32 v) {
  u32 mix = (u & MT_UMASK) | (v & MT_LMASK);
  return (mix >> 1) ^ ((v & 1u) ? MT_MATRIX_A : 0u);
}

static void mt_next_state(void) {
  u32 *p = mt_state;
  mt_left = MT_N;
  mt_next = 0;
  for (int j = MT_N - MT_M + 1; --j; p++) {
    *p = p[MT_M] ^ mt_twist(p[0], p[1]);
  }
  for (int j = MT_M; --j; p++) {
    *p = p[MT_M - MT_N] ^ mt_twist(p[0], p[1]);
  }
  *p = p[MT_M - MT_N] ^ mt_twist(p[0], mt_state[0]);
}

static void mt_init(u64 seed) {
  mt_state[0] = (u32)(seed & 0xffffffffu);
  for (int j = 1; j < MT_N; j++) {
    mt_state[j] = 1812433253u * (mt_state[j - 1] ^ (mt_state[j - 1] >> 30)) + (u32)j;
  }
  mt_left = 1;
  mt_next = 0;
}

static u32 mt_random(void) {
  if (--mt_left == 0) mt_next_state();
  u32 y = mt_state[mt_next++];
  y ^= (y >> 11);
  y ^= (y << 7) & 0x9d2c5680u;
  y ^= (y << 15) & 0xefc60000u;
  y ^= (y >> 18);
  return y;
}

static f64 mt_uniform_double(void) {
  u32 hi = mt_random();
  u32 lo = mt_random();
  u64 val = ((u64)hi << 32) | (u64)lo;
  val &= (1ULL << 53) - 1ULL;
  return (f64)val * (1.0 / 9007199254740992.0);
}

static void matvec(const f32 *w, const f32 *x, f32 *out, int out_dim, int in_dim) {
  int vec_dim = in_dim & ~3;
  for (int o = 0; o < out_dim; o++) {
    const f32 *row = w + o * in_dim;
    v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int i = 0;
    for (; i < vec_dim; i += 4) acc += vload(row + i) * vload(x + i);
    f32 s = vhsum(acc);
    for (; i < in_dim; i++) s += row[i] * x[i];
    out[o] = s;
  }
}

static void rmsnorm(const f32 *x, const f32 *w, f32 *out, int dim) {
  int vec_dim = dim & ~3;
  v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
  int i = 0;
  for (; i < vec_dim; i += 4) {
    v4f v = vload(x + i);
    acc += v * v;
  }
  f32 ss = vhsum(acc);
  for (; i < dim; i++) ss += x[i] * x[i];
  f32 scale = 1.0f / __builtin_sqrtf(ss / (f32)dim + 1e-5f);
  i = 0;
  for (; i < vec_dim; i += 4) vstore(out + i, vload(x + i) * scale * vload(w + i));
  for (; i < dim; i++) out[i] = x[i] * scale * w[i];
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
        v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
        int d = 0;
        for (; d + 4 <= head_dim; d += 4) acc += vload(qh + d) * vload(kj + d);
        f32 s = vhsum(acc);
        for (; d < head_dim; d++) s += qh[d] * kj[d];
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
      int d0 = 0;
      for (; d0 + 4 <= head_dim; d0 += 4) {
        v4f acc = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j <= pos; j++) {
          const f32 *vj = v_cache + ((l * MAX_SEQ + j) * MAX_KV_DIM) + kvh * head_dim + d0;
          acc += scores_buf[j] * vload(vj);
        }
        vstore(oh + d0, acc);
      }
      for (; d0 < head_dim; d0++) {
        f32 s = 0.0f;
        for (int j = 0; j <= pos; j++) {
          const f32 *vj = v_cache + ((l * MAX_SEQ + j) * MAX_KV_DIM) + kvh * head_dim;
          s += scores_buf[j] * vj[d0];
        }
        oh[d0] = s;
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
  matvec(p_lm ? p_lm : p_tok, h_buf, logits_buf, cfg_vocab, dim);
}

static void softmax_inplace(f32 *a, int n) {
  f32 mx = a[0];
  for (int i = 1; i < n; i++) if (a[i] > mx) mx = a[i];
  f32 sum = 0.0f;
  for (int i = 0; i < n; i++) {
    a[i] = mm_expf(a[i] - mx);
    sum += a[i];
  }
  for (int i = 0; i < n; i++) a[i] /= sum;
}

static void sift_indices_desc(int root, int end) {
  while (2 * root + 1 < end) {
    int child = 2 * root + 1;
    if (child + 1 < end && logits_buf[idx_buf[child + 1]] > logits_buf[idx_buf[child]]) child++;
    if (logits_buf[idx_buf[child]] > logits_buf[idx_buf[root]]) {
      int tmp = idx_buf[root];
      idx_buf[root] = idx_buf[child];
      idx_buf[child] = tmp;
      root = child;
    } else {
      break;
    }
  }
}

static void sort_indices_desc(int n) {
  for (int i = 0; i < n; i++) idx_buf[i] = i;
  for (int start = n / 2 - 1; start >= 0; start--) sift_indices_desc(start, n);
  for (int end = n - 1; end > 0; end--) {
    int tmp = idx_buf[0];
    idx_buf[0] = idx_buf[end];
    idx_buf[end] = tmp;
    sift_indices_desc(0, end);
  }
}

static int sample_next(f32 temperature, f32 top_p, int top_k) {
  const int vocab = cfg_vocab;
  if (temperature <= 0.0f) {
    int best = 0;
    for (int i = 1; i < vocab; i++) if (logits_buf[i] > logits_buf[best]) best = i;
    return best;
  }
  for (int i = 0; i < vocab; i++) logits_buf[i] = logits_buf[i] / temperature;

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
    sort_indices_desc(vocab);
    f32 mx = logits_buf[idx_buf[0]];
    f32 sum = 0.0f;
    for (int r = 0; r < vocab; r++) {
      probs_buf[r] = mm_expf(logits_buf[idx_buf[r]] - mx);
      sum += probs_buf[r];
    }
    for (int r = 0; r < vocab; r++) probs_buf[r] /= sum;
    f32 cumulative = 0.0f;
    f32 kept_sum = 0.0f;
    for (int r = 0; r < vocab; r++) {
      f32 p = probs_buf[r];
      cumulative += p;
      if ((cumulative - p) > top_p) probs_buf[r] = 0.0f;
      kept_sum += probs_buf[r];
    }
    for (int r = 0; r < vocab; r++) logits_buf[idx_buf[r]] = probs_buf[r] / kept_sum;
  } else {
    softmax_inplace(logits_buf, vocab);
  }

  int best = 0;
  f32 best_ratio = -3.402823e38f;
  for (int i = 0; i < vocab; i++) {
    f64 u = mt_uniform_double();
    f32 uf = (f32)u;
    f32 q;
    if (u < 0.01) {
      q = uf * (1.0f + uf * (0.5f + uf * (0.33333334f + uf * (0.25f +
          uf * (0.2f + uf * 0.16666667f)))));
    } else {
      q = -mm_logf(1.0f - uf);
    }
    f32 ratio = logits_buf[i] / q;
    if (ratio > best_ratio) {
      best_ratio = ratio;
      best = i;
    }
  }
  return best;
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

static int is_ws_byte(u8 c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static int ends_sentence(const u8 *buf, int len) {
  int i = len - 1;
  while (i >= 0 && is_ws_byte(buf[i])) i--;
  if (i < 0) return 0;
  u8 c = buf[i];
  if (c == '.' || c == '!' || c == '?') return 1;
  if (c == '"' || c == '\'' || c == ')' || c == ']') {
    i--;
    while (i >= 0 && is_ws_byte(buf[i])) i--;
    if (i >= 0) {
      u8 p = buf[i];
      return p == '.' || p == '!' || p == '?';
    }
  }
  return 0;
}

static int contains_str(const u8 *buf, int start, int end, const char *pat, int pat_len) {
  for (int i = start; i + pat_len <= end; i++) {
    int ok = 1;
    for (int j = 0; j < pat_len; j++) {
      if (buf[i + j] != (u8)pat[j]) {
        ok = 0;
        break;
      }
    }
    if (ok) return 1;
  }
  return 0;
}

static int suffix_is(const u8 *buf, int len, const char *pat, int pat_len) {
  if (len < pat_len) return 0;
  for (int i = 0; i < pat_len; i++) {
    if (buf[len - pat_len + i] != (u8)pat[i]) return 0;
  }
  return 1;
}

static void trim_trailing_ws(u8 *buf, int *len, int floor_len) {
  while (*len > floor_len && is_ws_byte(buf[*len - 1])) (*len)--;
}

EXPORT int mm_generate(int prompt_len, int max_new_tokens, u32 seed, f32 temperature, f32 top_p, int top_k, int stop_mode) {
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

  mt_init((u64)seed);
  int generated = 0;
  int base_len = n_tokens;
  int prompt_keep = cfg_max_seq / 2;
  if (prompt_keep < 1) prompt_keep = 1;
  int last_good_para = 0;
  int space_run = 0;
  int stop_early = 0;

  while (generated < max_new_tokens && !stop_early) {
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
      space_run = (nxt == ' ') ? space_run + 1 : 0;
      if (generated == 1 || (generated % 8) == 0) mm_progress(n_tokens);

      if (stop_mode != 0) {
        int gen_len = n_tokens - base_len;
        int line_end = 0;
        int content_len = 0;
        if (stop_mode == 4) {
          line_end = n_tokens >= 2 && output_buf[n_tokens - 1] == '\n';
          content_len = n_tokens - 1;
        } else {
          line_end = n_tokens >= 4 && output_buf[n_tokens - 1] == '\n' && output_buf[n_tokens - 2] == '\n';
          content_len = n_tokens - 2;
        }
        if (stop_mode == 7) {
          if (output_buf[n_tokens - 1] == '\n') {
            last_good_para = n_tokens;
            stop_early = 1;
          }
        } else if (line_end) {
          int signoff_done = stop_mode == 6 && gen_len >= 120 &&
              contains_str(output_buf, base_len, n_tokens, "Signed-off-by", 13);
          int sentence_done = ends_sentence(output_buf, content_len);
          if (signoff_done) {
            last_good_para = n_tokens;
            stop_early = 1;
          } else if (sentence_done) {
            last_good_para = n_tokens;
            int min_gen = stop_mode == 1 ? 200 : (stop_mode == 2 ? 700 : (stop_mode == 6 ? 1200 : 300));
            if (gen_len >= min_gen) stop_early = 1;
          }
        }
        if (stop_mode == 2 && !stop_early && gen_len >= 200) {
          if (suffix_is(output_buf, n_tokens, "\n### Impact", 11) ||
              suffix_is(output_buf, n_tokens, "\n## Impact", 10) ||
              suffix_is(output_buf, n_tokens, "\n# Impact", 9)) {
            int cut = suffix_is(output_buf, n_tokens, "\n### Impact", 11) ? 11 :
                      (suffix_is(output_buf, n_tokens, "\n## Impact", 10) ? 10 : 9);
            n_tokens -= cut;
            trim_trailing_ws(output_buf, &n_tokens, base_len);
            stop_early = 1;
          }
        }
        if (!stop_early && space_run >= 300) {
          if (last_good_para > base_len) {
            n_tokens = last_good_para;
          } else {
            n_tokens -= space_run;
          }
          trim_trailing_ws(output_buf, &n_tokens, base_len);
          stop_early = 1;
        }
      }

      if (stop_early || generated >= max_new_tokens || i == chunk - 1) break;
      forward_token(nxt, ctx_len + i);
    }
  }

  if (stop_mode != 0) {
    if (!stop_early && last_good_para > base_len) {
      n_tokens = last_good_para;
    }
    trim_trailing_ws(output_buf, &n_tokens, base_len);
  }
  return n_tokens;
}

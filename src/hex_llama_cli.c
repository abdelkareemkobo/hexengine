/*
 * hex_llama_cli.c — Standalone ZERO-PyTorch, ZERO-Python, ZERO-llama.cpp GGUF Runner
 * powered by libhexengine.so on Snapdragon X2 Elite:
 *   - Prompt Prefill (M >= 16): Hexagon v81 HMX Q4_0/Q8_0 -> F16 (op 15 / op 14) + VTCM FlashAttention (op 17)
 *   - Token Decode   (M == 1):  Oryon Prime NEON i8mm/sdot 4-row-interleaved Q4_0 / Q8_0 GEMV + GQA KV-Cache
 * Architectures: llama, qwen2, olmoe, qwen2moe, qwen3moe and Mixtral (including the llama GGUF alias).
 * Extras: --tokenize-only (BPE parity tool), --eval-ppl FILE (llama-perplexity-compatible), --plan (tuning plan).
 */

#define _GNU_SOURCE
#include <arm_fp16.h>
#include <arm_neon.h>
#include <alloca.h>
#include <ctype.h>
#include <fcntl.h>
#include <libgen.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "hexengine.h"
#include "hexrt.h"
#include "hex_quants.h"
#include "hex_unicode_tables.h"

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ==================== MINIMAL GGUF V3 PARSER ==================== */

typedef struct {
    char name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;
    const uint8_t *data;
} gguf_tensor_t;

typedef struct {
    uint8_t *base;
    size_t file_size;
    char arch[32];            /* "llama" | "qwen2" */
    char tokenizer_model[32];
    char pre[32];             /* tokenizer.ggml.pre */
    uint32_t n_layers, dim, ff, n_heads, n_kv_heads, head_dim, vocab_size;
    uint32_t n_experts, n_experts_used, expert_ff, shared_ff;
    float rope_freq_base, rms_eps, expert_scale;
    int bos_id, eos_id, add_bos, add_space_prefix;
    float *scores;
    uint64_t n_scores;
    int eagle_layers[3];      /* eagle3.target_layers */
    char **vocab;
    uint32_t n_vocab_tokens;
    int32_t *token_type;      /* may be NULL */
    char **merges;
    uint64_t n_merges;
    gguf_tensor_t *tensors;
    uint64_t n_tensors;
} gguf_model_t;

static uint64_t rd_u64(const uint8_t **p) { uint64_t v; memcpy(&v, *p, 8); *p += 8; return v; }
static uint32_t rd_u32(const uint8_t **p) { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }

static char *rd_str(const uint8_t **p) {
    uint64_t n = rd_u64(p);
    char *s = (char *)malloc(n + 1);
    memcpy(s, *p, n);
    s[n] = '\0';
    *p += n;
    return s;
}

/* Read any scalar GGUF value as double (u8,i8,u16,i16,u32,i32,f32,bool,u64,i64,f64). */
static double rd_num(const uint8_t **p, uint32_t t) {
    switch (t) {
    case 0: { uint8_t v;  memcpy(&v, *p, 1); *p += 1; return v; }
    case 1: { int8_t v;   memcpy(&v, *p, 1); *p += 1; return v; }
    case 2: { uint16_t v; memcpy(&v, *p, 2); *p += 2; return v; }
    case 3: { int16_t v;  memcpy(&v, *p, 2); *p += 2; return v; }
    case 4: { uint32_t v; memcpy(&v, *p, 4); *p += 4; return v; }
    case 5: { int32_t v;  memcpy(&v, *p, 4); *p += 4; return v; }
    case 6: { float v;    memcpy(&v, *p, 4); *p += 4; return v; }
    case 7: { uint8_t v;  memcpy(&v, *p, 1); *p += 1; return v; }
    case 10: { uint64_t v; memcpy(&v, *p, 8); *p += 8; return (double)v; }
    case 11: { int64_t v;  memcpy(&v, *p, 8); *p += 8; return (double)v; }
    case 12: { double v;   memcpy(&v, *p, 8); *p += 8; return v; }
    default: return 0;
    }
}

static void skip_val(const uint8_t **p, uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: *p += 1; break;
    case 2: case 3:         *p += 2; break;
    case 4: case 5: case 6: *p += 4; break;
    case 10: case 11: case 12: *p += 8; break;
    case 8: { uint64_t n = rd_u64(p); *p += n; break; }
    case 9: {
        uint32_t et = rd_u32(p);
        uint64_t ln = rd_u64(p);
        for (uint64_t i = 0; i < ln; ++i) skip_val(p, et);
        break;
    }
    default: break;
    }
}

static const char *const model_arches[] = {
    "llama", "qwen2", "qwen3", "olmoe", "qwen3moe", "qwen2moe", "mixtral", "eagle3",
};

static int qwen_chat(const char *arch) {
    return !strcmp(arch, "qwen2") || !strcmp(arch, "qwen3") || !strcmp(arch, "qwen2moe") || !strcmp(arch, "qwen3moe");
}

static int gguf_load(const char *path, gguf_model_t *m) {
    memset(m, 0, sizeof(*m));
    m->rope_freq_base = 10000.0f;
    m->rms_eps = 1e-5f;
    m->expert_scale = 1.0f;
    m->bos_id = -1;
    m->eos_id = -1;
    m->add_bos = -1; /* unset */
    uint32_t head_dim_key = 0, alignment = 32;
    m->add_space_prefix = 1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    fstat(fd, &st);
    m->file_size = (size_t)st.st_size;
    m->base = (uint8_t *)mmap(NULL, m->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->base == MAP_FAILED) return -1;

    const uint8_t *p = m->base;
    if (memcmp(p, "GGUF", 4) != 0) return -1;
    p += 4;
    (void)rd_u32(&p); /* version */
    m->n_tensors = rd_u64(&p);
    uint64_t n_kv = rd_u64(&p);

    for (uint64_t i = 0; i < n_kv; ++i) {
        char *key = rd_str(&p);
        uint32_t vt = rd_u32(&p);
        const char *sfx = NULL;
        const char *dot = strchr(key, '.');
        if (dot) {
            const size_t prefix = (size_t)(dot - key);
            for (size_t a = 0; a < sizeof(model_arches) / sizeof(model_arches[0]); ++a)
                if (strlen(model_arches[a]) == prefix && !strncmp(key, model_arches[a], prefix))
                    sfx = dot + 1;
        }

        if (strcmp(key, "general.architecture") == 0 && vt == 8) {
            char *v = rd_str(&p);
            strncpy(m->arch, v, sizeof(m->arch) - 1);
            free(v);
        } else if (strcmp(key, "general.alignment") == 0 && vt == 4) {
            alignment = rd_u32(&p);
        } else if (strcmp(key, "tokenizer.ggml.model") == 0 && vt == 8) {
            char *v = rd_str(&p);
            strncpy(m->tokenizer_model, v, sizeof(m->tokenizer_model) - 1);
            free(v);
        } else if (strcmp(key, "tokenizer.ggml.add_space_prefix") == 0) {
            m->add_space_prefix = (int)rd_num(&p, vt);
        } else if (strcmp(key, "tokenizer.ggml.pre") == 0 && vt == 8) {
            char *v = rd_str(&p);
            strncpy(m->pre, v, sizeof(m->pre) - 1);
            free(v);
        } else if (strcmp(key, "eagle3.target_layers") == 0 && vt == 9) {
            uint32_t et = rd_u32(&p);
            uint64_t ln = rd_u64(&p);
            for (uint64_t j = 0; j < ln; ++j) { int v = (int)rd_num(&p, et); if (j < 3) m->eagle_layers[j] = v; }
        } else if (sfx && vt == 9) {
            /* Other architecture arrays are optional for this uniform-layer graph. */
            skip_val(&p, vt);
        } else if (sfx && strcmp(sfx, "block_count") == 0) m->n_layers = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "embedding_length") == 0) m->dim = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "feed_forward_length") == 0) m->ff = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "expert_count") == 0) m->n_experts = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "expert_used_count") == 0) m->n_experts_used = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "expert_feed_forward_length") == 0) m->expert_ff = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "expert_shared_feed_forward_length") == 0) m->shared_ff = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "expert_weights_scale") == 0) m->expert_scale = (float)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "attention.head_count") == 0) m->n_heads = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "attention.head_count_kv") == 0) m->n_kv_heads = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "attention.key_length") == 0) head_dim_key = (uint32_t)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "rope.freq_base") == 0) m->rope_freq_base = (float)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "attention.layer_norm_rms_epsilon") == 0) m->rms_eps = (float)rd_num(&p, vt);
        else if (sfx && strcmp(sfx, "vocab_size") == 0) m->vocab_size = (uint32_t)rd_num(&p, vt);
        else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) m->bos_id = (int)rd_num(&p, vt);
        else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) m->eos_id = (int)rd_num(&p, vt);
        else if (strcmp(key, "tokenizer.ggml.add_bos_token") == 0) m->add_bos = (int)rd_num(&p, vt);
        else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == 9) {
            (void)rd_u32(&p);
            uint64_t ln = rd_u64(&p);
            m->n_vocab_tokens = (uint32_t)ln;
            m->vocab = (char **)malloc(ln * sizeof(char *));
            for (uint64_t j = 0; j < ln; ++j) m->vocab[j] = rd_str(&p);
        } else if (strcmp(key, "tokenizer.ggml.token_type") == 0 && vt == 9) {
            uint32_t et = rd_u32(&p);
            uint64_t ln = rd_u64(&p);
            m->token_type = (int32_t *)calloc(ln, sizeof(int32_t));
            for (uint64_t j = 0; j < ln; ++j) m->token_type[j] = (int32_t)rd_num(&p, et);
        } else if (strcmp(key, "tokenizer.ggml.scores") == 0 && vt == 9) {
            uint32_t et = rd_u32(&p);
            m->n_scores = rd_u64(&p);
            m->scores = malloc(m->n_scores * sizeof(float));
            if (!m->scores) return -1;
            for (uint64_t j = 0; j < m->n_scores; ++j) m->scores[j] = (float)rd_num(&p, et);
        } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && vt == 9) {
            (void)rd_u32(&p);
            uint64_t ln = rd_u64(&p);
            m->n_merges = ln;
            m->merges = (char **)malloc(ln * sizeof(char *));
            for (uint64_t j = 0; j < ln; ++j) m->merges[j] = rd_str(&p);
        } else {
            skip_val(&p, vt);
        }
        free(key);
    }
    if (m->n_heads) m->head_dim = head_dim_key ? head_dim_key : m->dim / m->n_heads;
    if (!m->expert_ff) m->expert_ff = m->ff;
    if (!m->expert_scale) m->expert_scale = 1.0f;
    if (m->add_bos < 0) m->add_bos = !qwen_chat(m->arch) && strcmp(m->arch, "olmoe");
    if (strcmp(m->tokenizer_model, "llama") == 0 && m->n_experts) {
        if (m->bos_id < 0) m->bos_id = 1;
        if (m->eos_id < 0) m->eos_id = 2;
    } else if (strcmp(m->arch, "llama") == 0) {
        if (m->bos_id < 0) m->bos_id = 128000;
        if (m->eos_id < 0) m->eos_id = 128009;
        if (m->rope_freq_base == 10000.0f) m->rope_freq_base = 500000.0f;
    }

    m->tensors = (gguf_tensor_t *)calloc(m->n_tensors, sizeof(gguf_tensor_t));
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        char *nm = rd_str(&p);
        strncpy(m->tensors[i].name, nm, 127);
        free(nm);
        m->tensors[i].n_dims = rd_u32(&p);
        if (m->tensors[i].n_dims > 4) return -1;
        for (uint32_t d = 0; d < m->tensors[i].n_dims; ++d) m->tensors[i].dims[d] = rd_u64(&p);
        m->tensors[i].type = rd_u32(&p);
        m->tensors[i].offset = rd_u64(&p);
    }

    if (!alignment || (alignment & (alignment - 1))) return -1;
    const size_t data_off = ((size_t)(p - m->base) + alignment - 1) & ~((size_t)alignment - 1);
    if (data_off > m->file_size) return -1;
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        if (m->tensors[i].offset > m->file_size - data_off) return -1;
        m->tensors[i].data = m->base + data_off + m->tensors[i].offset;
    }
    return 0;
}

static const gguf_tensor_t *gguf_find(const gguf_model_t *m, const char *name) {
    for (uint64_t i = 0; i < m->n_tensors; ++i) {
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    }
    return NULL;
}

static const gguf_tensor_t *gguf_findf(const gguf_model_t *m, const char *fmt, uint32_t l) {
    char name[128];
    snprintf(name, sizeof(name), fmt, l);
    return gguf_find(m, name);
}

/* ==================== GPT-2/Llama-3/Qwen2 BYTE-LEVEL BPE TOKENIZER ==================== */

typedef struct { char *key; int val; } ht_ent_t;
typedef struct { ht_ent_t *e; size_t cap; } ht_t;

static uint64_t fnv(const char *k, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= (unsigned char)k[i]; h *= 1099511628211ULL; }
    return h;
}
static void ht_init(ht_t *h, size_t n) {
    h->cap = 1; while (h->cap < n * 2) h->cap <<= 1;
    h->e = (ht_ent_t *)calloc(h->cap, sizeof(ht_ent_t));
}
static void ht_put(ht_t *h, char *key, int val) {
    size_t i = fnv(key, strlen(key)) & (h->cap - 1);
    while (h->e[i].key) { if (strcmp(h->e[i].key, key) == 0) return; i = (i + 1) & (h->cap - 1); }
    h->e[i].key = key; h->e[i].val = val;
}
static int ht_get(const ht_t *h, const char *key, size_t n) {
    size_t i = fnv(key, n) & (h->cap - 1);
    while (h->e[i].key) {
        if (strlen(h->e[i].key) == n && memcmp(h->e[i].key, key, n) == 0) return h->e[i].val;
        i = (i + 1) & (h->cap - 1);
    }
    return -1;
}

typedef struct { const char *text; size_t len; int id; } special_t;

typedef struct {
    ht_t vocab_ht, merge_ht;
    char byte_str[256][4];  /* byte -> GPT-2 unicode (UTF-8) */
    int  byte_len[256];
    int  cp_to_byte[512];   /* code point (< 512) -> byte, or -1 */
    int  olmo, spm, add_space_prefix;
    const float *scores;
    int byte_ids[256];
    int  digit_max;         /* llama-bpe: \p{N}{1,3}; qwen2: \p{N} */
    special_t *spec; size_t n_spec; /* control/user-defined tokens, longest first */
    unsigned char spec_first[256];
} tokenizer_t;

static void utf8_put(unsigned cp, char *out, int *len) {
    if (cp < 0x80) { out[0] = (char)cp; *len = 1; }
    else { out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F)); *len = 2; }
}

static int spec_cmp(const void *a, const void *b) {
    const special_t *x = (const special_t *)a, *y = (const special_t *)b;
    if (x->len != y->len) return x->len < y->len ? 1 : -1;
    return x->id - y->id;
}

static void tok_init(tokenizer_t *tk, const gguf_model_t *gm) {
    int n = 0;
    memset(tk, 0, sizeof(*tk));
    for (int i = 0; i < 512; ++i) tk->cp_to_byte[i] = -1;
    for (int b = 0; b < 256; ++b) {
        const int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const unsigned cp = printable ? (unsigned)b : 256U + (unsigned)n++;
        utf8_put(cp, tk->byte_str[b], &tk->byte_len[b]);
        tk->byte_str[b][tk->byte_len[b]] = 0;
        tk->cp_to_byte[cp] = b;
    }
    tk->olmo = !strcmp(gm->pre, "olmo");
    tk->digit_max = (qwen_chat(gm->arch) && strcmp(gm->pre, "llama-bpe")) ? 1 : 3;
    ht_init(&tk->vocab_ht, gm->n_vocab_tokens);
    for (uint32_t i = 0; i < gm->n_vocab_tokens; ++i) ht_put(&tk->vocab_ht, gm->vocab[i], (int)i);
    tk->spm = !strcmp(gm->tokenizer_model, "llama");
    tk->scores = gm->scores;
    tk->add_space_prefix = gm->add_space_prefix;
    if (tk->spm) {
        for (int b = 0; b < 256; ++b) {
            char token[7];
            snprintf(token, sizeof(token), "<0x%02X>", b);
            int id = ht_get(&tk->vocab_ht, token, 6);
            if (id < 0) {
                token[0] = (char)b;
                id = ht_get(&tk->vocab_ht, token, 1);
            }
            tk->byte_ids[b] = id < 0 ? 0 : id;
        }
    }
    ht_init(&tk->merge_ht, gm->n_merges ? gm->n_merges : 1);
    for (uint64_t i = 0; i < gm->n_merges; ++i) ht_put(&tk->merge_ht, gm->merges[i], (int)i);

    /* special tokens: GGUF token_type CONTROL(3) / USER_DEFINED(4); fallback "<|...|>" shaped */
    tk->spec = (special_t *)calloc(gm->n_vocab_tokens ? gm->n_vocab_tokens : 1, sizeof(special_t));
    for (uint32_t i = 0; i < gm->n_vocab_tokens; ++i) {
        const size_t l = strlen(gm->vocab[i]);
        const int is_sp = gm->token_type ? (gm->token_type[i] == 3 || gm->token_type[i] == 4)
                                         : (l > 4 && gm->vocab[i][0] == '<' && gm->vocab[i][1] == '|');
        if (is_sp && l > 0) {
            tk->spec[tk->n_spec++] = (special_t){ gm->vocab[i], l, (int)i };
            tk->spec_first[(unsigned char)gm->vocab[i][0]] = 1;
        }
    }
    qsort(tk->spec, tk->n_spec, sizeof(special_t), spec_cmp);
}

/* ---- Unicode classes: \p{L}, \p{N}, \s (tables generated from unicodedata) ---- */
static int in_ranges(const uint32_t (*r)[2], size_t n, uint32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (c < r[mid][0]) hi = mid;
        else if (c > r[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}
static int cp_L(uint32_t c) {
    if (c < 128) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    return in_ranges(UNI_L, UNI_L_N, c);
}
static int cp_N(uint32_t c) {
    if (c < 128) return c >= '0' && c <= '9';
    return in_ranges(UNI_N, UNI_N_N, c);
}
static int cp_S(uint32_t c) {
    if (c < 128) return c == ' ' || (c >= 9 && c <= 13);
    return in_ranges(UNI_S, UNI_S_N, c);
}
static int cp_NL(uint32_t c) { return c == '\r' || c == '\n'; }
static uint32_t cp_lower_ascii(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

/* Decode UTF-8 -> code points (+ byte offsets). Invalid bytes become private code points (non L/N/S). */
static size_t utf8_decode(const unsigned char *s, size_t n, uint32_t *cp, size_t *off) {
    size_t i = 0, k = 0;
    while (i < n) {
        const unsigned char c = s[i];
        uint32_t v = 0x110000u + c; size_t l = 1;
        if (c < 0x80) { v = c; }
        else if (c >= 0xC2 && c < 0xE0 && i + 1 < n && (s[i + 1] & 0xC0) == 0x80) { v = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3Fu); l = 2; }
        else if (c >= 0xE0 && c < 0xF0 && i + 2 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80) {
            v = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3Fu); l = 3;
        } else if (c >= 0xF0 && c < 0xF5 && i + 3 < n && (s[i + 1] & 0xC0) == 0x80 && (s[i + 2] & 0xC0) == 0x80 && (s[i + 3] & 0xC0) == 0x80) {
            v = ((c & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) | ((s[i + 2] & 0x3Fu) << 6) | (s[i + 3] & 0x3Fu); l = 4;
        }
        cp[k] = v; off[k] = i; k++; i += l;
    }
    off[k] = n;
    return k;
}

/* Pre-tokenizer regex (Llama-3 / Qwen2), alternatives tried in order at position i; returns #code points:
 *  (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3} (qwen2: \p{N})
 *  | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+ */
static size_t pretok_next(const uint32_t *c, size_t n, size_t i, int digit_max, int olmo) {
    size_t j;
    if (c[i] == '\'' && i + 1 < n) {
        const uint32_t c1 = olmo ? c[i + 1] : cp_lower_ascii(c[i + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (i + 2 < n) {
            const uint32_t c2 = olmo ? c[i + 2] : cp_lower_ascii(c[i + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
    }
    if (olmo) {
        j = i + (c[i] == ' ');
        if (j < n && cp_L(c[j])) {
            while (j < n && cp_L(c[j])) ++j;
        } else if (j < n && cp_N(c[j])) {
            while (j < n && cp_N(c[j])) ++j;
        } else if (j < n && !cp_S(c[j])) {
            while (j < n && !cp_S(c[j]) && !cp_L(c[j]) && !cp_N(c[j])) ++j;
        } else {
            j = i;
            while (j < n && cp_S(c[j])) ++j;
            if (j < n && j - i > 1) --j;
        }
        return j > i ? j - i : 1;
    }
    j = i;
    if (!cp_L(c[j]) && !cp_N(c[j]) && !cp_NL(c[j])) j++;
    if (j < n && cp_L(c[j])) { while (j < n && cp_L(c[j])) j++; return j - i; }
    if (cp_N(c[i])) { j = i; while (j < n && (int)(j - i) < digit_max && cp_N(c[j])) j++; return j - i; }
    j = i;
    if (c[j] == ' ') j++;
    if (j < n && !cp_S(c[j]) && !cp_L(c[j]) && !cp_N(c[j])) {
        while (j < n && !cp_S(c[j]) && !cp_L(c[j]) && !cp_N(c[j])) j++;
        while (j < n && cp_NL(c[j])) j++;
        return j - i;
    }
    if (cp_S(c[i])) {
        size_t e = i; while (e < n && cp_S(c[e])) e++;
        size_t last_nl = 0; int has_nl = 0;
        for (size_t q = i; q < e; ++q) if (cp_NL(c[q])) { last_nl = q; has_nl = 1; }
        if (has_nl) return last_nl + 1 - i;
        if (e == n) return e - i;
        if (e - i > 1) return e - i - 1;
        return e - i;
    }
    return 1;
}

/* Output buffer with capacity tracking: returns -1 on overflow. */
typedef struct { int *ids; int n, cap; } outbuf_t;
static int out_push(outbuf_t *o, int id) {
    if (o->n >= o->cap) return -1;
    o->ids[o->n++] = id;
    return 0;
}

static int bpe_word(const tokenizer_t *tk, const unsigned char *w, size_t wn, outbuf_t *out) {
    char *buf = (char *)malloc(wn * 2 + 1);
    size_t *st = (size_t *)malloc(wn * sizeof(size_t));
    size_t *ln = (size_t *)malloc(wn * sizeof(size_t));
    size_t bl = 0; size_t ns = 0;
    int rc = 0;
    for (size_t i = 0; i < wn; ++i) {
        st[ns] = bl; ln[ns] = (size_t)tk->byte_len[w[i]]; ns++;
        memcpy(buf + bl, tk->byte_str[w[i]], (size_t)tk->byte_len[w[i]]); bl += (size_t)tk->byte_len[w[i]];
    }
    for (;;) {
        long best = -1; int best_rank = 0x7fffffff;
        for (size_t i = 0; i + 1 < ns; ++i) {
            char pair[600];
            if (ln[i] + 1 + ln[i + 1] > sizeof(pair)) continue; /* no merge can be this long */
            memcpy(pair, buf + st[i], ln[i]); pair[ln[i]] = ' ';
            memcpy(pair + ln[i] + 1, buf + st[i + 1], ln[i + 1]);
            const int r = ht_get(&tk->merge_ht, pair, ln[i] + 1 + ln[i + 1]);
            if (r >= 0 && r < best_rank) { best_rank = r; best = (long)i; }
        }
        if (best < 0) break;
        ln[best] += ln[best + 1];
        for (size_t i = (size_t)best + 1; i + 1 < ns; ++i) { st[i] = st[i + 1]; ln[i] = ln[i + 1]; }
        ns--;
    }
    for (size_t i = 0; i < ns && rc == 0; ++i) {
        int id = ht_get(&tk->vocab_ht, buf + st[i], ln[i]);
        if (id >= 0) { rc = out_push(out, id); continue; }
        for (size_t q = 0; q < ln[i] && rc == 0;) { /* fallback: single mapped bytes */
            size_t cl = ((unsigned char)buf[st[i] + q] >= 0xC0) ? 2 : 1;
            int sid = ht_get(&tk->vocab_ht, buf + st[i] + q, cl);
            if (sid >= 0) rc = out_push(out, sid);
            q += cl;
        }
    }
    free(buf); free(st); free(ln);
    return rc;
}

/* SentencePiece BPE, used by Mixtral GGUFs with tokenizer.ggml.model=llama. */
static int spm_encode(const tokenizer_t *tk, const unsigned char *text, size_t n, int prefix, outbuf_t *out) {
    static const unsigned char space[] = {0xe2, 0x96, 0x81};
    unsigned char *buf = malloc(3 * (n + 1));
    size_t *symbols = malloc(2 * (n + 1) * sizeof(size_t));
    if (!buf || !symbols) { free(buf); free(symbols); return -1; }
    size_t bytes = 0;
    if (prefix) {
        memcpy(buf, space, sizeof(space));
        bytes = sizeof(space);
    }
    for (size_t i = 0; i < n; ++i) {
        if (text[i] == ' ') {
            memcpy(buf + bytes, space, sizeof(space));
            bytes += sizeof(space);
        } else {
            buf[bytes++] = text[i];
        }
    }
    size_t *length = symbols + n + 1;
    size_t count = 0;
    for (size_t i = 0; i < bytes; ++count) {
        size_t end = i + 1;
        while (end < bytes && (buf[end] & 0xc0) == 0x80) ++end;
        symbols[count] = i;
        length[count] = end - i;
        i = end;
    }
    for (;;) {
        size_t best = count;
        float score = -INFINITY;
        for (size_t i = 0; i + 1 < count; ++i) {
            const int id = ht_get(&tk->vocab_ht, (const char *)buf + symbols[i], length[i] + length[i + 1]);
            if (id >= 0 && tk->scores[id] > score) {
                best = i;
                score = tk->scores[id];
            }
        }
        if (best == count) break;
        length[best] += length[best + 1];
        --count;
        memmove(symbols + best + 1, symbols + best + 2, (count - best - 1) * sizeof(size_t));
        memmove(length + best + 1, length + best + 2, (count - best - 1) * sizeof(size_t));
    }
    int rc = 0;
    for (size_t i = 0; i < count && !rc; ++i) {
        const unsigned char *word = buf + symbols[i];
        const int id = ht_get(&tk->vocab_ht, (const char *)word, length[i]);
        if (id >= 0) rc = out_push(out, id);
        else for (size_t j = 0; j < length[i] && !rc; ++j)
            rc = out_push(out, tk->byte_ids[word[j]]);
    }
    free(symbols);
    free(buf);
    return rc;
}

static int special_at(const tokenizer_t *tk, const unsigned char *s, size_t len, size_t i, int *id, size_t *sl) {
    if (!tk->spec_first[s[i]]) return 0;
    for (size_t k = 0; k < tk->n_spec; ++k) {
        const special_t *sp = &tk->spec[k];
        if (sp->len <= len - i && memcmp(s + i, sp->text, sp->len) == 0) { *id = sp->id; *sl = sp->len; return 1; }
    }
    return 0;
}

/* Encode text (honouring literal special tokens such as <|eot_id|> / <|im_start|>) -> ids; -1 on overflow. */
static int tok_encode(const tokenizer_t *tk, const char *text, int *ids, int cap) {
    outbuf_t o = { ids, 0, cap };
    const unsigned char *s = (const unsigned char *)text;
    const size_t len = strlen(text);
    size_t i = 0;
    while (i < len) {
        int sid; size_t sl;
        if (special_at(tk, s, len, i, &sid, &sl)) { if (out_push(&o, sid)) return -1; i += sl; continue; }
        size_t seg_end = i + 1;
        while (seg_end < len) { int d; size_t l2; if (special_at(tk, s, len, seg_end, &d, &l2)) break; seg_end++; }
        const size_t seg_n = seg_end - i;
        if (tk->spm) {
            if (spm_encode(tk, s + i, seg_n, tk->add_space_prefix, &o)) return -1;
            i = seg_end;
            continue;
        }
        uint32_t *cp = (uint32_t *)malloc((seg_n + 1) * sizeof(uint32_t));
        size_t *off = (size_t *)malloc((seg_n + 2) * sizeof(size_t));
        const size_t ncp = utf8_decode(s + i, seg_n, cp, off);
        size_t p = 0;
        int rc = 0;
        while (p < ncp && rc == 0) {
            size_t l = pretok_next(cp, ncp, p, tk->digit_max, tk->olmo);
            if (l == 0) l = 1;
            rc = bpe_word(tk, s + i + off[p], off[p + l] - off[p], &o);
            p += l;
        }
        free(cp); free(off);
        if (rc) return -1;
        i = seg_end;
    }
    return o.n;
}

/* Token -> raw bytes (undo GPT-2 byte-level unicode mapping). Returns the byte count written to out (cap-limited). */
static size_t tok_bytes(const tokenizer_t *tk, const char *tok, unsigned char *out, size_t cap) {
    if (tk->spm) {
        if (cap && strlen(tok) == 6 && !strncmp(tok, "<0x", 3) && tok[5] == '>' &&
            isxdigit((unsigned char)tok[3]) && isxdigit((unsigned char)tok[4])) {
            out[0] = (unsigned char)strtoul(tok + 3, NULL, 16);
            return 1;
        }
        size_t n = 0;
        while (*tok && n < cap) {
            if (!strncmp(tok, "▁", 3)) { out[n++] = ' '; tok += 3; }
            else out[n++] = (unsigned char)*tok++;
        }
        return n;
    }
    size_t n = 0;
    for (size_t i = 0; tok[i];) {
        unsigned char c = (unsigned char)tok[i];
        unsigned cp = c; size_t l = 1;
        if (c >= 0xC0 && tok[i + 1]) { cp = ((c & 0x1Fu) << 6) | ((unsigned char)tok[i + 1] & 0x3Fu); l = 2; }
        if (cp < 512 && tk->cp_to_byte[cp] >= 0) { if (n < cap) out[n++] = (unsigned char)tk->cp_to_byte[cp]; }
        else for (size_t q = 0; q < l; ++q) if (n < cap) out[n++] = (unsigned char)tok[i + q];
        i += l;
    }
    return n;
}

static void tok_print(const tokenizer_t *tk, const char *tok) {
    unsigned char b[1024];
    const size_t n = tok_bytes(tk, tok, b, sizeof(b));
    fwrite(b, 1, n, stdout);
    fflush(stdout);
}

/* Prompt -> ids. chat: wrap in the arch's template (llama-3 header format / Qwen ChatML); the template
 * itself carries <|begin_of_text|> (llama); otherwise BOS is prepended iff the model asks for it. */
static int build_prompt_ids(const tokenizer_t *tk, const gguf_model_t *gm, const char *prompt, int chat,
                            int *ids, int cap) {
    int n = 0;
    if (chat) {
        const size_t sz = strlen(prompt) + 512;
        char *text = (char *)malloc(sz);
        if (!strcmp(gm->arch, "olmoe"))
            snprintf(text, sz, "%s<|user|>\n%s\n<|assistant|>\n",
                     gm->bos_id >= 0 && (uint32_t)gm->bos_id < gm->n_vocab_tokens ? gm->vocab[gm->bos_id] : "", prompt);
        else if (tk->spm && gm->n_experts)
            snprintf(text, sz, "%s[INST] %s [/INST]",
                     gm->bos_id >= 0 && (uint32_t)gm->bos_id < gm->n_vocab_tokens ? gm->vocab[gm->bos_id] : "", prompt);
        else if (qwen_chat(gm->arch))
            snprintf(text, sz, "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n"
                               "<|im_start|>assistant\n", prompt);
        else
            snprintf(text, sz, "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|>"
                               "<|start_header_id|>assistant<|end_header_id|>\n\n", prompt);
        n = tok_encode(tk, text, ids, cap);
        free(text);
    } else {
        if (gm->add_bos && gm->bos_id >= 0) ids[n++] = gm->bos_id;
        const int r = tok_encode(tk, prompt, ids + n, cap - n);
        n = r < 0 ? -1 : n + r;
    }
    return n;
}

/* ==================== TUNING PLAN (hexplan.json) AUTO-LOAD ==================== */

typedef struct {
    int loaded;
    char path[640];
    char model[640];
    char mode[32];
    int threads;       /* 0 = absent */
    int i8;            /* mode == i8_f16 */
    int model_match;
} plan_t;

static char *slurp(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)n + 1);
    size_t got = fread(buf, 1, (size_t)n, f);
    fclose(f);
    buf[got] = 0;
    if (len_out) *len_out = got;
    return buf;
}

/* Value of "key": <number|string> found at or after `from`; returns pointer just after the colon, or NULL. */
static const char *json_find(const char *from, const char *key) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(from, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return NULL;
    p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    return p;
}

static void json_copy_str(const char *v, char *dst, size_t cap) {
    dst[0] = 0;
    if (!v || *v != '"') return;
    v++;
    size_t i = 0;
    while (*v && *v != '"' && i + 1 < cap) dst[i++] = *v++;
    dst[i] = 0;
}

static const char *base_name(const char *p) {
    const char *s = strrchr(p, '/');
    return s ? s + 1 : p;
}

/* Reads the tuned runtime config (threads, mode) from a hexplan.json file. */
static int plan_load(const char *path, const char *model_path, plan_t *pl) {
    memset(pl, 0, sizeof(*pl));
    char *txt = slurp(path, NULL);
    if (!txt) return -1;
    const char *w = strstr(txt, "\"winner\"");
    if (!w) { free(txt); return -2; }
    json_copy_str(json_find(txt, "model"), pl->model, sizeof(pl->model));
    const char *th = json_find(w, "threads");
    const char *md = json_find(w, "mode");
    if (th) pl->threads = (int)strtol(th, NULL, 10);
    json_copy_str(md, pl->mode, sizeof(pl->mode));
    pl->i8 = strcmp(pl->mode, "i8_f16") == 0;
    snprintf(pl->path, sizeof(pl->path), "%s", path);
    pl->model_match = pl->model[0] && strcmp(base_name(pl->model), base_name(model_path)) == 0;
    pl->loaded = (pl->threads > 0 && (strcmp(pl->mode, "q4_f16") == 0 || pl->i8));
    free(txt);
    return pl->loaded ? 0 : -3;
}

static void exe_dir(char *out, size_t cap) {
    out[0] = 0;
    ssize_t n = readlink("/proc/self/exe", out, cap - 1);
    if (n <= 0) return;
    out[n] = 0;
    char *s = strrchr(out, '/');
    if (s) *s = 0;
}

/* Auto-detect: <model>.hexplan.json (beside the model), then hexplan_llama1b.json / <stem>.hexplan.json
 * beside this executable. Auto-detected plans are only accepted if the plan's model basename matches. */
static int plan_autodetect(const char *model_path, plan_t *pl) {
    char cand[5][1400];
    int nc = 0;
    char stem[512];
    snprintf(stem, sizeof(stem), "%s", base_name(model_path));
    char *dot = strrchr(stem, '.');
    if (dot && strcmp(dot, ".gguf") == 0) *dot = 0;
    char ed[512];
    exe_dir(ed, sizeof(ed));
    snprintf(cand[nc++], sizeof(cand[0]), "%s.hexplan.json", model_path);
    {
        char mp[1024];
        snprintf(mp, sizeof(mp), "%s", model_path);
        char *d2 = strrchr(mp, '.');
        if (d2 && strcmp(d2, ".gguf") == 0) { *d2 = 0; snprintf(cand[nc++], sizeof(cand[0]), "%s.hexplan.json", mp); }
    }
    if (ed[0]) {
        snprintf(cand[nc++], sizeof(cand[0]), "%s/%s.hexplan.json", ed, stem);
        snprintf(cand[nc++], sizeof(cand[0]), "%s/hexplan_llama1b.json", ed);
    }
    for (int i = 0; i < nc; ++i) {
        if (access(cand[i], R_OK) != 0) continue;
        plan_t t;
        if (plan_load(cand[i], model_path, &t) == 0 && t.model_match) { *pl = t; return 0; }
    }
    return -1;
}

/* ==================== MODEL SETUP HELPERS ==================== */

static void *g_keep[8192];
static int g_n_keep;
static void *keep(void *p) { if (g_n_keep < 8192) g_keep[g_n_keep++] = p; return p; }

/* Register (optionally row-concatenated) GGML matrices of K columns.
 * Q4_0 -> native Q4 paths; Q8_0 -> native Q8 path (or I8 re-quant under --i8); anything else
 * (e.g. Q4_1, F16) is dequantized to FP32 and re-quantized to I8 / Q8_F16 / Q4_F16 (see fb_mode). */
static int register_matrix(hex_engine_t *eng, const gguf_tensor_t *const *parts, int np, uint32_t k,
                           int use_i8, int fb_q8) {
    uint32_t total_n = 0;
    int same = 1;
    for (int p = 0; p < np; ++p) {
        if (!parts[p] || parts[p]->dims[0] != k) return -1;
        total_n += (uint32_t)parts[p]->dims[1];
        if (parts[p]->type != parts[0]->type) same = 0;
    }
    const uint32_t type = parts[0]->type;
    if (same && (type == GGML_TYPE_Q4_0 || (type == GGML_TYPE_Q8_0 && !use_i8))) {
        const size_t rb = hex_row_bytes(type, k);
        const uint8_t *src = parts[0]->data;
        if (np > 1) {
            uint8_t *cat = (uint8_t *)keep(malloc((size_t)total_n * rb));
            size_t o = 0;
            for (int p = 0; p < np; ++p) {
                const size_t b = (size_t)parts[p]->dims[1] * rb;
                memcpy(cat + o, parts[p]->data, b);
                o += b;
            }
            src = cat;
        }
        if (type == GGML_TYPE_Q8_0) return hex_register_weight_q8_0(eng, src, total_n, k);
        return use_i8 ? hex_register_weight_q4_0_i8(eng, src, total_n, k) : hex_register_weight_q4_0(eng, src, total_n, k);
    }
    float *f = (float *)malloc((size_t)total_n * k * sizeof(float));
    if (!f) return -1;
    size_t row0 = 0;
    for (int p = 0; p < np; ++p) {
        if (hex_dequant_rows(parts[p]->type, parts[p]->data, parts[p]->dims[1], k, f + row0 * k) != 0) { free(f); return -1; }
        row0 += parts[p]->dims[1];
    }
    const hex_quant_t mode = use_i8 ? HEX_QUANT_I8_F16 : (fb_q8 ? HEX_QUANT_Q8_F16 : HEX_QUANT_Q4_F16);
    const int wid = hex_register_weight_f32(eng, f, total_n, k, mode);
    free(f);
    return wid;
}

static int f32_vector(const gguf_tensor_t *t, uint32_t n) {
    return t && t->n_dims == 1 && t->dims[0] == n && t->type == GGML_TYPE_F32;
}

static int add_qk_norm(hex_graph_t *g, int qkv, uint32_t offset, uint32_t heads,
                        uint32_t hd, const gguf_tensor_t *t, float eps) {
    if (!t) return 0;
    if (f32_vector(t, heads * hd))
        return hex_op_rms_norm_band(g, qkv, offset, 1, (const float *)t->data, heads * hd, eps);
    if (f32_vector(t, hd))
        return hex_op_rms_norm_band(g, qkv, offset, heads, (const float *)t->data, hd, eps);
    return -1;
}

static int expert_shape(const gguf_model_t *gm, const gguf_tensor_t *t, uint32_t k,
                        uint32_t n, uint32_t count, int stacked) {
    if (!t || t->n_dims != (stacked ? 3U : 2U) || t->dims[0] != k || t->dims[1] != n ||
        (stacked && t->dims[2] != count)) return 0;
    const size_t rb = hex_row_bytes(t->type, k);
    const size_t off = (size_t)(t->data - gm->base);
    return rb && off <= gm->file_size && (gm->file_size - off) / rb / n >= count;
}

static int register_expert_set(const gguf_model_t *gm, hex_engine_t *eng, const gguf_tensor_t *const *w,
                               uint32_t ff, uint32_t count, int stacked, int *ids) {
    const uint32_t d = gm->dim;
    if (!ff || !expert_shape(gm, w[0], d, ff, count, stacked) ||
        !expert_shape(gm, w[1], d, ff, count, stacked) || !expert_shape(gm, w[2], ff, d, count, stacked))
        return -1;
    const size_t gate_stride = ff * hex_row_bytes(w[0]->type, d);
    const size_t up_stride = ff * hex_row_bytes(w[1]->type, d);
    const size_t down_stride = d * hex_row_bytes(w[2]->type, ff);
    const int fuse = w[0]->type == w[1]->type && ff % 32 == 0 &&
                     (w[0]->type == GGML_TYPE_Q4_0 || w[0]->type == GGML_TYPE_Q8_0);
    for (uint32_t e = 0; e < count; ++e) {
        const void *gate = w[0]->data + e * gate_stride, *up = w[1]->data + e * up_stride;
        ids[3 * e] = hex_register_expert(eng, w[0]->type, gate, fuse ? up : NULL, ff, d);
        if (ids[3 * e] < 0) return -1;
        ids[3 * e + 1] = fuse ? -1 : hex_register_expert(eng, w[1]->type, up, NULL, ff, d);
        if (!fuse && ids[3 * e + 1] < 0) return -1;
        ids[3 * e + 2] = hex_register_expert(eng, w[2]->type, w[2]->data + e * down_stride, NULL, d, ff);
        if (ids[3 * e + 2] < 0) return -1;
    }
    return 0;
}

static int add_moe_layer(const gguf_model_t *gm, hex_engine_t *eng, hex_graph_t *g, int out, int in,
                         uint32_t l, int renorm) {
    const gguf_tensor_t *router = gguf_findf(gm, "blk.%u.ffn_gate_inp.weight", l);
    if (!expert_shape(gm, router, gm->dim, gm->n_experts, 1, 0) || router->type != GGML_TYPE_F32)
        return -1;
    const gguf_tensor_t *w[3] = {
        gguf_findf(gm, "blk.%u.ffn_gate_exps.weight", l), gguf_findf(gm, "blk.%u.ffn_up_exps.weight", l),
        gguf_findf(gm, "blk.%u.ffn_down_exps.weight", l),
    };
    int ids[3 * (gm->n_experts + 1)];
    uint32_t ff = gm->expert_ff;
    if (w[0] && qwen_chat(gm->arch) && ff == gm->ff && ff / gm->n_experts_used == w[0]->dims[1])
        ff /= gm->n_experts_used;
    if (register_expert_set(gm, eng, w, ff, gm->n_experts, 1, ids))
        return -1;

    const gguf_tensor_t *shared[3] = {
        gguf_findf(gm, "blk.%u.ffn_gate_shexp.weight", l), gguf_findf(gm, "blk.%u.ffn_up_shexp.weight", l),
        gguf_findf(gm, "blk.%u.ffn_down_shexp.weight", l),
    };
    const gguf_tensor_t *sg = gguf_findf(gm, "blk.%u.ffn_gate_inp_shexp.weight", l);
    uint32_t shared_ff = gm->shared_ff;
    if (shared[0] || shared[1] || shared[2]) {
        if (!shared_ff && shared[0]) shared_ff = (uint32_t)shared[0]->dims[1];
        if (register_expert_set(gm, eng, shared, shared_ff, 1, 0, ids + 3 * gm->n_experts))
            return -1;
    } else if (shared_ff || sg) {
        return -1;
    }
    if (sg && !f32_vector(sg, gm->dim) &&
        (!expert_shape(gm, sg, gm->dim, 1, 1, 0) || sg->type != GGML_TYPE_F32))
        return -1;
    return hex_op_moe(g, out, in, (const float *)router->data, gm->n_experts, gm->n_experts_used,
                      ff, renorm, gm->expert_scale, ids, shared_ff,
                      sg ? (const float *)sg->data : NULL);
}

static int lm_type_of(uint32_t t) {
    switch (t) {
    case GGML_TYPE_Q6_K: return HEX_LM_Q6_K;
    case GGML_TYPE_Q8_0: return HEX_LM_Q8_0;
    case GGML_TYPE_F16:  return HEX_LM_F16;
    default: return -1;
    }
}

/* LM heads / tied embeddings whose type has no native parallel kernel (Q4_K, Q5_K, Q4_0, Q4_1, F32) are
 * dequantized row by row and re-quantized to Q8_0 (1.0625 B/w) so decode keeps the Q8_0 NEON path.
 * Q8_0 rounding error (|dq| <= amax/254 per 32 weights) is ~20x smaller than the K-quant's own. */
typedef struct { const gguf_tensor_t *src; uint8_t *dst; uint32_t k; size_t r0, r1; int rc; } lm_rq_job_t;

static void *lm_requant_worker(void *arg) {
    lm_rq_job_t *j = (lm_rq_job_t *)arg;
    const size_t rb = hex_row_bytes(j->src->type, j->k), ob = hex_row_bytes(GGML_TYPE_Q8_0, j->k);
    float *row = (float *)malloc((size_t)j->k * sizeof(float));
    if (!row) { j->rc = -1; return NULL; }
    for (size_t r = j->r0; r < j->r1; ++r) {
        if (hex_dequant_rows(j->src->type, j->src->data + r * rb, 1, j->k, row) != 0) { j->rc = -1; break; }
        hex_quantize_row_q8_0(row, j->dst + r * ob, j->k);
    }
    free(row);
    return NULL;
}

static int lm_requant_q8_0(const gguf_tensor_t *src, gguf_tensor_t *dst, int n_threads) {
    const uint32_t k = (uint32_t)src->dims[0];
    const size_t rows = (size_t)src->dims[1];
    if (k % 32 || !hex_row_bytes(src->type, k)) return -1;
    uint8_t *buf = (uint8_t *)keep(malloc(rows * hex_row_bytes(GGML_TYPE_Q8_0, k)));
    if (!buf) return -1;
    enum { MAXT = 32 };
    pthread_t th[MAXT];
    lm_rq_job_t jobs[MAXT];
    const int nt = n_threads < 1 ? 1 : (n_threads > MAXT ? MAXT : n_threads);
    int started = 0, rc = 0;
    for (int t = 0; t < nt; ++t) {
        jobs[t] = (lm_rq_job_t){ src, buf, k, rows * (size_t)t / nt, rows * (size_t)(t + 1) / nt, 0 };
        if (pthread_create(&th[t], NULL, lm_requant_worker, &jobs[t]) != 0) { jobs[t].rc = -1; lm_requant_worker(&jobs[t]); }
        else started |= 1 << t;
    }
    for (int t = 0; t < nt; ++t) { if (started & (1 << t)) pthread_join(th[t], NULL); if (jobs[t].rc) rc = -1; }
    *dst = *src;
    dst->type = GGML_TYPE_Q8_0;
    dst->data = buf;
    return rc;
}

static int hidden_has_nan(const float *h, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!isfinite(h[i])) return 1;
    return 0;
}

static void usage(const char *a0) {
    fprintf(stderr,
        "usage: %s [model.gguf] [--prompt TEXT] [--max-tokens N=48] [--threads N=12] [--i8|--no-i8] [--chat]\n"
        "          [--plan PATH|--no-plan] [--tokenize-only] [--eval-ppl FILE [--ppl-ctx N=512] [--ppl-chunks N]]\n"
        "          [--fallback q4|q8] [--ppl-decode] [--bench [--reps N=5]]\n"
        "  --prompt TEXT     BPE-tokenize TEXT, prefill (Hexagon HMX) and greedily decode (Oryon NEON)\n"
        "  --chat            wrap TEXT in the model's chat template (llama-3 / Qwen ChatML)\n"
        "  --tokenize-only   print the space-separated token IDs of --prompt and exit (no weights are packed)\n"
        "  --eval-ppl FILE   llama-perplexity-compatible PPL (chunks of --ppl-ctx, last half scored, BOS per chunk)\n"
        "  --plan PATH       load a JSON tuning plan (threads, mode); auto-detected if the plan's model matches;\n"
        "                    explicit --threads / --i8 / --no-i8 override the plan; --no-plan disables auto-load\n"
        "  --i8              82 TOPS W8A8 HMX prefill path (default: Q4_0/Q8_0 -> F16 HMX)\n"
        "  --power-mode MODE NPU power/polling mode: low_power_saver..balanced..burst (default: burst)\n"
        "  --cpu             force portable CPU NEON mode (skip Hexagon NPU arena allocation)\n"
        "  --hex-mm-fwht     enable orthonormal block-32 FWHT outlier smoothing helper\n"
        "  --fallback q4|q8  target for tensors without a native path (Q4_1 ffn_down): re-quant to Q4_0 or Q8_0 (default q8;\n"
        "                    q4 costs ~3%% PPL on Llama-3.2-1B-Q4_0)\n"
        "  --ctx N           KV/prompt context in tokens (default 2048, max 65536)\n"
        "  --temp F --top-p F --min-p F --top-k K --repeat-penalty F --presence-penalty F --repeat-last-n N --seed N\n"
        "  --stdio-server    resident worker: pack model once, read one JSON request per stdin line, stream JSON events\n"
        "                    (continuous batching + block prefix KV cache unless --spec-ngram / --draft-eagle3):\n"
        "    --max-batch N (8, <=16) --hmx-batch-min N (6: batched decode M>=N on HMX) --prefill-chunk N (512)\n"
        "    --kv-block N (64) --kv-ram-mb N (256) --kv-cache-dir DIR (~/.cache/hexengine/kv_blocks; +/<model_fp>)\n"
        "    --no-kv-ssd (RAM tier only) --no-kv-cache\n"
        "  --moe-hmx-min N  minimum routed rows per HMX expert (default 8)\n"
        "  --bench           pp128/pp256/pp512 + tg64 benchmark (best-of-5, per-op breakdown)\n", a0);
}

/* ==================== MAIN ==================== */

typedef struct {
    const gguf_model_t *gm;
    const tokenizer_t *tk;
    hex_engine_t *eng;
    hex_graph_t *g;
    int t_x;
    const gguf_tensor_t *emb, *out;
    int lm_type;
    uint32_t D, rows;     /* hidden dim, LM-head rows */
} run_t;

static void embed_lookup(const run_t *r, int tok_id, float *out) {
    const size_t rb = hex_row_bytes(r->emb->type, r->D);
    hex_dequant_rows(r->emb->type, r->emb->data + (size_t)tok_id * rb, 1, r->D, out);
}

/* ==================== SPECULATIVE DECODING (n-gram + EAGLE3) ==================== */

static double soc_temp_c(int cpu_only) {
    double mx = 0.0;
    char p[96], ty[64];
    for (int z = 0; z < 128; ++z) {
        snprintf(p, sizeof(p), "/sys/class/thermal/thermal_zone%d/type", z);
        FILE *f = fopen(p, "r");
        if (!f) continue;
        if (!fgets(ty, sizeof(ty), f)) ty[0] = 0;
        fclose(f);
        if (cpu_only && strncmp(ty, "cpu", 3) != 0) continue;
        snprintf(p, sizeof(p), "/sys/class/thermal/thermal_zone%d/temp", z);
        f = fopen(p, "r");
        if (!f) continue;
        long v = 0;
        if (fscanf(f, "%ld", &v) == 1 && v / 1000.0 > mx && v < 150000) mx = v / 1000.0;
        fclose(f);
    }
    return mx;
}

/* Longest recent n-gram match (n = nmax..nmin) of the history suffix; drafts the tokens that followed it. */
static int ngram_draft(const int *h, int n, int K, int nmax, int nmin, int *out) {
    for (int ng = nmax; ng >= nmin; --ng) {
        if (n < ng + 1) continue;
        const int *suf = h + n - ng;
        for (int s = n - ng - 1; s >= 0; --s) {
            if (h[s] != suf[0]) continue;
            int ok = 1;
            for (int i = 1; i < ng; ++i) if (h[s + i] != suf[i]) { ok = 0; break; }
            if (!ok) continue;
            int c = 0;
            for (int i = s + ng; i < n && c < K; ++i) out[c++] = h[i];
            return c;
        }
    }
    return 0;
}

static void rms_vec(float *out, const float *x, const float *w, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float sc = 1.0f / sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * sc * w[i];
}

typedef struct {
    int ok;
    uint32_t d, h, kv, dv, H, HKV, hd;
    int layers[3];
    int w_fc, w_qkv, w_kv, w_o, w_gu, w_down, w_out;
    const float *embed_norm, *hidden_norm, *ffn_norm, *out_norm;
    const int64_t *d2t;
    float eps;
    float *feat;          /* [max_t][3][d] target features at layer inputs */
    float *kk, *vv;       /* draft KV [max_t][kv] */
    float *rcos, *rsin;   /* [max_t][hd/2] */
    int next_pos;
    float *s_x, *s_in, *s_qkv, *s_att, *s_xb, *s_xn, *s_gu, *s_hb, *s_logit, *s_fc, *s_embed;
    float *cap[3];        /* graph capture buffers [max_t][D] */
    double draft_ms; long draft_steps;
} eagle_t;

static void ea_input(const run_t *R, const eagle_t *E, int token, const float *feature, float *out2d) {
    embed_lookup(R, token, E->s_embed);
    rms_vec(out2d, E->s_embed, E->embed_norm, E->d, E->eps);
    rms_vec(out2d + E->d, feature, E->hidden_norm, E->d, E->eps);
}

static void ea_rope(const eagle_t *E, float *p, uint32_t nh, int pos) {
    const uint32_t half = E->hd / 2;
    const float *cs = E->rcos + (size_t)pos * half, *sn = E->rsin + (size_t)pos * half;
    for (uint32_t h = 0; h < nh; ++h) {
        float *q = p + (size_t)h * E->hd;
        for (uint32_t i = 0; i < half; ++i) {
            const float x0 = q[2 * i], x1 = q[2 * i + 1];
            q[2 * i] = x0 * cs[i] - x1 * sn[i];
            q[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
        }
    }
}

/* Replay committed positions [next_pos, end): draft KV row p = K/V of (embed(tok[p+1]), fc(feature[p])). */
static void ea_sync(const run_t *R, eagle_t *E, const int *hist, int end) {
    hex_engine_t *eng = R->eng;
    const uint32_t d = E->d, kv = E->kv;
    while (E->next_pos < end) {
        const int p0 = E->next_pos;
        int m = end - p0;
        if (m > 16) m = 16;
        float *fc = E->s_fc;                        /* [16][d] */
        hex_gemv_rows(eng, E->w_fc, E->feat + (size_t)p0 * 3 * d, (uint32_t)m, fc);
        float *in2 = (float *)alloca((size_t)m * 2 * d * sizeof(float));
        for (int t = 0; t < m; ++t) ea_input(R, E, hist[p0 + t + 1], fc + (size_t)t * d, in2 + (size_t)t * 2 * d);
        float *kvo = (float *)alloca((size_t)m * 2 * kv * sizeof(float));
        hex_gemv_rows(eng, E->w_kv, in2, (uint32_t)m, kvo);
        for (int t = 0; t < m; ++t) {
            float *kr = E->kk + (size_t)(p0 + t) * kv;
            memcpy(kr, kvo + (size_t)t * 2 * kv, kv * sizeof(float));
            ea_rope(E, kr, E->HKV, p0 + t);
            memcpy(E->vv + (size_t)(p0 + t) * kv, kvo + (size_t)t * 2 * kv + kv, kv * sizeof(float));
        }
        E->next_pos += m;
    }
}

/* Draft K tokens given committed history hist[0..n-1] (hist[n-1] = current token, not yet fed to the target). */
static int ea_draft(const run_t *R, eagle_t *E, const int *hist, int n, int K, int *out) {
    if (n < 2) return 0;
    hex_engine_t *eng = R->eng;
    const uint32_t d = E->d, kv = E->kv, h = E->h;
    const int pos = n - 2;
    ea_sync(R, E, hist, pos);
    hex_gemv_rows(eng, E->w_fc, E->feat + (size_t)pos * 3 * d, 1, E->s_x);
    int token = hist[n - 1];
    for (int i = 0; i < K; ++i) {
        const int pp = pos + i;
        ea_input(R, E, token, E->s_x, E->s_in);
        hex_gemv_rows(eng, E->w_qkv, E->s_in, 1, E->s_qkv);
        float *q = E->s_qkv, *k = E->s_qkv + d, *v = E->s_qkv + d + kv;
        ea_rope(E, q, E->H, pp);
        ea_rope(E, k, E->HKV, pp);
        memcpy(E->kk + (size_t)pp * kv, k, kv * sizeof(float));
        memcpy(E->vv + (size_t)pp * kv, v, kv * sizeof(float));
        hex_attn_decode(eng, q, E->kk, E->vv, E->s_att, E->H, E->HKV, E->hd, (uint32_t)pp);
        hex_gemv_rows(eng, E->w_o, E->s_att, 1, E->s_xb);
        for (uint32_t j = 0; j < d; ++j) E->s_x[j] += E->s_xb[j];
        rms_vec(E->s_xn, E->s_x, E->ffn_norm, d, E->eps);
        hex_gemv_rows(eng, E->w_gu, E->s_xn, 1, E->s_gu);
        for (uint32_t j = 0; j < h; ++j) {
            const float g = E->s_gu[j];
            E->s_hb[j] = (g / (1.0f + expf(-g))) * E->s_gu[h + j];
        }
        hex_gemv_rows(eng, E->w_down, E->s_hb, 1, E->s_xb);
        for (uint32_t j = 0; j < d; ++j) E->s_x[j] += E->s_xb[j];
        rms_vec(E->s_xn, E->s_x, E->out_norm, d, E->eps);
        hex_gemv_rows(eng, E->w_out, E->s_xn, 1, E->s_logit);
        int best = 0;
        for (uint32_t j = 1; j < E->dv; ++j) if (E->s_logit[j] > E->s_logit[best]) best = (int)j;
        token = (int)E->d2t[best];
        out[i] = token;
    }
    E->next_pos = pos + 1;
    return K;
}

typedef struct {
    int mode;            /* 0 = plain, 1 = ngram, 2 = eagle3 */
    int K, nmax, nmin;
} spec_cfg_t;

typedef struct {
    int n_gen;
    double dec_ms, draft_ms, verify_ms;
    long steps, drafted, accepted, no_draft_steps;
    double temp0, temp_max, temp_end;
} spec_stats_t;

typedef struct {
    const run_t *R;
    float *x_buf, *y_buf;
    hex_profile_t *prof;
    int *nan_events;
    eagle_t *E;
    uint32_t max_t;
} spec_env_t;

/* One batched forward over toks[0..M-1] at positions pos.. ; argmax_out[r] = greedy successor of row r. */
static void verify_batch(const spec_env_t *S, const int *toks, int M, int pos, int *argmax_out, double *body_ms, double *lm_ms) {
    const run_t *R = S->R;
    const uint32_t D = R->D;
    for (int i = 0; i < M; ++i) embed_lookup(R, toks[i], S->x_buf + (size_t)i * D);
    double t0 = now_ms();
    hex_graph_run_pos(R->g, (uint32_t)M, (uint32_t)pos, R->t_x, S->x_buf, R->t_x, S->y_buf, S->prof);
    double t1 = now_ms();
    if (hidden_has_nan(S->y_buf, (size_t)M * D)) (*S->nan_events)++;
    for (int r0 = 0; r0 < M; r0 += 16) {
        const int m = M - r0 < 16 ? M - r0 : 16;
        hex_lm_head_batch(R->eng, (hex_lm_type_t)R->lm_type, R->out->data, S->y_buf + (size_t)r0 * D, (uint32_t)m,
                          R->rows, D, argmax_out + r0);
    }
    double t2 = now_ms();
    if (body_ms) *body_ms += t1 - t0;
    if (lm_ms) *lm_ms += t2 - t1;
}

static void eagle_store_features(const spec_env_t *S, int pos0, int rows) {
    eagle_t *E = S->E;
    if (!E || !E->ok) return;
    const uint32_t D = S->R->D;
    for (int t = 0; t < rows; ++t)
        for (int s = 0; s < 3; ++s)
            memcpy(E->feat + ((size_t)(pos0 + t) * 3 + s) * D, E->cap[s] + (size_t)t * D, D * sizeof(float));
}

/* Token sink: CLI prints raw bytes to stdout; --stdio-server swaps in a JSON-delta emitter. g_t_first = wall ms of the
 * first emitted token of the current request (TTFT), reset by the caller. */
static void (*g_emit)(const tokenizer_t *, const char *) = tok_print;
static double g_t_first = -1.0;
static void emit_tok(const run_t *R, int id) {
    if (g_t_first < 0.0) g_t_first = now_ms();
    if (id >= 0 && (uint32_t)id < R->gm->n_vocab_tokens) g_emit(R->tk, R->gm->vocab[id]);
}

/* Greedy speculative decode. Returns generated tokens in out_toks (stop token excluded). */
static void spec_generate(const spec_env_t *S, const spec_cfg_t *cfg, const int *prompt, int n_prompt, int max_tokens,
                          const int *stop_ids, int n_stop, int *out_toks, spec_stats_t *st, int print_text) {
    const run_t *R = S->R;
    const uint32_t D = R->D;
    memset(st, 0, sizeof(*st));
    int *hist = (int *)malloc((size_t)(S->max_t + 64) * sizeof(int));
    memcpy(hist, prompt, (size_t)n_prompt * sizeof(int));
    int nh = n_prompt;
    if (S->E) S->E->next_pos = 0;

    for (int i = 0; i < n_prompt; ++i) embed_lookup(R, prompt[i], S->x_buf + (size_t)i * D);
    hex_graph_run_pos(R->g, (uint32_t)n_prompt, 0, R->t_x, S->x_buf, R->t_x, S->y_buf, S->prof);
    if (hidden_has_nan(S->y_buf + (size_t)(n_prompt - 1) * D, D)) (*S->nan_events)++;
    eagle_store_features(S, 0, n_prompt);
    int cur = hex_lm_head(R->eng, (hex_lm_type_t)R->lm_type, R->out->data, S->y_buf + (size_t)(n_prompt - 1) * D, R->rows, D, NULL);

#define SP_STOP(t) ({ int _s = 0; for (int _q = 0; _q < n_stop; ++_q) if (stop_ids[_q] == (t)) _s = 1; _s; })
    int pos = n_prompt, n_gen = 0, done = 0;
    st->temp0 = st->temp_max = soc_temp_c(0);
    const double t_start = now_ms();
    /* emit the first token (comes from prefill) */
    if (SP_STOP(cur)) done = 1;
    else {
        if (print_text) emit_tok(R, cur);
        out_toks[n_gen++] = cur;
        hist[nh++] = cur;
    }
    int dtoks[32], toks[40], am[40];
    while (!done && n_gen < max_tokens) {
        int K = cfg->K;
        if (K > max_tokens - n_gen - 1) K = max_tokens - n_gen - 1;
        if (K > (int)S->max_t - pos - 1) K = (int)S->max_t - pos - 1;
        if (K < 0) K = 0;
        int nd = 0;
        const double td0 = now_ms();
        if (K > 0 && cfg->mode == 1) nd = ngram_draft(hist, nh, K, cfg->nmax, cfg->nmin, dtoks);
        else if (K > 0 && cfg->mode == 2 && S->E && S->E->ok) nd = ea_draft(R, S->E, hist, nh, K, dtoks);
        const double td1 = now_ms();
        st->draft_ms += td1 - td0;
        toks[0] = cur;
        for (int i = 0; i < nd; ++i) toks[1 + i] = dtoks[i];
        const int M = nd + 1;
        double tv0 = now_ms();
        verify_batch(S, toks, M, pos, am, NULL, NULL);
        double tv1 = now_ms();
        st->verify_ms += tv1 - tv0;
        int j = 0;
        while (j < nd && dtoks[j] == am[j]) ++j;
        eagle_store_features(S, pos, j + 1);
        st->steps++;
        st->drafted += nd;
        st->accepted += j;
        if (nd == 0) st->no_draft_steps++;
        for (int i = 0; i <= j && !done; ++i) {
            const int t = am[i];
            if (SP_STOP(t)) { done = 1; break; }
            if (print_text) emit_tok(R, t);
            out_toks[n_gen++] = t;
            hist[nh++] = t;
            cur = t;
            if (n_gen >= max_tokens) { done = 1; break; }
        }
        pos += j + 1;
        if ((st->steps & 31) == 0) { double tc = soc_temp_c(0); if (tc > st->temp_max) st->temp_max = tc; }
    }
    st->dec_ms = now_ms() - t_start;
    st->n_gen = n_gen;
    st->temp_end = soc_temp_c(0);
    if (st->temp_end > st->temp_max) st->temp_max = st->temp_end;
#undef SP_STOP
    free(hist);
}

/* ==================== SAMPLING (temp / top-k / top-p / min-p / repeat & presence penalty / seed) ==================== */

typedef struct {
    float temp, top_p, min_p, repeat_penalty, presence_penalty;
    int top_k, repeat_last_n;
    uint64_t rng;
} sampler_t;

static inline int sampler_needs_logits(const sampler_t *sp) {
    return sp->temp > 0.0f || sp->repeat_penalty != 1.0f || sp->presence_penalty != 0.0f;
}

static uint64_t rng_next(uint64_t *s) {   /* splitmix64 */
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void apply_penalties(float *lg, uint32_t V, const sampler_t *sp, const int *hist, int n_hist) {
    if (!hist || n_hist <= 0) return;
    if (sp->repeat_penalty == 1.0f && sp->presence_penalty == 0.0f) return;
    int win = sp->repeat_last_n > 0 ? sp->repeat_last_n : 64;
    if (win > 512) win = 512;
    int start = n_hist > win ? n_hist - win : 0;
    int seen[512];
    int n_seen = 0;
    for (int i = start; i < n_hist; ++i) {
        const int tok = hist[i];
        if (tok < 0 || (uint32_t)tok >= V) continue;
        int dup = 0;
        for (int j = 0; j < n_seen; ++j) if (seen[j] == tok) { dup = 1; break; }
        if (dup) continue;
        seen[n_seen++] = tok;
        if (sp->repeat_penalty != 1.0f && sp->repeat_penalty > 0.0f) {
            if (lg[tok] > 0.0f) lg[tok] /= sp->repeat_penalty;
            else lg[tok] *= sp->repeat_penalty;
        }
        if (sp->presence_penalty != 0.0f) lg[tok] -= sp->presence_penalty;
    }
}

#define SAMPLE_MAX_K 1024
/* Apply optional repeat/presence penalties, then either greedy argmax (temp<=0) or top_k -> min_p -> top_p sampling. */
static int sample_token_hist(float *lg, uint32_t V, sampler_t *sp, const int *hist, int n_hist) {
    apply_penalties(lg, V, sp, hist, n_hist);
    if (sp->temp <= 0.0f) {
        float best = -1e30f;
        int best_id = 0;
        for (uint32_t v = 0; v < V; ++v) {
            if (lg[v] > best) { best = lg[v]; best_id = (int)v; }
        }
        return best_id;
    }
    int K = sp->top_k <= 0 || sp->top_k > SAMPLE_MAX_K ? SAMPLE_MAX_K : sp->top_k;
    if ((uint32_t)K > V) K = (int)V;
    float val[SAMPLE_MAX_K];
    int idx[SAMPLE_MAX_K];
    int n = 0;
    for (uint32_t v = 0; v < V; ++v) {
        const float x = lg[v];
        if (n == K && x <= val[n - 1]) continue;
        int j = n < K ? n++ : n - 1;
        while (j > 0 && val[j - 1] < x) { val[j] = val[j - 1]; idx[j] = idx[j - 1]; --j; }
        val[j] = x; idx[j] = (int)v;
    }
    float pr[SAMPLE_MAX_K];
    double sum = 0.0;
    int n_minp = n;
    for (int i = 0; i < n; ++i) {
        pr[i] = expf((val[i] - val[0]) / sp->temp);
        if (sp->min_p > 0.0f && i > 0 && pr[i] < sp->min_p) { n_minp = i; break; }
        sum += pr[i];
    }
    n = n_minp > 0 ? n_minp : 1;
    double keep = 0.0;
    int nk = 0;
    for (; nk < n; ++nk) { keep += pr[nk] / sum; if (keep >= (double)sp->top_p) { ++nk; break; } }
    if (nk < 1) nk = 1;
    double tot = 0.0;
    for (int i = 0; i < nk; ++i) tot += pr[i];
    double r = (double)(rng_next(&sp->rng) >> 11) * (1.0 / 9007199254740992.0) * tot;
    for (int i = 0; i < nk; ++i) { r -= pr[i]; if (r < 0.0) return idx[i]; }
    return idx[nk - 1];
}

/* ==================== GENERATION CORE (shared by --stdio-server and sampled one-shot) ==================== */

typedef struct {
    const run_t *R;
    float *x_buf, *y_buf, *logits;   /* logits: [lm_rows], used when sampling */
    int *ids;                        /* prompt ids already filled in */
    uint32_t max_t;
    hex_profile_t *prof;
    int *nan_events;
    const int *stop_ids; int n_stop;
    eagle_t *EA; int have_eagle;
    int spec_ngram, spec_k, ngram_nmax, ngram_nmin;
} gen_ctx_t;

typedef struct { int n_gen; double ttft_ms, dec_ms; const char *spec; } gen_res_t;

static int is_stop_id(const gen_ctx_t *C, int t) {
    for (int q = 0; q < C->n_stop; ++q) if (C->stop_ids[q] == t) return 1;
    return 0;
}

static int pick_token(const gen_ctx_t *C, const float *hidden, sampler_t *sp, const int *hist, int n_hist) {
    const run_t *R = C->R;
    if (!sampler_needs_logits(sp)) return hex_lm_head(R->eng, (hex_lm_type_t)R->lm_type, R->out->data, hidden, R->rows, R->D, NULL);
    hex_lm_head(R->eng, (hex_lm_type_t)R->lm_type, R->out->data, hidden, R->rows, R->D, C->logits);
    return sample_token_hist(C->logits, R->rows, sp, hist, n_hist);
}

/* One request: prefill ids[0..n_prompt) at KV position 0 (the KV cache is simply overwritten), then decode.
 * temp == 0 -> exact greedy (plain M=1 loop; spec modes are lossless-greedy as before).
 * temp > 0 -> speculation is bypassed (verification here is argmax-only) and tokens are sampled. */
static void run_generation(const gen_ctx_t *C, int n_prompt, int max_tokens, sampler_t *sp, gen_res_t *res) {
    const run_t *R = C->R;
    const uint32_t D = R->D;
    memset(res, 0, sizeof(*res));
    res->spec = "none";
    g_t_first = -1.0;
    const double t0 = now_ms();
    const int want_spec = (C->spec_ngram || C->have_eagle) && !sampler_needs_logits(sp);
    if (want_spec) {
        spec_cfg_t cfg = { .mode = C->have_eagle ? 2 : 1, .K = C->spec_k > 0 ? C->spec_k : (C->have_eagle ? 4 : 6),
                           .nmax = C->ngram_nmax, .nmin = C->ngram_nmin };
        spec_env_t S = { R, C->x_buf, C->y_buf, C->prof, C->nan_events, C->have_eagle ? C->EA : NULL, C->max_t };
        int *toks = (int *)malloc((size_t)(max_tokens + 40) * sizeof(int));
        spec_stats_t st;
        spec_generate(&S, &cfg, C->ids, n_prompt, max_tokens, C->stop_ids, C->n_stop, toks, &st, 1);
        free(toks);
        res->n_gen = st.n_gen;
        res->dec_ms = st.dec_ms;
        res->spec = cfg.mode == 2 ? "eagle3" : "ngram";
    } else {
        for (int i = 0; i < n_prompt; ++i) embed_lookup(R, C->ids[i], C->x_buf + (size_t)i * D);
        hex_graph_run_pos(R->g, (uint32_t)n_prompt, 0, R->t_x, C->x_buf, R->t_x, C->y_buf, C->prof);
        if (hidden_has_nan(C->y_buf + (size_t)(n_prompt - 1) * D, D)) (*C->nan_events)++;
        int next_tok = pick_token(C, C->y_buf + (size_t)(n_prompt - 1) * D, sp, C->ids, n_prompt);
        int n_gen = 0;
        double dec_ms = 0.0;
        while (n_gen < max_tokens) {
            if (is_stop_id(C, next_tok)) break;
            emit_tok(R, next_tok);
            if ((uint32_t)(n_prompt + n_gen) < C->max_t) C->ids[n_prompt + n_gen] = next_tok;
            n_gen++;
            if (n_gen >= max_tokens) break;
            const double ts = now_ms();
            embed_lookup(R, next_tok, C->x_buf);
            hex_graph_run_pos(R->g, 1, (uint32_t)(n_prompt + n_gen - 1), R->t_x, C->x_buf, R->t_x, C->y_buf, C->prof);
            if (hidden_has_nan(C->y_buf, D)) (*C->nan_events)++;
            next_tok = pick_token(C, C->y_buf, sp, C->ids, n_prompt + n_gen);
            dec_ms += now_ms() - ts;
        }
        res->n_gen = n_gen;
        res->dec_ms = dec_ms;
    }
    res->ttft_ms = (g_t_first >= 0.0 ? g_t_first : now_ms()) - t0;
}

/* ---- --stdio-server: one JSON request per stdin line, JSON event lines on the saved real stdout ---- */

static FILE *g_sout;
static unsigned char g_pend[32];
static size_t g_npend;
static char g_cur_id[160] = "";   /* request id of the legacy (single-sequence / speculative) server */

static void json_write(FILE *f, const unsigned char *b, size_t n);
/* {"id":"<id>","type":"<type>", -- caller continues with more fields */
static void ev_open(const char *id, const char *type) {
    fputs("{\"id\":\"", g_sout);
    json_write(g_sout, (const unsigned char *)id, strlen(id));
    fprintf(g_sout, "\",\"type\":\"%s\"", type);
}

static void json_write(FILE *f, const unsigned char *b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = b[i];
        if (c == '"') fputs("\\\"", f);
        else if (c == '\\') fputs("\\\\", f);
        else if (c == '\n') fputs("\\n", f);
        else if (c == '\r') fputs("\\r", f);
        else if (c == '\t') fputs("\\t", f);
        else if (c < 0x20) fprintf(f, "\\u%04x", c);
        else fputc(c, f);
    }
}

/* length of the prefix of b[0..n) that does not end in an incomplete UTF-8 sequence */
static size_t utf8_complete_len(const unsigned char *b, size_t n) {
    size_t i = n;
    for (int back = 0; i > 0 && back < 4; ++back) {
        const unsigned char c = b[i - 1];
        if ((c & 0xC0) == 0x80) { --i; continue; }
        const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return need > n - (i - 1) ? i - 1 : n;
    }
    return n;
}

static void server_emit(const tokenizer_t *tk, const char *tok) {
    unsigned char b[1024];
    size_t n = tok_bytes(tk, tok, b, sizeof(b));
    if (g_npend + n > sizeof(g_pend)) {   /* pathological: flush what we have, replacing leftovers */
        ev_open(g_cur_id, "delta");
        fputs(",\"text\":\"\\ufffd\"}\n", g_sout);
        g_npend = 0;
    }
    if (n > sizeof(g_pend)) n = sizeof(g_pend);
    memcpy(g_pend + g_npend, b, n);
    g_npend += n;
    const size_t k = utf8_complete_len(g_pend, g_npend);
    if (k == 0) return;
    ev_open(g_cur_id, "delta");
    fputs(",\"text\":\"", g_sout);
    json_write(g_sout, g_pend, k);
    fputs("\"}\n", g_sout);
    fflush(g_sout);
    memmove(g_pend, g_pend + k, g_npend - k);
    g_npend -= k;
}

static void server_flush_pending(void) {
    if (g_npend) { ev_open(g_cur_id, "delta"); fputs(",\"text\":\"\\ufffd\"}\n", g_sout); fflush(g_sout); g_npend = 0; }
}

static void server_error(const char *msg) {
    ev_open(g_cur_id, "error");
    fputs(",\"error\":\"", g_sout);
    json_write(g_sout, (const unsigned char *)msg, strlen(msg));
    fputs("\"}\n", g_sout);
    fflush(g_sout);
}

#define REQ_MAX_STOPS 8
typedef struct {
    char *prompt;
    char *id;                     /* request id echoed in every event (multiplexing) */
    char *cancel;                 /* {"cancel": "<id>"} */
    char *stops[REQ_MAX_STOPS];   /* "stop": "s" | ["s1", ...] (stop strings, excluded from output) */
    int n_stops;
    int chat, max_tokens, top_k, repeat_last_n;
    int has_max, has_temp, has_top_p, has_min_p, has_top_k, has_rep_pen, has_pres_pen, has_rep_last_n, has_seed, quit;
    int cache;                    /* "cache": false disables prefix-KV lookup + commit for this request */
    int stats, kv_flush, return_tokens, config, hmx_batch_min;
    double temp, top_p, min_p, repeat_penalty, presence_penalty;
    unsigned long long seed;
} req_t;

static void req_free(req_t *r) {
    free(r->prompt); free(r->id); free(r->cancel);
    for (int i = 0; i < r->n_stops; ++i) free(r->stops[i]);
    memset(r, 0, sizeof(*r));
}

static const char *js_ws(const char *p) { while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++; return p; }

static int hex4(const char *p) {
    int v = 0;
    for (int i = 0; i < 4; ++i) {
        const char c = p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else return -1;
    }
    return v;
}

/* Parse a JSON string at *pp (which must point at the opening quote) into a malloc'd, unescaped UTF-8 string. */
static int js_str(const char **pp, char **out) {
    const char *p = *pp;
    if (*p != '"') return -1;
    p++;
    size_t cap = strlen(p) + 1, n = 0;
    char *d = (char *)malloc(cap);
    while (*p && *p != '"') {
        if (*p != '\\') { d[n++] = *p++; continue; }
        p++;
        switch (*p) {
        case 'n': d[n++] = '\n'; p++; break;
        case 't': d[n++] = '\t'; p++; break;
        case 'r': d[n++] = '\r'; p++; break;
        case 'b': d[n++] = '\b'; p++; break;
        case 'f': d[n++] = '\f'; p++; break;
        case '/': case '\\': case '"': d[n++] = *p++; break;
        case 'u': {
            int cp = hex4(p + 1);
            if (cp < 0) { free(d); return -1; }
            p += 5;
            if (cp >= 0xD800 && cp < 0xDC00 && p[0] == '\\' && p[1] == 'u') {
                const int lo = hex4(p + 2);
                if (lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; }
            }
            if (cp < 0x80) d[n++] = (char)cp;
            else if (cp < 0x800) { d[n++] = (char)(0xC0 | (cp >> 6)); d[n++] = (char)(0x80 | (cp & 0x3F)); }
            else if (cp < 0x10000) { d[n++] = (char)(0xE0 | (cp >> 12)); d[n++] = (char)(0x80 | ((cp >> 6) & 0x3F)); d[n++] = (char)(0x80 | (cp & 0x3F)); }
            else { d[n++] = (char)(0xF0 | (cp >> 18)); d[n++] = (char)(0x80 | ((cp >> 12) & 0x3F)); d[n++] = (char)(0x80 | ((cp >> 6) & 0x3F)); d[n++] = (char)(0x80 | (cp & 0x3F)); }
            break;
        }
        default: free(d); return -1;
        }
    }
    if (*p != '"') { free(d); return -1; }
    d[n] = 0;
    *out = d;
    *pp = p + 1;
    return 0;
}

/* skip one JSON value (string / object / array / scalar) */
static const char *js_skip(const char *p) {
    p = js_ws(p);
    if (*p == '"') { char *t = NULL; const char *q = p; if (js_str(&q, &t) != 0) return NULL; free(t); return q; }
    if (*p == '{' || *p == '[') {
        int depth = 0;
        for (; *p; ++p) {
            if (*p == '"') { char *t = NULL; const char *q = p; if (js_str(&q, &t) != 0) return NULL; free(t); p = q - 1; }
            else if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') { if (--depth == 0) return p + 1; }
        }
        return NULL;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') p++;
    return p;
}

/* Top-level keys only (string-aware), so a prompt containing '"temp":' cannot be mistaken for a key. */
static int req_parse(const char *line, req_t *r) {
    memset(r, 0, sizeof(*r));
    r->cache = 1;
    const char *p = js_ws(line);
    if (*p != '{') return -1;
    p = js_ws(p + 1);
    while (*p && *p != '}') {
        char *key = NULL;
        if (js_str(&p, &key) != 0) return -1;
        p = js_ws(p);
        if (*p != ':') { free(key); return -1; }
        p = js_ws(p + 1);
        if (strcmp(key, "prompt") == 0) {
            free(r->prompt); r->prompt = NULL;
            if (js_str(&p, &r->prompt) != 0) { free(key); return -1; }
        } else if (strcmp(key, "id") == 0 && *p == '"') {
            free(r->id); r->id = NULL;
            if (js_str(&p, &r->id) != 0) { free(key); return -1; }
        } else if (strcmp(key, "cancel") == 0 && *p == '"') {
            free(r->cancel); r->cancel = NULL;
            if (js_str(&p, &r->cancel) != 0) { free(key); return -1; }
        } else if (strcmp(key, "stop") == 0 && (*p == '"' || *p == '[')) {
            for (int i = 0; i < r->n_stops; ++i) free(r->stops[i]);
            r->n_stops = 0;
            if (*p == '"') {
                char *s1 = NULL;
                if (js_str(&p, &s1) != 0) { free(key); return -1; }
                if (s1[0]) r->stops[r->n_stops++] = s1; else free(s1);
            } else {
                p = js_ws(p + 1);
                while (*p == '"') {
                    char *s1 = NULL;
                    if (js_str(&p, &s1) != 0) { free(key); return -1; }
                    if (s1[0] && r->n_stops < REQ_MAX_STOPS) r->stops[r->n_stops++] = s1; else free(s1);
                    p = js_ws(p);
                    if (*p == ',') p = js_ws(p + 1);
                }
                if (*p != ']') { free(key); return -1; }
                p++;
            }
        } else if (strcmp(key, "cache") == 0) { r->cache = strncmp(p, "false", 5) != 0; p = js_skip(p); }
        else if (strcmp(key, "config") == 0) { r->config = strncmp(p, "true", 4) == 0; p = js_skip(p); }
        else if (strcmp(key, "hmx_batch_min") == 0) { r->hmx_batch_min = atoi(p); p = js_skip(p); }
        else if (strcmp(key, "return_tokens") == 0) { r->return_tokens = strncmp(p, "true", 4) == 0; p = js_skip(p); }
        else if (strcmp(key, "stats") == 0) { r->stats = strncmp(p, "true", 4) == 0; p = js_skip(p); }
        else if (strcmp(key, "kv_flush") == 0) { r->kv_flush = strncmp(p, "true", 4) == 0; p = js_skip(p); }
        else if (strcmp(key, "chat") == 0) { r->chat = strncmp(p, "true", 4) == 0; p = js_skip(p); }
        else if (strcmp(key, "quit") == 0) { r->quit = strncmp(p, "true", 4) == 0; p = js_skip(p); }
        else if (strcmp(key, "max_tokens") == 0) { r->max_tokens = atoi(p); r->has_max = 1; p = js_skip(p); }
        else if (strcmp(key, "temp") == 0 || strcmp(key, "temperature") == 0) { r->temp = atof(p); r->has_temp = 1; p = js_skip(p); }
        else if (strcmp(key, "top_p") == 0) { r->top_p = atof(p); r->has_top_p = 1; p = js_skip(p); }
        else if (strcmp(key, "min_p") == 0) { r->min_p = atof(p); r->has_min_p = 1; p = js_skip(p); }
        else if (strcmp(key, "top_k") == 0) { r->top_k = atoi(p); r->has_top_k = 1; p = js_skip(p); }
        else if (strcmp(key, "repeat_penalty") == 0) { r->repeat_penalty = atof(p); r->has_rep_pen = 1; p = js_skip(p); }
        else if (strcmp(key, "presence_penalty") == 0) { r->presence_penalty = atof(p); r->has_pres_pen = 1; p = js_skip(p); }
        else if (strcmp(key, "repeat_last_n") == 0) { r->repeat_last_n = atoi(p); r->has_rep_last_n = 1; p = js_skip(p); }
        else if (strcmp(key, "seed") == 0) { r->seed = strtoull(p, NULL, 10); r->has_seed = 1; p = js_skip(p); }
        else p = js_skip(p);
        free(key);
        if (!p) return -1;
        p = js_ws(p);
        if (*p == ',') p = js_ws(p + 1);
    }
    return *p == '}' ? 0 : -1;
}

typedef struct { float temp, top_p, min_p, repeat_penalty, presence_penalty; int top_k, repeat_last_n, max_tokens; uint64_t seed; int seed_set; } samp_defaults_t;

static void server_loop(const gen_ctx_t *C, const gguf_model_t *gm, const tokenizer_t *tk, const samp_defaults_t *def, uint64_t *seed_ctr) {
    char *line = NULL;
    size_t lcap = 0;
    g_emit = server_emit;
    while (getline(&line, &lcap, stdin) > 0) {
        if (!js_ws(line)[0]) continue;
        req_t rq;
        if (req_parse(line, &rq) != 0 || (!rq.prompt && !rq.quit)) {
            snprintf(g_cur_id, sizeof(g_cur_id), "%s", rq.id ? rq.id : "");
            req_free(&rq); server_error("bad request: expected a JSON object with a \"prompt\" string"); continue;
        }
        if (rq.quit) { req_free(&rq); break; }
        snprintf(g_cur_id, sizeof(g_cur_id), "%s", rq.id ? rq.id : "");
        sampler_t sp = {
            (float)(rq.has_temp ? rq.temp : def->temp),
            (float)(rq.has_top_p ? rq.top_p : def->top_p),
            (float)(rq.has_min_p ? rq.min_p : def->min_p),
            (float)(rq.has_rep_pen ? rq.repeat_penalty : def->repeat_penalty),
            (float)(rq.has_pres_pen ? rq.presence_penalty : def->presence_penalty),
            rq.has_top_k ? rq.top_k : def->top_k,
            rq.has_rep_last_n ? rq.repeat_last_n : def->repeat_last_n,
            0,
        };
        if (sp.temp < 0.0f) sp.temp = 0.0f;
        if (sp.top_p <= 0.0f || sp.top_p > 1.0f) sp.top_p = 1.0f;
        if (sp.min_p < 0.0f || sp.min_p > 1.0f) sp.min_p = 0.0f;
        if (sp.repeat_penalty <= 0.0f) sp.repeat_penalty = 1.0f;
        unsigned long long seed = rq.has_seed ? rq.seed : (def->seed_set ? def->seed : (*seed_ctr)++);
        sp.rng = seed;
        int max_tokens = rq.has_max ? rq.max_tokens : def->max_tokens;
        if (max_tokens < 1) max_tokens = 1;
        const double t_req = now_ms();
        const int n_prompt = build_prompt_ids(tk, gm, rq.prompt, rq.chat, C->ids, (int)C->max_t);
        req_free(&rq);
        if (n_prompt < 0) { server_error("prompt too long for --ctx"); continue; }
        if (n_prompt == 0) { server_error("empty prompt"); continue; }
        if (n_prompt + max_tokens > (int)C->max_t - 20) max_tokens = (int)C->max_t - 20 - n_prompt;
        if (max_tokens < 1) { char m[160]; snprintf(m, sizeof(m), "prompt too long (%d tokens, --ctx %u)", n_prompt, C->max_t); server_error(m); continue; }
        gen_res_t res;
        g_npend = 0;
        run_generation(C, n_prompt, max_tokens, &sp, &res);
        server_flush_pending();
        const double total_ms = now_ms() - t_req;
        ev_open(g_cur_id, "done");
        fprintf(g_sout, ",\"done\":true,\"prefix_cached_tokens\":0,\"kv_tier\":\"none\",\"prompt_tokens\":%d,\"completion_tokens\":%d,\"ttft_ms\":%.2f,\"decode_tok_s\":%.2f,"
                        "\"total_ms\":%.2f,\"finish_reason\":\"%s\",\"temp\":%g,\"seed\":%llu,\"spec\":\"%s\",\"nan_events\":%d}\n",
                n_prompt, res.n_gen, res.ttft_ms, res.n_gen > 1 && res.dec_ms > 0 ? (res.n_gen - 1) * 1000.0 / res.dec_ms : 0.0, total_ms,
                res.n_gen >= max_tokens ? "length" : "stop", sp.temp, seed, res.spec, *C->nan_events);
        fflush(g_sout);
    }
    free(line);
}

/* ==================== BLOCK PREFIX KV CACHE (HOT RAM + COLD SSD) ==================== */
/*
 * A prompt is cut into fixed blocks of `bt` tokens (default 64). Block b's key is a chain hash
 * H_b = mix(FNV-1a(H_{b-1} | model_fp | tokens[b*bt .. b*bt+bt))), so a key names the WHOLE prefix, not just the
 * block. Every entry also stores its prev-hash and its own bt token ids, which are compared on every hit: a 64-bit
 * collision can therefore never return wrong K/V (it is counted and treated as a miss).
 * Payload = all layers' K and V for those bt tokens as FP16 (graph layout, see hex_graph_kv_export_f16); the live
 * KV cache is FP16-snapped in this mode, so the round trip is lossless.
 * Tiers: hot RAM LRU (--kv-ram-mb) and cold SSD files <dir>/<hash>.kvblk written through by a background thread.
 */
#define KVBLK_MAGIC "HEXKVBK1"
#define KVBLK_VERSION 1u
#define KV_PREFILL_SCHEME 1u   /* bump when the canonical prefill numerics change (invalidates old blocks) */

typedef struct {
    char magic[8];
    uint32_t version, block_tokens, n_layers, kv_dim;
    uint64_t hash, prev, model_fp, data_bytes, data_sum;
} kvblk_hdr_t;
typedef char kvblk_header_must_be_64_bytes[sizeof(kvblk_hdr_t) == 64 ? 1 : -1];

static uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static uint64_t fnv_bytes(uint64_t h, const void *p, size_t n) {
    const unsigned char *b = (const unsigned char *)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}
static uint64_t kv_chain_hash(uint64_t prev, uint64_t model_fp, const int *toks, uint32_t bt) {
    uint64_t h = 1469598103934665603ULL;
    h = fnv_bytes(h, &prev, 8);
    h = fnv_bytes(h, &model_fp, 8);
    h = fnv_bytes(h, toks, (size_t)bt * sizeof(int));
    return mix64(h);
}
/* fast 64-bit word checksum (payload integrity of SSD blocks) */
static uint64_t kv_sum(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h0 = 0x9E3779B97F4A7C15ULL ^ n, h1 = 0xC2B2AE3D27D4EB4FULL;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint64_t w0, w1;
        memcpy(&w0, b + i, 8); memcpy(&w1, b + i + 8, 8);
        h0 = (h0 ^ w0) * 0xff51afd7ed558ccdULL; h0 ^= h0 >> 29;
        h1 = (h1 ^ w1) * 0xc4ceb9fe1a85ec53ULL; h1 ^= h1 >> 31;
    }
    for (; i < n; ++i) h0 = (h0 ^ b[i]) * 0x100000001b3ULL;
    return mix64(h0 ^ mix64(h1));
}

typedef struct kv_ent {
    uint64_t hash, prev;
    int *toks;
    uint16_t *data;
    struct kv_ent *hnext, *lprev, *lnext;
} kv_ent_t;

typedef struct kv_job { uint64_t hash, prev; int *toks; uint16_t *data; struct kv_job *next; } kv_job_t;

typedef struct {
    int on, ssd;
    uint32_t bt, n_layers, kv_dim;
    size_t blk_halves, blk_bytes, cap_bytes, used_bytes;
    uint64_t model_fp;
    char dir[900];
    kv_ent_t **tab; size_t tab_n;
    kv_ent_t *mru, *lru; size_t n_ent;
    /* stats (blocks) */
    uint64_t lookups, ram_hits, ssd_hits, misses, commits, evictions, collisions;
    uint64_t ssd_writes, ssd_write_errs, ssd_load_errs, ssd_dropped, ssd_skipped_exist;
    double ssd_write_ms, ssd_read_ms, import_ms, export_ms;
    /* async SSD writer */
    pthread_t th; int th_on, quit, busy;
    pthread_mutex_t mu; pthread_cond_t cv, idle_cv;
    kv_job_t *qh, *qt; int qn;
} kvcache_t;

static void kvc_path(const kvcache_t *kv, uint64_t hash, char *out, size_t cap) {
    snprintf(out, cap, "%s/%016llx.kvblk", kv->dir, (unsigned long long)hash);
}

static int mkdir_p(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *q = tmp + 1; *q; ++q) {
        if (*q != '/') continue;
        *q = 0;
        if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
        *q = '/';
    }
    return (mkdir(tmp, 0755) != 0 && errno != EEXIST) ? -1 : 0;
}

static int kvc_write_file(kvcache_t *kv, const kv_job_t *j) {
    char path[1024], tmp[1100];
    kvc_path(kv, j->hash, path, sizeof(path));
    if (access(path, F_OK) == 0) { kv->ssd_skipped_exist++; return 0; }
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());
    kvblk_hdr_t h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, KVBLK_MAGIC, 8);
    h.version = KVBLK_VERSION; h.block_tokens = kv->bt; h.n_layers = kv->n_layers; h.kv_dim = kv->kv_dim;
    h.hash = j->hash; h.prev = j->prev; h.model_fp = kv->model_fp; h.data_bytes = kv->blk_bytes;
    h.data_sum = kv_sum(j->data, kv->blk_bytes);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int ok = fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(j->toks, sizeof(int), kv->bt, f) == kv->bt &&
             fwrite(j->data, 1, kv->blk_bytes, f) == kv->blk_bytes;
    ok = (fclose(f) == 0) && ok;
    if (!ok || rename(tmp, path) != 0) { unlink(tmp); return -1; }
    return 0;
}

static void *kvc_writer(void *arg) {
    kvcache_t *kv = (kvcache_t *)arg;
    pthread_mutex_lock(&kv->mu);
    for (;;) {
        while (!kv->qh && !kv->quit) pthread_cond_wait(&kv->cv, &kv->mu);
        if (!kv->qh && kv->quit) break;
        kv_job_t *j = kv->qh;
        kv->qh = j->next;
        if (!kv->qh) kv->qt = NULL;
        kv->qn--;
        kv->busy = 1;
        pthread_mutex_unlock(&kv->mu);
        const double t0 = now_ms();
        const int rc = kvc_write_file(kv, j);
        const double dt = now_ms() - t0;
        free(j->toks); free(j->data); free(j);
        pthread_mutex_lock(&kv->mu);
        kv->busy = 0;
        if (rc) kv->ssd_write_errs++; else { kv->ssd_writes++; kv->ssd_write_ms += dt; }
        if (!kv->qh) pthread_cond_broadcast(&kv->idle_cv);
    }
    pthread_mutex_unlock(&kv->mu);
    return NULL;
}

/* model fingerprint: file size + first/last 4 MiB (GGUF metadata + tensor data) + numerics-relevant run flags */
static uint64_t model_fingerprint(const gguf_model_t *gm, int use_i8, int fb_q8, uint32_t bt) {
    const size_t n = gm->file_size, w = n < (4u << 20) ? n : (4u << 20);
    uint64_t h = mix64(n ^ 0x48455845ULL);
    h = mix64(h ^ kv_sum(gm->base, w));
    h = mix64(h ^ kv_sum(gm->base + n - w, w));
    const uint32_t flags[5] = { (uint32_t)use_i8, (uint32_t)fb_q8, bt, KVBLK_VERSION, KV_PREFILL_SCHEME };
    return mix64(fnv_bytes(h, flags, sizeof(flags)));
}

static int kvc_init(kvcache_t *kv, uint32_t bt, uint32_t n_layers, uint32_t kv_dim, uint32_t ram_mb,
                    const char *dir, uint64_t model_fp) {
    memset(kv, 0, sizeof(*kv));
    kv->bt = bt; kv->n_layers = n_layers; kv->kv_dim = kv_dim; kv->model_fp = model_fp;
    kv->blk_halves = (size_t)n_layers * 2 * bt * kv_dim;
    kv->blk_bytes = kv->blk_halves * sizeof(uint16_t);
    kv->cap_bytes = (size_t)ram_mb << 20;
    kv->tab_n = 4096;
    kv->tab = (kv_ent_t **)calloc(kv->tab_n, sizeof(kv_ent_t *));
    if (!kv->tab) return -1;
    pthread_mutex_init(&kv->mu, NULL);
    pthread_cond_init(&kv->cv, NULL);
    pthread_cond_init(&kv->idle_cv, NULL);
    if (dir && dir[0]) {
        snprintf(kv->dir, sizeof(kv->dir), "%s", dir);
        if (mkdir_p(kv->dir) == 0 && access(kv->dir, W_OK) == 0) {
            kv->ssd = 1;
            if (pthread_create(&kv->th, NULL, kvc_writer, kv) == 0) kv->th_on = 1; else kv->ssd = 0;
        } else {
            fprintf(stderr, "[kv] cannot create/write %s: SSD tier disabled\n", kv->dir);
        }
    }
    kv->on = 1;
    return 0;
}

static void kvc_flush(kvcache_t *kv) {
    if (!kv->th_on) return;
    pthread_mutex_lock(&kv->mu);
    while (kv->qh || kv->busy) pthread_cond_wait(&kv->idle_cv, &kv->mu);
    pthread_mutex_unlock(&kv->mu);
}

static void kvc_shutdown(kvcache_t *kv) {
    if (!kv->on) return;
    if (kv->th_on) {
        pthread_mutex_lock(&kv->mu);
        kv->quit = 1;
        pthread_cond_broadcast(&kv->cv);
        pthread_mutex_unlock(&kv->mu);
        pthread_join(kv->th, NULL);   /* drains the queue: committed blocks survive a clean restart */
        kv->th_on = 0;
    }
    for (kv_ent_t *e = kv->mru; e;) { kv_ent_t *n = e->lnext; free(e->toks); free(e->data); free(e); e = n; }
    free(kv->tab);
    kv->on = 0;
}

static void lru_unlink(kvcache_t *kv, kv_ent_t *e) {
    if (e->lprev) e->lprev->lnext = e->lnext; else kv->mru = e->lnext;
    if (e->lnext) e->lnext->lprev = e->lprev; else kv->lru = e->lprev;
    e->lprev = e->lnext = NULL;
}
static void lru_push_front(kvcache_t *kv, kv_ent_t *e) {
    e->lprev = NULL; e->lnext = kv->mru;
    if (kv->mru) kv->mru->lprev = e;
    kv->mru = e;
    if (!kv->lru) kv->lru = e;
}

static kv_ent_t *kvc_find_ram(kvcache_t *kv, uint64_t hash, uint64_t prev, const int *toks) {
    for (kv_ent_t *e = kv->tab[hash & (kv->tab_n - 1)]; e; e = e->hnext) {
        if (e->hash != hash) continue;
        if (e->prev != prev || memcmp(e->toks, toks, (size_t)kv->bt * sizeof(int)) != 0) { kv->collisions++; return NULL; }
        lru_unlink(kv, e);
        lru_push_front(kv, e);
        return e;
    }
    return NULL;
}

static void kvc_evict_one(kvcache_t *kv) {
    kv_ent_t *e = kv->lru;
    if (!e) return;
    lru_unlink(kv, e);
    kv_ent_t **pp = &kv->tab[e->hash & (kv->tab_n - 1)];
    while (*pp && *pp != e) pp = &(*pp)->hnext;
    if (*pp) *pp = e->hnext;
    kv->used_bytes -= kv->blk_bytes;
    kv->n_ent--;
    kv->evictions++;
    free(e->toks); free(e->data); free(e);
}

/* Takes ownership of data. Returns 1 if inserted, 0 if not kept in RAM (already present / RAM tier too small). */
static int kvc_insert_ram(kvcache_t *kv, uint64_t hash, uint64_t prev, const int *toks, uint16_t *data) {
    for (kv_ent_t *e = kv->tab[hash & (kv->tab_n - 1)]; e; e = e->hnext)
        if (e->hash == hash) { free(data); return 0; }
    if (kv->blk_bytes > kv->cap_bytes) { free(data); return 0; }
    while (kv->used_bytes + kv->blk_bytes > kv->cap_bytes && kv->lru) kvc_evict_one(kv);
    kv_ent_t *e = (kv_ent_t *)calloc(1, sizeof(*e));
    e->toks = (int *)malloc((size_t)kv->bt * sizeof(int));
    if (!e || !e->toks) { free(e ? e->toks : NULL); free(e); free(data); return 0; }
    memcpy(e->toks, toks, (size_t)kv->bt * sizeof(int));
    e->hash = hash; e->prev = prev; e->data = data;
    e->hnext = kv->tab[hash & (kv->tab_n - 1)];
    kv->tab[hash & (kv->tab_n - 1)] = e;
    lru_push_front(kv, e);
    kv->used_bytes += kv->blk_bytes;
    kv->n_ent++;
    return 1;
}

/* Cold tier: validate header, prev-hash, token ids and payload checksum; returns a malloc'd payload or NULL. */
static uint16_t *kvc_ssd_load(kvcache_t *kv, uint64_t hash, uint64_t prev, const int *toks) {
    if (!kv->ssd) return NULL;
    char path[1024];
    kvc_path(kv, hash, path, sizeof(path));
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    const double t0 = now_ms();
    kvblk_hdr_t h;
    int *ft = (int *)malloc((size_t)kv->bt * sizeof(int));
    uint16_t *data = (uint16_t *)malloc(kv->blk_bytes);
    int ok = ft && data && fread(&h, sizeof(h), 1, f) == 1 && memcmp(h.magic, KVBLK_MAGIC, 8) == 0 &&
             h.version == KVBLK_VERSION && h.block_tokens == kv->bt && h.n_layers == kv->n_layers &&
             h.kv_dim == kv->kv_dim && h.hash == hash && h.prev == prev && h.model_fp == kv->model_fp &&
             h.data_bytes == kv->blk_bytes && fread(ft, sizeof(int), kv->bt, f) == kv->bt &&
             memcmp(ft, toks, (size_t)kv->bt * sizeof(int)) == 0 && fread(data, 1, kv->blk_bytes, f) == kv->blk_bytes &&
             kv_sum(data, kv->blk_bytes) == h.data_sum;
    fclose(f);
    free(ft);
    if (!ok) { free(data); kv->ssd_load_errs++; return NULL; }
    kv->ssd_read_ms += now_ms() - t0;
    return data;
}

static void kvc_ssd_enqueue(kvcache_t *kv, uint64_t hash, uint64_t prev, const int *toks, const uint16_t *data) {
    if (!kv->ssd || !kv->th_on) return;
    pthread_mutex_lock(&kv->mu);
    const int full = kv->qn >= 256;   /* bounded queue: at most 256 blocks (~512 MiB for 1B) in flight */
    pthread_mutex_unlock(&kv->mu);
    if (full) { kv->ssd_dropped++; return; }
    kv_job_t *j = (kv_job_t *)calloc(1, sizeof(*j));
    if (!j) return;
    j->toks = (int *)malloc((size_t)kv->bt * sizeof(int));
    j->data = (uint16_t *)malloc(kv->blk_bytes);
    if (!j->toks || !j->data) { free(j->toks); free(j->data); free(j); return; }
    memcpy(j->toks, toks, (size_t)kv->bt * sizeof(int));
    memcpy(j->data, data, kv->blk_bytes);
    j->hash = hash; j->prev = prev;
    pthread_mutex_lock(&kv->mu);
    if (kv->qt) kv->qt->next = j; else kv->qh = j;
    kv->qt = j;
    kv->qn++;
    pthread_cond_signal(&kv->cv);
    pthread_mutex_unlock(&kv->mu);
}

/* ==================== CONTINUOUS-BATCHING STDIO SERVER ==================== */
/*
 * Up to max_batch sequences live in their own KV slots. Every scheduler iteration:
 *   1. drain stdin without blocking (poll) -> new requests are queued / admitted at once, cancels honoured;
 *   2. admit queued requests into free slots: tokenize, restore the longest cached block prefix (RAM, else SSD);
 *   3. run ONE prefill chunk (<= prefill_chunk tokens) of the oldest prefilling sequence (decode keeps flowing);
 *   4. run ONE batched decode step over all decoding sequences: M rows share every weight stream
 *      (M < hmx_batch_min: Oryon multi-row GEMV, bit-identical per row to M=1; M >= hmx_batch_min: Hexagon HMX).
 * Canonical prefill (exactness): linear on HMX for every chunk size, attention always on the CPU kernel, K/V
 * FP16-snapped. Each row's result is then independent of chunking, so a prefix restored from RAM/SSD followed by a
 * suffix prefill is bit-identical to a cold full prefill.
 */
typedef struct {
    int used, state;            /* 1 = prefill, 2 = decode */
    char id[160];
    uint32_t slot;
    int *toks;
    int n_prompt, prefilled, cached, n_gen, max_tokens, cur, use_cache, return_tokens, commit_pending;
    sampler_t sp;
    unsigned long long seed;
    char *stops[REQ_MAX_STOPS]; int n_stops;
    unsigned char *out; size_t out_len, out_cap, emitted;
    double t_arrive, t_admit, t_first, prefill_ms, dec_ms;
    const char *tier;
    int batch_peak, hmx_steps, dec_steps, nan_events;
    uint64_t chain;
} seq_t;

typedef struct { req_t rq; double t_arrive; } pend_t;

typedef struct {
    const gen_ctx_t *C;
    const gguf_model_t *gm;
    const tokenizer_t *tk;
    const samp_defaults_t *def;
    uint64_t *seed_ctr;
    kvcache_t *kv;
    int max_batch, hmx_batch_min, prefill_chunk, moe_block;
    seq_t *seqs;
    pend_t *pend; int npend, pend_cap;
    float *logits;              /* [max_batch][vocab] (sampled rows of a batched step) */
    uint32_t *row_pos, *row_slot;
    /* totals */
    uint64_t n_req, n_done, n_gen_tok, n_steps, n_hmx_steps, n_prefill_tok, n_cached_tok;
    int peak_batch;
    double t_start;
} bsrv_t;

static void bs_json_str(const char *s) {
    fputc('"', g_sout);
    json_write(g_sout, (const unsigned char *)s, strlen(s));
    fputc('"', g_sout);
}

static void bs_error(const char *id, const char *msg) {
    ev_open(id ? id : "", "error");
    fputs(",\"error\":", g_sout);
    bs_json_str(msg);
    fputs("}\n", g_sout);
    fflush(g_sout);
}

static void bs_emit_text(seq_t *q, size_t end, int final) {
    if (end <= q->emitted) return;
    size_t k = end;
    if (!final) k = q->emitted + utf8_complete_len(q->out + q->emitted, end - q->emitted);
    if (k > q->emitted) {
        ev_open(q->id, "delta");
        fputs(",\"text\":\"", g_sout);
        const size_t good = final ? q->emitted + utf8_complete_len(q->out + q->emitted, k - q->emitted) : k;
        json_write(g_sout, q->out + q->emitted, good - q->emitted);
        if (good < k) fputs("\\ufffd", g_sout);   /* incomplete UTF-8 tail at end of generation */
        fputs("\"}\n", g_sout);
        q->emitted = k;
    }
}

static void bs_seq_free(seq_t *q) {
    free(q->toks); free(q->out);
    for (int i = 0; i < q->n_stops; ++i) free(q->stops[i]);
    const uint32_t slot = q->slot;
    memset(q, 0, sizeof(*q));
    q->slot = slot;
}

static void bs_commit(bsrv_t *S, seq_t *q);

static void bs_finish(bsrv_t *S, seq_t *q, const char *reason, const char *stop_seq) {
    bs_emit_text(q, q->out_len, 1);
    fflush(g_sout);
    if (q->commit_pending) bs_commit(S, q);   /* K/V of the prompt is still intact in the slot */
    const double t_end = now_ms();
    const kvcache_t *kv = S->kv;
    ev_open(q->id, "done");
    fprintf(g_sout, ",\"done\":true,\"prompt_tokens\":%d,\"completion_tokens\":%d,\"prefix_cached_tokens\":%d,"
                    "\"kv_tier\":\"%s\",\"prefill_ms\":%.2f,\"queue_ms\":%.2f,\"ttft_ms\":%.2f,\"decode_tok_s\":%.2f,"
                    "\"total_ms\":%.2f,\"finish_reason\":\"%s\",",
            q->n_prompt, q->n_gen, q->cached, q->tier ? q->tier : "none", q->prefill_ms, q->t_admit - q->t_arrive,
            (q->t_first > 0 ? q->t_first : t_end) - q->t_arrive,
            q->n_gen > 1 && q->dec_ms > 0 ? (q->n_gen - 1) * 1000.0 / q->dec_ms : 0.0, t_end - q->t_arrive, reason);
    if (stop_seq) { fputs("\"stop_sequence\":", g_sout); bs_json_str(stop_seq); fputc(',', g_sout); }
    fprintf(g_sout, "\"temp\":%g,\"seed\":%llu,\"spec\":\"none\",\"nan_events\":%d,\"batch_peak\":%d,\"decode_steps\":%d,"
                    "\"hmx_steps\":%d,\"kv_ram_blocks\":%zu",
            q->sp.temp, q->seed, q->nan_events, q->batch_peak, q->dec_steps, q->hmx_steps, kv && kv->on ? kv->n_ent : (size_t)0);
    if (q->return_tokens) {
        fputs(",\"tokens\":[", g_sout);
        for (int i = 0; i < q->n_gen; ++i) fprintf(g_sout, i ? ",%d" : "%d", q->toks[q->n_prompt + i]);
        fputc(']', g_sout);
    }
    fputs("}\n", g_sout);
    fflush(g_sout);
    S->n_done++;
    S->n_gen_tok += (uint64_t)q->n_gen;
    bs_seq_free(q);
}

/* Accept one sampled token; returns 1 if the sequence finished. */
static int bs_accept(bsrv_t *S, seq_t *q, int tok) {
    if (q->t_first <= 0) q->t_first = now_ms();
    if (is_stop_id(S->C, tok)) { bs_finish(S, q, "stop", NULL); return 1; }
    unsigned char b[1024];
    size_t n = 0;
    if (tok >= 0 && (uint32_t)tok < S->gm->n_vocab_tokens) n = tok_bytes(S->tk, S->gm->vocab[tok], b, sizeof(b));
    if (q->out_len + n + 1 > q->out_cap) {
        q->out_cap = (q->out_len + n + 1) * 2 + 256;
        q->out = (unsigned char *)realloc(q->out, q->out_cap);
    }
    memcpy(q->out + q->out_len, b, n);
    q->out_len += n;
    q->toks[q->n_prompt + q->n_gen] = tok;   /* history: prompt ids then generated ids */
    q->n_gen++;
    q->cur = tok;
    /* stop strings: search the not-yet-emitted tail (plus overlap); hold back any suffix that could start one */
    size_t safe = q->out_len;
    for (int i = 0; i < q->n_stops; ++i) {
        const size_t L = strlen(q->stops[i]);
        const size_t from = q->emitted > L ? q->emitted - L : 0;
        if (q->out_len >= L) {
            for (size_t s = from; s + L <= q->out_len; ++s)
                if (memcmp(q->out + s, q->stops[i], L) == 0) {
                    q->out_len = s < q->emitted ? q->emitted : s;
                    bs_finish(S, q, "stop", q->stops[i]);
                    return 1;
                }
        }
        for (size_t k = (L - 1 < q->out_len ? L - 1 : q->out_len); k > 0; --k)
            if (memcmp(q->out + q->out_len - k, q->stops[i], k) == 0) { if (q->out_len - k < safe) safe = q->out_len - k; break; }
    }
    bs_emit_text(q, safe, 0);
    if (q->n_gen >= q->max_tokens) { bs_finish(S, q, "length", NULL); return 1; }
    return 0;
}

/* Token from hidden row: identical to the legacy single-sequence path for greedy and sampled requests. */
static int bs_pick(bsrv_t *S, seq_t *q, const float *hidden) {
    const run_t *R = S->C->R;
    if (!sampler_needs_logits(&q->sp)) return hex_lm_head(R->eng, (hex_lm_type_t)R->lm_type, R->out->data, hidden, R->rows, R->D, NULL);
    hex_lm_head(R->eng, (hex_lm_type_t)R->lm_type, R->out->data, hidden, R->rows, R->D, S->logits);
    return sample_token_hist(S->logits, R->rows, &q->sp, q->toks, q->n_prompt + q->n_gen);
}

static void bs_admit(bsrv_t *S, seq_t *q, pend_t *pd) {
    const gen_ctx_t *C = S->C;
    req_t *rq = &pd->rq;
    const samp_defaults_t *def = S->def;
    const uint32_t slot = q->slot;
    memset(q, 0, sizeof(*q));
    q->slot = slot;
    snprintf(q->id, sizeof(q->id), "%s", rq->id ? rq->id : "");
    q->t_arrive = pd->t_arrive;
    q->t_admit = now_ms();
    q->sp = (sampler_t){
        (float)(rq->has_temp ? rq->temp : def->temp),
        (float)(rq->has_top_p ? rq->top_p : def->top_p),
        (float)(rq->has_min_p ? rq->min_p : def->min_p),
        (float)(rq->has_rep_pen ? rq->repeat_penalty : def->repeat_penalty),
        (float)(rq->has_pres_pen ? rq->presence_penalty : def->presence_penalty),
        rq->has_top_k ? rq->top_k : def->top_k,
        rq->has_rep_last_n ? rq->repeat_last_n : def->repeat_last_n,
        0,
    };
    if (q->sp.temp < 0.0f) q->sp.temp = 0.0f;
    if (q->sp.top_p <= 0.0f || q->sp.top_p > 1.0f) q->sp.top_p = 1.0f;
    if (q->sp.min_p < 0.0f || q->sp.min_p > 1.0f) q->sp.min_p = 0.0f;
    if (q->sp.repeat_penalty <= 0.0f) q->sp.repeat_penalty = 1.0f;
    q->seed = rq->has_seed ? rq->seed : (def->seed_set ? def->seed : (*S->seed_ctr)++);
    q->sp.rng = q->seed;
    q->max_tokens = rq->has_max ? rq->max_tokens : def->max_tokens;
    if (q->max_tokens < 1) q->max_tokens = 1;
    q->use_cache = rq->cache && S->kv && S->kv->on;
    q->return_tokens = rq->return_tokens;
    q->toks = (int *)malloc(C->max_t * sizeof(int));
    const int n_prompt = q->toks ? build_prompt_ids(S->tk, S->gm, rq->prompt, rq->chat, q->toks, (int)C->max_t) : -1;
    for (int i = 0; i < rq->n_stops; ++i) { q->stops[q->n_stops++] = rq->stops[i]; rq->stops[i] = NULL; }
    rq->n_stops = 0;
    char msg[200] = "";
    if (n_prompt < 0) snprintf(msg, sizeof(msg), "prompt too long for --ctx");
    else if (n_prompt == 0) snprintf(msg, sizeof(msg), "empty prompt");
    else {
        if (n_prompt + q->max_tokens > (int)C->max_t - 20) q->max_tokens = (int)C->max_t - 20 - n_prompt;
        if (q->max_tokens < 1) snprintf(msg, sizeof(msg), "prompt too long (%d tokens, --ctx %u)", n_prompt, C->max_t);
    }
    if (msg[0]) { bs_error(q->id, msg); bs_seq_free(q); return; }
    q->used = 1;
    q->state = 1;
    q->n_prompt = n_prompt;
    q->tier = "none";
    S->n_req++;
    /* ---- restore the longest cached block prefix (always leave >= 1 token to prefill for the logits) ---- */
    if (q->use_cache) {
        kvcache_t *kv = S->kv;
        const run_t *R = C->R;
        const uint32_t bt = kv->bt;
        const int nb_max = (n_prompt - 1) / (int)bt;
        uint64_t prev = 0;
        int b = 0, any_ssd = 0;
        kv->lookups++;
        const double t0 = now_ms();
        for (; b < nb_max; ++b) {
            const int *bt_toks = q->toks + (size_t)b * bt;
            const uint64_t h = kv_chain_hash(prev, kv->model_fp, bt_toks, bt);
            kv_ent_t *e = kvc_find_ram(kv, h, prev, bt_toks);
            const uint16_t *data = NULL;
            uint16_t *ssd_data = NULL;
            if (e) { data = e->data; kv->ram_hits++; }
            else if ((ssd_data = kvc_ssd_load(kv, h, prev, bt_toks)) != NULL) { data = ssd_data; kv->ssd_hits++; any_ssd = 1; }
            else { kv->misses++; break; }
            const double ti = now_ms();
            const int rc = hex_graph_kv_import_f16(R->g, q->slot, (uint32_t)b * bt, bt, data);
            kv->import_ms += now_ms() - ti;
            if (ssd_data) kvc_insert_ram(kv, h, prev, bt_toks, ssd_data);   /* promote cold -> hot */
            if (rc != 0) break;
            prev = h;
        }
        q->cached = b * (int)bt;
        q->chain = prev;
        q->prefilled = q->cached;
        q->tier = q->cached == 0 ? "none" : (any_ssd ? "ssd" : "ram");
        q->prefill_ms += now_ms() - t0;   /* restore cost is part of prefill latency */
        S->n_cached_tok += (uint64_t)q->cached;
    }
    ev_open(q->id, "start");
    fprintf(g_sout, ",\"prompt_tokens\":%d,\"prefix_cached_tokens\":%d,\"kv_tier\":\"%s\",\"slot\":%u}\n",
            q->n_prompt, q->cached, q->tier, q->slot);
    fflush(g_sout);
}

static void bs_commit(bsrv_t *S, seq_t *q) {
    kvcache_t *kv = S->kv;
    q->commit_pending = 0;
    if (!q->use_cache || !kv || !kv->on) return;
    const uint32_t bt = kv->bt;
    const int nb = q->n_prompt / (int)bt;   /* only blocks made entirely of prompt tokens (canonical prefill) */
    uint64_t prev = q->chain;
    for (int b = q->cached / (int)bt; b < nb; ++b) {
        const int *bt_toks = q->toks + (size_t)b * bt;
        const uint64_t h = kv_chain_hash(prev, kv->model_fp, bt_toks, bt);
        kv_ent_t *e = kvc_find_ram(kv, h, prev, bt_toks);
        if (!e) {
            uint16_t *data = (uint16_t *)malloc(kv->blk_bytes);
            if (!data) break;
            const double t0 = now_ms();
            hex_graph_kv_export_f16(S->C->R->g, q->slot, (uint32_t)b * bt, bt, data);
            kv->export_ms += now_ms() - t0;
            char path[1024];
            kvc_path(kv, h, path, sizeof(path));
            if (kv->ssd && access(path, F_OK) != 0) kvc_ssd_enqueue(kv, h, prev, bt_toks, data);
            kvc_insert_ram(kv, h, prev, bt_toks, data);
            kv->commits++;
        }
        prev = h;
    }
}

static void bs_prefill_step(bsrv_t *S, seq_t *q) {
    const gen_ctx_t *C = S->C;
    const run_t *R = C->R;
    const uint32_t D = R->D;
    int n = q->n_prompt - q->prefilled;
    if (n > S->prefill_chunk) n = S->prefill_chunk;
    if (S->moe_block) {
        /* Expert placement depends on the number of assigned rows in this chunk.
         * Split at reusable block boundaries on both cold and cached requests. */
        const int left = S->moe_block - q->prefilled % S->moe_block;
        if (n > left) n = left;
    }
    for (int i = 0; i < n; ++i) embed_lookup(R, q->toks[q->prefilled + i], C->x_buf + (size_t)i * D);
    hex_engine_set_hmx_min_m(R->eng, 1);   /* canonical: every prefill row on HMX, whatever the chunk size */
    const double t0 = now_ms();
    const int rc = hex_graph_run_slot(R->g, (uint32_t)n, (uint32_t)q->prefilled, q->slot, R->t_x, C->x_buf, R->t_x, C->y_buf, C->prof);
    q->prefill_ms += now_ms() - t0;
    if (getenv("HEX_PREFILL_PROF") && C->prof)
        fprintf(stderr, "[prefill-prof] slot %u rows %d..%d: total %.2f ms | linear %.2f (dsp %.2f) | attn %.2f | norm %.2f | elem %.2f\n",
                q->slot, q->prefilled, q->prefilled + n, C->prof->total_ms, C->prof->linear_wall_ms, C->prof->linear_dsp_ms,
                C->prof->attn_wall_ms, C->prof->norm_ms, C->prof->elem_ms);
    if (rc != 0) { char m[96]; snprintf(m, sizeof(m), "prefill failed (rc=%d)", rc); bs_error(q->id, m); bs_seq_free(q); return; }
    q->prefilled += n;
    S->n_prefill_tok += (uint64_t)n;
    if (q->prefilled < q->n_prompt) return;
    const float *last = C->y_buf + (size_t)(n - 1) * D;
    if (hidden_has_nan(last, D)) { q->nan_events++; (*C->nan_events)++; }
    /* first token goes out BEFORE the block commit (export + SSD enqueue never delays TTFT) */
    q->state = 2;
    q->commit_pending = 1;
    if (!bs_accept(S, q, bs_pick(S, q, last))) { fflush(g_sout); bs_commit(S, q); }
}

static void bs_decode_step(bsrv_t *S) {
    const gen_ctx_t *C = S->C;
    const run_t *R = C->R;
    const uint32_t D = R->D;
    seq_t *rows[16];
    int M = 0;
    for (int i = 0; i < S->max_batch; ++i)
        if (S->seqs[i].used && S->seqs[i].state == 2) rows[M++] = &S->seqs[i];
    if (!M) return;
    int any_sampled = 0;
    for (int r = 0; r < M; ++r) {
        seq_t *q = rows[r];
        embed_lookup(R, q->cur, C->x_buf + (size_t)r * D);
        S->row_pos[r] = (uint32_t)(q->n_prompt + q->n_gen - 1);
        S->row_slot[r] = q->slot;
        any_sampled |= sampler_needs_logits(&q->sp);
    }
    hex_engine_set_hmx_min_m(R->eng, (uint32_t)S->hmx_batch_min);
    const double t0 = now_ms();
    const int rc = hex_graph_run_batch(R->g, (uint32_t)M, S->row_pos, S->row_slot, R->t_x, C->x_buf, R->t_x, C->y_buf, C->prof);
    int toks[16];
    if (rc == 0) {
        if (M == 1) {
            toks[0] = bs_pick(S, rows[0], C->y_buf);
        } else {
            hex_lm_head_batch_logits(R->eng, (hex_lm_type_t)R->lm_type, R->out->data, C->y_buf, (uint32_t)M, R->rows, D, toks,
                                     any_sampled ? S->logits : NULL);
            for (int r = 0; r < M; ++r)
                if (sampler_needs_logits(&rows[r]->sp))
                    toks[r] = sample_token_hist(S->logits + (size_t)r * R->rows, R->rows, &rows[r]->sp,
                                                rows[r]->toks, rows[r]->n_prompt + rows[r]->n_gen);
        }
    }
    const double dt = now_ms() - t0;
    S->n_steps++;
    if (M >= S->hmx_batch_min) S->n_hmx_steps++;
    if (M > S->peak_batch) S->peak_batch = M;
    for (int r = 0; r < M; ++r) {
        seq_t *q = rows[r];
        if (rc != 0) { char m[96]; snprintf(m, sizeof(m), "decode failed (rc=%d)", rc); bs_error(q->id, m); bs_seq_free(q); continue; }
        if (hidden_has_nan(C->y_buf + (size_t)r * D, D)) { q->nan_events++; (*C->nan_events)++; }
        q->dec_ms += dt;
        q->dec_steps++;
        if (M > q->batch_peak) q->batch_peak = M;
        if (M >= S->hmx_batch_min) q->hmx_steps++;
        bs_accept(S, q, toks[r]);
    }
}

static void bs_stats(bsrv_t *S, const char *id) {
    const kvcache_t *kv = S->kv;
    int active = 0, prefilling = 0;
    for (int i = 0; i < S->max_batch; ++i) if (S->seqs[i].used) { active++; prefilling += S->seqs[i].state == 1; }
    ev_open(id ? id : "", "stats");
    fprintf(g_sout, ",\"active\":%d,\"prefilling\":%d,\"queued\":%d,\"max_batch\":%d,\"hmx_batch_min\":%d,\"requests\":%llu,"
                    "\"completed\":%llu,\"generated_tokens\":%llu,\"decode_steps\":%llu,\"hmx_decode_steps\":%llu,\"peak_batch\":%d,"
                    "\"prefill_tokens\":%llu,\"prefix_cached_tokens\":%llu,\"uptime_s\":%.1f,\"soc_temp_c\":%.1f",
            active, prefilling, S->npend, S->max_batch, S->hmx_batch_min, (unsigned long long)S->n_req, (unsigned long long)S->n_done,
            (unsigned long long)S->n_gen_tok, (unsigned long long)S->n_steps, (unsigned long long)S->n_hmx_steps, S->peak_batch,
            (unsigned long long)S->n_prefill_tok, (unsigned long long)S->n_cached_tok, (now_ms() - S->t_start) / 1000.0, soc_temp_c(0));
    if (kv && kv->on) {
        fprintf(g_sout, ",\"kv\":{\"block_tokens\":%u,\"block_bytes\":%zu,\"ram_blocks\":%zu,\"ram_used_mb\":%.1f,\"ram_cap_mb\":%.1f,"
                        "\"lookups\":%llu,\"ram_hit_blocks\":%llu,\"ssd_hit_blocks\":%llu,\"miss_blocks\":%llu,\"commits\":%llu,"
                        "\"evictions\":%llu,\"collisions\":%llu,\"ssd\":%s,\"ssd_writes\":%llu,\"ssd_write_errs\":%llu,"
                        "\"ssd_load_errs\":%llu,\"ssd_dropped\":%llu,\"ssd_write_ms\":%.1f,\"ssd_read_ms\":%.1f,"
                        "\"import_ms\":%.1f,\"export_ms\":%.1f,\"dir\":",
                kv->bt, kv->blk_bytes, kv->n_ent, kv->used_bytes / 1048576.0, kv->cap_bytes / 1048576.0,
                (unsigned long long)kv->lookups, (unsigned long long)kv->ram_hits, (unsigned long long)kv->ssd_hits,
                (unsigned long long)kv->misses, (unsigned long long)kv->commits, (unsigned long long)kv->evictions,
                (unsigned long long)kv->collisions, kv->ssd ? "true" : "false", (unsigned long long)kv->ssd_writes,
                (unsigned long long)kv->ssd_write_errs, (unsigned long long)kv->ssd_load_errs, (unsigned long long)kv->ssd_dropped,
                kv->ssd_write_ms, kv->ssd_read_ms, kv->import_ms, kv->export_ms);
        bs_json_str(kv->dir);
        fputc('}', g_sout);
    }
    fputs("}\n", g_sout);
    fflush(g_sout);
}

typedef struct { char *buf; size_t len, cap; int eof; } linebuf_t;

/* read whatever is available on fd 0 (waits up to timeout_ms; -1 = block). Returns 1 if bytes arrived. */
static int lb_fill(linebuf_t *lb, int timeout_ms) {
    struct pollfd pf = { 0, POLLIN, 0 };
    const int r = poll(&pf, 1, timeout_ms);
    if (r <= 0) return 0;
    if (lb->len + 65536 + 1 > lb->cap) {
        lb->cap = (lb->len + 65536 + 1) * 2;
        lb->buf = (char *)realloc(lb->buf, lb->cap);
    }
    const ssize_t n = read(0, lb->buf + lb->len, 65536);
    if (n <= 0) { lb->eof = 1; return 0; }
    lb->len += (size_t)n;
    return 1;
}

static char *lb_line(linebuf_t *lb) {
    char *nl = lb->len ? (char *)memchr(lb->buf, '\n', lb->len) : NULL;
    if (!nl) return NULL;
    const size_t n = (size_t)(nl - lb->buf);
    char *line = (char *)malloc(n + 1);
    memcpy(line, lb->buf, n);
    line[n] = 0;
    memmove(lb->buf, nl + 1, lb->len - n - 1);
    lb->len -= n + 1;
    return line;
}

static void batch_server(bsrv_t *S) {
    linebuf_t lb = { NULL, 0, 0, 0 };
    int quit = 0;
    S->t_start = now_ms();
    while (!quit) {
        int busy = S->npend > 0;
        for (int i = 0; i < S->max_batch; ++i) busy |= S->seqs[i].used;
        if (!lb.eof) {
            int tmo = busy ? 0 : -1;
            while (lb_fill(&lb, tmo)) tmo = 0;
        }
        char *line;
        while ((line = lb_line(&lb)) != NULL) {
            if (!js_ws(line)[0]) { free(line); continue; }
            pend_t pd;
            memset(&pd, 0, sizeof(pd));
            pd.t_arrive = now_ms();
            if (req_parse(line, &pd.rq) != 0) { bs_error(pd.rq.id, "bad request: invalid JSON object"); req_free(&pd.rq); free(line); continue; }
            free(line);
            if (pd.rq.quit) { req_free(&pd.rq); quit = 1; break; }
            if (pd.rq.cancel) {
                for (int i = 0; i < S->max_batch; ++i)
                    if (S->seqs[i].used && strcmp(S->seqs[i].id, pd.rq.cancel) == 0) bs_finish(S, &S->seqs[i], "cancelled", NULL);
                for (int i = 0; i < S->npend; ++i)
                    if (S->pend[i].rq.id && strcmp(S->pend[i].rq.id, pd.rq.cancel) == 0) {
                        bs_error(S->pend[i].rq.id, "cancelled");
                        req_free(&S->pend[i].rq);
                        memmove(&S->pend[i], &S->pend[i + 1], (size_t)(S->npend - i - 1) * sizeof(pend_t));
                        S->npend--; i--;
                    }
                req_free(&pd.rq);
                continue;
            }
            if (pd.rq.stats) { bs_stats(S, pd.rq.id); req_free(&pd.rq); continue; }
            if (pd.rq.config) {   /* runtime knobs (A/B measurements inside one process) */
                if (pd.rq.hmx_batch_min >= 2) S->hmx_batch_min = pd.rq.hmx_batch_min;
                ev_open(pd.rq.id ? pd.rq.id : "", "config");
                fprintf(g_sout, ",\"hmx_batch_min\":%d}\n", S->hmx_batch_min);
                fflush(g_sout);
                req_free(&pd.rq);
                continue;
            }
            if (pd.rq.kv_flush) {
                if (S->kv && S->kv->on) kvc_flush(S->kv);
                ev_open(pd.rq.id ? pd.rq.id : "", "kv_flushed");
                fprintf(g_sout, ",\"ssd_writes\":%llu}\n", S->kv && S->kv->on ? (unsigned long long)S->kv->ssd_writes : 0ULL);
                fflush(g_sout);
                req_free(&pd.rq);
                continue;
            }
            if (!pd.rq.prompt) { bs_error(pd.rq.id, "bad request: expected a JSON object with a \"prompt\" string"); req_free(&pd.rq); continue; }
            if (S->npend == S->pend_cap) {
                S->pend_cap = S->pend_cap ? S->pend_cap * 2 : 16;
                S->pend = (pend_t *)realloc(S->pend, (size_t)S->pend_cap * sizeof(pend_t));
            }
            S->pend[S->npend++] = pd;
        }
        if (quit) break;
        busy = S->npend > 0;
        for (int i = 0; i < S->max_batch; ++i) busy |= S->seqs[i].used;
        if (lb.eof && !busy) break;
        /* admit FIFO into free slots */
        for (int i = 0; i < S->max_batch && S->npend > 0; ++i) {
            if (S->seqs[i].used) continue;
            pend_t pd = S->pend[0];
            memmove(&S->pend[0], &S->pend[1], (size_t)(S->npend - 1) * sizeof(pend_t));
            S->npend--;
            bs_admit(S, &S->seqs[i], &pd);
            req_free(&pd.rq);
        }
        /* one prefill chunk for the earliest-admitted prefilling sequence */
        seq_t *pf = NULL;
        for (int i = 0; i < S->max_batch; ++i)
            if (S->seqs[i].used && S->seqs[i].state == 1 && (!pf || S->seqs[i].t_admit < pf->t_admit)) pf = &S->seqs[i];
        if (pf) bs_prefill_step(S, pf);
        bs_decode_step(S);
        fflush(g_sout);
    }
    for (int i = 0; i < S->max_batch; ++i) if (S->seqs[i].used) bs_finish(S, &S->seqs[i], "cancelled", NULL);
    for (int i = 0; i < S->npend; ++i) req_free(&S->pend[i].rq);
    free(lb.buf);
}

/* llama-perplexity compatible: chunks of ctx tokens, chunk[0] := BOS (if the model adds BOS),
 * score positions [ctx/2, ctx-2] against the next token. Returns 0 on success. */
static int eval_ppl(const run_t *r, const char *file, int ctx, int max_chunks, int use_i8, int decode_path) {
    size_t flen = 0;
    char *txt = slurp(file, &flen);
    if (!txt) { fprintf(stderr, "cannot read %s\n", file); return 1; }
    int *toks = (int *)malloc((flen + 16) * sizeof(int));
    int nt = build_prompt_ids(r->tk, r->gm, txt, 0, toks, (int)flen + 16);
    free(txt);
    if (nt < 0) { fprintf(stderr, "tokenization overflow\n"); return 1; }
    printf("PPL corpus: %s (%zu bytes -> %d tokens incl. BOS)\n", file, flen, nt);
    if (nt < 2 * ctx) { fprintf(stderr, "need >= %d tokens for ctx %d (got %d)\n", 2 * ctx, ctx, nt); return 1; }
    int n_chunk = nt / ctx;
    if (max_chunks > 0 && max_chunks < n_chunk) n_chunk = max_chunks;

    const uint32_t D = r->D;
    float *x = (float *)malloc((size_t)ctx * D * sizeof(float));
    float *y = (float *)malloc((size_t)ctx * D * sizeof(float));
    float *logits = (float *)malloc((size_t)r->rows * sizeof(float));
    const int first = ctx / 2;
    double nll = 0.0, nll2 = 0.0;
    long count = 0;
    int nan_events = 0;
    hex_profile_t prof = {0};
    const double t0 = now_ms();
    printf("computing PPL over %d chunks, n_ctx=%d, scoring positions [%d, %d] per chunk (%s)\n",
           n_chunk, ctx, first, ctx - 2, decode_path ? "M=1 decode path" : (use_i8 ? "i8_f16 prefill" : "HMX q4/q8_f16 prefill"));
    for (int c = 0; c < n_chunk; ++c) {
        const int *ct = toks + (size_t)c * ctx;
        for (int j = 0; j < ctx; ++j) {
            const int tok = (j == 0 && r->gm->add_bos && r->gm->bos_id >= 0) ? r->gm->bos_id : ct[j];
            embed_lookup(r, tok, x + (size_t)j * D);
        }
        if (decode_path) { /* diagnostic: token-by-token M=1 (NEON GEMV + CPU attention + KV cache), no HMX */
            for (int j = 0; j < ctx; ++j) {
                int rc = hex_graph_run_pos(r->g, 1, (uint32_t)j, r->t_x, x + (size_t)j * D, r->t_x, y + (size_t)j * D, &prof);
                if (rc != 0) { fprintf(stderr, "graph run failed rc=%d\n", rc); return 1; }
            }
        } else {
            int rc = hex_graph_run_pos(r->g, (uint32_t)ctx, 0, r->t_x, x, r->t_x, y, &prof);
            if (rc != 0) { fprintf(stderr, "graph run failed rc=%d\n", rc); return 1; }
        }
        for (int j = first; j < ctx - 1; ++j) {
            const float *h = y + (size_t)j * D;
            if (hidden_has_nan(h, D)) { nan_events++; continue; }
            hex_lm_head(r->eng, (hex_lm_type_t)r->lm_type, r->out->data, h, r->rows, D, logits);
            float mx = -1e30f;
            int bad = 0;
            for (uint32_t v = 0; v < r->rows; ++v) { if (!isfinite(logits[v])) { bad = 1; break; } if (logits[v] > mx) mx = logits[v]; }
            if (bad) { nan_events++; continue; }
            double s = 0.0;
            for (uint32_t v = 0; v < r->rows; ++v) s += exp((double)logits[v] - (double)mx);
            const int tgt = ct[j + 1];
            const double lp = (double)logits[tgt] - (double)mx - log(s);
            nll += -lp; nll2 += lp * lp; count++;
        }
        printf("[%d]%.4f,", c + 1, exp(nll / (double)count));
        fflush(stdout);
    }
    const double ms = now_ms() - t0;
    const double mean = nll / (double)count;
    double var = nll2 / (double)count - mean * mean;
    double se = var > 0 ? sqrt(var / (double)(count - 1)) * exp(mean) : 0.0;
    printf("\nFinal estimate: PPL = %.4f +/- %.5f\n", exp(mean), se);
    printf("PPL = %.4f | mean_nll = %.6f | scored tokens = %ld | chunks = %d | ctx = %d | mode = %s | %.1f s | NaN events: %d\n",
           exp(mean), mean, count, n_chunk, ctx, decode_path ? "decode(M=1)" : (use_i8 ? "i8_f16" : "q4/q8_f16"), ms / 1000.0, nan_events);
    free(toks); free(x); free(y); free(logits);
    return nan_events ? 3 : 0;
}


static int eagle_load(eagle_t *E, hex_engine_t *eng, const gguf_model_t *eg, const gguf_model_t *tg,
                      const float *tgt_rope_freqs, uint32_t max_t, const char **why) {
    memset(E, 0, sizeof(*E));
    if (strcmp(eg->arch, "eagle3") != 0) { *why = "general.architecture != eagle3"; return -1; }
    if (strcmp(tg->arch, "llama") != 0) { *why = "target is not llama"; return -1; }
    const gguf_tensor_t *fc = gguf_find(eg, "fc.weight"), *tq = gguf_find(eg, "blk.0.attn_q.weight"),
        *tk = gguf_find(eg, "blk.0.attn_k.weight"), *tv = gguf_find(eg, "blk.0.attn_v.weight"),
        *to = gguf_find(eg, "blk.0.attn_output.weight"), *tgt_ = gguf_find(eg, "blk.0.ffn_gate.weight"),
        *tu = gguf_find(eg, "blk.0.ffn_up.weight"), *td = gguf_find(eg, "blk.0.ffn_down.weight"),
        *tout = gguf_find(eg, "output.weight"), *d2t = gguf_find(eg, "d2t"),
        *n_e = gguf_find(eg, "blk.0.attn_norm.weight"), *n_h = gguf_find(eg, "blk.0.attn_norm_2.weight"),
        *n_f = gguf_find(eg, "blk.0.ffn_norm.weight"), *n_o = gguf_find(eg, "output_norm.weight"),
        *rf = gguf_find(eg, "rope_freqs.weight");
    if (!fc || !tq || !tk || !tv || !to || !tgt_ || !tu || !td || !tout || !d2t || !n_e || !n_h || !n_f || !n_o || !rf) {
        *why = "missing EAGLE3 tensor"; return -1;
    }
    if (gguf_find(eg, "token_embd.weight")) { *why = "draft has its own token_embd (shared-embedding variant expected)"; return -1; }
    const gguf_tensor_t *mats[9] = { fc, tq, tk, tv, to, tgt_, tu, td, tout };
    for (int i = 0; i < 9; ++i) if (mats[i]->type != GGML_TYPE_Q4_0) { *why = "EAGLE3 matrices must be Q4_0"; return -1; }
    if (d2t->type != 27 || n_e->type != GGML_TYPE_F32 || n_h->type != GGML_TYPE_F32 || n_f->type != GGML_TYPE_F32 ||
        n_o->type != GGML_TYPE_F32) { *why = "unexpected norm / d2t type"; return -1; }
    const uint32_t d = tg->dim;
    if (eg->dim != d || fc->dims[0] != 3 * d || fc->dims[1] != d || eg->n_heads != tg->n_heads ||
        eg->n_kv_heads != tg->n_kv_heads || eg->head_dim != tg->head_dim || eg->rope_freq_base != tg->rope_freq_base) {
        *why = "EAGLE3 / target dimension mismatch"; return -1;
    }
    E->d = d; E->H = tg->n_heads; E->HKV = tg->n_kv_heads; E->hd = tg->head_dim; E->kv = E->HKV * E->hd;
    E->h = (uint32_t)tgt_->dims[1]; E->dv = (uint32_t)tout->dims[1];
    if (tq->dims[0] != 2 * d || tq->dims[1] != d || tk->dims[0] != 2 * d || tk->dims[1] != E->kv || tv->dims[1] != E->kv ||
        to->dims[0] != d || tgt_->dims[0] != d || tu->dims[1] != E->h || td->dims[0] != E->h || td->dims[1] != d ||
        tout->dims[0] != d || d2t->dims[0] != E->dv) { *why = "EAGLE3 tensor shape mismatch"; return -1; }
    if (eg->n_vocab_tokens != tg->n_vocab_tokens) { *why = "vocab size differs"; return -1; }
    for (uint32_t i = 0; i < tg->n_vocab_tokens; ++i)
        if (strcmp(eg->vocab[i], tg->vocab[i]) != 0) { *why = "vocab strings differ"; return -1; }
    if (!tgt_rope_freqs || memcmp(rf->data, tgt_rope_freqs, (size_t)(E->hd / 2) * 4) != 0) { *why = "rope_freqs differ"; return -1; }
    E->d2t = (const int64_t *)d2t->data;
    for (uint32_t i = 0; i < E->dv; ++i) if (E->d2t[i] < 0 || E->d2t[i] >= (int64_t)tg->n_vocab_tokens) { *why = "d2t out of range"; return -1; }
    for (int i = 0; i < 3; ++i) E->layers[i] = eg->eagle_layers[i];
    E->eps = eg->rms_eps;
    E->embed_norm = (const float *)n_e->data; E->hidden_norm = (const float *)n_h->data;
    E->ffn_norm = (const float *)n_f->data; E->out_norm = (const float *)n_o->data;

    const size_t rb2d = hex_row_bytes(GGML_TYPE_Q4_0, 2 * d);
    uint8_t *qkv = (uint8_t *)keep(malloc((size_t)(d + 2 * E->kv) * rb2d));
    memcpy(qkv, tq->data, (size_t)d * rb2d);
    memcpy(qkv + (size_t)d * rb2d, tk->data, (size_t)E->kv * rb2d);
    memcpy(qkv + (size_t)(d + E->kv) * rb2d, tv->data, (size_t)E->kv * rb2d);
    uint8_t *kvm = (uint8_t *)keep(malloc((size_t)(2 * E->kv) * rb2d));
    memcpy(kvm, tk->data, (size_t)E->kv * rb2d);
    memcpy(kvm + (size_t)E->kv * rb2d, tv->data, (size_t)E->kv * rb2d);
    const size_t rbd = hex_row_bytes(GGML_TYPE_Q4_0, d);
    uint8_t *gu = (uint8_t *)keep(malloc((size_t)(2 * E->h) * rbd));
    memcpy(gu, tgt_->data, (size_t)E->h * rbd);
    memcpy(gu + (size_t)E->h * rbd, tu->data, (size_t)E->h * rbd);
    E->w_fc = hex_register_weight_q4_0_cpu(eng, fc->data, d, 3 * d);
    E->w_qkv = hex_register_weight_q4_0_cpu(eng, qkv, d + 2 * E->kv, 2 * d);
    E->w_kv = hex_register_weight_q4_0_cpu(eng, kvm, 2 * E->kv, 2 * d);
    E->w_o = hex_register_weight_q4_0_cpu(eng, to->data, d, d);
    E->w_gu = hex_register_weight_q4_0_cpu(eng, gu, 2 * E->h, d);
    E->w_down = hex_register_weight_q4_0_cpu(eng, td->data, d, E->h);
    E->w_out = hex_register_weight_q4_0_cpu(eng, tout->data, E->dv, d);
    if (E->w_fc < 0 || E->w_qkv < 0 || E->w_kv < 0 || E->w_o < 0 || E->w_gu < 0 || E->w_down < 0 || E->w_out < 0) {
        *why = "weight registration failed"; return -1;
    }
    E->feat = (float *)calloc((size_t)max_t * 3 * d, sizeof(float));
    E->kk = (float *)calloc((size_t)max_t * E->kv, sizeof(float));
    E->vv = (float *)calloc((size_t)max_t * E->kv, sizeof(float));
    const uint32_t half = E->hd / 2;
    E->rcos = (float *)malloc((size_t)max_t * half * sizeof(float));
    E->rsin = (float *)malloc((size_t)max_t * half * sizeof(float));
    for (uint32_t i = 0; i < half; ++i) {
        float freq = powf(tg->rope_freq_base, -2.0f * (float)i / (float)E->hd) / tgt_rope_freqs[i];
        for (uint32_t pp = 0; pp < max_t; ++pp) {
            E->rcos[(size_t)pp * half + i] = cosf((float)pp * freq);
            E->rsin[(size_t)pp * half + i] = sinf((float)pp * freq);
        }
    }
    E->s_x = (float *)calloc(d, 4); E->s_in = (float *)calloc(2 * d, 4); E->s_qkv = (float *)calloc(d + 2 * E->kv, 4);
    E->s_att = (float *)calloc(d, 4); E->s_xb = (float *)calloc(d, 4); E->s_xn = (float *)calloc(d, 4);
    E->s_gu = (float *)calloc(2 * E->h, 4); E->s_hb = (float *)calloc(E->h, 4); E->s_logit = (float *)calloc(E->dv, 4);
    E->s_fc = (float *)calloc(16 * (size_t)d, 4); E->s_embed = (float *)calloc(d, 4);
    for (int s = 0; s < 3; ++s) E->cap[s] = (float *)calloc((size_t)max_t * d, 4);
    E->ok = 1;
    return 0;
}

static void moe_bench_row(const char *name, unsigned tokens, const hex_profile_t *p, double lm) {
    const double attn = p->attn_wall_ms + p->attn_proj_ms;
    printf("%s | TOTAL=%.3f ms (%.3f tok/s) | attn=%.3f router=%.3f moe_ffn=%.3f lm_head=%.3f "
           "other=%.3f ms | moe_stage=%.3f moe_dsp=%.3f ms | CPU rows=%llu HMX rows=%llu HMX groups=%llu op17=%llu\n",
           name, p->total_ms + lm, tokens * 1000.0 / (p->total_ms + lm),
           attn, p->router_ms, p->moe_ffn_ms, lm, p->total_ms - attn - p->router_ms - p->moe_ffn_ms,
           p->moe_stage_ms, p->moe_dsp_ms, (unsigned long long)p->moe_cpu_rows,
           (unsigned long long)p->moe_hmx_rows, (unsigned long long)p->moe_hmx_groups,
           (unsigned long long)p->flash_hmx_calls);
}

static void moe_bench_add(hex_profile_t *sum, const hex_profile_t *p) {
    sum->total_ms += p->total_ms;
    sum->attn_proj_ms += p->attn_proj_ms;
    sum->attn_wall_ms += p->attn_wall_ms;
    sum->router_ms += p->router_ms;
    sum->moe_ffn_ms += p->moe_ffn_ms;
    sum->moe_stage_ms += p->moe_stage_ms;
    sum->moe_dsp_ms += p->moe_dsp_ms;
    sum->moe_cpu_rows += p->moe_cpu_rows;
    sum->moe_hmx_rows += p->moe_hmx_rows;
    sum->moe_hmx_groups += p->moe_hmx_groups;
    sum->flash_hmx_calls += p->flash_hmx_calls;
}

static double bench_head(const run_t *r, const float *hidden, int *argmax) {
    const double start = now_ms();
    *argmax = hex_lm_head(r->eng, (hex_lm_type_t)r->lm_type, r->out->data, hidden, r->rows, r->D, NULL);
    return now_ms() - start;
}

static int bench_moe(const run_t *r, int reps, float *x, float *y) {
    const uint32_t d = r->D;
    const uint32_t sizes[] = {128, 256, 512};
    const double temp_start = soc_temp_c(0);
    double peak = temp_start;
    int nan = 0;
    int tok;
    hex_profile_t p;
    /* Use the same random-token workload as llama-bench, with a fixed initial seed. */
    srand(1);
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
        const uint32_t n = sizes[i];
        double best_ms = INFINITY, best_lm = 0;
        hex_profile_t best = {0};
        for (int rep = 0; rep <= reps; ++rep) {
            const double start = now_ms();
            for (uint32_t j = 0; j < n; ++j) {
                tok = j == 0 && r->gm->add_bos ? r->gm->bos_id : rand() % (int)r->gm->n_vocab_tokens;
                embed_lookup(r, tok, x + (size_t)j * d);
            }
            if (hex_graph_run(r->g, n, r->t_x, x, r->t_x, y, &p)) return 1;
            const double lm = bench_head(r, y + (size_t)(n - 1) * d, &tok);
            p.total_ms = now_ms() - start - lm;
            if (hidden_has_nan(y, (size_t)n * d) || tok < 0) ++nan;
            if (rep && p.total_ms + lm < best_ms) {
                best_ms = p.total_ms + lm;
                best = p;
                best_lm = lm;
            }
            peak = fmax(peak, soc_temp_c(0));
        }
        char name[16];
        snprintf(name, sizeof(name), "pp%u", n);
        moe_bench_row(name, n, &best, best_lm);
    }

    double best_ms = INFINITY, best_lm = 0;
    char best_ids[256] = "";
    hex_profile_t best = {0};
    /* Reset the random stream for each decode repetition so placement changes see the same experts. */
    for (int rep = 0; rep <= reps; ++rep) {
        srand(1);
        double lm = 0;
        hex_profile_t sum = {0};
        uint64_t hash = UINT64_C(14695981039346656037);
        for (uint32_t j = 0; j < 64; ++j) {
            const double start = now_ms();
            tok = j == 0 && r->gm->add_bos ? r->gm->bos_id : rand() % (int)r->gm->n_vocab_tokens;
            embed_lookup(r, tok, x);
            if (hex_graph_run_pos(r->g, 1, j, r->t_x, x, r->t_x, y, &p)) return 1;
            const double head = bench_head(r, y, &tok);
            p.total_ms = now_ms() - start - head;
            moe_bench_add(&sum, &p);
            lm += head;
            if (hidden_has_nan(y, d) || tok < 0) ++nan;
            hash = (hash ^ (uint32_t)tok) * UINT64_C(1099511628211);
        }
        if (rep && sum.total_ms + lm < best_ms) {
            best_ms = sum.total_ms + lm;
            best = sum;
            best_lm = lm;
            snprintf(best_ids, sizeof(best_ids), "%016llx", (unsigned long long)hash);
        }
        peak = fmax(peak, soc_temp_c(0));
    }
    moe_bench_row("tg64", 64, &best, best_lm);
    printf("tg64 argmax hash=%s\n", best_ids);

    enum { PREFIX = 128, BATCH = 8 };
    srand(1);
    for (int j = 0; j < PREFIX; ++j) embed_lookup(r, rand() % (int)r->gm->n_vocab_tokens, x + (size_t)j * d);
    if (hex_graph_run(r->g, PREFIX, r->t_x, x, r->t_x, y, NULL)) return 1;
    for (int j = 0; j < BATCH; ++j) embed_lookup(r, rand() % (int)r->gm->n_vocab_tokens, x + (size_t)j * d);
    int seq[BATCH], batch[BATCH];
    for (int j = 0; j < BATCH; ++j) {
        if (hex_graph_run_pos(r->g, 1, PREFIX + j, r->t_x, x + (size_t)j * d, r->t_x, y, NULL))
            return 1;
        bench_head(r, y, &seq[j]);
    }
    const uint32_t original_min = hex_engine_get_hmx_min_m(r->eng);
    if (original_min > BATCH) hex_engine_set_hmx_min_m(r->eng, BATCH);
    if (hex_graph_run_pos(r->g, BATCH, PREFIX, r->t_x, x, r->t_x, y, &p)) return 1;
    const double start = now_ms();
    if (hex_lm_head_batch(r->eng, (hex_lm_type_t)r->lm_type, r->out->data, y, BATCH, r->rows, d, batch))
        return 1;
    const double batch_lm = now_ms() - start;
    hex_engine_set_hmx_min_m(r->eng, original_min);
    if (hidden_has_nan(y, (size_t)BATCH * d)) ++nan;
    moe_bench_row("verify8", BATCH, &p, batch_lm);
    unsigned matches = 0;
    for (unsigned i = 0; i < BATCH; ++i) matches += seq[i] == batch[i];
    printf("verify8 greedy parity=%u/%u | NaN events: %d\n", matches, BATCH, nan);
    const double temp_end = soc_temp_c(0);
    printf("SoC temp start %.1f / sampled peak %.1f / end %.1f C\n", temp_start, fmax(peak, temp_end), temp_end);
    return nan ? 3 : 0;
}

int main(int argc, char **argv) {
    const char *path = "./models/Llama-3.2-1B-Instruct-Q4_0.gguf";
    const char *prompt = NULL, *plan_path = NULL, *ppl_file = NULL;
    int n_threads = 12, use_i8 = 0, max_tokens = 48, do_bench = 0, chat = 0, reps = 5;
    const char *eagle_path = NULL, *prompt_file = NULL;
    int spec_ngram = 0, spec_k = 0, ngram_nmax = 4, ngram_nmin = 3, hmx_min_m = 16, verify_bench = 0, no_plain = 0, spec_reps = 1;
    int threads_set = 0, i8_set = 0, no_plan = 0, tokenize_only = 0, ppl_ctx = 512, ppl_chunks = 0, fb_q8 = 1, ppl_decode = 0;
    int ctx_n = 2048, stdio_server = 0, top_k = 40, repeat_last_n = 64, seed_set = 0, max_tokens_set = 0;
    int max_batch = 8, hmx_batch_min = 6, kv_ram_mb = 256, kv_block = 64, prefill_chunk = 512, no_kv_cache = 0, no_kv_ssd = 0;
    const char *power_mode_str = "burst";
    int use_fwht = 0, force_cpu = 0;
    int moe_hmx_min = 8;
    const char *kv_dir_arg = NULL;
    float temp = 0.0f, top_p = 0.95f, min_p = 0.0f, repeat_penalty = 1.0f, presence_penalty = 0.0f;
    unsigned long long seed_v = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) { n_threads = atoi(argv[++i]); threads_set = 1; }
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) { max_tokens = atoi(argv[++i]); max_tokens_set = 1; }
        else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--plan") == 0 && i + 1 < argc) plan_path = argv[++i];
        else if (strcmp(argv[i], "--eval-ppl") == 0 && i + 1 < argc) ppl_file = argv[++i];
        else if (strcmp(argv[i], "--ppl-ctx") == 0 && i + 1 < argc) ppl_ctx = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ppl-chunks") == 0 && i + 1 < argc) ppl_chunks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--fallback") == 0 && i + 1 < argc) { const char *v = argv[++i]; fb_q8 = strcmp(v, "q8") == 0; }
        else if (strcmp(argv[i], "--i8") == 0) { use_i8 = 1; i8_set = 1; }
        else if (strcmp(argv[i], "--no-i8") == 0) { use_i8 = 0; i8_set = 1; }
        else if (strcmp(argv[i], "--ppl-decode") == 0) ppl_decode = 1;
        else if (strcmp(argv[i], "--no-plan") == 0) no_plan = 1;
        else if (strcmp(argv[i], "--tokenize-only") == 0) tokenize_only = 1;
        else if (strcmp(argv[i], "--chat") == 0) chat = 1;
        else if (strcmp(argv[i], "--bench") == 0) do_bench = 1;
        else if (strcmp(argv[i], "--spec-ngram") == 0) {
            spec_ngram = 1;
            if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) spec_k = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--spec-k") == 0 && i + 1 < argc) spec_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ngram-max") == 0 && i + 1 < argc) ngram_nmax = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ngram-min") == 0 && i + 1 < argc) ngram_nmin = atoi(argv[++i]);
        else if (strcmp(argv[i], "--draft-eagle3") == 0 && i + 1 < argc) eagle_path = argv[++i];
        else if (strcmp(argv[i], "--hmx-min-m") == 0 && i + 1 < argc) hmx_min_m = atoi(argv[++i]);
        else if (strcmp(argv[i], "--moe-hmx-min") == 0 && i + 1 < argc) moe_hmx_min = atoi(argv[++i]);
        else if (strcmp(argv[i], "--verify") == 0 && i + 1 < argc) { const char *v = argv[++i]; hmx_min_m = strcmp(v, "hmx") == 0 ? 2 : 17; }
        else if (strcmp(argv[i], "--verify-bench") == 0) verify_bench = 1;
        else if (strcmp(argv[i], "--no-plain") == 0) no_plain = 1;
        else if (strcmp(argv[i], "--spec-reps") == 0 && i + 1 < argc) spec_reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) ctx_n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) top_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) min_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) repeat_penalty = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) presence_penalty = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--repeat-last-n") == 0 && i + 1 < argc) repeat_last_n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) { seed_v = strtoull(argv[++i], NULL, 10); seed_set = 1; }
        else if (strcmp(argv[i], "--cpu") == 0) force_cpu = 1;
        else if (strcmp(argv[i], "--stdio-server") == 0) stdio_server = 1;
        else if (strcmp(argv[i], "--max-batch") == 0 && i + 1 < argc) max_batch = atoi(argv[++i]);
        else if (strcmp(argv[i], "--hmx-batch-min") == 0 && i + 1 < argc) hmx_batch_min = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kv-ram-mb") == 0 && i + 1 < argc) kv_ram_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kv-cache-dir") == 0 && i + 1 < argc) kv_dir_arg = argv[++i];
        else if (strcmp(argv[i], "--kv-block") == 0 && i + 1 < argc) kv_block = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-chunk") == 0 && i + 1 < argc) prefill_chunk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--power-mode") == 0 && i + 1 < argc) power_mode_str = argv[++i];
        else if (strcmp(argv[i], "--hex-mm-fwht") == 0) use_fwht = 1;
        else if (strcmp(argv[i], "--no-kv-cache") == 0) no_kv_cache = 1;
        else if (strcmp(argv[i], "--no-kv-ssd") == 0) no_kv_ssd = 1;
        else if (argv[i][0] == '-') { usage(argv[0]); return 2; }
        else path = argv[i];
    }
    if (prompt_file) {
        size_t pl = 0;
        char *pt = slurp(prompt_file, &pl);
        if (!pt) { fprintf(stderr, "cannot read %s\n", prompt_file); return 1; }
        while (pl && (pt[pl - 1] == '\n')) pt[--pl] = 0;
        prompt = pt;
    }
    if (do_bench && (reps < 1 || ctx_n < 512)) { fprintf(stderr, "--bench needs --reps >= 1 and --ctx >= 512\n"); return 2; }
    if (moe_hmx_min < 2) { fprintf(stderr, "--moe-hmx-min must be at least 2\n"); return 2; }
    if (ctx_n < 64 || ctx_n > (int)HEX_MAX_CTX) { fprintf(stderr, "--ctx must be in [64, %u]\n", HEX_MAX_CTX); return 2; }
    if (max_batch < 1 || max_batch > 16) { fprintf(stderr, "--max-batch must be in [1, 16]\n"); return 2; }
    if (hmx_batch_min < 2) hmx_batch_min = 2;
    if (kv_block < 16 || kv_block > 1024 || (kv_block & (kv_block - 1))) { fprintf(stderr, "--kv-block must be a power of 2 in [16, 1024]\n"); return 2; }
    if (prefill_chunk < 16) prefill_chunk = 16;
    if (kv_ram_mb < 0) kv_ram_mb = 0;
    if (temp < 0.0f) { fprintf(stderr, "--temp must be >= 0\n"); return 2; }
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    FILE *sout = NULL;
    if (stdio_server) {   /* all human-readable logging goes to stderr; stdout carries only JSON event lines */
        fflush(stdout);
        const int fd = dup(1);
        if (fd < 0 || dup2(2, 1) < 0) { fprintf(stderr, "cannot redirect stdout\n"); return 1; }
        sout = fdopen(fd, "w");
        g_sout = sout;
        prompt = NULL; do_bench = 0; ppl_file = NULL; verify_bench = 0;
    }
    if (!prompt && !do_bench && !ppl_file && !verify_bench && !stdio_server) prompt = "The capital of France is";
    if (tokenize_only && !prompt) { fprintf(stderr, "--tokenize-only needs --prompt TEXT\n"); return 2; }

    double t_load0 = now_ms();
    gguf_model_t gm;
    if (gguf_load(path, &gm) != 0) { fprintf(stderr, "Failed to load %s\n", path); return 1; }
    const int is_olmoe = !strcmp(gm.arch, "olmoe");
    const int is_mixtral = !strcmp(gm.arch, "mixtral");
    const int is_moe = gm.n_experts || is_olmoe || is_mixtral ||
                       !strcmp(gm.arch, "qwen3moe") || !strcmp(gm.arch, "qwen2moe");
    const int neox = qwen_chat(gm.arch) || is_olmoe;
    if (!neox && !is_mixtral && strcmp(gm.arch, "llama") != 0) {
        fprintf(stderr, "unsupported general.architecture '%s'\n", gm.arch);
        return 1;
    }
    const int spm = is_moe && !strcmp(gm.tokenizer_model, "llama");
    if (!gm.vocab || (spm ? (!gm.scores || gm.n_scores != gm.n_vocab_tokens) : !gm.merges)) {
        fprintf(stderr, "model has no supported BPE vocabulary\n");
        return 1;
    }

    tokenizer_t tk;
    tok_init(&tk, &gm);

    /* ---- tokenizer parity tool: no weights, no engine ---- */
    if (tokenize_only) {
        int *ids = (int *)malloc(((strlen(prompt) + 600) * 2) * sizeof(int));
        const int n = build_prompt_ids(&tk, &gm, prompt, chat, ids, (int)((strlen(prompt) + 600) * 2));
        if (n < 0) { fprintf(stderr, "tokenization overflow\n"); return 1; }
        for (int i = 0; i < n; ++i) printf(i ? " %d" : "%d", ids[i]);
        printf("\n");
        free(ids);
        return 0;
    }

    if (prompt && !*prompt && !chat && !gm.add_bos) {
        fprintf(stderr, "empty prompt\n");
        return 1;
    }

    /* ---- Tuning plan: explicit --plan always applies; otherwise auto-detect (matching model only) ---- */
    plan_t plan;
    memset(&plan, 0, sizeof(plan));
    char plan_note[1700] = "none (no plan found / --no-plan)";
    if (!no_plan) {
        int prc = -1;
        int explicit_plan = plan_path != NULL;
        if (explicit_plan) prc = plan_load(plan_path, path, &plan);
        else prc = plan_autodetect(path, &plan);
        if (prc == 0) {
            if (!threads_set) n_threads = plan.threads;
            if (!i8_set) use_i8 = plan.i8;
            snprintf(plan_note, sizeof(plan_note), "%s (%s) winner threads=%d mode=%s%s -> using %dT %s [%s%s%s]",
                     plan.path, explicit_plan ? "explicit" : "auto-detected", plan.threads, plan.mode,
                     plan.model_match ? "" : " (WARNING: plan model differs from loaded model)",
                     n_threads, use_i8 ? "i8_f16" : "q4/q8_f16",
                     threads_set ? "--threads override" : "threads from plan", i8_set ? ", --i8/--no-i8 override" : ", mode from plan", "");
        } else if (explicit_plan) {
            fprintf(stderr, "failed to load plan %s (rc=%d)\n", plan_path, prc);
            return 1;
        }
    }
    printf("[plan] %s\n", plan_note);

    printf("Loaded GGUF: %s (arch=%s, %uL, d=%u, ff=%u, H=%u/%u, hd=%u, vocab=%u, merges=%llu, rope=%.0f, %s-RoPE, threads=%d, prefill=%s)\n",
           path, gm.arch, gm.n_layers, gm.dim, gm.ff, gm.n_heads, gm.n_kv_heads, gm.head_dim, gm.n_vocab_tokens,
           (unsigned long long)gm.n_merges, gm.rope_freq_base, neox ? "NeoX" : "adjacent-pair",
           n_threads, use_i8 ? "i8_f16(82T)" : "HMX Q4/Q8->F16");

    const uint32_t D = gm.dim, FF = is_moe ? gm.expert_ff : gm.ff, H = gm.n_heads, HKV = gm.n_kv_heads, HD = gm.head_dim;
    const uint32_t Q_D = H * HD, KV_D = HKV * HD;
    if (!gm.n_layers || !D || !FF || !H || !HKV || (H % HKV) || !HD || HD % 32 ||
        (is_moe && (!gm.n_experts_used || gm.n_experts_used > gm.n_experts || gm.n_experts > 1024))) {
        fprintf(stderr, "unsupported/missing model hyper-parameters\n");
        return 1;
    }
    if (is_moe) printf("MoE: %u experts, top-%u, expert ff=%u, shared ff=%u, hmx min=%d\n",
                       gm.n_experts, gm.n_experts_used, FF, gm.shared_ff, moe_hmx_min);
    uint32_t MAX_T = (uint32_t)ctx_n;
    if (ppl_file && (uint32_t)ppl_ctx > HEX_MAX_CTX) { fprintf(stderr, "--ppl-ctx must be <= %u\n", HEX_MAX_CTX); return 1; }
    if (ppl_file && (uint32_t)ppl_ctx > MAX_T) MAX_T = (uint32_t)ppl_ctx;

    const gguf_tensor_t *t_emb = gguf_find(&gm, "token_embd.weight");
    const gguf_tensor_t *t_out = gguf_find(&gm, "output.weight");
    const gguf_tensor_t *t_rf  = gguf_find(&gm, "rope_freqs.weight");
    const gguf_tensor_t *t_on  = gguf_find(&gm, "output_norm.weight");
    if (!t_out) t_out = t_emb; /* tied embeddings */
    if (!t_emb || !t_on || !hex_row_bytes(t_emb->type, D)) { fprintf(stderr, "unsupported embedding type / layout\n"); return 1; }
    gguf_tensor_t lm_alt;
    if (lm_type_of(t_out->type) < 0 && t_out->dims[0] == D && (t_out->dims[1] > 0) &&
        (t_out->type == GGML_TYPE_Q4_K || t_out->type == GGML_TYPE_Q5_K || t_out->type == GGML_TYPE_Q4_0 ||
         t_out->type == GGML_TYPE_Q4_1 || t_out->type == GGML_TYPE_F32)) {
        const double tq = now_ms();
        const char *from = hex_type_name(t_out->type);
        if (lm_requant_q8_0(t_out, &lm_alt, n_threads) != 0) { fprintf(stderr, "LM-head %s -> Q8_0 re-quant failed\n", from); return 1; }
        printf("LM head %s [%llu x %llu] re-quantized to Q8_0 for the NEON/parallel head in %.0f ms\n", from,
               (unsigned long long)t_out->dims[1], (unsigned long long)t_out->dims[0], now_ms() - tq);
        t_out = &lm_alt;
    }
    const int lm_type = lm_type_of(t_out->type);
    if (lm_type < 0 || t_out->dims[0] != D) {
        fprintf(stderr, "unsupported LM-head type %s (supported: Q6_K, Q8_0, F16; Q4_K/Q5_K/Q4_0/Q4_1/F32 via Q8_0 re-quant)\n", hex_type_name(t_out->type));
        return 1;
    }
    const uint32_t lm_rows = (uint32_t)t_out->dims[1];
    if (t_on->type != GGML_TYPE_F32) { fprintf(stderr, "output_norm must be F32\n"); return 1; }
    const float *rope_freqs = (t_rf && t_rf->type == GGML_TYPE_F32) ? (const float *)t_rf->data : NULL;

    /* tensor type histogram + arena sizing */
    int n_q4 = 0, n_q41 = 0, n_q8 = 0, n_other = 0;
    double arena_bytes = 0.0;
    for (uint32_t l = 0; l < gm.n_layers; ++l) {
        static const char *nm[7] = { "blk.%u.attn_q.weight", "blk.%u.attn_k.weight", "blk.%u.attn_v.weight",
                                     "blk.%u.attn_output.weight", "blk.%u.ffn_gate.weight", "blk.%u.ffn_up.weight",
                                     "blk.%u.ffn_down.weight" };
        for (int i = 0; i < (is_moe ? 4 : 7); ++i) {
            const gguf_tensor_t *t = gguf_findf(&gm, nm[i], l);
            if (!t) { fprintf(stderr, "missing tensor %s (layer %u)\n", nm[i], l); return 1; }
            {
                double bpp_t;
                if (use_i8) bpp_t = 1.0;
                else if (t->type == GGML_TYPE_Q4_0) bpp_t = 0.625;
                else if (t->type == GGML_TYPE_Q8_0) bpp_t = 1.125;
                else bpp_t = fb_q8 ? 1.125 : 0.625;
                arena_bytes += (double)t->dims[0] * (double)t->dims[1] * bpp_t;
            }
            if (t->type == GGML_TYPE_Q4_0) n_q4++;
            else if (t->type == GGML_TYPE_Q4_1) n_q41++;
            else if (t->type == GGML_TYPE_Q8_0) n_q8++;
            else n_other++;
        }
    }
    printf("Layer matrices: Q4_0 x%d, Q4_1 x%d, Q8_0 x%d, other x%d | embd=%s lm_head=%s%s | fallback re-quant -> %s\n",
           n_q4, n_q41, n_q8, n_other, hex_type_name(t_emb->type), hex_type_name(t_out->type),
           t_out == t_emb ? " (tied)" : "", use_i8 ? "I8" : (fb_q8 ? "Q8_F16" : "Q4_F16"));

    uint32_t weights_mb = (uint32_t)(arena_bytes / (1024.0 * 1024.0) * 1.02) + 64 + 32;
    printf("HMX weight arena: %u MiB\n", weights_mb);

    hexrt_power_mode_t pmode = HEXRT_POWER_BURST;
    if (hexrt_parse_power_mode(power_mode_str, &pmode) != 0) {
        fprintf(stderr, "invalid --power-mode '%s' (expected low_power_saver..balanced..burst)\n", power_mode_str);
        return 1;
    }
    hexrt_set_power_mode(pmode);
    (void)use_fwht;

    uint32_t ws_mb = 64;
    hex_engine_t *eng = NULL;
    if (force_cpu) {
        eng = hex_engine_create(0, ws_mb, n_threads);
    } else {
        while (ws_mb >= 16) {
            eng = hex_engine_create(weights_mb, ws_mb, n_threads);
            if (eng) break;
            if (ws_mb == 16) break;
            fprintf(stderr, "[hexengine] NPU workspace %u MiB failed; halving workspace & prefill-chunk (%d -> %d)\n",
                    ws_mb, prefill_chunk, prefill_chunk > 32 ? prefill_chunk / 2 : 16);
            ws_mb /= 2;
            if (prefill_chunk > 32) prefill_chunk /= 2;
        }
    }
    if (!eng) { fprintf(stderr, "hex_engine_create failed\n"); return 1; }
    if (hex_engine_is_cpu_only(eng))
        printf("[hexengine] running in portable CPU NEON mode (%dT, no Hexagon NPU)\n", n_threads);
    hex_engine_set_hmx_min_m(eng, (uint32_t)hmx_min_m);
    hex_engine_set_moe_hmx_min(eng, (uint32_t)moe_hmx_min);
    hex_graph_t *g = hex_graph_create(eng, MAX_T);
    /* continuous-batching server (not with speculative decoding, which keeps the legacy single-sequence loop) */
    const int batched = stdio_server && !eagle_path && !spec_ngram;
    if (batched) {
        if (hex_graph_set_kv_slots(g, (uint32_t)max_batch) != 0) { fprintf(stderr, "kv slots failed\n"); return 1; }
        hex_graph_set_kv_f16(g, 1);
        hex_graph_set_force_cpu_attn(g, !is_moe);
    }
    gguf_model_t egm;
    float *capbuf[3] = { NULL, NULL, NULL };
    const int have_eagle = eagle_path != NULL;
    if (have_eagle) {
        if (gguf_load(eagle_path, &egm) != 0) { fprintf(stderr, "Failed to load EAGLE3 GGUF %s\n", eagle_path); return 1; }
        for (int q = 0; q < 3; ++q) capbuf[q] = (float *)calloc((size_t)MAX_T * D, sizeof(float));
    }

    int t_x    = hex_graph_tensor(g, D);
    int t_norm = hex_graph_tensor(g, D);
    int t_qkv  = hex_graph_tensor(g, Q_D + 2 * KV_D);
    int t_attn = hex_graph_tensor(g, Q_D);
    int t_proj = hex_graph_tensor(g, D);
    int t_gu   = is_moe ? 0 : hex_graph_tensor(g, 2 * FF);
    int t_swi  = is_moe ? 0 : hex_graph_tensor(g, FF);
    if (!g || t_x < 0 || t_norm < 0 || t_qkv < 0 || t_attn < 0 || t_proj < 0 || t_gu < 0 || t_swi < 0)
        return 1;

    for (uint32_t l = 0; l < gm.n_layers; ++l) {
        const gguf_tensor_t *an = gguf_findf(&gm, "blk.%u.attn_norm.weight", l);
        const gguf_tensor_t *fn = gguf_findf(&gm, "blk.%u.ffn_norm.weight", l);
        const gguf_tensor_t *wq = gguf_findf(&gm, "blk.%u.attn_q.weight", l);
        const gguf_tensor_t *wk = gguf_findf(&gm, "blk.%u.attn_k.weight", l);
        const gguf_tensor_t *wv = gguf_findf(&gm, "blk.%u.attn_v.weight", l);
        const gguf_tensor_t *wo = gguf_findf(&gm, "blk.%u.attn_output.weight", l);
        const gguf_tensor_t *wg = gguf_findf(&gm, "blk.%u.ffn_gate.weight", l);
        const gguf_tensor_t *wu = gguf_findf(&gm, "blk.%u.ffn_up.weight", l);
        const gguf_tensor_t *wd = gguf_findf(&gm, "blk.%u.ffn_down.weight", l);
        if (!f32_vector(an, D) || !f32_vector(fn, D)) { fprintf(stderr, "bad norm tensors at layer %u\n", l); return 1; }

        if (!wq || !wk || !wv || !wo || wq->dims[1] != Q_D || wk->dims[1] != KV_D ||
            wv->dims[1] != KV_D || wo->dims[1] != D) {
            fprintf(stderr, "bad attention dimensions at layer %u\n", l);
            return 1;
        }

        /* optional Q/K/V biases (Qwen2) -> one fused [D + 2*KV_D] FP32 vector */
        float *qkv_bias = NULL;
        const gguf_tensor_t *bq = gguf_findf(&gm, "blk.%u.attn_q.bias", l);
        const gguf_tensor_t *bk = gguf_findf(&gm, "blk.%u.attn_k.bias", l);
        const gguf_tensor_t *bv = gguf_findf(&gm, "blk.%u.attn_v.bias", l);
        if (bq || bk || bv) {
            if (!bq || !bk || !bv) { fprintf(stderr, "partial QKV bias at layer %u\n", l); return 1; }
            qkv_bias = (float *)keep(malloc((size_t)(Q_D + 2 * KV_D) * sizeof(float)));
            if (!qkv_bias || bq->dims[0] != Q_D || bk->dims[0] != KV_D || bv->dims[0] != KV_D ||
                hex_dequant_rows(bq->type, bq->data, 1, Q_D, qkv_bias) ||
                hex_dequant_rows(bk->type, bk->data, 1, KV_D, qkv_bias + Q_D) ||
                hex_dequant_rows(bv->type, bv->data, 1, KV_D, qkv_bias + Q_D + KV_D)) { fprintf(stderr, "bad bias type\n"); return 1; }
        }

        const gguf_tensor_t *qkv_parts[3] = { wq, wk, wv };
        const gguf_tensor_t *gu_parts[2] = { wg, wu };
        const int id_qkv = register_matrix(eng, qkv_parts, 3, D, use_i8, fb_q8);
        const int id_o   = register_matrix(eng, &wo, 1, Q_D, use_i8, fb_q8);
        const int id_gu  = is_moe ? 0 : register_matrix(eng, gu_parts, 2, D, use_i8, fb_q8);
        const int id_down = is_moe ? 0 : register_matrix(eng, &wd, 1, FF, use_i8, fb_q8);
        if (id_qkv < 0 || id_o < 0 || id_gu < 0 || id_down < 0) {
            fprintf(stderr, "weight register failed at layer %u (qkv=%d o=%d gu=%d down=%d)\n", l, id_qkv, id_o, id_gu, id_down);
            return 1;
        }

        if (have_eagle)
            for (int q = 0; q < 3; ++q)
                if ((uint32_t)egm.eagle_layers[q] == l) hex_graph_add_capture(g, t_x, hex_graph_num_ops(g), capbuf[q]);
        const gguf_tensor_t *qn = gguf_findf(&gm, "blk.%u.attn_q_norm.weight", l);
        const gguf_tensor_t *kn = gguf_findf(&gm, "blk.%u.attn_k_norm.weight", l);
        int failed = hex_op_rms_norm(g, t_norm, t_x, (const float *)an->data, D, gm.rms_eps) ||
            hex_op_linear(g, t_qkv, t_norm, id_qkv, qkv_bias, HEX_EPI_NONE) ||
            add_qk_norm(g, t_qkv, 0, H, HD, qn, gm.rms_eps) ||
            add_qk_norm(g, t_qkv, Q_D, HKV, HD, kn, gm.rms_eps) ||
            hex_op_rope(g, t_qkv, 0, Q_D, H, HKV, HD, gm.rope_freq_base, rope_freqs, neox) ||
            hex_op_flash_attn_kv(g, t_attn, t_qkv, 0, Q_D, Q_D + KV_D, H, HKV, HD, 1, MAX_T) ||
            hex_op_linear(g, t_proj, t_attn, id_o, NULL, HEX_EPI_NONE) ||
            hex_op_add(g, t_x, t_x, t_proj, D) ||
            hex_op_rms_norm(g, t_norm, t_x, (const float *)fn->data, D, gm.rms_eps);
        if (is_moe) {
            const int renorm = !is_olmoe && strcmp(gm.arch, "qwen2moe");
            failed = failed || add_moe_layer(&gm, eng, g, t_proj, t_norm, l, renorm);
        } else {
            failed = failed || hex_op_linear(g, t_gu, t_norm, id_gu, NULL, HEX_EPI_NONE) ||
                hex_op_swiglu(g, t_swi, t_gu, FF) ||
                hex_op_linear(g, t_proj, t_swi, id_down, NULL, HEX_EPI_NONE);
        }
        if (failed || hex_op_add(g, t_x, t_x, t_proj, D)) {
            fprintf(stderr, "graph construction failed at layer %u\n", l);
            return 1;
        }
    }
    if (hex_op_rms_norm(g, t_x, t_x, (const float *)t_on->data, D, gm.rms_eps)) return 1;
    printf("Graph compiled + weights packed (HMX + 4-row-interleaved NEON) in %.1f ms\n", now_ms() - t_load0);

    run_t R = { &gm, &tk, eng, g, t_x, t_emb, t_out, lm_type, D, lm_rows };
    eagle_t EA;
    memset(&EA, 0, sizeof(EA));
    if (have_eagle) {
        const char *why = "";
        const double te0 = now_ms();
        if (eagle_load(&EA, eng, &egm, &gm, rope_freqs, MAX_T, &why) != 0) {
            fprintf(stderr, "EAGLE3 load failed: %s\n", why);
            return 1;
        }
        for (int q = 0; q < 3; ++q) { free(EA.cap[q]); EA.cap[q] = capbuf[q]; }
        printf("[eagle3] %s: 1 layer, d=%u ff=%u draft-vocab=%u target_layers=[%d,%d,%d], loaded in %.0f ms\n",
               eagle_path, EA.d, EA.h, EA.dv, EA.layers[0], EA.layers[1], EA.layers[2], now_ms() - te0);
    }
    float *x_buf = (float *)malloc((size_t)MAX_T * D * sizeof(float));
    float *y_buf = (float *)malloc((size_t)MAX_T * D * sizeof(float));
    int *ids = (int *)malloc(MAX_T * sizeof(int));
    hex_profile_t prof = {0};
    int nan_events = 0;
    int rc_exit = 0;

    /* stop tokens: model EOS + well-known end-of-turn strings present in the vocab */
    int stop_ids[8], n_stop = 0;
    if (gm.eos_id >= 0) stop_ids[n_stop++] = gm.eos_id;
    {
        static const char *stops[] = { "<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>" };
        for (int s = 0; s < 4; ++s) {
            const int id = ht_get(&tk.vocab_ht, stops[s], strlen(stops[s]));
            int dup = 0;
            for (int q = 0; q < n_stop; ++q) if (stop_ids[q] == id) dup = 1;
            if (id >= 0 && !dup && n_stop < 8) stop_ids[n_stop++] = id;
        }
    }
#define IS_STOP(t) ({ int _s = 0; for (int _q = 0; _q < n_stop; ++_q) if (stop_ids[_q] == (t)) _s = 1; _s; })

    float *logits_buf = (float *)malloc((size_t)lm_rows * sizeof(float));
    gen_ctx_t GC = { &R, x_buf, y_buf, logits_buf, ids, MAX_T, &prof, &nan_events, stop_ids, n_stop,
                     have_eagle ? &EA : NULL, have_eagle, spec_ngram, spec_k, ngram_nmax, ngram_nmin };
    uint64_t seed_ctr = (uint64_t)time(NULL);

    /* ---------------- resident worker: model stays packed in RAM/rpcmem, one JSON request per stdin line ---------------- */
    if (stdio_server && batched) {
        samp_defaults_t def = { temp, top_p, min_p, repeat_penalty, presence_penalty, top_k, repeat_last_n, max_tokens_set ? max_tokens : 128, seed_v, seed_set };
        kvcache_t kvc;
        memset(&kvc, 0, sizeof(kvc));
        uint32_t kv_layers = 0, kv_dim = 0;
        hex_graph_kv_info(g, &kv_layers, &kv_dim);
        uint64_t mfp = model_fingerprint(&gm, use_i8, fb_q8, (uint32_t)kv_block);
        if (is_moe) {
            const uint32_t route_flags[] = { 2, (uint32_t)moe_hmx_min, (uint32_t)prefill_chunk };
            mfp = mix64(fnv_bytes(mfp, route_flags, sizeof(route_flags)));
        }
        char kv_dir[900] = "";
        if (!no_kv_cache && !no_kv_ssd) {
            const char *home = getenv("HOME");
            if (kv_dir_arg) snprintf(kv_dir, sizeof(kv_dir), "%s/%016llx", kv_dir_arg, (unsigned long long)mfp);
            else snprintf(kv_dir, sizeof(kv_dir), "%s/.cache/hexengine/kv_blocks/%016llx", home ? home : "/tmp", (unsigned long long)mfp);
        }
        if (!no_kv_cache) kvc_init(&kvc, (uint32_t)kv_block, kv_layers, kv_dim, (uint32_t)kv_ram_mb, kv_dir, mfp);
        const double tpf = now_ms();
        const size_t kv_bytes = hex_graph_kv_prefault(g);
        fprintf(stderr, "[batch] %d KV slots x ctx %u: %.0f MiB live KV (FP32 storage, FP16-snapped) pre-faulted in %.0f ms\n",
                max_batch, MAX_T, kv_bytes / 1048576.0, now_ms() - tpf);
        bsrv_t BS;
        memset(&BS, 0, sizeof(BS));
        BS.C = &GC; BS.gm = &gm; BS.tk = &tk; BS.def = &def; BS.seed_ctr = &seed_ctr; BS.kv = &kvc;
        BS.max_batch = max_batch; BS.hmx_batch_min = hmx_batch_min; BS.prefill_chunk = prefill_chunk;
        BS.moe_block = is_moe ? kv_block : 0;
        BS.seqs = (seq_t *)calloc((size_t)max_batch, sizeof(seq_t));
        for (int i = 0; i < max_batch; ++i) BS.seqs[i].slot = (uint32_t)i;
        BS.logits = (float *)malloc((size_t)max_batch * lm_rows * sizeof(float));
        BS.row_pos = (uint32_t *)calloc(16, sizeof(uint32_t));
        BS.row_slot = (uint32_t *)calloc(16, sizeof(uint32_t));
        fprintf(sout, "{\"ready\":true,\"model\":\"%s\",\"ctx\":%u,\"threads\":%d,\"load_ms\":%.1f,\"spec\":\"none\","
                      "\"batched\":true,\"max_batch\":%d,\"hmx_batch_min\":%d,\"prefill_chunk\":%d,\"kv_cache\":%s,"
                      "\"kv_block\":%d,\"kv_block_bytes\":%zu,\"kv_ram_mb\":%d,\"kv_ssd\":%s,\"model_fp\":\"%016llx\",\"kv_dir\":",
                base_name(path), MAX_T, n_threads, now_ms() - t_load0, max_batch, hmx_batch_min, prefill_chunk,
                kvc.on ? "true" : "false", kv_block, kvc.blk_bytes, kv_ram_mb, kvc.ssd ? "true" : "false", (unsigned long long)mfp);
        fputc('"', sout); json_write(sout, (const unsigned char *)kvc.dir, strlen(kvc.dir)); fputs("\"}\n", sout);
        fflush(sout);
        batch_server(&BS);
        kvc_shutdown(&kvc);
        free(BS.seqs); free(BS.logits); free(BS.row_pos); free(BS.row_slot); free(BS.pend);
    } else if (stdio_server) {
        fprintf(sout, "{\"ready\":true,\"model\":\"%s\",\"ctx\":%u,\"threads\":%d,\"load_ms\":%.1f,\"spec\":\"%s\",\"batched\":false}\n",
                base_name(path), MAX_T, n_threads, now_ms() - t_load0, have_eagle ? "eagle3" : (spec_ngram ? "ngram" : "none"));
        fflush(sout);
        samp_defaults_t def = { temp, top_p, min_p, repeat_penalty, presence_penalty, top_k, repeat_last_n, max_tokens_set ? max_tokens : 128, seed_v, seed_set };
        server_loop(&GC, &gm, &tk, &def, &seed_ctr);
    }

    /* ---------------- perplexity ---------------- */
    if (ppl_file) {
        if (ppl_ctx > (int)MAX_T) { fprintf(stderr, "--ppl-ctx too large\n"); return 1; }
        rc_exit = eval_ppl(&R, ppl_file, ppl_ctx, ppl_chunks, use_i8, ppl_decode);
    }

    /* ---------------- generation ---------------- */
    if (prompt && !ppl_file && !verify_bench && (temp > 0.0f || repeat_penalty != 1.0f || presence_penalty != 0.0f)) {
        /* sampled or penalized one-shot: no speculation, no plain-vs-spec parity compare */
        const int n_prompt = build_prompt_ids(&tk, &gm, prompt, chat, ids, (int)MAX_T);
        if (n_prompt < 0) { fprintf(stderr, "prompt too long (ctx %u)\n", MAX_T); return 1; }
        if (n_prompt + max_tokens > (int)MAX_T - 20) max_tokens = (int)MAX_T - 20 - n_prompt;
        if (max_tokens < 1) { fprintf(stderr, "prompt too long (%d tokens, ctx %u)\n", n_prompt, MAX_T); return 1; }
        sampler_t sp = { temp, top_p, min_p, repeat_penalty, presence_penalty, top_k, repeat_last_n, seed_set ? seed_v : (uint64_t)time(NULL) };
        printf("\n=== Sampled generation (%d prompt tokens, temp %.2f top_p %.2f min_p %.2f top_k %d rep %.2f pres %.2f seed %llu) ===\nOutput: ", n_prompt,
               temp, top_p, min_p, top_k, repeat_penalty, presence_penalty, (unsigned long long)sp.rng);
        fflush(stdout);
        gen_res_t gr;
        run_generation(&GC, n_prompt, max_tokens, &sp, &gr);
        printf("\n[sampled: gen %d tok, ttft %.1f ms, decode %.1f tok/s | NaN events: %d]\n", gr.n_gen, gr.ttft_ms,
               gr.n_gen > 1 && gr.dec_ms > 0 ? (gr.n_gen - 1) * 1000.0 / gr.dec_ms : 0.0, nan_events);
    } else if (prompt && !ppl_file && !verify_bench) {
        int n_prompt = build_prompt_ids(&tk, &gm, prompt, chat, ids, (int)MAX_T);
        if (n_prompt < 0) { fprintf(stderr, "prompt too long (ctx %u)\n", MAX_T); return 1; }
        if (n_prompt + max_tokens > (int)MAX_T - 20) max_tokens = (int)MAX_T - 20 - n_prompt;
        if (max_tokens < 1) { fprintf(stderr, "prompt too long (%d tokens, ctx %u)\n", n_prompt, MAX_T); return 1; }
        const int do_spec = spec_ngram || have_eagle;

        printf("\n=== Generation (%d prompt tokens%s) ===\n", n_prompt, chat ? ", chat template" : "");
        printf("Prompt tokens:");
        for (int i = 0; i < n_prompt && i < 40; ++i) printf(" %d", ids[i]);
        printf("%s\nPrompt: \"%.300s%s\"\n", n_prompt > 40 ? " ..." : "", prompt, strlen(prompt) > 300 ? "..." : "");

        int *plain_toks = (int *)malloc((size_t)(max_tokens + 8) * sizeof(int));
        int plain_n = 0;
        double plain_tps_sum = 0.0;
        if (!no_plain || !do_spec) {
            for (int rep = 0; rep < spec_reps; ++rep) {
                const int show = rep == 0;
                if (show) { printf("Output: "); fflush(stdout); }
                for (int i = 0; i < n_prompt; ++i) embed_lookup(&R, ids[i], x_buf + (size_t)i * D);
                const double t_pp0 = now_ms();
                hex_graph_run_pos(g, (uint32_t)n_prompt, 0, t_x, x_buf, t_x, y_buf, &prof);
                const double pp_ms = now_ms() - t_pp0;
                if (hidden_has_nan(y_buf + (size_t)(n_prompt - 1) * D, D)) nan_events++;
                int next_tok = hex_lm_head(eng, (hex_lm_type_t)lm_type, t_out->data, y_buf + (size_t)(n_prompt - 1) * D, lm_rows, D, NULL);

                int n_gen = 0;
                double dec_ms = 0.0;
                while (n_gen < max_tokens) {
                    if (IS_STOP(next_tok)) break;
                    if (show && (uint32_t)next_tok < gm.n_vocab_tokens) tok_print(&tk, gm.vocab[next_tok]);
                    if (show) plain_toks[n_gen] = next_tok;
                    n_gen++;
                    if (n_gen >= max_tokens) break;
                    const double ts = now_ms();
                    embed_lookup(&R, next_tok, x_buf);
                    hex_graph_run_pos(g, 1, (uint32_t)(n_prompt + n_gen - 1), t_x, x_buf, t_x, y_buf, &prof);
                    if (hidden_has_nan(y_buf, D)) nan_events++;
                    next_tok = hex_lm_head(eng, (hex_lm_type_t)lm_type, t_out->data, y_buf, lm_rows, D, NULL);
                    dec_ms += now_ms() - ts;
                }
                if (show) plain_n = n_gen;
                const double tps = n_gen > 1 ? (n_gen - 1) * 1000.0 / dec_ms : 0.0;
                plain_tps_sum += tps;
                printf("\n[plain M=1 rep %d: prompt %d tok: %.1f ms = %.1f tok/s | generated %d tok, decode %.1f tok/s (%.2f ms/tok E2E incl. LM head) | NaN events: %d]\n",
                       rep, n_prompt, pp_ms, n_prompt * 1000.0 / pp_ms, n_gen, tps, n_gen > 1 ? dec_ms / (n_gen - 1) : 0.0, nan_events);
            }
        }

        if (do_spec) {
            spec_cfg_t cfg = { .mode = have_eagle ? 2 : 1, .K = spec_k > 0 ? spec_k : (have_eagle ? 4 : 6), .nmax = ngram_nmax, .nmin = ngram_nmin };
            spec_env_t S = { &R, x_buf, y_buf, &prof, &nan_events, have_eagle ? &EA : NULL, MAX_T };
            int *spec_toks = (int *)malloc((size_t)(max_tokens + 40) * sizeof(int));
            double spec_tps_sum = 0.0;
            int parity_ok = 1;
            for (int rep = 0; rep < spec_reps; ++rep) {
                spec_stats_t st;
                printf("\n[spec %s K=%d verify=%s(hmx_min_m=%d)] Output: ", cfg.mode == 2 ? "eagle3" : "ngram", cfg.K,
                       hmx_min_m <= 2 ? "HMX" : "CPU-multirow", hmx_min_m);
                spec_generate(&S, &cfg, ids, n_prompt, max_tokens, stop_ids, n_stop, spec_toks, &st, rep == 0);
                const double tps = st.n_gen > 1 ? (st.n_gen - 1) * 1000.0 / st.dec_ms : 0.0;
                spec_tps_sum += tps;
                int first_diff = -1;
                if (!no_plain) {
                    const int nmin_ = st.n_gen < plain_n ? st.n_gen : plain_n;
                    for (int i = 0; i < nmin_; ++i) if (spec_toks[i] != plain_toks[i]) { first_diff = i; break; }
                    if (first_diff < 0 && st.n_gen != plain_n) first_diff = nmin_;
                    if (first_diff >= 0) parity_ok = 0;
                }
                printf("\n[spec rep %d: gen %d tok in %.1f ms = %.1f tok/s | steps %ld, tokens/step %.3f (accepted drafts/step %.3f, drafted/step %.2f, accept-rate %.1f%%, no-draft steps %ld) | "
                       "draft %.2f ms total (%.3f ms/step) | verify %.2f ms total (%.2f ms/step) | SoC temp start %.1f / peak %.1f / end %.1f C | parity %s]\n",
                       rep, st.n_gen, st.dec_ms, tps, st.steps, st.steps ? (double)(st.n_gen - 1) / st.steps : 0.0,
                       st.steps ? (double)st.accepted / st.steps : 0.0, st.steps ? (double)st.drafted / st.steps : 0.0,
                       st.drafted ? 100.0 * st.accepted / st.drafted : 0.0, st.no_draft_steps,
                       st.draft_ms, st.steps ? st.draft_ms / st.steps : 0.0, st.verify_ms, st.steps ? st.verify_ms / st.steps : 0.0,
                       st.temp0, st.temp_max, st.temp_end,
                       no_plain ? "n/a" : (first_diff < 0 ? "EXACT (token-for-token identical to plain M=1)" : "MISMATCH"));
                if (first_diff >= 0 && !no_plain) {
                    printf("[PARITY MISMATCH at generated token %d: plain=%d spec=%d (plain %d tok, spec %d tok)]\n", first_diff,
                           first_diff < plain_n ? plain_toks[first_diff] : -1, first_diff < st.n_gen ? spec_toks[first_diff] : -1, plain_n, st.n_gen);
                    /* near-tie diagnosis: replay plain M=1 to the divergence point and read the true top-2 logit gap */
                    if (first_diff > 0 && first_diff < plain_n && first_diff < st.n_gen) {
                        for (int i = 0; i < n_prompt; ++i) embed_lookup(&R, ids[i], x_buf + (size_t)i * D);
                        hex_graph_run_pos(g, (uint32_t)n_prompt, 0, t_x, x_buf, t_x, y_buf, &prof);
                        for (int i = 0; i < first_diff; ++i) {
                            embed_lookup(&R, plain_toks[i], x_buf);
                            hex_graph_run_pos(g, 1, (uint32_t)(n_prompt + i), t_x, x_buf, t_x, y_buf, &prof);
                        }
                        float *lg = (float *)malloc((size_t)lm_rows * sizeof(float));
                        hex_lm_head(eng, (hex_lm_type_t)lm_type, t_out->data, y_buf, lm_rows, D, lg);
                        const int a = plain_toks[first_diff], b = spec_toks[first_diff];
                        float top = -1e30f; int top_id = 0;
                        for (uint32_t v = 0; v < lm_rows; ++v) if (lg[v] > top) { top = lg[v]; top_id = (int)v; }
                        int rank_b = 0;
                        for (uint32_t v = 0; v < lm_rows; ++v) if (lg[v] > lg[b]) rank_b++;
                        printf("[near-tie check @%d (CPU M=1 logits): plain tok %d logit %.4f | spec tok %d logit %.4f (rank %d) | gap %.4f | argmax=%d]\n",
                               first_diff, a, lg[a], b, lg[b], rank_b + 1, lg[a] - lg[b], top_id);
                        free(lg);
                    }
                }
            }
            printf("[summary %s: plain mean %.1f tok/s | spec mean %.1f tok/s | speedup x%.3f | parity %s | NaN events %d]\n",
                   cfg.mode == 2 ? "eagle3" : "ngram", plain_tps_sum / spec_reps, spec_tps_sum / spec_reps,
                   plain_tps_sum > 0 ? spec_tps_sum / plain_tps_sum : 0.0, no_plain ? "n/a" : (parity_ok ? "EXACT" : "MISMATCH"), nan_events);
            if (!parity_ok) rc_exit = 4;
            free(spec_toks);
        }
        free(plain_toks);
    }

    /* ---------------- batched-verify latency table ---------------- */
    if (verify_bench) {
        const int T0 = 256;
        const int Ms[] = { 1, 2, 3, 4, 5, 6, 8, 10, 12, 16 };
        const int seed_ids[] = { gm.bos_id >= 0 ? gm.bos_id : 1, 791, 6864, 315, 9822, 374 };
        for (int i = 0; i < T0; ++i) embed_lookup(&R, seed_ids[i % 6], x_buf + (size_t)i * D);
        hex_graph_run_pos(g, T0, 0, t_x, x_buf, t_x, y_buf, &prof);
        spec_env_t S = { &R, x_buf, y_buf, &prof, &nan_events, NULL, MAX_T };
        printf("\n=== verify_ms(M): graph body + batched LM head, KV context %d, %uT ===\n", T0, (unsigned)n_threads);
        printf("   M | CPU body | CPU lm | CPU total (ms) | CPU/tok | HMX body | HMX lm | HMX total (ms) | HMX/tok | argmax cpu==hmx | max|dh|\n");
        float *y_cpu = (float *)malloc((size_t)16 * D * sizeof(float));
        for (size_t mi = 0; mi < sizeof(Ms) / sizeof(Ms[0]); ++mi) {
            const int M = Ms[mi];
            int toks[16];
            for (int i = 0; i < M; ++i) toks[i] = seed_ids[(i + 2) % 6] + 7 * i;
            double res[2][2];
            int am[2][16];
            for (int mode = 0; mode < 2; ++mode) { /* 0 = CPU, 1 = HMX */
                hex_engine_set_hmx_min_m(eng, mode ? 1U : 64U);
                double best_b = 1e9, best_l = 1e9, best_t = 1e9;
                double bb = 0, ll = 0;
                for (int rep = 0; rep < 12; ++rep) {
                    bb = 0; ll = 0;
                    verify_batch(&S, toks, M, T0, am[mode], &bb, &ll);
                    if (rep >= 2 && bb + ll < best_t) { best_t = bb + ll; best_b = bb; best_l = ll; }
                }
                res[mode][0] = best_b; res[mode][1] = best_l;
                if (getenv("HEX_VERIFY_PROF"))
                    printf("      [%s M=%d per-op ms] linear=%.2f attn=%.2f norm=%.2f elem=%.2f (total body %.2f)\n", mode ? "HMX" : "CPU", M,
                           prof.linear_wall_ms, prof.attn_wall_ms, prof.norm_ms, prof.elem_ms, prof.total_ms);
                if (mode == 0) memcpy(y_cpu, y_buf, (size_t)M * D * sizeof(float));
            }
            double md = 0;
            for (size_t i = 0; i < (size_t)M * D; ++i) { double dd = fabs((double)y_buf[i] - y_cpu[i]); if (dd > md) md = dd; }
            int same = 1;
            for (int i = 0; i < M; ++i) if (am[0][i] != am[1][i]) same = 0;
            printf("%4d | %8.2f | %6.2f | %14.2f | %7.2f | %8.2f | %6.2f | %14.2f | %7.2f | %s | %.3g\n", M,
                   res[0][0], res[0][1], res[0][0] + res[0][1], (res[0][0] + res[0][1]) / M,
                   res[1][0], res[1][1], res[1][0] + res[1][1], (res[1][0] + res[1][1]) / M,
                   same ? "all equal" : "DIFFERS", md);
        }
        free(y_cpu);
        printf("(best of 10 after 2 warmups; NaN events: %d)\n", nan_events);
    }

    /* ---------------- benchmark ---------------- */
    if (do_bench && is_moe) {
        rc_exit = bench_moe(&R, reps, x_buf, y_buf);
    } else if (do_bench) {
        const uint32_t pps[] = { 128, 256, 512 };
        const int seed_ids[] = { gm.bos_id >= 0 ? gm.bos_id : 1, 791, 6864, 315, 9822, 374 };
        printf("\n=== Prompt prefill (Hexagon v81 HMX + op 17 FlashAttn), best of --reps (default 5) ===\n");
        for (int pi = 0; pi < 3; ++pi) {
            const uint32_t T = pps[pi];
            for (uint32_t i = 0; i < T; ++i) embed_lookup(&R, seed_ids[i % 6], x_buf + (size_t)i * D);
            hex_graph_run_pos(g, T, 0, t_x, x_buf, t_x, y_buf, &prof); /* warmup */
            double best_ms = 1e9;
            hex_profile_t best = {0};
            for (int r = 0; r < reps; ++r) {
                hex_graph_run_pos(g, T, 0, t_x, x_buf, t_x, y_buf, &prof);
                if (hidden_has_nan(y_buf, (size_t)T * D)) nan_events++;
                if (prof.total_ms < best_ms) { best_ms = prof.total_ms; best = prof; }
            }
            printf("pp%3u | TOTAL=%6.2f ms (%7.1f tok/s) | lin=%5.2f ms (dsp=%5.2f [%4.1fT]) | "
                   "attn=%5.2f ms (dsp=%5.2f) | norm=%4.2f | rope+elem=%4.2f\n",
                   T, best.total_ms, (double)T * 1000.0 / best.total_ms,
                   best.linear_wall_ms, best.linear_dsp_ms,
                   (double)best.linear_flops / (best.linear_dsp_ms * 1e9),
                   best.attn_wall_ms, best.attn_dsp_ms, best.norm_ms, best.elem_ms);
        }

        /* tg64: 32-token prefill then 64 decode steps */
        printf("\n=== Decode tg64 (M=1, Oryon NEON 4-row-interleaved GEMV, full E2E incl. %s LM head) ===\n", hex_type_name(t_out->type));
        const int T0 = 32;
        for (int i = 0; i < T0; ++i) embed_lookup(&R, seed_ids[i % 6], x_buf + (size_t)i * D);
        hex_graph_run_pos(g, T0, 0, t_x, x_buf, t_x, y_buf, &prof);
        int tok = hex_lm_head(eng, (hex_lm_type_t)lm_type, t_out->data, y_buf + (size_t)(T0 - 1) * D, lm_rows, D, NULL);
        double body = 0, lm = 0;
        hex_profile_t sum = {0};
        const int NT = 64;
        for (int st = 0; st < NT; ++st) {
            embed_lookup(&R, tok, x_buf);
            hex_graph_run_pos(g, 1, (uint32_t)(T0 + st), t_x, x_buf, t_x, y_buf, &prof);
            body += prof.total_ms;
            sum.linear_wall_ms += prof.linear_wall_ms; sum.attn_wall_ms += prof.attn_wall_ms;
            sum.norm_ms += prof.norm_ms; sum.elem_ms += prof.elem_ms;
            if (hidden_has_nan(y_buf, D)) nan_events++;
            const double tl = now_ms();
            tok = hex_lm_head(eng, (hex_lm_type_t)lm_type, t_out->data, y_buf, lm_rows, D, NULL);
            lm += now_ms() - tl;
        }
        body /= NT; lm /= NT;
        printf("[Decode M=1 (%uL body)] %.2f ms/tok (%.1f tok/s) | [parallel LM head] %.2f ms/tok | [FULL E2E] %.2f ms/tok (%.1f tok/s)\n",
               gm.n_layers, body, 1000.0 / body, lm, body + lm, 1000.0 / (body + lm));
        printf("[tg64 per-op ms/tok] linear=%.2f attn=%.2f norm=%.2f elem(rope/swiglu/add)=%.2f other=%.2f\n",
               sum.linear_wall_ms / NT, sum.attn_wall_ms / NT, sum.norm_ms / NT, sum.elem_ms / NT,
               body - (sum.linear_wall_ms + sum.attn_wall_ms + sum.norm_ms + sum.elem_ms) / NT);
        printf("NaN events: %d\n", nan_events);
    }

    free(x_buf); free(y_buf); free(ids); free(logits_buf);
    hex_graph_destroy(g);
    hex_engine_destroy(eng);
    for (int i = 0; i < g_n_keep; ++i) free(g_keep[i]);
    if (rc_exit) return rc_exit;
    return nan_events ? 3 : 0;
}

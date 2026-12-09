/*
 * cohere2.c — Standalone, zero-framework, 100% lossless C99 + libhexrt engine
 * for Cohere Transcribe 2.0 (Nano 24L+4L and 2B 48L+8L) on Snapdragon X2 Elite.
 *
 * Features (BF16 decoder and FP16 encoder by default):
 *  - Direct mmap of model.safetensors + config.json + tokenizer.json (zero GGUF step).
 *  - Built-in 16 kHz mono WAV -> log-Mel frontend (using model's exact fb & Hann window).
 *  - Exact BatchNorm1d -> depthwise_conv load-time folding.
 *  - Persistent Hexagon v81 FP16 HMX ring (resident 1-arena for Nano, or --low-mem / 2B
 *    streaming 1-layer rpcmem arena using only 30-82 MB dma-buf!).
 *  - madvise(MADV_DONTNEED) on mmap'd encoder BF16 pages after resident HMX packing (-50% RSS).
 *  - Parallelized SwiGLU, GLU, RMSNorm, QK-Norm+RoPE, subsampling, dw_conv, pack/unpack,
 *    and atomic spin-barrier NEON vbfdotq_f32 + PLDL1STRM M=1 decoder.
 *  - Built-in aux_ctc timestamp head (--timestamps and --align).
 *  - Optional Q4_0 CPU decoder (--dec-q4), with BF16 or Q4_0 output head.
 *
 * Compile (Snapdragon X2 Elite — NO +sve, NO OpenMP):
 *   gcc -O3 -Wall -Wextra -march=armv8.6-a+dotprod+i8mm+fp16+bf16+lse+rcpc -pthread \
 *       -I./runtime \
 *       -o ./build/cohere2_cli \
 *       ./runtime/cohere2.c -lm -ldl -licui18n -licuuc
 */

#define _GNU_SOURCE
#include <arm_neon.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <unicode/ubrk.h>
#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>

#include "hexrt.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* =========================================================================
 * Timing & math helpers
 * ========================================================================= */
static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint32_t rup32(uint32_t x, uint32_t a) {
    return (x + a - 1u) / a * a;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_f16_bits(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static inline float f16_bits_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, sizeof(h));
    return (float)h;
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* =========================================================================
 * Low-latency atomic spin-barrier pthread pool (zero futex tax per op)
 * ========================================================================= */
typedef void (*pool_fn_t)(int tid, int n_threads, int start, int end, void *arg);

typedef struct {
    int n_threads;
    pthread_t *threads;
    pool_fn_t fn;
    void *arg;
    int n_items;
    _Atomic int gen;
    _Atomic int done_count;
    _Atomic bool stop;
} c2_pool_t;

typedef struct {
    c2_pool_t *pool;
    int tid;
} pool_worker_arg_t;

static void *pool_worker(void *p) {
    pool_worker_arg_t *wa = (pool_worker_arg_t *)p;
    c2_pool_t *pool = wa->pool;
    int tid = wa->tid;
    free(wa);
    int my_gen = 0;
    for (;;) {
        int spin = 0;
        while (atomic_load_explicit(&pool->gen, memory_order_acquire) == my_gen) {
            if (atomic_load_explicit(&pool->stop, memory_order_relaxed)) return NULL;
            if (++spin < 4096) __asm__ __volatile__("yield" ::: "memory");
            else sched_yield();
        }
        if (atomic_load_explicit(&pool->stop, memory_order_acquire)) return NULL;
        my_gen = atomic_load_explicit(&pool->gen, memory_order_relaxed);
        pool_fn_t fn = pool->fn;
        void *arg = pool->arg;
        int n = pool->n_items;
        int nt = pool->n_threads;

        int s = (tid * n) / nt;
        int e = ((tid + 1) * n) / nt;
        if (s < e) fn(tid, nt, s, e, arg);

        atomic_fetch_add_explicit(&pool->done_count, 1, memory_order_release);
    }
}

static void pool_init(c2_pool_t *pool, int n_threads) {
    memset(pool, 0, sizeof(*pool));
    pool->n_threads = n_threads < 1 ? 1 : n_threads;
    atomic_init(&pool->gen, 0);
    atomic_init(&pool->done_count, 0);
    atomic_init(&pool->stop, false);
    if (pool->n_threads > 1) {
        pool->threads = (pthread_t *)calloc((size_t)(pool->n_threads - 1), sizeof(pthread_t));
        for (int t = 1; t < pool->n_threads; ++t) {
            pool_worker_arg_t *wa = (pool_worker_arg_t *)malloc(sizeof(*wa));
            wa->pool = pool;
            wa->tid = t;
            pthread_create(&pool->threads[t - 1], NULL, pool_worker, wa);
        }
    }
}

static void pool_destroy(c2_pool_t *pool) {
    if (pool->n_threads > 1) {
        atomic_store_explicit(&pool->stop, true, memory_order_release);
        atomic_fetch_add_explicit(&pool->gen, 1, memory_order_release);
        for (int t = 1; t < pool->n_threads; ++t) pthread_join(pool->threads[t - 1], NULL);
        free(pool->threads);
    }
}

static void pool_run(c2_pool_t *pool, pool_fn_t fn, void *arg, int n_items) {
    if (n_items <= 0) return;
    if (pool->n_threads <= 1 || n_items == 1) {
        fn(0, 1, 0, n_items, arg);
        return;
    }
    pool->fn = fn;
    pool->arg = arg;
    pool->n_items = n_items;
    atomic_store_explicit(&pool->done_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&pool->gen, 1, memory_order_release);

    int s = 0;
    int e = n_items / pool->n_threads;
    if (s < e) fn(0, pool->n_threads, s, e, arg);

    int target = pool->n_threads - 1;
    while (atomic_load_explicit(&pool->done_count, memory_order_acquire) < target) {
        __asm__ __volatile__("yield" ::: "memory");
    }
}

/* =========================================================================
 * Minimal JSON + Safetensors + Tokenizer.json parsers
 * ========================================================================= */
typedef struct {
    char *name;
    int ndim;
    int64_t shape[4];
    size_t offset;
    size_t nbytes;
    int is_bf16;
    const void *data;
} st_tensor_t;

typedef struct {
    void *mapped;
    size_t file_size;
    size_t data_base;
    st_tensor_t *tensors;
    int n_tensors;
} st_file_t;

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
    return p;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

static size_t append_utf8(char *buf, size_t i, size_t cap, uint32_t cp) {
    if (cp < 0x80) {
        if (i + 1 < cap) buf[i++] = (char)cp;
    } else if (cp < 0x800) {
        if (i + 2 < cap) {
            buf[i++] = (char)(0xC0 | (cp >> 6));
            buf[i++] = (char)(0x80 | (cp & 0x3F));
        }
    } else if (cp < 0x10000) {
        if (i + 3 < cap) {
            buf[i++] = (char)(0xE0 | (cp >> 12));
            buf[i++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            buf[i++] = (char)(0x80 | (cp & 0x3F));
        }
    } else {
        if (i + 4 < cap) {
            buf[i++] = (char)(0xF0 | (cp >> 18));
            buf[i++] = (char)(0x80 | ((cp >> 12) & 0x3F));
            buf[i++] = (char)(0x80 | ((cp >> 6) & 0x3F));
            buf[i++] = (char)(0x80 | (cp & 0x3F));
        }
    }
    return i;
}

static const char *parse_json_str(const char *p, char *buf, size_t cap) {
    p = skip_ws(p);
    if (*p != '"') return NULL;
    ++p;
    size_t i = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            ++p;
            if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
                uint32_t cp = (uint32_t)((hex_val(p[1]) << 12) | (hex_val(p[2]) << 8) | (hex_val(p[3]) << 4) | hex_val(p[4]));
                i = append_utf8(buf, i, cap, cp);
                p += 5;
                continue;
            } else if (*p == 'n') { if (i + 1 < cap) buf[i++] = '\n'; ++p; continue; }
            else if (*p == 't') { if (i + 1 < cap) buf[i++] = '\t'; ++p; continue; }
            else if (*p == 'r') { if (i + 1 < cap) buf[i++] = '\r'; ++p; continue; }
        }
        if (i + 1 < cap) buf[i++] = *p;
        ++p;
    }
    buf[i] = '\0';
    return (*p == '"') ? p + 1 : NULL;
}

static const char *skip_json_val(const char *p) {
    p = skip_ws(p);
    if (*p == '"') {
        ++p;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) ++p; ++p; }
        return *p ? p + 1 : p;
    } else if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 1;
        ++p;
        while (*p && depth > 0) {
            if (*p == '"') { p = skip_json_val(p); continue; }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            ++p;
        }
        return p;
    } else {
        while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') ++p;
        return p;
    }
}

static int st_open(st_file_t *st, const char *path) {
    memset(st, 0, sizeof(*st));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open safetensors"); return -1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0) { close(fd); return -1; }
    st->file_size = (size_t)sb.st_size;
    st->mapped = mmap(NULL, st->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (st->mapped == MAP_FAILED) { perror("mmap"); return -1; }
    uint64_t hlen = 0;
    memcpy(&hlen, st->mapped, 8);
    st->data_base = 8 + (size_t)hlen;
    char *hdr = (char *)malloc((size_t)hlen + 1);
    memcpy(hdr, (const uint8_t *)st->mapped + 8, (size_t)hlen);
    hdr[hlen] = '\0';

    int cap = 1024;
    st->tensors = (st_tensor_t *)calloc((size_t)cap, sizeof(st_tensor_t));
    const char *p = skip_ws(hdr);
    if (*p == '{') ++p;
    char key[256], subk[64], dt[32];
    while (*p) {
        p = skip_ws(p);
        if (*p == '}') break;
        if (*p == ',') { ++p; continue; }
        p = parse_json_str(p, key, sizeof(key));
        if (!p) break;
        p = skip_ws(p);
        if (*p == ':') ++p;
        p = skip_ws(p);
        if (strcmp(key, "__metadata__") == 0) { p = skip_json_val(p); continue; }
        if (*p != '{') { p = skip_json_val(p); continue; }
        ++p;
        st_tensor_t t;
        memset(&t, 0, sizeof(t));
        t.name = strdup(key);
        size_t off0 = 0, off1 = 0;
        while (*p) {
            p = skip_ws(p);
            if (*p == '}') { ++p; break; }
            if (*p == ',') { ++p; continue; }
            p = parse_json_str(p, subk, sizeof(subk));
            if (!p) break;
            p = skip_ws(p);
            if (*p == ':') ++p;
            p = skip_ws(p);
            if (strcmp(subk, "dtype") == 0) {
                p = parse_json_str(p, dt, sizeof(dt));
                t.is_bf16 = (strcmp(dt, "BF16") == 0);
            } else if (strcmp(subk, "shape") == 0 && *p == '[') {
                ++p;
                while (*p) {
                    p = skip_ws(p);
                    if (*p == ']') { ++p; break; }
                    if (*p == ',') { ++p; continue; }
                    char *endp = NULL;
                    long long v = strtoll(p, &endp, 10);
                    if (t.ndim < 4) t.shape[t.ndim++] = (int64_t)v;
                    p = endp;
                }
            } else if (strcmp(subk, "data_offsets") == 0 && *p == '[') {
                ++p;
                char *endp = NULL;
                off0 = (size_t)strtoull(p, &endp, 10);
                p = skip_ws(endp);
                if (*p == ',') ++p;
                off1 = (size_t)strtoull(p, &endp, 10);
                p = skip_ws(endp);
                if (*p == ']') ++p;
            } else {
                p = skip_json_val(p);
            }
        }
        t.offset = off0;
        t.nbytes = off1 > off0 ? (off1 - off0) : 0;
        t.data = (const uint8_t *)st->mapped + st->data_base + off0;
        if (st->n_tensors >= cap) {
            cap *= 2;
            st->tensors = (st_tensor_t *)realloc(st->tensors, (size_t)cap * sizeof(st_tensor_t));
        }
        st->tensors[st->n_tensors++] = t;
    }
    free(hdr);
    return 0;
}

static const st_tensor_t *st_find_opt(const st_file_t *st, const char *name) {
    for (int i = 0; i < st->n_tensors; ++i) {
        if (strcmp(st->tensors[i].name, name) == 0) return &st->tensors[i];
    }
    return NULL;
}

static const st_tensor_t *st_find(const st_file_t *st, const char *name) {
    const st_tensor_t *t = st_find_opt(st, name);
    if (!t) { fprintf(stderr, "FATAL: missing tensor '%s'\n", name); exit(2); }
    return t;
}

static float *st_to_f32(const st_tensor_t *t) {
    size_t n = 1;
    for (int i = 0; i < t->ndim; ++i) n *= (size_t)t->shape[i];
    float *out = (float *)malloc(n * sizeof(float));
    if (t->is_bf16) {
        const uint16_t *src = (const uint16_t *)t->data;
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
    } else {
        memcpy(out, t->data, n * sizeof(float));
    }
    return out;
}

static char **load_vocab_json(const char *path, int vocab_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *txt = (char *)malloc((size_t)sz + 1);
    if (fread(txt, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(txt); return NULL; }
    txt[sz] = '\0';
    fclose(f);

    char **vocab = (char **)calloc((size_t)vocab_size, sizeof(char *));
    const char *p = strstr(txt, "\"vocab\"");
    if (p) {
        p = strchr(p, '{');
        if (p) {
            ++p;
            char tok[256];
            while (*p) {
                p = skip_ws(p);
                if (*p == '}') break;
                if (*p == ',') { ++p; continue; }
                p = parse_json_str(p, tok, sizeof(tok));
                if (!p) break;
                p = skip_ws(p);
                if (*p == ':') ++p;
                char *endp = NULL;
                long id = strtol(p, &endp, 10);
                p = endp;
                if (id >= 0 && id < vocab_size) vocab[id] = strdup(tok);
            }
        }
    }
    free(txt);
    return vocab;
}

static void print_decoded_text(char **vocab, const int *ids, int n_ids) {
    if (!vocab) return;
    bool started = false;
    for (int i = 0; i < n_ids; ++i) {
        int id = ids[i];
        if (id < 0 || !vocab[id]) continue;
        const char *s = vocab[id];
        if (s[0] == '<' && s[1] == '|') continue; /* skip special tokens */
        if (i == 0 && strcmp(s, "\xE2\x96\x81") == 0) continue; /* leading prompt space */
        /* Replace SentencePiece U+2581 (\xE2\x96\x81) with ASCII space */
        for (const char *q = s; *q; ) {
            if ((uint8_t)q[0] == 0xE2 && (uint8_t)q[1] == 0x96 && (uint8_t)q[2] == 0x81) {
                if (started) putchar(' ');
                q += 3;
            } else {
                putchar(*q++);
                started = true;
            }
        }
    }
    putchar('\n');
}

/* The CTC head has its own BPE vocabulary. Decoder token IDs cannot index it. */
typedef struct { const char *text; int id; } c2_piece_t;
typedef struct { uint32_t pair; int result, rank; } c2_merge_t;

typedef struct {
    char **vocab;
    c2_piece_t *pieces;
    c2_merge_t *merges;
    int size, blank;
    size_t n_pieces, n_merges;
    uint32_t *charsmap;
    size_t trie_units, map_bytes, max_replacement;
} c2_ctc_tokenizer_t;

typedef struct {
    const char *text;
    int first, end;  /* half-open span in the target label sequence */
} c2_word_t;

typedef struct {
    char *text;
    int *labels;
    c2_word_t *words;
    int n_labels, n_words;
} c2_target_t;

static int c2_piece_cmp(const void *a, const void *b) {
    return strcmp(((const c2_piece_t *)a)->text, ((const c2_piece_t *)b)->text);
}

static int c2_piece_id(const c2_ctc_tokenizer_t *t, const char *text) {
    c2_piece_t key = {text, 0};
    const c2_piece_t *piece = bsearch(&key, t->pieces, t->n_pieces, sizeof(key), c2_piece_cmp);
    return piece ? piece->id : -1;
}

static int c2_merge_cmp(const void *a, const void *b) {
    uint32_t x = ((const c2_merge_t *)a)->pair, y = ((const c2_merge_t *)b)->pair;
    return (x > y) - (x < y);
}

static void c2_ctc_tokenizer_free(c2_ctc_tokenizer_t *t) {
    if (t->vocab) for (int i = 0; i < t->size; ++i) free(t->vocab[i]);
    free(t->vocab);
    free(t->pieces);
    free(t->merges);
    free(t->charsmap);
}

static int c2_ctc_tokenizer_load(c2_ctc_tokenizer_t *t, const char *path, int vocab_size) {
    t->size = vocab_size;
    if (vocab_size <= 0 || vocab_size > UINT16_MAX) return -1;
    t->vocab = load_vocab_json(path, vocab_size);
    if (!t->vocab) return -1;
    t->pieces = calloc((size_t)vocab_size, sizeof(*t->pieces));
    if (!t->pieces) return -1;
    for (int i = 0; i < vocab_size; ++i)
        if (t->vocab[i]) t->pieces[t->n_pieces++] = (c2_piece_t){t->vocab[i], i};
    qsort(t->pieces, t->n_pieces, sizeof(*t->pieces), c2_piece_cmp);
    t->blank = c2_piece_id(t, "▁");
    if (t->blank < 0) return -1;

    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    char *json = size > 0 ? malloc((size_t)size + 1) : NULL;
    if (!json || fread(json, 1, (size_t)size, f) != (size_t)size) {
        fclose(f); free(json); return -1;
    }
    fclose(f);
    json[size] = '\0';

    int rc = -1;
    const char *p = strstr(json, "\"precompiled_charsmap\"");
    p = p ? strchr(p, ':') : NULL;
    p = p ? skip_ws(p + 1) : NULL;
    if (!p || *p++ != '"') goto done;
    size_t encoded_size = strcspn(p, "\"=");
    t->charsmap = malloc(encoded_size);
    if (!t->charsmap) goto done;
    const char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    uint8_t *raw = (uint8_t *)t->charsmap;
    uint32_t bits = 0;
    int pending = 0;
    for (size_t i = 0; i < encoded_size; ++i) {
        const char *digit = strchr(alphabet, p[i]);
        if (!digit) goto done;
        bits = (bits << 6) | (uint32_t)(digit - alphabet);
        pending += 6;
        if (pending >= 8) {
            pending -= 8;
            raw[t->map_bytes++] = (uint8_t)(bits >> pending);
        }
    }
    if (t->map_bytes <= 4 || t->charsmap[0] % 4 != 0 ||
        t->charsmap[0] == 0 || t->charsmap[0] >= t->map_bytes - 4 ||
        raw[t->map_bytes - 1] != 0) goto done;
    t->trie_units = t->charsmap[0] / 4;
    for (size_t i = 4 + t->charsmap[0], start = i; i < t->map_bytes; ++i) {
        if (raw[i]) continue;
        if (i - start > t->max_replacement) t->max_replacement = i - start;
        start = i + 1;
    }

    p = strstr(json, "\"merges\"");
    p = p ? strchr(p, '[') : NULL;
    if (!p) goto done;
    size_t cap = 0;
    for (p = skip_ws(p + 1); *p == '['; p = skip_ws(p + 1)) {
        char left[256], right[256], joined[512];
        p = parse_json_str(p + 1, left, sizeof(left));
        if (!p || *skip_ws(p) != ',') goto done;
        p = parse_json_str(skip_ws(p) + 1, right, sizeof(right));
        if (!p || *skip_ws(p) != ']') goto done;
        p = skip_ws(skip_ws(p) + 1);
        int l = c2_piece_id(t, left), r = c2_piece_id(t, right);
        snprintf(joined, sizeof(joined), "%s%s", left, right);
        int id = c2_piece_id(t, joined);
        if (l < 0 || r < 0 || id < 0) goto done;
        if (t->n_merges == cap) {
            cap = cap ? cap * 2 : 1024;
            c2_merge_t *grown = realloc(t->merges, cap * sizeof(*grown));
            if (!grown) goto done;
            t->merges = grown;
        }
        t->merges[t->n_merges] = (c2_merge_t){(uint32_t)l << 16 | (uint32_t)r, id, (int)t->n_merges};
        ++t->n_merges;
        if (*p != ',') break;
    }
    if (*p != ']' || t->n_merges == 0) goto done;
    qsort(t->merges, t->n_merges, sizeof(*t->merges), c2_merge_cmp);
    rc = 0;
done:
    free(json);
    return rc;
}

/* SentencePiece Precompiled normalizer. The model stores a Darts trie followed
 * by its replacement strings. Tokenizers applies the first prefix match. */
static const char *c2_charsmap_lookup(const c2_ctc_tokenizer_t *t, const char *s, int n) {
    const uint32_t *trie = t->charsmap + 1;
    uint32_t node = 0, unit = trie[0];
    for (int i = 0; i < n; ++i) {
        uint8_t byte = (uint8_t)s[i];
        node ^= (unit >> 10) << ((unit & (1u << 9)) >> 6);
        node ^= byte;
        if (!byte || node >= t->trie_units) return NULL;
        unit = trie[node];
        if ((unit & 0x800000ffu) != byte) return NULL;
        if (unit & 0x100u) {
            node ^= (unit >> 10) << ((unit & (1u << 9)) >> 6);
            if (node >= t->trie_units) return NULL;
            size_t offset = 4 + t->charsmap[0] + (trie[node] & 0x7fffffffu);
            return offset < t->map_bytes ? (const char *)t->charsmap + offset : NULL;
        }
    }
    return NULL;
}

static char *c2_apply_charsmap(const c2_ctc_tokenizer_t *t, const char *text, int len) {
    size_t expansion = t->max_replacement > 4 ? t->max_replacement : 4;
    char *out = malloc((size_t)len * expansion + 1);
    if (!out) return NULL;
    UErrorCode err = U_ZERO_ERROR;
    UText *ut = utext_openUTF8(NULL, text, len, &err);
    UBreakIterator *breaks = ubrk_open(UBRK_CHARACTER, "root", NULL, 0, &err);
    if (U_SUCCESS(err)) ubrk_setUText(breaks, ut, &err);
    if (U_FAILURE(err)) {
        ubrk_close(breaks); utext_close(ut); free(out); return NULL;
    }
    size_t used = 0;
    int start = ubrk_first(breaks);
    for (int end; (end = ubrk_next(breaks)) != UBRK_DONE; start = end) {
        const char *repl = end - start < 6 ? c2_charsmap_lookup(t, text + start, end - start) : NULL;
        if (repl) {
            size_t n = strlen(repl);
            memcpy(out + used, repl, n);
            used += n;
            continue;
        }
        for (int i = start; i < end;) {
            int begin = i;
            U8_FWD_1(text, i, end);
            repl = c2_charsmap_lookup(t, text + begin, i - begin);
            size_t n = repl ? strlen(repl) : (size_t)(i - begin);
            memcpy(out + used, repl ? repl : text + begin, n);
            used += n;
        }
    }
    out[used] = '\0';
    ubrk_close(breaks);
    utext_close(ut);
    return out;
}

static bool c2_is_ctc_digit(UChar32 cp) {
    int cat = u_charType(cp);
    return cat == U_DECIMAL_DIGIT_NUMBER || cat == U_OTHER_NUMBER;
}

/* The shipped alignment tokenizer applies punctuation filtering after the
 * processor's NFKC + casefold. Preserve decimal points only inside numbers. */
static char *c2_normalize_word(const c2_ctc_tokenizer_t *t, const char *word) {
    int32_t bytes = (int32_t)strlen(word);
    UChar *source = malloc(((size_t)bytes + 1) * sizeof(*source));
    UChar *norm = NULL, *fold = NULL;
    char *filtered = NULL, *result = NULL;
    if (!source) goto done;
    UErrorCode err = U_ZERO_ERROR;
    int32_t len;
    u_strFromUTF8(source, bytes + 1, &len, word, bytes, &err);
    const UNormalizer2 *nfkc = unorm2_getNFKCInstance(&err);
    if (U_FAILURE(err)) goto done;
    int32_t norm_len = unorm2_normalize(nfkc, source, len, NULL, 0, &err);
    if (err != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(err)) goto done;
    norm = malloc(((size_t)norm_len + 1) * sizeof(*norm));
    if (!norm) goto done;
    err = U_ZERO_ERROR;
    unorm2_normalize(nfkc, source, len, norm, norm_len + 1, &err);
    int32_t fold_len = u_strFoldCase(NULL, 0, norm, norm_len, U_FOLD_CASE_DEFAULT, &err);
    if (err != U_BUFFER_OVERFLOW_ERROR && U_FAILURE(err)) goto done;
    fold = malloc(((size_t)fold_len + 1) * sizeof(*fold));
    filtered = malloc((size_t)fold_len * 4 + 1);
    if (!fold || !filtered) goto done;
    err = U_ZERO_ERROR;
    u_strFoldCase(fold, fold_len + 1, norm, norm_len, U_FOLD_CASE_DEFAULT, &err);
    if (U_FAILURE(err)) goto done;

    int used = 0;
    UChar32 prev = -1;
    for (int32_t i = 0; i < fold_len;) {
        UChar32 cp, next = -1;
        U16_NEXT(fold, i, fold_len, cp);
        if (i < fold_len) U16_GET(fold, 0, i, fold_len, next);
        uint32_t cat = U_GET_GC_MASK(cp);
        bool decimal = (cp == '.' || cp == 0x066b) && c2_is_ctc_digit(prev) && c2_is_ctc_digit(next);
        if (decimal) filtered[used++] = '.';
        else if (u_isUWhiteSpace(cp) || (cp >= 0x1c && cp <= 0x1f)) {
            if (used > 0 && filtered[used - 1] != ' ') filtered[used++] = ' ';
        } else if (!(cat & (U_GC_C_MASK | U_GC_P_MASK | U_GC_S_MASK))) {
            U8_APPEND_UNSAFE(filtered, used, cp);
        }
        prev = cp;
    }
    if (used > 0 && filtered[used - 1] == ' ') --used;
    filtered[used] = '\0';
    result = c2_apply_charsmap(t, filtered, used);
done:
    free(filtered); free(fold); free(norm); free(source);
    return result;
}

static int c2_bpe_word(const c2_ctc_tokenizer_t *t, const char *word, int *ids) {
    int len = (int)strlen(word), n = 0;
    if (!len) return 0;
    ids[n++] = t->blank;  /* a leading metaspace can merge into the first piece */
    for (int i = 0; i < len;) {
        int begin = i;
        U8_FWD_1(word, i, len);
        char piece[5] = {0};
        memcpy(piece, word + begin, (size_t)(i - begin));
        int id = piece[0] == ' ' ? t->blank : c2_piece_id(t, piece);
        if (id >= 0) {
            ids[n++] = id;
        } else {
            for (int j = begin; j < i; ++j) {
                char byte[7];
                snprintf(byte, sizeof(byte), "<0x%02X>", (unsigned char)word[j]);
                id = c2_piece_id(t, byte);
                if (id < 0) return -1;
                ids[n++] = id;
            }
        }
    }
    for (;;) {
        const c2_merge_t *merge = NULL;
        int index = 0;
        for (int i = 0; i + 1 < n; ++i) {
            c2_merge_t key = {.pair = (uint32_t)ids[i] << 16 | (uint32_t)ids[i + 1]};
            const c2_merge_t *hit = bsearch(&key, t->merges, t->n_merges, sizeof(key), c2_merge_cmp);
            if (hit && (!merge || hit->rank < merge->rank)) { merge = hit; index = i; }
        }
        if (!merge) break;
        ids[index] = merge->result;
        --n;
        memmove(ids + index + 1, ids + index + 2, (size_t)(n - index - 1) * sizeof(*ids));
    }
    int count = 0;
    for (int i = 0; i < n; ++i)
        if (ids[i] != t->blank) ids[count++] = ids[i];
    return count;
}

static int c2_make_target(const c2_ctc_tokenizer_t *t, const char *text, c2_target_t *target) {
    size_t len = strlen(text);
    if (!len || len >= INT32_MAX) return -1;
    int i = 0;
    while (i < (int)len) {
        UChar32 cp;
        U8_NEXT(text, i, (int)len, cp);
        if (cp < 0) return -1;
    }
    target->text = c2_apply_charsmap(t, text, (int)len);
    if (!target->text) return -1;
    for (char *p = target->text; *p;) {
        if (strncmp(p, "▁", 3) == 0) { memset(p, ' ', 3); p += 3; }
        else ++p;
    }
    target->words = malloc((strlen(target->text) + 1) * sizeof(*target->words));
    if (!target->words) return -1;
    char *save = NULL;
    for (char *word = strtok_r(target->text, " \t\r\n\v\f", &save); word;
         word = strtok_r(NULL, " \t\r\n\v\f", &save)) {
        char *norm = c2_normalize_word(t, word);
        if (!norm) return -1;
        size_t need = (size_t)target->n_labels + strlen(norm) + 1;
        if (need > (size_t)(INT32_MAX - 1) / 2) { free(norm); return -1; }
        int *labels = realloc(target->labels, need * sizeof(*labels));
        if (!labels) { free(norm); return -1; }
        target->labels = labels;
        int count = c2_bpe_word(t, norm, labels + target->n_labels);
        free(norm);
        if (count < 0) return -1;
        if (count == 0) continue;
        int first = target->n_labels;
        target->n_labels += count;
        target->words[target->n_words++] = (c2_word_t){word, first, target->n_labels};
    }
    return target->n_labels ? 0 : -1;
}

/* Stay or advance a state, or skip a blank between two distinct labels.
 * A byte per cell stores the predecessor delta; scores use two rows. */
static int c2_ctc_viterbi(const float *log_probs, int frames, int vocab, int blank,
                          const c2_target_t *target, int *starts, int *ends) {
    const int n = target->n_labels, states = 2 * n + 1;
    int repeats = 0;
    for (int i = 1; i < n; ++i) repeats += target->labels[i] == target->labels[i - 1];
    if (n > frames || repeats > frames - n || (size_t)frames > SIZE_MAX / (size_t)states) return -1;
    uint8_t *back = malloc((size_t)frames * states);
    double *scores = malloc((size_t)states * 2 * sizeof(*scores));
    if (!back || !scores) { free(back); free(scores); return -1; }
    double *prev = scores, *curr = scores + states;
    for (int s = 0; s < states; ++s) prev[s] = -INFINITY;
    prev[0] = 0.0;  /* virtual initial blank before the first frame */
    for (int t = 0; t < frames; ++t) {
        const float *prob = log_probs + (size_t)t * vocab;
        uint8_t *step = back + (size_t)t * states;
        for (int s = 0; s < states; ++s) {
            int id = (s & 1) ? target->labels[s / 2] : blank;
            double best = prev[s];
            step[s] = 0;
            if (s >= 1 && prev[s - 1] > best) { best = prev[s - 1]; step[s] = 1; }
            if ((s & 1) && s >= 3 && id != target->labels[s / 2 - 1] && prev[s - 2] > best) {
                best = prev[s - 2]; step[s] = 2;
            }
            curr[s] = best + prob[id];
        }
        double *swap = prev; prev = curr; curr = swap;
    }
    int state = prev[states - 1] > prev[states - 2] ? states - 1 : states - 2;
    int rc = -1;
    if (isfinite(prev[state])) {
        for (int i = 0; i < n; ++i) ends[i] = -1;
        for (int t = frames - 1; t >= 0; --t) {
            if (state & 1) {
                int id = state / 2;
                if (ends[id] < 0) ends[id] = t + 1;
                starts[id] = t;
            }
            state -= back[(size_t)t * states + state];
        }
        rc = 0;
    }
    free(back); free(scores);
    return rc;
}

/* =========================================================================
 * Built-in 16 kHz mono WAV -> log-Mel frontend (exact CohereAsrFeatureExtractor)
 * ========================================================================= */
static void fft512_r2(float *re, float *im) {
    const int N = 512;
    for (int i = 1, j = 0; i < N; ++i) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= N; len <<= 1) {
        float ang = -2.0f * (float)M_PI / (float)len;
        float wlr = cosf(ang), wli = sinf(ang);
        for (int i = 0; i < N; i += len) {
            float wr = 1.0f, wi = 0.0f;
            int half = len >> 1;
            for (int j = 0; j < half; ++j) {
                float ur = re[i + j], ui = im[i + j];
                float vr = re[i + j + half] * wr - im[i + j + half] * wi;
                float vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                float nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

enum { C2_SAMPLE_RATE = 16000, C2_MEL_HOP = 160 };

typedef struct {
    const float *wav, *fb, *win400;
    float *mel;
    int n_samp;
} c2_mel_frames_t;

static void c2_mel_frames_worker(int tid, int nt, int start, int end, void *arg) {
    (void)tid; (void)nt;
    const c2_mel_frames_t *a = arg;
    const float *wav = a->wav, *fb = a->fb, *win400 = a->win400;
    float *mel = a->mel;
    int n_samp = a->n_samp;
    float re[512], im[512], mag2[257];
    const float LOG_GUARD = 5.960464477539063e-8f; /* 2^-24 */

    for (int t = start; t < end; ++t) {
        int center = t * C2_MEL_HOP;
        memset(re, 0, sizeof(re));
        memset(im, 0, sizeof(im));
        for (int k = 0; k < 400; ++k) {
            int idx = center - 200 + k;
            if (idx >= 0 && idx < n_samp) re[56 + k] = wav[idx] * win400[k];
        }
        fft512_r2(re, im);
        for (int b = 0; b < 257; ++b) mag2[b] = re[b] * re[b] + im[b] * im[b];
        float *mt = mel + (size_t)t * 128;
        for (int m = 0; m < 128; ++m) {
            const float *fbm = fb + (size_t)m * 257;
            float32x4_t acc = vdupq_n_f32(0.0f);
            int b = 0;
            for (; b + 3 < 257; b += 4) acc = vfmaq_f32(acc, vld1q_f32(fbm + b), vld1q_f32(mag2 + b));
            float sum = vaddvq_f32(acc) + fbm[256] * mag2[256];
            mt[m] = logf(sum + LOG_GUARD);
        }
    }
}

static float *wav_to_mel(const char *wav_path, const float *fb, const float *win400, int *out_T, double *out_audio_s, c2_pool_t *pool) {
    FILE *f = fopen(wav_path, "rb");
    if (!f) { perror("open wav"); return NULL; }
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) != 0 || memcmp(hdr + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "FATAL: not a WAV file: %s\n", wav_path);
        fclose(f); return NULL;
    }
    uint32_t data_bytes = 0;
    uint16_t ch = 1, bps = 16;
    uint32_t sr = 16000;
    while (!feof(f)) {
        uint8_t chdr[8];
        if (fread(chdr, 1, 8, f) != 8) break;
        uint32_t csz = 0;
        memcpy(&csz, chdr + 4, 4);
        if (memcmp(chdr, "fmt ", 4) == 0) {
            uint8_t fmt[16];
            if (fread(fmt, 1, 16, f) != 16) break;
            memcpy(&ch, fmt + 2, 2);
            memcpy(&sr, fmt + 4, 4);
            memcpy(&bps, fmt + 14, 2);
            if (csz > 16) fseek(f, (long)(csz - 16), SEEK_CUR);
        } else if (memcmp(chdr, "data", 4) == 0) {
            data_bytes = csz;
            break;
        } else {
            fseek(f, (long)csz, SEEK_CUR);
        }
    }
    if (sr < 8000u || sr > 192000u || ch < 1u || ch > 8u || bps != 16u ||
        data_bytes < (uint32_t)(2u * ch) || (data_bytes % (2u * ch)) != 0 || data_bytes > 256u * 1024u * 1024u) {
        fprintf(stderr, "FATAL: expected 16-bit PCM WAV (8-192kHz, 1-8ch; got sr=%u ch=%u bps=%u bytes=%u)\n", sr, ch, bps, data_bytes);
        fclose(f); return NULL;
    }
    int n_frames_in = (int)(data_bytes / (2u * ch));
    int16_t *pcm = (int16_t *)malloc(data_bytes);
    if (!pcm || fread(pcm, 1, data_bytes, f) != data_bytes) { free(pcm); fclose(f); return NULL; }
    fclose(f);

    int n_samp = n_frames_in;
    float *mono = NULL;
    if (sr == C2_SAMPLE_RATE && ch == 1u) {
        /* Exact fast path for native 16 kHz mono WAV (bit-identical to reference). */
        float *wav = (float *)malloc((size_t)n_samp * sizeof(float));
        if (!wav) { free(pcm); return NULL; }
        wav[0] = (float)pcm[0] / 32768.0f;
        for (int i = 1; i < n_samp; ++i)
            wav[i] = (float)pcm[i] / 32768.0f - 0.97f * ((float)pcm[i - 1] / 32768.0f);
        free(pcm);
        mono = wav;
    } else {
        /* Downmix multi-channel to mono float, then resample to 16 kHz (box-average when downsampling, linear when upsampling). */
        float *src = (float *)malloc((size_t)n_frames_in * sizeof(float));
        if (!src) { free(pcm); return NULL; }
        const float inv_ch = 1.0f / ((float)ch * 32768.0f);
        for (int i = 0; i < n_frames_in; ++i) {
            float acc = 0.0f;
            const int16_t *fr = pcm + (size_t)i * ch;
            for (uint16_t c = 0; c < ch; ++c) acc += (float)fr[c];
            src[i] = acc * inv_ch;
        }
        free(pcm);
        if (sr != C2_SAMPLE_RATE) {
            double ratio = (double)sr / (double)C2_SAMPLE_RATE;
            n_samp = (int)((double)n_frames_in / ratio);
            if (n_samp < 1) n_samp = 1;
            float *rs = (float *)malloc((size_t)n_samp * sizeof(float));
            if (!rs) { free(src); return NULL; }
            if (sr > C2_SAMPLE_RATE) {
                for (int i = 0; i < n_samp; ++i) {
                    int a = (int)((double)i * ratio);
                    int b = (int)((double)(i + 1) * ratio);
                    if (b <= a) b = a + 1;
                    if (b > n_frames_in) b = n_frames_in;
                    float acc = 0.0f;
                    for (int k = a; k < b; ++k) acc += src[k];
                    rs[i] = acc / (float)(b - a);
                }
            } else {
                for (int i = 0; i < n_samp; ++i) {
                    double pos = (double)i * ratio;
                    int i0 = (int)pos;
                    int i1 = (i0 + 1 < n_frames_in) ? (i0 + 1) : (n_frames_in - 1);
                    float frac = (float)(pos - (double)i0);
                    rs[i] = src[i0] * (1.0f - frac) + src[i1] * frac;
                }
            }
            free(src);
            src = rs;
        }
        /* Apply 0.97 preemphasis in-place (reverse order to avoid extra allocation). */
        for (int i = n_samp - 1; i >= 1; --i) src[i] -= 0.97f * src[i - 1];
        mono = src;
    }
    *out_audio_s = (double)n_samp / C2_SAMPLE_RATE;
    float *wav = mono;
    /* Center-padded STFT (n_fft=512, hop=160, win=400 centered at +56) */
    int valid_frames = n_samp / C2_MEL_HOP;
    int T_mel = valid_frames + 1;
    float *mel = (float *)calloc((size_t)T_mel * 128, sizeof(float));
    c2_mel_frames_t frames = {wav, fb, win400, mel, n_samp};
    if (pool) pool_run(pool, c2_mel_frames_worker, &frames, T_mel);
    else c2_mel_frames_worker(0, 1, 0, T_mel, &frames);
    free(wav);

    /* Per-feature normalization over valid_frames, masking frame >= valid_frames to 0 */
    for (int m = 0; m < 128; ++m) {
        double mean = 0.0;
        for (int t = 0; t < valid_frames; ++t) mean += mel[(size_t)t * 128 + m];
        if (valid_frames > 0) mean /= (double)valid_frames;
        double var = 0.0;
        for (int t = 0; t < valid_frames; ++t) {
            double d = mel[(size_t)t * 128 + m] - mean;
            var += d * d;
        }
        float inv_std = valid_frames > 1
            ? 1.0f / (sqrtf((float)(var / (double)(valid_frames - 1))) + 1e-5f)
            : 1.0f;
        float mf = (float)mean;
        for (int t = 0; t < valid_frames; ++t) mel[(size_t)t * 128 + m] = (mel[(size_t)t * 128 + m] - mf) * inv_std;
        for (int t = valid_frames; t < T_mel; ++t) mel[(size_t)t * 128 + m] = 0.0f;
    }
    *out_T = T_mel;
    return mel;
}

/* =========================================================================
 * Model config & structures
 * ========================================================================= */
typedef struct {
    int enc_d, enc_layers, enc_heads, enc_head_dim, enc_ff;
    int conv_k, sub_c, n_mels;
    float rms_eps, rope_theta;
    int dec_d, dec_layers, dec_heads, dec_kv_heads, dec_head_dim, dec_ff;
    int vocab_size, eos_id;
    int ctc_layer, ctc_vocab, subsampling_factor;
} c2_cfg_t;

typedef struct {
    const uint16_t *bf16;
    float *bias;
    int N, K;
    uint32_t hmx_off;
    const uint8_t *q4;
} c2_lin_t;

typedef struct {
    float *norm_ff1, *norm_sa, *norm_conv, *norm_ff2;
    c2_lin_t ff1_gate, ff1_up, ff1_down;
    c2_lin_t sa_q, sa_k, sa_v, sa_o;
    float *sa_q_norm, *sa_k_norm;
    c2_lin_t conv_pw1, conv_pw2;
    float *dw_w, *dw_b;
    c2_lin_t ff2_gate, ff2_up, ff2_down;
} c2_enc_layer_t;

typedef struct {
    float *self_norm, *cross_norm, *ffn_norm;
    c2_lin_t sa_q, sa_k, sa_v, sa_o;
    float *sa_q_norm, *sa_k_norm;
    c2_lin_t ca_q, ca_k, ca_v, ca_o;
    float *ca_q_norm, *ca_k_norm;
    c2_lin_t ffn_gate, ffn_up, ffn_down;
} c2_dec_layer_t;

typedef void *(*fn_rpcmem_alloc_t)(uint64_t);
typedef void (*fn_rpcmem_free_t)(void *);
typedef int32_t (*fn_npu_open_t)(uint64_t *);
typedef int32_t (*fn_npu_close_t)(uint64_t);
typedef int32_t (*fn_ring_open_t)(uint64_t, const void *, uint32_t, void *, uint32_t, hexrt_hmx_ring_t **);
typedef int32_t (*fn_ring_gemm_t)(hexrt_hmx_ring_t *, hexrt_npu_gemm_f16_t *);
typedef int32_t (*fn_ring_close_t)(hexrt_hmx_ring_t *);

typedef struct {
    void *dl;
    fn_rpcmem_alloc_t rpcmem_alloc;
    fn_rpcmem_free_t rpcmem_free;
    fn_npu_open_t npu_open;
    fn_npu_close_t npu_close;
    fn_ring_open_t ring_open;
    fn_ring_gemm_t ring_gemm;
    fn_ring_close_t ring_close;

    uint64_t npu_handle;
    void *w_arena;
    uint32_t w_arena_bytes;
    void *ws_arena;
    uint32_t ws_arena_bytes;
    hexrt_hmx_ring_t *ring;
    bool active;
    bool stream_mode; /* true = 1-layer streaming rpcmem arena (low-mem / 2B) */
} c2_hmx_t;

typedef struct {
    c2_cfg_t cfg;
    st_file_t st;
    c2_pool_t pool;
    c2_hmx_t hmx;
    char **vocab;

    float *fe_fb, *fe_win; /* preprocessor.featurizer.{fb,window} */
    float *sub_c0_w, *sub_c0_b, *sub_c2_w, *sub_c2_b, *sub_c3_w, *sub_c3_b, *sub_c5_w, *sub_c5_b, *sub_c6_w, *sub_c6_b;
    c2_lin_t sub_out;

    c2_enc_layer_t *enc;
    float *enc_final_norm;
    c2_lin_t aux_ctc_head; /* aux_ctc.heads.8.net.1 [14965, enc_d] */
    bool has_aux_ctc;

    c2_lin_t enc_bridge;
    const uint16_t *tok_emb;
    c2_dec_layer_t *dec;
    float *dec_final_norm;
    c2_lin_t lm_head;
    uint8_t *dec_q4_weights;
    size_t dec_q4_bytes;

    double t_fe_ms, t_sub_ms, t_enc_gemm_ms, t_enc_hmx_dsp_ms, t_enc_pack_ms;
    double t_enc_attn_ms, t_enc_conv_ms, t_enc_norm_ms, t_enc_act_ms, t_ctc_ms;
    double t_cross_kv_ms, t_dec_ms;
} c2_model_t;

static c2_model_t *g_active_model = NULL;

static void c2_hmx_cleanup(void) {
    if (g_active_model && g_active_model->hmx.active) {
        c2_hmx_t *h = &g_active_model->hmx;
        if (h->ring) { h->ring_close(h->ring); h->ring = NULL; }
        if (h->ws_arena) { h->rpcmem_free(h->ws_arena); h->ws_arena = NULL; }
        if (h->w_arena) { h->rpcmem_free(h->w_arena); h->w_arena = NULL; }
        if (h->npu_handle) { h->npu_close(h->npu_handle); h->npu_handle = 0; }
        h->active = false;
    }
}

/* =========================================================================
 * FP16 HMX tile packers / unpackers
 * ========================================================================= */
typedef struct { const uint16_t *bf16; uint16_t *dst; int N, K; } pack_b_arg_t;

static void pack_b_worker(int tid, int nt_thr, int start, int end, void *p) {
    (void)tid; (void)nt_thr;
    pack_b_arg_t *a = (pack_b_arg_t *)p;
    int K = a->K, kt_max = K / 32;
    for (int nt = start; nt < end; ++nt) {
        for (int kt = 0; kt < kt_max; ++kt) {
            uint16_t *tile = a->dst + ((size_t)nt * kt_max + kt) * 1024;
            for (int r = 0; r < 32; ++r) {
                int k = kt * 32 + r;
                uint16_t *row_out = tile + (r >> 1) * 64 + (r & 1);
                for (int c = 0; c < 32; ++c) {
                    int n = nt * 32 + c;
                    row_out[2 * c] = f32_to_f16_bits(bf16_to_f32(a->bf16[(size_t)n * K + k]));
                }
            }
        }
    }
}

typedef struct { const float *x; uint16_t *dst; int M, Mp, K; } pack_a_arg_t;

static void pack_a_worker(int tid, int nt_thr, int start, int end, void *p) {
    (void)tid; (void)nt_thr;
    pack_a_arg_t *a = (pack_a_arg_t *)p;
    int M = a->M, K = a->K, kt_max = K / 32;
    for (int idx = start; idx < end; ++idx) {
        int mt = idx / kt_max, kt = idx % kt_max;
        uint16_t *tile = a->dst + (size_t)idx * 1024;
        for (int r = 0; r < 32; ++r) {
            int m = mt * 32 + r;
            uint16_t *row_out = tile + (r >> 1) * 64 + (r & 1);
            if (m < M) {
                const float *src = a->x + (size_t)m * K + kt * 32;
                for (int c = 0; c < 32; ++c) row_out[2 * c] = f32_to_f16_bits(src[c]);
            } else {
                for (int c = 0; c < 32; ++c) row_out[2 * c] = 0;
            }
        }
    }
}

typedef struct { const uint16_t *src; float *y; const float *bias; int M, N; } unpack_c_arg_t;

static void unpack_c_worker(int tid, int nt_thr, int start, int end, void *p) {
    (void)tid; (void)nt_thr;
    unpack_c_arg_t *a = (unpack_c_arg_t *)p;
    int M = a->M, N = a->N, nt_max = N / 32;
    for (int idx = start; idx < end; ++idx) {
        int mt = idx / nt_max, nt = idx % nt_max;
        const uint16_t *tile = a->src + (size_t)idx * 1024;
        const float *b = a->bias ? (a->bias + nt * 32) : NULL;
        for (int r = 0; r < 32; ++r) {
            int m = mt * 32 + r;
            if (m >= M) break;
            float *dst = a->y + (size_t)m * N + nt * 32;
            const uint16_t *row_in = tile + (r >> 1) * 64 + (r & 1);
            if (b) {
                for (int c = 0; c < 32; ++c) dst[c] = f16_bits_to_f32(row_in[2 * c]) + b[c];
            } else {
                for (int c = 0; c < 32; ++c) dst[c] = f16_bits_to_f32(row_in[2 * c]);
            }
        }
    }
}

/* =========================================================================
 * NEON BF16 GEMV/GEMM (vbfdotq_f32 + PLDL1STRM)
 * ========================================================================= */
typedef struct {
    const bfloat16_t *x_bf16, *w_bf16;
    const float *bias;
    float *y;
    int M, N, K;
} bf16_gemm_arg_t;

static void bf16_gemm_worker(int tid, int nt_thr, int start, int end, void *p) {
    (void)tid; (void)nt_thr;
    bf16_gemm_arg_t *a = (bf16_gemm_arg_t *)p;
    int M = a->M, N = a->N, K = a->K;
    if (M == 1) {
        const bfloat16_t *x = a->x_bf16;
        int n = start;
        for (; n + 3 < end; n += 4) {
            const bfloat16_t *w0 = a->w_bf16 + (size_t)(n + 0) * K;
            const bfloat16_t *w1 = a->w_bf16 + (size_t)(n + 1) * K;
            const bfloat16_t *w2 = a->w_bf16 + (size_t)(n + 2) * K;
            const bfloat16_t *w3 = a->w_bf16 + (size_t)(n + 3) * K;
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            for (int k = 0; k + 7 < K; k += 8) {
                __builtin_prefetch(w0 + k + 64, 0, 0);
                __builtin_prefetch(w1 + k + 64, 0, 0);
                __builtin_prefetch(w2 + k + 64, 0, 0);
                __builtin_prefetch(w3 + k + 64, 0, 0);
                bfloat16x8_t vx = vld1q_bf16(x + k);
                acc0 = vbfdotq_f32(acc0, vx, vld1q_bf16(w0 + k));
                acc1 = vbfdotq_f32(acc1, vx, vld1q_bf16(w1 + k));
                acc2 = vbfdotq_f32(acc2, vx, vld1q_bf16(w2 + k));
                acc3 = vbfdotq_f32(acc3, vx, vld1q_bf16(w3 + k));
            }
            float s0 = vaddvq_f32(acc0), s1 = vaddvq_f32(acc1), s2 = vaddvq_f32(acc2), s3 = vaddvq_f32(acc3);
            if (a->bias) { s0 += a->bias[n]; s1 += a->bias[n + 1]; s2 += a->bias[n + 2]; s3 += a->bias[n + 3]; }
            a->y[n] = s0; a->y[n + 1] = s1; a->y[n + 2] = s2; a->y[n + 3] = s3;
        }
        for (; n < end; ++n) {
            const bfloat16_t *w0 = a->w_bf16 + (size_t)n * K;
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            for (int k = 0; k + 7 < K; k += 8) acc0 = vbfdotq_f32(acc0, vld1q_bf16(x + k), vld1q_bf16(w0 + k));
            a->y[n] = vaddvq_f32(acc0) + (a->bias ? a->bias[n] : 0.0f);
        }
        return;
    }
    for (int n = start; n < end; ++n) {
        const bfloat16_t *w = a->w_bf16 + (size_t)n * K;
        float b = a->bias ? a->bias[n] : 0.0f;
        int m = 0;
        for (; m + 3 < M; m += 4) {
            const bfloat16_t *x0 = a->x_bf16 + (size_t)(m + 0) * K;
            const bfloat16_t *x1 = a->x_bf16 + (size_t)(m + 1) * K;
            const bfloat16_t *x2 = a->x_bf16 + (size_t)(m + 2) * K;
            const bfloat16_t *x3 = a->x_bf16 + (size_t)(m + 3) * K;
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            for (int k = 0; k + 7 < K; k += 8) {
                bfloat16x8_t vw = vld1q_bf16(w + k);
                acc0 = vbfdotq_f32(acc0, vld1q_bf16(x0 + k), vw);
                acc1 = vbfdotq_f32(acc1, vld1q_bf16(x1 + k), vw);
                acc2 = vbfdotq_f32(acc2, vld1q_bf16(x2 + k), vw);
                acc3 = vbfdotq_f32(acc3, vld1q_bf16(x3 + k), vw);
            }
            a->y[(size_t)(m + 0) * N + n] = vaddvq_f32(acc0) + b;
            a->y[(size_t)(m + 1) * N + n] = vaddvq_f32(acc1) + b;
            a->y[(size_t)(m + 2) * N + n] = vaddvq_f32(acc2) + b;
            a->y[(size_t)(m + 3) * N + n] = vaddvq_f32(acc3) + b;
        }
        for (; m < M; ++m) {
            const bfloat16_t *xm = a->x_bf16 + (size_t)m * K;
            float32x4_t acc0 = vdupq_n_f32(0.0f);
            for (int k = 0; k + 7 < K; k += 8) acc0 = vbfdotq_f32(acc0, vld1q_bf16(xm + k), vld1q_bf16(w + k));
            a->y[(size_t)m * N + n] = vaddvq_f32(acc0) + b;
        }
    }
}

static void c2_f32_to_bf16_buf(const float *x, bfloat16_t *dst, size_t n) {
    size_t i = 0;
    for (; i + 3 < n; i += 4) vst1_bf16(dst + i, vcvt_bf16_f32(vld1q_f32(x + i)));
    for (; i < n; ++i) {
        uint32_t u; memcpy(&u, &x[i], 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        uint16_t h = (uint16_t)(u >> 16);
        memcpy(&dst[i], &h, 2);
    }
}

/* Quantize x[k] into Q8 blocks of 32 (scale + int8 + block-sum) with NEON. */
static void c2_quant_x_q8(const float *x, uint32_t k, int8_t *xq, float *xs, int32_t *xsum) {
    for (uint32_t b = 0; b < k / 32; ++b) {
        const float *p = x + b * 32;
        float32x4_t v[8];
        float32x4_t am = vdupq_n_f32(0.0f);
        for (int i = 0; i < 8; ++i) { v[i] = vld1q_f32(p + 4 * i); am = vmaxq_f32(am, vabsq_f32(v[i])); }
        const float amax = vmaxvq_f32(am);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xs[b] = d;
        const float32x4_t vid = vdupq_n_f32(id);
        int16x8_t q16[4];
        for (int i = 0; i < 4; ++i) {
            int32x4_t a = vcvtnq_s32_f32(vmulq_f32(v[2 * i], vid));
            int32x4_t c = vcvtnq_s32_f32(vmulq_f32(v[2 * i + 1], vid));
            q16[i] = vcombine_s16(vqmovn_s32(a), vqmovn_s32(c));
        }
        vst1q_s8(xq + b * 32,      vcombine_s8(vqmovn_s16(q16[0]), vqmovn_s16(q16[1])));
        vst1q_s8(xq + b * 32 + 16, vcombine_s8(vqmovn_s16(q16[2]), vqmovn_s16(q16[3])));
        int16x8_t s16 = vaddq_s16(vaddq_s16(q16[0], q16[1]), vaddq_s16(q16[2], q16[3]));
        xsum[b] = vaddlvq_s16(s16);
    }
}

/* Q4_0 blocks use the same four-row layout and unsigned/signed dot
 * convention as hexengine. Each vector contains four nibbles per output row. */
enum { C2_Q4_BLOCK = 72 };

typedef struct {
    const c2_lin_t *lin;
    uint8_t *packed;
} c2_pack_q4_t;

static void c2_pack_q4_worker(int tid, int nt, int start, int end, void *arg) {
    (void)tid; (void)nt;
    const c2_pack_q4_t *p = arg;
    const c2_lin_t *lin = p->lin;
    int nb = lin->K / 32;
    for (int g = start; g < end; ++g) {
        for (int b = 0; b < nb; ++b) {
            uint8_t *block = p->packed + ((size_t)g * nb + b) * C2_Q4_BLOCK;
            for (int r = 0; r < 4; ++r) {
                float w[32], max_w = 0.0f;
                const uint16_t *src = lin->bf16 + (size_t)(4 * g + r) * lin->K + 32 * b;
                for (int k = 0; k < 32; ++k) {
                    w[k] = bf16_to_f32(src[k]);
                    if (fabsf(w[k]) > fabsf(max_w)) max_w = w[k];
                }
                float d = max_w / -8.0f;
                float inv = d != 0.0f ? 1.0f / d : 0.0f;
                uint16_t scale = f32_to_f16_bits(d);
                memcpy(block + 2 * r, &scale, sizeof(scale));
                for (int k = 0; k < 16; ++k) {
                    int lo = (int)(w[k] * inv + 8.5f);
                    int hi = (int)(w[k + 16] * inv + 8.5f);
                    if (lo > 15) lo = 15;
                    if (hi > 15) hi = 15;
                    block[8 + (k / 4) * 16 + r * 4 + k % 4] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
    }
}

typedef struct {
    const c2_lin_t *lin;
    const int8_t *x;
    const float *scales;
    const int32_t *sums;
    float *y;
} c2_q4_gemv_t;

static void c2_q4_gemv_worker(int tid, int nt, int start, int end, void *arg) {
    (void)tid; (void)nt;
    const c2_q4_gemv_t *a = arg;
    int nb = a->lin->K / 32;
    uint8x16_t mask = vdupq_n_u8(15);
    for (int g = start; g < end; ++g) {
        const uint8_t *w = a->lin->q4 + (size_t)g * nb * C2_Q4_BLOCK;
        float32x4_t sum[2] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        for (int b = 0; b < nb; ++b, w += C2_Q4_BLOCK) {
            if (b + 6 < nb) {
                __builtin_prefetch(w + 6 * C2_Q4_BLOCK, 0, 0);
                __builtin_prefetch(w + 6 * C2_Q4_BLOCK + 64, 0, 0);
            }
            int8x16_t x_lo = vld1q_s8(a->x + b * 32);
            int8x16_t x_hi = vld1q_s8(a->x + b * 32 + 16);
            uint8x16_t v0 = vld1q_u8(w + 8), v1 = vld1q_u8(w + 24);
            uint8x16_t v2 = vld1q_u8(w + 40), v3 = vld1q_u8(w + 56);
            int32x4_t lo = vusdotq_laneq_s32(vdupq_n_s32(0), vandq_u8(v0, mask), x_lo, 0);
            int32x4_t hi = vusdotq_laneq_s32(vdupq_n_s32(0), vshrq_n_u8(v0, 4), x_hi, 0);
            lo = vusdotq_laneq_s32(lo, vandq_u8(v1, mask), x_lo, 1);
            hi = vusdotq_laneq_s32(hi, vshrq_n_u8(v1, 4), x_hi, 1);
            lo = vusdotq_laneq_s32(lo, vandq_u8(v2, mask), x_lo, 2);
            hi = vusdotq_laneq_s32(hi, vshrq_n_u8(v2, 4), x_hi, 2);
            lo = vusdotq_laneq_s32(lo, vandq_u8(v3, mask), x_lo, 3);
            hi = vusdotq_laneq_s32(hi, vshrq_n_u8(v3, 4), x_hi, 3);
            int32x4_t dot = vsubq_s32(vaddq_s32(lo, hi), vdupq_n_s32(8 * a->sums[b]));
            float32x4_t d = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16((const uint16_t *)w)));
            sum[b % 2] = vfmaq_f32(sum[b % 2], vcvtq_f32_s32(dot), vmulq_n_f32(d, a->scales[b]));
        }
        float32x4_t result = vaddq_f32(sum[0], sum[1]);
        if (a->lin->bias) result = vaddq_f32(result, vld1q_f32(a->lin->bias + g * 4));
        vst1q_f32(a->y + g * 4, result);
    }
}

static void c2_linear_cpu(c2_model_t *m, const float *x, const c2_lin_t *lin, float *y, int M, bfloat16_t *x_bf16_tmp) {
    c2_f32_to_bf16_buf(x, x_bf16_tmp, (size_t)M * lin->K);
    bf16_gemm_arg_t arg = {
        .x_bf16 = x_bf16_tmp, .w_bf16 = (const bfloat16_t *)lin->bf16,
        .bias = lin->bias, .y = y, .M = M, .N = lin->N, .K = lin->K,
    };
    pool_run(&m->pool, bf16_gemm_worker, &arg, lin->N);
}

static void c2_linear_dec(c2_model_t *m, const float *x, const c2_lin_t *lin,
                          float *y, bfloat16_t *tmp) {
    if (!lin->q4) {
        c2_linear_cpu(m, x, lin, y, 1, tmp);
        return;
    }
    int8_t qx[lin->K];
    float scales[lin->K / 32];
    int32_t sums[lin->K / 32];
    c2_quant_x_q8(x, (uint32_t)lin->K, qx, scales, sums);
    c2_q4_gemv_t args = {lin, qx, scales, sums, y};
    pool_run(&m->pool, c2_q4_gemv_worker, &args, lin->N / 4);
}

static void c2_pack_layer_stream(c2_model_t *m, c2_enc_layer_t *e) {
    double tp0 = now_ms();
    c2_lin_t *lins[12] = {
        &e->ff1_gate, &e->ff1_up, &e->ff1_down,
        &e->sa_q, &e->sa_k, &e->sa_v, &e->sa_o,
        &e->conv_pw1, &e->conv_pw2,
        &e->ff2_gate, &e->ff2_up, &e->ff2_down
    };
    uint32_t off = 0;
    for (int i = 0; i < 12; ++i) {
        lins[i]->hmx_off = off;
        pack_b_arg_t pb = {
            .bf16 = lins[i]->bf16,
            .dst = (uint16_t *)((uint8_t *)m->hmx.w_arena + off),
            .N = lins[i]->N, .K = lins[i]->K,
        };
        pool_run(&m->pool, pack_b_worker, &pb, lins[i]->N / 32);
        off = rup32(off + (uint32_t)((size_t)lins[i]->N * lins[i]->K * 2), 4096u);
    }
    m->t_enc_pack_ms += now_ms() - tp0;
}

static void c2_linear_enc_ex(c2_model_t *m, const float *x, const c2_lin_t *lin, float *y, int M, bfloat16_t *x_bf16_tmp, bool use_hmx, bool reuse_a) {
    double t0 = now_ms();
    if (!use_hmx || !m->hmx.active || lin->hmx_off == UINT32_MAX) {
        c2_linear_cpu(m, x, lin, y, M, x_bf16_tmp);
        m->t_enc_gemm_ms += now_ms() - t0;
        return;
    }
    int K = lin->K, N = lin->N;
    const int SLAB = 256;
    uint16_t *a_base = (uint16_t *)m->hmx.ws_arena;
    uint32_t c_off_bytes = rup32((uint32_t)SLAB * (uint32_t)K * 2u, 4096u);
    uint16_t *c_base = (uint16_t *)((uint8_t *)m->hmx.ws_arena + c_off_bytes);
    const uint16_t *b_ptr = (const uint16_t *)((const uint8_t *)m->hmx.w_arena + lin->hmx_off);

    for (int r0 = 0; r0 < M; r0 += SLAB) {
        int rows = M - r0;
        if (rows > SLAB) rows = SLAB;
        int mp = (int)rup32((uint32_t)rows, 32u);

        if (!(reuse_a && M <= SLAB)) {
            double tp0 = now_ms();
            pack_a_arg_t pa = { .x = x + (size_t)r0 * K, .dst = a_base, .M = rows, .Mp = mp, .K = K };
            pool_run(&m->pool, pack_a_worker, &pa, (mp / 32) * (K / 32));
            m->t_enc_pack_ms += now_ms() - tp0;
        }

        hexrt_npu_gemm_f16_t req;
        memset(&req, 0, sizeof(req));
        req.a = a_base; req.b = b_ptr; req.c = c_base;
        req.m = (uint32_t)mp; req.n = (uint32_t)N; req.k = (uint32_t)K;
        req.repeats = 1; req.use_dma64 = 1;
        int32_t rc = m->hmx.ring_gemm(m->hmx.ring, &req);
        if (rc != 0 || req.status != 0) {
            fprintf(stderr, "FATAL: HMX ring_gemm failed rc=%d status=%d (m=%d n=%d k=%d)\n", rc, req.status, mp, N, K);
            exit(3);
        }
        m->t_enc_hmx_dsp_ms += (double)req.dsp_qtimer_ticks / 19200.0;

        double tu0 = now_ms();
        unpack_c_arg_t uc = { .src = c_base, .y = y + (size_t)r0 * N, .bias = lin->bias, .M = rows, .N = N };
        pool_run(&m->pool, unpack_c_worker, &uc, (mp / 32) * (N / 32));
        m->t_enc_pack_ms += now_ms() - tu0;
    }
    m->t_enc_gemm_ms += now_ms() - t0;
}

static void c2_linear_enc(c2_model_t *m, const float *x, const c2_lin_t *lin, float *y, int M, bfloat16_t *x_bf16_tmp, bool use_hmx) {
    c2_linear_enc_ex(m, x, lin, y, M, x_bf16_tmp, use_hmx, false);
}

/* =========================================================================
 * Parallelized Elementwise, RMSNorm, QK-Norm+RoPE, Subsampling, Conv, Attn
 * ========================================================================= */
static void rms_norm_rows(const float *x, const float *w, float *y, int M, int D, float eps) {
    for (int m = 0; m < M; ++m) {
        const float *xm = x + (size_t)m * D;
        float *ym = y + (size_t)m * D;
        float32x4_t vsum = vdupq_n_f32(0.0f);
        int d = 0;
        for (; d + 3 < D; d += 4) { float32x4_t v = vld1q_f32(xm + d); vsum = vfmaq_f32(vsum, v, v); }
        float ss = vaddvq_f32(vsum);
        for (; d < D; ++d) ss += xm[d] * xm[d];
        float inv = 1.0f / sqrtf(ss / (float)D + eps);
        float32x4_t vinv = vdupq_n_f32(inv);
        d = 0;
        for (; d + 3 < D; d += 4) vst1q_f32(ym + d, vmulq_f32(vmulq_f32(vld1q_f32(xm + d), vinv), vld1q_f32(w + d)));
        for (; d < D; ++d) ym[d] = xm[d] * inv * w[d];
    }
}

typedef struct { const float *x, *w; float *y; int D; float eps; } par_norm_arg_t;
static void par_norm_worker(int tid, int nt, int s, int e, void *p) {
    (void)tid; (void)nt;
    par_norm_arg_t *a = (par_norm_arg_t *)p;
    rms_norm_rows(a->x + (size_t)s * a->D, a->w, a->y + (size_t)s * a->D, e - s, a->D, a->eps);
}
static void rms_norm_par(c2_pool_t *pool, const float *x, const float *w, float *y, int M, int D, float eps) {
    par_norm_arg_t arg = { x, w, y, D, eps };
    pool_run(pool, par_norm_worker, &arg, M);
}

typedef struct { float *g; const float *u; int row_len; } swiglu_arg_t;
static void swiglu_worker(int tid, int nt, int s, int e, void *p) {
    (void)tid; (void)nt;
    swiglu_arg_t *a = (swiglu_arg_t *)p;
    size_t i0 = (size_t)s * a->row_len, i1 = (size_t)e * a->row_len;
    for (size_t i = i0; i < i1; ++i) a->g[i] = silu_f32(a->g[i]) * a->u[i];
}

typedef struct { const float *pw1; float *glu; int D; } glu_arg_t;
static void glu_worker(int tid, int nt, int s, int e, void *p) {
    (void)tid; (void)nt;
    glu_arg_t *a = (glu_arg_t *)p;
    int D = a->D;
    for (int t = s; t < e; ++t) {
        const float *p1 = a->pw1 + (size_t)t * 2 * D;
        float *go = a->glu + (size_t)t * D;
        for (int d = 0; d < D; ++d) go[d] = p1[d] * sigmoid_f32(p1[d + D]);
    }
}

typedef struct { float *x; const float *dx; float scale; int D; } res_add_arg_t;
static void res_add_worker(int tid, int nt, int s, int e, void *p) {
    (void)tid; (void)nt;
    res_add_arg_t *a = (res_add_arg_t *)p;
    size_t i0 = (size_t)s * a->D, i1 = (size_t)e * a->D;
    float32x4_t vs = vdupq_n_f32(a->scale);
    size_t i = i0;
    for (; i + 3 < i1; i += 4) vst1q_f32(a->x + i, vfmaq_f32(vld1q_f32(a->x + i), vld1q_f32(a->dx + i), vs));
    for (; i < i1; ++i) a->x[i] += a->scale * a->dx[i];
}

static void apply_rope_table(float *x, const float *cos_row, const float *sin_row, int n_heads, int head_dim) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float *xh = x + (size_t)h * head_dim;
        for (int i = 0; i < half; ++i) {
            float c = cos_row[i], s = sin_row[i];
            float x1 = xh[i], x2 = xh[i + half];
            xh[i]        = x1 * c - x2 * s;
            xh[i + half] = x2 * c + x1 * s;
        }
    }
}

static void apply_rope_inplace(float *x, int pos, int n_heads, int head_dim, float theta) {
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float *xh = x + (size_t)h * head_dim;
        for (int i = 0; i < half; ++i) {
            float freq = (float)pos / powf(theta, (float)(2 * i) / (float)head_dim);
            float c = cosf(freq), s = sinf(freq);
            float x1 = xh[i], x2 = xh[i + half];
            xh[i] = x1 * c - x2 * s;
            xh[i + half] = x2 * c + x1 * s;
        }
    }
}

typedef struct {
    float *q, *k;
    const float *qn, *kn, *rcos, *rsin;
    int D, H, hd;
    float eps;
} qk_rope_arg_t;

static void qk_rope_worker(int tid, int nt, int s, int e, void *p) {
    (void)tid; (void)nt;
    qk_rope_arg_t *a = (qk_rope_arg_t *)p;
    int half = a->hd / 2;
    for (int t = s; t < e; ++t) {
        float *qt = a->q + (size_t)t * a->D;
        float *kt = a->k + (size_t)t * a->D;
        rms_norm_rows(qt, a->qn, qt, a->H, a->hd, a->eps);
        rms_norm_rows(kt, a->kn, kt, a->H, a->hd, a->eps);
        apply_rope_table(qt, a->rcos + (size_t)t * half, a->rsin + (size_t)t * half, a->H, a->hd);
        apply_rope_table(kt, a->rcos + (size_t)t * half, a->rsin + (size_t)t * half, a->H, a->hd);
    }
}

/* Parallelized Subsampling Conv2d */
typedef struct { const float *in, *w, *b; float *out; int H, W, OH, OW; } sub_c0_arg_t;
static void sub_c0_worker(int tid, int nt, int start, int end, void *p) {
    (void)tid; (void)nt;
    sub_c0_arg_t *a = (sub_c0_arg_t *)p;
    int H = a->H, W = a->W, OH = a->OH, OW = a->OW;
    for (int oc = start; oc < end; ++oc) {
        const float *wk = a->w + oc * 9;
        float bias = a->b[oc];
        float *dst = a->out + (size_t)oc * OH * OW;
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                float sum = bias;
                for (int kh = 0; kh < 3; ++kh) {
                    int ih = oh * 2 + kh - 1;
                    if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        int iw = ow * 2 + kw - 1;
                        if (iw < 0 || iw >= W) continue;
                        sum += a->in[(size_t)ih * W + iw] * wk[kh * 3 + kw];
                    }
                }
                dst[(size_t)oh * OW + ow] = silu_f32(sum);
            }
        }
    }
}

typedef struct {
    const float *in, *dw_w, *dw_b, *pw_w, *pw_b;
    float *tmp_dw, *out;
    int C, H, W, OH, OW;
} sub_dwpw_arg_t;

static void sub_dw_worker(int tid, int nt, int start, int end, void *p) {
    (void)tid; (void)nt;
    sub_dwpw_arg_t *a = (sub_dwpw_arg_t *)p;
    int H = a->H, W = a->W, OH = a->OH, OW = a->OW;
    for (int c = start; c < end; ++c) {
        const float *src = a->in + (size_t)c * H * W;
        const float *wk = a->dw_w + c * 9;
        float bias = a->dw_b[c];
        float *dst = a->tmp_dw + (size_t)c * OH * OW;
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                float sum = bias;
                for (int kh = 0; kh < 3; ++kh) {
                    int ih = oh * 2 + kh - 1;
                    if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        int iw = ow * 2 + kw - 1;
                        if (iw < 0 || iw >= W) continue;
                        sum += src[(size_t)ih * W + iw] * wk[kh * 3 + kw];
                    }
                }
                dst[(size_t)oh * OW + ow] = sum;
            }
        }
    }
}

static void sub_pw_worker(int tid, int nt, int start, int end, void *p) {
    (void)tid; (void)nt;
    sub_dwpw_arg_t *a = (sub_dwpw_arg_t *)p;
    int C = a->C, HW = a->OH * a->OW;
    for (int oc = start; oc < end; ++oc) {
        const float *pw = a->pw_w + (size_t)oc * C;
        float bias = a->pw_b[oc];
        float *dst = a->out + (size_t)oc * HW;
        for (int i = 0; i < HW; ++i) dst[i] = bias;
        for (int ic = 0; ic < C; ++ic) {
            float wt = pw[ic];
            const float *src = a->tmp_dw + (size_t)ic * HW;
            float32x4_t vw = vdupq_n_f32(wt);
            int i = 0;
            for (; i + 3 < HW; i += 4) vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(src + i), vw));
            for (; i < HW; ++i) dst[i] += src[i] * wt;
        }
        for (int i = 0; i < HW; ++i) dst[i] = silu_f32(dst[i]);
    }
}

typedef struct { const float *glu, *dw_w, *dw_b; float *out; int T, D, conv_k; } enc_dw_arg_t;
static void enc_dw_worker(int tid, int nt, int start, int end, void *p) {
    (void)tid; (void)nt;
    enc_dw_arg_t *a = (enc_dw_arg_t *)p;
    int T = a->T, D = a->D, ck = a->conv_k, pad = ck / 2;
    for (int t = start; t < end; ++t) {
        float *dst = a->out + (size_t)t * D;
        for (int d = 0; d < D; ++d) {
            float sum = a->dw_b[d];
            const float *wk = a->dw_w + d * ck;
            for (int ki = 0; ki < ck; ++ki) {
                int ti = t + ki - pad;
                if (ti >= 0 && ti < T) sum += a->glu[(size_t)ti * D + d] * wk[ki];
            }
            dst[d] = silu_f32(sum);
        }
    }
}

typedef struct { const float *q, *k, *v; float *out; int T, n_heads, head_dim; } enc_attn_arg_t;
static void enc_attn_worker(int tid, int nt, int start, int end, void *p) {
    (void)tid; (void)nt;
    enc_attn_arg_t *a = (enc_attn_arg_t *)p;
    int T = a->T, H = a->n_heads, hd = a->head_dim, D = H * hd;
    float scale = 1.0f / sqrtf((float)hd);
    float *scores = (float *)malloc((size_t)T * sizeof(float));
    for (int idx = start; idx < end; ++idx) {
        int h = idx / T, t = idx % T;
        const float *qt = a->q + (size_t)t * D + h * hd;
        float max_s = -1e30f;
        for (int s = 0; s < T; ++s) {
            const float *ks = a->k + (size_t)s * D + h * hd;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int d = 0; d < hd; d += 4) acc = vfmaq_f32(acc, vld1q_f32(qt + d), vld1q_f32(ks + d));
            float sc = vaddvq_f32(acc) * scale;
            scores[s] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int s = 0; s < T; ++s) { scores[s] = expf(scores[s] - max_s); sum_e += scores[s]; }
        float inv = 1.0f / sum_e;
        float *ot = a->out + (size_t)t * D + h * hd;
        memset(ot, 0, (size_t)hd * sizeof(float));
        for (int s = 0; s < T; ++s) {
            float w = scores[s] * inv;
            const float *vs = a->v + (size_t)s * D + h * hd;
            float32x4_t vw = vdupq_n_f32(w);
            for (int d = 0; d < hd; d += 4) vst1q_f32(ot + d, vfmaq_f32(vld1q_f32(ot + d), vld1q_f32(vs + d), vw));
        }
    }
    free(scores);
}

/* =========================================================================
 * Model loader + HMX arena (resident or low-mem streaming) + MADV_DONTNEED
 * ========================================================================= */
static void load_lin(const st_file_t *st, const char *wname, const char *bname, c2_lin_t *lin) {
    const st_tensor_t *wt = st_find(st, wname);
    lin->bf16 = (const uint16_t *)wt->data;
    lin->N = (int)wt->shape[0];
    lin->K = (int)wt->shape[1];
    lin->bias = bname ? st_to_f32(st_find(st, bname)) : NULL;
    lin->hmx_off = UINT32_MAX;
}

static int parse_int_after(const char *txt, const char *section, const char *key, int defval) {
    const char *p = section ? strstr(txt, section) : txt;
    if (!p) return defval;
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    p = strstr(p, pat);
    if (!p) return defval;
    p = strchr(p, ':');
    return p ? atoi(p + 1) : defval;
}

static int c2_pack_decoder_q4(c2_model_t *m, bool quant_head) {
    c2_lin_t *lins[8 * m->cfg.dec_layers + 1];
    size_t count = 0, bytes = 0;
    for (int l = 0; l < m->cfg.dec_layers; ++l) {
        c2_dec_layer_t *d = &m->dec[l];
        c2_lin_t *layer[] = {&d->sa_q, &d->sa_k, &d->sa_v, &d->sa_o, &d->ca_q,
                             &d->ffn_gate, &d->ffn_up, &d->ffn_down};
        memcpy(lins + count, layer, sizeof(layer));
        count += sizeof(layer) / sizeof(*layer);
    }
    if (quant_head) lins[count++] = &m->lm_head;
    for (size_t i = 0; i < count; ++i) {
        const c2_lin_t *lin = lins[i];
        if (lin->N % 4 || lin->K % 32) {
            fprintf(stderr, "Q4_0 requires groups of 4 output rows and 32 inputs (got %d x %d)\n",
                    lin->N, lin->K);
            return -1;
        }
        bytes += (size_t)(lin->N / 4) * (lin->K / 32) * C2_Q4_BLOCK;
    }
    uint8_t *packed = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (packed == MAP_FAILED) {
        perror("allocate decoder Q4_0 weights");
        return -1;
    }
    m->dec_q4_weights = packed;
    m->dec_q4_bytes = bytes;
    madvise(packed, bytes, MADV_HUGEPAGE);
    for (size_t i = 0; i < count; ++i) {
        c2_lin_t *lin = lins[i];
        c2_pack_q4_t args = {lin, packed};
        pool_run(&m->pool, c2_pack_q4_worker, &args, lin->N / 4);
        lin->q4 = packed;
        packed += (size_t)(lin->N / 4) * (lin->K / 32) * C2_Q4_BLOCK;
    }
    return 0;
}

static int c2_load(c2_model_t *m, const char *model_dir, int n_threads, bool enable_hmx, bool low_mem, bool dec_q4, bool quant_head, bool align_only) {
    memset(m, 0, sizeof(*m));
    pool_init(&m->pool, n_threads);

    char cfg_path[512], st_path[512], tok_path[512];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    snprintf(st_path, sizeof(st_path), "%s/model.safetensors", model_dir);
    snprintf(tok_path, sizeof(tok_path), "%s/tokenizer.json", model_dir);

    FILE *fc = fopen(cfg_path, "rb");
    if (!fc) { perror("open config.json"); return -1; }
    fseek(fc, 0, SEEK_END); long csz = ftell(fc); fseek(fc, 0, SEEK_SET);
    char *ctxt = (char *)malloc((size_t)csz + 1);
    if (fread(ctxt, 1, (size_t)csz, fc) != (size_t)csz) { fclose(fc); free(ctxt); return -1; }
    ctxt[csz] = '\0'; fclose(fc);

    c2_cfg_t *c = &m->cfg;
    c->enc_d = parse_int_after(ctxt, "encoder_config", "hidden_size", 768);
    c->enc_layers = parse_int_after(ctxt, "encoder_config", "num_hidden_layers", 24);
    c->enc_heads = parse_int_after(ctxt, "encoder_config", "num_attention_heads", 8);
    c->enc_head_dim = c->enc_d / c->enc_heads;
    c->enc_ff = parse_int_after(ctxt, "encoder_config", "intermediate_size", 2304);
    c->conv_k = parse_int_after(ctxt, "encoder_config", "conv_kernel_size", 9);
    c->sub_c = parse_int_after(ctxt, "encoder_config", "subsampling_conv_channels", 256);
    c->n_mels = parse_int_after(ctxt, "encoder_config", "num_mel_bins", 128);
    c->rms_eps = 2.44140625e-10f;
    c->rope_theta = 10000.0f;
    c->dec_d = parse_int_after(ctxt, "decoder_config", "hidden_size", 1024);
    c->dec_layers = parse_int_after(ctxt, "decoder_config", "num_hidden_layers", 4);
    c->dec_heads = parse_int_after(ctxt, "decoder_config", "num_attention_heads", 8);
    c->dec_kv_heads = parse_int_after(ctxt, "decoder_config", "num_key_value_heads", 4);
    c->dec_head_dim = parse_int_after(ctxt, "decoder_config", "head_dim", 128);
    c->dec_ff = parse_int_after(ctxt, "decoder_config", "intermediate_size", 3072);
    c->vocab_size = parse_int_after(ctxt, "decoder_config", "vocab_size", 16384);
    c->eos_id = parse_int_after(ctxt, "decoder_config", "eos_token_id", 3);
    c->ctc_layer = parse_int_after(ctxt, "alignment_head_config", "word_timestamp_layer", 8);
    c->ctc_vocab = parse_int_after(ctxt, "alignment_head_config", "vocab_size", 14965);
    c->subsampling_factor = parse_int_after(ctxt, "encoder_config", "subsampling_factor", 8);
    free(ctxt);

    if (align_only) {
        if (c->ctc_layer < 1 || c->ctc_layer > c->enc_layers || c->subsampling_factor != 8) {
            fprintf(stderr, "Invalid CTC layer or unsupported encoder stride\n");
            return -1;
        }
        c->enc_layers = c->ctc_layer;
    } else {
        m->vocab = load_vocab_json(tok_path, c->vocab_size);
    }
    if (st_open(&m->st, st_path) != 0) return -1;

    const st_tensor_t *fb_t = st_find_opt(&m->st, "preprocessor.featurizer.fb");
    const st_tensor_t *win_t = st_find_opt(&m->st, "preprocessor.featurizer.window");
    if (fb_t && win_t) { m->fe_fb = st_to_f32(fb_t); m->fe_win = st_to_f32(win_t); }

    m->sub_c0_w = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.0.weight"));
    m->sub_c0_b = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.0.bias"));
    m->sub_c2_w = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.2.weight"));
    m->sub_c2_b = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.2.bias"));
    m->sub_c3_w = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.3.weight"));
    m->sub_c3_b = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.3.bias"));
    m->sub_c5_w = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.5.weight"));
    m->sub_c5_b = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.5.bias"));
    m->sub_c6_w = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.6.weight"));
    m->sub_c6_b = st_to_f32(st_find(&m->st, "encoder.pre_encode.conv.6.bias"));
    load_lin(&m->st, "encoder.pre_encode.out.weight", "encoder.pre_encode.out.bias", &m->sub_out);

    m->enc = (c2_enc_layer_t *)calloc((size_t)c->enc_layers, sizeof(c2_enc_layer_t));
    char nb[192], bb[192];
    for (int l = 0; l < c->enc_layers; ++l) {
        c2_enc_layer_t *e = &m->enc[l];
        snprintf(nb, sizeof(nb), "encoder.layers.%d.norm_feed_forward1.weight", l); e->norm_ff1 = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.norm_self_att.weight", l);      e->norm_sa = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.norm_conv.weight", l);          e->norm_conv = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.norm_feed_forward2.weight", l); e->norm_ff2 = st_to_f32(st_find(&m->st, nb));

        snprintf(nb, sizeof(nb), "encoder.layers.%d.feed_forward1.gate_proj.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.feed_forward1.gate_proj.bias", l);   load_lin(&m->st, nb, bb, &e->ff1_gate);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.feed_forward1.up_proj.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.feed_forward1.up_proj.bias", l);     load_lin(&m->st, nb, bb, &e->ff1_up);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.feed_forward1.down_proj.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.feed_forward1.down_proj.bias", l);   load_lin(&m->st, nb, bb, &e->ff1_down);

        snprintf(nb, sizeof(nb), "encoder.layers.%d.self_attn.linear_q.weight", l);      load_lin(&m->st, nb, NULL, &e->sa_q);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.self_attn.linear_k.weight", l);      load_lin(&m->st, nb, NULL, &e->sa_k);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.self_attn.linear_v.weight", l);      load_lin(&m->st, nb, NULL, &e->sa_v);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.self_attn.linear_out.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.self_attn.linear_out.bias", l);      load_lin(&m->st, nb, bb, &e->sa_o);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.self_attn.q_norm.weight", l);        e->sa_q_norm = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.self_attn.k_norm.weight", l);        e->sa_k_norm = st_to_f32(st_find(&m->st, nb));

        snprintf(nb, sizeof(nb), "encoder.layers.%d.conv.pointwise_conv1.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.conv.pointwise_conv1.bias", l);      load_lin(&m->st, nb, bb, &e->conv_pw1);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.conv.pointwise_conv2.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.conv.pointwise_conv2.bias", l);      load_lin(&m->st, nb, bb, &e->conv_pw2);

        snprintf(nb, sizeof(nb), "encoder.layers.%d.conv.depthwise_conv.weight", l);     float *dw_w = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.conv.depthwise_conv.bias", l);       float *dw_b = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.conv.batch_norm.weight", l);         float *bn_w = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.conv.batch_norm.bias", l);           float *bn_b = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.conv.batch_norm.running_mean", l);   float *bn_m = st_to_f32(st_find(&m->st, nb));
        snprintf(nb, sizeof(nb), "encoder.layers.%d.conv.batch_norm.running_var", l);    float *bn_v = st_to_f32(st_find(&m->st, nb));
        for (int ch = 0; ch < c->enc_d; ++ch) {
            float sc = bn_w[ch] / sqrtf(bn_v[ch] + 1e-5f);
            for (int k = 0; k < c->conv_k; ++k) dw_w[ch * c->conv_k + k] *= sc;
            dw_b[ch] = (dw_b[ch] - bn_m[ch]) * sc + bn_b[ch];
        }
        free(bn_w); free(bn_b); free(bn_m); free(bn_v);
        e->dw_w = dw_w; e->dw_b = dw_b;

        snprintf(nb, sizeof(nb), "encoder.layers.%d.feed_forward2.gate_proj.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.feed_forward2.gate_proj.bias", l);   load_lin(&m->st, nb, bb, &e->ff2_gate);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.feed_forward2.up_proj.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.feed_forward2.up_proj.bias", l);     load_lin(&m->st, nb, bb, &e->ff2_up);
        snprintf(nb, sizeof(nb), "encoder.layers.%d.feed_forward2.down_proj.weight", l);
        snprintf(bb, sizeof(bb), "encoder.layers.%d.feed_forward2.down_proj.bias", l);   load_lin(&m->st, nb, bb, &e->ff2_down);
    }
    if (!align_only) m->enc_final_norm = st_to_f32(st_find(&m->st, "encoder.final_norm.weight"));

    snprintf(nb, sizeof(nb), "aux_ctc.heads.%d.net.1.weight", c->ctc_layer);
    snprintf(bb, sizeof(bb), "aux_ctc.heads.%d.net.1.bias", c->ctc_layer);
    if (st_find_opt(&m->st, nb)) { load_lin(&m->st, nb, bb, &m->aux_ctc_head); m->has_aux_ctc = true; }

    if (align_only && (!m->has_aux_ctc || m->aux_ctc_head.N != c->ctc_vocab ||
                       m->aux_ctc_head.K != c->enc_d)) {
        fprintf(stderr, "Missing or incompatible aux_ctc head at layer %d\n", c->ctc_layer);
        return -1;
    }
    if (!align_only) {
        load_lin(&m->st, "transf_decoder._decoder.encoder_bridge.weight", NULL, &m->enc_bridge);
        m->tok_emb = (const uint16_t *)st_find(&m->st, "transf_decoder._decoder.embedding.token_embedding.weight")->data;
        m->dec_final_norm = st_to_f32(st_find(&m->st, "transf_decoder._decoder.final_norm.weight"));
        m->dec = (c2_dec_layer_t *)calloc((size_t)c->dec_layers, sizeof(c2_dec_layer_t));
        for (int l = 0; l < c->dec_layers; ++l) {
            c2_dec_layer_t *d = &m->dec[l];
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.self_norm.weight", l);  d->self_norm = st_to_f32(st_find(&m->st, nb));
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.cross_norm.weight", l); d->cross_norm = st_to_f32(st_find(&m->st, nb));
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.ffn_norm.weight", l);   d->ffn_norm = st_to_f32(st_find(&m->st, nb));
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.self_attention.q_proj.weight", l); load_lin(&m->st, nb, NULL, &d->sa_q);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.self_attention.k_proj.weight", l); load_lin(&m->st, nb, NULL, &d->sa_k);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.self_attention.v_proj.weight", l); load_lin(&m->st, nb, NULL, &d->sa_v);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.self_attention.o_proj.weight", l); load_lin(&m->st, nb, NULL, &d->sa_o);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.self_attention.q_norm.weight", l); d->sa_q_norm = st_to_f32(st_find(&m->st, nb));
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.self_attention.k_norm.weight", l); d->sa_k_norm = st_to_f32(st_find(&m->st, nb));
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.cross_attention.q_proj.weight", l); load_lin(&m->st, nb, NULL, &d->ca_q);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.cross_attention.k_proj.weight", l); load_lin(&m->st, nb, NULL, &d->ca_k);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.cross_attention.v_proj.weight", l); load_lin(&m->st, nb, NULL, &d->ca_v);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.cross_attention.o_proj.weight", l); load_lin(&m->st, nb, NULL, &d->ca_o);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.cross_attention.q_norm.weight", l); d->ca_q_norm = st_to_f32(st_find(&m->st, nb));
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.cross_attention.k_norm.weight", l); d->ca_k_norm = st_to_f32(st_find(&m->st, nb));
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.ffn.gate_proj.weight", l); load_lin(&m->st, nb, NULL, &d->ffn_gate);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.ffn.up_proj.weight", l);   load_lin(&m->st, nb, NULL, &d->ffn_up);
            snprintf(nb, sizeof(nb), "transf_decoder._decoder.layers.%d.ffn.down_proj.weight", l); load_lin(&m->st, nb, NULL, &d->ffn_down);
        }

        m->lm_head = (c2_lin_t){.bf16 = m->tok_emb, .N = c->vocab_size, .K = c->dec_d};
        if (dec_q4 && c2_pack_decoder_q4(m, quant_head) != 0) return -1;
    }

    if (enable_hmx) {
        size_t per_layer = 0;
        {
            c2_enc_layer_t *e0 = &m->enc[0];
            c2_lin_t *lins[12] = {
                &e0->ff1_gate, &e0->ff1_up, &e0->ff1_down,
                &e0->sa_q, &e0->sa_k, &e0->sa_v, &e0->sa_o,
                &e0->conv_pw1, &e0->conv_pw2,
                &e0->ff2_gate, &e0->ff2_up, &e0->ff2_down
            };
            for (int i = 0; i < 12; ++i) per_layer = rup32((uint32_t)(per_layer + (size_t)lins[i]->N * lins[i]->K * 2), 4096u);
        }
        size_t total_need = per_layer * (size_t)c->enc_layers;
        bool stream_mode = low_mem || (total_need > 1950u * 1024u * 1024u);

        if (!getenv("ADSP_LIBRARY_PATH"))
            setenv("ADSP_LIBRARY_PATH", "./runtime/dsp_out", 0);
        c2_hmx_t *h = &m->hmx;
        h->stream_mode = stream_mode;
        const char *hexrt_path = getenv("HEXRT_LIB_PATH");
        h->dl = dlopen(hexrt_path && hexrt_path[0] ? hexrt_path : "libhexrt.so", RTLD_NOW);
        if (h->dl) {
            h->rpcmem_alloc = (fn_rpcmem_alloc_t)dlsym(h->dl, "hexrt_rpcmem_alloc");
            h->rpcmem_free  = (fn_rpcmem_free_t)dlsym(h->dl, "hexrt_rpcmem_free");
            h->npu_open     = (fn_npu_open_t)dlsym(h->dl, "hexrt_npu_open");
            h->npu_close    = (fn_npu_close_t)dlsym(h->dl, "hexrt_npu_close");
            h->ring_open    = (fn_ring_open_t)dlsym(h->dl, "hexrt_npu_hmx_ring_open");
            h->ring_gemm    = (fn_ring_gemm_t)dlsym(h->dl, "hexrt_npu_hmx_ring_gemm");
            h->ring_close   = (fn_ring_close_t)dlsym(h->dl, "hexrt_npu_hmx_ring_close");
            if (h->rpcmem_alloc && h->ring_open && h->npu_open(&h->npu_handle) == 0) {
                h->w_arena_bytes = (uint32_t)rup32((uint32_t)(stream_mode ? per_layer : total_need), 4096u);
                h->ws_arena_bytes = 24u * 1024u * 1024u;
                h->w_arena = h->rpcmem_alloc((uint64_t)h->w_arena_bytes);
                h->ws_arena = h->rpcmem_alloc((uint64_t)h->ws_arena_bytes);
                if (h->w_arena && h->ws_arena) {
                    if (!stream_mode) {
                        uint32_t off = 0;
                        for (int l = 0; l < c->enc_layers; ++l) {
                            c2_enc_layer_t *e = &m->enc[l];
                            c2_lin_t *lins[12] = {
                                &e->ff1_gate, &e->ff1_up, &e->ff1_down,
                                &e->sa_q, &e->sa_k, &e->sa_v, &e->sa_o,
                                &e->conv_pw1, &e->conv_pw2,
                                &e->ff2_gate, &e->ff2_up, &e->ff2_down
                            };
                            for (int i = 0; i < 12; ++i) {
                                lins[i]->hmx_off = off;
                                pack_b_arg_t pb = {
                                    .bf16 = lins[i]->bf16,
                                    .dst = (uint16_t *)((uint8_t *)h->w_arena + off),
                                    .N = lins[i]->N, .K = lins[i]->K,
                                };
                                pool_run(&m->pool, pack_b_worker, &pb, lins[i]->N / 32);
                                off = rup32(off + (uint32_t)((size_t)lins[i]->N * lins[i]->K * 2), 4096u);
                            }
                        }
                        /* Drop mmap'd BF16 encoder pages from resident RSS (-50% RAM!) */
                        madvise(m->st.mapped, m->st.file_size, MADV_DONTNEED);
                    }
                    if (h->ring_open(h->npu_handle, h->w_arena, h->w_arena_bytes,
                                     h->ws_arena, h->ws_arena_bytes, &h->ring) == 0) {
                        h->active = true;
                        g_active_model = m;
                        atexit(c2_hmx_cleanup);
                    }
                }
            }
        }
    }
    return 0;
}

/* =========================================================================
 * Encoder forward (memory-efficient scratch reuse + parallelized ops + aux_ctc)
 * ========================================================================= */
static int c2_encode(c2_model_t *m, const float *mel, int T_mel, float **enc_out_ptr, bool use_hmx, bool run_ctc) {
    const c2_cfg_t *c = &m->cfg;
    double ts0 = now_ms();
    int h1 = (T_mel + 2 - 3) / 2 + 1, w1 = (c->n_mels + 2 - 3) / 2 + 1;
    int h2 = (h1 + 2 - 3) / 2 + 1,    w2 = (w1 + 2 - 3) / 2 + 1;
    int h3 = (h2 + 2 - 3) / 2 + 1,    w3 = (w2 + 2 - 3) / 2 + 1;
    int T = h3, D = c->enc_d, FF = c->enc_ff;

    float *b1 = (float *)malloc((size_t)c->sub_c * h1 * w1 * sizeof(float));
    float *dw = (float *)malloc((size_t)c->sub_c * h2 * w2 * sizeof(float));
    float *b2 = (float *)malloc((size_t)c->sub_c * h2 * w2 * sizeof(float));
    float *b3 = (float *)malloc((size_t)c->sub_c * h3 * w3 * sizeof(float));
    {
        sub_c0_arg_t a0 = { mel, m->sub_c0_w, m->sub_c0_b, b1, T_mel, c->n_mels, h1, w1 };
        pool_run(&m->pool, sub_c0_worker, &a0, c->sub_c);
        sub_dwpw_arg_t a1 = { b1, m->sub_c2_w, m->sub_c2_b, m->sub_c3_w, m->sub_c3_b, dw, b2, c->sub_c, h1, w1, h2, w2 };
        pool_run(&m->pool, sub_dw_worker, &a1, c->sub_c);
        pool_run(&m->pool, sub_pw_worker, &a1, c->sub_c);
        sub_dwpw_arg_t a2 = { b2, m->sub_c5_w, m->sub_c5_b, m->sub_c6_w, m->sub_c6_b, dw, b3, c->sub_c, h2, w2, h3, w3 };
        pool_run(&m->pool, sub_dw_worker, &a2, c->sub_c);
        pool_run(&m->pool, sub_pw_worker, &a2, c->sub_c);
    }
    free(b1); free(dw); free(b2);

    int sub_in = c->sub_c * w3;
    float *sub_flat = (float *)malloc((size_t)T * sub_in * sizeof(float));
    for (int t = 0; t < T; ++t) {
        for (int ch = 0; ch < c->sub_c; ++ch) {
            memcpy(sub_flat + (size_t)t * sub_in + ch * w3,
                   b3 + ((size_t)ch * h3 + t) * w3, (size_t)w3 * sizeof(float));
        }
    }
    free(b3);

    float *x = (float *)malloc((size_t)T * D * sizeof(float));
    bfloat16_t *x_bf16 = (bfloat16_t *)malloc((size_t)T * (size_t)(sub_in > FF ? sub_in : FF) * sizeof(bfloat16_t));
    c2_linear_cpu(m, sub_flat, &m->sub_out, x, T, x_bf16);
    free(sub_flat);
    m->t_sub_ms += now_ms() - ts0;

    /* Memory-efficient scratch reuse: only 4 shared buffers instead of 9! */
    float *xn   = (float *)malloc((size_t)T * D * sizeof(float));
    float *bufA = (float *)malloc((size_t)T * FF * sizeof(float)); /* reused for g, q, pw1 */
    float *bufB = (float *)malloc((size_t)T * FF * sizeof(float)); /* reused for u, k, glu */
    float *bufC = (float *)malloc((size_t)T * D * sizeof(float));  /* reused for v, ao */
    float *bufD = (float *)malloc((size_t)T * D * sizeof(float));  /* reused for ao */

    int half = c->enc_head_dim / 2;
    float *rope_cos = (float *)malloc((size_t)T * half * sizeof(float));
    float *rope_sin = (float *)malloc((size_t)T * half * sizeof(float));
    for (int i = 0; i < half; ++i) {
        float inv_f = 1.0f / powf(c->rope_theta, (float)(2 * i) / (float)c->enc_head_dim);
        for (int t = 0; t < T; ++t) {
            float ang = (float)t * inv_f;
            rope_cos[(size_t)t * half + i] = cosf(ang);
            rope_sin[(size_t)t * half + i] = sinf(ang);
        }
    }

    for (int l = 0; l < c->enc_layers; ++l) {
        c2_enc_layer_t *e = &m->enc[l];
        if (use_hmx && m->hmx.active && m->hmx.stream_mode) c2_pack_layer_stream(m, e);

        /* 1. Macaron SwiGLU FFN1 */
        double tn = now_ms();
        rms_norm_par(&m->pool, x, e->norm_ff1, xn, T, D, c->rms_eps);
        m->t_enc_norm_ms += now_ms() - tn;
        c2_linear_enc_ex(m, xn, &e->ff1_gate, bufA, T, x_bf16, use_hmx, false);
        c2_linear_enc_ex(m, xn, &e->ff1_up,   bufB, T, x_bf16, use_hmx, true);
        double tact = now_ms();
        swiglu_arg_t sw1 = { bufA, bufB, FF };
        pool_run(&m->pool, swiglu_worker, &sw1, T);
        m->t_enc_act_ms += now_ms() - tact;
        c2_linear_enc(m, bufA, &e->ff1_down, xn, T, x_bf16, use_hmx);
        tact = now_ms();
        res_add_arg_t r1 = { x, xn, 0.5f, D };
        pool_run(&m->pool, res_add_worker, &r1, T);
        m->t_enc_act_ms += now_ms() - tact;

        /* 2. Self-Attention (QK-Norm + RoPE + Bidirectional SDPA) */
        tn = now_ms();
        rms_norm_par(&m->pool, x, e->norm_sa, xn, T, D, c->rms_eps);
        m->t_enc_norm_ms += now_ms() - tn;
        c2_linear_enc_ex(m, xn, &e->sa_q, bufA, T, x_bf16, use_hmx, false);
        c2_linear_enc_ex(m, xn, &e->sa_k, bufB, T, x_bf16, use_hmx, true);
        c2_linear_enc_ex(m, xn, &e->sa_v, bufC, T, x_bf16, use_hmx, true);

        double ta = now_ms();
        qk_rope_arg_t qkr = { bufA, bufB, e->sa_q_norm, e->sa_k_norm, rope_cos, rope_sin, D, c->enc_heads, c->enc_head_dim, c->rms_eps };
        pool_run(&m->pool, qk_rope_worker, &qkr, T);
        enc_attn_arg_t aa = { bufA, bufB, bufC, bufD, T, c->enc_heads, c->enc_head_dim };
        pool_run(&m->pool, enc_attn_worker, &aa, c->enc_heads * T);
        m->t_enc_attn_ms += now_ms() - ta;

        c2_linear_enc(m, bufD, &e->sa_o, xn, T, x_bf16, use_hmx);
        tact = now_ms();
        res_add_arg_t r2 = { x, xn, 1.0f, D };
        pool_run(&m->pool, res_add_worker, &r2, T);
        m->t_enc_act_ms += now_ms() - tact;

        /* 3. Conformer Conv */
        tn = now_ms();
        rms_norm_par(&m->pool, x, e->norm_conv, xn, T, D, c->rms_eps);
        m->t_enc_norm_ms += now_ms() - tn;
        c2_linear_enc(m, xn, &e->conv_pw1, bufA, T, x_bf16, use_hmx);
        double tc = now_ms();
        glu_arg_t ga = { bufA, bufB, D };
        pool_run(&m->pool, glu_worker, &ga, T);
        enc_dw_arg_t dwa = { bufB, e->dw_w, e->dw_b, xn, T, D, c->conv_k };
        pool_run(&m->pool, enc_dw_worker, &dwa, T);
        m->t_enc_conv_ms += now_ms() - tc;
        c2_linear_enc(m, xn, &e->conv_pw2, bufD, T, x_bf16, use_hmx);
        tact = now_ms();
        res_add_arg_t r3 = { x, bufD, 1.0f, D };
        pool_run(&m->pool, res_add_worker, &r3, T);
        m->t_enc_act_ms += now_ms() - tact;

        /* 4. Macaron SwiGLU FFN2 */
        tn = now_ms();
        rms_norm_par(&m->pool, x, e->norm_ff2, xn, T, D, c->rms_eps);
        m->t_enc_norm_ms += now_ms() - tn;
        c2_linear_enc_ex(m, xn, &e->ff2_gate, bufA, T, x_bf16, use_hmx, false);
        c2_linear_enc_ex(m, xn, &e->ff2_up,   bufB, T, x_bf16, use_hmx, true);
        tact = now_ms();
        swiglu_arg_t sw2 = { bufA, bufB, FF };
        pool_run(&m->pool, swiglu_worker, &sw2, T);
        m->t_enc_act_ms += now_ms() - tact;
        c2_linear_enc(m, bufA, &e->ff2_down, xn, T, x_bf16, use_hmx);
        tact = now_ms();
        res_add_arg_t r4 = { x, xn, 0.5f, D };
        pool_run(&m->pool, res_add_worker, &r4, T);
        m->t_enc_act_ms += now_ms() - tact;

        /* Optional aux_ctc 80 ms timestamp head at layer c->ctc_layer (8) */
        if (run_ctc && m->has_aux_ctc && l == c->ctc_layer - 1) {
            double tctc = now_ms();
            float *ctc_logits = (float *)malloc((size_t)T * m->aux_ctc_head.N * sizeof(float));
            c2_linear_cpu(m, x, &m->aux_ctc_head, ctc_logits, T, x_bf16);
            int blank = m->aux_ctc_head.N - 1;
            int n_nonblank = 0, prev = -1;
            for (int t = 0; t < T; ++t) {
                const float *row = ctc_logits + (size_t)t * m->aux_ctc_head.N;
                int best = 0; float bv = row[0];
                for (int v = 1; v < m->aux_ctc_head.N; ++v) if (row[v] > bv) { bv = row[v]; best = v; }
                if (best != blank && best != prev) n_nonblank++;
                prev = best;
            }
            free(ctc_logits);
            m->t_ctc_ms += now_ms() - tctc;
            printf("AUX_CTC_L%d: %d frames (80ms/frame, %.2fs), %d non-blank CTC emissions in %.2fms\n",
                   c->ctc_layer, T, T * 0.08, n_nonblank, m->t_ctc_ms);
        }
    }

    if (m->enc_final_norm) rms_norm_par(&m->pool, x, m->enc_final_norm, x, T, D, c->rms_eps);
    free(rope_cos); free(rope_sin);
    free(xn); free(bufA); free(bufB); free(bufC); free(bufD); free(x_bf16);
    *enc_out_ptr = x;
    return T;
}

/* =========================================================================
 * Autoregressive GQA Decoder
 * ========================================================================= */
static int c2_decode_greedy(c2_model_t *m, const float *enc_out, int T_enc,
                            const int *prompt_ids, int n_prompt, int max_new, int *out_ids) {
    const c2_cfg_t *c = &m->cfg;
    int D = c->dec_d, FF = c->dec_ff, L = c->dec_layers;
    int H = c->dec_heads, HKV = c->dec_kv_heads, hd = c->dec_head_dim;
    int kv_dim = HKV * hd;
    int max_seq = n_prompt + max_new + 4;

    double tck0 = now_ms();
    bfloat16_t *tmp_bf16 = (bfloat16_t *)malloc((size_t)(T_enc > 4 ? T_enc : 4) * (size_t)(FF > c->enc_d ? FF : c->enc_d) * sizeof(bfloat16_t));
    float *bridged = (float *)malloc((size_t)T_enc * D * sizeof(float));
    /* K/V consume a BF16-rounded bridge. A precomposed matrix would bypass that rounding. */
    c2_linear_cpu(m, enc_out, &m->enc_bridge, bridged, T_enc, tmp_bf16);

    float **cross_k = (float **)malloc((size_t)L * sizeof(float *));
    float **cross_v = (float **)malloc((size_t)L * sizeof(float *));
    for (int l = 0; l < L; ++l) {
        cross_k[l] = (float *)malloc((size_t)T_enc * D * sizeof(float));
        cross_v[l] = (float *)malloc((size_t)T_enc * D * sizeof(float));
        c2_linear_cpu(m, bridged, &m->dec[l].ca_k, cross_k[l], T_enc, tmp_bf16);
        c2_linear_cpu(m, bridged, &m->dec[l].ca_v, cross_v[l], T_enc, tmp_bf16);
        for (int t = 0; t < T_enc; ++t) {
            rms_norm_rows(cross_k[l] + (size_t)t * D, m->dec[l].ca_k_norm, cross_k[l] + (size_t)t * D, H, hd, c->rms_eps);
        }
    }
    free(bridged);
    m->t_cross_kv_ms += now_ms() - tck0;

    float **self_k = (float **)malloc((size_t)L * sizeof(float *));
    float **self_v = (float **)malloc((size_t)L * sizeof(float *));
    for (int l = 0; l < L; ++l) {
        self_k[l] = (float *)calloc((size_t)max_seq * kv_dim, sizeof(float));
        self_v[l] = (float *)calloc((size_t)max_seq * kv_dim, sizeof(float));
    }

    float *x = (float *)malloc((size_t)D * sizeof(float));
    float *xn = (float *)malloc((size_t)D * sizeof(float));
    float *q = (float *)malloc((size_t)D * sizeof(float));
    float *ao = (float *)malloc((size_t)D * sizeof(float));
    float *g = (float *)malloc((size_t)FF * sizeof(float));
    float *u = (float *)malloc((size_t)FF * sizeof(float));
    float *logits = (float *)malloc((size_t)c->vocab_size * sizeof(float));
    float *scores = (float *)malloc((size_t)(T_enc > max_seq ? T_enc : max_seq) * sizeof(float));

    float scale = 1.0f / sqrtf((float)hd);
    int gqa_rep = H / HKV;

    double td0 = now_ms();
    int n_out = 0;
    for (int i = 0; i < n_prompt; ++i) out_ids[n_out++] = prompt_ids[i];

    for (int pos = 0; pos < n_prompt + max_new; ++pos) {
        int tok = out_ids[pos];
        const uint16_t *emb = m->tok_emb + (size_t)tok * D;
        for (int d = 0; d < D; ++d) x[d] = bf16_to_f32(emb[d]);

        for (int l = 0; l < L; ++l) {
            c2_dec_layer_t *dl = &m->dec[l];
            rms_norm_rows(x, dl->self_norm, xn, 1, D, c->rms_eps);
            c2_linear_dec(m, xn, &dl->sa_q, q, tmp_bf16);
            float *kp = self_k[l] + (size_t)pos * kv_dim;
            float *vp = self_v[l] + (size_t)pos * kv_dim;
            c2_linear_dec(m, xn, &dl->sa_k, kp, tmp_bf16);
            c2_linear_dec(m, xn, &dl->sa_v, vp, tmp_bf16);
            rms_norm_rows(q, dl->sa_q_norm, q, H, hd, c->rms_eps);
            rms_norm_rows(kp, dl->sa_k_norm, kp, HKV, hd, c->rms_eps);
            apply_rope_inplace(q, pos, H, hd, c->rope_theta);
            apply_rope_inplace(kp, pos, HKV, hd, c->rope_theta);

            for (int h = 0; h < H; ++h) {
                int kh = h / gqa_rep;
                const float *qh = q + h * hd;
                float max_s = -1e30f;
                for (int s = 0; s <= pos; ++s) {
                    const float *ks = self_k[l] + (size_t)s * kv_dim + kh * hd;
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int d = 0; d < hd; d += 4) acc = vfmaq_f32(acc, vld1q_f32(qh + d), vld1q_f32(ks + d));
                    float sc = vaddvq_f32(acc) * scale;
                    scores[s] = sc; if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int s = 0; s <= pos; ++s) { scores[s] = expf(scores[s] - max_s); sum_e += scores[s]; }
                float inv = 1.0f / sum_e;
                float *oh = ao + h * hd;
                memset(oh, 0, (size_t)hd * sizeof(float));
                for (int s = 0; s <= pos; ++s) {
                    float w = scores[s] * inv;
                    const float *vs = self_v[l] + (size_t)s * kv_dim + kh * hd;
                    float32x4_t vw = vdupq_n_f32(w);
                    for (int d = 0; d < hd; d += 4) vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vld1q_f32(vs + d), vw));
                }
            }
            c2_linear_dec(m, ao, &dl->sa_o, xn, tmp_bf16);
            for (int d = 0; d < D; ++d) x[d] += xn[d];

            rms_norm_rows(x, dl->cross_norm, xn, 1, D, c->rms_eps);
            c2_linear_dec(m, xn, &dl->ca_q, q, tmp_bf16);
            rms_norm_rows(q, dl->ca_q_norm, q, H, hd, c->rms_eps);
            for (int h = 0; h < H; ++h) {
                const float *qh = q + h * hd;
                float max_s = -1e30f;
                for (int s = 0; s < T_enc; ++s) {
                    const float *ks = cross_k[l] + (size_t)s * D + h * hd;
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (int d = 0; d < hd; d += 4) acc = vfmaq_f32(acc, vld1q_f32(qh + d), vld1q_f32(ks + d));
                    float sc = vaddvq_f32(acc) * scale;
                    scores[s] = sc; if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int s = 0; s < T_enc; ++s) { scores[s] = expf(scores[s] - max_s); sum_e += scores[s]; }
                float inv = 1.0f / sum_e;
                float *oh = ao + h * hd;
                memset(oh, 0, (size_t)hd * sizeof(float));
                for (int s = 0; s < T_enc; ++s) {
                    float w = scores[s] * inv;
                    const float *vs = cross_v[l] + (size_t)s * D + h * hd;
                    float32x4_t vw = vdupq_n_f32(w);
                    for (int d = 0; d < hd; d += 4) vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), vld1q_f32(vs + d), vw));
                }
            }
            c2_linear_cpu(m, ao, &dl->ca_o, xn, 1, tmp_bf16);
            for (int d = 0; d < D; ++d) x[d] += xn[d];

            rms_norm_rows(x, dl->ffn_norm, xn, 1, D, c->rms_eps);
            c2_linear_dec(m, xn, &dl->ffn_gate, g, tmp_bf16);
            c2_linear_dec(m, xn, &dl->ffn_up,   u, tmp_bf16);
            for (int d = 0; d < FF; ++d) g[d] = silu_f32(g[d]) * u[d];
            c2_linear_dec(m, g, &dl->ffn_down, xn, tmp_bf16);
            for (int d = 0; d < D; ++d) x[d] += xn[d];
        }

        if (pos >= n_prompt - 1) {
            rms_norm_rows(x, m->dec_final_norm, xn, 1, D, c->rms_eps);
            c2_linear_dec(m, xn, &m->lm_head, logits, tmp_bf16);
            int best = 0; float best_v = logits[0];
            for (int v = 1; v < c->vocab_size; ++v) if (logits[v] > best_v) { best_v = logits[v]; best = v; }
            out_ids[n_out++] = best;
            if (best == c->eos_id) break;
        }
    }
    m->t_dec_ms += now_ms() - td0;

    for (int l = 0; l < L; ++l) { free(cross_k[l]); free(cross_v[l]); free(self_k[l]); free(self_v[l]); }
    free(cross_k); free(cross_v); free(self_k); free(self_v);
    free(x); free(xn); free(q); free(ao); free(g); free(u); free(logits); free(scores); free(tmp_bf16);
    return n_out;
}

typedef struct { float *rows; int vocab; _Atomic bool nonfinite; } c2_log_probs_t;

static void c2_log_softmax_worker(int tid, int nt, int start, int end, void *arg) {
    (void)tid; (void)nt;
    c2_log_probs_t *p = arg;
    for (int t = start; t < end; ++t) {
        float *row = p->rows + (size_t)t * p->vocab;
        float max = -INFINITY;
        for (int v = 0; v < p->vocab; ++v) if (row[v] > max) max = row[v];
        double sum = 0.0;
        for (int v = 0; v < p->vocab; ++v) sum += expf(row[v] - max);
        if (!isfinite(sum) || sum == 0.0) {
            atomic_store_explicit(&p->nonfinite, true, memory_order_relaxed);
            continue;
        }
        float log_sum = (float)log(sum);
        for (int v = 0; v < p->vocab; ++v) row[v] = (row[v] - max) - log_sum;
    }
}

static int c2_run_align(c2_model_t *m, const char *model_dir, const char *text,
                        const float *mel, int T_mel, double audio_s, bool use_hmx, int repeats) {
    char path[512];
    c2_ctc_tokenizer_t tok = {0};
    c2_target_t target = {0};
    float *x = NULL, *logits = NULL;
    bfloat16_t *tmp = NULL;
    int *starts = NULL, *ends = NULL;
    int rc = 1;
    snprintf(path, sizeof(path), "%s/alignment_tokenizer/tokenizer.json", model_dir);
    if (c2_ctc_tokenizer_load(&tok, path, m->cfg.ctc_vocab) != 0) {
        fprintf(stderr, "Could not load CTC tokenizer: %s\n", path);
        goto done;
    }
    double t_tokenize = now_ms();
    if (c2_make_target(&tok, text, &target) != 0) {
        fprintf(stderr, "Alignment requires a UTF-8 transcript with alignable text\n");
        goto done;
    }
    double tokenize_ms = now_ms() - t_tokenize;
    double frame_s = (double)m->cfg.subsampling_factor * C2_MEL_HOP / C2_SAMPLE_RATE;
    int max_frames = (T_mel - 1) / m->cfg.subsampling_factor + 1;
    int frames = (int)ceil(audio_s * C2_SAMPLE_RATE / (m->cfg.subsampling_factor * C2_MEL_HOP));
    if (frames > max_frames) frames = max_frames;
    if (frames < target.n_labels) {
        fprintf(stderr, "CTC transcript has %d labels for %d audio frames\n", target.n_labels, frames);
        goto done;
    }
    starts = malloc((size_t)target.n_labels * sizeof(*starts));
    ends = malloc((size_t)target.n_labels * sizeof(*ends));
    logits = malloc((size_t)frames * tok.size * sizeof(*logits));
    tmp = malloc((size_t)frames * m->cfg.enc_d * sizeof(*tmp));
    if (!starts || !ends || !logits || !tmp) {
        fprintf(stderr, "Could not allocate alignment buffers\n");
        goto done;
    }

    for (int r = 0; r < repeats; ++r) {
        m->t_sub_ms = m->t_enc_gemm_ms = m->t_enc_hmx_dsp_ms = m->t_enc_pack_ms = 0;
        m->t_enc_attn_ms = m->t_enc_conv_ms = m->t_enc_norm_ms = m->t_enc_act_ms = 0;
        double t0 = now_ms();
        int encoded = c2_encode(m, mel, T_mel, &x, use_hmx, false);
        if (frames > encoded) frames = encoded;
        double t1 = now_ms();
        c2_linear_cpu(m, x, &m->aux_ctc_head, logits, frames, tmp);
        double t2 = now_ms();
        c2_log_probs_t probs = {.rows = logits, .vocab = tok.size, .nonfinite = false};
        pool_run(&m->pool, c2_log_softmax_worker, &probs, frames);
        double t3 = now_ms();
        if (atomic_load_explicit(&probs.nonfinite, memory_order_relaxed) ||
            c2_ctc_viterbi(logits, frames, tok.size, tok.blank, &target, starts, ends) != 0) {
            fprintf(stderr, "No finite CTC alignment for %d labels across %d frames\n",
                    target.n_labels, frames);
            goto done;
        }
        double t4 = now_ms();
        double total = m->t_fe_ms + tokenize_ms + t4 - t0;
        printf("[align %d] mode=%s layers=%d frames=%d labels=%d words=%d | fe=%.2fms tokenize=%.2fms "
               "enc=%.2fms (sub=%.2f dsp=%.2f pack=%.2f attn=%.2f) | "
               "head=%.2fms log_softmax=%.2fms viterbi=%.2fms | total=%.2fms (%.1fx RT)\n",
               r, m->hmx.active ? (m->hmx.stream_mode ? "HMX_FP16_STREAM" : "HMX_FP16") : "CPU_BF16",
               m->cfg.enc_layers, frames, target.n_labels, target.n_words,
               m->t_fe_ms, tokenize_ms, t1 - t0, m->t_sub_ms, m->t_enc_hmx_dsp_ms, m->t_enc_pack_ms,
               m->t_enc_attn_ms, t2 - t1, t3 - t2, t4 - t3, total, audio_s * 1000.0 / total);
        free(x);
        x = NULL;
    }
    for (int i = 0; i < target.n_words; ++i) {
        const c2_word_t *word = &target.words[i];
        printf("[%.2fs - %.2fs] %s\n", starts[word->first] * frame_s,
               fmin(ends[word->end - 1] * frame_s, audio_s), word->text);
    }
    rc = 0;
done:
    free(x); free(logits); free(tmp); free(starts); free(ends);
    free(target.labels); free(target.words); free(target.text);
    c2_ctc_tokenizer_free(&tok);
    return rc;
}

int main(int argc, char **argv) {
    const char *model_dir = "./models/cohere-transcribe-2.0-nano";
    const char *mel_path = NULL;
    const char *wav_path = NULL;
    const char *lang = "ar";
    const char *align_text = NULL;
    int T_mel = 0, threads = 12, repeats = 1;
    bool use_hmx = true, low_mem = false, run_ctc = false;

    bool dec_q4 = false, quant_head = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (strcmp(argv[i], "--mel") == 0 && i + 2 < argc) { mel_path = argv[++i]; T_mel = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) wav_path = argv[++i];
        else if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc) lang = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) repeats = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cpu") == 0) use_hmx = false;
        else if (strcmp(argv[i], "--low-mem") == 0) low_mem = true;
        else if (strcmp(argv[i], "--timestamps") == 0) run_ctc = true;
        else if (strcmp(argv[i], "--align") == 0 && i + 1 < argc) align_text = argv[++i];
        else if (strcmp(argv[i], "--dec-q4") == 0) dec_q4 = quant_head = true;
        else if (strcmp(argv[i], "--dec-q4-bf16-head") == 0) { dec_q4 = true; quant_head = false; }
        else { fprintf(stderr, "Unknown or incomplete option: %s\n", argv[i]); return 2; }
    }
    if ((!mel_path && !wav_path) || (mel_path && wav_path) ||
        (mel_path && T_mel <= 1) || repeats < 1 || threads < 1 ||
        (align_text && (dec_q4 || run_ctc))) {
        fprintf(stderr, "Usage: %s (--wav <16k.wav> | --mel <f32> <T>) [--model <dir>] [--lang ar|en] [--threads 12] [--cpu] [--low-mem] [--align TEXT | --timestamps] [--dec-q4 | --dec-q4-bf16-head] [--repeats N]\n", argv[0]);
        return 2;
    }

    double tl0 = now_ms();
    c2_model_t model;
    if (c2_load(&model, model_dir, threads, use_hmx, low_mem, dec_q4, quant_head, align_text != NULL) != 0) return 1;
    double load_ms = now_ms() - tl0;
    if ((dec_q4 || align_text) && use_hmx && !model.hmx.active) {
        fprintf(stderr, "Could not initialize HMX encoder\n");
        pool_destroy(&model.pool);
        return 1;
    }
    if (dec_q4)
        printf("DECODER: Q4_0 | LM_HEAD: %s | PACKED: %.2f MiB\n",
               quant_head ? "Q4_0" : "BF16", model.dec_q4_bytes / (1024.0 * 1024.0));

    float *mel = NULL;
    double audio_s = 0.0;
    if (wav_path) {
        double tf0 = now_ms();
        mel = wav_to_mel(wav_path, model.fe_fb, model.fe_win, &T_mel, &audio_s, align_text ? &model.pool : NULL);
        model.t_fe_ms = now_ms() - tf0;
        if (!mel) return 1;
    } else {
        mel = (float *)malloc((size_t)T_mel * model.cfg.n_mels * sizeof(float));
        FILE *fm = fopen(mel_path, "rb");
        if (!fm || fread(mel, sizeof(float), (size_t)T_mel * model.cfg.n_mels, fm) != (size_t)T_mel * model.cfg.n_mels) return 1;
        fclose(fm);
        audio_s = (double)(T_mel - 1) * C2_MEL_HOP / C2_SAMPLE_RATE;
    }

    if (align_text) {
        int rc = c2_run_align(&model, model_dir, align_text, mel, T_mel, audio_s, use_hmx, repeats);
        free(mel);
        c2_hmx_cleanup();
        pool_destroy(&model.pool);
        return rc;
    }

    int prompt_ids[6] = { 13764, 7, 4, 5, 221, (strcmp(lang, "en") == 0) ? 62 : 28 };
    int out_ids[300], n_out = 0, T_enc = 0;
    float *enc_out = NULL;

    for (int r = 0; r < repeats; ++r) {
        model.t_sub_ms = model.t_enc_gemm_ms = model.t_enc_hmx_dsp_ms = model.t_enc_pack_ms = 0;
        model.t_enc_attn_ms = model.t_enc_conv_ms = model.t_enc_norm_ms = model.t_enc_act_ms = model.t_ctc_ms = 0;
        model.t_cross_kv_ms = model.t_dec_ms = 0;
        if (enc_out) { free(enc_out); enc_out = NULL; }
        double t0 = now_ms();
        T_enc = c2_encode(&model, mel, T_mel, &enc_out, use_hmx, run_ctc && r == repeats - 1);
        double t1 = now_ms();
        n_out = c2_decode_greedy(&model, enc_out, T_enc, prompt_ids, 6, 256, out_ids);
        double t2 = now_ms();
        int gen_toks = n_out - 6;
        double enc_ms = t1 - t0, dec_ms = t2 - t1;
        const char *mode_s = (!use_hmx || !model.hmx.active) ? "CPU_BF16" : (model.hmx.stream_mode ? "HMX_FP16_STREAM" : "HMX_FP16");
        printf("[rep %d] mode=%s arena=%.1fMB load=%.1fms fe=%.2fms | enc=%.2fms (sub=%.2f gemm=%.2f [dsp=%.2f pack=%.2f] attn=%.2f conv=%.2f norm=%.2f act=%.2f) | "
               "cross_kv=%.2fms dec=%.2fms (%d toks, %.1f tok/s) | total=%.2fms (%.1fx RT)\n",
               r, mode_s, model.hmx.active ? (double)model.hmx.w_arena_bytes / 1e6 : 0.0, load_ms, model.t_fe_ms,
               enc_ms, model.t_sub_ms, model.t_enc_gemm_ms, model.t_enc_hmx_dsp_ms, model.t_enc_pack_ms,
               model.t_enc_attn_ms, model.t_enc_conv_ms, model.t_enc_norm_ms, model.t_enc_act_ms,
               model.t_cross_kv_ms, model.t_dec_ms, gen_toks,
               gen_toks > 0 ? (gen_toks / (model.t_dec_ms / 1e3)) : 0.0,
               enc_ms + dec_ms, audio_s > 0 ? (audio_s * 1e3 / (enc_ms + dec_ms)) : 0.0);
    }

    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    printf("PEAK_RSS: %.1f MiB | DMA_BUF_ARENA: %.1f MiB\n",
           (double)ru.ru_maxrss / 1024.0,
           model.hmx.active ? (double)(model.hmx.w_arena_bytes + model.hmx.ws_arena_bytes) / (1024.0 * 1024.0) : 0.0);
    printf("TEXT: ");
    print_decoded_text(model.vocab, out_ids, n_out);
    printf("TOKENS:");
    for (int i = 0; i < n_out; ++i) printf(" %d", out_ids[i]);
    printf("\n");

    free(enc_out); free(mel);
    if (model.dec_q4_weights) munmap(model.dec_q4_weights, model.dec_q4_bytes);
    c2_hmx_cleanup();
    pool_destroy(&model.pool);
    return 0;
}

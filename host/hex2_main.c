#define _GNU_SOURCE
/*
 * HexEngine v2 - host driver: CDSP layer VM + 18-core SME LM head.
 *
 * --ctx N overrides HEX2_CTX (default 4096); --kv-type q8|q4 overrides HEX2_KV_TYPE (default q8).
 * Only the in-memory DSP header changes (zero .hex2 recompilation).
 * Generation:
 *   HEX2_PROMPT_IDS=<ids.txt> ADSP_LIBRARY_PATH=dsp/out ./host/hex2_main <model.hex2> <model.gguf> [n_gen]
 *   ids.txt = `llama-tokenize -m <gguf> -p "<prompt>" --ids --log-disable` output (include BOS if the model uses one).
 *
 * Server: hex2_main <model.hex2> <model.gguf> --stdio-server
 *   Newline-delimited JSON generate/quit requests on stdin, events on stdout.
 *   Sampling flags set defaults. HEX2_SAMPLER_FULL=1 forces full INT8 scoring.
 *
 * Perplexity (llama-perplexity protocol: chunks of HEX2_PPL_CTX tokens, first token replaced by BOS,
 * second half of each chunk scored with exact INT8 LM-head logits):
 *   HEX2_PPL=<ids.txt> [HEX2_PPL_CTX=512] [HEX2_PPL_CHUNKS=0 (all)] [HEX2_PPL_PREFILL=1] hex2_main <model.hex2> <model.gguf>
 *   HEX2_PPL_PREFILL=1 runs the unscored first half of each chunk as prefill steps.
 *
 * Prefill: prompts run in HMX steps of up to the DSP's prefill cap (64 tokens; steps with >= HEX2_PF_MIN_M
 * tokens, default 4, use HMX; HEX2_PREFILL=0 keeps GEMV steps). Benchmarks / checks on the first N ids of
 * HEX2_PROMPT_IDS: HEX2_BENCH_PP=N (llama-bench pp: N tokens from position 0 + LM head of the last one,
 * HEX2_BENCH_REPS=5 reps after a warm-up), HEX2_PF_CHECK=N (final hidden states, prefill vs M=1 steps).
 * HEX2_PF_DETAIL=1 adds zero-based cosine and first disagreement positions to HEX2_PF_CHECK.
 *
 * Debug: HEX2_DUMP_PC=<pc> runs one step on the first min(prompt, max M) prompt tokens and stops after
 * instruction pc, writing its destination slot [M x width] and the quantized input of token 0 to
 * /tmp/hex2_dump_{out,aq,as}.bin (needs HEX2_CPU_FRAC=0).
 *
 * CPU co-streaming: HEX2_CPU_FRAC=<f> (default 0.2) gives the CPU the last f of every layer's FFN neurons
 * (rounded to 256; 0 = NPU only), computed with the host's own GGUF block kernels (host/hex2_quant.c,
 * bit-identical to ggml's) on the original GGUF blocks while the NPU runs the rest (host/hex2_costream.c). HEX2_CPU_THREADS=<n> (default 12, including the main thread),
 * HEX2_CPU_CORES=<list> pins thread t to the t-th core (default 0,6-11,1-5,12-17: main thread on cpu0).
 *
 * Per token: host writes the FP16->FP32 embedding to the workspace and posts the step in the mailbox;
 * the CDSP's persistent serve() loop runs all layers + final norm (exchanging FFN partial sums with the
 * co-streaming threads at 2 sync points per split layer); then the host LM head picks the next token.
 */

#include "hex2.h"
#include "hex2_costream.h"
#include "hex2_format.h"
#include "remote.h"
#include "rpcmem.h"

#include "hex2_asr.h"
#include "hex2_eagle3.h"
#include "hex2_gguf.h"
#include "hex2_quant.h"
#include "hex2_sampler.h"
#include "hex2_spec.h"
#include "hex2_thermal.h"
#include "hex2_vk.h"

#include <limits.h>

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define QTIMER_HZ 19200000.0

_Static_assert(sizeof(hex2_header_t) == 168U, "hex2_header_t ABI size must remain 168 bytes");
_Static_assert(sizeof(hex2_vm_inst_t) == 40U, "hex2_vm_inst_t ABI size must remain 40 bytes");
_Static_assert(sizeof(hex2_ext_hdr_t) == 128U, "hex2_ext_hdr_t ABI size must remain 128 bytes");
_Static_assert(sizeof(hex2_expert_loc_t) == 24U, "hex2_expert_loc_t ABI size must remain 24 bytes");
_Static_assert(sizeof(hex2_moe_route_t) == 128U, "hex2_moe_route_t ABI size must remain 128 bytes");
_Static_assert(HEX2_WORK_ARENA_OFF + sizeof(hex2_arena_table_t) <= HEX2_WORK_KV_TABLE_OFF, "weight table overlap");
_Static_assert(sizeof(hex2_kv_table_t) <= 4096, "KV table must fit in workspace page 3");
#define SKETCH_TOP_K 256

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* GPT-2 byte-level BPE: map each token code point back to its byte */
static int gpt2_cp_to_byte(uint32_t cp) {
    if ((cp >= 33U && cp <= 126U) || (cp >= 161U && cp <= 172U) || (cp >= 174U && cp <= 255U)) return (int)cp;
    if (cp < 256U || cp >= 256U + 68U) return -1;
    uint32_t n = cp - 256U;
    for (uint32_t b = 0U; b < 256U; ++b) {
        const int printable = (b >= 33U && b <= 126U) || (b >= 161U && b <= 172U) || (b >= 174U && b <= 255U);
        if (!printable && n-- == 0U) return (int)b;
    }
    return -1;
}

static void print_token(const char *tok) {
    for (const unsigned char *p = (const unsigned char *)tok; *p; ) {
        uint32_t cp;
        int len;
        if (p[0] < 0x80U) { cp = p[0]; len = 1; }
        else if ((p[0] & 0xE0U) == 0xC0U && p[1]) { cp = ((p[0] & 0x1FU) << 6) | (p[1] & 0x3FU); len = 2; }
        else if ((p[0] & 0xF0U) == 0xE0U && p[1] && p[2]) { cp = ((p[0] & 0x0FU) << 12) | ((p[1] & 0x3FU) << 6) | (p[2] & 0x3FU); len = 3; }
        else { putchar(*p++); continue; }
        const int b = gpt2_cp_to_byte(cp);
        if (b >= 0) putchar(b);
        else fwrite(p, 1, (size_t)len, stdout);
        p += len;
    }
    fflush(stdout);
}

/* Host LM-head state: INT8 head plus optional 2-bit sketch.
 * The full head (mode 0, PPL) uses two INT8 activation rows h ~= a1*q1 + a2*q2 (q2 = residual): one
 * per-token INT8 scale loses accuracy on hidden states with outliers (Qwen2.5: PPL +1.6%, 6.5% argmax
 * flips), the M=2 SME pass costs the same weight traffic as M=1.
 * SME kernels cover rows [0, V64); rows [V64, V) (V not a multiple of 64) are scored here. */
typedef struct {
    uint32_t dim, V, V64;
    int mode;            /* 0 = full INT8 SME, 3 = sketch + exact INT8 rescoring */
    int verify, checked, mismatch;
    hex2_lmsk_t *sk;
    const float *h;      /* hidden vector of the last lm_prepare (sketch mode) */
    int threads;
    const int8_t *b8;
    const float *s8;
    const float *bias;   /* optional FP32[V] output bias (Track C ASR head.bias) */
    int8_t *a_raw;       /* [2][dim]: q1 then residual q2 */
    int8_t *a_pk;
    float *residual, *logits;
    int32_t *c;          /* [2][V64] */
    float a_scale[2];
    float output_mult;   /* pre-softcap logit multiplier (default 1.0f) */
    float softcap;       /* > 0.0f: cap * tanhf(logit / cap) */
} lm_head_t;

static inline float lm_postprocess_logit(const lm_head_t *lm, float z) {
    if (lm->output_mult != 1.0f) z *= lm->output_mult;
    if (lm->softcap > 0.0f) z = lm->softcap * tanhf(z / lm->softcap);
    return z;
}

static float quant_i8(const float *x, uint32_t n, int8_t *q) {
    float amax = 0.0f;
    for (uint32_t d = 0; d < n; ++d) { float v = fabsf(x[d]); if (v > amax) amax = v; }
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    for (uint32_t d = 0; d < n; ++d) {
        int32_t v = (int32_t)lrintf(x[d] * inv);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        q[d] = (int8_t)v;
    }
    return amax / 127.0f;
}

/* Exact INT8 row dot from the SME layout [rows/16][K/4][16][4] against activation row q */
static int32_t lm_row_dot(const lm_head_t *lm, uint32_t v, const int8_t *q) {
    const uint32_t k4 = lm->dim >> 2;
    const int8_t *base = lm->b8 + (size_t)(v >> 4) * k4 * 64U + (size_t)(v & 15U) * 4U;
    int32_t acc = 0;
    for (uint32_t ki = 0; ki < k4; ++ki)
        for (uint32_t i = 0; i < 4U; ++i) acc += (int32_t)base[(size_t)ki * 64U + i] * q[ki * 4U + i];
    return acc;
}

static void lm_prepare(lm_head_t *lm, const float *h) {
    lm->h = h;
    lm->a_scale[0] = quant_i8(h, lm->dim, lm->a_raw);
    for (uint32_t d = 0; d < lm->dim; ++d) lm->residual[d] = h[d] - lm->a_scale[0] * (float)lm->a_raw[d];
    lm->a_scale[1] = quant_i8(lm->residual, lm->dim, lm->a_raw + lm->dim);
}

/* Integer dots of both activation rows for every vocab row: c[0][v], c[1][v] */
static void lm_full(lm_head_t *lm) {
    hex2_sme_pack_i8(lm->a_raw, lm->a_pk, 2, (int)lm->dim);
    hex2_sme_lmhead_i8(lm->a_pk, lm->b8, lm->c, 2, (int)lm->dim, (int)lm->V64, lm->threads);
    /* tail rows live after both SME rows: c[2*V64 + 2*(v-V64) + r] */
    int32_t *tail = lm->c + 2U * lm->V64;
    for (uint32_t v = lm->V64; v < lm->V; ++v) {
        tail[2U * (v - lm->V64)]      = lm_row_dot(lm, v, lm->a_raw);
        tail[2U * (v - lm->V64) + 1U] = lm_row_dot(lm, v, lm->a_raw + lm->dim);
    }
}

static inline float lm_logit(const lm_head_t *lm, uint32_t v) {
    int32_t c0, c1;
    if (v < lm->V64) {
        c0 = lm->c[v];
        c1 = lm->c[lm->V64 + v];
    } else {
        c0 = lm->c[2U * lm->V64 + 2U * (v - lm->V64)];
        c1 = lm->c[2U * lm->V64 + 2U * (v - lm->V64) + 1U];
    }
    const float raw = lm->s8[v] * (lm->a_scale[0] * (float)c0 + lm->a_scale[1] * (float)c1) + (lm->bias ? lm->bias[v] : 0.0f);
    return lm_postprocess_logit(lm, raw);
}

static int lm_argmax(lm_head_t *lm, int mode, float *best_val) {
    if (mode == 3) {
        float bv = 0.0f;
        const int tok = hex2_lmsk_argmax(lm->sk, lm->h, lm->a_raw, lm->a_scale, lm->threads, &bv);
        if (best_val) *best_val = lm_postprocess_logit(lm, bv);
        return tok;
    }
    lm_full(lm);
    int bi = 0;
    float bv = -INFINITY;
    for (uint32_t v = 0; v < lm->V; ++v) {
        const float x = lm_logit(lm, v);
        if (x > bv) { bv = x; bi = (int)v; }
    }
    if (best_val) *best_val = bv;
    return bi;
}

/* Always report the unmodified two-row INT8 logit, before penalties and temperature. */
static int lm_sample(lm_head_t *lm, hex2_sampler_t *s, int full, float *logit) {
    const int greedy = s->p.temp <= 0 && !s->ring_len;
    if (!lm->verify && greedy) return lm_argmax(lm, full ? 0 : 3, logit);
    if (!lm->verify && !full) {
        hex2_logit_pair_t pairs[SKETCH_TOP_K];
        int n = hex2_lmsk_topk_logits(lm->sk, lm->h, lm->a_raw, lm->a_scale, lm->threads, pairs, SKETCH_TOP_K);
        if (lm->output_mult != 1.0f || lm->softcap > 0.0f) {
            for (int i = 0; i < n; ++i)
                pairs[i].logit = lm_postprocess_logit(lm, pairs[i].logit);
        }
        int tok = hex2_sampler_sample(s, pairs, NULL, n);
        for (int i = 0; i < n; ++i) {
            if (pairs[i].id == tok) { *logit = pairs[i].logit; return tok; }
        }
        return -1;
    }
    if (!lm->logits) lm->logits = malloc(lm->V * sizeof(float));
    if (!lm->logits) return -1;
    lm_full(lm);
    for (uint32_t v = 0; v < lm->V; ++v) lm->logits[v] = lm_logit(lm, v);
    if (lm->verify) {
        int best = 0;
        for (uint32_t v = 1; v < lm->V; ++v)
            if (lm->logits[v] > lm->logits[best]) best = (int)v;
        ++lm->checked;
        lm->mismatch += best != lm_argmax(lm, 3, NULL);
        if (greedy) { *logit = lm->logits[best]; return best; }
    }
    int tok = hex2_sampler_sample(s, NULL, lm->logits, (int)lm->V);
    if (tok >= 0) *logit = lm->logits[tok];
    return tok;
}

static void lm_free(lm_head_t *lm) {
    hex2_lmsk_free(lm->sk);
    free(lm->a_raw);
    free(lm->a_pk);
    free(lm->residual);
    free(lm->c);
    free(lm->logits);
}

/* Full INT8-head logits of the prepared vector: returns -log softmax(target), argmax in *top. */
static double lm_nll(lm_head_t *lm, int target, int *top) {
    lm_full(lm);
    double mx = -INFINITY;
    int bi = 0;
    for (uint32_t v = 0; v < lm->V; ++v) {
        const double l = lm_logit(lm, v);
        if (l > mx) { mx = l; bi = (int)v; }
    }
    double sum = 0.0;
    for (uint32_t v = 0; v < lm->V; ++v) sum += exp((double)lm_logit(lm, v) - mx);
    *top = bi;
    return mx + log(sum) - (double)lm_logit(lm, (uint32_t)target);
}

/* ------------------------------------------------------------------ CDSP session (mailbox) */

typedef struct {
    remote_handle64 h;
    uint8_t *work;
    hex2_mbox_t *mb;
    const hex2_header_t *hdr;   /* .hex2 file header: model shape and vocab */
    const __fp16 *emb;
    const float *asr_pos_enc;   /* Track C ASR: [max_seq x dim] decoder pos_enc */
    const float *asr_emb_nw;    /* Track C ASR: [dim] dec.embed.norm.weight */
    const float *asr_emb_nb;    /* Track C ASR: [dim] dec.embed.norm.bias */
    uint32_t asr_enc_len;       /* Track C ASR: T_enc of last HEX2_STEP_ENCODE */
    uint32_t tap_layers[3];     /* EAGLE-3 hidden-state tap layer IDs (when HEX2_STEP_TAP_HIDDEN) */
    uint32_t n_taps;            /* number of active tap layers (0 or 3) */
    uint32_t m_cap;             /* max M of a GEMV step */
    uint32_t pf_cap;            /* max M of an HMX prefill step (0: none) */
    uint32_t pf_min;            /* steps with M >= pf_min use the HMX path */
    uint32_t pf_no_cpu;         /* the image's prefill program runs whole FFNs on the DSP (no co-streaming) */
    uint32_t go;
    double next_thermal_check;
    hex2_thermal_t thermal;
    pthread_t serve_th;
    volatile int serve_alive;
    int serve_started;
    int serve_rc;
    hex2_cs_t *cs;              /* CPU co-streaming (NULL: NPU only) */
    hex2_vk_ctx_t *vk;          /* Adreno Vulkan dp4acc backend (NULL: CDSP) */
    float *vk_in;               /* [HEX2_MAX_TOKENS x dim] host input staging */
    float *vk_out;              /* [HEX2_MAX_TOKENS x dim] host output staging */
    int vk_fd;                  /* open .hex2 fd for Vulkan weight loading */
    double last_vk_ms;          /* last GPU timestamp ms */
} dsp_t;

static hex2_step_desc_t *step_desc(dsp_t *d) { return (hex2_step_desc_t *)(d->work + HEX2_WORK_STEP_OFF); }
static float *out_hidden(dsp_t *d) { return d->vk ? d->vk_out : (float *)(d->work + HEX2_WORK_OUT_OFF); }

/* The DSP's DMA reads and writes memory directly (cache bypass): clean what the CPU wrote before the
 * DSP reads it, invalidate what the DSP wrote before the CPU reads it (64-byte lines, aligned ranges). */
static void dc_clean_range(const void *p, size_t n) {
    for (size_t o = 0; o < n; o += 64) __asm__ volatile("dc cvac, %0" :: "r"((const uint8_t *)p + o) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

static void dc_inval_range(const void *p, size_t n) {
    for (size_t o = 0; o < n; o += 64) __asm__ volatile("dc civac, %0" :: "r"((const uint8_t *)p + o) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

static void *serve_main(void *arg) {
    dsp_t *d = (dsp_t *)arg;
    uint32 n = 0;
    d->serve_rc = hex2_serve(d->h, &n);
    __atomic_store_n(&d->serve_alive, 0, __ATOMIC_RELEASE);
    return NULL;
}

/* (Re)start the DSP's persistent serve() call on its own thread (it returns after 10 s idle) */
static int serve_start(dsp_t *d) {
    if (d->serve_started) pthread_join(d->serve_th, NULL);
    d->serve_alive = 1;
    d->serve_started = 1;
    if (pthread_create(&d->serve_th, NULL, serve_main, d) != 0) { d->serve_alive = 0; d->serve_started = 0; return -1; }
    const double t0 = now_s();
    while (!__atomic_load_n(&d->mb->serving, __ATOMIC_ACQUIRE)) {
        if (!__atomic_load_n(&d->serve_alive, __ATOMIC_ACQUIRE)) { fprintf(stderr, "serve() returned 0x%x\n", d->serve_rc); return -1; }
        if (now_s() - t0 > 10.0) { fprintf(stderr, "serve() did not start\n"); return -1; }
        usleep(50);
    }
    return 0;
}

/* Returns 0 when the DSP left serve(); otherwise the session must stay open (never unmap under it) */
static int serve_stop(dsp_t *d) {
    if (!d->serve_started) return 0;
    __atomic_store_n(&d->mb->stop, 1U, __ATOMIC_RELEASE);
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 15;
    if (pthread_timedjoin_np(d->serve_th, NULL, &ts) != 0) {
        fprintf(stderr, "[warn] DSP serve() did not stop within 15 s\n");
        return -1;
    }
    d->serve_started = 0;
    __atomic_store_n(&d->mb->stop, 0U, __ATOMIC_RELEASE);
    return 0;
}

/* One CDSP step over tokens toks[0..m) at positions pos0.. ; *qt = DSP step time (QTimer ticks).
 * Steps with m >= pf_min run on the HMX prefill path. */
static int dsp_step(dsp_t *d, const int *toks, uint32_t m, uint32_t pos0, uint32_t flags, uint32_t dump_pc, uint64 *qt) {
    if (d->vk) {
        if (m == 0U || m > d->m_cap) {
            fprintf(stderr, "step of %u tokens exceeds the GPU's cap (%u)\n", m, d->m_cap);
            return -1;
        }
        const uint32_t dim = d->hdr->dim;
        for (uint32_t r = 0; r < m; ++r) {
            const __fp16 *e = d->emb + (size_t)toks[r] * dim;
            float *dst = d->vk_in + (size_t)r * dim;
            for (uint32_t i = 0; i < dim; ++i) dst[i] = (float)e[i];
        }
        const int rc = hex2_vk_step(d->vk, d->vk_in, d->vk_out, pos0, m);
        if (rc != 0) return rc;
        hex2_vk_info_t vki;
        hex2_vk_get_info(d->vk, &vki);
        d->last_vk_ms = vki.last_gpu_ms;
        if (qt) *qt = (uint64)(vki.last_gpu_ms * 1e-3 * QTIMER_HZ + 0.5);
        return 0;
    }
    if (!__atomic_load_n(&d->serve_alive, __ATOMIC_ACQUIRE) && serve_start(d) != 0) return -1;
    if (d->pf_cap && m >= d->pf_min) flags |= HEX2_STEP_PREFILL;
    if (m > ((flags & HEX2_STEP_PREFILL) ? d->pf_cap : d->m_cap)) {
        fprintf(stderr, "step of %u tokens exceeds the DSP's cap (GEMV %u, prefill %u)\n", m, d->m_cap, d->pf_cap);
        return -1;
    }
    hex2_step_desc_t *st = step_desc(d);
    float *in_h = (float *)(d->work + HEX2_WORK_IN_OFF);
    const uint32_t dim = d->hdr->dim;
    memset(st, 0, sizeof(*st));
    st->m = m;
    for (uint32_t r = 0; r < m; ++r) {
        if (d->asr_pos_enc) {
            hex2_asr_embed_tok(in_h + (size_t)r * dim, d->emb, d->asr_pos_enc, d->asr_emb_nw, d->asr_emb_nb,
                               dim, toks[r], pos0 + r, d->hdr->rms_eps);
        } else {
            const __fp16 *e = d->emb + (size_t)toks[r] * dim;
            for (uint32_t i = 0; i < dim; ++i) in_h[(size_t)r * dim + i] = (float)e[i];
        }
    }
    st->kv_len = pos0 + m;
    st->flags = flags;
    st->dump_pc = dump_pc;
    st->enc_len = d->asr_enc_len;
    if (flags & HEX2_STEP_TAP_HIDDEN) {
        st->n_taps = d->n_taps;
        for (uint32_t i = 0; i < 3U; ++i) st->tap_layers[i] = d->tap_layers[i];
    }
    dc_clean_range(st, sizeof(*st));
    dc_clean_range(in_h, (size_t)m * dim * 4U);

    const uint32_t go = ++d->go;
    hex2_cs_t *cs = ((flags & HEX2_STEP_PREFILL) && d->pf_no_cpu) ? NULL : d->cs;
    if (cs) hex2_cs_begin(cs, m, go);
    __atomic_store_n(&d->mb->go_seq, go, __ATOMIC_RELEASE);
    int cs_ok = 1;
    if (cs) cs_ok = hex2_cs_finish(cs) == 0;
    const double t0 = now_s();
    uint32_t spins = 0;
    while (__atomic_load_n(&d->mb->done_seq, __ATOMIC_ACQUIRE) != go) {
        __asm__ volatile("yield" ::: "memory");
        if ((++spins & 0xFFFFU) == 0U &&
            (!__atomic_load_n(&d->serve_alive, __ATOMIC_ACQUIRE) || now_s() - t0 > 30.0)) {
            fprintf(stderr, "step %u: no completion from the DSP (serve %s) [go=%u done=%u dsp_evt=%u cpu_evt=%u cs_ok=%d]\n",
                    go, d->serve_alive ? "running" : "returned",
                    d->mb->go_seq, d->mb->done_seq, d->mb->dsp_evt, d->mb->cpu_evt, cs_ok);
            return -1;
        }
    }
    const int rc = d->mb->status;
    dc_inval_range(st, sizeof(*st));
    dc_inval_range(out_hidden(d), (flags & HEX2_STEP_DUMP) ? HEX2_WORK_ROWS_BYTES : (size_t)m * dim * 4U);
    if (rc == 0 && (flags & HEX2_STEP_TAP_HIDDEN) && d->n_taps > 0U)
        dc_inval_range(d->work + HEX2_WORK_TAP_OFF, (size_t)d->n_taps * m * dim * 4U);
    if (qt) *qt = st->t_total;
    if (rc == 0 && !cs_ok) {
        fprintf(stderr, "step %u: DSP finished before the CPU co-stream events (image/host mismatch)\n", go);
        return -1;
    }
    return rc;
}

/* Track C ASR: run encoder program on CDSP with [T_enc x enc_dim] FP32 input and populate cross_kv. */
static int dsp_encode_asr(dsp_t *d, const float *enc_in, uint32_t T_enc, uint32_t enc_dim, uint64 *qt) {
    if (!__atomic_load_n(&d->serve_alive, __ATOMIC_ACQUIRE) && serve_start(d) != 0) return -1;
    const size_t in_bytes = (size_t)T_enc * enc_dim * sizeof(float);
    if (in_bytes > HEX2_WORK_KV_OFF - HEX2_WORK_IN_OFF) {
        fprintf(stderr, "ASR encoder input (%zu B) exceeds workspace window\n", in_bytes);
        return -1;
    }
    hex2_step_desc_t *st = step_desc(d);
    float *in_h = (float *)(d->work + HEX2_WORK_IN_OFF);
    memset(st, 0, sizeof(*st));
    st->m = T_enc;
    st->enc_len = T_enc;
    st->flags = HEX2_STEP_ENCODE;
    memcpy(in_h, enc_in, in_bytes);
    dc_clean_range(st, sizeof(*st));
    dc_clean_range(in_h, in_bytes);

    const uint32_t go = ++d->go;
    __atomic_store_n(&d->mb->go_seq, go, __ATOMIC_RELEASE);
    const double t0 = now_s();
    uint32_t spins = 0;
    while (__atomic_load_n(&d->mb->done_seq, __ATOMIC_ACQUIRE) != go) {
        __asm__ volatile("yield" ::: "memory");
        if ((++spins & 0xFFFFU) == 0U &&
            (!__atomic_load_n(&d->serve_alive, __ATOMIC_ACQUIRE) || now_s() - t0 > 60.0)) {
            fprintf(stderr, "ASR encode step %u: no completion from DSP\n", go);
            return -1;
        }
    }
    const int rc = d->mb->status;
    dc_inval_range(st, sizeof(*st));
    if (qt) *qt = st->t_total;
    if (rc == 0) d->asr_enc_len = T_enc;
    return rc;
}

/* Tokens toks[0..n) at positions pos0.. in steps of the largest M the DSP takes (HMX prefill steps,
 * GEMV steps for a tail shorter than pf_min). *last_m = tokens in the last step (its rows are in OUT). */
static int dsp_prefill(dsp_t *d, const int *toks, uint32_t n, uint32_t pos0, uint32_t *last_m, uint32_t *n_steps) {
    const uint32_t cap = d->pf_cap ? d->pf_cap : d->m_cap;
    for (uint32_t p = 0; p < n;) {
        if (n >= 1024U && p > 0U && now_s() >= d->next_thermal_check) {
            (void)hex2_thermal_surf_check(&d->thermal, NULL, NULL);
            d->next_thermal_check = now_s() + 2.0;
        }
        uint32_t m = (n - p < cap) ? n - p : cap;
        if (d->pf_cap && m < d->pf_min && m > d->m_cap) m = d->m_cap;
        const int rc = dsp_step(d, toks + p, m, pos0 + p, 0U, 0U, NULL);
        if (rc != 0) return rc;
        p += m;
        *last_m = m;
        if (n_steps) (*n_steps)++;
    }
    return 0;
}

/* Interleave planar [3][m][dim] DSP tap buffer at HEX2_WORK_TAP_OFF into row-major h_3x[m][3*dim]. */
static void dsp_gather_tap3(const dsp_t *d, uint32_t m, float *h_3x) {
    const uint32_t dim = d->hdr->dim;
    const float *tap = (const float *)(d->work + HEX2_WORK_TAP_OFF);
    const size_t plane = (size_t)m * dim;
    for (uint32_t r = 0; r < m; ++r) {
        float *dst = h_3x + (size_t)r * (3U * dim);
        memcpy(dst,            tap + (size_t)r * dim,              (size_t)dim * sizeof(float));
        memcpy(dst + dim,      tap + plane + (size_t)r * dim,      (size_t)dim * sizeof(float));
        memcpy(dst + 2U * dim, tap + 2U * plane + (size_t)r * dim, (size_t)dim * sizeof(float));
    }
}

/* Prefill target on CDSP with 3-layer hidden-state tapping and stream-prefill EAGLE-3 KV cache.
 * Caps chunk M <= HEX2_WORK_TAP_BYTES / (3 * dim * 4) so the DSP tap buffer never overflows.
 * EAGLE-3 alignment: KV[i] pairs (toks[i + 1], h_3x[i]) for i in [0 .. n - 2],
 * and last prompt token fuses h_3x[n - 1] into staged_g at kv_pos = n - 1. */
static int dsp_prefill_eagle3(dsp_t *d, hex2_eagle3_t *e3, const int *toks, uint32_t n,
                              uint32_t *last_m, uint32_t *n_steps) {
    const uint32_t dim = d->hdr->dim;
    const uint32_t tap_cap = HEX2_WORK_TAP_BYTES / (3U * dim * 4U);
    if (tap_cap == 0U || n == 0U) return -1;
    uint32_t cap = d->pf_cap ? d->pf_cap : d->m_cap;
    if (cap > tap_cap) cap = tap_cap;

    float *h_3x = (float *)malloc((size_t)cap * 3U * dim * sizeof(float));
    float *g_last = (float *)malloc((size_t)dim * sizeof(float));
    if (!h_3x || !g_last) {
        free(g_last);
        free(h_3x);
        return -1;
    }

    int rc = 0;
    for (uint32_t p = 0U; p < n;) {
        if (n >= 1024U && p > 0U && now_s() >= d->next_thermal_check) {
            (void)hex2_thermal_surf_check(&d->thermal, NULL, NULL);
            d->next_thermal_check = now_s() + 2.0;
        }
        uint32_t m = (n - p < cap) ? (n - p) : cap;
        if (d->pf_cap && m < d->pf_min && m > d->m_cap) m = d->m_cap;
        rc = dsp_step(d, toks + p, m, p, HEX2_STEP_TAP_HIDDEN, 0U, NULL);
        if (rc != 0) break;
        dsp_gather_tap3(d, m, h_3x);

        const uint32_t n_pair = (p + m < n) ? m : (m - 1U);
        if (n_pair > 0U) {
            if (hex2_eagle3_prefill(e3, toks + p + 1U, h_3x, n_pair, p) != 0) {
                rc = -1;
                break;
            }
        }
        if (p + m == n) {
            const float *last_h = h_3x + (size_t)(m - 1U) * (3U * dim);
            if (hex2_eagle3_fuse_hidden(e3, last_h, g_last, 1U) != 0 ||
                hex2_eagle3_set_state(e3, g_last, n - 1U) != 0) {
                rc = -1;
                break;
            }
        }

        p += m;
        *last_m = m;
        if (n_steps) (*n_steps)++;
    }
    free(g_last);
    free(h_3x);
    return rc;
}

/* ------------------------------------------------------------------ DSP image (weight arenas) */

typedef struct {
    void *base[HEX2_MAX_ARENAS];
    uint64_t bytes[HEX2_MAX_ARENAS];
    uint32_t n;
    uint64_t mapped_bytes; /* sum of rounded arenas */
    uint64_t tile_bytes;   /* DSP weight bytes streamed per decode step */
    uint64_t pf_extra;     /* bytes stored only for the full-FFN prefill program (CPU neurons) */
    uint32_t n_split;
    uint32_t pf_full;      /* the image has a prefill program without CPU syncs */
    uint32_t is_moe;
    uint32_t moe_offload;  /* Regime 2: routed experts run on host from mmap'd GGUF */
    uint32_t n_moe_layers;
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t expert_ffn_dim;
} image_t;

typedef struct {
    const uint8_t *src;
    uint64_t src_stride;
    uint32_t rows, row_bytes, arena;
    uint64_t off;
} tile_copy_t;

static uint64_t align_up64(uint64_t x, uint64_t a) { return (x + a - 1U) / a * a; }

/* Place a tile copy in the arenas (arena 0 starts with the header); returns -1 if it does not fit */
static int place_tiles(tile_copy_t *c, uint64_t *fill, uint32_t *arena) {
    const uint64_t bytes = (uint64_t)c->rows * c->row_bytes;
    uint64_t off = align_up64(fill[*arena], 1024U);
    if (off + bytes > HEX2_ARENA_MAX_BYTES) {
        if (++*arena >= HEX2_MAX_ARENAS || bytes > HEX2_ARENA_MAX_BYTES) return -1;
        off = 0;
    }
    fill[*arena] = off + bytes;
    c->arena = *arena;
    c->off = off;
    return 0;
}

#define HEX2_PD_BYTES (3840ULL * 1024U * 1024U)

static const char *kv_fmt_name(uint32_t kv_fmt) {
    return kv_fmt == HEX2_KV_Q4_0 ? "Q4_0" : "Q8_0";
}

static uint64_t kv_size(const hex2_header_t *h, uint32_t ctx, uint32_t kv_fmt) {
    const uint32_t nl = (h->runtime_flags & HEX2_HDR_ASR) ? (2U * h->n_layers) : h->n_layers;
    return (uint64_t)nl * hex2_kv_layer_bytes_fmt(ctx, h->n_kv_heads * h->head_dim, kv_fmt);
}

/* Check the actual packed and rounded image, including any prefill-only weights. */
static int check_budget(const hex2_header_t *h, uint32_t ctx, uint32_t kv_fmt, uint64_t weights) {
    const uint64_t fixed = weights + HEX2_WORK_KV_OFF, kv = kv_size(h, ctx, kv_fmt);
    if (fixed + kv <= HEX2_PD_BYTES) return 0;
    uint32_t fit = ctx;
    while (fit >= 128U && fixed + kv_size(h, fit, kv_fmt) > HEX2_PD_BYTES) fit -= 32U;
    fprintf(stderr, "--ctx %u exceeds unsigned PD VA: weights %.6f MiB + %s KV %.6f MiB + workspace 9 MiB "
            "= %.6f MiB (budget 3840 MiB). ", ctx, weights / 1048576., kv_fmt_name(kv_fmt),
            kv / 1048576., (fixed + kv) / 1048576.);
    if (fit >= 128U) fprintf(stderr, "Maximum --ctx %u at this split. ", fit);
    else fprintf(stderr, "Even --ctx 128 exceeds this budget. ");
    fprintf(stderr, "Raise HEX2_CPU_FRAC, %sdisable full-FFN prefill (HEX2_PF_FULL=0).\n",
            kv_fmt == HEX2_KV_Q8_0 ? "use --kv-type q4, or " : "or ");
    return -1;
}

/* Build the DSP image from the .hex2 file. Main program: layer l keeps FFN neurons [0, f_dsp[l]) (gate/up
 * row tiles and the K-prefix of every ffn_down tile); split layers get CPU_EXPORT after the FFN norm and
 * CPU_ADD after ffn_down. With pf_full, the image also stores the CPU's neurons (gate/up rows right after
 * the DSP rows; ffn_down K-suffix tiles) and a prefill program that runs whole FFNs on the DSP: full-width
 * gate/up/SwiGLU and ffn_down as K-prefix + K-suffix matmuls (aux1 = first input column).
 * Tiles are packed into arenas of <= HEX2_ARENA_MAX_BYTES; arena 0 starts with the header. */
static int build_image(const uint8_t *file, const uint32_t *f_dsp, int pf_full, int moe_offload,
                       uint32_t ctx_len, uint32_t kv_fmt, image_t *im) {
    const hex2_header_t *fh = (const hex2_header_t *)file;
    const hex2_vm_inst_t *fp = (const hex2_vm_inst_t *)(file + fh->manifest_off);
    const uint32_t ffn = fh->ffn_dim, dim = fh->dim, nl = fh->n_layers;
    memset(im, 0, sizeof(*im));

    const int is_asr = ((fh->runtime_flags & HEX2_HDR_ASR) != 0U && fh->ext_off != 0U);
    if (is_asr) {
        const hex2_ext_hdr_t *fext = (const hex2_ext_hdr_t *)(file + fh->ext_off);
        if (fext->magic != HEX2_EXT_MAGIC || fext->size < sizeof(hex2_ext_hdr_t) || !fext->enc_n_inst) {
            fprintf(stderr, "build_image: invalid ASR ext header\n");
            return -1;
        }
        const uint32_t total_inst = fh->n_instructions + fext->enc_n_inst;
        hex2_vm_inst_t *prog = (hex2_vm_inst_t *)calloc(total_inst, sizeof(hex2_vm_inst_t));
        tile_copy_t *cp = (tile_copy_t *)calloc(total_inst, sizeof(tile_copy_t));
        if (!prog || !cp) { free(prog); free(cp); return -1; }
        const uint64_t manifest_off = 4096U;
        const uint64_t sram_off = align_up64(manifest_off + (uint64_t)total_inst * sizeof(hex2_vm_inst_t), 4096U);
        uint64_t fill[HEX2_MAX_ARENAS] = { align_up64(sram_off + fh->sram_bytes, 4096U) };
        uint32_t arena = 0, ncp = 0;
        for (uint32_t pc = 0; pc < total_inst; ++pc) {
            hex2_vm_inst_t in = fp[pc];
            if (in.op == HEX2_OP_MATMUL) {
                tile_copy_t c = { file + fh->tiles_off + in.w_off, in.tile_bytes, in.n / HEX2_TILE_ROWS, in.tile_bytes, 0, 0 };
                if (place_tiles(&c, fill, &arena) != 0) goto asr_fail;
                in.arena = c.arena;
                in.w_off = c.off;
                cp[ncp++] = c;
                im->tile_bytes += (uint64_t)c.rows * c.row_bytes;
            }
            prog[pc] = in;
        }
        im->n = arena + 1U;
        for (uint32_t a = 0; a < im->n; ++a) {
            im->bytes[a] = align_up64(fill[a], 65536U);
            im->mapped_bytes += im->bytes[a];
        }
        if (check_budget(fh, ctx_len, kv_fmt, im->mapped_bytes)) goto asr_fail;
        for (uint32_t a = 0; a < im->n; ++a) {
            im->base[a] = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)im->bytes[a]);
            if (!im->base[a]) {
                fprintf(stderr, "rpcmem_alloc(%llu) failed for arena %u\n", (unsigned long long)im->bytes[a], a);
                goto asr_fail;
            }
        }
        hex2_header_t h = *fh;
        h.max_seq = ctx_len;
        h.runtime_flags = (h.runtime_flags & ~3U) | (kv_fmt & 3U);
        h.manifest_off = manifest_off;
        h.manifest_bytes = (uint64_t)total_inst * sizeof(hex2_vm_inst_t);
        h.n_instructions = fh->n_instructions;
        h.pf_n_instructions = 0;
        h.sram_off = sram_off;
        h.tiles_off = 0;
        h.tiles_bytes = im->tile_bytes;
        h.vocab_off = 0;
        h.vocab_bytes = 0;
        uint8_t *a0 = (uint8_t *)im->base[0];
        memset(a0, 0, (size_t)fill[0]);
        memcpy(a0, &h, sizeof(h));
        memcpy(a0 + h.ext_off, fext, sizeof(*fext));
        memcpy(a0 + manifest_off, prog, (size_t)total_inst * sizeof(hex2_vm_inst_t));
        memcpy(a0 + sram_off, file + fh->sram_off, (size_t)fh->sram_bytes);
        for (uint32_t i = 0; i < ncp; ++i)
            memcpy((uint8_t *)im->base[cp[i].arena] + cp[i].off, cp[i].src, (size_t)cp[i].rows * cp[i].row_bytes);
        free(prog); free(cp);
        return 0;
    asr_fail:
        for (uint32_t a = 0; a < HEX2_MAX_ARENAS; ++a) if (im->base[a]) { rpcmem_free(im->base[a]); im->base[a] = NULL; }
        free(prog); free(cp);
        return -1;
    }

    const int is_moe = ((fh->runtime_flags & HEX2_HDR_MOE) != 0U && fh->ext_off != 0U);
    if (is_moe) {
        const hex2_ext_hdr_t *fext = (const hex2_ext_hdr_t *)(file + fh->ext_off);
        if (fext->magic != HEX2_EXT_MAGIC || fext->size < sizeof(hex2_ext_hdr_t) ||
            !fext->n_experts || !fext->n_experts_used || !fext->n_moe_layers) {
            fprintf(stderr, "build_image: invalid MoE ext header\n");
            return -1;
        }
        im->is_moe = 1U;
        im->moe_offload = moe_offload ? 1U : 0U;
        im->n_moe_layers = fext->n_moe_layers;
        im->n_experts = fext->n_experts;
        im->n_experts_used = fext->n_experts_used;
        im->expert_ffn_dim = fext->expert_ffn_dim;
        const uint32_t n_max = fh->n_instructions + (moe_offload ? fext->n_moe_layers : 0U);
        const uint64_t tbl_entries = (uint64_t)fext->n_moe_layers * fext->n_experts;
        const uint64_t tbl_bytes = moe_offload ? 0ULL : tbl_entries * sizeof(hex2_expert_loc_t);
        const uint64_t max_cp = (uint64_t)fh->n_instructions + (moe_offload ? 0ULL : 3ULL * tbl_entries);
        hex2_vm_inst_t *prog = (hex2_vm_inst_t *)calloc(n_max, sizeof(hex2_vm_inst_t));
        tile_copy_t *cp = (tile_copy_t *)calloc((size_t)max_cp, sizeof(tile_copy_t));
        hex2_expert_loc_t *moe_tbl = tbl_bytes ? (hex2_expert_loc_t *)calloc((size_t)tbl_entries, sizeof(hex2_expert_loc_t)) : NULL;
        if (!prog || !cp || (tbl_bytes && !moe_tbl)) {
            free(prog); free(cp); free(moe_tbl);
            return -1;
        }
        const uint64_t manifest_off = 4096U;
        const uint64_t sram_off = align_up64(manifest_off + (uint64_t)n_max * sizeof(hex2_vm_inst_t), 4096U);
        const uint64_t moe_tbl_off = tbl_bytes ? align_up64(sram_off + fh->sram_bytes, 64U) : 0ULL;
        uint64_t fill[HEX2_MAX_ARENAS] = { align_up64(tbl_bytes ? (moe_tbl_off + tbl_bytes) : (sram_off + fh->sram_bytes), 4096U) };
        uint32_t arena = 0, n = 0;
        uint64_t ncp = 0;
        const uint8_t *file_tbl = file + fext->moe_table_off;
        for (uint32_t pc = 0; pc < fh->n_instructions; ++pc) {
            hex2_vm_inst_t in = fp[pc];
            if (in.op == HEX2_OP_MATMUL) {
                tile_copy_t c = { file + fh->tiles_off + in.w_off, in.tile_bytes, in.n / HEX2_TILE_ROWS, in.tile_bytes, 0, 0 };
                if (place_tiles(&c, fill, &arena) != 0) goto moe_fail;
                in.arena = c.arena;
                in.w_off = c.off;
                cp[ncp++] = c;
                im->tile_bytes += (uint64_t)c.rows * c.row_bytes;
                prog[n++] = in;
            } else if (in.op == HEX2_OP_ROUTER_TOPK) {
                tile_copy_t c = { file + fh->tiles_off + in.w_off, in.tile_bytes, in.n, in.tile_bytes, 0, 0 };
                if (place_tiles(&c, fill, &arena) != 0) goto moe_fail;
                in.arena = c.arena;
                in.w_off = c.off;
                if (moe_offload) in.flags |= HEX2_RTR_CPU_OFFLOAD;
                cp[ncp++] = c;
                im->tile_bytes += (uint64_t)c.rows * c.row_bytes;
                prog[n++] = in;
            } else if (in.op == HEX2_OP_EXPERT_FFN) {
                if (moe_offload) {
                    /* Regime 2: drop routed expert weights from DSP arenas and replace with CPU_EXPORT + CPU_ADD */
                    prog[n++] = (hex2_vm_inst_t){
                        .op = HEX2_OP_CPU_EXPORT,
                        .layer = in.layer,
                        .flags = (uint16_t)(HEX2_MM_SRC(in.flags) | HEX2_EXP_MOE_ROUTE),
                        .n = in.k,
                    };
                    prog[n++] = (hex2_vm_inst_t){
                        .op = HEX2_OP_CPU_ADD,
                        .layer = in.layer,
                        .flags = (uint16_t)(HEX2_MM_DST(in.flags) << 4),
                        .n = in.k,
                    };
                    im->n_split++;
                } else {
                    const uint32_t E = in.aux1;
                    const uint32_t gu_rows = in.n / HEX2_TILE_ROWS;
                    const uint32_t dn_rows = in.k / HEX2_TILE_ROWS;
                    const hex2_expert_loc_t *src_loc = (const hex2_expert_loc_t *)(file_tbl + in.w_off);
                    hex2_expert_loc_t *dst_loc = (hex2_expert_loc_t *)((uint8_t *)moe_tbl + in.w_off);
                    for (uint32_t e = 0; e < E; ++e) {
                        const uint64_t g_off = ((uint64_t)src_loc[e].gate_arena << 32) | src_loc[e].gate_off;
                        const uint64_t u_off = ((uint64_t)src_loc[e].up_arena   << 32) | src_loc[e].up_off;
                        const uint64_t d_off = ((uint64_t)src_loc[e].down_arena << 32) | src_loc[e].down_off;
                        tile_copy_t cg = { file + fh->tiles_off + g_off, in.tile_bytes, gu_rows, in.tile_bytes, 0, 0 };
                        tile_copy_t cu = { file + fh->tiles_off + u_off, in.tile_bytes, gu_rows, in.tile_bytes, 0, 0 };
                        tile_copy_t cd = { file + fh->tiles_off + d_off, in.aux0,       dn_rows, in.aux0,       0, 0 };
                        if (place_tiles(&cg, fill, &arena) != 0 ||
                            place_tiles(&cu, fill, &arena) != 0 ||
                            place_tiles(&cd, fill, &arena) != 0) goto moe_fail;
                        dst_loc[e].gate_arena = cg.arena; dst_loc[e].gate_off = (uint32_t)cg.off;
                        dst_loc[e].up_arena   = cu.arena; dst_loc[e].up_off   = (uint32_t)cu.off;
                        dst_loc[e].down_arena = cd.arena; dst_loc[e].down_off = (uint32_t)cd.off;
                        cp[ncp++] = cg;
                        cp[ncp++] = cu;
                        cp[ncp++] = cd;
                    }
                    im->tile_bytes += (uint64_t)fext->n_experts_used *
                        (2ULL * gu_rows * in.tile_bytes + (uint64_t)dn_rows * in.aux0);
                    prog[n++] = in;
                }
            } else {
                prog[n++] = in;
            }
        }
        im->n = arena + 1U;
        for (uint32_t a = 0; a < im->n; ++a) {
            im->bytes[a] = align_up64(fill[a], 65536U);
            im->mapped_bytes += im->bytes[a];
        }
        if (check_budget(fh, ctx_len, kv_fmt, im->mapped_bytes)) goto moe_fail;
        for (uint32_t a = 0; a < im->n; ++a) {
            im->base[a] = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)im->bytes[a]);
            if (!im->base[a]) {
                fprintf(stderr, "rpcmem_alloc(%llu) failed for arena %u\n", (unsigned long long)im->bytes[a], a);
                goto moe_fail;
            }
        }
        hex2_header_t h = *fh;
        h.max_seq = ctx_len;
        h.runtime_flags = (h.runtime_flags & ~3U) | (kv_fmt & 3U);
        h.manifest_off = manifest_off;
        h.manifest_bytes = (uint64_t)n * sizeof(hex2_vm_inst_t);
        h.n_instructions = n;
        h.pf_n_instructions = 0;
        h.sram_off = sram_off;
        h.tiles_off = 0;
        h.tiles_bytes = im->tile_bytes;
        h.vocab_off = 0;
        h.vocab_bytes = 0;
        hex2_ext_hdr_t ext_out = *fext;
        ext_out.moe_table_off = (uint32_t)moe_tbl_off;
        uint8_t *a0 = (uint8_t *)im->base[0];
        memset(a0, 0, (size_t)fill[0]);
        memcpy(a0, &h, sizeof(h));
        memcpy(a0 + h.ext_off, &ext_out, sizeof(ext_out));
        memcpy(a0 + manifest_off, prog, (size_t)n * sizeof(hex2_vm_inst_t));
        memcpy(a0 + sram_off, file + fh->sram_off, (size_t)fh->sram_bytes);
        if (tbl_bytes) memcpy(a0 + moe_tbl_off, moe_tbl, (size_t)tbl_bytes);
        for (uint64_t i = 0; i < ncp; ++i) {
            uint8_t *dst = (uint8_t *)im->base[cp[i].arena] + cp[i].off;
            memcpy(dst, cp[i].src, (size_t)cp[i].rows * cp[i].row_bytes);
        }
        free(prog); free(cp); free(moe_tbl);
        return 0;
    moe_fail:
        for (uint32_t a = 0; a < HEX2_MAX_ARENAS; ++a) if (im->base[a]) { rpcmem_free(im->base[a]); im->base[a] = NULL; }
        free(prog); free(cp); free(moe_tbl);
        return -1;
    }

    for (uint32_t l = 0; l < nl; ++l) im->n_split += f_dsp[l] < ffn;
    if (!im->n_split) pf_full = 0;
    im->pf_full = (uint32_t)pf_full;
    const uint32_t n_max = fh->n_instructions + 2U * im->n_split, np_max = pf_full ? fh->n_instructions + im->n_split : 0U;
    hex2_vm_inst_t *prog = (hex2_vm_inst_t *)calloc(n_max, sizeof(hex2_vm_inst_t));
    hex2_vm_inst_t *pprog = (hex2_vm_inst_t *)calloc(np_max + 1U, sizeof(hex2_vm_inst_t));
    tile_copy_t *cp = (tile_copy_t *)calloc(2U * fh->n_instructions, sizeof(tile_copy_t));
    const uint64_t manifest_off = 4096U;
    const uint64_t sram_off = align_up64(manifest_off + (uint64_t)(n_max + np_max) * sizeof(hex2_vm_inst_t), 4096U);
    uint64_t fill[HEX2_MAX_ARENAS] = { align_up64(sram_off + fh->sram_bytes, 4096U) };
    uint32_t arena = 0, n = 0, np = 0, ncp = 0, layer = 0xFFFFFFFFU, norms = 0, sec = 0, ffn_mm = 0, split_done = 0;
    for (uint32_t pc = 0; pc < fh->n_instructions; ++pc) {
        hex2_vm_inst_t in = fp[pc];
        if (in.layer != layer) {
            if (layer < nl && f_dsp[layer] < ffn && sec != 3) goto bad;
            layer = in.layer; norms = 0; sec = 0; ffn_mm = 0;
        }
        const int split = in.layer < nl && f_dsp[in.layer] < ffn;
        const uint32_t fd = split ? f_dsp[in.layer] : ffn;
        if (in.op == HEX2_OP_RMSNORM) {
            prog[n++] = in;
            if (pf_full) pprog[np++] = in;
            if (++norms == 2 && split) {
                sec = 1;
                prog[n++] = (hex2_vm_inst_t){ .op = HEX2_OP_CPU_EXPORT, .layer = in.layer, .flags = HEX2_SLOT_XNORM, .n = dim };
            }
            continue;
        }
        if (in.op == HEX2_OP_SWIGLU) {
            if (pf_full) pprog[np++] = in;
            if (split) {
                if (sec != 1 || ffn_mm != 2 || in.n != ffn) goto bad;
                in.n = fd;
                sec = 2;
            }
            prog[n++] = in;
            continue;
        }
        if (in.op != HEX2_OP_MATMUL) {
            prog[n++] = in;
            if (pf_full) pprog[np++] = in;
            continue;
        }
        tile_copy_t c = { file + fh->tiles_off + in.w_off, in.tile_bytes, in.n / HEX2_TILE_ROWS, in.tile_bytes, 0, 0 };
        hex2_vm_inst_t pin = in;      /* prefill program version */
        int add_after = 0;
        tile_copy_t suffix = { 0 };
        hex2_vm_inst_t pin_b = { 0 };
        if (split && sec == 1) {
            if (in.n != ffn || in.k != dim) goto bad;
            in.n = fd;
            if (!pf_full) c.rows = fd / HEX2_TILE_ROWS;
            else im->pf_extra += (uint64_t)(ffn - fd) / HEX2_TILE_ROWS * c.row_bytes;
            ffn_mm++;
        } else if (split && sec == 2) {
            if (in.k != ffn || in.n != dim) goto bad;
            const uint32_t sbk = (in.fmt == HEX2_W4G32_Q4_K || in.fmt == HEX2_W6G16_Q6_K) ? 256U : 64U;
            const uint32_t sbb = in.tile_bytes / (ffn / sbk);
            if (fd % sbk) goto bad;
            in.k = fd;
            in.tile_bytes = fd / sbk * sbb;
            c.row_bytes = in.tile_bytes;
            if (pf_full) {
                /* the CPU's K-columns [fd, ffn) of every row tile */
                suffix = (tile_copy_t){ c.src + in.tile_bytes, c.src_stride, c.rows, (ffn - fd) / sbk * sbb, 0, 0 };
                pin_b = in;
                pin_b.k = ffn - fd;
                pin_b.tile_bytes = suffix.row_bytes;
                pin_b.aux1 = fd;
                pin_b.flags |= HEX2_MM_ADD_TO_DST;
                im->pf_extra += (uint64_t)suffix.rows * suffix.row_bytes;
            }
            sec = 3;
            add_after = 1;
            split_done++;
        }
        if (place_tiles(&c, fill, &arena) != 0) goto bad;
        in.arena = c.arena;
        in.w_off = c.off;
        cp[ncp++] = c;
        im->tile_bytes += (uint64_t)(in.n / HEX2_TILE_ROWS) * in.tile_bytes;
        prog[n++] = in;
        if (pf_full) {
            pin = in;
            if (split && sec == 1) pin.n = ffn;
            pin.aux1 = 0;
            pprog[np++] = pin;
            if (suffix.rows) {
                if (place_tiles(&suffix, fill, &arena) != 0) goto bad;
                pin_b.arena = suffix.arena;
                pin_b.w_off = suffix.off;
                cp[ncp++] = suffix;
                pprog[np++] = pin_b;
            }
        }
        if (add_after)
            prog[n++] = (hex2_vm_inst_t){ .op = HEX2_OP_CPU_ADD, .layer = in.layer, .flags = HEX2_SLOT_X << 4, .n = dim };
    }
    if (split_done != im->n_split || n > n_max || np > np_max) goto bad;

    im->n = arena + 1U;
    for (uint32_t a = 0; a < im->n; ++a) {
        im->bytes[a] = align_up64(fill[a], 65536U);
        im->mapped_bytes += im->bytes[a];
    }
    if (check_budget(fh, ctx_len, kv_fmt, im->mapped_bytes)) goto fail;
    for (uint32_t a = 0; a < im->n; ++a) {
        im->base[a] = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)im->bytes[a]);
        if (!im->base[a]) { fprintf(stderr, "rpcmem_alloc(%llu) failed for arena %u\n", (unsigned long long)im->bytes[a], a); goto fail; }
    }
    hex2_header_t h = *fh;
    h.max_seq = ctx_len;
    h.runtime_flags = (h.runtime_flags & ~3U) | (kv_fmt & 3U);
    h.manifest_off = manifest_off;
    h.manifest_bytes = (uint64_t)(n + np) * sizeof(hex2_vm_inst_t);
    h.n_instructions = n;
    h.pf_n_instructions = np;
    h.sram_off = sram_off;
    h.tiles_off = 0;
    h.tiles_bytes = im->tile_bytes;
    h.vocab_off = 0;
    h.vocab_bytes = 0;
    uint8_t *a0 = (uint8_t *)im->base[0];
    memset(a0, 0, (size_t)(sram_off + fh->sram_bytes));
    memcpy(a0, &h, sizeof(h));
    memcpy(a0 + manifest_off, prog, (size_t)n * sizeof(hex2_vm_inst_t));
    memcpy(a0 + manifest_off + (size_t)n * sizeof(hex2_vm_inst_t), pprog, (size_t)np * sizeof(hex2_vm_inst_t));
    memcpy(a0 + sram_off, file + fh->sram_off, (size_t)fh->sram_bytes);
    for (uint32_t i = 0; i < ncp; ++i) {
        uint8_t *dst = (uint8_t *)im->base[cp[i].arena] + cp[i].off;
        if (cp[i].row_bytes == cp[i].src_stride) {
            memcpy(dst, cp[i].src, (size_t)cp[i].rows * cp[i].row_bytes);
        } else {
            for (uint32_t r = 0; r < cp[i].rows; ++r)
                memcpy(dst + (size_t)r * cp[i].row_bytes, cp[i].src + (size_t)r * cp[i].src_stride, cp[i].row_bytes);
        }
    }
    free(prog);
    free(pprog);
    free(cp);
    return 0;
bad:
    fprintf(stderr, "build_image: unexpected program structure or split (layer %u)\n", layer);
fail:
    for (uint32_t a = 0; a < HEX2_MAX_ARENAS; ++a) if (im->base[a]) rpcmem_free(im->base[a]);
    free(prog);
    free(pprog);
    free(cp);
    return -1;
}

/* ------------------------------------------------------------------ CPU share (original GGUF blocks) */

typedef struct {
    uint8_t *mem;
    size_t bytes;
    uint8_t *gguf_map;     /* Regime 2 MoE: zero-copy mmap of GGUF file */
    size_t gguf_size;
    const void ***exp_ptrs; /* optional 2D per-expert pointer arrays to free */
    uint32_t n_exp_ptrs;
    hex2_cs_layer_t *layers;
    uint32_t n;
} cpu_share_t;

static const hex2_gguf_tensor_t *gguf_tensor(const hex2_gguf_t *g, uint32_t l, const char *what) {
    char name[96];
    snprintf(name, sizeof(name), "blk.%u.%s.weight", l, what);
    return hex2_gguf_find(g, name);
}

/* Regime 2 MoE: mmap GGUF directly and point each offloaded MoE layer at its expert weights (zero copy). */
static int build_moe_cpu_share(const char *gguf_path, const hex2_gguf_t *g,
                               const uint8_t *file, cpu_share_t *cs) {
    const hex2_header_t *fh = (const hex2_header_t *)file;
    const hex2_vm_inst_t *fp = (const hex2_vm_inst_t *)(file + fh->manifest_off);
    const hex2_ext_hdr_t *fext = (const hex2_ext_hdr_t *)(file + fh->ext_off);
    memset(cs, 0, sizeof(*cs));
    cs->layers = (hex2_cs_layer_t *)calloc(fext->n_moe_layers, sizeof(hex2_cs_layer_t));
    if (!cs->layers) return -1;

    const int fd = open(gguf_path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb) != 0) {
        if (fd >= 0) close(fd);
        perror("open gguf");
        return -1;
    }
    const size_t fsz = (size_t)sb.st_size;
    uint8_t *map = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { perror("mmap gguf"); return -1; }
    cs->gguf_map = map;
    cs->gguf_size = fsz;
    const uint8_t *data = map + g->data_offset;
    const uint64_t data_bytes = g->file_size - g->data_offset;

    for (uint32_t pc = 0; pc < fh->n_instructions; ++pc) {
        const hex2_vm_inst_t *in = &fp[pc];
        if (in->op != HEX2_OP_EXPERT_FFN) continue;
        const uint32_t l = in->layer, ffn_e = in->n, dim = in->k, E = in->aux1;
        hex2_cs_layer_t *L = &cs->layers[cs->n++];
        L->R = ffn_e;
        L->n_experts = E;
        L->act = HEX2_EFFN_ACT(in->flags);

        const hex2_gguf_tensor_t *tg = gguf_tensor(g, l, "ffn_gate_exps");
        const hex2_gguf_tensor_t *tu = gguf_tensor(g, l, "ffn_up_exps");
        const hex2_gguf_tensor_t *td = gguf_tensor(g, l, "ffn_down_exps");
        if (tg && tu && td) {
            if (tg->ne[0] != dim || tg->ne[1] != ffn_e || tg->ne[2] != E ||
                tu->ne[0] != dim || tu->ne[1] != ffn_e || tu->ne[2] != E ||
                td->ne[0] != ffn_e || td->ne[1] != dim || td->ne[2] != E) {
                fprintf(stderr, "GGUF MoE 3D expert tensors of layer %u do not match .hex2\n", l);
                return -1;
            }
            const size_t grb = hex2_q_row_size(tg->type, dim);
            const size_t urb = hex2_q_row_size(tu->type, dim);
            const size_t drb = hex2_q_row_size(td->type, ffn_e);
            if (hex2_q_act_type(tg->type) < 0 || hex2_q_act_type(tu->type) < 0 || hex2_q_act_type(td->type) < 0 ||
                !grb || !urb || !drb ||
                tg->offset + (uint64_t)E * ffn_e * grb > data_bytes ||
                tu->offset + (uint64_t)E * ffn_e * urb > data_bytes ||
                td->offset + (uint64_t)E * dim * drb > data_bytes) {
                fprintf(stderr, "GGUF MoE layer %u: unsupported tensor type or truncated file\n", l);
                return -1;
            }
            L->type_gate = tg->type; L->gate = data + tg->offset;
            L->type_up   = tu->type; L->up   = data + tu->offset;
            L->type_down = td->type; L->down = data + td->offset;
            continue;
        }

        /* Fallback: 2D per-expert tensors blk.L.ffn_{gate,up,down}.e.weight */
        const void **gp = (const void **)calloc(E, sizeof(void *));
        const void **up = (const void **)calloc(E, sizeof(void *));
        const void **dp = (const void **)calloc(E, sizeof(void *));
        const void ***tmp = (const void ***)realloc(cs->exp_ptrs, (size_t)(cs->n_exp_ptrs + 3U) * sizeof(void **));
        if (!gp || !up || !dp || !tmp) { free(gp); free(up); free(dp); return -1; }
        cs->exp_ptrs = tmp;
        cs->exp_ptrs[cs->n_exp_ptrs++] = gp;
        cs->exp_ptrs[cs->n_exp_ptrs++] = up;
        cs->exp_ptrs[cs->n_exp_ptrs++] = dp;
        for (uint32_t e = 0; e < E; ++e) {
            char ng[96], nu[96], nd[96];
            snprintf(ng, sizeof(ng), "blk.%u.ffn_gate.%u.weight", l, e);
            snprintf(nu, sizeof(nu), "blk.%u.ffn_up.%u.weight", l, e);
            snprintf(nd, sizeof(nd), "blk.%u.ffn_down.%u.weight", l, e);
            const hex2_gguf_tensor_t *eg = hex2_gguf_find(g, ng);
            const hex2_gguf_tensor_t *eu = hex2_gguf_find(g, nu);
            const hex2_gguf_tensor_t *ed = hex2_gguf_find(g, nd);
            if (!eg || !eu || !ed || eg->ne[0] != dim || eg->ne[1] != ffn_e ||
                eu->ne[0] != dim || eu->ne[1] != ffn_e || ed->ne[0] != ffn_e || ed->ne[1] != dim) {
                fprintf(stderr, "GGUF MoE layer %u expert %u missing or shape mismatch\n", l, e);
                return -1;
            }
            if (e == 0) {
                L->type_gate = eg->type; L->type_up = eu->type; L->type_down = ed->type;
            } else if (eg->type != L->type_gate || eu->type != L->type_up || ed->type != L->type_down) {
                fprintf(stderr, "GGUF MoE layer %u expert %u quant type mismatch\n", l, e);
                return -1;
            }
            const size_t grb = hex2_q_row_size(eg->type, dim);
            const size_t urb = hex2_q_row_size(eu->type, dim);
            const size_t drb = hex2_q_row_size(ed->type, ffn_e);
            if (hex2_q_act_type(eg->type) < 0 || hex2_q_act_type(eu->type) < 0 || hex2_q_act_type(ed->type) < 0 ||
                !grb || !urb || !drb ||
                eg->offset + (uint64_t)ffn_e * grb > data_bytes ||
                eu->offset + (uint64_t)ffn_e * urb > data_bytes ||
                ed->offset + (uint64_t)dim * drb > data_bytes) {
                fprintf(stderr, "GGUF MoE layer %u expert %u unsupported type or truncated\n", l, e);
                return -1;
            }
            gp[e] = data + eg->offset;
            up[e] = data + eu->offset;
            dp[e] = data + ed->offset;
        }
        L->gate_exps = gp;
        L->up_exps = up;
        L->down_exps = dp;
    }
    return 0;
}

/* Copy every split layer's CPU neurons out of the GGUF: gate/up rows [f_dsp, ffn) and the K-columns
 * [f_dsp, ffn) of each ffn_down row, into one huge-page backed buffer. */
static int build_cpu_share(const char *gguf_path, const hex2_gguf_t *g,
                           const hex2_header_t *fh, const uint32_t *f_dsp, cpu_share_t *cs) {
    const uint32_t ffn = fh->ffn_dim, dim = fh->dim;
    memset(cs, 0, sizeof(*cs));
    cs->layers = (hex2_cs_layer_t *)calloc(fh->n_layers, sizeof(hex2_cs_layer_t));
    size_t total = 0;
    for (uint32_t l = 0; l < fh->n_layers; ++l) {
        if (f_dsp[l] >= ffn) continue;
        const hex2_gguf_tensor_t *tg = gguf_tensor(g, l, "ffn_gate"), *tu = gguf_tensor(g, l, "ffn_up"),
                                 *td = gguf_tensor(g, l, "ffn_down");
        if (!tg || !tu || !td || tg->ne[0] != dim || tg->ne[1] != ffn || tu->ne[0] != dim || tu->ne[1] != ffn ||
            td->ne[0] != ffn || td->ne[1] != dim) {
            fprintf(stderr, "GGUF ffn tensors of layer %u do not match the .hex2 model\n", l);
            return -1;
        }
        const uint32_t R = ffn - f_dsp[l];
        const hex2_gguf_tensor_t *t3[3] = { tg, tu, td };
        for (int i = 0; i < 3; ++i) {
            const int64_t k = t3[i]->ne[0], rows = t3[i]->ne[1];
            const size_t rb = hex2_q_row_size(t3[i]->type, k);
            if (hex2_q_act_type(t3[i]->type) < 0 || !rb || !hex2_q_row_size(t3[i]->type, i == 2 ? (int64_t)R : k) ||
                t3[i]->offset + (uint64_t)rows * rb > g->file_size - g->data_offset) {
                fprintf(stderr, "GGUF tensor %s: type %s (%d) is not supported by the CPU co-stream (Q4_0, Q4_1, Q8_0, Q4_K, Q6_K)"
                                " or does not fit the file\n", t3[i]->name, hex2_q_type_name(t3[i]->type), t3[i]->type);
                return -1;
            }
        }
        total += (size_t)R * (hex2_q_row_size(tg->type, dim) + hex2_q_row_size(tu->type, dim)) +
                 (size_t)dim * hex2_q_row_size(td->type, R);
        total = (total + 63U) & ~(size_t)63U;
    }
    const size_t huge = 2U * 1024U * 1024U;
    cs->bytes = (total + huge - 1U) & ~(huge - 1U);
    cs->mem = (uint8_t *)aligned_alloc(huge, cs->bytes);
    if (!cs->mem) return -1;
    (void)madvise(cs->mem, cs->bytes, MADV_HUGEPAGE);

    const int fd = open(gguf_path, O_RDONLY);
    struct stat sb;
    if (fd < 0 || fstat(fd, &sb) != 0) { perror("open gguf"); return -1; }
    const uint8_t *map = (const uint8_t *)mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { perror("mmap gguf"); return -1; }
    const uint8_t *data = map + g->data_offset;
    size_t off = 0;
    for (uint32_t l = 0; l < fh->n_layers; ++l) {
        if (f_dsp[l] >= ffn) continue;
        const hex2_gguf_tensor_t *t[3] = { gguf_tensor(g, l, "ffn_gate"), gguf_tensor(g, l, "ffn_up"), gguf_tensor(g, l, "ffn_down") };
        const uint32_t R = ffn - f_dsp[l];
        hex2_cs_layer_t *L = &cs->layers[cs->n++];
        L->R = R;
        L->type_gate = t[0]->type;
        L->type_up = t[1]->type;
        L->type_down = t[2]->type;
        for (int i = 0; i < 2; ++i) {
            const size_t rb = hex2_q_row_size(t[i]->type, dim);
            const uint8_t *src = data + t[i]->offset + (size_t)f_dsp[l] * rb;
            memcpy(cs->mem + off, src, (size_t)R * rb);
            if (i == 0) L->gate = cs->mem + off; else L->up = cs->mem + off;
            off += (size_t)R * rb;
        }
        const size_t full = hex2_q_row_size(t[2]->type, ffn), skip = hex2_q_row_size(t[2]->type, f_dsp[l]),
                     rc = hex2_q_row_size(t[2]->type, R);
        const uint8_t *src = data + t[2]->offset;
        L->down = cs->mem + off;
        for (uint32_t d = 0; d < dim; ++d) memcpy(cs->mem + off + (size_t)d * rc, src + (size_t)d * full + skip, rc);
        off += (size_t)dim * rc;
        off = (off + 63U) & ~(size_t)63U;
    }
    munmap((void *)map, (size_t)sb.st_size);
    return 0;
}

static int *read_ids(const char *path, int *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    int cap = 4096, n = 0;
    int *ids = (int *)malloc((size_t)cap * sizeof(int));
    int c, have = 0;
    long v = 0;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); have = 1; continue; }
        if (have) {
            if (n == cap) { cap *= 2; ids = (int *)realloc(ids, (size_t)cap * sizeof(int)); }
            ids[n++] = (int)v;
        }
        v = 0; have = 0;
    }
    if (have) {
        if (n == cap) ids = (int *)realloc(ids, (size_t)(cap + 1) * sizeof(int));
        ids[n++] = (int)v;
    }
    fclose(f);
    *n_out = n;
    return ids;
}

static void print_phases(const hex2_step_desc_t *st, const char *label) {
    const double ms = 1e3 / QTIMER_HZ;
    if (st->flags & HEX2_STEP_PREFILL) {
        const double mat_ms = st->t_mat * ms;
        printf("  %s HMX prefill step (M=%u, %.2f ms): norm=%.3f pack=%.3f mat=%.3f [first-chunk wait=%.3f, dma wait=%.3f, "
               "dequant wait=%.3f, hmx=%.3f, out=%.3f] attn=%.3f swiglu=%.3f sync[wait=%.3f jobs=%.3f] | %u chunks, %.1f MiB -> %.1f GB/s over the matmul phase\n",
               label, st->m, st->t_total * ms, st->t_norm * ms, st->t_quant * ms, mat_ms, st->t_first * ms, st->t_mat_wait * ms,
               st->t_mat_hvx * ms, st->t_hmx * ms, st->t_pf_out * ms, st->t_attn * ms, st->t_swiglu * ms,
               st->t_sync_wait * ms, st->t_sync_job * ms, st->n_chunks, st->weight_bytes / 1048576.0,
               mat_ms > 0.0 ? st->weight_bytes / (mat_ms * 1e-3) / 1e9 : 0.0);
        return;
    }
    const double mat_ms = st->t_mat * ms;
    printf("  %s DSP phases (ms): norm=%.3f quant=%.3f mat=%.3f [first-chunk wait=%.3f, dma wait=%.3f, hvx=%.3f] "
           "attn=%.3f swiglu=%.3f sync[wait=%.3f jobs=%.3f] | DMA idle during HVX jobs %.3f | %u chunks, %.1f MiB -> %.1f GB/s effective over the matmul phase\n",
           label, st->t_norm * ms, st->t_quant * ms, mat_ms, st->t_first * ms, st->t_mat_wait * ms, st->t_mat_hvx * ms,
           st->t_attn * ms, st->t_swiglu * ms, st->t_sync_wait * ms, st->t_sync_job * ms, st->t_dma_idle * ms,
           st->n_chunks, st->weight_bytes / 1048576.0,
           mat_ms > 0.0 ? st->weight_bytes / (mat_ms * 1e-3) / 1e9 : 0.0);
}

/* llama-perplexity protocol: chunk i = ids[i*ctx, (i+1)*ctx), first token -> BOS,
 * logits at positions ctx/2 .. ctx-2 scored against the next token.
 * prefill: the unscored first half of each chunk runs as chunked prefill steps (HMX path). */
static int run_ppl(dsp_t *d, lm_head_t *lm, const char *path, int ctx, int max_chunks, int prefill) {
    int n_ids = 0;
    int *ids = read_ids(path, &n_ids);
    if (!ids || n_ids < 2 * ctx) { fprintf(stderr, "PPL: need >= %d ids in %s (got %d)\n", 2 * ctx, path, n_ids); return 1; }
    if ((uint32_t)ctx > d->hdr->max_seq) { fprintf(stderr, "PPL: ctx %d > max_seq %u\n", ctx, d->hdr->max_seq); return 1; }
    int n_chunk = n_ids / ctx;
    if (max_chunks > 0 && max_chunks < n_chunk) n_chunk = max_chunks;
    /* llama-perplexity puts BOS at each chunk start only when the vocab adds BOS, i.e. the ids start with it */
    const int add_bos = d->hdr->bos_id >= 0 && ids[0] == d->hdr->bos_id;
    const int first = ctx / 2;
    const float *out_h = out_hidden(d);

    printf("\nPPL: %d ids, %d chunks x %d ctx, scoring %d tokens/chunk, BOS %s, LM mode %d, first half: %s\n",
           n_ids, n_chunk, ctx, ctx - 1 - first, add_bos ? "yes" : "no", lm->mode,
           prefill ? "chunked prefill steps" : "M=1 steps");
    double nll = 0.0, nll2 = 0.0, dsp_ms = 0.0, pf_ms = 0.0;
    long cnt = 0, top1_hit = 0, lm_agree = 0, steps = 0, pf_steps = 0;
    int *head = (int *)malloc((size_t)first * sizeof(int));
    const double t0 = now_s();
    for (int ci = 0; ci < n_chunk; ++ci) {
        const int *chunk = ids + (size_t)ci * ctx;
        int j0 = 0;
        if (prefill && first > 0) {
            memcpy(head, chunk, (size_t)first * sizeof(int));
            if (add_bos) head[0] = d->hdr->bos_id;
            uint32_t last_m = 0, ns = 0;
            const double tp = now_s();
            if (dsp_prefill(d, head, (uint32_t)first, 0U, &last_m, &ns) != 0) {
                fprintf(stderr, "PPL: prefill failed at chunk %d\n", ci);
                free(head);
                free(ids);
                return 1;
            }
            pf_ms += (now_s() - tp) * 1e3;
            pf_steps += ns;
            j0 = first;
        }
        for (int j = j0; j < ctx - 1; ++j) {
            uint64 qt = 0;
            const int tok = (j == 0 && add_bos) ? d->hdr->bos_id : chunk[j];
            if (dsp_step(d, &tok, 1U, (uint32_t)j, 0U, 0U, &qt) != 0) {
                fprintf(stderr, "PPL: run_step failed at chunk %d pos %d\n", ci, j);
                free(head);
                free(ids);
                return 1;
            }
            dsp_ms += (double)qt * 1e3 / QTIMER_HZ;
            steps++;
            if (j < first) continue;
            lm_prepare(lm, out_h);
            int top = 0;
            const double l = lm_nll(lm, chunk[j + 1], &top);
            nll += l;
            nll2 += l * l;
            cnt++;
            if (top == chunk[j + 1]) top1_hit++;
            if (lm->mode != 0 && lm_argmax(lm, lm->mode, NULL) == top) lm_agree++;
        }
        printf("[%d]%.4f ", ci + 1, exp(nll / (double)cnt));
        fflush(stdout);
        (void)hex2_thermal_surf_check(&d->thermal, NULL, NULL);
    }
    free(head);
    const double mean = nll / (double)cnt;
    const double var = nll2 / (double)cnt - mean * mean;
    const double ppl = exp(mean);
    printf("\nFinal estimate: PPL = %.4f +/- %.5f  (%ld tokens)\n", ppl, ppl * sqrt(var / (double)(cnt - 1)), cnt);
    printf("  Top-1 next-token accuracy (INT8 head): %.2f%%\n", 100.0 * (double)top1_hit / (double)cnt);
    if (lm->mode != 0)
        printf("  Fast LM-head argmax == exact INT8 argmax: %ld / %ld\n", lm_agree, cnt);
    printf("  %s step: %.2f ms/step over %ld steps (%.1f s wall)\n", d->vk ? "GPU" : "DSP", dsp_ms / (double)steps, steps, now_s() - t0);
    if (pf_steps)
        printf("  Prefill: %ld steps, %.1f ms per %d-token half chunk (%.0f tok/s)\n", pf_steps, pf_ms / n_chunk, first,
               (double)first * n_chunk / (pf_ms * 1e-3));
    if (!d->vk) print_phases(step_desc(d), "last step");
    free(ids);
    return 0;
}

/* llama-bench style pp: process ids[0..n) from position 0 as one prompt (chunked prefill steps) plus the
 * LM head for its last token, HEX2_BENCH_REPS times (default 5) after one warm-up run. */
static int run_bench_pp(dsp_t *d, lm_head_t *lm, const int *ids, int n) {
    const char *r_env = getenv("HEX2_BENCH_REPS");
    const int reps = r_env ? atoi(r_env) : 5;
    const uint32_t dim = d->hdr->dim;
    printf("\nBench pp%d: %d reps (+1 warm-up), steps of M<=%u (%s)\n", n, reps, d->pf_cap ? d->pf_cap : d->m_cap,
           d->vk ? "GPU Vulkan dp4acc" : d->pf_cap ? "HMX prefill" : "GEMV");
    double sum = 0.0, sum2 = 0.0;
    hex2_step_desc_t last;
    memset(&last, 0, sizeof(last));
    for (int r = -1; r < reps; ++r) {
        (void)hex2_thermal_surf_check(&d->thermal, NULL, NULL);
        uint32_t last_m = 0, ns = 0;
        const double t0 = now_s();
        if (dsp_prefill(d, ids, (uint32_t)n, 0U, &last_m, &ns) != 0) { fprintf(stderr, "bench: prefill failed\n"); return 1; }
        if (!d->vk) last = *step_desc(d);
        lm_prepare(lm, out_hidden(d) + (size_t)(last_m - 1U) * dim);
        const int tok = lm_argmax(lm, lm->mode, NULL);
        const double dt = now_s() - t0;
        if (r < 0) { printf("  warm-up: %.1f ms\n", dt * 1e3); continue; }
        const double tps = n / dt;
        sum += tps;
        sum2 += tps * tps;
        printf("  rep %d: %.1f ms -> %.1f tok/s (%u steps, next token %d)\n", r + 1, dt * 1e3, tps, ns, tok);
    }
    const double mean = sum / reps, sd = reps > 1 ? sqrt((sum2 - sum * sum / reps) / (reps - 1)) : 0.0;
    printf("pp%d: %.1f +/- %.1f tok/s\n", n, mean, sd);
    (void)hex2_thermal_poll(&d->thermal);
    printf("  temps after: CPU %d C, NPU %d C, GPU %d C\n", d->thermal.cpu_c, d->thermal.npu_c, d->thermal.gpu_c);
    if (!d->vk) print_phases(&last, "last");
    return 0;
}

/* Hidden states of ids[0..n) from HMX prefill steps (M = prefill cap) vs n sequential M=1 (GEMV) steps */
static int run_pf_check(dsp_t *d, lm_head_t *lm, const int *ids, int n) {
    if (!d->pf_cap) { fprintf(stderr, "check: no HMX prefill\n"); return 1; }
    const uint32_t dim = d->hdr->dim;
    float *a = (float *)malloc((size_t)n * dim * 4U), *b = (float *)malloc((size_t)n * dim * 4U);
    if (!a || !b) {
        fprintf(stderr, "check: allocation failed\n");
        free(a);
        free(b);
        return 1;
    }
    d->pf_min = 2U;
    for (int p0 = 0; p0 < n; p0 += (int)d->pf_cap) {
        const uint32_t m = (uint32_t)(n - p0) < d->pf_cap ? (uint32_t)(n - p0) : d->pf_cap;
        if (dsp_step(d, ids + p0, m, (uint32_t)p0, 0U, 0U, NULL) != 0) {
            fprintf(stderr, "check: prefill step failed\n");
            free(a);
            free(b);
            return 1;
        }
        memcpy(a + (size_t)p0 * dim, out_hidden(d), (size_t)m * dim * 4U);
    }
    for (int r = 0; r < n; ++r) {
        if (dsp_step(d, ids + r, 1U, (uint32_t)r, 0U, 0U, NULL) != 0) {
            fprintf(stderr, "check: M=1 step failed\n");
            free(a);
            free(b);
            return 1;
        }
        memcpy(b + (size_t)r * dim, out_hidden(d), dim * 4U);
    }
    double worst = 0.0, sum_rel = 0.0, worst_cos = 1.0;
    int worst_row = 0, agree = 0;
    int min_cos_row = 0, first_diff = -1, first_hmx = -1, first_gemv = -1;
    double initial_cos = 0.0;
    for (int r = 0; r < n; ++r) {
        const float *x = a + (size_t)r * dim, *y = b + (size_t)r * dim;
        double dmax = 0.0, ymax = 0.0, xy = 0.0, xx = 0.0, yy = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            const double df = fabs((double)x[i] - y[i]);
            if (df > dmax) dmax = df;
            if (fabs(y[i]) > ymax) ymax = fabs(y[i]);
            xy += (double)x[i] * y[i];
            xx += (double)x[i] * x[i];
            yy += (double)y[i] * y[i];
        }
        const double rel = dmax / ymax, cs = xy / sqrt(xx * yy);
        if (!isfinite(cs) || !isfinite(rel)) {
            fprintf(stderr, "check: invalid hidden state at token %d\n", r);
            free(a);
            free(b);
            return 1;
        }
        sum_rel += rel;
        if (rel > worst) { worst = rel; worst_row = r; }
        if (r == 0) initial_cos = cs;
        if (cs < worst_cos) { worst_cos = cs; min_cos_row = r; }
        lm_prepare(lm, x);
        const int ta = lm_argmax(lm, 0, NULL);
        lm_prepare(lm, y);
        const int tb = lm_argmax(lm, 0, NULL);
        if (tb == ta) agree++;
        else if (first_diff < 0) {
            first_diff = r;
            first_hmx = ta;
            first_gemv = tb;
        }
    }
    printf("\nPrefill check (%d tokens: HMX steps of M<=%u vs %d M=1 GEMV steps, final-norm hidden states):\n"
           "  max |a-b| / max |b| per row: worst %.3e (row %d), mean %.3e | worst cosine %.7f | INT8-head argmax agree %d/%d\n",
           n, d->pf_cap, n, worst, worst_row, sum_rel / n, worst_cos, agree, n);
    const char *detail = getenv("HEX2_PF_DETAIL");
    if (detail && !strcmp(detail, "1")) {
        printf("  row 0 cosine %.7f | worst cosine row %d | ", initial_cos, min_cos_row);
        if (first_diff < 0) printf("no INT8-head disagreement\n");
        else printf("first INT8-head disagreement at row %d (HMX %d, GEMV %d)\n",
                    first_diff, first_hmx, first_gemv);
    }
    free(a);
    free(b);
    return 0;
}

static int write_file(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const size_t w = fwrite(p, 1, n, f);
    fclose(f);
    return w == n ? 0 : -1;
}

/* Defaults: CPU share of the FFN neurons (HEX2_CPU_FRAC) and co-streaming threads (HEX2_CPU_THREADS).
 * Measured best (tg64, 12 threads on cpus 0,6-11,1-5): Llama-3.2-1B 0.20 (0.15: -2%, 0.25: -4%),
 * Qwen2.5-1.5B 0.20 (0.15: -1%, 0.25: -3%), Qwen3-8B 0.20 (0.25, 0.30: -4%). With the NPU streaming, the
 * CPU gets ~35-45 GB/s of the bus whatever the thread count; 12 threads over two clusters beat 6 and 8
 * (one cluster only) and 14-18 (stragglers at the mid-layer barrier). */
#define HEX2_CPU_FRAC_DEFAULT    0.2
#define HEX2_CPU_THREADS_DEFAULT 12
/* GEMM workers of co-streamed multi-token steps (the main thread on its own core is thread 0) */
#define HEX2_CPU_GEMM_CORES_DEFAULT "1-5,7"
/* Steps with at least this many tokens use the HMX prefill path (HEX2_PF_MIN_M) */
#define HEX2_PF_MIN_M_DEFAULT    4

typedef struct {
    dsp_t dsp;
    image_t im;
    cpu_share_t share;
    uint8_t *work;
    uint64_t work_bytes;
    void *kv[HEX2_MAX_ARENAS];
    uint32_t weights_mapped, kv_mapped;
    int opened, inited, work_mapped;
    int use_gpu;
} engine_t;

/* Whole layers only. Workspace descriptors are published with the weight table. */
static int map_kv(engine_t *e, const hex2_header_t *h) {
    hex2_kv_table_t *t = (hex2_kv_table_t *)(e->work + HEX2_WORK_KV_TABLE_OFF);
    const uint32_t kv_fmt = HEX2_HDR_KV_FMT(h->runtime_flags);
    const uint32_t nl = (h->runtime_flags & HEX2_HDR_ASR) ? (2U * h->n_layers) : h->n_layers;
    const uint32_t layer = hex2_kv_layer_bytes_fmt(h->max_seq, h->n_kv_heads * h->head_dim, kv_fmt);
    const uint32_t per = HEX2_ARENA_MAX_BYTES / layer;
    if (!per || (nl + per - 1U) / per > HEX2_MAX_ARENAS) return -1;
    for (uint32_t l = 0; l < nl; ++l) {
        t->arena[l] = l / per;
        t->off[l] = (l % per) * layer;
        t->slabs.a[l / per].bytes += layer;
    }
    t->slabs.n = (nl + per - 1U) / per;
    for (uint32_t i = 0; i < t->slabs.n; ++i) {
        const size_t bytes = (size_t)t->slabs.a[i].bytes;
        void *base = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)bytes);
        if (!base) return -1;
        e->kv[i] = base;
        memset(base, 0, bytes);
        dc_clean_range(base, bytes);
        t->slabs.a[i].fd = rpcmem_to_fd(base);
        if (fastrpc_mmap(CDSP_DOMAIN_ID, t->slabs.a[i].fd, base, 0, bytes, FASTRPC_MAP_FD_DELAYED)) return -1;
        e->kv_mapped++;
    }
    printf("  Context %u | KV: %s %.6f MiB (%u arenas) | DSP image %.6f MiB | workspace 9 MiB\n",
           h->max_seq, kv_fmt_name(kv_fmt), kv_size(h, h->max_seq, kv_fmt) / 1048576.,
           t->slabs.n, e->im.mapped_bytes / 1048576.);
    return 0;
}

/* Tear down in dependency order; if the DSP never left serve(), keep its mappings (leak) */
static void engine_close(engine_t *e) {
    hex2_thermal_close(&e->dsp.thermal);
    if (e->use_gpu) {
        if (e->dsp.vk) { hex2_vk_free(e->dsp.vk); e->dsp.vk = NULL; }
        free(e->dsp.vk_in);  e->dsp.vk_in = NULL;
        free(e->dsp.vk_out); e->dsp.vk_out = NULL;
        if (e->dsp.vk_fd >= 0) { close(e->dsp.vk_fd); e->dsp.vk_fd = -1; }
        return;
    }
    if (e->dsp.cs) hex2_cs_destroy(e->dsp.cs);
    e->dsp.cs = NULL;
    if (serve_stop(&e->dsp) != 0) return;
    if (e->inited) hex2_release_session(e->dsp.h);
    if (e->opened) hex2_close(e->dsp.h);
    for (uint32_t a = 0; a < e->im.n; ++a) {
        if (a < e->weights_mapped) (void)fastrpc_munmap(CDSP_DOMAIN_ID, rpcmem_to_fd(e->im.base[a]), e->im.base[a], (size_t)e->im.bytes[a]);
        rpcmem_free(e->im.base[a]);
    }
    if (e->work) {
        const hex2_kv_table_t *t = (const hex2_kv_table_t *)(e->work + HEX2_WORK_KV_TABLE_OFF);
        for (uint32_t i = 0; i < HEX2_MAX_ARENAS && e->kv[i]; ++i) {
            if (i < e->kv_mapped)
                (void)fastrpc_munmap(CDSP_DOMAIN_ID, t->slabs.a[i].fd, e->kv[i], (size_t)t->slabs.a[i].bytes);
            rpcmem_free(e->kv[i]);
        }
        if (e->work_mapped) (void)fastrpc_munmap(CDSP_DOMAIN_ID, rpcmem_to_fd(e->work), e->work, (size_t)e->work_bytes);
        rpcmem_free(e->work);
    }
    free(e->share.mem);
    if (e->share.gguf_map) munmap(e->share.gguf_map, e->share.gguf_size);
    for (uint32_t i = 0; i < e->share.n_exp_ptrs; ++i) free((void *)e->share.exp_ptrs[i]);
    free(e->share.exp_ptrs);
    free(e->share.layers);
    rpcmem_deinit();
}

static int parse_cores(const char *s, int *out, int max) {
    int n = 0;
    while (s && *s && n < max) {
        char *end;
        long a = strtol(s, &end, 10);
        if (end == s) break;
        long b = a;
        if (*end == '-') { s = end + 1; b = strtol(s, &end, 10); }
        for (long c = a; c <= b && n < max; ++c) out[n++] = (int)c;
        s = (*end == ',') ? end + 1 : end;
    }
    return n;
}

typedef struct {
    hex2_sampler_params_t params;
    hex2_spec_mode_t spec_mode;
    int spec_k;
    int id, max_tokens, stream;
    int *prompt, n_prompt, *stop, n_stop;
} request_t;

static int parse_int(const char *s, int *out) {
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end || v < INT_MIN || v > INT_MAX) return -1;
    *out = (int)v;
    return 0;
}

static int parse_options(int argc, char **argv, request_t *r, int *server, uint32_t *ctx_len, uint32_t *kv_fmt,
                         const char **asr_wav, const char **asr_lang, const char **draft_model,
                         int *ctx_explicit, int *use_gpu) {
    hex2_sampler_params_t *p = &r->params;
    const char *context = getenv("HEX2_CTX");
    const char *kv_type = getenv("HEX2_KV_TYPE");
    const char *backend = getenv("HEX2_BACKEND");
    const char *spec_env = getenv("HEX2_SPEC");
    const char *speck_env = getenv("HEX2_SPEC_K");
    const char *draft_env = getenv("HEX2_DRAFT_MODEL");
    if (ctx_explicit) *ctx_explicit = (context != NULL);
    int steps = 32, positional = 0;
    for (int i = 3; i < argc; ++i) {
        const char *key = argv[i];
        if (!strcmp(key, "--stdio-server")) { *server = 1; continue; }
        if (strncmp(key, "--", 2)) {
            if (positional || parse_int(key, &steps) || steps < 0 || steps == INT_MAX) return -1;
            positional = 1;
            continue;
        }
        if (++i == argc) return -1;
        const char *s = argv[i];
        char *end;
        errno = 0;
        if (!strcmp(key, "--ctx")) {
            context = s;
            if (ctx_explicit) *ctx_explicit = 1;
        } else if (!strcmp(key, "--kv-type")) {
            kv_type = s;
        } else if (!strcmp(key, "--backend")) {
            backend = s;
        } else if (!strcmp(key, "--spec")) {
            spec_env = s;
        } else if (!strcmp(key, "--spec-k")) {
            speck_env = s;
        } else if (!strcmp(key, "--draft-model")) {
            draft_env = s;
        } else if (!strcmp(key, "--asr")) {
            if (asr_wav) *asr_wav = s;
        } else if (!strcmp(key, "--lang")) {
            if (asr_lang) *asr_lang = s;
        } else if (!strcmp(key, "--max-tokens")) {
            if (parse_int(s, &r->max_tokens) || r->max_tokens < 0) return -1;
        } else if (!strcmp(key, "--top-k")) {
            if (parse_int(s, &p->top_k)) return -1;
        } else if (!strcmp(key, "--repeat-last-n")) {
            if (parse_int(s, &p->repeat_last_n)) return -1;
        } else if (!strcmp(key, "--seed")) {
            p->seed = strtoull(s, &end, 10);
            if (errno || end == s || *end || *s < '0' || *s > '9') return -1;
        } else {
            float v = strtof(s, &end);
            if (errno || end == s || *end || !isfinite(v)) return -1;
            if (!strcmp(key, "--temp")) p->temp = v;
            else if (!strcmp(key, "--top-p")) p->top_p = v;
            else if (!strcmp(key, "--min-p")) p->min_p = v;
            else if (!strcmp(key, "--repeat-penalty")) p->repeat_penalty = v;
            else return -1;
        }
    }
    int ctx = 4096;
    if (context && parse_int(context, &ctx)) {
        fprintf(stderr, "Invalid context length: %s\n", context);
        return -1;
    }
    *ctx_len = ctx < 128 ? 128U : ctx > (int)HEX2_MAX_SEQ ? HEX2_MAX_SEQ : ((uint32_t)ctx + 31U) & ~31U;
    if (!kv_type || !*kv_type || !strcmp(kv_type, "q8") || !strcmp(kv_type, "q8_0") ||
        !strcmp(kv_type, "Q8") || !strcmp(kv_type, "Q8_0")) {
        *kv_fmt = HEX2_KV_Q8_0;
    } else if (!strcmp(kv_type, "q4") || !strcmp(kv_type, "q4_0") ||
               !strcmp(kv_type, "Q4") || !strcmp(kv_type, "Q4_0")) {
        *kv_fmt = HEX2_KV_Q4_0;
    } else {
        fprintf(stderr, "Invalid KV type: %s (expected q8 or q4)\n", kv_type);
        return -1;
    }
    if (use_gpu) {
        if (!backend || !*backend || !strcmp(backend, "npu")) {
            *use_gpu = 0;
        } else if (!strcmp(backend, "gpu")) {
            *use_gpu = 1;
        } else {
            fprintf(stderr, "Invalid backend: %s (expected npu or gpu)\n", backend);
            return -1;
        }
    }
    if (spec_env && hex2_spec_parse_mode(spec_env, &r->spec_mode) != 0) {
        fprintf(stderr, "Invalid spec mode: %s (expected none, suffix, or eagle3)\n", spec_env);
        return -1;
    }
    if (speck_env) {
        if (parse_int(speck_env, &r->spec_k) || r->spec_k < 1 || r->spec_k > HEX2_SPEC_MAX_DRAFT) {
            fprintf(stderr, "Invalid spec-k: %s (expected 1..%d)\n", speck_env, HEX2_SPEC_MAX_DRAFT);
            return -1;
        }
    }
    if (draft_model) *draft_model = (draft_env && *draft_env) ? draft_env : NULL;
    /* The legacy CLI prints the prefill prediction plus n_gen decode steps.
     * Explicit --max-tokens and server requests count all output tokens. */
    if (r->max_tokens < 0) r->max_tokens = *server ? (positional ? steps : 128) : steps + 1;
    return 0;
}

/* Minimal strict RFC 8259 JSON parser for flat --stdio-server requests (zero external JSON library). */
typedef struct {
    const char *p, *end;
} jcur_t;

static void jskip_ws(jcur_t *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\r' || *c->p == '\n')) ++c->p;
}

static int jread_str(jcur_t *c, char *out, size_t cap, int *truncated) {
    jskip_ws(c);
    if (c->p >= c->end || *c->p != '"') return -1;
    ++c->p;
    size_t n = 0;
    if (truncated) *truncated = 0;
    while (c->p < c->end && *c->p != '"') {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch < 0x20U) return -1;
        if (ch == '\\') {
            if (c->p >= c->end) return -1;
            char e = *c->p++;
            switch (e) {
                case '"': case '\\': case '/': ch = (unsigned char)e; break;
                case 'b': ch = '\b'; break;
                case 'f': ch = '\f'; break;
                case 'n': ch = '\n'; break;
                case 'r': ch = '\r'; break;
                case 't': ch = '\t'; break;
                case 'u':
                    if (c->end - c->p < 4) return -1;
                    for (int i = 0; i < 4; ++i) {
                        char h = c->p[i];
                        if (!((h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F'))) return -1;
                    }
                    c->p += 4;
                    ch = '?';
                    break;
                default: return -1;
            }
        }
        if (out && n + 1 < cap) out[n++] = (char)ch;
        else if (out && truncated) *truncated = 1;
    }
    if (c->p >= c->end || *c->p != '"') return -1;
    ++c->p;
    if (out && cap) out[n] = '\0';
    return 0;
}

static int jscan_num(jcur_t *c, const char **start, const char **stop, int *is_float) {
    jskip_ws(c);
    const char *p = c->p;
    *start = p;
    *is_float = 0;
    if (p < c->end && *p == '-') ++p;
    if (p >= c->end || *p < '0' || *p > '9') return -1;
    if (*p == '0') ++p;
    else while (p < c->end && *p >= '0' && *p <= '9') ++p;
    if (p < c->end && *p == '.') {
        *is_float = 1;
        ++p;
        if (p >= c->end || *p < '0' || *p > '9') return -1;
        while (p < c->end && *p >= '0' && *p <= '9') ++p;
    }
    if (p < c->end && (*p == 'e' || *p == 'E')) {
        *is_float = 1;
        ++p;
        if (p < c->end && (*p == '+' || *p == '-')) ++p;
        if (p >= c->end || *p < '0' || *p > '9') return -1;
        while (p < c->end && *p >= '0' && *p <= '9') ++p;
    }
    *stop = p;
    c->p = p;
    return 0;
}

static int jread_i64(jcur_t *c, int64_t *out) {
    const char *s, *e;
    int flt = 0;
    if (jscan_num(c, &s, &e, &flt) || flt) return -1;
    char buf[64];
    size_t len = (size_t)(e - s);
    if (len == 0 || len >= sizeof(buf)) return -1;
    memcpy(buf, s, len); buf[len] = '\0';
    errno = 0;
    char *end = NULL;
    long long v = strtoll(buf, &end, 10);
    if (errno || end != buf + len) return -1;
    *out = (int64_t)v;
    return 0;
}

static int jread_u64(jcur_t *c, uint64_t *out) {
    const char *s, *e;
    int flt = 0;
    if (jscan_num(c, &s, &e, &flt) || flt || *s == '-') return -1;
    char buf[64];
    size_t len = (size_t)(e - s);
    if (len == 0 || len >= sizeof(buf)) return -1;
    memcpy(buf, s, len); buf[len] = '\0';
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(buf, &end, 10);
    if (errno || end != buf + len) return -1;
    *out = (uint64_t)v;
    return 0;
}

static int jread_int(jcur_t *c, int *out) {
    int64_t v = 0;
    if (jread_i64(c, &v) || v < INT_MIN || v > INT_MAX) return -1;
    *out = (int)v;
    return 0;
}

static int jread_float(jcur_t *c, float *out) {
    const char *s, *e;
    int flt = 0;
    if (jscan_num(c, &s, &e, &flt)) return -1;
    char buf[128];
    size_t len = (size_t)(e - s);
    if (len == 0 || len >= sizeof(buf)) return -1;
    memcpy(buf, s, len); buf[len] = '\0';
    errno = 0;
    char *end = NULL;
    double v = strtod(buf, &end);
    if (errno || end != buf + len || !isfinite((float)v)) return -1;
    *out = (float)v;
    return 0;
}

static int jread_bool(jcur_t *c, int *out) {
    jskip_ws(c);
    if (c->end - c->p >= 4 && !memcmp(c->p, "true", 4)) { c->p += 4; *out = 1; return 0; }
    if (c->end - c->p >= 5 && !memcmp(c->p, "false", 5)) { c->p += 5; *out = 0; return 0; }
    return -1;
}

static int jskip_val(jcur_t *c, int depth) {
    if (depth > 32) return -1;
    jskip_ws(c);
    if (c->p >= c->end) return -1;
    char ch = *c->p;
    if (ch == '"') return jread_str(c, NULL, 0, NULL);
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        const char *s, *e; int flt;
        return jscan_num(c, &s, &e, &flt);
    }
    if (ch == 't' && c->end - c->p >= 4 && !memcmp(c->p, "true", 4)) { c->p += 4; return 0; }
    if (ch == 'f' && c->end - c->p >= 5 && !memcmp(c->p, "false", 5)) { c->p += 5; return 0; }
    if (ch == 'n' && c->end - c->p >= 4 && !memcmp(c->p, "null", 4)) { c->p += 4; return 0; }
    if (ch == '[') {
        ++c->p; jskip_ws(c);
        if (c->p < c->end && *c->p == ']') { ++c->p; return 0; }
        for (;;) {
            if (jskip_val(c, depth + 1)) return -1;
            jskip_ws(c);
            if (c->p >= c->end) return -1;
            if (*c->p == ']') { ++c->p; return 0; }
            if (*c->p != ',') return -1;
            ++c->p;
        }
    }
    if (ch == '{') {
        ++c->p; jskip_ws(c);
        if (c->p < c->end && *c->p == '}') { ++c->p; return 0; }
        for (;;) {
            if (jread_str(c, NULL, 0, NULL)) return -1;
            jskip_ws(c);
            if (c->p >= c->end || *c->p != ':') return -1;
            ++c->p;
            if (jskip_val(c, depth + 1)) return -1;
            jskip_ws(c);
            if (c->p >= c->end) return -1;
            if (*c->p == '}') { ++c->p; return 0; }
            if (*c->p != ',') return -1;
            ++c->p;
        }
    }
    return -1;
}

static int jread_ids(jcur_t *c, int **ids, int *n, uint32_t vocab, uint32_t limit) {
    jskip_ws(c);
    if (c->p >= c->end || *c->p != '[') return -1;
    ++c->p;
    jskip_ws(c);
    free(*ids); *ids = NULL; *n = 0;
    if (c->p < c->end && *c->p == ']') { ++c->p; return 0; }
    int cap = 64, len = 0;
    int *arr = malloc((size_t)cap * sizeof(int));
    if (!arr) return -1;
    for (;;) {
        int64_t id = 0;
        if (jread_i64(c, &id) || id < 0 || (uint64_t)id >= vocab || (uint32_t)len >= limit) {
            free(arr);
            return -1;
        }
        if (len == cap) {
            int ncap = cap < (INT_MAX / 2) ? cap * 2 : INT_MAX;
            if (ncap <= cap) { free(arr); return -1; }
            int *tmp = realloc(arr, (size_t)ncap * sizeof(int));
            if (!tmp) { free(arr); return -1; }
            arr = tmp; cap = ncap;
        }
        arr[len++] = (int)id;
        jskip_ws(c);
        if (c->p >= c->end) { free(arr); return -1; }
        if (*c->p == ']') { ++c->p; *ids = arr; *n = len; return 0; }
        if (*c->p != ',') { free(arr); return -1; }
        ++c->p;
    }
}

/* All error messages are fixed strings safe to embed in JSON. */
static const char *parse_request_line(const char *line, size_t len, request_t *r,
                                      uint32_t vocab, uint32_t max_seq, int *quit) {
    jcur_t c = { line, line + len };
    jskip_ws(&c);
    if (c.p >= c.end) return "invalid JSON";
    if (*c.p != '{') {
        if (!jskip_val(&c, 0)) {
            jskip_ws(&c);
            if (c.p == c.end) return "expected JSON object";
        }
        return "invalid JSON";
    }
    ++c.p;
    jskip_ws(&c);
    char cmd[32] = {0};
    int has_cmd = 0, cmd_trunc = 0, has_prompt = 0;
    const char *semantic_err = NULL;
    if (c.p < c.end && *c.p == '}') {
        ++c.p;
    } else {
        for (;;) {
            char key[64];
            int ktrunc = 0;
            if (jread_str(&c, key, sizeof(key), &ktrunc)) return "invalid JSON";
            jskip_ws(&c);
            if (c.p >= c.end || *c.p != ':') return "invalid JSON";
            ++c.p;
            const char *val_start = c.p;
            if (!ktrunc && !strcmp(key, "id")) {
                if (jread_int(&c, &r->id)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid id";
                }
            } else if (!ktrunc && !strcmp(key, "cmd")) {
                has_cmd = 1;
                if (jread_str(&c, cmd, sizeof(cmd), &cmd_trunc)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "missing cmd";
                    has_cmd = 0;
                }
            } else if (!ktrunc && !strcmp(key, "prompt_ids")) {
                has_prompt = 1;
                if (jread_ids(&c, &r->prompt, &r->n_prompt, vocab, max_seq > 0 ? max_seq - 1 : 0)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid prompt_ids length or token id";
                }
            } else if (!ktrunc && !strcmp(key, "stop_ids")) {
                if (jread_ids(&c, &r->stop, &r->n_stop, vocab, INT_MAX)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid stop_ids";
                }
            } else if (!ktrunc && !strcmp(key, "max_tokens")) {
                if (jread_int(&c, &r->max_tokens) || r->max_tokens < 0) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid max_tokens";
                }
            } else if (!ktrunc && !strcmp(key, "temp")) {
                if (jread_float(&c, &r->params.temp)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid sampler parameter";
                }
            } else if (!ktrunc && !strcmp(key, "top_k")) {
                if (jread_int(&c, &r->params.top_k)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid sampler parameter";
                }
            } else if (!ktrunc && !strcmp(key, "top_p")) {
                if (jread_float(&c, &r->params.top_p)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid sampler parameter";
                }
            } else if (!ktrunc && !strcmp(key, "min_p")) {
                if (jread_float(&c, &r->params.min_p)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid sampler parameter";
                }
            } else if (!ktrunc && !strcmp(key, "repeat_penalty")) {
                if (jread_float(&c, &r->params.repeat_penalty)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid sampler parameter";
                }
            } else if (!ktrunc && !strcmp(key, "repeat_last_n")) {
                if (jread_int(&c, &r->params.repeat_last_n)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid sampler parameter";
                }
            } else if (!ktrunc && !strcmp(key, "seed")) {
                if (jread_u64(&c, &r->params.seed)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid seed";
                }
            } else if (!ktrunc && !strcmp(key, "stream")) {
                if (jread_bool(&c, &r->stream)) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid stream";
                }
            } else if (!ktrunc && !strcmp(key, "spec")) {
                char sm[32] = {0};
                int strunc = 0;
                if (jread_str(&c, sm, sizeof(sm), &strunc) || strunc || hex2_spec_parse_mode(sm, &r->spec_mode) != 0) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid spec";
                }
            } else if (!ktrunc && !strcmp(key, "spec_k")) {
                int sk = 0;
                if (jread_int(&c, &sk) || sk < 1 || sk > HEX2_SPEC_MAX_DRAFT) {
                    c.p = val_start;
                    if (jskip_val(&c, 0)) return "invalid JSON";
                    if (!semantic_err) semantic_err = "invalid spec_k";
                } else {
                    r->spec_k = sk;
                }
            } else {
                if (jskip_val(&c, 0)) return "invalid JSON";
            }
            jskip_ws(&c);
            if (c.p >= c.end) return "invalid JSON";
            if (*c.p == '}') { ++c.p; break; }
            if (*c.p != ',') return "invalid JSON";
            ++c.p;
        }
    }
    jskip_ws(&c);
    if (c.p != c.end) return "invalid JSON";
    if (semantic_err && !strcmp(semantic_err, "invalid id")) return semantic_err;
    if (!has_cmd) return "missing cmd";
    if (!cmd_trunc && !strcmp(cmd, "quit")) { *quit = 1; return NULL; }
    if (cmd_trunc || strcmp(cmd, "generate")) return "unknown cmd";
    if (semantic_err) return semantic_err;
    if (!has_prompt || r->n_prompt <= 0) return "invalid prompt_ids length or token id";
    return NULL;
}

typedef struct {
    dsp_t *dsp;
    lm_head_t *lm;
    int full;
    double prewake_margin_us;
    double *dsp_ema_ms;
    double *dsp_tot_ms;
    double *rpc_tot_ms;
    double *sme_tot_ms;
    double *sme_core_ms;
    double *sync_wait_ms;
    double *sync_job_ms;
    float *h_3x_verify; /* non-NULL when EAGLE-3 tapping is active: [(HEX2_SPEC_MAX_DRAFT + 1) * 3 * dim] */
    hex2_logit_pair_t pairs[SKETCH_TOP_K];
} spec_target_ctx_t;

static int spec_cb_forward(void *vctx, const int *toks, int m, int pos0) {
    spec_target_ctx_t *c = (spec_target_ctx_t *)vctx;
    double tr0 = now_s();
    if (c->prewake_margin_us > 0.0 && *c->dsp_ema_ms > 0.0)
        hex2_sme_prewake((uint64_t)(*c->dsp_ema_ms * 1e6), (uint64_t)(c->prewake_margin_us * 1e3));
    uint64 qt = 0;
    const int do_tap = (c->h_3x_verify != NULL && m > 1);
    const uint32_t step_flags = do_tap ? HEX2_STEP_TAP_HIDDEN : 0U;
    const int rc = dsp_step(c->dsp, toks, (uint32_t)m, (uint32_t)pos0, step_flags, 0U, &qt);
    const double tr_ms = (now_s() - tr0) * 1e3;
    if (rc != 0) {
        if (c->prewake_margin_us > 0.0) hex2_sme_prewake(0, 0);
        fprintf(stderr, "spec decode step failed 0x%x\n", rc);
        return -1;
    }
    if (do_tap) dsp_gather_tap3(c->dsp, (uint32_t)m, c->h_3x_verify);
    *c->dsp_ema_ms = *c->dsp_ema_ms == 0.0 ? tr_ms : 0.8 * (*c->dsp_ema_ms) + 0.2 * tr_ms;
    *c->rpc_tot_ms += tr_ms;
    *c->dsp_tot_ms += (double)qt * 1e3 / QTIMER_HZ;
    if (!c->dsp->vk) {
        *c->sync_wait_ms += step_desc(c->dsp)->t_sync_wait * 1e3 / QTIMER_HZ;
        *c->sync_job_ms += step_desc(c->dsp)->t_sync_job * 1e3 / QTIMER_HZ;
    }
    return 0;
}

static int spec_cb_eval_greedy(void *vctx, int row, hex2_sampler_t *sampler, int *tok_out, float *logit_out) {
    spec_target_ctx_t *c = (spec_target_ctx_t *)vctx;
    const float *h = out_hidden(c->dsp) + (size_t)row * c->lm->dim;
    const double ts0 = now_s();
    lm_prepare(c->lm, h);
    const double ts1 = now_s();
    float logit = 0.0f;
    const int tok = lm_sample(c->lm, sampler, c->full, &logit);
    const double end = now_s();
    *c->sme_tot_ms += (end - ts0) * 1e3;
    *c->sme_core_ms += (end - ts1) * 1e3;
    if (tok < 0) return -1;
    *tok_out = tok;
    *logit_out = logit;
    return 0;
}

static int spec_cb_eval_logits(void *vctx, int row, const hex2_logit_pair_t **cands_out,
                               const float **dense_out, int *n_out) {
    spec_target_ctx_t *c = (spec_target_ctx_t *)vctx;
    lm_head_t *lm = c->lm;
    const float *h = out_hidden(c->dsp) + (size_t)row * lm->dim;
    const double ts0 = now_s();
    lm_prepare(lm, h);
    const double ts1 = now_s();
    if (!lm->verify && !c->full) {
        const int n = hex2_lmsk_topk_logits(lm->sk, lm->h, lm->a_raw, lm->a_scale, lm->threads, c->pairs, SKETCH_TOP_K);
        if (lm->output_mult != 1.0f || lm->softcap > 0.0f) {
            for (int i = 0; i < n; ++i)
                c->pairs[i].logit = lm_postprocess_logit(lm, c->pairs[i].logit);
        }
        const double end = now_s();
        *c->sme_tot_ms += (end - ts0) * 1e3;
        *c->sme_core_ms += (end - ts1) * 1e3;
        if (n <= 0) return -1;
        *cands_out = c->pairs;
        *dense_out = NULL;
        *n_out = n;
        return 0;
    }
    if (!lm->logits) lm->logits = malloc(lm->V * sizeof(float));
    if (!lm->logits) return -1;
    lm_full(lm);
    for (uint32_t v = 0; v < lm->V; ++v) lm->logits[v] = lm_logit(lm, v);
    if (lm->verify) {
        int best = 0;
        for (uint32_t v = 1; v < lm->V; ++v)
            if (lm->logits[v] > lm->logits[best]) best = (int)v;
        ++lm->checked;
        lm->mismatch += best != lm_argmax(lm, 3, NULL);
    }
    const double end = now_s();
    *c->sme_tot_ms += (end - ts0) * 1e3;
    *c->sme_core_ms += (end - ts1) * 1e3;
    *cands_out = NULL;
    *dense_out = lm->logits;
    *n_out = (int)lm->V;
    return 0;
}

/* The CLI and JSON server use the same prefill, selection and decode loop.
 * Only the CLI prints text and the per-phase telemetry. */
static const char *generate(dsp_t *dsp, lm_head_t *lm, hex2_eagle3_t *eagle3, const request_t *r,
                            FILE *reply, const hex2_gguf_t *gguf) {
    const hex2_header_t *hdr = dsp->hdr;
    const int n_prompt = r->n_prompt;
    const int use_eagle3 = (r->spec_mode == HEX2_SPEC_EAGLE3);
    if (use_eagle3) {
        if (!eagle3) return "eagle3 requested without --draft-model";
        if (dsp->vk) return "eagle3 requires npu backend";
    }
    int *tokens = NULL;
    int *history = NULL;
    float *h_3x_verify = NULL;
    hex2_drafter_t *drafter = NULL;
    hex2_spec_stats_t spec_stats = {0};
    if ((reply || !gguf) && r->max_tokens) {
        const uint32_t room = hdr->max_seq - n_prompt;
        const uint32_t count = (uint32_t)r->max_tokens < room ? (uint32_t)r->max_tokens : room;
        tokens = malloc((size_t)count * sizeof(int));
        if (!tokens) return "token allocation failed";
    }
    const char *error = NULL, *reason = "length";
    hex2_sampler_t sampler;
    hex2_sampler_params_t p = r->params;
    if (p.repeat_last_n > (int)hdr->max_seq) p.repeat_last_n = (int)hdr->max_seq;
    if (hex2_sampler_init(&sampler, &p)) { free(tokens); return "sampler allocation failed"; }
    if (r->spec_mode == HEX2_SPEC_SUFFIX) {
        history = (int *)malloc((size_t)hdr->max_seq * sizeof(int));
        drafter = hex2_drafter_suffix_create(HEX2_SUFFIX_MIN_N, HEX2_SUFFIX_MAX_N, HEX2_SUFFIX_WINDOW);
        if (!history || !drafter) { error = "spec allocation failed"; goto done; }
    } else if (use_eagle3) {
        history = (int *)malloc((size_t)hdr->max_seq * sizeof(int));
        h_3x_verify = (float *)malloc((size_t)(HEX2_SPEC_MAX_DRAFT + 1) * 3U * lm->dim * sizeof(float));
        hex2_eagle3_rollback(eagle3, 0U);
        drafter = hex2_eagle3_as_drafter(eagle3);
        if (!history || !h_3x_verify || !drafter) { error = "spec allocation failed"; goto done; }
        /* Drive post-verify state exclusively via hex2_eagle3_accept_hidden() (avoids wasted
         * 17-thread speculative E3_JOB_STEP in eagle3_vtable_on_accept on 100%-accept steps). */
        drafter->on_accept = NULL;
    }
    for (int i = 0; i < n_prompt; ++i) {
        hex2_sampler_accept(&sampler, r->prompt[i]);
        if (history) history[i] = r->prompt[i];
    }
    int hist_len = n_prompt;
    const int full = !lm->mode || hex2_sampler_needs_full_vocab(&p);
    lm->checked = lm->mismatch = 0;
    int cur_pos = 0, generated = 0;
    uint32_t last_m = 0, pf_steps = 0;
    double tp0 = now_s();
    int rc = use_eagle3
           ? dsp_prefill_eagle3(dsp, eagle3, r->prompt, (uint32_t)n_prompt, &last_m, &pf_steps)
           : dsp_prefill(dsp, r->prompt, (uint32_t)n_prompt, 0, &last_m, &pf_steps);
    if (rc) {
        fprintf(stderr, "prefill step failed 0x%x\n", rc);
        error = "prefill failed";
        goto done;
    }
    cur_pos = n_prompt;
    const double prefill_ms = (now_s() - tp0) * 1e3;
    hex2_step_desc_t pf_desc;
    memset(&pf_desc, 0, sizeof(pf_desc));
    if (!dsp->vk) pf_desc = *step_desc(dsp);
    const char *pw_env = getenv("HEX2_PREWAKE_US");
    const double prewake_margin_us = pw_env ? atof(pw_env) : 0.0;
    double dsp_tot_ms = 0.0, rpc_tot_ms = 0.0, sme_tot_ms = 0.0, sme_core_ms = 0.0;
    double dsp_ema_ms = 0.0, sync_wait_ms = 0.0, sync_job_ms = 0.0, dec_loop_ms = 0.0;
    if (dsp->cs) hex2_cs_reset_stats(dsp->cs);

    double start = now_s();
    const float *h = out_hidden(dsp) + (size_t)(last_m - 1U) * lm->dim;
    if (drafter) {
        /* First token predicted directly from prefill's last hidden state. */
        if (generated < r->max_tokens) {
            lm_prepare(lm, h);
            float logit = 0.0f;
            const int tok = lm_sample(lm, &sampler, full, &logit);
            if (tok < 0 || (uint32_t)tok >= lm->V || !isfinite(logit)) { error = "sampling failed"; goto done; }
            if (tok == hdr->eos_id || tok == hdr->eot_id) { reason = "eos"; goto gen_finish; }
            for (int i = 0; i < r->n_stop; ++i)
                if (tok == r->stop[i]) { reason = "stop"; goto gen_finish; }
            hex2_sampler_accept(&sampler, tok);
            history[hist_len++] = tok;
            if (tokens) tokens[generated] = tok;
            if (reply) {
                if (r->stream) {
                    fprintf(reply, "{\"id\":%d,\"type\":\"token\",\"token_id\":%d,\"logit\":%.9g}\n", r->id, tok, logit);
                    fflush(reply);
                }
            } else if (gguf && (uint32_t)tok < gguf->n_tokens) print_token(gguf->tokens[tok]);
            if (++generated == r->max_tokens) goto gen_finish;
            if ((uint32_t)cur_pos + 1 >= hdr->max_seq) { reason = "max_seq"; goto gen_finish; }
        }

        spec_target_ctx_t sctx = {
            .dsp = dsp, .lm = lm, .full = full, .prewake_margin_us = prewake_margin_us,
            .dsp_ema_ms = &dsp_ema_ms, .dsp_tot_ms = &dsp_tot_ms, .rpc_tot_ms = &rpc_tot_ms,
            .sme_tot_ms = &sme_tot_ms, .sme_core_ms = &sme_core_ms,
            .sync_wait_ms = &sync_wait_ms, .sync_job_ms = &sync_job_ms,
            .h_3x_verify = h_3x_verify,
        };
        const hex2_spec_target_t starget = {
            .ctx = &sctx,
            .forward = spec_cb_forward,
            .eval_greedy = spec_cb_eval_greedy,
            .eval_logits = spec_cb_eval_logits,
        };
        int max_step_m = (dsp->pf_cap && dsp->pf_min <= dsp->m_cap + 1U) ? (int)dsp->pf_cap : (int)dsp->m_cap;
        if (use_eagle3) {
            const uint32_t tap_m_cap = HEX2_WORK_TAP_BYTES / (3U * lm->dim * 4U);
            if ((int)tap_m_cap < max_step_m) max_step_m = (int)tap_m_cap;
        }
        const hex2_spec_cfg_t scfg = {
            .eos_id = (int)hdr->eos_id,
            .eot_id = (int)hdr->eot_id,
            .stop_ids = r->stop,
            .n_stop = r->n_stop,
            .vocab_size = (int)lm->V,
            .max_seq = (int)hdr->max_seq,
            .spec_k = r->spec_k,
            .max_step_m = max_step_m,
        };
        const double dec_loop_t0 = now_s();
        while (generated < r->max_tokens && (uint32_t)cur_pos + 1 < hdr->max_seq) {
            hex2_spec_step_out_t sout;
            if (hex2_spec_step(drafter, &starget, &sampler, &scfg, history, hist_len,
                               cur_pos, r->max_tokens - generated, &spec_stats, &sout) != 0) {
                error = "decode failed";
                goto done;
            }
            for (int j = 0; j < sout.n_emitted; ++j) {
                const int tok = sout.tokens[j];
                const float logit = sout.logits[j];
                if (hist_len < (int)hdr->max_seq) history[hist_len++] = tok;
                if (tokens) tokens[generated] = tok;
                if (reply) {
                    if (r->stream) {
                        fprintf(reply, "{\"id\":%d,\"type\":\"token\",\"token_id\":%d,\"logit\":%.9g}\n", r->id, tok, logit);
                        fflush(reply);
                    }
                } else if (gguf && (uint32_t)tok < gguf->n_tokens) print_token(gguf->tokens[tok]);
                ++generated;
            }
            cur_pos = sout.new_pos;
            if (sout.stop_hit == HEX2_SPEC_STOP_EOS) { reason = "eos"; break; }
            if (sout.stop_hit == HEX2_SPEC_STOP_ID) { reason = "stop"; break; }
            if (sout.stop_hit == HEX2_SPEC_STOP_MAX_TOKENS) { reason = "length"; break; }
            if (sout.stop_hit == HEX2_SPEC_STOP_MAX_SEQ) { reason = "max_seq"; break; }
            /* Replace EAGLE-3's speculative hidden states with exact 3-layer target taps before next step. */
            if (use_eagle3 && sout.n_drafted > 0 &&
                generated < r->max_tokens && (uint32_t)cur_pos + 1 < hdr->max_seq) {
                if (hex2_eagle3_accept_hidden(eagle3, sout.tokens, h_3x_verify, sout.n_accepted) != 0) {
                    error = "eagle3 accept failed";
                    goto done;
                }
            }
        }
        dec_loop_ms = (now_s() - dec_loop_t0) * 1e3;
    } else while (generated < r->max_tokens) {
        double ts0 = now_s();
        lm_prepare(lm, h);
        double ts1 = now_s();
        float logit = 0;
        int tok = lm_sample(lm, &sampler, full, &logit);
        if (generated) {
            double end = now_s();
            sme_tot_ms += (end - ts0) * 1e3;
            sme_core_ms += (end - ts1) * 1e3;
        }
        if (tok < 0 || (uint32_t)tok >= lm->V || !isfinite(logit)) { error = "sampling failed"; goto done; }
        if (tok == hdr->eos_id || tok == hdr->eot_id) { reason = "eos"; break; }
        int stop = 0;
        for (int i = 0; i < r->n_stop; ++i)
            if (tok == r->stop[i]) { stop = 1; break; }
        if (stop) { reason = "stop"; break; }
        hex2_sampler_accept(&sampler, tok);
        if (tokens) tokens[generated] = tok;
        if (reply) {
            if (r->stream) {
                fprintf(reply, "{\"id\":%d,\"type\":\"token\",\"token_id\":%d,\"logit\":%.9g}\n", r->id, tok, logit);
                fflush(reply);
            }
        } else if (gguf && (uint32_t)tok < gguf->n_tokens) print_token(gguf->tokens[tok]);
        if (++generated == r->max_tokens) break;
        if ((uint32_t)cur_pos + 1 >= hdr->max_seq) { reason = "max_seq"; break; }

        double tr0 = now_s();
        if (prewake_margin_us > 0.0 && dsp_ema_ms > 0.0)
            hex2_sme_prewake((uint64_t)(dsp_ema_ms * 1e6), (uint64_t)(prewake_margin_us * 1e3));
        uint64 qt = 0;
        rc = dsp_step(dsp, &tok, 1U, (uint32_t)cur_pos, 0U, 0U, &qt);
        double tr_ms = (now_s() - tr0) * 1e3;
        if (rc) {
            if (prewake_margin_us > 0.0) hex2_sme_prewake(0, 0);
            fprintf(stderr, "decode step failed 0x%x\n", rc);
            error = "decode failed";
            goto done;
        }
        dsp_ema_ms = dsp_ema_ms == 0.0 ? tr_ms : 0.8 * dsp_ema_ms + 0.2 * tr_ms;
        rpc_tot_ms += tr_ms;
        dsp_tot_ms += (double)qt * 1e3 / QTIMER_HZ;
        if (!dsp->vk) {
            sync_wait_ms += step_desc(dsp)->t_sync_wait * 1e3 / QTIMER_HZ;
            sync_job_ms += step_desc(dsp)->t_sync_job * 1e3 / QTIMER_HZ;
        }
        ++cur_pos;
        h = out_hidden(dsp);
    }

gen_finish:
    if (!reply && !gguf && tokens) {
        printf("Tokens:");
        for (int i = 0; i < generated; ++i) printf(" %d", tokens[i]);
        printf("\n");
        fflush(stdout);
    }
    if (reply) {
        double dt = now_s() - start;
        fprintf(reply, "{\"id\":%d,\"type\":\"done\",\"finish_reason\":\"%s\",\"prompt_tokens\":%d,"
                "\"generated_tokens\":%d,\"prefill_ms\":%.6f,\"decode_ms\":%.6f,\"tok_s\":%.6f,\"tokens\":[",
                r->id, reason, n_prompt, generated, prefill_ms, dt * 1e3, dt > 0 ? generated / dt : 0);
        for (int i = 0; i < generated; ++i) fprintf(reply, "%s%d", i ? "," : "", tokens[i]);
        fputs("]}\n", reply);
        fflush(reply);
        if (lm->verify) fprintf(stderr, "LM verify: %d / %d argmax mismatches vs full INT8\n", lm->mismatch, lm->checked);
        if (drafter) {
            fprintf(stderr, "Spec (%s): %llu/%llu accepted (%.2f tok/step, %llu verify calls)\n",
                    drafter->name,
                    (unsigned long long)spec_stats.accepted_tokens,
                    (unsigned long long)spec_stats.drafted_tokens,
                    spec_stats.verify_calls ? (double)spec_stats.emitted_tokens / (double)spec_stats.verify_calls : 0.0,
                    (unsigned long long)spec_stats.verify_calls);
        }
    }
    const int gen_cnt = drafter ? (generated > 0 ? generated - 1 : 0) : (cur_pos - n_prompt);
    const int step_cnt = drafter ? (int)(spec_stats.verify_calls + spec_stats.fallback_calls) : gen_cnt;
    if (!reply && step_cnt > 0) {
        const double avg_dsp = dsp_tot_ms / step_cnt;
        const double avg_rpc = rpc_tot_ms / step_cnt;
        const double avg_sme = sme_tot_ms / (gen_cnt > 0 ? gen_cnt : 1);
        const double tot_wall_ms = (drafter && dec_loop_ms > rpc_tot_ms + sme_tot_ms) ? dec_loop_ms : (rpc_tot_ms + sme_tot_ms);
        const double avg_tot = tot_wall_ms / (gen_cnt > 0 ? gen_cnt : 1);
        printf("\n\n=== HexEngine v2 telemetry (%d tokens generated) ===\n", gen_cnt);
        if (dsp->vk) {
            hex2_vk_info_t vki;
            hex2_vk_get_info(dsp->vk, &vki);
            printf("  Backend                : Adreno X2-90 Vulkan dp4acc (%s, %u weight chunks, %.1f MiB)\n",
                   vki.device_name, vki.n_weight_chunks, vki.total_weight_bytes / 1048576.0);
            printf("  Prefill (%d toks, %u steps, M<=%u) : %.2f ms (%.1f tok/s)\n", n_prompt, pf_steps,
                   dsp->m_cap, prefill_ms, n_prompt / (prefill_ms * 1e-3));
            printf("  Decode layers          : %.2f ms GPU step (%.2f ms host wall: submit -> fence)\n",
                   avg_dsp, avg_rpc);
        } else {
            printf("  Prefill (%d toks, %u steps, M<=%u) : %.2f ms (%.1f tok/s)\n", n_prompt, pf_steps,
                   dsp->pf_cap ? dsp->pf_cap : dsp->m_cap, prefill_ms, n_prompt / (prefill_ms * 1e-3));
            print_phases(&pf_desc, "prefill last");
            printf("  Decode layers          : %.2f ms DSP step (%.2f ms host wall: post -> done)\n", avg_dsp, avg_rpc);
            print_phases(step_desc(dsp), "last token");
            if (dsp->cs) {
                double cw = 0.0, ck = 0.0;
                hex2_cs_stats(dsp->cs, &cw, &ck);
                const uint32_t ns = step_desc(dsp)->n_sync;
                printf("  Co-stream syncs        : %u per token | DSP waits for CPU partials %.3f ms/tok, DSP export+add jobs %.3f ms/tok "
                       "(%.2f us/sync) | CPU waits for exports %.3f ms/tok, CPU FFN share %.3f ms/tok (%.1f us/layer)\n",
                       ns, sync_wait_ms / step_cnt, sync_job_ms / step_cnt, ns ? sync_job_ms / step_cnt / ns * 1e3 : 0.0,
                       cw, ck, ns ? ck / (ns / 2U) * 1e3 : 0.0);
            }
        }
        printf("  Decode LM head         : %.2f ms (V=%u; core=%.2f ms, %d thr, prewake=%.0f us)\n",
               avg_sme, lm->V, sme_core_ms / (gen_cnt > 0 ? gen_cnt : 1), lm->threads, prewake_margin_us);
        if (lm->verify) printf("  LM 2-stage verify      : %d / %d argmax mismatches vs full INT8\n", lm->mismatch, lm->checked);
        if (use_eagle3) {
            const double draft_ms = tot_wall_ms - rpc_tot_ms - sme_tot_ms;
            printf("  Decode EAGLE-3 draft   : %.2f ms/step (%.2f ms/tok)\n",
                   draft_ms / step_cnt, draft_ms / (gen_cnt > 0 ? gen_cnt : 1));
        }
        if (drafter) {
            printf("  Spec (%s): %llu/%llu accepted (%.2f tok/step, %llu verify calls)\n",
                   drafter->name,
                   (unsigned long long)spec_stats.accepted_tokens,
                   (unsigned long long)spec_stats.drafted_tokens,
                   spec_stats.verify_calls ? (double)spec_stats.emitted_tokens / (double)spec_stats.verify_calls : 0.0,
                   (unsigned long long)spec_stats.verify_calls);
        }
        printf("  TOTAL %s decode    : %.2f ms/tok -> %.1f tok/s\n",
               drafter ? "spec" : "M=1", avg_tot, 1000.0 / avg_tot);
    } else if (!reply && drafter) {
        printf("\n\n  Spec (%s): %llu/%llu accepted (%.2f tok/step, %llu verify calls)\n",
               drafter->name,
               (unsigned long long)spec_stats.accepted_tokens,
               (unsigned long long)spec_stats.drafted_tokens,
               spec_stats.verify_calls ? (double)spec_stats.emitted_tokens / (double)spec_stats.verify_calls : 0.0,
               (unsigned long long)spec_stats.verify_calls);
    }

done:
    if (drafter && drafter->free) drafter->free(drafter);
    free(h_3x_verify);
    free(history);
    hex2_sampler_free(&sampler);
    free(tokens);
    return error;
}

static int stdio_server(dsp_t *dsp, lm_head_t *lm, hex2_eagle3_t *eagle3, const request_t *defaults, FILE *reply) {
    const hex2_header_t *hdr = dsp->hdr;
    fprintf(reply, "{\"type\":\"ready\",\"vocab_size\":%u,\"max_seq\":%u,\"kv_type\":\"%s\",\"eos_id\":%d,\"eot_id\":%d,"
            "\"dim\":%u,\"n_layers\":%u}\n", lm->V, hdr->max_seq,
            HEX2_HDR_KV_FMT(hdr->runtime_flags) == HEX2_KV_Q4_0 ? "q4" : "q8",
            (int)hdr->eos_id, (int)hdr->eot_id, lm->dim, hdr->n_layers);
    fflush(reply);
    char *line = NULL;
    size_t cap = 0;
    ssize_t len;
    int quit = 0;
    while (!quit && (len = getline(&line, &cap, stdin)) >= 0) {
        request_t r = *defaults;
        const char *error = parse_request_line(line, (size_t)len, &r, lm->V, hdr->max_seq, &quit);
        if (!error && !quit) error = generate(dsp, lm, eagle3, &r, reply, NULL);
        if (error) {
            fprintf(reply, "{\"id\":%d,\"type\":\"error\",\"message\":\"%s\"}\n", r.id, error);
            fflush(reply);
        }
        free(r.prompt);
        free(r.stop);
    }
    free(line);
    return ferror(stdin) ? 1 : 0;
}

static int run_asr(dsp_t *dsp, lm_head_t *lm, const hex2_gguf_t *gguf, const char *gguf_path,
                   const char *wav_path, const char *lang, int max_new, const hex2_ext_hdr_t *ext) {
    const hex2_header_t *hdr = dsp->hdr;
    float *enc_in = NULL;
    uint32_t T_enc = 0, enc_dim = 0;
    double audio_s = 0.0;
    const double t_fe0 = now_s();
    if (hex2_asr_frontend(gguf_path, gguf, wav_path, ext->enc_max_seq, &enc_in, &T_enc, &enc_dim, &audio_s) != 0)
        return 1;
    const double fe_ms = (now_s() - t_fe0) * 1e3;
    if (enc_dim != ext->enc_dim) {
        fprintf(stderr, "ASR frontend dim mismatch (%u vs %u)\n", enc_dim, ext->enc_dim);
        free(enc_in);
        return 1;
    }

    int prompt[16];
    const int n_prompt = hex2_asr_build_prompt(gguf, lang, prompt, 16);
    if (n_prompt <= 0) { free(enc_in); return 1; }

    const double t_enc0 = now_s();
    uint64 enc_qt = 0;
    int rc = dsp_encode_asr(dsp, enc_in, T_enc, enc_dim, &enc_qt);
    free(enc_in);
    const double enc_wall_ms = (now_s() - t_enc0) * 1e3;
    if (rc != 0) {
        fprintf(stderr, "ASR CDSP encode failed rc=0x%x\n", rc);
        return 1;
    }
    const hex2_step_desc_t enc_desc = *step_desc(dsp);

    /* Decoder prompt (M = n_prompt <= m_cap, or chunked via dsp_prefill) + greedy M=1 decode */
    const int cap = (int)hdr->max_seq - n_prompt;
    if (max_new <= 0 || max_new > cap) max_new = cap > 512 ? 512 : cap;
    int *out_ids = (int *)malloc((size_t)(max_new + 1) * sizeof(int));
    if (!out_ids) return 1;

    const double t_dec0 = now_s();
    uint32_t last_m = 0, pf_steps = 0;
    rc = dsp_prefill(dsp, prompt, (uint32_t)n_prompt, 0U, &last_m, &pf_steps);
    if (rc != 0) {
        fprintf(stderr, "ASR decoder prompt failed rc=0x%x\n", rc);
        free(out_ids);
        return 1;
    }
    int cur_pos = n_prompt, n_gen = 0;
    const float *h = out_hidden(dsp) + (size_t)(last_m - 1U) * lm->dim;
    while (n_gen < max_new) {
        lm_prepare(lm, h);
        const int tok = lm_argmax(lm, 0, NULL);
        if (tok < 0 || (uint32_t)tok >= lm->V) break;
        if (tok == hdr->eos_id) break;
        out_ids[n_gen++] = tok;
        if (n_gen == max_new || (uint32_t)cur_pos + 1U >= hdr->max_seq) break;
        uint64 qt = 0;
        rc = dsp_step(dsp, &tok, 1U, (uint32_t)cur_pos, 0U, 0U, &qt);
        if (rc != 0) {
            fprintf(stderr, "ASR decode step failed rc=0x%x\n", rc);
            free(out_ids);
            return 1;
        }
        ++cur_pos;
        h = out_hidden(dsp);
    }
    const double dec_ms = (now_s() - t_dec0) * 1e3;
    const double tot_ms = fe_ms + enc_wall_ms + dec_ms;

    printf("\n=== HexEngine v3 ASR (%s, lang=%s, %.2fs audio, T_enc=%u) ===\n", wav_path, lang ? lang : "en", audio_s, T_enc);
    printf("Tokens (%d):", n_gen);
    for (int i = 0; i < n_gen; ++i) printf(" %d", out_ids[i]);
    printf("\nTranscript: ");
    hex2_asr_print_tokens(gguf, out_ids, n_gen);
    printf("  Frontend (WAV->Mel->Sub): %.2f ms | CDSP encode (%uL): %.2f ms (DSP %.2f ms) | "
           "CDSP decode (%d tok): %.2f ms | Total: %.2f ms (RTF %.4f, %.1fx RT)\n",
           fe_ms, ext->enc_layers, enc_wall_ms, (double)enc_qt * 1e3 / QTIMER_HZ,
           n_gen, dec_ms, tot_ms, audio_s > 0.0 ? (tot_ms * 1e-3 / audio_s) : 0.0,
           tot_ms > 0.0 ? (audio_s / (tot_ms * 1e-3)) : 0.0);
    print_phases(&enc_desc, "encoder");
    free(out_ids);
    return 0;
}

int main(int argc, char **argv) {
    request_t req = { .params = HEX2_SAMPLER_DEFAULTS, .spec_mode = HEX2_SPEC_NONE, .spec_k = HEX2_SPEC_DEFAULT_K,
                      .max_tokens = -1, .stream = 1 };
    int server = 0, ctx_explicit = 0, use_gpu = 0;
    uint32_t ctx_len, kv_fmt;
    const char *asr_wav = NULL, *asr_lang = "en", *draft_model = NULL;
    if (argc < 3 || parse_options(argc, argv, &req, &server, &ctx_len, &kv_fmt, &asr_wav, &asr_lang,
                                  &draft_model, &ctx_explicit, &use_gpu)) {
        fprintf(stderr, "Usage: %s <model.hex2> <model.gguf|none> [n_gen] [--backend npu|gpu] [--ctx N] [--kv-type q8|q4]\n"
                        "       [--stdio-server] [--max-tokens N] [--spec none|suffix|eagle3] [--spec-k N] [--draft-model <gguf>]\n"
                        "       [--asr <file.wav>] [--lang <code>] [--temp F] [--top-k N] [--top-p F] [--min-p F]\n"
                        "       [--repeat-penalty F] [--repeat-last-n N] [--seed U64]\n"
                        "Set HEX2_PROMPT_IDS=<ids.txt> or HEX2_PPL=<ids.txt> outside server/--asr mode.\n", argv[0]);
        return 1;
    }
    if (req.spec_mode == HEX2_SPEC_EAGLE3 && !draft_model) {
        fprintf(stderr, "--spec eagle3 requires --draft-model <draft.gguf> (or HEX2_DRAFT_MODEL)\n");
        return 1;
    }
    if (use_gpu && (req.spec_mode == HEX2_SPEC_EAGLE3 || draft_model)) {
        fprintf(stderr, "--spec eagle3 / --draft-model is currently supported on --backend npu only (requires DSP hidden-state tap)\n");
        return 1;
    }
    /* Reserve the original stdout for JSON before any library initialization.
     * This also catches diagnostics from FastRPC and other linked code. */
    FILE *reply = NULL;
    if (server) {
        int fd = dup(STDOUT_FILENO);
        if (fd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0 || !(reply = fdopen(fd, "w"))) {
            perror("stdio server setup");
            return 1;
        }
        setvbuf(stdout, NULL, _IONBF, 0);
    }
    const char *hex2_path = argv[1];
    const char *gguf_path = argv[2];
    const char *ppl_path = getenv("HEX2_PPL");
    const char *prompt_path = getenv("HEX2_PROMPT_IDS");
    const char *dump_env = server ? NULL : getenv("HEX2_DUMP_PC");
    if (!server && !asr_wav && !ppl_path && !prompt_path) {
        fprintf(stderr, "Set HEX2_PROMPT_IDS=<llama-tokenize --ids output> (or HEX2_PPL=<ids.txt>, or --asr <file.wav>)\n");
        return 1;
    }

    if (use_gpu) {
        printf("=== HexEngine v2 (Adreno X2-90 Vulkan dp4acc + 18C SME LM head) ===\n");
    } else {
        printf("=== HexEngine v2 (CDSP layer VM + CPU co-streaming + 18C SME LM head) ===\n");
        rpcmem_init();
        struct remote_rpc_control_unsigned_module umod = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
        (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod));
    }

    double t_ld = now_s();
    const int hfd = open(hex2_path, O_RDONLY);
    struct stat stt;
    if (hfd < 0 || fstat(hfd, &stt) != 0) { perror("open hex2"); if (hfd >= 0) close(hfd); return 1; }
    const uint8_t *file = (const uint8_t *)mmap(NULL, (size_t)stt.st_size, PROT_READ, MAP_PRIVATE, hfd, 0);
    if (!use_gpu) close(hfd);
    if (file == MAP_FAILED) { perror("mmap hex2"); if (use_gpu) close(hfd); return 1; }
    const hex2_header_t *hdr = (const hex2_header_t *)file;
    if ((uint64_t)stt.st_size < sizeof(*hdr) || hdr->magic != HEX2_MAGIC || hdr->version != HEX2_VERSION ||
        hdr->vocab_off + hdr->vocab_bytes > (uint64_t)stt.st_size ||
        (hdr->ext_off != 0U && ((hdr->ext_off & 63U) != 0U ||
         (uint64_t)hdr->ext_off + sizeof(hex2_ext_hdr_t) > (uint64_t)stt.st_size))) {
        fprintf(stderr, "Bad HEX2 file (need version %u; recompile with tools/hex2_compile.py)\n", HEX2_VERSION);
        return 1;
    }
    if (!hdr->n_layers || hdr->n_layers > HEX2_MAX_LAYERS || !hdr->n_kv_heads ||
        (hdr->head_dim != 64 && hdr->head_dim != 128) || !hdr->n_heads || hdr->n_heads % hdr->n_kv_heads ||
        hdr->n_heads > 8192U / hdr->head_dim || (hdr->n_kv_heads * hdr->head_dim) % 128U) {
        fprintf(stderr, "Invalid attention dimensions\n");
        return 1;
    }
    const int is_asr = ((hdr->runtime_flags & HEX2_HDR_ASR) != 0U && hdr->ext_off != 0U);
    const hex2_ext_hdr_t *fext = hdr->ext_off ? (const hex2_ext_hdr_t *)(file + hdr->ext_off) : NULL;
    if (is_asr && (!ctx_explicit || ctx_len > hdr->max_seq)) ctx_len = hdr->max_seq;
    hex2_header_t runtime = *hdr;
    runtime.max_seq = ctx_len;
    runtime.runtime_flags = (runtime.runtime_flags & ~3U) | (kv_fmt & 3U);
    hdr = &runtime;
    const uint32_t dim = hdr->dim, ffn = hdr->ffn_dim, V = hdr->vocab_size;

    /* The host keeps SEG_VOCAB (LM head + scales, plus embeddings for models up to 2 GiB) in huge-page backed memory.
     * For very large vocab segments (> 2 GiB), zero-copy mmap the FP16 embeddings directly from the .hex2 file
     * with MADV_RANDOM to avoid wasted 128 KiB sequential readahead per embedding lookup. */
    const size_t huge = 2U * 1024U * 1024U;
    const int vocab_mmap_emb = (!is_asr && hdr->vocab_bytes > 2048ULL * 1024U * 1024U &&
                                hdr->vocab_emb_off > 0ULL && hdr->vocab_emb_off <= hdr->vocab_bytes &&
                                (uint64_t)hdr->vocab_scales_off + (uint64_t)hdr->vocab_rows * sizeof(float) <= hdr->vocab_emb_off);
    if (vocab_mmap_emb && hdr->vocab_bytes > hdr->vocab_emb_off) {
        const long pg_raw = sysconf(_SC_PAGESIZE);
        const uintptr_t pg = (pg_raw > 0) ? (uintptr_t)pg_raw : 4096U;
        const uintptr_t emb_start = (uintptr_t)(file + hdr->vocab_off + hdr->vocab_emb_off);
        const uintptr_t emb_aligned = emb_start & ~(pg - 1U);
        const size_t emb_len = (size_t)(hdr->vocab_bytes - hdr->vocab_emb_off) + (size_t)(emb_start - emb_aligned);
        (void)madvise((void *)emb_aligned, emb_len, MADV_RANDOM);
    }
    const size_t vocab_copy_bytes = vocab_mmap_emb ? (size_t)hdr->vocab_emb_off : (size_t)hdr->vocab_bytes;
    const size_t vb = (vocab_copy_bytes + huge - 1U) & ~(huge - 1U);
    uint8_t *seg_vocab = (uint8_t *)aligned_alloc(huge, vb);
    if (!seg_vocab) { fprintf(stderr, "vocab alloc failed\n"); if (use_gpu) close(hfd); return 1; }
    (void)madvise(seg_vocab, vb, MADV_HUGEPAGE);
    memcpy(seg_vocab, file + hdr->vocab_off, vocab_copy_bytes);

    const int skip_gguf = use_gpu && (!strcmp(gguf_path, "none") || !strcmp(gguf_path, "-"));
    hex2_gguf_t gguf;
    memset(&gguf, 0, sizeof(gguf));
    int has_gguf = 0;
    if (!skip_gguf) {
        char gerr[256];
        if (hex2_gguf_open(gguf_path, &gguf, gerr, sizeof(gerr)) != 0) {
            fprintf(stderr, "cannot read GGUF: %s\n", gerr);
            if (use_gpu) close(hfd);
            return 1;
        }
        has_gguf = 1;
    }

    const int is_moe = ((hdr->runtime_flags & HEX2_HDR_MOE) != 0U && hdr->ext_off != 0U);
    uint32_t R = 0U;
    uint32_t *f_dsp = NULL;
    engine_t E;
    memset(&E, 0, sizeof(E));
    E.use_gpu = use_gpu;
    E.dsp.vk_fd = use_gpu ? hfd : -1;
    hex2_thermal_init(&E.dsp.thermal);
    int rc = 0;

    if (use_gpu) {
        if (is_asr || asr_wav || is_moe || dump_env) {
            fprintf(stderr, "--backend gpu currently supports dense decoder models only (not --asr, MoE, or HEX2_DUMP_PC)\n");
            engine_close(&E);
            return 1;
        }
        const hex2_vm_inst_t *finsts = (const hex2_vm_inst_t *)(file + hdr->manifest_off);
        hex2_vk_ext_cfg_t vk_ext;
        memset(&vk_ext, 0, sizeof(vk_ext));
        uint32_t n_swa = 0U;
        if (fext && fext->magic == HEX2_EXT_MAGIC) {
            vk_ext.post_norm_eps = fext->post_norm_eps;
            if (fext->sliding_window > 0U) {
                for (uint32_t pc = 0; pc < hdr->n_instructions; ++pc) {
                    const hex2_vm_inst_t *ins = &finsts[pc];
                    if (ins->op == HEX2_OP_ATTENTION && (ins->flags & HEX2_ATT_SWA) &&
                        ins->layer < HEX2_MAX_LAYERS) {
                        vk_ext.sliding_window[ins->layer] = fext->sliding_window;
                        n_swa++;
                    }
                }
            }
        }
        if (hex2_vk_init_ext(&E.dsp.vk, hdr, finsts, hdr->n_instructions,
                             file + hdr->sram_off, (size_t)hdr->sram_bytes,
                             E.dsp.vk_fd, hdr->tiles_off, hdr->tiles_bytes,
                             ctx_len, kv_fmt, &vk_ext) != 0) {
            fprintf(stderr, "hex2_vk_init_ext failed\n");
            engine_close(&E);
            return 1;
        }
        const size_t io_bytes = ((size_t)HEX2_MAX_TOKENS * dim * sizeof(float) + 63U) & ~(size_t)63U;
        E.dsp.vk_in  = (float *)aligned_alloc(64, io_bytes);
        E.dsp.vk_out = (float *)aligned_alloc(64, io_bytes);
        if (!E.dsp.vk_in || !E.dsp.vk_out) {
            fprintf(stderr, "GPU host staging buffer allocation failed\n");
            engine_close(&E);
            return 1;
        }
        E.dsp.hdr = hdr;
        E.dsp.m_cap = HEX2_MAX_TOKENS;
        E.dsp.pf_cap = HEX2_MAX_TOKENS;
        E.dsp.pf_min = 1U;
        hex2_vk_info_t vki;
        hex2_vk_get_info(E.dsp.vk, &vki);
        printf("  Loaded %s in %.2fs | %uL D=%u FFN=%u H=%u/%u hd=%u V=%u", hex2_path, now_s() - t_ld,
               hdr->n_layers, dim, ffn, hdr->n_heads, hdr->n_kv_heads, hdr->head_dim, V);
        if (n_swa) printf(" | hybrid SWA=%u (%u/%uL)", fext->sliding_window, n_swa, hdr->n_layers);
        if (fext && fext->magic == HEX2_EXT_MAGIC && fext->final_logit_softcap > 0.0f)
            printf(" | softcap=%.1f", fext->final_logit_softcap);
        printf("\n");
        printf("  Adreno X2-90 Vulkan dp4acc (%s, sg=%u, dp4a=%s) | weights %.1f MiB (%u chunks) | KV %s %.1f MiB (%u chunks, ctx=%u)\n",
               vki.device_name, vki.subgroup_size, vki.dp4a_ext_enabled ? "on" : "off",
               vki.total_weight_bytes / 1048576.0, vki.n_weight_chunks,
               kv_fmt_name(kv_fmt), vki.total_kv_bytes / 1048576.0, vki.n_kv_chunks, ctx_len);
        printf("  Host LM head %.1f MiB (%s) | embeddings %.1f MiB (%s)\n",
               vocab_copy_bytes / 1048576.0, vocab_mmap_emb ? "hugepage" : "hugepage+emb",
               (hdr->vocab_bytes - hdr->vocab_emb_off) / 1048576.0,
               vocab_mmap_emb ? "zero-copy mmap" : "copied");
    } else {
        /* CPU co-streaming split (dense models), MoE Regime 1/2, or ASR */
        const int no_split = is_moe || is_asr;
        const char *frac_env = getenv("HEX2_CPU_FRAC");
        const double frac = no_split ? 0.0 : (frac_env ? atof(frac_env) : HEX2_CPU_FRAC_DEFAULT);
        long r_l = no_split ? 0L : (lround(frac * (double)ffn / 256.0) * 256L);
        if (r_l < 0) r_l = 0;
        if (!no_split && r_l > (long)ffn - 256L) r_l = (long)ffn - 256L;
        R = (uint32_t)r_l;
        if (dump_env && R) { fprintf(stderr, "HEX2_DUMP_PC needs HEX2_CPU_FRAC=0\n"); return 1; }
        f_dsp = (uint32_t *)malloc(hdr->n_layers * sizeof(uint32_t));
        for (uint32_t l = 0; l < hdr->n_layers; ++l) f_dsp[l] = ffn - R;

        const char *pff_env = getenv("HEX2_PF_FULL");
        const uint64_t kv_ws = HEX2_WORK_KV_OFF + kv_size(hdr, ctx_len, kv_fmt);
        const int pf_full = no_split ? 0 : (pff_env ? atoi(pff_env) != 0 : hdr->tiles_bytes + kv_ws <= 3ULL * 1024 * 1024 * 1024);

        int moe_offload = 0;
        if (is_moe) {
            const char *moe_cpu_env = getenv("HEX2_MOE_CPU");
            if (moe_cpu_env) {
                moe_offload = atoi(moe_cpu_env) != 0;
            } else {
                /* Auto Regime 2 when total weights + KV exceed unsigned PD VA budget */
                const uint64_t est = hdr->tiles_bytes + hdr->sram_bytes + hdr->manifest_bytes + kv_ws;
                moe_offload = (est > HEX2_PD_BYTES);
            }
            if (dump_env && moe_offload) { fprintf(stderr, "HEX2_DUMP_PC needs Regime 1 (HEX2_MOE_CPU=0)\n"); return 1; }
            if (build_image(file, f_dsp, 0, moe_offload, ctx_len, kv_fmt, &E.im) != 0) {
                if (!moe_cpu_env && !moe_offload) {
                    fprintf(stderr, "  MoE Regime 1 did not fit DSP PD budget; falling back to Regime 2 (host-pinned experts)\n");
                    moe_offload = 1;
                    if (build_image(file, f_dsp, 0, 1, ctx_len, kv_fmt, &E.im) != 0) return 1;
                } else {
                    return 1;
                }
            }
            if (moe_offload && build_moe_cpu_share(gguf_path, &gguf, file, &E.share) != 0) { engine_close(&E); return 1; }
        } else {
            if (build_image(file, f_dsp, pf_full, 0, ctx_len, kv_fmt, &E.im) != 0) return 1;
            if (R && build_cpu_share(gguf_path, &gguf, hdr, f_dsp, &E.share) != 0) { engine_close(&E); return 1; }
        }
        uint64_t cpu_bytes = 0;
        for (uint32_t j = 0; j < E.share.n; ++j) {
            const hex2_cs_layer_t *L = &E.share.layers[j];
            const uint64_t per = (uint64_t)L->R * (hex2_q_row_size(L->type_gate, dim) + hex2_q_row_size(L->type_up, dim))
                               + (uint64_t)dim * hex2_q_row_size(L->type_down, L->R);
            cpu_bytes += (L->n_experts > 0U) ? (uint64_t)E.im.n_experts_used * per : per;
        }
        printf("  Loaded %s in %.2fs | %uL D=%u FFN=%u H=%u/%u hd=%u V=%u", hex2_path, now_s() - t_ld,
               hdr->n_layers, dim, ffn, hdr->n_heads, hdr->n_kv_heads, hdr->head_dim, V);
        if (is_moe)
            printf(" | MoE %uL E=%u K=%u ffn_exp=%u (%s)", E.im.n_moe_layers, E.im.n_experts,
                   E.im.n_experts_used, E.im.expert_ffn_dim, moe_offload ? "Regime 2: host-pinned GGUF" : "Regime 1: DSP-resident");
        printf("\n");
        if (is_moe) {
            printf("  MoE active weights/token: DSP %.1f MiB (%u arenas, %.1f MiB mapped) + CPU %.1f MiB | host LM head + emb %.1f MiB\n",
                   E.im.tile_bytes / 1048576.0, E.im.n, E.im.mapped_bytes / 1048576.0,
                   cpu_bytes / 1048576.0, hdr->vocab_bytes / 1048576.0);
        } else {
            printf("  Split: CPU owns %u/%u FFN neurons per layer (HEX2_CPU_FRAC=%.3f) | weights/token: DSP %.1f MiB (%u arenas) + CPU %.1f MiB (%.1f%%) | host LM head + emb %.1f MiB\n",
                   R, ffn, frac, E.im.tile_bytes / 1048576.0, E.im.n, cpu_bytes / 1048576.0,
                   100.0 * (double)cpu_bytes / (double)(cpu_bytes + E.im.tile_bytes), hdr->vocab_bytes / 1048576.0);
        }
        if (E.im.n_split)
            printf("  Prefill program: %s\n", E.im.pf_full ? "whole FFNs on the DSP (CPU neurons also mapped to the DSP)" : "co-streamed like decode");
        if (E.im.pf_full)
            printf("  DSP also maps the CPU's FFN neurons for prefill: +%.1f MiB\n", E.im.pf_extra / 1048576.0);

        E.work_bytes = HEX2_WORK_KV_OFF;
        E.work = (uint8_t *)rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)E.work_bytes);
        if (!E.work) { fprintf(stderr, "workspace alloc failed\n"); engine_close(&E); return 1; }
        memset(E.work, 0, (size_t)E.work_bytes);
        remote_handle64 h = 0;
        rc = hex2_open(hex2_URI "&_dom=cdsp", &h);
        if (rc != 0) { fprintf(stderr, "hex2_open failed 0x%x\n", rc); engine_close(&E); return 1; }
        E.opened = 1;
        E.dsp.h = h;
        hex2_arena_table_t *at = (hex2_arena_table_t *)(E.work + HEX2_WORK_ARENA_OFF);
        at->n = E.im.n;
        int map_rc = fastrpc_mmap(CDSP_DOMAIN_ID, rpcmem_to_fd(E.work), E.work, 0, (size_t)E.work_bytes, FASTRPC_MAP_FD_DELAYED);
        E.work_mapped = !map_rc;
        for (uint32_t a = 0; a < E.im.n && !map_rc; ++a) {
            at->a[a].fd = rpcmem_to_fd(E.im.base[a]);
            at->a[a].bytes = E.im.bytes[a];
            map_rc = fastrpc_mmap(CDSP_DOMAIN_ID, at->a[a].fd, E.im.base[a], 0, (size_t)E.im.bytes[a], FASTRPC_MAP_FD_DELAYED);
            if (!map_rc) E.weights_mapped++;
        }
        if (map_rc) { fprintf(stderr, "fastrpc_mmap failed 0x%x\n", map_rc); engine_close(&E); return 1; }
        if (map_kv(&E, hdr)) {
            fprintf(stderr, "KV allocation or mapping failed for --ctx %u (%s %.6f MiB)\n",
                    ctx_len, kv_fmt_name(kv_fmt), kv_size(hdr, ctx_len, kv_fmt) / 1048576.);
            engine_close(&E);
            return 1;
        }
        dc_clean_range(E.work, HEX2_WORK_IN_OFF);
        for (uint32_t a = 0; a < E.im.n; ++a) dc_clean_range(E.im.base[a], (size_t)E.im.bytes[a]);

        uint32 vtcm_granted = 0, caps = 0, pf_caps = 0;
        rc = hex2_init_session(h, rpcmem_to_fd(E.work), E.work_bytes, &vtcm_granted, &caps, &pf_caps);
        printf("  CDSP session rc=0x%x | VTCM %.2f MiB | SEG_SRAM %.1f KiB %s | max M=%u | KV: %s (%s) | ring %u x %u KiB\n",
               rc, vtcm_granted / 1048576.0, hdr->sram_bytes / 1024.0,
               (hdr->runtime_flags & HEX2_HDR_SRAM_STREAM) ? "streamed" : "pinned", caps & 0xFFU,
               kv_fmt_name(kv_fmt), (caps & 0x100U) ? "staged in VTCM" : "DMA64 tiled",
               (caps >> 12) & 0xFU, (caps >> 16) * 64U);
        if (pf_caps & 0xFFU)
            printf("  HMX prefill: max M=%u per step | KV %s | FP16 weight buffers 2 x %u KiB\n", pf_caps & 0xFFU,
                   (pf_caps & 0x100U) ? "staged in VTCM" : "DMA64 tiled", (pf_caps >> 16) * 64U);
        else
            printf("  HMX prefill: unavailable (%s)\n", !(pf_caps & 0x200U) ? "no HMX VTCM grant"
                   : (pf_caps & 0x400U) ? "program structure" : "VTCM layout does not fit");
        if (rc != 0) {
            if ((rc & 0xFF) == AEE_ENOMEMORY)
                fprintf(stderr, "init_session: out of DSP memory (image %.6f MiB + %s KV %.6f MiB + workspace 9 MiB). "
                        "Reduce --ctx, %sraise HEX2_CPU_FRAC.\n",
                        E.im.mapped_bytes / 1048576., kv_fmt_name(kv_fmt), kv_size(hdr, ctx_len, kv_fmt) / 1048576.,
                        kv_fmt == HEX2_KV_Q8_0 ? "use --kv-type q4, or " : "or ");
            engine_close(&E);
            return 1;
        }
        E.inited = 1;
        E.dsp.work = E.work;
        E.dsp.mb = (hex2_mbox_t *)(E.work + HEX2_WORK_MBOX_OFF);
        E.dsp.hdr = hdr;
        E.dsp.m_cap = caps & 0xFFU;
        E.dsp.pf_cap = (dim * 4U * (pf_caps & 0xFFU) <= HEX2_WORK_ROWS_BYTES) ? (pf_caps & 0xFFU) : 0U;
        E.dsp.pf_no_cpu = E.im.pf_full;
        {
            const char *pm = getenv("HEX2_PF_MIN_M");
            E.dsp.pf_min = pm ? (uint32_t)atoi(pm) : HEX2_PF_MIN_M_DEFAULT;
            if (E.dsp.pf_min < 2U) E.dsp.pf_min = 2U;
            if (getenv("HEX2_PREFILL") && atoi(getenv("HEX2_PREFILL")) == 0) E.dsp.pf_cap = 0U;
        }
    }
    dsp_t *dsp = &E.dsp;

    dsp->emb = vocab_mmap_emb
        ? (const __fp16 *)(file + hdr->vocab_off + hdr->vocab_emb_off)
        : (const __fp16 *)(seg_vocab + hdr->vocab_emb_off);
    if (is_asr && fext) {
        if (fext->vocab_pos_off) dsp->asr_pos_enc = (const float *)(seg_vocab + fext->vocab_pos_off);
        if (fext->vocab_emb_norm_w_off) dsp->asr_emb_nw = (const float *)(seg_vocab + fext->vocab_emb_norm_w_off);
        if (fext->vocab_emb_norm_b_off) dsp->asr_emb_nb = (const float *)(seg_vocab + fext->vocab_emb_norm_b_off);
    }
    const char *th_env = getenv("HEX2_SME_THREADS");

    lm_head_t lm = {0};
    lm.dim = dim;
    lm.V = V;
    lm.V64 = V & ~63U;
    lm.threads = th_env ? atoi(th_env) : 18;
    lm.b8 = (const int8_t *)seg_vocab;
    lm.s8 = (const float *)(seg_vocab + hdr->vocab_scales_off);
    lm.output_mult = (fext && fext->magic == HEX2_EXT_MAGIC && fext->output_multiplier > 0.0f)
                   ? fext->output_multiplier : 1.0f;
    lm.softcap     = (fext && fext->magic == HEX2_EXT_MAGIC && fext->final_logit_softcap > 0.0f)
                   ? fext->final_logit_softcap : 0.0f;
    if (is_asr && fext && fext->vocab_bias_off) lm.bias = (const float *)(seg_vocab + fext->vocab_bias_off);
    lm.a_raw = aligned_alloc(64, 2U * dim);
    lm.a_pk = aligned_alloc(64, 16U * dim);
    lm.residual = aligned_alloc(64, dim * sizeof(float));
    lm.c = aligned_alloc(64, ((2U * hdr->vocab_rows * sizeof(int32_t)) + 63U) & ~(size_t)63U);

    if (!lm.a_raw || !lm.a_pk || !lm.residual || !lm.c) {
        fprintf(stderr, "LM head allocation failed\n");
        lm_free(&lm);
        engine_close(&E);
        return 1;
    }
    const char *lm_env = getenv("HEX2_LM_MODE");
    lm.mode = (is_asr || (lm_env && strcmp(lm_env, "int8") == 0)) ? 0 : 3;
    lm.verify = getenv("HEX2_LM_VERIFY") != NULL;
    if (lm.mode == 3 || lm.verify) {
        double tb = now_s();
        lm.sk = hex2_lmsk_build(lm.b8, lm.s8, (int)dim, (int)V, 128, SKETCH_TOP_K);
        if (!lm.sk) {
            fprintf(stderr, "sketch LM head build failed\n");
            lm_free(&lm);
            engine_close(&E);
            return 1;
        }
        printf("  Built sketch LM head in %.2fs (%.1f MiB; exact channels and rescoring read the INT8 head in place) | "
               "LM mode: %s%s\n", now_s() - tb, hex2_lmsk_bytes(lm.sk) / 1048576.0,
               lm.mode ? "sketch scan + exact two-row INT8 rescoring" : "INT8 SME",
               lm.verify ? " + VERIFY vs full INT8" : "");
    }
    /* after the LM-head builds: the co-stream pins this thread, and threads it creates inherit that */
    int cs_threads = 0;
    if (R || E.im.moe_offload) {
        const char *th = getenv("HEX2_CPU_THREADS");
        cs_threads = th ? atoi(th) : HEX2_CPU_THREADS_DEFAULT;
        int cores[18];
        int nc = parse_cores(getenv("HEX2_CPU_CORES"), cores, 18);
        if (nc == 0) {
            /* main thread on cpu6, then its Prime cluster, the Perf cluster without cpu0, the other Prime
             * cluster. cpu0 takes most IRQs and per-CPU kernel work: a spinning worker pinned there is
             * preempted now and then, and every layer waits for it. */
            for (int c = 6; c < 12; ++c) cores[nc++] = c;
            for (int c = 1; c < 6; ++c) cores[nc++] = c;
            for (int c = 12; c < 18; ++c) cores[nc++] = c;
        }
        if (cs_threads < 1) cs_threads = 1;
        if (cs_threads > nc) cs_threads = nc;
        int pin[18];
        for (int t = 0; t < cs_threads; ++t) pin[t] = cores[t];
        /* the main thread runs LM-head slice 0 on its co-stream core: the SME pool's workers take the other cores */
        hex2_sme_set_main_cpu(pin[0]);
        /* Multi-token steps that co-stream (prefill without a full-FFN DSP program) run i8mm GEMM tiles on
         * HEX2_CPU_GEMM=<n> threads (n includes the main thread; 0 or 1 = per-row workers): the main thread
         * on its core plus workers on HEX2_CPU_GEMM_CORES (default HEX2_CPU_GEMM_CORES_DEFAULT). */
        int gcores[18];
        int ngc = parse_cores(getenv("HEX2_CPU_GEMM_CORES"), gcores, 18);
        if (ngc == 0) ngc = parse_cores(HEX2_CPU_GEMM_CORES_DEFAULT, gcores, 18);
        int gw = 0;
        for (int i = 0; i < ngc; ++i) if (gcores[i] != pin[0]) gcores[gw++] = gcores[i]; /* main is thread 0 */
        const char *g_env = getenv("HEX2_CPU_GEMM");
        int gemm_threads = (E.im.moe_offload || (dsp->pf_cap && dsp->pf_no_cpu)) ? 0 : g_env ? atoi(g_env) : gw + 1;
        if (gemm_threads > gw + 1) gemm_threads = gw + 1;
        dsp->cs = hex2_cs_create((uint32_t)cs_threads, pin, dim, dsp->pf_cap > dsp->m_cap ? dsp->pf_cap : dsp->m_cap,
                                 (uint32_t)(gemm_threads > 0 ? gemm_threads : 0), gcores,
                                 E.share.layers, E.share.n, dsp->mb,
                                 (const float *)(E.work + HEX2_WORK_EXP_OFF), (float *)(E.work + HEX2_WORK_PART_OFF));
        if (!dsp->cs) { engine_close(&E); return 1; }
        printf("  CPU co-stream: %d threads on cpus", cs_threads);
        for (int t = 0; t < cs_threads; ++t) printf("%s%d", t ? "," : " ", pin[t]);
        printf(" | %u split layers, 2 syncs each", E.share.n);
        if (gemm_threads > 1) {
            printf(" | M>1 GEMM: %d threads on cpus %d", gemm_threads, pin[0]);
            for (int t = 0; t < gemm_threads - 1; ++t) printf(",%d", gcores[t]);
        }
        printf("\n");
    }

    hex2_eagle3_t *eagle3 = NULL;
    if (draft_model) {
        if (is_asr || asr_wav) {
            fprintf(stderr, "--draft-model (EAGLE-3) is not supported with ASR models\n");
            lm_free(&lm);
            engine_close(&E);
            if (has_gguf) hex2_gguf_free(&gguf);
            free(f_dsp);
            free(seg_vocab);
            munmap((void *)file, (size_t)stt.st_size);
            return 1;
        }
        double te = now_s();
        eagle3 = hex2_eagle3_open(draft_model, dsp->emb, lm.V, hdr->max_seq);
        if (!eagle3) {
            fprintf(stderr, "Failed to open EAGLE-3 draft model: %s\n", draft_model);
            lm_free(&lm);
            engine_close(&E);
            if (has_gguf) hex2_gguf_free(&gguf);
            free(f_dsp);
            free(seg_vocab);
            munmap((void *)file, (size_t)stt.st_size);
            return 1;
        }
        hex2_eagle3_info_t e3i;
        hex2_eagle3_info(eagle3, &e3i);
        uint32_t tap[3] = { e3i.tap_layers[0], e3i.tap_layers[1], e3i.tap_layers[2] };
        if (!e3i.has_tap_layers_kv) hex2_eagle3_tap_layers(hdr->n_layers, tap);
        int tap_ok = (e3i.target_hidden_size == dim && e3i.hidden_size == dim);
        for (int i = 0; i < 3 && tap_ok; ++i)
            if (tap[i] >= hdr->n_layers) tap_ok = 0;
        if (!tap_ok) {
            fprintf(stderr, "EAGLE-3 draft model mismatch: draft ths=%u dim=%u tap=[%u,%u,%u] vs target dim=%u n_layers=%u\n",
                    e3i.target_hidden_size, e3i.hidden_size,
                    tap[0], tap[1], tap[2],
                    dim, hdr->n_layers);
            hex2_eagle3_free(eagle3);
            lm_free(&lm);
            engine_close(&E);
            if (has_gguf) hex2_gguf_free(&gguf);
            free(f_dsp);
            free(seg_vocab);
            munmap((void *)file, (size_t)stt.st_size);
            return 1;
        }
        dsp->n_taps = 3U;
        for (int i = 0; i < 3; ++i) dsp->tap_layers[i] = tap[i];
        printf("  Loaded EAGLE-3 draft %s in %.2fs | D=%u FFN=%u draft_V=%u tap=[%u,%u,%u] | %d CPU thr\n",
               draft_model, now_s() - te, e3i.hidden_size, e3i.ffn_size, e3i.draft_vocab,
               tap[0], tap[1], tap[2], e3i.n_threads);
    }

    if (asr_wav) {
        if (!is_asr || !fext || !has_gguf) {
            fprintf(stderr, "--asr requires an ASR .hex2 model (HEX2_HDR_ASR) and GGUF\n");
            rc = 1;
        } else {
            rc = run_asr(dsp, &lm, &gguf, gguf_path, asr_wav, asr_lang,
                         req.max_tokens > 33 ? req.max_tokens : 256, fext);
        }
        hex2_eagle3_free(eagle3);
        engine_close(&E);
        lm_free(&lm);
        if (has_gguf) hex2_gguf_free(&gguf);
        free(f_dsp);
        free(seg_vocab);
        munmap((void *)file, (size_t)stt.st_size);
        return rc;
    }
    if (server) {
        rc = stdio_server(dsp, &lm, eagle3, &req, reply);
        hex2_eagle3_free(eagle3);
        engine_close(&E);
        fclose(reply);
        lm_free(&lm);
        if (has_gguf) hex2_gguf_free(&gguf);
        free(f_dsp);
        free(seg_vocab);
        munmap((void *)file, (size_t)stt.st_size);
        return rc;
    }
    if (ppl_path) {
        const char *ctx_env = getenv("HEX2_PPL_CTX");
        const char *nch_env = getenv("HEX2_PPL_CHUNKS");
        const char *ppf_env = getenv("HEX2_PPL_PREFILL");
        rc = run_ppl(dsp, &lm, ppl_path, ctx_env ? atoi(ctx_env) : 512, nch_env ? atoi(nch_env) : 0,
                     ppf_env && atoi(ppf_env) != 0);
        hex2_eagle3_free(eagle3);
        engine_close(&E);
        lm_free(&lm);
        if (has_gguf) hex2_gguf_free(&gguf);
        free(f_dsp);
        free(seg_vocab);
        munmap((void *)file, (size_t)stt.st_size);
        return rc;
    }

    int n_prompt = 0;
    int *prompt = read_ids(prompt_path, &n_prompt);
    const char *bench_env = getenv("HEX2_BENCH_PP");
    const char *check_env = getenv("HEX2_PF_CHECK");
    if (prompt && (bench_env || check_env)) {
        /* the ids file may be a whole corpus: use its first N ids */
        const int n = atoi(bench_env ? bench_env : check_env);
        if (n < 1 || n > n_prompt || n > (int)hdr->max_seq) {
            fprintf(stderr, "need 1 <= N <= min(%d ids, max_seq %u)\n", n_prompt, hdr->max_seq);
            hex2_eagle3_free(eagle3);
            engine_close(&E);
            return 1;
        }
        for (int i = 0; i < n; ++i)
            if (prompt[i] < 0 || (uint32_t)prompt[i] >= V) {
                fprintf(stderr, "prompt id %d out of range\n", prompt[i]);
                hex2_eagle3_free(eagle3);
                engine_close(&E);
                return 1;
            }
        rc = bench_env ? run_bench_pp(dsp, &lm, prompt, n) : run_pf_check(dsp, &lm, prompt, n);
        free(prompt);
        hex2_eagle3_free(eagle3);
        lm_free(&lm);
        engine_close(&E);
        return rc;
    }
    if (!prompt || n_prompt < 1 || (uint32_t)n_prompt >= hdr->max_seq ||
        (uint32_t)req.max_tokens > hdr->max_seq - (uint32_t)n_prompt) {
        fprintf(stderr, "bad prompt ids in %s (%d ids, max_seq %u)\n", prompt_path, n_prompt, hdr->max_seq);
        hex2_eagle3_free(eagle3);
        engine_close(&E);
        return 1;
    }
    for (int i = 0; i < n_prompt; ++i) {
        if (prompt[i] < 0 || (uint32_t)prompt[i] >= V) {
            fprintf(stderr, "prompt id %d out of range\n", prompt[i]);
            hex2_eagle3_free(eagle3);
            engine_close(&E);
            return 1;
        }
    }

    if (dump_env) {
        uint64 qt = 0;
        /* HEX2_DUMP_PREFILL=1: dump from an HMX prefill step (FP16 tile results are converted to FP32 rows) */
        const int pf = getenv("HEX2_DUMP_PREFILL") && dsp->pf_cap;
        const uint32_t cap = pf ? dsp->pf_cap : dsp->m_cap;
        const uint32_t m = (uint32_t)n_prompt < cap ? (uint32_t)n_prompt : cap;
        if (!pf) dsp->pf_min = 0xFFFFFFFFU;
        else dsp->pf_min = 2U;
        rc = dsp_step(dsp, prompt, m, 0U, HEX2_STEP_DUMP, (uint32_t)atoi(dump_env), &qt);
        const hex2_step_desc_t *st = step_desc(dsp);
        const hex2_header_t *ih = (const hex2_header_t *)E.im.base[0];
        const hex2_vm_inst_t *prog = (const hex2_vm_inst_t *)((const uint8_t *)E.im.base[0] + ih->manifest_off);
        const hex2_vm_inst_t *ins = prog + st->dump_pc;
        uint32_t width = ins->op == HEX2_OP_MATMUL ? ins->n : ins->op == HEX2_OP_SWIGLU ? ins->n
                       : ins->op == HEX2_OP_EXPERT_FFN ? ins->k
                       : ins->op == HEX2_OP_ATTENTION ? hdr->n_heads * hdr->head_dim : dim;
        printf("  dump pc=%u op=%u M=%u width=%u rc=0x%x (%.3f ms)\n", st->dump_pc, ins->op, m, width, rc, qt * 1e3 / QTIMER_HZ);
        const uint32_t pc = st->dump_pc;
        const int tiles = pf && ((ins->op == HEX2_OP_RMSNORM && !(ins->flags & 1U)) || ins->op == HEX2_OP_SWIGLU ||
                                 ins->op == HEX2_OP_ATTENTION ||
                                 (ins->op == HEX2_OP_MATMUL && prog[pc + 1U].op == HEX2_OP_SWIGLU) ||
                                 (ins->op == HEX2_OP_MATMUL && prog[pc + 1U].op == HEX2_OP_MATMUL && prog[pc + 2U].op == HEX2_OP_SWIGLU));
        if (tiles) {
            /* FP16 activation tiles [mt][width/32][p][k][m&1] -> FP32 rows */
            const __fp16 *t = (const __fp16 *)(E.work + HEX2_WORK_OUT_OFF);
            float *rows = (float *)malloc((size_t)m * width * 4U);
            for (uint32_t r = 0; r < m; ++r)
                for (uint32_t k = 0; k < width; ++k)
                    rows[(size_t)r * width + k] = (float)t[(((size_t)(r / 32U) * (width / 32U) + k / 32U) * 1024U) +
                                                              ((r % 32U) / 2U) * 64U + 2U * (k % 32U) + (r & 1U)];
            write_file("/tmp/hex2_dump_out.bin", rows, (size_t)m * width * 4U);
            free(rows);
            hex2_eagle3_free(eagle3);
            engine_close(&E);
            return rc;
        }
        write_file("/tmp/hex2_dump_out.bin", E.work + HEX2_WORK_OUT_OFF, m * width * 4U);
        if (pf) { hex2_eagle3_free(eagle3); engine_close(&E); return rc; }
        write_file("/tmp/hex2_dump_aq.bin", E.work + HEX2_WORK_OUT_OFF + 1024U * 1024U, hdr->max_k);
        write_file("/tmp/hex2_dump_as.bin", E.work + HEX2_WORK_OUT_OFF + 1536U * 1024U, hdr->max_k / 32U * 4U);
        hex2_eagle3_free(eagle3);
        engine_close(&E);
        return rc;
    }

    printf("\nPrompt (%d ids): ", n_prompt);
    if (has_gguf) {
        for (int i = 0; i < n_prompt; ++i) if ((uint32_t)prompt[i] < gguf.n_tokens) print_token(gguf.tokens[prompt[i]]);
    } else {
        printf("[ids only; no GGUF]");
    }
    printf("\n---\n");
    fflush(stdout);

    req.prompt = prompt;
    req.n_prompt = n_prompt;
    const char *error = generate(dsp, &lm, eagle3, &req, NULL, has_gguf ? &gguf : NULL);
    if (error) fprintf(stderr, "%s\n", error);
    free(prompt);
    hex2_eagle3_free(eagle3);
    lm_free(&lm);
    engine_close(&E);
    if (has_gguf) hex2_gguf_free(&gguf);
    free(f_dsp);
    free(seg_vocab);
    munmap((void *)file, (size_t)stt.st_size);
    return error != NULL;
}

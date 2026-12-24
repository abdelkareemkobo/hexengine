#define _GNU_SOURCE
/*
 * HexEngine v2 - Persistent ALL-18-Core Oryon Gen-3 512-bit ARM SME LM-Head Engine
 *
 * Persistent 18-thread pinned pool (cpu0-5 Perf + cpu6-17 Prime = all 3 clusters).
 * Workers sleep on a Linux futex while the Hexagon NPU runs the 16 layers, then
 * "pre-wake" shortly before the NPU is predicted to finish so the cores are already
 * spinning (no C-state exit / scheduler wake latency) when the hidden state lands.
 * Sketch workers retain local candidates for exact two-row rescoring.
 * Greedy calls reduce worker maxima without materializing exact pairs.
 */

#include "hex2_sampler.h"

#include <arm_neon.h>
#include <arm_sme.h>
#include <linux/futex.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define SME_MAX_THREADS 18

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* FUTEX_WAIT_BITSET takes an absolute monotonic deadline. One bit per
 * worker lets a small job leave the rest of the pool asleep. */
static void wait_epoch(uint32_t *epoch, uint32_t value, uint32_t bit, uint64_t deadline) {
    struct timespec ts = { (time_t)(deadline / 1000000000ULL), (long)(deadline % 1000000000ULL) };
    syscall(SYS_futex, epoch, FUTEX_WAIT_BITSET_PRIVATE, value, deadline ? &ts : NULL, NULL, bit);
}

void hex2_sme_pack_i8(const int8_t *src, int8_t *dst, int rows, int k) {
    const int k4 = k >> 2;
    const int rb = (rows + 15) >> 4;
    memset(dst, 0, (size_t)rb * (size_t)k4 * 64U);
    for (int b = 0; b < rb; ++b) {
        for (int ki = 0; ki < k4; ++ki) {
            int8_t *out = dst + ((size_t)b * (size_t)k4 + (size_t)ki) * 64U;
            for (int r = 0; r < 16; ++r) {
                int rr = b * 16 + r;
                if (rr < rows) memcpy(out + r * 4, src + (size_t)rr * (size_t)k + (size_t)ki * 4U, 4U);
            }
        }
    }
}

__attribute__((target("+sme"), noinline))
__arm_locally_streaming __arm_new("za")
static void sme_i8_range(const int8_t * __restrict A_p,
                         const int8_t * __restrict B_p,
                         int32_t * __restrict C,
                         int M, int K, int N, int n0, int n1) {
    const int k4 = K >> 2;
    const svbool_t pg = svptrue_b8();
    const svbool_t pg32 = svptrue_b32();
    const int m_blocks = (M + 15) >> 4;

    for (int nb = n0; nb < n1; nb += 64) {
        const int nt = (n1 - nb >= 64) ? 4 : ((n1 - nb) >> 4);
        const int8_t *b0 = B_p + (size_t)(nb >> 4) * (size_t)k4 * 64U;
        const int8_t *b1 = (nt > 1) ? b0 + (size_t)k4 * 64U : b0;
        const int8_t *b2 = (nt > 2) ? b1 + (size_t)k4 * 64U : b0;
        const int8_t *b3 = (nt > 3) ? b2 + (size_t)k4 * 64U : b0;

        for (int mb = 0; mb < m_blocks; ++mb) {
            const int8_t *a = A_p + (size_t)mb * (size_t)k4 * 64U;
            svzero_za();
            if (nt == 4) {
                for (int k = 0; k < k4; ++k) {
                    svint8_t va  = svld1_s8(pg, a  + (size_t)k * 64U);
                    svint8_t vb0 = svld1_s8(pg, b0 + (size_t)k * 64U);
                    svint8_t vb1 = svld1_s8(pg, b1 + (size_t)k * 64U);
                    svint8_t vb2 = svld1_s8(pg, b2 + (size_t)k * 64U);
                    svint8_t vb3 = svld1_s8(pg, b3 + (size_t)k * 64U);
                    svmopa_za32_s8_m(0, pg, pg, va, vb0);
                    svmopa_za32_s8_m(1, pg, pg, va, vb1);
                    svmopa_za32_s8_m(2, pg, pg, va, vb2);
                    svmopa_za32_s8_m(3, pg, pg, va, vb3);
                }
            } else {
                for (int k = 0; k < k4; ++k) {
                    svint8_t va = svld1_s8(pg, a + (size_t)k * 64U);
                    for (int t = 0; t < nt; ++t) {
                        const int8_t *bt = (t == 0) ? b0 : (t == 1) ? b1 : b2;
                        svint8_t vb = svld1_s8(pg, bt + (size_t)k * 64U);
                        if (t == 0) svmopa_za32_s8_m(0, pg, pg, va, vb);
                        else if (t == 1) svmopa_za32_s8_m(1, pg, pg, va, vb);
                        else svmopa_za32_s8_m(2, pg, pg, va, vb);
                    }
                }
            }
            const int mr = (M - mb * 16 < 16) ? (M - mb * 16) : 16;
            for (int r = 0; r < mr; ++r) {
                int32_t *crow = C + (size_t)(mb * 16 + r) * (size_t)N + nb;
                svst1_hor_za32(0, r, pg32, crow);
                if (nt > 1) svst1_hor_za32(1, r, pg32, crow + 16);
                if (nt > 2) svst1_hor_za32(2, r, pg32, crow + 32);
                if (nt > 3) svst1_hor_za32(3, r, pg32, crow + 48);
            }
        }
    }
}

typedef struct {
    int   id;
    float val;
    char  pad[56];
} sme_best_t;

/* ---------------------------------------------------------------------------------------------
 * Mode 3: rotated 2-bit sketch LM head + fused per-thread top-k + exact INT8 rescoring.
 *
 * Coarse score of row v (tools/hex2_lm_sketch_study.py picks this design on real hidden states):
 *   - the LMSK_EXACT_CH channels with the largest |h| are taken out of the activation and scored
 *     exactly (INT8 head column x INT8 activation; Qwen-style massive activations live there);
 *   - the rest is scored against the FWHT-128 rotated row quantized to 2 bits ({-3,-1,1,3} * delta,
 *     one FP32 scale per row). A nibble holds 2 rotated weights; the rotated activation is quantized
 *     to |a| <= 21 so each 16-entry nibble table (a0*L[c0] + a1*L[c1]) fits int8 exactly, and one
 *     vqtbl1q_s8 scores a nibble for 16 rows.
 * Each thread keeps the top-k_slice coarse scores of the 32-row blocks it scanned (its slice: chunks
 * claimed dynamically), rescores its best
 * LMSK_LOCAL_R with the exact INT8 dot and publishes all its candidates. The
 * caller then takes the global k_global-th largest coarse score and rescores the published
 * candidates at or above it that were not rescored yet (no barrier between workers: a spinning
 * barrier starves a worker that shares its core with the unpinned caller). The result equals the
 * full INT8 head's argmax (two INT8 activation rows, value = s8[v] * (a1*dot(W_v,q1) +
 * a2*dot(W_v,q2)), lowest id on ties; hex2_main.c lm_logit) whenever the exact winner ranks
 * < k_slice in its slice and < k_global overall by coarse score.
 *
 * The sketch keeps no INT8 copy of its own: exact channels and rescoring read the SME-packed INT8 head
 * B8 ([ceil(N/16)][K/4][16 rows][4], SEG_VOCAB) in place. A channel of a 16-row block is 16 bytes of
 * one 64-byte line (one table lookup); a row is 4 bytes of each of K/4 consecutive lines.
 * ------------------------------------------------------------------------------------------- */
#define LMSK_LOCAL_R 16    /* candidates per slice rescored by the worker itself */
#define LMSK_EXACT_CH 8
#define LMSK_AMAX 21
#define LMSK_CHUNK_PRIME 8U /* 32-row blocks per scan claim on Prime cores (cpu6-17) */
#define LMSK_CHUNK_PERF  4U /* 32-row blocks per scan claim on Perf cores (cpu0-5) */
#define LMSK_CHUNK_TAIL  2U /* tapered claim size near the end of the vocabulary */
#define LMSK_HUGEPAGE_BYTES (2U * 1024U * 1024U)

struct hex2_lmsk {
    int K, N, k_slice, k_global;
    int G;                 /* nibbles per row = K / 2 */
    int nblk, npad;        /* 32-row blocks = ceil(N / 32); npad = nblk * 32 */
    uint8_t *codes;        /* [nblk][G][16]: byte j = lo nibble row 32b+j | hi nibble row 32b+16+j */
    float *alpha;          /* [npad] per-row 2-bit step delta * s8 (0 for padding rows) */
    float *s8p;            /* [npad] exact INT8 per-row scales (0 for padding rows) */
    const int8_t *B8;      /* SME-packed exact INT8 head, >= npad rows (pad rows are zero) */
    int8_t *tab;           /* [G][16] per-call nibble tables */
    float *hrot;           /* [K] per-call rotated activation without the exact channels */
    /* per call */
    const int8_t *a_raw;   /* [2][K]: q1, residual q2 (h ~= a_scale[0]*q1 + a_scale[1]*q2) */
    float a_scale[2];
    int ex_ch[LMSK_EXACT_CH];
    int8_t ex_a[LMSK_EXACT_CH];
    uint8_t ex_idx[LMSK_EXACT_CH][16]; /* table indices of channel ex_ch[j] in a 64-byte B8 line: 4r + ex_ch[j] % 4 */
    float ex_ratio;        /* exact-part units (s8 * a_scale) over sketch units (alpha * lut_scale) */
    int pub_n[SME_MAX_THREADS], pub_r[SME_MAX_THREADS];   /* per slice: candidates, of which the first pub_r rescored */
    int capacity;          /* max(k_slice,k_global), rounded to whole cache lines */
    float *pub_v;          /* [threads][2*capacity] local quickselect and publication */
    int *pub_id;
    float *all;            /* caller scratch for the global threshold */
    /* second phase: the global top-k_global candidates no slice rescored, sorted by id (candidates of
     * one 16-row B8 block are read together), claimed by all threads in chunks of 4 */
    _Alignas(64) volatile uint32_t claim;  /* next 32-row block to scan */
    _Alignas(64) volatile uint32_t x_claim;
    _Alignas(64) int *x_ids;
    int x_n;
    _Alignas(64) sme_best_t x_best[SME_MAX_THREADS];
    /* Sampling only. Slice prefixes and extra claims own disjoint slots. */
    int collect;
    hex2_logit_pair_t local[SME_MAX_THREADS][LMSK_LOCAL_R];
    hex2_logit_pair_t *pairs;
};

/* Quickselect: move the k largest of v[0..n) (ids alongside, if given) to the front; returns their minimum. */
static inline float lmsk_keep_topk(float *v, int *id, int n, int k) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const float p = v[(lo + hi) >> 1];
        const int pivot_id = id ? id[(lo + hi) >> 1] : 0;
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] > p || (id && v[i] == p && id[i] < pivot_id)) ++i;
            while (v[j] < p || (id && v[j] == p && id[j] > pivot_id)) --j;
            if (i <= j) {
                const float tv = v[i]; v[i] = v[j]; v[j] = tv;
                if (id) { const int ti = id[i]; id[i] = id[j]; id[j] = ti; }
                ++i; --j;
            }
        }
        if (k - 1 <= j) hi = j;
        else if (k - 1 >= i) lo = i;
        else break;
    }
    float m = v[0];
    for (int i = 1; i < k; ++i) m = fminf(m, v[i]);
    return m;
}

/* Integer dots of B8 rows v[0..n) (n <= 4, read in place: 4 bytes per 64-byte line, so n streams run
 * side by side) with both activation rows a[0..K), a[K..2K) */
static inline void b8_dot2(const int8_t *B8, const int8_t *a, int K, const int *v, int n, int32_t *d0, int32_t *d1) {
    const int k4 = K >> 2;
    const int8_t *base[4];
    for (int i = 0; i < 4; ++i) base[i] = B8 + (size_t)(v[i < n ? i : 0] >> 4) * (size_t)k4 * 64U + (size_t)(v[i < n ? i : 0] & 15) * 4U;
    int32x4_t c0[4], c1[4];
    for (int i = 0; i < 4; ++i) { c0[i] = vdupq_n_s32(0); c1[i] = vdupq_n_s32(0); }
    for (int ki = 0; ki < k4; ki += 4) {
        const int8x16_t q1 = vld1q_s8(a + 4 * ki), q2 = vld1q_s8(a + K + 4 * ki);
        for (int i = 0; i < 4; ++i) {
            if (i >= n) break;
            const int8_t *p = base[i] + (size_t)ki * 64U;
            int32x4_t w = vld1q_dup_s32((const int32_t *)p);
            w = vld1q_lane_s32((const int32_t *)(p + 64), w, 1);
            w = vld1q_lane_s32((const int32_t *)(p + 128), w, 2);
            w = vld1q_lane_s32((const int32_t *)(p + 192), w, 3);
            c0[i] = vdotq_s32(c0[i], vreinterpretq_s8_s32(w), q1);
            c1[i] = vdotq_s32(c1[i], vreinterpretq_s8_s32(w), q2);
        }
    }
    for (int i = 0; i < n; ++i) { d0[i] = vaddvq_s32(c0[i]); d1[i] = vaddvq_s32(c1[i]); }
}

/* Exact INT8-head logits of rows id[0..n) (same expression as hex2_main.c lm_logit); best (value,
 * lowest id) into out. */
static inline __attribute__((always_inline))
void lmsk_rescore(const hex2_lmsk_t *sk, const int *id, int n, sme_best_t *out, hex2_logit_pair_t *pairs) {
    int bi = -1;
    float bv = -INFINITY;
    for (int i0 = 0; i0 < n; i0 += 4) {
        const int nb = (n - i0 < 4) ? n - i0 : 4;
        int32_t c0[4], c1[4];
        b8_dot2(sk->B8, sk->a_raw, sk->K, id + i0, nb, c0, c1);
        for (int i = 0; i < nb; ++i) {
            const int v = id[i0 + i];
            const float x = sk->s8p[v] * (sk->a_scale[0] * (float)c0[i] + sk->a_scale[1] * (float)c1[i]);
            if (pairs) pairs[i0 + i] = (hex2_logit_pair_t){v, x};
            else if (x > bv || (x == bv && v < bi)) { bv = x; bi = v; }
        }
    }
    if (out) { out->id = bi; out->val = bv; }
}

static void lmsk_slice(hex2_lmsk_t *sk, int tid, int cpu, sme_best_t *out) {
    /* A single worker can claim the entire vocabulary. Keep enough rows
     * locally for a complete global shortlist even in that case. */
    const int k = sk->collect && sk->k_global > sk->k_slice ? sk->k_global : sk->k_slice;
    const int G = sk->G, N = sk->N, cap = 2 * k;
    const size_t offset = (size_t)tid * 2 * sk->capacity;
    int *bid = sk->pub_id + offset;
    float *bval = sk->pub_v + offset;
    int cnt = 0;
    float thr = -INFINITY;
    float sc[32];
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const float32x4_t ratio = vdupq_n_f32(sk->ex_ratio);
    /* Dynamic chunks with smaller Perf-core (cpu0-5) claims and tail tapering:
     * keeps Prime cores busy while preventing a cold Perf core waking from idle clocks
     * from stalling all 12 Prime cores at the end-of-scan barrier. */
    const uint32_t base_chunk = (cpu < 6) ? LMSK_CHUNK_PERF : LMSK_CHUNK_PRIME;
    const uint32_t nblk = (uint32_t)sk->nblk;
    for (int b = 0, b_end = 0;; ++b) {
        if (b >= b_end) {
            const uint32_t cur = __atomic_load_n(&sk->claim, __ATOMIC_RELAXED);
            if (cur >= nblk) break;
            const uint32_t rem = nblk - cur;
            uint32_t chunk = base_chunk;
            if (rem <= 64U) chunk = 1U;
            else if (rem <= 256U && chunk > LMSK_CHUNK_TAIL) chunk = LMSK_CHUNK_TAIL;
            b = (int)__atomic_fetch_add(&sk->claim, chunk, __ATOMIC_RELAXED);
            if (b >= sk->nblk) break;
            b_end = (b + (int)chunk < sk->nblk) ? b + (int)chunk : sk->nblk;
        }
        const uint8_t *w = sk->codes + (size_t)b * (size_t)G * 16U;
        int32x4_t c[8], e[8];
        for (int i = 0; i < 8; ++i) { c[i] = vdupq_n_s32(0); e[i] = vdupq_n_s32(0); }
        /* |table entry| <= 126, so 256 nibbles fit an int16 lane before widening */
        for (int g0 = 0; g0 < G; g0 += 256) {
            const int g1 = (G - g0 > 256) ? g0 + 256 : G;
            int16x8_t s0 = vdupq_n_s16(0), s1 = vdupq_n_s16(0), s2 = vdupq_n_s16(0), s3 = vdupq_n_s16(0);
            for (int g = g0; g < g1; ++g) {
                const uint8x16_t x = vld1q_u8(w + (size_t)g * 16U);
                const int8x16_t t = vld1q_s8(sk->tab + (size_t)g * 16U);
                const int8x16_t lo = vqtbl1q_s8(t, vandq_u8(x, m0f));
                const int8x16_t hi = vqtbl1q_s8(t, vshrq_n_u8(x, 4));
                s0 = vaddw_s8(s0, vget_low_s8(lo));
                s1 = vaddw_high_s8(s1, lo);
                s2 = vaddw_s8(s2, vget_low_s8(hi));
                s3 = vaddw_high_s8(s3, hi);
            }
            c[0] = vaddw_s16(c[0], vget_low_s16(s0)); c[1] = vaddw_high_s16(c[1], s0);
            c[2] = vaddw_s16(c[2], vget_low_s16(s1)); c[3] = vaddw_high_s16(c[3], s1);
            c[4] = vaddw_s16(c[4], vget_low_s16(s2)); c[5] = vaddw_high_s16(c[5], s2);
            c[6] = vaddw_s16(c[6], vget_low_s16(s3)); c[7] = vaddw_high_s16(c[7], s3);
        }
        /* exact channels from B8 in place (rows 32b..32b+15 in 16-row block 2b, the rest in 2b+1):
         * |q * a| <= 127 * 127 fits int16 */
        const size_t k4 = (size_t)sk->K >> 2;
        const int8_t *blk0 = sk->B8 + (size_t)(2 * b) * k4 * 64U, *blk1 = blk0 + k4 * 64U;
        for (int j = 0; j < LMSK_EXACT_CH; ++j) {
            const size_t lo = (size_t)(sk->ex_ch[j] >> 2) * 64U;
            const uint8x16_t ix = vld1q_u8(sk->ex_idx[j]);
            const int8x16_t x0 = vqtbl4q_s8(vld1q_s8_x4(blk0 + lo), ix), x1 = vqtbl4q_s8(vld1q_s8_x4(blk1 + lo), ix);
            const int8x16_t av = vdupq_n_s8(sk->ex_a[j]);
            const int16x8_t p0 = vmull_s8(vget_low_s8(x0), vget_low_s8(av)), p1 = vmull_high_s8(x0, av);
            const int16x8_t p2 = vmull_s8(vget_low_s8(x1), vget_low_s8(av)), p3 = vmull_high_s8(x1, av);
            e[0] = vaddw_s16(e[0], vget_low_s16(p0)); e[1] = vaddw_high_s16(e[1], p0);
            e[2] = vaddw_s16(e[2], vget_low_s16(p1)); e[3] = vaddw_high_s16(e[3], p1);
            e[4] = vaddw_s16(e[4], vget_low_s16(p2)); e[5] = vaddw_high_s16(e[5], p2);
            e[6] = vaddw_s16(e[6], vget_low_s16(p3)); e[7] = vaddw_high_s16(e[7], p3);
        }
        /* c[] holds rows 0-7 (s0), 8-15 (s1), 16-23 (s2), 24-31 (s3) in groups of 4, e[] rows 0-31 */
        const float *al = sk->alpha + (size_t)b * 32U;
        const float *s8 = sk->s8p + (size_t)b * 32U;
        const float32x4_t thrv = vdupq_n_f32(thr);
        float32x4_t f[8];
        uint32x4_t any = vdupq_n_u32(0);
        for (int i = 0; i < 8; ++i) {
            f[i] = vaddq_f32(vmulq_f32(vcvtq_f32_s32(c[i]), vld1q_f32(al + 4 * i)),
                             vmulq_f32(vcvtq_f32_s32(e[i]), vmulq_f32(vld1q_f32(s8 + 4 * i), ratio)));
            any = vorrq_u32(any, vcgtq_f32(f[i], thrv));
        }
        if (vmaxvq_u32(any) == 0U) continue;
        for (int i = 0; i < 8; ++i) vst1q_f32(sc + 4 * i, f[i]);
        const int rmax = (N - b * 32 < 32) ? N - b * 32 : 32;
        for (int r = 0; r < rmax; ++r) {
            if (!(sc[r] > thr)) continue;
            bval[cnt] = sc[r];
            bid[cnt] = b * 32 + r;
            if (++cnt == cap) { thr = lmsk_keep_topk(bval, bid, cnt, k); cnt = k; }
        }
    }
    if (cnt > k) { (void)lmsk_keep_topk(bval, bid, cnt, k); cnt = k; }
    /* rescore this slice's best LMSK_LOCAL_R now (in parallel); publish all candidates so the
     * caller can rescore the remaining ones that make the global top-k_global */
    const int r = (cnt > LMSK_LOCAL_R) ? LMSK_LOCAL_R : cnt;
    if (cnt > r) (void)lmsk_keep_topk(bval, bid, cnt, r);
    sk->pub_n[tid] = cnt;
    sk->pub_r[tid] = r;
    if (sk->collect) lmsk_rescore(sk, bid, r, NULL, sk->local[tid]);
    else lmsk_rescore(sk, bid, r, out, NULL);
}

static inline void best_merge(sme_best_t *acc, const sme_best_t *b) {
    if (b->id >= 0 && (acc->id < 0 || b->val > acc->val || (b->val == acc->val && b->id < acc->id))) {
        acc->id = b->id;
        acc->val = b->val;
    }
}

static inline __attribute__((always_inline))
void lmsk_extra(hex2_lmsk_t *sk, int tid, hex2_logit_pair_t *pairs) {
    sme_best_t best = { .id = -1, .val = -INFINITY };
    for (;;) {
        const int i0 = (int)__atomic_fetch_add(&sk->x_claim, 4U, __ATOMIC_RELAXED);
        if (i0 >= sk->x_n) break;
        const int n = sk->x_n - i0 < 4 ? sk->x_n - i0 : 4;
        if (pairs) lmsk_rescore(sk, sk->x_ids + i0, n, NULL, pairs + i0);
        else {
            sme_best_t b;
            lmsk_rescore(sk, sk->x_ids + i0, n, &b, NULL);
            best_merge(&best, &b);
        }
    }
    if (!pairs) sk->x_best[tid] = best;
}

static int cmp_int(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    return (x > y) - (x < y);
}

typedef struct {
    const int8_t *A_p, *B_p;
    const float *scales;
    int mode;                 /* 0 = full INT8, 3 = sketch, 4 = extra rescoring */
    hex2_lmsk_t *sk;
    int32_t *C;
    int M, K, N, n_threads;
    int inited;
    pthread_t th[SME_MAX_THREADS - 1];
    _Alignas(64) uint32_t epoch;
    uint64_t spin_after_ns;   /* 0 = sleep until woken; else spin from this time */
    _Alignas(64) uint32_t done;
    _Alignas(64) uint32_t started;
    _Alignas(64) sme_best_t best[SME_MAX_THREADS];
} sme_pool_t;

static sme_pool_t g_pool;
/* The calling (main) thread runs slice 0 on its own core. The workers (slices 1..) take every other
 * core except cpu0, which serves most of the kernel's IRQs and per-CPU work: a worker there is
 * sometimes woken late or preempted, and each job waits for its participants (measured: single LM-head
 * calls of 1.9 ms instead of 0.55 ms on Llama-3.2-1B). HEX2_SME_CPU0=1 puts a worker on cpu0 too. */
static int g_main_cpu = 0;
static int g_nwork = SME_MAX_THREADS - 1;       /* pool workers */
static int g_cpu[SME_MAX_THREADS];              /* g_cpu[tid]: core of worker tid (1..g_nwork) */

static void sme_pool_ensure_init(void);

void hex2_sme_set_main_cpu(int cpu) {
    if (!g_pool.inited && cpu >= 0 && cpu < SME_MAX_THREADS) {
        g_main_cpu = cpu;
        sme_pool_ensure_init();
    }
}

static void run_slice(int tid) {
    const int n_threads = g_pool.n_threads;
    if (g_pool.mode == 3) {
        lmsk_slice(g_pool.sk, tid, tid ? g_cpu[tid] : g_main_cpu, &g_pool.best[tid]);
        return;
    }
    if (g_pool.mode == 4) {
        if (g_pool.sk->collect) lmsk_extra(g_pool.sk, tid, g_pool.sk->pairs);
        else lmsk_extra(g_pool.sk, tid, NULL);
        return;
    }
    const int blocks64 = g_pool.N / 64;
    const int b0 = (blocks64 * tid) / n_threads;
    const int b1 = (blocks64 * (tid + 1)) / n_threads;
    const int n0 = b0 * 64, n1 = b1 * 64;
    sme_i8_range(g_pool.A_p, g_pool.B_p, g_pool.C, g_pool.M, g_pool.K, g_pool.N, n0, n1);
    if (g_pool.scales && g_pool.M == 1) {
        /* Fused scale + argmax over this thread's slice (still hot in L1/L2) */
        const int32_t *c = g_pool.C;
        const float *s = g_pool.scales;
        int bi = n0;
        float bv = -3.0e38f;
        for (int v = n0; v < n1; ++v) {
            float x = (float)c[v] * s[v];
            if (x > bv) { bv = x; bi = v; }
        }
        g_pool.best[tid].id = bi;
        g_pool.best[tid].val = bv;
    }
}

/* A dispatch toggles one low bit per participating worker. It cannot
 * toggle it again until that worker signals done. Inactive workers can
 * skip jobs, even across a counter wrap, without accessing job fields.
 * A pre-wake only advances the high bits, invalidating old futex waits. */
static void pool_notify(int n_threads) {
    const uint32_t active = (1U << n_threads) - 1U;
    const uint32_t ep = __atomic_load_n(&g_pool.epoch, __ATOMIC_RELAXED);
    __atomic_store_n(&g_pool.epoch, (ep + (1U << SME_MAX_THREADS)) ^ active, __ATOMIC_RELEASE);
    if (n_threads != 1)
        syscall(SYS_futex, &g_pool.epoch, FUTEX_WAKE_BITSET_PRIVATE, g_nwork, NULL, NULL,
                n_threads ? active : FUTEX_BITSET_MATCH_ANY);
}

static void *sme_pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(g_cpu[tid], &cs);
    sched_setaffinity(0, sizeof(cs), &cs);
    __atomic_add_fetch(&g_pool.started, 1U, __ATOMIC_RELEASE);
    const uint32_t bit = 1U << tid;
    uint32_t my_ep = 0U;
    for (;;) {
        uint32_t ep;
        while ((ep = __atomic_load_n(&g_pool.epoch, __ATOMIC_ACQUIRE)) == my_ep) {
            const uint64_t sa = __atomic_load_n(&g_pool.spin_after_ns, __ATOMIC_ACQUIRE);
            if (sa && now_ns() >= sa) {
                /* Bound the spin window even if a predicted call never arrives. */
                while ((ep = __atomic_load_n(&g_pool.epoch, __ATOMIC_ACQUIRE)) == my_ep && now_ns() < sa + 3000000ULL)
                    __asm__ volatile("yield" ::: "memory");
                if (ep != my_ep) break;
                wait_epoch(&g_pool.epoch, my_ep, bit, 0);
            } else {
                wait_epoch(&g_pool.epoch, my_ep, bit, sa);
            }
        }
        const uint32_t changed = ep ^ my_ep;
        my_ep = ep;
        if (!(changed & bit)) continue;
        const int scan = g_pool.mode == 3;
        run_slice(tid);
        __atomic_add_fetch(&g_pool.done, 1U, __ATOMIC_ACQ_REL);
        if (scan) {
            /* the sketch's rescoring phase follows within microseconds: stay awake for it */
            const uint64_t limit = now_ns() + 250000ULL;
            while (__atomic_load_n(&g_pool.epoch, __ATOMIC_ACQUIRE) == my_ep && now_ns() < limit)
                __asm__ volatile("yield" ::: "memory");
        }
    }
    return NULL;
}

static void sme_pool_ensure_init(void) {
    if (g_pool.inited) return;
    memset(&g_pool, 0, sizeof(g_pool));
    const char *c0 = getenv("HEX2_SME_CPU0");
    const int use_cpu0 = g_main_cpu == 0 || (c0 && atoi(c0) != 0);
    g_nwork = 0;
    for (int c = 0; c < SME_MAX_THREADS; ++c)
        if (c != g_main_cpu && (c != 0 || use_cpu0)) g_cpu[++g_nwork] = c;
    for (int t = 1; t <= g_nwork; ++t) {
        pthread_attr_t attr;
        int rc = -1;
        if (pthread_attr_init(&attr) == 0) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(g_cpu[t], &cs);
            (void)pthread_attr_setaffinity_np(&attr, sizeof(cs), &cs);
            rc = pthread_create(&g_pool.th[t - 1], &attr, sme_pool_worker, (void *)(intptr_t)t);
            pthread_attr_destroy(&attr);
        }
        if (rc != 0)
            rc = pthread_create(&g_pool.th[t - 1], NULL, sme_pool_worker, (void *)(intptr_t)t);
        if (rc != 0) {
            g_nwork = t - 1;
            break;
        }
    }
    while (__atomic_load_n(&g_pool.started, __ATOMIC_ACQUIRE) < (uint32_t)g_nwork)
        sched_yield();
    g_pool.inited = 1;
}

/* Overlap worker futex wake / C-state exit with host preparation (lmsk_prepare). */
static void pool_prewake_now(int n_threads) {
    if (n_threads <= 1) return;
    const uint64_t now = now_ns();
    const uint64_t sa = __atomic_load_n(&g_pool.spin_after_ns, __ATOMIC_ACQUIRE);
    if (sa && now >= sa && now < sa + 2500000ULL) return;
    __atomic_store_n(&g_pool.spin_after_ns, now, __ATOMIC_RELEASE);
    const uint32_t active = (1U << n_threads) - 1U;
    const uint32_t ep = __atomic_load_n(&g_pool.epoch, __ATOMIC_RELAXED);
    __atomic_store_n(&g_pool.epoch, ep + (1U << SME_MAX_THREADS), __ATOMIC_RELEASE);
    syscall(SYS_futex, &g_pool.epoch, FUTEX_WAKE_BITSET_PRIVATE, n_threads - 1, NULL, NULL, active);
}

/* Tell the pool the NPU result is expected in `eta_ns`; workers start spinning
 * `margin_ns` before that. Pass eta_ns = 0 to disable pre-wake. */
void hex2_sme_prewake(uint64_t eta_ns, uint64_t margin_ns) {
    sme_pool_ensure_init();
    const uint64_t deadline = eta_ns ? now_ns() + (eta_ns > margin_ns ? eta_ns - margin_ns : 0) : 0;
    __atomic_store_n(&g_pool.spin_after_ns, deadline, __ATOMIC_RELEASE);
    pool_notify(0);
}

static int pool_threads(int n) {
    sme_pool_ensure_init();
    return n < 1 ? 1 : n > g_nwork + 1 ? g_nwork + 1 : n;
}

/* Single submitting thread. All participating workers signal completion
 * after their last job access, before the next dispatch can reuse the buffers. */
static void dispatch_go(int n_threads) {
    g_pool.n_threads = n_threads;
    __atomic_store_n(&g_pool.spin_after_ns, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&g_pool.done, 0U, __ATOMIC_RELAXED);
    pool_notify(n_threads);
    run_slice(0);
    while (__atomic_load_n(&g_pool.done, __ATOMIC_ACQUIRE) < (uint32_t)(n_threads - 1))
        __asm__ volatile("yield" ::: "memory");
}

static void dispatch(const int8_t *A_packed, const int8_t *B_packed, const float *scales,
                     int32_t *C_out, int M, int K, int N, int n_threads) {
    g_pool.mode = 0;
    g_pool.A_p = A_packed;
    g_pool.B_p = B_packed;
    g_pool.scales = scales;
    g_pool.C = C_out;
    g_pool.M = M;
    g_pool.K = K;
    g_pool.N = N;
    dispatch_go(n_threads);
}

void hex2_sme_lmhead_i8(const int8_t *A_packed, const int8_t *B_packed, int32_t *C_out,
                        int M, int K, int N, int n_threads) {
    dispatch(A_packed, B_packed, NULL, C_out, M, K, N, pool_threads(n_threads));
}

/* Orthonormal in-place FWHT over consecutive 128-float blocks */
static void hex2_fwht128_blocks(float *x, int n) {
    for (int b = 0; b < n; b += 128) {
        float *v = x + b;
        for (int h = 1; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = i; j < i + h; ++j) {
                    float a = v[j], c = v[j + h];
                    v[j] = a + c; v[j + h] = a - c;
                }
            }
        }
        for (int i = 0; i < 128; ++i) v[i] *= 0.08838834764831845f;
    }
}

/* M=1 fused LM-head + per-row scale + argmax across all threads. Returns token id. */
int hex2_sme_lmhead_argmax(const int8_t *A_packed, const int8_t *B_packed, const float *scales,
                           int32_t *C_scratch, int K, int N, int n_threads, float *best_val) {
    n_threads = pool_threads(n_threads);
    dispatch(A_packed, B_packed, scales, C_scratch, 1, K, N, n_threads);
    int bi = g_pool.best[0].id;
    float bv = g_pool.best[0].val;
    for (int t = 1; t < n_threads; ++t) {
        if (g_pool.best[t].val > bv) { bv = g_pool.best[t].val; bi = g_pool.best[t].id; }
    }
    /* Tail columns not covered by 64-col blocks (none for 128256 = 2004*64) */
    if (best_val) *best_val = bv;
    return bi;
}

/* ---------------- Mode 3 API: sketch LM head (see struct hex2_lmsk above) ---------------- */

typedef struct { hex2_lmsk_t *sk; const int8_t *B8; const float *s8; int b0, b1; } lmsk_job_t;

static inline float lmsk_code2(float r, float d) {
    const float c = 2.0f * floorf(r / (2.0f * d)) + 1.0f;
    return fminf(fmaxf(c, -3.0f), 3.0f);
}

static void *lmsk_build_worker(void *arg) {
    lmsk_job_t *j = (lmsk_job_t *)arg;
    hex2_lmsk_t *sk = j->sk;
    const int K = sk->K, k4 = K >> 2, G = sk->G;
    static const float fs[7] = { 0.40f, 0.44f, 0.48f, 0.50f, 0.52f, 0.56f, 0.60f };
    float *row = (float *)aligned_alloc(64, (size_t)K * sizeof(float));
    uint8_t *nib = (uint8_t *)malloc((size_t)32 * (size_t)G);
    if (!row || !nib) { free(row); free(nib); return j; }
    for (int b = j->b0; b < j->b1; ++b) {
        for (int r = 0; r < 32; ++r) {
            const int v = b * 32 + r;
            uint8_t *nr = nib + (size_t)r * (size_t)G;
            if (v >= sk->N) {
                memset(nr, 0, (size_t)G);
                sk->alpha[v] = 0.0f;
                sk->s8p[v] = 0.0f;
                continue;
            }
            const int8_t *base = j->B8 + (size_t)(v >> 4) * (size_t)k4 * 64U + (size_t)(v & 15) * 4U;
            for (int ki = 0; ki < k4; ++ki)
                for (int i = 0; i < 4; ++i) row[4 * ki + i] = (float)base[(size_t)ki * 64U + i];
            sk->s8p[v] = j->s8[v];
            hex2_fwht128_blocks(row, K);
            /* levels {-3,-1,1,3} * delta, delta = MSE-best of f * rms(rotated row) */
            double ss = 0.0;
            for (int k = 0; k < K; ++k) ss += (double)row[k] * row[k];
            const float sig = (float)sqrt(ss / K);
            float best_d = 1.0f;
            double best_e = INFINITY;
            for (int fi = 0; fi < 7; ++fi) {
                const float d = fmaxf(sig * fs[fi], 1e-6f);
                double e = 0.0;
                for (int k = 0; k < K; ++k) {
                    const float t = row[k] - lmsk_code2(row[k], d) * d;
                    e += (double)t * t;
                }
                if (e < best_e) { best_e = e; best_d = d; }
            }
            sk->alpha[v] = best_d * j->s8[v];
            for (int g = 0; g < G; ++g) {
                const int c0 = ((int)lmsk_code2(row[2 * g], best_d) + 3) >> 1;
                const int c1 = ((int)lmsk_code2(row[2 * g + 1], best_d) + 3) >> 1;
                nr[g] = (uint8_t)(c0 | (c1 << 2));
            }
        }
        uint8_t *out = sk->codes + (size_t)b * (size_t)G * 16U;
        for (int g = 0; g < G; ++g)
            for (int jj = 0; jj < 16; ++jj)
                out[(size_t)g * 16U + jj] = (uint8_t)(nib[(size_t)jj * G + g] | (nib[(size_t)(jj + 16) * G + g] << 4));
    }
    free(row); free(nib);
    return NULL;
}

/* Host bytes the sketch allocated (B8 is not counted: it is the caller's) */
size_t hex2_lmsk_bytes(const hex2_lmsk_t *sk) {
    return (size_t)sk->nblk * (size_t)sk->G * 16U + 2U * (size_t)sk->npad * sizeof(float) +
           (size_t)sk->G * 16U + (size_t)sk->K * sizeof(float) + sizeof(*sk) +
           (size_t)sk->capacity * SME_MAX_THREADS * (3 * (sizeof(float) + sizeof(int)) + sizeof(*sk->pairs));
}

void hex2_lmsk_free(hex2_lmsk_t *sk) {
    if (!sk) return;
    free(sk->codes); free(sk->alpha); free(sk->s8p); free(sk->tab); free(sk->hrot);
    free(sk->pub_v); free(sk->pub_id); free(sk->all); free(sk->x_ids); free(sk->pairs);
    free(sk);
}

static void *alloc64(size_t n) { return aligned_alloc(64, (n + 63U) & ~(size_t)63U); }

static void *alloc_huge(size_t n) {
    if (n >= LMSK_HUGEPAGE_BYTES) {
        const size_t huge = LMSK_HUGEPAGE_BYTES;
        const size_t sz = (n + huge - 1U) & ~(huge - 1U);
        if (sz >= n) {
            void *p = aligned_alloc(huge, sz);
            if (p) {
#ifdef MADV_HUGEPAGE
                (void)madvise(p, sz, MADV_HUGEPAGE);
#endif
                return p;
            }
        }
    }
    return alloc64(n);
}

/* Build the sketch head from the SME-packed INT8 head B8 ([ceil(N/16)][K/4][16][4], hex2_compile
 * pack_sme_i8 layout, at least ceil(N/32)*32 rows with zero pad rows) and its per-row scales s8[N].
 * Greedy uses k_slice per worker. Sampling can retain all k_global rows in
 * any one slice. K must be a multiple of 128. Allocates N*K/4 (2-bit
 * sketch) + 8*N bytes; B8 is read in place by every call (keep it alive), s8 is copied.
 * Returns NULL on bad arguments or allocation failure. */
hex2_lmsk_t *hex2_lmsk_build(const int8_t *B8_packed, const float *s8, int K, int N, int k_slice, int k_global) {
    if (!B8_packed || !s8 || K < 128 || (K & 127) || N <= 0 || N > INT32_MAX / 4 ||
        k_slice < 1 || k_global < 1)
        return NULL;
    hex2_lmsk_t *sk = (hex2_lmsk_t *)alloc64(sizeof(*sk));
    if (!sk) return NULL;
    memset(sk, 0, sizeof(*sk));
    sk->K = K; sk->N = N;
    sk->k_slice = k_slice < N ? k_slice : N;
    sk->k_global = k_global < N ? k_global : N;
    int k = sk->k_slice > sk->k_global ? sk->k_slice : sk->k_global;
    sk->capacity = (k + 15) & ~15;
    size_t slots = (size_t)SME_MAX_THREADS * sk->capacity;
    sk->pub_v = alloc64(2 * slots * sizeof(float));
    sk->pub_id = alloc64(2 * slots * sizeof(int));
    sk->all = alloc64(slots * sizeof(float));
    sk->x_ids = alloc64(slots * sizeof(int));
    sk->pairs = alloc64(slots * sizeof(*sk->pairs));
    sk->G = K / 2;
    sk->nblk = (N + 31) / 32;
    sk->npad = sk->nblk * 32;
    sk->codes = (uint8_t *)alloc_huge((size_t)sk->nblk * (size_t)sk->G * 16U);
    sk->alpha = (float *)alloc_huge((size_t)sk->npad * sizeof(float));
    sk->s8p = (float *)alloc_huge((size_t)sk->npad * sizeof(float));
    sk->B8 = B8_packed;
    sk->tab = (int8_t *)alloc64((size_t)sk->G * 16U);
    sk->hrot = (float *)alloc64((size_t)K * sizeof(float));
    if (!sk->pub_v || !sk->pub_id || !sk->all || !sk->x_ids || !sk->pairs ||
        !sk->codes || !sk->alpha || !sk->s8p || !sk->tab || !sk->hrot) {
        hex2_lmsk_free(sk);
        return NULL;
    }
    pthread_t th[SME_MAX_THREADS];
    lmsk_job_t jobs[SME_MAX_THREADS];
    const int nt = sk->nblk < SME_MAX_THREADS ? sk->nblk : SME_MAX_THREADS;
    int started = 0;
    for (int t = 0; t < nt; ++t) {
        jobs[t] = (lmsk_job_t){ sk, B8_packed, s8, (sk->nblk * t) / nt, (sk->nblk * (t + 1)) / nt };
        if (pthread_create(&th[t], NULL, lmsk_build_worker, &jobs[t])) break;
        ++started;
    }
    int failed = started != nt;
    for (int t = 0; t < started; ++t) {
        void *err;
        pthread_join(th[t], &err);
        if (err) failed = 1;
    }
    if (failed) { hex2_lmsk_free(sk); return NULL; }
    return sk;
}

/* Per call: pick the exact channels (largest |h|), rotate the remaining activation, quantize it to
 * |a| <= 21 and build the nibble tables (every partial sum is formed in int8, final |entry| <= 126). */
static void lmsk_prepare(hex2_lmsk_t *sk, const float *h, const int8_t *a_raw, float a1) {
    const int K = sk->K, G = sk->G;
    int ch[LMSK_EXACT_CH];
    float mag[LMSK_EXACT_CH];
    for (int j = 0; j < LMSK_EXACT_CH; ++j) { ch[j] = j; mag[j] = fabsf(h[j]); }
    int imin = 0;
    for (int j = 1; j < LMSK_EXACT_CH; ++j) if (mag[j] < mag[imin]) imin = j;
    for (int k = LMSK_EXACT_CH; k < K; ++k) {
        const float m = fabsf(h[k]);
        if (m <= mag[imin]) continue;
        mag[imin] = m; ch[imin] = k;
        for (int j = 0; j < LMSK_EXACT_CH; ++j) if (mag[j] < mag[imin]) imin = j;
    }
    memcpy(sk->hrot, h, (size_t)K * sizeof(float));
    for (int j = 0; j < LMSK_EXACT_CH; ++j) {
        sk->ex_ch[j] = ch[j];
        sk->ex_a[j] = a_raw[ch[j]];
        sk->hrot[ch[j]] = 0.0f;
        for (int r = 0; r < 16; ++r) sk->ex_idx[j][r] = (uint8_t)(4 * r + (ch[j] & 3));
    }
    hex2_fwht128_blocks(sk->hrot, K);
    float amax = 0.0f;
    for (int k = 0; k < K; ++k) amax = fmaxf(amax, fabsf(sk->hrot[k]));
    const float inv = (amax > 0.0f) ? (float)LMSK_AMAX / amax : 0.0f;
    /* coarse exact channels use q1 only: they are the largest |h|, where q1 is accurate */
    sk->ex_ratio = (amax > 0.0f) ? a1 / (amax / (float)LMSK_AMAX) : 1.0f;
    static const int8_t l0[16] = { -3, -1, 1, 3, -3, -1, 1, 3, -3, -1, 1, 3, -3, -1, 1, 3 };
    static const int8_t l1[16] = { -3, -3, -3, -3, -1, -1, -1, -1, 1, 1, 1, 1, 3, 3, 3, 3 };
    const int8x16_t v0 = vld1q_s8(l0), v1 = vld1q_s8(l1);
    for (int g = 0; g < G; ++g) {
        long q0 = lrintf(sk->hrot[2 * g] * inv), q1 = lrintf(sk->hrot[2 * g + 1] * inv);
        q0 = q0 < -LMSK_AMAX ? -LMSK_AMAX : q0 > LMSK_AMAX ? LMSK_AMAX : q0;
        q1 = q1 < -LMSK_AMAX ? -LMSK_AMAX : q1 > LMSK_AMAX ? LMSK_AMAX : q1;
        vst1q_s8(sk->tab + (size_t)g * 16U,
                 vmlaq_s8(vmulq_s8(v0, vdupq_n_s8((int8_t)q0)), v1, vdupq_n_s8((int8_t)q1)));
    }
}

static void lmsk_run(hex2_lmsk_t *sk, const float *h, const int8_t *a_raw, const float a_scale[2],
                     int n_threads) {
    pool_prewake_now(n_threads);
    lmsk_prepare(sk, h, a_raw, a_scale[0]);
    sk->a_raw = a_raw;
    sk->a_scale[0] = a_scale[0];
    sk->a_scale[1] = a_scale[1];
    g_pool.mode = 3;
    g_pool.sk = sk;
    sk->claim = 0;
    dispatch_go(n_threads);
    /* global k_global-th coarse score over all slices' candidates; rescore the ones at or above it
     * that their worker did not already rescore */
    int tot = 0;
    for (int t = 0; t < n_threads; ++t) {
        const size_t offset = (size_t)t * 2 * sk->capacity;
        memcpy(sk->all + tot, sk->pub_v + offset, (size_t)sk->pub_n[t] * sizeof(float));
        tot += sk->pub_n[t];
    }
    const float gthr = (tot > sk->k_global) ? lmsk_keep_topk(sk->all, NULL, tot, sk->k_global) : -INFINITY;
    int nr = 0;
    for (int t = 0; t < n_threads; ++t) {
        const size_t offset = (size_t)t * 2 * sk->capacity;
        for (int i = sk->pub_r[t]; i < sk->pub_n[t]; ++i)
            if (sk->pub_v[offset + i] >= gthr) sk->x_ids[nr++] = sk->pub_id[offset + i];
    }
    qsort(sk->x_ids, (size_t)nr, sizeof(int), cmp_int);
    /* always run the phase (also with nr = 0): it releases the workers spinning for it */
    sk->x_n = nr;
    sk->x_claim = 0;
    g_pool.mode = 4;
    dispatch_go(n_threads);
}

/* Greedy calls never materialize or sort a list of exact logits. */
int hex2_lmsk_argmax(hex2_lmsk_t *sk, const float *h, const int8_t *a_raw, const float a_scale[2],
                     int n_threads, float *best_val) {
    n_threads = pool_threads(n_threads);
    lmsk_run(sk, h, a_raw, a_scale, n_threads);
    sme_best_t best = { .id = -1, .val = -INFINITY };
    for (int t = 0; t < n_threads; ++t) {
        best_merge(&best, &g_pool.best[t]);
        best_merge(&best, &sk->x_best[t]);
    }
    if (best_val) *best_val = best.val;
    return best.id;
}

int hex2_lmsk_topk_logits(hex2_lmsk_t *sk, const float *h, const int8_t *a_raw, const float a_scale[2],
                          int n_threads, hex2_logit_pair_t *out, int max_out) {
    if (!sk || !h || !a_raw || !a_scale || !out || max_out <= 0) return 0;
    n_threads = pool_threads(n_threads);
    sk->collect = 1;
    lmsk_run(sk, h, a_raw, a_scale, n_threads);
    sk->collect = 0;
    /* Each block was claimed once. Phase 4 starts after each local prefix,
     * so the union is disjoint and fits in the published candidate capacity. */
    int n = sk->x_n;
    for (int t = 0; t < n_threads; ++t) {
        memcpy(sk->pairs + n, sk->local[t], (size_t)sk->pub_r[t] * sizeof(*out));
        n += sk->pub_r[t];
    }
    qsort(sk->pairs, (size_t)n, sizeof(*out), hex2_logit_cmp);
    if (n > sk->k_global) n = sk->k_global;
    if (n > max_out) n = max_out;
    memcpy(out, sk->pairs, (size_t)n * sizeof(*out));
    return n;
}

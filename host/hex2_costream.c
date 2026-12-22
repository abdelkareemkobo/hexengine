#define _GNU_SOURCE
/*
 * HexEngine v2 - CPU co-streaming of the FFN (Megatron-style neuron split).
 *
 * For every split layer the CPU owns FFN neurons [f_dsp, ffn): their gate/up rows and the matching
 * ffn_down K-columns, kept as the original GGUF blocks and computed with the host's GGUF block kernels
 * (hex2_quant.c: bit-identical to ggml's CPU kernels, i.e. llama.cpp numerics). The DSP runs the other
 * neurons at the same time, so both pull weights from DDR concurrently.
 *
 * Per split layer j of a step (2 syncs):
 *   DSP CPU_EXPORT -> normalized FFN input in the workspace export buffer, mailbox dsp_evt = base+j+1
 *   CPU: quantize it, h = SiLU(gate.x) * up.x for its neurons, quantize h, partial = down[:, f_dsp:].h
 *        -> workspace partial buffer, mailbox cpu_evt = base+j+1
 *   DSP CPU_ADD waits for cpu_evt and adds the partial into the residual.
 *
 * Threads claim row chunks from shared counters; the main thread is worker 0. A phase ends when all of
 * its rows are done (not when all threads arrived), so a worker the OS preempted while idle never
 * stalls the others; a worker that runs late only finds no rows left. Workers sleep on a futex between
 * steps (the LM head pool owns the cores then) and spin only inside a step. hex2_cs_begin waits until
 * every worker has left the previous step before it resets the per-layer counters.
 *
 * Steps with M > 1 (prefill) run on a second pool (the GEMM cores): per layer the token pairs are
 * quantized in parallel, then 4-row x 4-token i8mm tiles (hex2_q_gemm) compute gate/up for row chunks,
 * then h is quantized and ffn_down runs the same way. Between layers these workers poll the export with
 * short sleeps (HEX2_CPU_GEMM_POLL=1: spin), which keeps the cores cool while the DSP works.
 */

#include "hex2_costream.h"
#include "hex2_quant.h"

#include <linux/futex.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#define CS_MAX_THREADS 18
#define CS_GU_CHUNK    8U   /* gate/up rows per claim (per-row path) */
#define CS_DN_CHUNK    16U  /* down rows per claim (per-row path) */
#define CS_GEMM_CHUNK  16U  /* rows per claim (GEMM path; multiple of the 4-row tile) */
#define CS_N_ACT       3    /* activation kinds: Q8_0, Q8_1, Q8_K */

typedef struct {
    _Alignas(64) volatile uint32_t claim_gu;
    volatile uint32_t claim_dn;
    volatile uint32_t claim_qx;
    volatile uint32_t claim_qh;
    _Alignas(64) volatile uint32_t done_gu;
    volatile uint32_t done_dn;
    volatile uint32_t done_qx;
    volatile uint32_t done_qh;
} cs_sync_t;

typedef struct {
    int ag, au, ad;                 /* activation types of gate, up, down */
    size_t xrow_g, xrow_u, hrow;    /* quantized activation row bytes */
    size_t grb, urb, drb;           /* weight row bytes */
    hex2_q_acts_t ah;               /* GEMM path: view of the h activations with K = R */
} cs_kern_t;

typedef struct cs_pool cs_pool_t;

typedef struct {
    uint16_t exp_id;
    uint16_t count;
    uint8_t  tok[HEX2_MAX_TOKENS];
    float    weight[HEX2_MAX_TOKENS];
} cs_moe_grp_t;

typedef struct {
    hex2_cs_t *cs;
    cs_pool_t *pool;
    int tid;
    int cpu;
    uint8_t *xq_g, *xq_u, *hq;   /* per-row path: per-thread quantized activations [m_cap rows] */
    cs_moe_grp_t *moe_grp;       /* Regime 2 MoE: thread-private active expert groups */
    void *scratch;               /* GEMM path: unpacked weight tile */
    float *g, *u;                /* GEMM path: [m_cap][CS_GEMM_CHUNK] gate / up results */
    pthread_t th;
} cs_worker_t;

struct cs_pool {
    uint32_t n;                  /* threads, the caller (tid 0) included */
    int gemm;                    /* runs the GEMM path */
    int sleepy;                  /* workers poll the export with short sleeps */
    _Alignas(64) volatile uint32_t go;
    volatile uint32_t exited;    /* worker steps finished */
    uint32_t started;            /* worker steps started = steps * (n - 1) */
    cs_worker_t w[CS_MAX_THREADS];
};

struct hex2_cs {
    uint32_t dim, n_split, m_cap;
    hex2_cs_layer_t *layers;     /* split layers only, in program order */
    cs_kern_t *kern;
    hex2_mbox_t *mbox;
    const float *exp_buf;
    float *part_buf;
    float *h;                    /* [m_cap][max R] */
    uint32_t max_r;
    cs_sync_t *sync;             /* [n_split] */
    hex2_q_acts_t ax[CS_N_ACT];  /* GEMM path: quantized FFN input per activation kind (K = dim) */
    hex2_q_acts_t ah[CS_N_ACT];  /* GEMM path: buffers of the h activations (K = max R) */

    uint32_t M;
    uint32_t go_seq;             /* mailbox step of the current step */
    volatile uint32_t aborted;
    uint32_t evt_base;           /* events of the current step: evt_base + j + 1 (fixed for the whole step) */
    uint32_t evt_next;           /* evt_base of the next step */
    volatile uint32_t quit;
    cs_pool_t rows, gemm;        /* per-row pool (decode) and GEMM pool (M > 1) */
    int use_gemm;
    int has_moe;

    /* telemetry: CPU wait for the DSP export (thread 0), CPU compute span per layer (publisher) */
    double t_wait_ns, t_work_ns;
    volatile uint64_t t_layer0;
    uint64_t steps;
};

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void cpu_relax(void) { __asm__ volatile("yield" ::: "memory"); }

static inline float silu_mul(float g, float u) { return g / (1.0f + expf(-g)) * u; }

static inline float act_mul(uint32_t act, float g, float u) {
    if (act == HEX2_ACT_GEGLU) {
        const float z = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + tanhf(z)) * u;
    }
    if (act == HEX2_ACT_RELU) return (g > 0.0f ? g : 0.0f) * u;
    return silu_mul(g, u);
}

static inline uint32_t claim_range(volatile uint32_t *c, uint32_t end, uint32_t step) {
    uint32_t cur = __atomic_load_n(c, __ATOMIC_RELAXED);
    for (;;) {
        if (cur >= end) return end;
        const uint32_t nxt = (cur + step < end) ? (cur + step) : end;
        if (__atomic_compare_exchange_n(c, &cur, nxt, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return cur;
    }
}

static int act_kind(int act_type) { return act_type == HEX2_T_Q8_0 ? 0 : act_type == HEX2_T_Q8_1 ? 1 : 2; }

static inline void wait_count(volatile uint32_t *c, uint32_t n) {
    while (__atomic_load_n(c, __ATOMIC_ACQUIRE) < n) cpu_relax();
}

/* Wait for DSP export `want`; -1 if the DSP finished the step without it (image/host mismatch or DSP error) */
static int wait_export(hex2_cs_t *cs, const cs_worker_t *w, uint32_t want) {
    const uint64_t tw0 = w->tid == 0 ? now_ns() : 0;
    uint32_t spins = 0;
    while ((int32_t)(__atomic_load_n(&cs->mbox->dsp_evt, __ATOMIC_ACQUIRE) - want) < 0) {
        if (__atomic_load_n(&cs->aborted, __ATOMIC_ACQUIRE)) return -1;
        if (__atomic_load_n(&cs->mbox->done_seq, __ATOMIC_ACQUIRE) == cs->go_seq) {
            /* DSP writes dsp_evt before done_seq: re-check dsp_evt after seeing done_seq
             * so a worker preempted between loading dsp_evt and done_seq does not falsely abort. */
            if ((int32_t)(__atomic_load_n(&cs->mbox->dsp_evt, __ATOMIC_ACQUIRE) - want) >= 0) break;
            __atomic_store_n(&cs->aborted, 1U, __ATOMIC_RELEASE);
            return -1;
        }
        if (w->pool->sleepy && w->tid != 0 && ++spins > 256U) {
            const struct timespec ts = { 0, 20000 };
            nanosleep(&ts, NULL);
        } else {
            cpu_relax();
        }
    }
    if (w->tid == 0) { cs->t_layer0 = now_ns(); cs->t_wait_ns += (double)(cs->t_layer0 - tw0); }
    return 0;
}

/* Rows of the down projection are done: make them visible to the DSP; the last finisher publishes */
static inline void publish_rows(hex2_cs_t *cs, cs_sync_t *sy, uint32_t n, uint32_t want) {
    /* partial stores must reach the DSP's (outer-shareable) view before the event */
    __asm__ volatile("dmb osh" ::: "memory");
    if (__atomic_add_fetch(&sy->done_dn, n, __ATOMIC_ACQ_REL) == cs->dim) {
        __asm__ volatile("dsb sy" ::: "memory");
        __atomic_store_n(&cs->mbox->cpu_evt, want, __ATOMIC_RELEASE);
        cs->t_work_ns += (double)(now_ns() - cs->t_layer0);
    }
}

/* Per-row path (decode): dot products per row and token */
static int cs_layer_rows(hex2_cs_t *cs, cs_worker_t *w, uint32_t j) {
    const hex2_cs_layer_t *L = &cs->layers[j];
    const cs_kern_t *k = &cs->kern[j];
    cs_sync_t *sy = &cs->sync[j];
    const uint32_t M = cs->M, dim = cs->dim, R = L->R;
    const uint32_t want = cs->evt_base + j + 1U;
    if (wait_export(cs, w, want) != 0) return -1;

    /* every thread quantizes the (small) input itself: skip if all rows were already claimed */
    if (__atomic_load_n(&sy->claim_gu, __ATOMIC_RELAXED) < R) {
        for (uint32_t m = 0; m < M; ++m) {
            hex2_q_quantize(k->ag, cs->exp_buf + (size_t)m * dim, w->xq_g + m * k->xrow_g, dim);
            if (k->au != k->ag) hex2_q_quantize(k->au, cs->exp_buf + (size_t)m * dim, w->xq_u + m * k->xrow_u, dim);
        }
        const uint8_t *xu = (k->au != k->ag) ? w->xq_u : w->xq_g;
        for (;;) {
            const uint32_t r0 = __atomic_fetch_add(&sy->claim_gu, CS_GU_CHUNK, __ATOMIC_RELAXED);
            if (r0 >= R) break;
            const uint32_t r1 = (r0 + CS_GU_CHUNK < R) ? r0 + CS_GU_CHUNK : R;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint8_t *gr = (const uint8_t *)L->gate + (size_t)r * k->grb;
                const uint8_t *ur = (const uint8_t *)L->up + (size_t)r * k->urb;
                for (uint32_t m = 0; m < M; ++m) {
                    float g, u;
                    hex2_q_vec_dot(L->type_gate, (int)dim, &g, gr, w->xq_g + m * k->xrow_g);
                    hex2_q_vec_dot(L->type_up, (int)dim, &u, ur, xu + m * k->xrow_u);
                    cs->h[(size_t)m * R + r] = silu_mul(g, u);
                }
            }
            __atomic_add_fetch(&sy->done_gu, r1 - r0, __ATOMIC_ACQ_REL);
        }
    }
    wait_count(&sy->done_gu, R);

    if (__atomic_load_n(&sy->claim_dn, __ATOMIC_RELAXED) < dim) {
        for (uint32_t m = 0; m < M; ++m) hex2_q_quantize(k->ad, cs->h + (size_t)m * R, w->hq + m * k->hrow, R);
        for (;;) {
            const uint32_t d0 = __atomic_fetch_add(&sy->claim_dn, CS_DN_CHUNK, __ATOMIC_RELAXED);
            if (d0 >= dim) break;
            const uint32_t d1 = (d0 + CS_DN_CHUNK < dim) ? d0 + CS_DN_CHUNK : dim;
            for (uint32_t d = d0; d < d1; ++d) {
                const uint8_t *dr = (const uint8_t *)L->down + (size_t)d * k->drb;
                for (uint32_t m = 0; m < M; ++m)
                    hex2_q_vec_dot(L->type_down, (int)R, &cs->part_buf[(size_t)m * dim + d], dr, w->hq + m * k->hrow);
            }
            publish_rows(cs, sy, d1 - d0, want);
        }
    }
    return 0;
}

/* GEMM path (M > 1): parallel activation quantization, tiled i8mm GEMMs over row chunks */
static int cs_layer_gemm(hex2_cs_t *cs, cs_worker_t *w, uint32_t j) {
    const hex2_cs_layer_t *L = &cs->layers[j];
    cs_kern_t *k = &cs->kern[j];
    cs_sync_t *sy = &cs->sync[j];
    const uint32_t M = cs->M, dim = cs->dim, R = L->R, np = (M + 1U) / 2U;
    const uint32_t want = cs->evt_base + j + 1U;
    if (wait_export(cs, w, want) != 0) return -1;

    hex2_q_acts_t *xg = &cs->ax[act_kind(k->ag)], *xu = &cs->ax[act_kind(k->au)];
    for (;;) {
        const uint32_t p = __atomic_fetch_add(&sy->claim_qx, 1U, __ATOMIC_RELAXED);
        if (p >= np) break;
        hex2_q_acts_pair(xg, cs->exp_buf, (int)p);
        if (xu != xg) hex2_q_acts_pair(xu, cs->exp_buf, (int)p);
        __atomic_add_fetch(&sy->done_qx, 1U, __ATOMIC_ACQ_REL);
    }
    wait_count(&sy->done_qx, np);

    for (;;) {
        const uint32_t r0 = __atomic_fetch_add(&sy->claim_gu, CS_GEMM_CHUNK, __ATOMIC_RELAXED);
        if (r0 >= R) break;
        const uint32_t n = (r0 + CS_GEMM_CHUNK < R) ? CS_GEMM_CHUNK : R - r0;
        hex2_q_gemm(L->type_gate, (const uint8_t *)L->gate + (size_t)r0 * k->grb, k->grb, (int)n, xg, w->g, CS_GEMM_CHUNK, w->scratch);
        hex2_q_gemm(L->type_up, (const uint8_t *)L->up + (size_t)r0 * k->urb, k->urb, (int)n, xu, w->u, CS_GEMM_CHUNK, w->scratch);
        for (uint32_t m = 0; m < M; ++m)
            for (uint32_t r = 0; r < n; ++r)
                cs->h[(size_t)m * R + r0 + r] = silu_mul(w->g[m * CS_GEMM_CHUNK + r], w->u[m * CS_GEMM_CHUNK + r]);
        __atomic_add_fetch(&sy->done_gu, n, __ATOMIC_ACQ_REL);
    }
    wait_count(&sy->done_gu, R);

    for (;;) {
        const uint32_t p = __atomic_fetch_add(&sy->claim_qh, 1U, __ATOMIC_RELAXED);
        if (p >= np) break;
        hex2_q_acts_pair(&k->ah, cs->h, (int)p);
        __atomic_add_fetch(&sy->done_qh, 1U, __ATOMIC_ACQ_REL);
    }
    wait_count(&sy->done_qh, np);

    for (;;) {
        const uint32_t d0 = __atomic_fetch_add(&sy->claim_dn, CS_GEMM_CHUNK, __ATOMIC_RELAXED);
        if (d0 >= dim) break;
        const uint32_t n = (d0 + CS_GEMM_CHUNK < dim) ? CS_GEMM_CHUNK : dim - d0;
        hex2_q_gemm(L->type_down, (const uint8_t *)L->down + (size_t)d0 * k->drb, k->drb, (int)n, &k->ah,
                    cs->part_buf + d0, dim, w->scratch);
        publish_rows(cs, sy, n, want);
    }
    return 0;
}

/* Regime 2 MoE offload: read exported activations + moe_route[0..M-1], execute K_exp routed experts
 * directly from mmap'd GGUF using exact host quant kernels, accumulate weighted sums into part_buf,
 * and publish cpu_evt. Groups tokens by unique active expert across M > 1. */
static int cs_layer_moe(hex2_cs_t *cs, cs_worker_t *w, uint32_t j) {
    const hex2_cs_layer_t *L = &cs->layers[j];
    const cs_kern_t *k = &cs->kern[j];
    cs_sync_t *sy = &cs->sync[j];
    const uint32_t M = cs->M, dim = cs->dim, R = L->R, E = L->n_experts;
    const uint32_t want = cs->evt_base + j + 1U;
    if (wait_export(cs, w, want) != 0) return -1;

    const hex2_moe_route_t *routes =
        (const hex2_moe_route_t *)((const uint8_t *)cs->exp_buf + hex2_exp_route_off(M, dim));
    cs_moe_grp_t *grps = w->moe_grp;
    const uint32_t max_grps = cs->m_cap * HEX2_MOE_MAX_TOPK;
    uint32_t n_active = 0U;
    for (uint32_t m = 0U; m < M; ++m) {
        uint32_t nu = routes[m].n_used;
        if (nu > HEX2_MOE_MAX_TOPK) nu = HEX2_MOE_MAX_TOPK;
        for (uint32_t ki = 0U; ki < nu; ++ki) {
            const uint16_t eid = routes[m].exp_id[ki];
            if (eid >= E) continue;
            uint32_t g = 0U;
            while (g < n_active && grps[g].exp_id != eid) ++g;
            if (g == n_active) {
                if (n_active >= max_grps) continue;
                grps[g].exp_id = eid;
                grps[g].count = 0U;
                n_active++;
            }
            if (grps[g].count < HEX2_MAX_TOKENS) {
                const uint32_t idx = grps[g].count++;
                grps[g].tok[idx] = (uint8_t)m;
                grps[g].weight[idx] = routes[m].weight[ki];
            }
        }
    }
    if (n_active == 0U) {
        if (w->tid == 0) {
            memset(cs->part_buf, 0, (size_t)M * dim * sizeof(float));
            __asm__ volatile("dmb osh" ::: "memory");
            __asm__ volatile("dsb sy" ::: "memory");
            __atomic_store_n(&cs->mbox->cpu_evt, want, __ATOMIC_RELEASE);
            cs->t_work_ns += (double)(now_ns() - cs->t_layer0);
        }
        return 0;
    }

    int xq_ready = 0;
    const uint8_t *xu = (k->au != k->ag) ? w->xq_u : w->xq_g;
    const uint32_t total_dn = n_active * dim;

    for (uint32_t ei = 0U; ei < n_active; ++ei) {
        const uint32_t eid = grps[ei].exp_id;
        const uint32_t mc = grps[ei].count;
        const uint8_t *g_base = L->gate_exps ? (const uint8_t *)L->gate_exps[eid]
                                             : (const uint8_t *)L->gate + (size_t)eid * R * k->grb;
        const uint8_t *u_base = L->up_exps ? (const uint8_t *)L->up_exps[eid]
                                           : (const uint8_t *)L->up + (size_t)eid * R * k->urb;
        const uint8_t *d_base = L->down_exps ? (const uint8_t *)L->down_exps[eid]
                                             : (const uint8_t *)L->down + (size_t)eid * dim * k->drb;
        const uint32_t gu_base = ei * R, gu_end = (ei + 1U) * R;
        for (;;) {
            const uint32_t g0 = claim_range(&sy->claim_gu, gu_end, CS_GU_CHUNK);
            if (g0 >= gu_end) break;
            if (!xq_ready) {
                for (uint32_t m = 0U; m < M; ++m) {
                    hex2_q_quantize(k->ag, cs->exp_buf + (size_t)m * dim, w->xq_g + (size_t)m * k->xrow_g, dim);
                    if (k->au != k->ag)
                        hex2_q_quantize(k->au, cs->exp_buf + (size_t)m * dim, w->xq_u + (size_t)m * k->xrow_u, dim);
                }
                xq_ready = 1;
            }
            const uint32_t r0 = g0 - gu_base;
            const uint32_t r1 = (r0 + CS_GU_CHUNK < R) ? (r0 + CS_GU_CHUNK) : R;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint8_t *gr = g_base + (size_t)r * k->grb;
                const uint8_t *ur = u_base + (size_t)r * k->urb;
                for (uint32_t mi = 0U; mi < mc; ++mi) {
                    const uint32_t tm = grps[ei].tok[mi];
                    float g, u;
                    hex2_q_vec_dot(L->type_gate, (int)dim, &g, gr, w->xq_g + (size_t)tm * k->xrow_g);
                    hex2_q_vec_dot(L->type_up, (int)dim, &u, ur, xu + (size_t)tm * k->xrow_u);
                    cs->h[(size_t)mi * R + r] = act_mul(L->act, g, u);
                }
            }
            __atomic_add_fetch(&sy->done_gu, r1 - r0, __ATOMIC_ACQ_REL);
        }
        wait_count(&sy->done_gu, gu_end);

        const uint32_t dn_base = ei * dim, dn_end = (ei + 1U) * dim;
        int hq_ready = 0;
        for (;;) {
            const uint32_t g0 = claim_range(&sy->claim_dn, dn_end, CS_DN_CHUNK);
            if (g0 >= dn_end) break;
            /* Quantize lazily after holding a live claim so cs->h cannot be overwritten by ei + 1 */
            if (!hq_ready) {
                for (uint32_t mi = 0U; mi < mc; ++mi)
                    hex2_q_quantize(k->ad, cs->h + (size_t)mi * R, w->hq + (size_t)mi * k->hrow, R);
                hq_ready = 1;
            }
            const uint32_t d0 = g0 - dn_base;
            const uint32_t d1 = (d0 + CS_DN_CHUNK < dim) ? (d0 + CS_DN_CHUNK) : dim;
            if (ei == 0U) {
                for (uint32_t m = 0U; m < M; ++m)
                    for (uint32_t d = d0; d < d1; ++d) cs->part_buf[(size_t)m * dim + d] = 0.0f;
            }
            for (uint32_t d = d0; d < d1; ++d) {
                const uint8_t *dr = d_base + (size_t)d * k->drb;
                for (uint32_t mi = 0U; mi < mc; ++mi) {
                    float v;
                    hex2_q_vec_dot(L->type_down, (int)R, &v, dr, w->hq + (size_t)mi * k->hrow);
                    cs->part_buf[(size_t)grps[ei].tok[mi] * dim + d] += grps[ei].weight[mi] * v;
                }
            }
            __asm__ volatile("dmb osh" ::: "memory");
            if (__atomic_add_fetch(&sy->done_dn, d1 - d0, __ATOMIC_ACQ_REL) == total_dn) {
                __asm__ volatile("dsb sy" ::: "memory");
                __atomic_store_n(&cs->mbox->cpu_evt, want, __ATOMIC_RELEASE);
                cs->t_work_ns += (double)(now_ns() - cs->t_layer0);
            }
        }
        if (ei + 1U < n_active) wait_count(&sy->done_dn, dn_end);
    }
    return 0;
}

static int cs_run_step(hex2_cs_t *cs, cs_worker_t *w) {
    for (uint32_t j = 0; j < cs->n_split; ++j) {
        int rc;
        if (cs->layers[j].n_experts > 0U) rc = cs_layer_moe(cs, w, j);
        else if (w->pool->gemm) rc = cs_layer_gemm(cs, w, j);
        else rc = cs_layer_rows(cs, w, j);
        if (rc != 0) return -1;
    }
    return 0;
}

static void pin_self(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static void *cs_worker_main(void *arg) {
    cs_worker_t *w = (cs_worker_t *)arg;
    hex2_cs_t *cs = w->cs;
    cs_pool_t *pool = w->pool;
    pin_self(w->cpu);
    if (pool->sleepy) (void)prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0); /* 20 us polls stay ~20 us */
    uint32_t seen = 0;
    for (;;) {
        uint32_t g;
        while ((g = __atomic_load_n(&pool->go, __ATOMIC_ACQUIRE)) == seen)
            syscall(SYS_futex, (uint32_t *)&pool->go, FUTEX_WAIT_PRIVATE, seen, NULL, NULL, 0);
        seen = g;
        if (cs->quit) break;
        cs_run_step(cs, w);
        __atomic_add_fetch(&pool->exited, 1U, __ATOMIC_RELEASE);
    }
    return NULL;
}

static int kern_init(cs_kern_t *k, const hex2_cs_layer_t *L, uint32_t dim) {
    k->ag = hex2_q_act_type(L->type_gate);
    k->au = hex2_q_act_type(L->type_up);
    k->ad = hex2_q_act_type(L->type_down);
    if (k->ag < 0 || k->au < 0 || k->ad < 0) return -1;
    k->xrow_g = hex2_q_row_size(k->ag, dim);
    k->xrow_u = hex2_q_row_size(k->au, dim);
    k->hrow = hex2_q_row_size(k->ad, L->R);
    k->grb = hex2_q_row_size(L->type_gate, dim);
    k->urb = hex2_q_row_size(L->type_up, dim);
    k->drb = hex2_q_row_size(L->type_down, L->R);
    if (!k->xrow_g || !k->xrow_u || !k->hrow || !k->grb || !k->urb || !k->drb) return -1;
    return 0;
}

static void *alloc64(size_t n) { return aligned_alloc(64, (n + 63U) & ~(size_t)63U); }

static int pool_init(hex2_cs_t *cs, cs_pool_t *pool, uint32_t n, const int *cpus, int gemm) {
    pool->n = n;
    pool->gemm = gemm;
    const char *poll_env = getenv("HEX2_CPU_GEMM_POLL");
    pool->sleepy = gemm && !(poll_env && atoi(poll_env) != 0);
    size_t xg = 0, xu = 0, hr = 0, scr = 0;
    for (uint32_t j = 0; j < cs->n_split; ++j) {
        const cs_kern_t *k = &cs->kern[j];
        if (k->xrow_g > xg) xg = k->xrow_g;
        if (k->xrow_u > xu) xu = k->xrow_u;
        if (k->hrow > hr) hr = k->hrow;
    }
    if (gemm) {
        scr = hex2_q_gemm_scratch((int)cs->dim);
        if (hex2_q_gemm_scratch((int)cs->max_r) > scr) scr = hex2_q_gemm_scratch((int)cs->max_r);
    }
    for (uint32_t t = 0; t < n; ++t) {
        cs_worker_t *w = &pool->w[t];
        w->cs = cs;
        w->pool = pool;
        w->tid = (int)t;
        w->cpu = cpus ? cpus[t] : -1;
        if (gemm) {
            w->scratch = alloc64(scr);
            w->g = (float *)alloc64((size_t)cs->m_cap * CS_GEMM_CHUNK * sizeof(float));
            w->u = (float *)alloc64((size_t)cs->m_cap * CS_GEMM_CHUNK * sizeof(float));
            if (!w->scratch || !w->g || !w->u) return -1;
        } else {
            w->xq_g = (uint8_t *)alloc64(cs->m_cap * xg);
            w->xq_u = (uint8_t *)alloc64(cs->m_cap * xu);
            w->hq = (uint8_t *)alloc64(cs->m_cap * hr);
            if (!w->xq_g || !w->xq_u || !w->hq) return -1;
            if (cs->has_moe) {
                w->moe_grp = (cs_moe_grp_t *)alloc64((size_t)cs->m_cap * HEX2_MOE_MAX_TOPK * sizeof(cs_moe_grp_t));
                if (!w->moe_grp) return -1;
            }
        }
    }
    for (uint32_t t = 1; t < n; ++t)
        if (pthread_create(&pool->w[t].th, NULL, cs_worker_main, &pool->w[t]) != 0) return -1;
    return 0;
}

hex2_cs_t *hex2_cs_create(uint32_t n_threads, const int *cpus, uint32_t dim, uint32_t m_cap,
                          uint32_t gemm_threads, const int *gemm_cpus,
                          const hex2_cs_layer_t *layers, uint32_t n_split,
                          hex2_mbox_t *mbox, const float *exp_buf, float *part_buf) {
    if (n_threads < 1 || n_threads > CS_MAX_THREADS || n_split == 0 || m_cap == 0) return NULL;
    hex2_cs_t *cs = (hex2_cs_t *)aligned_alloc(64, sizeof(hex2_cs_t));
    if (!cs) return NULL;
    memset(cs, 0, sizeof(*cs));
    cs->dim = dim;
    cs->n_split = n_split;
    cs->m_cap = m_cap;
    cs->mbox = mbox;
    cs->exp_buf = exp_buf;
    cs->part_buf = part_buf;
    cs->evt_next = mbox->cpu_evt;
    cs->layers = (hex2_cs_layer_t *)malloc(n_split * sizeof(hex2_cs_layer_t));
    cs->kern = (cs_kern_t *)calloc(n_split, sizeof(cs_kern_t));
    cs->sync = (cs_sync_t *)alloc64(n_split * sizeof(cs_sync_t));
    if (!cs->layers || !cs->kern || !cs->sync) { hex2_cs_destroy(cs); return NULL; }
    memcpy(cs->layers, layers, n_split * sizeof(hex2_cs_layer_t));
    for (uint32_t j = 0; j < n_split; ++j) {
        if (kern_init(&cs->kern[j], &layers[j], dim) != 0) {
            fprintf(stderr, "co-stream: split layer %u: tensor types %s/%s/%s are not supported (Q4_0, Q4_1, Q8_0, Q4_K, Q6_K)\n",
                    j, hex2_q_type_name(layers[j].type_gate), hex2_q_type_name(layers[j].type_up), hex2_q_type_name(layers[j].type_down));
            hex2_cs_destroy(cs);
            return NULL;
        }
        if (layers[j].R > cs->max_r) cs->max_r = layers[j].R;
        if (layers[j].n_experts > 0U) cs->has_moe = 1;
    }
    if (cs->has_moe) gemm_threads = 0;
    cs->h = (float *)alloc64((size_t)m_cap * cs->max_r * sizeof(float));
    if (!cs->h) { hex2_cs_destroy(cs); return NULL; }
    /* the caller is worker 0 of both pools: pin it, so no spinning worker ever shares its core */
    if (cpus) pin_self(cpus[0]);
    if (pool_init(cs, &cs->rows, n_threads, cpus, 0) != 0) {
        fprintf(stderr, "co-stream: thread setup failed\n");
        hex2_cs_destroy(cs);
        return NULL;
    }
    if (gemm_threads > CS_MAX_THREADS) gemm_threads = CS_MAX_THREADS;
    if (gemm_threads > 1 && m_cap > 1) {
        int gc[CS_MAX_THREADS];
        gc[0] = cpus ? cpus[0] : -1;
        for (uint32_t t = 1; t < gemm_threads; ++t) gc[t] = gemm_cpus ? gemm_cpus[t - 1] : -1;
        int ok = 1;
        for (uint32_t j = 0; j < n_split && ok; ++j) {
            cs_kern_t *k = &cs->kern[j];
            const int kinds[3] = { k->ag, k->au, k->ad };
            for (int i = 0; i < 3 && ok; ++i) {
                const int c = act_kind(kinds[i]);
                hex2_q_acts_t *a = i < 2 ? &cs->ax[c] : &cs->ah[c];
                if (!a->rows) ok = hex2_q_acts_init(a, kinds[i], i < 2 ? (int)dim : (int)cs->max_r, (int)m_cap) == 0;
            }
            /* per-layer view of the h buffers with K = this layer's R */
            k->ah = cs->ah[act_kind(k->ad)];
            k->ah.K = (int)layers[j].R;
            k->ah.row_bytes = k->hrow;
        }
        if (!ok || pool_init(cs, &cs->gemm, gemm_threads, gc, 1) != 0) {
            fprintf(stderr, "co-stream: GEMM path setup failed\n");
            hex2_cs_destroy(cs);
            return NULL;
        }
        cs->use_gemm = 1;
    }
    return cs;
}

void hex2_cs_begin(hex2_cs_t *cs, uint32_t M, uint32_t go_seq) {
    /* every worker of both pools has left the previous step: the counters can be reset */
    wait_count(&cs->rows.exited, cs->rows.started);
    wait_count(&cs->gemm.exited, cs->gemm.started);
    cs_pool_t *pool = (cs->use_gemm && M > 1) ? &cs->gemm : &cs->rows;
    cs->M = M;
    cs->go_seq = go_seq;
    cs->aborted = 0;
    /* set here, not when worker 0 finishes: a late worker may still be in this step then */
    cs->evt_base = cs->evt_next;
    cs->evt_next += cs->n_split;
    if (pool->gemm) {
        for (int c = 0; c < CS_N_ACT; ++c) cs->ax[c].M = (int)M;
        for (uint32_t j = 0; j < cs->n_split; ++j) cs->kern[j].ah.M = (int)M;
    }
    memset((void *)cs->sync, 0, cs->n_split * sizeof(cs_sync_t));
    pool->started += pool->n - 1U;
    __atomic_add_fetch(&pool->go, 1U, __ATOMIC_ACQ_REL);
    if (pool->n > 1) syscall(SYS_futex, (uint32_t *)&pool->go, FUTEX_WAKE_PRIVATE, CS_MAX_THREADS, NULL, NULL, 0);
}

int hex2_cs_finish(hex2_cs_t *cs) {
    if (cs->aborted) return -1;
    cs_pool_t *pool = (cs->use_gemm && cs->M > 1) ? &cs->gemm : &cs->rows;
    if (cs_run_step(cs, &pool->w[0]) != 0) return -1;
    cs->steps++;
    return 0;
}

void hex2_cs_stats(const hex2_cs_t *cs, double *wait_ms_per_step, double *work_ms_per_step) {
    const double n = cs->steps ? (double)cs->steps : 1.0;
    *wait_ms_per_step = cs->t_wait_ns / n * 1e-6;
    *work_ms_per_step = cs->t_work_ns / n * 1e-6;
}

void hex2_cs_reset_stats(hex2_cs_t *cs) {
    cs->t_wait_ns = cs->t_work_ns = 0.0;
    cs->steps = 0;
}

static void pool_destroy(hex2_cs_t *cs, cs_pool_t *pool) {
    if (!pool->n) return;
    __atomic_add_fetch(&pool->go, 1U, __ATOMIC_ACQ_REL);
    syscall(SYS_futex, (uint32_t *)&pool->go, FUTEX_WAKE_PRIVATE, CS_MAX_THREADS, NULL, NULL, 0);
    for (uint32_t t = 1; t < pool->n; ++t) if (pool->w[t].th) pthread_join(pool->w[t].th, NULL);
    for (uint32_t t = 0; t < pool->n; ++t) {
        cs_worker_t *w = &pool->w[t];
        free(w->xq_g); free(w->xq_u); free(w->hq); free(w->moe_grp); free(w->scratch); free(w->g); free(w->u);
    }
    (void)cs;
}

void hex2_cs_destroy(hex2_cs_t *cs) {
    if (!cs) return;
    cs->aborted = 1; /* a worker still waiting for a DSP export (failed step) gives up */
    cs->quit = 1;
    pool_destroy(cs, &cs->rows);
    pool_destroy(cs, &cs->gemm);
    for (int c = 0; c < CS_N_ACT; ++c) { hex2_q_acts_free(&cs->ax[c]); hex2_q_acts_free(&cs->ah[c]); }
    free(cs->h);
    free(cs->sync);
    free(cs->kern);
    free(cs->layers);
    free(cs);
}

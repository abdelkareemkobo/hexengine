/*
 * HexEngine v2 - CDSP layer VM (libhex2_skel.so)
 *
 * serve() polls the workspace mailbox; each posted step executes every layer of the DSP image for
 * M = 1..16 tokens (GEMV path) or, with HEX2_STEP_PREFILL, up to the prefill cap (HMX path, below):
 *   - weights stream through a ring of VTCM slots with DMA64 (bypass on); the producer walks the
 *     program ahead of execution, so the next matmul's chunks (and the next layer's KV staging)
 *     download while RMSNorm / quantization / attention / SwiGLU run;
 *   - the HVX workers (hex2_hvx_pool.c) compute each chunk with the exact grouped-format GEMV;
 *   - CPU_EXPORT / CPU_ADD exchange FP32 vectors with the host's co-streaming threads through the
 *     cached workspace (HVX copies + dccleana / dcinva, flags in the mailbox), never through the
 *     weight DMA queue, whose in-order chain would delay them behind the prefetched weight chunks.
 * Prefill steps reuse the same exact tiles and weight stream with their own VTCM layout: per chunk, the
 * HVX workers dequantize the codes x scales into FP16 HMX weight tiles while this thread runs HMX on the
 * previous chunk (FP16 activations x FP16 weights, FP16 output tiles), and the DMA ring keeps streaming.
 * This thread never executes HVX (compiled with -fno-vectorize); it is the only HMX user.
 */

#include "hex2.h"
#include "hex2_format.h"
#include "hex2_dma.h"
#include "hex2_hvx_pool.h"

#include "AEEStdErr.h"
#include "HAP_compute_res.h"
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "qurt.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HEX2_RING_SLOTS    4U
#define HEX2_PF_RING_SLOTS 2U
#define HEX2_MOE_MAX_GROUPS (HEX2_GEMV_MAX_M * HEX2_MOE_MAX_TOPK)

_Static_assert(sizeof(hex2_header_t) == 168U, "hex2_header_t ABI size");
_Static_assert(sizeof(hex2_vm_inst_t) == 40U, "hex2_vm_inst_t ABI size");
_Static_assert(sizeof(hex2_ext_hdr_t) == 128U, "hex2_ext_hdr_t ABI size");
_Static_assert(sizeof(hex2_expert_loc_t) == 24U, "hex2_expert_loc_t ABI size");
_Static_assert(sizeof(hex2_moe_route_t) == 128U, "hex2_moe_route_t ABI size");
_Static_assert(HEX2_WORK_KV_TABLE_OFF + sizeof(hex2_kv_table_t) <= HEX2_WORK_TAP_OFF,
               "hex2_kv_table_t overlaps HEX2_WORK_TAP_OFF");
_Static_assert(HEX2_WORK_TAP_OFF + HEX2_WORK_TAP_BYTES == HEX2_WORK_IN_OFF,
               "HEX2_WORK_TAP buffer must end at HEX2_WORK_IN_OFF");

typedef struct {
    uint16_t exp_id;
    uint16_t count;
    uint8_t  tok[HEX2_GEMV_MAX_M];
    float    weight[HEX2_GEMV_MAX_M];
} hex2_moe_group_t;

typedef struct {
    const uint8_t *src;   /* DDR */
    uint32_t bytes;
    uint32_t tile0;       /* first tile of the matmul in this chunk */
    uint32_t ntiles;
    uint32_t ksplit;      /* work items per tile (split-K when the chunk has fewer tiles than workers) */
} hex2_chunk_t;

/* Split-K factor for a chunk of nt tiles with nsb superblocks each: minimize HVX rounds per tile of work */
static uint32_t pick_ksplit(uint32_t nt, uint32_t nsb, uint32_t n_workers) {
    if (nt >= n_workers) return 1U;
    if (nsb && nt * nsb <= n_workers) return nsb; /* All superblocks fit in one round. */
    uint32_t best = 1U;
    float best_cost = 1e30f;
    for (uint32_t ks = 1U; ks <= n_workers && ks <= nsb && nt * ks <= HEX2_GEMV_MAX_ITEMS; ++ks) {
        const float cost = (float)((nt * ks + n_workers - 1U) / n_workers) / (float)ks;
        if (cost < best_cost - 1e-6f) { best_cost = cost; best = ks; }
    }
    return best;
}

/* Prefill (HMX) VTCM layout; everything above SEG_SRAM + the step descriptor, overlaying the decode layout */
typedef struct {
    uint32_t mp;            /* max M per prefill step */
    uint32_t kv_staged;     /* whole layer or one DMA window */
    uint32_t e_bytes;       /* one FP16 weight (or native HMX digit) buffer (two, double-buffered) */
    uint32_t slot_bytes;    /* one exact-tile ring slot */
    uint32_t ring_slots;    /* weight ring depth (2 for FP16-only, 3 when native HMX fits) */
    uint32_t off_x, off_q, off_k, off_v, off_g, off_u, off_a, off_au8, off_c, off_bias, off_kv, off_e, off_ring;
} hex2_pf_plan_t;

typedef struct {
    void     *arena_map[HEX2_MAX_ARENAS];
    uint64_t  arena_bytes[HEX2_MAX_ARENAS];
    uint32_t  n_arenas;
    void     *slab[HEX2_MAX_ARENAS];
    uint32_t  slab_bytes[HEX2_MAX_ARENAS], n_slabs;
    hex2_kv_t kv[HEX2_MAX_LAYERS];
    hex2_kv_t cross_kv[HEX2_MAX_LAYERS];
    void     *work_map;
    uint64_t  work_bytes;
    hex2_mbox_t *mbox;
    uint32_t  done_seq;
    uint32_t  evt_exp, evt_add;   /* CPU_EXPORT / CPU_ADD events so far (session-monotonic) */

    uint32_t  vtcm_id;
    uint8_t  *vtcm_base;
    uint32_t  vtcm_bytes;
    int       initialized;

    /* Fixed VTCM layout (sized for m_cap tokens) */
    uint32_t  m_cap;
    hex2_step_desc_t *step;
    float    *slot[HEX2_N_SLOTS];
    uint8_t  *kv_stage;
    uint32_t  kv_rows;
    uint32_t  kv_fmt;
    float    *decode_state;
    /* Cached DDR: everything read with scalar loads (scalar loads from VTCM stall) */
    int8_t   *aq;
    float    *as;
    int32_t  *asum16;
    uint32_t  act_stride;
    float    *rope_c, *rope_s;  /* [m_cap][head_dim] */
    uint32_t  rope_neox;
    void     *gemv_part;    /* split-K partials (cached DDR, HVX only) */
    uint8_t  *ring[HEX2_RING_SLOTS];
    uint32_t  slot_bytes;

    /* Weight stream (static, computed from the manifest at init) */
    hex2_chunk_t *chunks;
    uint32_t  n_chunks;
    uint32_t *inst_chunk0;  /* [n_instructions + 1]: first chunk of each instruction */
    uint32_t  attn_group;
    uint32_t  cross_kv_heads;
    uint32_t  cross_attn_group;

    /* Prefill (HMX) path: pf.mp == 0 when unavailable */
    hex2_pf_plan_t pf;
    const hex2_vm_inst_t *pf_prog;  /* the image's prefill program, else the main program */
    uint32_t  pf_n_inst;
    float    *pf_slot[HEX2_N_SLOTS];  /* FP32 X, Q, K, V (XNORM and OUT exist only as FP16 activation tiles) */
    uint8_t  *pf_a, *pf_au8, *pf_c, *pf_g, *pf_u, *pf_e[2], *pf_bias;
    float    *pf_row_scale;   /* [HEX2_MAX_TOKENS] SwiGLU row scales (cached DDR) */
    float    *pf_a_scale;     /* [HEX2_MAX_TOKENS] native HMX U8 per-row activation scales (cached DDR) */
    uint8_t  *pf_ring[HEX2_RING_SLOTS];
    uint8_t  *pf_kv_stage;
    hex2_chunk_t *pf_chunks;
    uint32_t *pf_inst_chunk0;
    uint32_t  pf_n_chunks;
    uint8_t  *pf_role;      /* per instruction: HEX2_PF_FP32 / HEX2_PF_GATE / HEX2_PF_UP */
    int       hmx_voted, hmx_locked;
    int       hmx_use_lock4;
    unsigned int *hmx_busy;
    uint32_t  hmx_bias_mode; /* 0=none, 1=FP16, 2=N2X, 3=SC, 4=C */
    uint32_t  hmx_w4_shift;

    /* Sparse MoE (Track B; NULL / 0 for dense models) */
    uint32_t          ext_moe_table_off;
    uint32_t          ext_n_experts;
    uint32_t          ext_n_moe_layers;
    uint32_t          ext_expert_ffn_dim;
    float            *moe_logits;     /* cached DDR [m_cap * max_E] */
    hex2_moe_route_t *moe_route;      /* cached DDR [m_cap], 128-B aligned */
    uint32_t         *moe_tok_idx;    /* cached DDR [m_cap] */
    float            *moe_tok_scale;  /* cached DDR [m_cap] */
    int8_t           *moe_aq;         /* cached DDR [m_cap * act_stride] (expert down) */
    float            *moe_as;
    int32_t          *moe_asum16;
    hex2_moe_group_t *moe_groups;     /* [HEX2_MOE_MAX_GROUPS] */

    /* Encoder / ASR (Track C; NULL / 0 for LLM models) */
    uint32_t          is_asr;
    uint32_t          sram_stream;
    const uint8_t    *sram_base;
    const hex2_vm_inst_t *enc_prog;
    uint32_t          enc_n_inst;
    uint32_t          enc_layers, enc_dim, enc_ffn_dim, enc_heads, enc_head_dim, enc_max_seq, enc_conv_kernel;
    uint32_t          enc_has_rel_pos;
    float             enc_ln_eps;
    float             enc_rope_theta;
    hex2_chunk_t     *enc_chunks;
    uint32_t         *enc_inst_chunk0;
    uint32_t          enc_n_chunks;
    /* Encoder native HMX (weight.n:2x / weight.sc) VTCM overlay */
    uint32_t          enc_hmx_ready;
    uint32_t          enc_t_blk;
    uint32_t          enc_e_bytes;
    uint32_t          enc_slot_bytes;
    uint32_t          enc_kv_rows;
    uint32_t          enc_ring_slots;
    uint8_t          *enc_bias;
    uint8_t          *enc_kv_stage;
    uint8_t          *enc_au8;
    uint8_t          *enc_e[2];
    uint8_t          *enc_ring[HEX2_RING_SLOTS];
    float            *enc_a_scale;

    hex2_dmaq_t dmaq;
    hex2_hvx_pool_t hvx_pool;
} hex2_ctx_t;

#define HEX2_PF_FP32 0U /* MATMUL writes FP32 rows (via FP16 output tiles in pf_c) */
#define HEX2_PF_GATE 1U /* FFN gate: FP16 tiles in pf_g */
#define HEX2_PF_UP   2U /* FFN up: FP16 tiles in pf_u */

/* Per-step stream state */
typedef struct {
    hex2_ctx_t *ctx;
    const hex2_vm_inst_t *prog;
    uint32_t n_inst;
    uint32_t kv_dim, cross_kv_dim, kv_rows, kv_fmt, M, pos0, enc_len;
    /* layout of this step (decode or prefill) */
    const hex2_chunk_t *chunks;
    const uint32_t *inst_chunk0;
    uint8_t *const *ring;
    uint8_t *kv_stage;
    uint32_t staged;
    uint32_t prefill, pf_layer;
    uint32_t ring_slots;
    uint32_t multi_seq, seq_single_base, kv_end;
    const uint32_t *seq_base;
    const uint32_t *seq_pos;

    /* producer */
    uint32_t pp;            /* next instruction to prefetch for */
    uint32_t pq;            /* next chunk to issue */
    uint32_t chunk_seq[HEX2_RING_SLOTS];
    uint32_t kv_issued, kv_seq, kv_has_seq;
    /* consumer */
    uint32_t consumed;
    uint32_t dyn_chunks;
    uint32_t attn_done;
    uint32_t wb_seq, wb_pending;
    uint64_t bytes;
    uint64_t dma_idle;
} hex2_stream_t;

AEEResult hex2_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    /* DMA descriptors inside ctx need their 32-byte alignment: calloc only guarantees 8 */
    hex2_ctx_t *ctx = (hex2_ctx_t *)memalign(128, sizeof(*ctx));
    if (!ctx) return AEE_ENOMEMORY;
    memset(ctx, 0, sizeof(*ctx));
    hex2_pin_max_clocks(ctx);
    hex2_dmaq_init(&ctx->dmaq);
    *h = (remote_handle64)(uintptr_t)ctx;
    return AEE_SUCCESS;
}

static void ctx_cleanup(hex2_ctx_t *ctx) {
    if (!ctx) return;
    hex2_dmaq_drain(&ctx->dmaq);
    hex2_hvx_pool_destroy(&ctx->hvx_pool);
    if (ctx->vtcm_id) {
        HAP_compute_res_release_cached(ctx->vtcm_id);
        HAP_compute_res_release(ctx->vtcm_id);
        ctx->vtcm_id = 0U;
        ctx->vtcm_base = NULL;
        ctx->vtcm_bytes = 0U;
    }
    while (ctx->n_slabs) {
        const uint32_t i = --ctx->n_slabs;
        HAP_munmap2(ctx->slab[i], ctx->slab_bytes[i]);
    }
    if (ctx->work_map) {
        HAP_munmap2(ctx->work_map, (size_t)ctx->work_bytes);
        ctx->work_map = NULL;
    }
    while (ctx->n_arenas) {
        ctx->n_arenas--;
        HAP_munmap2(ctx->arena_map[ctx->n_arenas], (size_t)ctx->arena_bytes[ctx->n_arenas]);
        ctx->arena_map[ctx->n_arenas] = NULL;
    }
    ctx->mbox = NULL;
    free(ctx->aq);
    free(ctx->as);
    free(ctx->asum16);
    free(ctx->rope_c);
    free(ctx->rope_s);
    free(ctx->gemv_part);
    ctx->gemv_part = NULL;
    ctx->aq = NULL;
    ctx->as = NULL;
    ctx->asum16 = NULL;
    ctx->rope_c = ctx->rope_s = NULL;
    free(ctx->chunks);
    ctx->chunks = NULL;
    free(ctx->inst_chunk0);
    ctx->inst_chunk0 = NULL;
    free(ctx->pf_chunks);
    ctx->pf_chunks = NULL;
    free(ctx->pf_inst_chunk0);
    ctx->pf_inst_chunk0 = NULL;
    free(ctx->pf_role);
    ctx->pf_role = NULL;
    free(ctx->pf_row_scale);
    ctx->pf_row_scale = NULL;
    free(ctx->pf_a_scale);
    ctx->pf_a_scale = NULL;
    ctx->pf_au8 = NULL;
    ctx->hmx_bias_mode = 0U;
    ctx->hmx_w4_shift = 0xFFFFFFFFU;
    ctx->hmx_use_lock4 = 0;
    ctx->hmx_busy = NULL;
    free(ctx->moe_logits);
    ctx->moe_logits = NULL;
    free(ctx->moe_route);
    ctx->moe_route = NULL;
    free(ctx->moe_tok_idx);
    ctx->moe_tok_idx = NULL;
    free(ctx->moe_tok_scale);
    ctx->moe_tok_scale = NULL;
    free(ctx->moe_aq);
    ctx->moe_aq = NULL;
    free(ctx->moe_as);
    ctx->moe_as = NULL;
    free(ctx->moe_asum16);
    ctx->moe_asum16 = NULL;
    free(ctx->moe_groups);
    ctx->moe_groups = NULL;
    free(ctx->enc_chunks);
    ctx->enc_chunks = NULL;
    free(ctx->enc_inst_chunk0);
    ctx->enc_inst_chunk0 = NULL;
    free(ctx->enc_a_scale);
    ctx->enc_a_scale = NULL;
    ctx->enc_prog = NULL;
    ctx->enc_n_inst = 0U;
    ctx->enc_has_rel_pos = 0U;
    ctx->enc_n_chunks = 0U;
    ctx->enc_hmx_ready = 0U;
    ctx->enc_t_blk = 0U;
    ctx->enc_e_bytes = 0U;
    ctx->enc_slot_bytes = 0U;
    ctx->enc_kv_rows = 0U;
    ctx->enc_ring_slots = 0U;
    ctx->enc_bias = NULL;
    ctx->enc_kv_stage = NULL;
    ctx->enc_au8 = NULL;
    ctx->enc_e[0] = ctx->enc_e[1] = NULL;
    for (uint32_t i = 0U; i < HEX2_RING_SLOTS; ++i) ctx->enc_ring[i] = NULL;
    ctx->cross_kv_heads = 0U;
    ctx->cross_attn_group = 0U;
    ctx->enc_rope_theta = 0.0f;
    ctx->is_asr = 0U;
    ctx->sram_stream = 0U;
    ctx->sram_base = NULL;
    ctx->ext_moe_table_off = 0U;
    ctx->ext_n_experts = 0U;
    ctx->ext_n_moe_layers = 0U;
    ctx->ext_expert_ffn_dim = 0U;
    memset(&ctx->pf, 0, sizeof(ctx->pf));
    if (ctx->hmx_voted) (void)hex2_vote_hmx(ctx, 0);
    ctx->hmx_voted = 0;
    ctx->initialized = 0;
}

AEEResult hex2_release_session(remote_handle64 h) {
    ctx_cleanup((hex2_ctx_t *)(uintptr_t)h);
    return AEE_SUCCESS;
}

AEEResult hex2_close(remote_handle64 h) {
    hex2_ctx_t *ctx = (hex2_ctx_t *)(uintptr_t)h;
    if (ctx) {
        ctx_cleanup(ctx);
        HAP_power_destroy(ctx);
        free(ctx);
    }
    return AEE_SUCCESS;
}

static inline uint32_t align4k(uint32_t x) { return (x + 4095U) & ~4095U; }

/* VTCM bytes needed for everything except the weight ring, for m tokens */
static uint32_t layout_bytes(const hex2_header_t *hdr, uint32_t sram_pin_bytes, uint32_t ffn_max, uint32_t m, uint32_t kv_stage_bytes) {
    const uint32_t q_dim = hdr->n_heads * hdr->head_dim, kv_dim = hdr->n_kv_heads * hdr->head_dim;
    const uint32_t ffn = ffn_max, dim = hdr->dim;
    const uint32_t w_xn = (dim > ffn) ? dim : ffn;
    const uint32_t w_q = (q_dim > ffn) ? q_dim : ffn;
    const uint32_t w_k = (kv_dim > ffn) ? kv_dim : ffn;
    uint32_t b = align4k(sram_pin_bytes) + 4096U;
    b += align4k(m * dim * 4U) + align4k(m * w_xn * 4U) + align4k(m * w_q * 4U) + align4k(m * w_k * 4U)
       + align4k(m * kv_dim * 4U) + align4k(m * q_dim * 4U);
    b += kv_stage_bytes + align4k(m * hdr->n_heads * 2U * sizeof(float));
    return b;
}

/* Split evenly, rounding to whole worker groups when a group fits the slot. */
static uint32_t pick_chunk_tiles(uint32_t ntiles, uint32_t tpc, uint32_t n_workers) {
    if (tpc >= n_workers) tpc -= tpc % n_workers;
    if (ntiles <= tpc) return ntiles;
    if (tpc == 0U) tpc = 1U;
    const uint32_t nc = (ntiles + tpc - 1U) / tpc;
    uint32_t per = (ntiles + nc - 1U) / nc;
    if (per >= n_workers) per = (per + n_workers - 1U) / n_workers * n_workers;
    return per > tpc ? tpc : per;
}

/* Split every matmul (and static router weight) into chunks that fit one ring slot.
 * e_bytes > 0 (prefill): a chunk's FP16 expansion (32 x K x 2 bytes per tile) or native HMX digit
 * tiles (mt64 * 8192/12288 bytes per 64-row tile) must also fit e_bytes. */
static int build_chunks(hex2_ctx_t *ctx, const hex2_vm_inst_t *prog, uint32_t n_inst,
                        uint32_t slot_bytes, uint32_t e_bytes, uint32_t pf_mp, uint32_t native_only_e,
                        hex2_chunk_t **chunks_out, uint32_t **inst_chunk0_out, uint32_t *n_out) {
    uint32_t total = 0U;
    hex2_chunk_t *chunks = NULL;
    uint32_t *inst_chunk0 = NULL;
    const uint32_t mt64 = (pf_mp + 63U) / 64U;
    const uint32_t n_workers = ctx->hvx_pool.n_workers;
    for (int pass = 0; pass < 2; ++pass) {
        uint32_t c = 0U;
        for (uint32_t pc = 0U; pc < n_inst; ++pc) {
            if (pass) inst_chunk0[pc] = c;
            const hex2_vm_inst_t *ins = &prog[pc];
            if (ins->op == HEX2_OP_ROUTER_TOPK) {
                const uint32_t nrows = ins->n;
                if (ins->arena >= ctx->n_arenas || !nrows || !ins->tile_bytes ||
                    ins->w_off + (uint64_t)nrows * ins->tile_bytes > ctx->arena_bytes[ins->arena]) return -1;
                const uint32_t rpc = slot_bytes / ins->tile_bytes;
                if (rpc == 0U) return -1;
                for (uint32_t e0 = 0U; e0 < nrows; e0 += rpc, ++c) {
                    if (!pass) continue;
                    const uint32_t ne = (nrows - e0 < rpc) ? (nrows - e0) : rpc;
                    hex2_chunk_t *ch = &chunks[c];
                    ch->src = (const uint8_t *)ctx->arena_map[ins->arena] + ins->w_off + (uint64_t)e0 * ins->tile_bytes;
                    ch->bytes = ne * ins->tile_bytes;
                    ch->tile0 = e0;
                    ch->ntiles = ne;
                    ch->ksplit = 1U;
                }
                continue;
            }
            if (ins->op != HEX2_OP_MATMUL) continue;
            if (ins->fmt < HEX2_W4G32_Q4_0 || ins->fmt > HEX2_W2_HMX_C ||
                ins->fmt == HEX2_W_FP32 || ins->fmt == HEX2_W_FP16) return -1;
            const uint32_t is_native = hex2_is_native_hmx_fmt(ins->fmt);
            const uint32_t trows = hex2_tile_rows(ins->fmt);
            const uint32_t ntiles = ins->n / trows;
            if (ins->arena >= ctx->n_arenas || !ins->n || !ins->k || (ins->k % 32U) ||
                (ins->n % trows) || !ins->tile_bytes ||
                ins->w_off + (uint64_t)ntiles * ins->tile_bytes > ctx->arena_bytes[ins->arena]) return -1;
            if ((ins->flags & HEX2_MM_FWHT128) && (!is_native || (ins->k % 128U))) return -1;
            if (ins->fmt == HEX2_W4_HMX_N2X && ins->tile_bytes != 32U * ins->k + 1024U) return -1;
            if ((ins->fmt == HEX2_W2_HMX_SC || ins->fmt == HEX2_W2_HMX_C) &&
                ins->tile_bytes != 16U * ins->k + 384U) return -1;
            uint32_t tpc = slot_bytes / ins->tile_bytes;
            const uint32_t use_e = (e_bytes != 0U) && (is_native || !native_only_e);
            if (use_e) {
                const uint32_t tile_e = is_native
                    ? ((mt64 ? mt64 : 1U) * ((ins->fmt == HEX2_W4_HMX_N2X) ? 8192U : 12288U))
                    : (HEX2_TILE_ROWS * ins->k * 2U);
                const uint32_t te = e_bytes / tile_e;
                if (te < tpc) tpc = te;
            }
            if (tpc == 0U) return -1;
            const uint32_t per = pick_chunk_tiles(ntiles, tpc, use_e ? 1U : n_workers);
            for (uint32_t t0 = 0U; t0 < ntiles; t0 += per, ++c) {
                if (!pass) continue;
                const uint32_t nt = (ntiles - t0 < per) ? (ntiles - t0) : per;
                hex2_chunk_t *ch = &chunks[c];
                ch->src = (const uint8_t *)ctx->arena_map[ins->arena] + ins->w_off + (uint64_t)t0 * ins->tile_bytes;
                ch->bytes = nt * ins->tile_bytes;
                ch->tile0 = t0;
                ch->ntiles = nt;
                ch->ksplit = is_native
                    ? 1U
                    : pick_ksplit(nt, ins->k / ((ins->fmt == HEX2_W4G32_Q4_K || ins->fmt == HEX2_W6G16_Q6_K) ? 256U : 64U), n_workers);
            }
        }
        if (!pass) {
            total = c;
            chunks = (hex2_chunk_t *)calloc(total ? total : 1U, sizeof(hex2_chunk_t));
            inst_chunk0 = (uint32_t *)calloc(n_inst + 1U, sizeof(uint32_t));
            *chunks_out = chunks;
            *inst_chunk0_out = inst_chunk0;
            if (!chunks || !inst_chunk0) return -1;
        } else {
            inst_chunk0[n_inst] = c;
        }
    }
    *n_out = total;
    return 0;
}

/* Prefill roles of every MATMUL (gate/up feed the SWIGLU that follows them; the rest write FP32 rows)
 * and a check that the program has the structure the prefill path relies on. */
static int pf_roles(const hex2_vm_inst_t *prog, uint32_t n, uint8_t *role) {
    for (uint32_t pc = 0U; pc < n; ++pc) {
        const hex2_vm_inst_t *in = &prog[pc];
        role[pc] = HEX2_PF_FP32;
        /* MoE and ASR programs use the HVX path (zero impact on dense HMX prefill). */
        if (in->op == HEX2_OP_ROUTER_TOPK || in->op == HEX2_OP_EXPERT_FFN ||
            in->op == HEX2_OP_REL_POS_ATTN || in->op == HEX2_OP_CONV_DW || in->op == HEX2_OP_CROSS_ATTN) return -1;
        if (in->op == HEX2_OP_CPU_EXPORT && (pc == 0U || prog[pc - 1U].op != HEX2_OP_RMSNORM || (prog[pc - 1U].flags & 1U)))
            return -1;
        if (in->op != HEX2_OP_MATMUL) continue;
        const uint32_t s_id = HEX2_MM_SRC(in->flags), d_id = HEX2_MM_DST(in->flags);
        if (s_id != HEX2_SLOT_XNORM && s_id != HEX2_SLOT_OUT &&
            !(hex2_is_native_hmx_fmt(in->fmt) && s_id == HEX2_SLOT_X)) return -1;
        if (pc + 2U < n && prog[pc + 1U].op == HEX2_OP_MATMUL && prog[pc + 2U].op == HEX2_OP_SWIGLU) {
            const hex2_vm_inst_t *up = &prog[pc + 1U], *sw = &prog[pc + 2U];
            if (d_id != HEX2_SLOT_Q || HEX2_MM_DST(up->flags) != HEX2_SLOT_K || s_id != HEX2_SLOT_XNORM ||
                HEX2_MM_SRC(up->flags) != HEX2_SLOT_XNORM || up->n != in->n || sw->n != in->n || up->k != in->k ||
                (in->flags | up->flags) & (HEX2_MM_ADD_TO_DST | HEX2_MM_BIAS)) return -1;
            role[pc] = HEX2_PF_GATE;
            role[pc + 1U] = HEX2_PF_UP;
            pc++;
            continue;
        }
        if (d_id == HEX2_SLOT_XNORM || d_id == HEX2_SLOT_OUT) return -1;
    }
    return 0;
}

static inline uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

/* Prefill VTCM layout for mp tokens from offset base; the weight buffers get what is left
 * (e_bytes >= max(e_floor, 32 x max_fp16_k x 2)). Native HMX formats (N2X / SC) add a compact
 * U8 spatial-major activation buffer (pf_au8; ffn_down reuses dead pf_u) and prefer a 3-slot
 * weight ring for full 3-way DMA || HMX || HVX overlap. Returns 0 if it fits. */
static int pf_plan(const hex2_header_t *hdr, const hex2_vm_inst_t *prog, uint32_t n_inst, const uint8_t *role,
                   uint32_t base, uint32_t usable, uint32_t mp, uint32_t kv_staged, uint32_t e_floor,
                   hex2_pf_plan_t *pl) {
    const uint32_t q_dim = hdr->n_heads * hdr->head_dim, kv_dim = hdr->n_kv_heads * hdr->head_dim, dim = hdr->dim;
    const uint32_t kv_fmt = HEX2_HDR_KV_FMT(hdr->runtime_flags);
    uint32_t ffn_n = 0U, c_n = 0U, max_fp16_k = 0U, max_tile = 0U;
    uint32_t has_native = 0U, has_fp16_mm = 0U, max_native_non_ffn_k = 0U;
    uint32_t after_swiglu = 0U;
    for (uint32_t pc = 0U; pc < n_inst; ++pc) {
        const hex2_vm_inst_t *in = &prog[pc];
        if (in->op == HEX2_OP_SWIGLU) { after_swiglu = 1U; continue; }
        if (in->op == HEX2_OP_RMSNORM || in->op == HEX2_OP_ATTENTION) { after_swiglu = 0U; continue; }
        if (in->op != HEX2_OP_MATMUL) continue;
        max_tile = umax(max_tile, in->tile_bytes);
        if (hex2_is_native_hmx_fmt(in->fmt)) {
            has_native = 1U;
            const uint32_t s_id = HEX2_MM_SRC(in->flags);
            if (!(s_id == HEX2_SLOT_XNORM && after_swiglu))
                max_native_non_ffn_k = umax(max_native_non_ffn_k, in->k);
        } else {
            has_fp16_mm = 1U;
            max_fp16_k = umax(max_fp16_k, in->k);
        }
        if (role[pc] == HEX2_PF_FP32) c_n = umax(c_n, in->n);
        else ffn_n = umax(ffn_n, in->n);
    }
    memset(pl, 0, sizeof(*pl));
    if (mp * dim * 4U > HEX2_WORK_ROWS_BYTES) return -1;
    const uint32_t mt64 = (mp + 63U) / 64U;
    uint32_t off = base;
    pl->off_x = off; off += align4k(mp * dim * 4U);
    const uint32_t u1 = off;
    pl->off_q = u1;
    pl->off_k = pl->off_q + align4k(mp * q_dim * 4U);
    pl->off_v = pl->off_k + align4k(mp * kv_dim * 4U);
    const uint32_t qkv_end = pl->off_v + align4k(mp * kv_dim * 4U);
    pl->off_g = u1;
    const uint32_t g_bytes = align4k(mp * ffn_n * 2U);
    pl->off_u = pl->off_g + g_bytes;
    const uint32_t gu_end = pl->off_u + g_bytes;
    /* pf_c is disjoint in lifetime from pf_u (unused during gate/up; pf_u dead during ffn_down) and sits above qkv */
    pl->off_c = umax(qkv_end, pl->off_u);
    off = umax(gu_end, pl->off_c + align4k(mp * c_n * 2U));
    /* The tail of the up buffer is free until attention has consumed K/V.
     * Keep the window disjoint from the HMX projection output in pf_c. */
    pl->off_kv = pl->off_c + align4k(mp * c_n * 2U);
    if (!kv_staged) off = umax(off, pl->off_kv + hex2_kv_layer_bytes_fmt(32U * HEX2_PF_LT_BLK, kv_dim, kv_fmt));
    pl->off_a = off; off += align4k(mp * umax(dim, q_dim) * 2U);
    if (max_native_non_ffn_k) {
        pl->off_au8 = off;
        off += align4k(mt64 * 64U * max_native_non_ffn_k);
    }
    pl->off_bias = off; off += 4096U;
    if (kv_staged) pl->off_kv = off;
    if (kv_staged) off += hex2_kv_layer_bytes_fmt(hdr->max_seq, kv_dim, kv_fmt);
    if (off >= usable) return -1;
    const uint32_t rem = usable - off;
    /* Two idle FP16 weight buffers hold Q plus at least one head's K^T, V, S and FP32 state.
     * The HMX output goes to pf_a and is normalized in place, so it needs no extra tiles. */
    const uint32_t mqt = hdr->n_heads / hdr->n_kv_heads * (mp / 32U), nv = hdr->head_dim / 32U;
    const uint32_t att = mp * q_dim * 2U + (2U * nv + mqt) * HEX2_PF_LT_BLK * HEX2_HMX_TILE_BYTES
                       + mqt * nv * 4096U + align4k(mqt * 32U * 3U * sizeof(float));
    const uint32_t e_mm = has_fp16_mm ? (HEX2_TILE_ROWS * max_fp16_k * 2U) : (mt64 * 12288U);
    const uint32_t e_min = umax(umax(e_mm, e_floor), (att + 1U) / 2U);
    const uint32_t rs_hi = has_native ? 3U : HEX2_PF_RING_SLOTS;
    for (uint32_t rs = rs_hi; rs >= HEX2_PF_RING_SLOTS; --rs) {
        const uint32_t n_pass = (has_native && !has_fp16_mm) ? 2U : 1U;
        for (uint32_t pass = 0U; pass < n_pass; ++pass) {
            const uint32_t s_floor = (pass == 0U && has_native && !has_fp16_mm) ? umax(max_tile, 512U * 1024U) : max_tile;
            for (uint32_t e = (rem / 2U) & ~65535U; e >= e_min && e >= 65536U; e -= 65536U) {
                uint32_t s = s_floor;
                if (has_fp16_mm) {
                    for (uint32_t pc = 0U; pc < n_inst; ++pc) {
                        const hex2_vm_inst_t *in = &prog[pc];
                        if (in->op != HEX2_OP_MATMUL || hex2_is_native_hmx_fmt(in->fmt)) continue;
                        uint32_t t = e / (HEX2_TILE_ROWS * in->k * 2U);
                        if (t > in->n / HEX2_TILE_ROWS) t = in->n / HEX2_TILE_ROWS;
                        s = umax(s, t * in->tile_bytes);
                    }
                }
                s = align4k(s);
                /* +4 KiB gap between pf_e[0] and pf_e[1] prevents power-of-2 (e.g. 1 MiB) VTCM bank aliasing */
                const uint32_t e_gap = ((e & (e - 1U)) == 0U) ? 4096U : 0U;
                if (2U * e + e_gap + rs * s <= rem) {
                    pl->mp = mp;
                    pl->kv_staged = kv_staged;
                    pl->e_bytes = e;
                    pl->ring_slots = rs;
                    pl->slot_bytes = has_native ? (((rem - 2U * e - e_gap) / rs) & ~4095U) : s;
                    pl->off_e = off;
                    pl->off_ring = off + 2U * e + e_gap;
                    return 0;
                }
            }
        }
    }
    return -1;
}

static inline void dc_inv_range(const void *p, uint32_t bytes) {
    for (uint32_t l = 0U; l < bytes; l += 32U) __asm__ volatile("dcinva(%0)" :: "r"((const uint8_t *)p + l) : "memory");
}

AEEResult hex2_init_session(
    remote_handle64 h,
    int32 work_fd, uint64 work_bytes,
    uint32 *vtcm_granted_bytes, uint32 *max_tokens, uint32 *prefill_caps) {
    hex2_ctx_t *ctx = (hex2_ctx_t *)(uintptr_t)h;
    if (!ctx) return AEE_EBADPARM;
    ctx_cleanup(ctx);
    *vtcm_granted_bytes = 0U;
    *max_tokens = 0U;
    *prefill_caps = 0U;
    if (work_fd < 0 || work_bytes != HEX2_WORK_KV_OFF) return AEE_EBADPARM;

    void *w = HAP_mmap2(NULL, (size_t)work_bytes, HAP_PROT_READ | HAP_PROT_WRITE, 0, work_fd, 0);
    if (!w || w == (void *)-1) return AEE_ENOMEMORY;
    ctx->work_map = w;
    ctx->work_bytes = work_bytes;
    ctx->mbox = (hex2_mbox_t *)((uint8_t *)w + HEX2_WORK_MBOX_OFF);
    dc_inv_range(ctx->mbox, (uint32_t)sizeof(hex2_mbox_t));
    ctx->done_seq = ctx->mbox->go_seq;
    ctx->evt_exp = ctx->mbox->dsp_evt;
    ctx->evt_add = ctx->mbox->cpu_evt;

    const hex2_arena_table_t *at = (const hex2_arena_table_t *)((uint8_t *)w + HEX2_WORK_ARENA_OFF);
    dc_inv_range(at, (uint32_t)sizeof(*at));
    if (at->n == 0U || at->n > HEX2_MAX_ARENAS) { ctx_cleanup(ctx); return AEE_EBADPARM; }
    for (uint32_t i = 0U; i < at->n; ++i) {
        void *m = HAP_mmap2(NULL, (size_t)at->a[i].bytes, HAP_PROT_READ, 0, at->a[i].fd, 0);
        if (!m || m == (void *)-1) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        ctx->arena_map[i] = m;
        ctx->arena_bytes[i] = at->a[i].bytes;
        ctx->n_arenas = i + 1U;
    }

    const hex2_header_t *hdr = (const hex2_header_t *)ctx->arena_map[0];
    if (hdr->magic != HEX2_MAGIC || hdr->version != HEX2_VERSION ||
        hdr->manifest_off + hdr->manifest_bytes > ctx->arena_bytes[0] || hdr->sram_off + hdr->sram_bytes > ctx->arena_bytes[0] ||
        ((uint64_t)hdr->n_instructions + (uint64_t)hdr->pf_n_instructions) * sizeof(hex2_vm_inst_t) > hdr->manifest_bytes ||
        hdr->max_seq < 128U || hdr->max_seq > HEX2_MAX_SEQ || hdr->max_seq % 32U ||
        (hdr->head_dim != 64U && hdr->head_dim != 128U) || !hdr->n_layers || hdr->n_layers > HEX2_MAX_LAYERS ||
        !hdr->n_kv_heads || !hdr->n_heads || hdr->n_heads % hdr->n_kv_heads || hdr->n_heads > 8192U / hdr->head_dim ||
        (hdr->n_kv_heads * hdr->head_dim) % 128U) {
        ctx_cleanup(ctx);
        return AEE_EBADPARM;
    }
    const uint32_t kv_fmt = HEX2_HDR_KV_FMT(hdr->runtime_flags);
    if (kv_fmt != HEX2_KV_Q8_0 && kv_fmt != HEX2_KV_Q4_0) {
        ctx_cleanup(ctx);
        return AEE_EBADPARM;
    }
    const hex2_ext_hdr_t *ext = NULL;
    if (hdr->ext_off != 0U) {
        if ((hdr->ext_off & 63U) != 0U || (uint64_t)hdr->ext_off + sizeof(hex2_ext_hdr_t) > ctx->arena_bytes[0]) {
            ctx_cleanup(ctx);
            return AEE_EBADPARM;
        }
        ext = (const hex2_ext_hdr_t *)((const uint8_t *)ctx->arena_map[0] + hdr->ext_off);
        if (ext->magic != HEX2_EXT_MAGIC || ext->size < sizeof(hex2_ext_hdr_t)) {
            ctx_cleanup(ctx);
            return AEE_EBADPARM;
        }
        ctx->ext_moe_table_off = ext->moe_table_off;
        ctx->ext_n_experts = ext->n_experts;
        ctx->ext_n_moe_layers = ext->n_moe_layers;
        ctx->ext_expert_ffn_dim = ext->expert_ffn_dim;
        if ((hdr->runtime_flags & HEX2_HDR_MOE) && ext->moe_table_off != 0U) {
            const uint64_t tbytes = (uint64_t)ext->n_moe_layers * ext->n_experts * sizeof(hex2_expert_loc_t);
            if ((uint64_t)ext->moe_table_off + tbytes > ctx->arena_bytes[0]) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
        }
        if (hdr->runtime_flags & HEX2_HDR_ASR) {
            if (!ext->enc_layers || !ext->enc_dim || !ext->enc_ffn_dim || !ext->enc_heads || !ext->enc_head_dim ||
                !ext->enc_max_seq || !ext->enc_n_inst ||
                hdr->pf_n_instructions != 0U ||
                (ext->enc_dim % 32U) || (ext->enc_ffn_dim % 32U) ||
                (ext->enc_head_dim % 32U) || ext->enc_head_dim > 256U ||
                ext->enc_heads * ext->enc_head_dim != ext->enc_dim ||
                2U * hdr->n_layers > HEX2_MAX_LAYERS ||
                ((uint64_t)hdr->n_instructions + (uint64_t)ext->enc_n_inst) * sizeof(hex2_vm_inst_t) > hdr->manifest_bytes) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
            ctx->is_asr = 1U;
            ctx->enc_layers = ext->enc_layers;
            ctx->enc_dim = ext->enc_dim;
            ctx->enc_ffn_dim = ext->enc_ffn_dim;
            ctx->enc_heads = ext->enc_heads;
            ctx->enc_head_dim = ext->enc_head_dim;
            ctx->enc_max_seq = ext->enc_max_seq;
            ctx->enc_n_inst = ext->enc_n_inst;
            ctx->enc_conv_kernel = ext->enc_conv_kernel;
            ctx->enc_ln_eps = ext->enc_ln_eps > 0.0f ? ext->enc_ln_eps : 1e-5f;
            ctx->enc_rope_theta = ext->enc_rope_theta > 0.0f ? ext->enc_rope_theta : 10000.0f;
        }
    }
    ctx->cross_kv_heads = (ext && ext->cross_kv_heads) ? ext->cross_kv_heads : hdr->n_kv_heads;
    if (!ctx->cross_kv_heads || (hdr->n_heads % ctx->cross_kv_heads) ||
        (ctx->cross_kv_heads * hdr->head_dim) % 128U) {
        ctx_cleanup(ctx);
        return AEE_EBADPARM;
    }
    const uint32_t ffn_max = umax(hdr->ffn_dim, ctx->ext_expert_ffn_dim);
    ctx->kv_fmt = kv_fmt;
    const uint32_t self_kv_dim = hdr->n_kv_heads * hdr->head_dim;
    const uint32_t cross_kv_dim = ctx->cross_kv_heads * hdr->head_dim;
    const uint32_t kv_alloc_dim = umax(self_kv_dim, cross_kv_dim);
    const uint32_t kv_full = hex2_kv_layer_bytes_fmt(hdr->max_seq, kv_alloc_dim, kv_fmt);
    const hex2_kv_table_t *kt = (const hex2_kv_table_t *)((uint8_t *)w + HEX2_WORK_KV_TABLE_OFF);
    dc_inv_range(kt, sizeof(*kt));
    if (!kt->slabs.n || kt->slabs.n > HEX2_MAX_ARENAS) { ctx_cleanup(ctx); return AEE_EBADPARM; }
    for (uint32_t i = 0; i < kt->slabs.n; ++i) {
        const uint64_t n = kt->slabs.a[i].bytes;
        if (!n || n > HEX2_ARENA_MAX_BYTES || n % kv_full) { ctx_cleanup(ctx); return AEE_EBADPARM; }
        void *m = HAP_mmap2(NULL, (size_t)n, HAP_PROT_READ | HAP_PROT_WRITE, 0, kt->slabs.a[i].fd, 0);
        if (!m || m == (void *)-1) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        ctx->slab[i] = m;
        ctx->slab_bytes[i] = (uint32_t)n;
        ctx->n_slabs++;
    }
    const uint32_t total_kv_layers = ctx->is_asr ? (2U * hdr->n_layers) : hdr->n_layers;
    for (uint32_t l = 0; l < total_kv_layers; ++l) {
        const uint32_t a = kt->arena[l], off = kt->off[l];
        if (a >= ctx->n_slabs || off % kv_full || off > ctx->slab_bytes[a] - kv_full) {
            ctx_cleanup(ctx);
            return AEE_EBADPARM;
        }
        if (l < hdr->n_layers) {
            ctx->kv[l] = hex2_kv_view_fmt((uint8_t *)ctx->slab[a] + off, hdr->max_seq, self_kv_dim, kv_fmt);
        } else {
            ctx->cross_kv[l - hdr->n_layers] = hex2_kv_view_fmt((uint8_t *)ctx->slab[a] + off, hdr->max_seq, cross_kv_dim, kv_fmt);
        }
    }
    ctx->sram_stream = ((hdr->runtime_flags & HEX2_HDR_SRAM_STREAM) != 0U || hdr->sram_bytes > 1536U * 1024U) ? 1U : 0U;
    const uint32_t sram_pin_bytes = ctx->sram_stream ? 0U : (uint32_t)hdr->sram_bytes;

    /* VTCM as one 8 MiB page with HMX (HMX deep reads stay inside one mapping); on 4 MiB VTCM
     * devices (e.g. v79) try one 4 MiB page with HMX before falling back to 4 MiB without HMX. */
    const uint32_t want = 8U * 1024U * 1024U;
    const uint32_t want4 = 4U * 1024U * 1024U;
    compute_res_attr_t attr;
    unsigned int id = 0U;
    int with_hmx = 0;
    for (int attempt = 0; attempt < 3 && !id; ++attempt) {
#if __HEXAGON_ARCH__ >= 81
        const int rc = HAP_compute_res_attr_init(&attr);
#else
        /* The SDK wrapper references compute_resource_attr_init_v2, absent on v79. */
        const int rc = compute_resource_attr_init(&attr);
#endif
        if (rc != 0) { ctx_cleanup(ctx); return AEE_EFAILED; }
        HAP_compute_res_attr_set_serialize(&attr, 0);
        HAP_compute_res_attr_set_cache_mode(&attr, 1);
        if (attempt == 0) {
            HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, want, want);
            with_hmx = HAP_compute_res_attr_set_hmx_param(&attr, 1) == 0;
        } else if (attempt == 1) {
            HAP_compute_res_attr_set_vtcm_param_v2(&attr, want4, want4, want4);
            with_hmx = HAP_compute_res_attr_set_hmx_param(&attr, 1) == 0;
        } else {
            HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, want4, 4096U);
            with_hmx = 0;
        }
        id = HAP_compute_res_acquire(&attr, 1000000);
    }
    if (!id) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
    void *vptr = NULL;
    unsigned int usable = 0U;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vptr, &usable) != 0 || !vptr) {
        HAP_compute_res_release(id);
        ctx_cleanup(ctx);
        return AEE_ENOMEMORY;
    }
    if (HAP_compute_res_acquire_cached(id, 1000000) != 0) {
        HAP_compute_res_release(id);
        ctx_cleanup(ctx);
        return AEE_EFAILED;
    }
    ctx->vtcm_id = id;
    ctx->vtcm_base = (uint8_t *)vptr;
    ctx->vtcm_bytes = usable;
    ctx->sram_base = ctx->sram_stream ? ((const uint8_t *)ctx->arena_map[0] + hdr->sram_off) : ctx->vtcm_base;
    *vtcm_granted_bytes = usable;

    /* Pick the token capacity and KV staging so that the ring keeps >= 4 slots of >= 512 KiB
     * (and every tile fits a slot). KV is staged in VTCM when it fits; otherwise streamed in two DMA windows. */
    const hex2_vm_inst_t *prog = (const hex2_vm_inst_t *)((const uint8_t *)ctx->arena_map[0] + hdr->manifest_off);
    if (ctx->is_asr) {
        ctx->enc_prog = prog + hdr->n_instructions;
        uint32_t enc_has_rel_pos = 0U;
        for (uint32_t pc = 0U; pc < ctx->enc_n_inst; ++pc) {
            if (ctx->enc_prog[pc].op == HEX2_OP_REL_POS_ATTN) {
                enc_has_rel_pos = 1U;
                break;
            }
        }
        ctx->enc_has_rel_pos = enc_has_rel_pos;
        const uint32_t enc_slot_lim = enc_has_rel_pos ? 8U : HEX2_N_SLOTS;
        for (uint32_t pc = 0U; pc < ctx->enc_n_inst; ++pc) {
            const hex2_vm_inst_t *ins = &ctx->enc_prog[pc];
            if (ins->op == HEX2_OP_RMSNORM) {
                if (HEX2_NORM_SRC(ins->flags) >= enc_slot_lim) {
                    ctx_cleanup(ctx);
                    return AEE_EBADPARM;
                }
            } else if (ins->op == HEX2_OP_MATMUL) {
                if (HEX2_MM_SRC(ins->flags) >= enc_slot_lim || HEX2_MM_DST(ins->flags) >= enc_slot_lim) {
                    ctx_cleanup(ctx);
                    return AEE_EBADPARM;
                }
            }
        }
    }
    uint32_t max_tile = 0U, max_e = 0U, has_moe_ffn = 0U;
    const uint64_t moe_tbl_bytes = (ext && ext->moe_table_off)
        ? (uint64_t)ext->n_moe_layers * ext->n_experts * sizeof(hex2_expert_loc_t) : 0ULL;
    const uint32_t dec_scan_n = hdr->n_instructions + hdr->pf_n_instructions;
    const uint32_t scan_n_inst = dec_scan_n + ctx->enc_n_inst;
    for (uint32_t pc = 0U; pc < scan_n_inst; ++pc) {
        const hex2_vm_inst_t *ins = &prog[pc];
        if (ins->op == HEX2_OP_ATTENTION) {
            const uint32_t layer_lim = (ctx->is_asr && pc >= dec_scan_n) ? ctx->enc_layers : hdr->n_layers;
            if (ins->layer >= layer_lim) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
        } else if (ins->op == HEX2_OP_CROSS_ATTN && ins->layer >= hdr->n_layers) {
            ctx_cleanup(ctx);
            return AEE_EBADPARM;
        }
        if (ins->op == HEX2_OP_MATMUL && ins->tile_bytes > max_tile) max_tile = ins->tile_bytes;
        if (ins->op == HEX2_OP_ROUTER_TOPK) {
            const uint32_t eb = (ins->fmt == HEX2_W_FP16) ? 2U : (ins->fmt == HEX2_W_FP32) ? 4U : 0U;
            if (!eb || !ins->n || ins->k != hdr->dim || !ins->aux0 || ins->aux0 > HEX2_MOE_MAX_TOPK ||
                ins->tile_bytes != ins->k * eb || ins->arena >= ctx->n_arenas ||
                ins->w_off + (uint64_t)ins->n * ins->tile_bytes > ctx->arena_bytes[ins->arena]) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
            if (ins->n > max_e) max_e = ins->n;
            if (ins->tile_bytes > max_tile) max_tile = ins->tile_bytes;
        } else if (ins->op == HEX2_OP_EXPERT_FFN) {
            const uint32_t gu_fmt = HEX2_EFFN_GU_FMT(ins->fmt), dn_fmt = HEX2_EFFN_DN_FMT(ins->fmt);
            const uint32_t E = ins->aux1;
            if (!ext || !ext->moe_table_off || !E || !ins->n || !ins->k ||
                (ins->n % HEX2_TILE_ROWS) || (ins->k % HEX2_TILE_ROWS) ||
                gu_fmt < HEX2_W4G32_Q4_0 || gu_fmt > HEX2_W8G32_Q8_0 ||
                dn_fmt < HEX2_W4G32_Q4_0 || dn_fmt > HEX2_W8G32_Q8_0 ||
                !ins->tile_bytes || !ins->aux0 ||
                ins->w_off + (uint64_t)E * sizeof(hex2_expert_loc_t) > moe_tbl_bytes) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
            const hex2_expert_loc_t *etab = (const hex2_expert_loc_t *)((const uint8_t *)ctx->arena_map[0] +
                                                                        ext->moe_table_off + ins->w_off);
            const uint64_t gu_bytes = (uint64_t)(ins->n / HEX2_TILE_ROWS) * ins->tile_bytes;
            const uint64_t dn_bytes = (uint64_t)(ins->k / HEX2_TILE_ROWS) * ins->aux0;
            for (uint32_t e = 0U; e < E; ++e) {
                if (etab[e].gate_arena >= ctx->n_arenas || etab[e].up_arena >= ctx->n_arenas ||
                    etab[e].down_arena >= ctx->n_arenas ||
                    (uint64_t)etab[e].gate_off + gu_bytes > ctx->arena_bytes[etab[e].gate_arena] ||
                    (uint64_t)etab[e].up_off   + gu_bytes > ctx->arena_bytes[etab[e].up_arena] ||
                    (uint64_t)etab[e].down_off + dn_bytes > ctx->arena_bytes[etab[e].down_arena]) {
                    ctx_cleanup(ctx);
                    return AEE_EBADPARM;
                }
            }
            if (ins->tile_bytes > max_tile) max_tile = ins->tile_bytes;
            if (ins->aux0 > max_tile) max_tile = ins->aux0;
            has_moe_ffn = 1U;
        }
    }
    const uint32_t min_slot = umax(max_tile, 512U * 1024U);
    static const uint32_t m_opts[] = { HEX2_GEMV_MAX_M, 8U, 4U, 1U };
    const uint32_t tile_rows = (hex2_kv_q_stride(kv_alloc_dim, kv_fmt) <= 512U) ? HEX2_KV_TILE_POS : HEX2_KV_TILE_POS / 2U;
    uint32_t m_cap = 0U, kv_bytes = 0U;
    for (uint32_t i = 0; i < 4U && !m_cap; ++i) {
        for (uint32_t tiled = 0; tiled < 2U; ++tiled) {
            const uint32_t kvb = tiled ? 2U * hex2_kv_layer_bytes_fmt(tile_rows, kv_alloc_dim, kv_fmt) : kv_full;
            const uint32_t need = layout_bytes(hdr, sram_pin_bytes, ffn_max, m_opts[i], kvb);
            if (need < usable && (usable - need) / HEX2_RING_SLOTS >= min_slot) {
                m_cap = m_opts[i];
                kv_bytes = kvb;
                ctx->kv_rows = tiled ? tile_rows : hdr->max_seq;
                break;
            }
        }
    }
    if (!m_cap) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }

    uint8_t *v = ctx->vtcm_base;
    uint32_t off = 0U;
    if (sram_pin_bytes) memcpy(v, (const uint8_t *)ctx->arena_map[0] + hdr->sram_off, sram_pin_bytes);
    off = align4k(sram_pin_bytes);
    ctx->step = (hex2_step_desc_t *)(v + off); off += 4096U;
    {
        const uint32_t q_dim = hdr->n_heads * hdr->head_dim, ffn = ffn_max, dim = hdr->dim;
        const uint32_t widths[HEX2_N_SLOTS] = {
            dim, (dim > ffn) ? dim : ffn, (q_dim > ffn) ? q_dim : ffn, (self_kv_dim > ffn) ? self_kv_dim : ffn, self_kv_dim, q_dim,
        };
        for (uint32_t s = 0U; s < HEX2_N_SLOTS; ++s) {
            ctx->slot[s] = (float *)(v + off);
            off += align4k(m_cap * widths[s] * 4U);
        }
    }
    ctx->act_stride = (umax(hdr->max_k, umax(hdr->dim, ffn_max)) + 127U) & ~127U;
    ctx->aq = (int8_t *)memalign(128, m_cap * ctx->act_stride);
    ctx->as = (float *)memalign(128, m_cap * (ctx->act_stride / 32U) * 4U);
    ctx->asum16 = (int32_t *)memalign(128, m_cap * (ctx->act_stride / 16U) * 4U);
    if (max_e > 0U) {
        ctx->moe_logits = (float *)memalign(128, m_cap * max_e * sizeof(float));
        ctx->moe_route = (hex2_moe_route_t *)memalign(128, m_cap * sizeof(hex2_moe_route_t));
        ctx->moe_tok_idx = (uint32_t *)memalign(128, m_cap * sizeof(uint32_t));
        ctx->moe_tok_scale = (float *)memalign(128, m_cap * sizeof(float));
        if (!ctx->moe_logits || !ctx->moe_route || !ctx->moe_tok_idx || !ctx->moe_tok_scale) {
            ctx_cleanup(ctx);
            return AEE_ENOMEMORY;
        }
        if (has_moe_ffn) {
            ctx->moe_aq = (int8_t *)memalign(128, m_cap * ctx->act_stride);
            ctx->moe_as = (float *)memalign(128, m_cap * (ctx->act_stride / 32U) * 4U);
            ctx->moe_asum16 = (int32_t *)memalign(128, m_cap * (ctx->act_stride / 16U) * 4U);
            ctx->moe_groups = (hex2_moe_group_t *)calloc(HEX2_MOE_MAX_GROUPS, sizeof(hex2_moe_group_t));
            if (!ctx->moe_aq || !ctx->moe_as || !ctx->moe_asum16 || !ctx->moe_groups) {
                ctx_cleanup(ctx);
                return AEE_ENOMEMORY;
            }
        }
    }
    /* Prefill layout above SEG_SRAM + step descriptor: prefer M = 64, staged KV only with >= 1 MiB weight buffers */
    const uint32_t pf_base = align4k(sram_pin_bytes) + 4096U;
    ctx->pf_prog = hdr->pf_n_instructions ? prog + hdr->n_instructions : prog;
    ctx->pf_n_inst = hdr->pf_n_instructions ? hdr->pf_n_instructions : hdr->n_instructions;
    if (with_hmx && !ctx->is_asr) {
        ctx->pf_role = (uint8_t *)calloc(ctx->pf_n_inst + 1U, 1U);
        if (!ctx->pf_role) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        if (pf_roles(ctx->pf_prog, ctx->pf_n_inst, ctx->pf_role) == 0) {
            static const uint32_t pf_opts[4][3] = {
                { 64U, 1U, 1024U * 1024U }, { 64U, 0U, 0U }, { 32U, 1U, 1024U * 1024U }, { 32U, 0U, 0U },
            };
            for (uint32_t i = 0U; i < 4U && !ctx->pf.mp; ++i)
                (void)pf_plan(hdr, ctx->pf_prog, ctx->pf_n_inst, ctx->pf_role, pf_base, usable,
                              pf_opts[i][0], pf_opts[i][1], pf_opts[i][2], &ctx->pf);
        }
    }
    const uint32_t rows_cap = umax(m_cap, ctx->pf.mp);
    ctx->rope_c = (float *)memalign(128, rows_cap * hdr->head_dim * 4U);
    ctx->rope_s = (float *)memalign(128, rows_cap * hdr->head_dim * 4U);
    ctx->gemv_part = memalign(128, HEX2_GEMV_MAX_ITEMS * m_cap * 128U);
    if (!ctx->aq || !ctx->as || !ctx->asum16 || !ctx->rope_c || !ctx->rope_s || !ctx->gemv_part) {
        ctx_cleanup(ctx);
        return AEE_ENOMEMORY;
    }
    ctx->rope_neox = 0U;
    for (uint32_t pc = 0U; pc < hdr->n_instructions; ++pc) {
        if (prog[pc].op == HEX2_OP_ATTENTION) { ctx->rope_neox = (prog[pc].flags & HEX2_ATT_NEOX) ? 1U : 0U; break; }
    }
    ctx->decode_state = (float *)(v + off);
    off += align4k(m_cap * hdr->n_heads * 2U * sizeof(float));
    ctx->kv_stage = v + off;
    off += kv_bytes;
    ctx->slot_bytes = ((usable - off) / HEX2_RING_SLOTS) & ~4095U;
    for (uint32_t s = 0U; s < HEX2_RING_SLOTS; ++s) ctx->ring[s] = v + off + s * ctx->slot_bytes;
    ctx->m_cap = m_cap;

    if (hex2_hvx_pool_init(&ctx->hvx_pool) != 0) {
        ctx_cleanup(ctx);
        return AEE_EFAILED;
    }
    if (build_chunks(ctx, prog, hdr->n_instructions, ctx->slot_bytes, 0U, 0U, 0U, &ctx->chunks, &ctx->inst_chunk0, &ctx->n_chunks) != 0) {
        ctx_cleanup(ctx);
        return AEE_ENOMEMORY;
    }
    if (ctx->is_asr) {
        uint32_t enc_has_native = 0U, enc_max_native_k = 0U, enc_max_tile = 0U;
        for (uint32_t pc = 0U; pc < ctx->enc_n_inst; ++pc) {
            const hex2_vm_inst_t *ins = &ctx->enc_prog[pc];
            if (ins->op != HEX2_OP_MATMUL) continue;
            enc_max_tile = umax(enc_max_tile, ins->tile_bytes);
            if (hex2_is_native_hmx_fmt(ins->fmt)) {
                enc_has_native = 1U;
                enc_max_native_k = umax(enc_max_native_k, ins->k);
            }
        }
        if (with_hmx && enc_has_native) {
            const uint32_t enc_kv_rows = 128U;
            const uint32_t enc_kv_bytes = align4k(hex2_kv_layer_bytes_fmt(enc_kv_rows, kv_alloc_dim, kv_fmt));
            const uint32_t enc_base = pf_base;
            const uint32_t enc_slot_floor = umax(enc_max_tile, 256U * 1024U);
            static const uint32_t enc_opts[5][2] = {
                { 512U * 1024U, 256U },
                { 512U * 1024U, 128U },
                { 256U * 1024U, 128U },
                { 256U * 1024U,  64U },
                { 128U * 1024U,  64U },
            };
            for (uint32_t i = 0U; i < 5U; ++i) {
                const uint32_t eb = enc_opts[i][0];
                const uint32_t tb = enc_opts[i][1];
                if (tb > 128U && enc_max_native_k > 4096U) continue;
                const uint32_t e_gap = ((eb & (eb - 1U)) == 0U) ? 4096U : 0U;
                const uint32_t au8_bytes = align4k(tb * enc_max_native_k);
                uint32_t eoff = enc_base;
                const uint32_t off_bias = eoff; eoff += 4096U;
                const uint32_t off_kv = eoff;   eoff += enc_kv_bytes;
                const uint32_t off_e0 = eoff;   eoff += eb + e_gap;
                const uint32_t off_e1 = eoff;   eoff += eb;
                const uint32_t off_au8 = eoff;  eoff += au8_bytes;
                if (eoff >= usable) continue;
                const uint32_t sb = ((usable - eoff) / 3U) & ~4095U;
                if (sb < enc_slot_floor) continue;
                ctx->hmx_voted = hex2_vote_hmx(ctx, 1) == 0;
                if (!ctx->hmx_voted) break;
                ctx->enc_a_scale = (float *)memalign(128, tb * sizeof(float));
                if (!ctx->enc_a_scale) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
                ctx->enc_hmx_ready = 1U;
                ctx->enc_t_blk = tb;
                ctx->enc_e_bytes = eb;
                ctx->enc_slot_bytes = sb;
                ctx->enc_kv_rows = enc_kv_rows;
                ctx->enc_ring_slots = 3U;
                ctx->enc_bias = v + off_bias;
                ctx->enc_kv_stage = v + off_kv;
                ctx->enc_e[0] = v + off_e0;
                ctx->enc_e[1] = v + off_e1;
                ctx->enc_au8 = v + off_au8;
                for (uint32_t rs = 0U; rs < 3U; ++rs) ctx->enc_ring[rs] = v + eoff + rs * sb;
                break;
            }
        }
        const uint32_t enc_sb = ctx->enc_hmx_ready ? ctx->enc_slot_bytes : ctx->slot_bytes;
        const uint32_t enc_eb = ctx->enc_hmx_ready ? ctx->enc_e_bytes : 0U;
        const uint32_t enc_mp = ctx->enc_hmx_ready ? 64U : 0U;
        if (build_chunks(ctx, ctx->enc_prog, ctx->enc_n_inst, enc_sb, enc_eb, enc_mp, ctx->enc_hmx_ready,
                         &ctx->enc_chunks, &ctx->enc_inst_chunk0, &ctx->enc_n_chunks) != 0) {
            ctx_cleanup(ctx);
            return AEE_ENOMEMORY;
        }
    }
    if (ctx->pf.mp) {
        const hex2_pf_plan_t *pl = &ctx->pf;
        if (build_chunks(ctx, ctx->pf_prog, ctx->pf_n_inst, pl->slot_bytes, pl->e_bytes, pl->mp, 0U,
                         &ctx->pf_chunks, &ctx->pf_inst_chunk0, &ctx->pf_n_chunks) != 0) {
            ctx_cleanup(ctx);
            return AEE_ENOMEMORY;
        }
        ctx->pf_slot[HEX2_SLOT_X] = (float *)(v + pl->off_x);
        ctx->pf_slot[HEX2_SLOT_Q] = (float *)(v + pl->off_q);
        ctx->pf_slot[HEX2_SLOT_K] = (float *)(v + pl->off_k);
        ctx->pf_slot[HEX2_SLOT_V] = (float *)(v + pl->off_v);
        ctx->pf_slot[HEX2_SLOT_OUT] = NULL;
        ctx->pf_slot[HEX2_SLOT_XNORM] = NULL;
        ctx->pf_g = v + pl->off_g;
        ctx->pf_u = v + pl->off_u;
        ctx->pf_a = v + pl->off_a;
        ctx->pf_au8 = pl->off_au8 ? (v + pl->off_au8) : NULL;
        ctx->pf_c = v + pl->off_c;
        ctx->pf_bias = v + pl->off_bias;
        ctx->pf_kv_stage = v + pl->off_kv;
        ctx->pf_e[0] = v + pl->off_e;
        ctx->pf_e[1] = v + pl->off_e + pl->e_bytes + (((pl->e_bytes & (pl->e_bytes - 1U)) == 0U) ? 4096U : 0U);
        ctx->pf_row_scale = (float *)memalign(128, HEX2_MAX_TOKENS * sizeof(float));
        ctx->pf_a_scale = (float *)memalign(128, HEX2_MAX_TOKENS * sizeof(float));
        if (!ctx->pf_row_scale || !ctx->pf_a_scale) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        for (uint32_t s = 0U; s < pl->ring_slots; ++s) ctx->pf_ring[s] = v + pl->off_ring + s * pl->slot_bytes;
        ctx->hmx_voted = hex2_vote_hmx(ctx, 1) == 0;
    }

    /* Attention work split: G q heads per item, minimizing rounds x G for M = 1 */
    const uint32_t n_workers = ctx->hvx_pool.n_workers;
    {
        const uint32_t rep = hdr->n_heads / hdr->n_kv_heads, nv = hdr->head_dim / 32U;
        uint32_t best_g = 1U, best_cost = 0xFFFFFFFFU;
        for (uint32_t g = 1U; g <= 4U; g <<= 1) {
            if (rep % g || g * nv > 8U) continue;
            const uint32_t items = hdr->n_kv_heads * (rep / g);
            const uint32_t cost = ((items + n_workers - 1U) / n_workers) * g;
            if (cost <= best_cost) { best_cost = cost; best_g = g; }
        }
        ctx->attn_group = best_g;
    }
    {
        const uint32_t rep = hdr->n_heads / ctx->cross_kv_heads, nv = hdr->head_dim / 32U;
        uint32_t best_g = 1U, best_cost = 0xFFFFFFFFU;
        for (uint32_t g = 1U; g <= 4U; g <<= 1) {
            if (rep % g || g * nv > 8U) continue;
            const uint32_t items = ctx->cross_kv_heads * (rep / g);
            const uint32_t cost = ((items + n_workers - 1U) / n_workers) * g;
            if (cost <= best_cost) { best_cost = cost; best_g = g; }
        }
        ctx->cross_attn_group = best_g;
    }

    *max_tokens = m_cap | (ctx->kv_rows == hdr->max_seq ? 0x100U : 0U) | (HEX2_RING_SLOTS << 12) | ((ctx->slot_bytes >> 16) << 16);
    *prefill_caps = ctx->pf.mp | (ctx->pf.kv_staged ? 0x100U : 0U) | ((ctx->pf.e_bytes >> 16) << 16) |
                    (with_hmx ? 0x200U : 0U) | (ctx->pf_role && !ctx->pf.mp ? 0x400U : 0U);
    ctx->initialized = 1;
    return AEE_SUCCESS;
}

/* ------------------------------------------------------------------ weight / KV stream */

static hex2_kv_t kv_window_dim(const hex2_stream_t *s, uint32_t slot, uint32_t dim) {
    return hex2_kv_view_fmt(s->kv_stage + slot * hex2_kv_layer_bytes_fmt(s->kv_rows, dim, s->kv_fmt),
                            s->kv_rows, dim, s->kv_fmt);
}

static hex2_kv_t kv_window(const hex2_stream_t *s, uint32_t slot) {
    return kv_window_dim(s, slot, s->kv_dim);
}

static uint32_t kv_copy_dim(hex2_stream_t *s, hex2_kv_t dst, uint32_t dr, hex2_kv_t src, uint32_t sr,
                            uint32_t rows, uint32_t dim) {
    hex2_dmaq_t *q = &s->ctx->dmaq;
    const uint32_t q_stride = hex2_kv_q_stride(dim, s->kv_fmt);
    const uint32_t dq = dr * q_stride, sq = sr * q_stride, nq = rows * q_stride;
    const uint32_t ds = dr * (dim >> 5), ss = sr * (dim >> 5), ns = rows * (dim >> 4);
    hex2_dmaq_push(q, dst.kq + dq, src.kq + sq, nq);
    hex2_dmaq_push(q, dst.ks + ds, src.ks + ss, ns);
    hex2_dmaq_push(q, dst.vq + dq, src.vq + sq, nq);
    /* HEX2_DMA_ORDER on the trailing plane ensures kq, ks, vq complete before this seq retires. */
    return hex2_dmaq_push_flags(q, dst.vs + ds, src.vs + ss, ns, HEX2_DMA_ORDER);
}

static uint32_t kv_copy(hex2_stream_t *s, hex2_kv_t dst, uint32_t dr, hex2_kv_t src, uint32_t sr, uint32_t rows) {
    return kv_copy_dim(s, dst, dr, src, sr, rows, s->kv_dim);
}

/* Issue every DMA whose destination is free, in program order */
static void stream_pump(hex2_stream_t *s) {
    hex2_ctx_t *ctx = s->ctx;
    while (s->pp < s->n_inst) {
        const hex2_vm_inst_t *ins = &s->prog[s->pp];
        if (ins->op == HEX2_OP_HALT) { s->pp = s->n_inst; return; }
        /* CRITICAL DMA64 FENCE: stop static weight prefetching before dynamic expert FFN so
         * static DMAs never overwrite VTCM ring slots owned by dynamic expert chunks. */
        if (ins->op == HEX2_OP_EXPERT_FFN) return;
        if (ins->op == HEX2_OP_MATMUL || ins->op == HEX2_OP_ROUTER_TOPK) {
            if (s->pq >= s->inst_chunk0[s->pp + 1U]) { s->pp++; continue; }
            if (s->pq >= s->consumed + s->ring_slots) return;
            const hex2_chunk_t *ch = &s->chunks[s->pq];
            const uint32_t slot = s->pq % s->ring_slots;
            s->chunk_seq[slot] = hex2_dmaq_push(&ctx->dmaq, s->ring[slot], ch->src, ch->bytes);
            s->bytes += ch->bytes;
            s->pq++;
            continue;
        }
        if (ins->op == HEX2_OP_ATTENTION && !(ins->flags & HEX2_ATT_BIDIR) && (s->staged || !s->prefill)) {
            if (s->kv_issued != s->attn_done) return;
            /* A single-block prefill borrows the up buffer after the previous FFN. */
            if (s->prefill && !ctx->pf.kv_staged && ins->layer != s->pf_layer) return;
            if (s->multi_seq) {
                if (s->seq_single_base) {
                    const uint32_t rows = s->pos0 < s->kv_rows ? s->pos0 : s->kv_rows;
                    if (rows) s->kv_seq = kv_copy_dim(s, kv_window_dim(s, 0, s->kv_dim), 0, ctx->kv[ins->layer], s->seq_base[0], rows, s->kv_dim);
                    s->kv_has_seq = rows != 0;
                } else if (s->staged) {
                    const uint32_t rows = s->kv_end < s->kv_rows ? s->kv_end : s->kv_rows;
                    if (rows) s->kv_seq = kv_copy_dim(s, kv_window_dim(s, 0, s->kv_dim), 0, ctx->kv[ins->layer], 0, rows, s->kv_dim);
                    s->kv_has_seq = rows != 0;
                } else {
                    s->kv_has_seq = 0;
                }
            } else {
                const uint32_t rows = s->pos0 < s->kv_rows ? s->pos0 : s->kv_rows;
                if (rows) s->kv_seq = kv_copy_dim(s, kv_window_dim(s, 0, s->kv_dim), 0, ctx->kv[ins->layer], 0, rows, s->kv_dim);
                s->kv_has_seq = rows != 0;
            }
            s->kv_issued++;
        } else if (ins->op == HEX2_OP_CROSS_ATTN && !(ins->flags & HEX2_XATTN_WRITE_KV) && !s->prefill) {
            if (s->kv_issued != s->attn_done) return;
            const uint32_t rows = s->enc_len < s->kv_rows ? s->enc_len : s->kv_rows;
            if (rows) s->kv_seq = kv_copy_dim(s, kv_window_dim(s, 0, s->cross_kv_dim), 0, ctx->cross_kv[ins->layer], 0, rows, s->cross_kv_dim);
            s->kv_has_seq = rows != 0;
            s->kv_issued++;
        }
        s->pp++;
    }
}

static void stream_wait(hex2_stream_t *s, uint32_t seq) {
    while (!hex2_dmaq_done(&s->ctx->dmaq, seq)) {
        stream_pump(s);
        uint32_t st;
        __asm__ volatile("%0 = dmpoll" : "=r"(st) :: "memory");
        (void)st;
    }
}

/* Wait for the running HVX job, keeping the weight stream fed */
static void pool_wait(hex2_stream_t *s) {
    hex2_hvx_pool_t *pool = &s->ctx->hvx_pool;
    if (s->prefill) {
        if (s->pq < s->consumed + s->ring_slots) stream_pump(s);
        while (hex2_hvx_pool_busy(pool)) {
            __asm__ volatile("pause(#4)" ::: "memory");
        }
        return;
    }
    uint64_t t_prev = HAP_perf_get_qtimer_count();
    while (hex2_hvx_pool_busy(pool)) {
        stream_pump(s);
        const uint64_t t_now = HAP_perf_get_qtimer_count();
        if (s->ctx->dmaq.head == 0U || hex2_dmaq_done(&s->ctx->dmaq, s->ctx->dmaq.head - 1U)) s->dma_idle += t_now - t_prev;
        t_prev = t_now;
        __asm__ volatile("pause(#8)" ::: "memory");
    }
}

static void pool_run(hex2_stream_t *s, uint32_t kind) {
    hex2_hvx_pool_kick(&s->ctx->hvx_pool, kind);
    pool_wait(s);
}

typedef struct {
    uint64_t wait, hvx, first, hmx;
} hex2_mm_prof_t;

/* Opt-in per-opcode & per-weight-format 19.2 MHz QTimer roofline profiler (HEX2_STEP_PROFILE).
 * Lives at ctx->step + HEX2_WORK_OP_PROF_OFF (1024..2048 inside the 4096 B VTCM step page). */
static inline hex2_op_profile_t *op_prof_ptr(hex2_ctx_t *ctx) {
    return (hex2_op_profile_t *)(void *)((uint8_t *)ctx->step + HEX2_WORK_OP_PROF_OFF);
}

static inline uint32_t op_prof_vm_slot(uint32_t op) {
    return (op < 12U) ? op : HEX2_OP_PROF_SLOT_OTHER;
}

static void op_prof_begin(hex2_op_profile_t *p, uint32_t step_kind, uint32_t m_tokens) {
    memset(p, 0, sizeof(*p));
    p->magic = HEX2_OP_PROF_MAGIC;
    p->version = 1U;
    p->step_kind = step_kind;
    p->m_tokens = m_tokens;
}

static inline void op_prof_add_op(hex2_op_profile_t *p, uint32_t slot, uint64_t dt) {
    if (slot >= HEX2_OP_PROF_OPS) slot = HEX2_OP_PROF_SLOT_OTHER;
    p->op_ticks[slot] += dt;
    p->op_calls[slot] += 1U;
}

static inline void op_prof_add_mm(hex2_op_profile_t *p, uint32_t fmt, uint64_t wall, uint64_t hmx,
                                  uint64_t wait, uint64_t bytes, uint64_t macs) {
    if (fmt >= HEX2_OP_PROF_FMTS) return;
    p->fmt_ticks[fmt] += wall;
    p->fmt_hmx[fmt] += hmx;
    p->fmt_wait[fmt] += wait;
    p->fmt_bytes[fmt] += bytes;
    p->fmt_macs[fmt] += macs;
    p->fmt_calls[fmt] += 1U;
}

static inline void op_prof_flush(hex2_ctx_t *ctx, const hex2_op_profile_t *p) {
    (void)hex2_dmaq_push(&ctx->dmaq, (uint8_t *)ctx->work_map + HEX2_WORK_OP_PROF_OFF,
                         p, (uint32_t)sizeof(hex2_op_profile_t));
}

/* Non-blocking scalar L2 prefetch (SLOT0, 0 HVX ops, no-op on uncached/VTCM) concurrent with DMA64. */
static inline void hex2_l2fetch_1d(const void *p, uint32_t bytes) {
    if (!p || !bytes) return;
    const uint32_t width = (bytes > 16384U) ? 16384U : bytes;
    uint32_t height = (bytes + width - 1U) / width;
    if (height > 65535U) height = 65535U;
    const uint64_t ctrl = ((uint64_t)width << 32) | ((uint64_t)width << 16) | (uint64_t)height;
    __asm__ volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctrl) : "memory");
}

static void run_matmul_ext(hex2_stream_t *s, uint32_t pc, const hex2_vm_inst_t *ins, float *__restrict dst,
                           const uint8_t *__restrict sram, uint32_t M_mm, uint32_t act_stride,
                           int8_t *aq, float *as, int32_t *asum16, uint32_t allow_ksplit, hex2_mm_prof_t *prof) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint32_t trows = hex2_tile_rows(ins->fmt);
    const uint32_t q0 = s->inst_chunk0[pc], q1 = s->inst_chunk0[pc + 1U];
    for (uint32_t q = q0; q < q1; ++q) {
        const hex2_chunk_t *ch = &s->chunks[q];
        uint64_t t0 = HAP_perf_get_qtimer_count();
        while (s->pq <= q) {
            stream_pump(s);
        }
        /* Concurrent l2fetch of row scales (and streamed DDR bias) while DMA64 transfers weight tiles. */
        if (q == q0) hex2_l2fetch_1d(as, M_mm * (act_stride >> 5) * 4U);
        if (ctx->sram_stream && (ins->flags & HEX2_MM_BIAS))
            hex2_l2fetch_1d(sram + ins->aux0 + (size_t)ch->tile0 * trows * 4U, ch->ntiles * trows * 4U);
        const uint32_t rslot = q % s->ring_slots;
        stream_wait(s, s->chunk_seq[rslot]);
        uint64_t t1 = HAP_perf_get_qtimer_count();
        if (q == 0U) prof->first += t1 - t0;
        else prof->wait += t1 - t0;

        pool->M = M_mm;
        pool->K = ins->k;
        pool->act_stride = act_stride;
        pool->aq = aq;
        pool->as = as;
        pool->asum16 = asum16;
        pool->fmt = ins->fmt;
        pool->ntiles = ch->ntiles;
        pool->tile_bytes = ins->tile_bytes;
        pool->row0 = ch->tile0 * hex2_tile_rows(ins->fmt);
        pool->dst = dst;
        pool->dst_stride = ins->n;
        pool->accumulate = (ins->flags & HEX2_MM_ADD_TO_DST) ? 1U : 0U;
        pool->half_res = (ins->flags & HEX2_MM_HALF_RES) ? 1U : 0U;
        pool->tiles = s->ring[rslot];
        pool->bias = (ins->flags & HEX2_MM_BIAS) ? (const float *)(sram + ins->aux0) : NULL;
        pool->ksplit = allow_ksplit ? ch->ksplit : 1U;
        pool->part = ctx->gemv_part;
        pool->src_tok = NULL;
        pool->dst_tok = NULL;
        pool->out_scale = NULL;
        pool_run(s, HEX2_JOB_GEMV);
        s->consumed = q + 1U;
        stream_pump(s);
        prof->hvx += HAP_perf_get_qtimer_count() - t1;
    }
}

static void run_matmul(hex2_stream_t *s, uint32_t pc, const hex2_vm_inst_t *ins, float *__restrict dst,
                       const uint8_t *__restrict sram, hex2_mm_prof_t *prof) {
    hex2_ctx_t *ctx = s->ctx;
    run_matmul_ext(s, pc, ins, dst, sram, s->M, ctx->act_stride, ctx->aq, ctx->as, ctx->asum16, 1U, prof);
}

static inline void dc_clean_range_dsp(const void *p, uint32_t bytes) {
    for (uint32_t l = 0U; l < bytes; l += 32U) __asm__ volatile("dccleana(%0)" :: "r"((const uint8_t *)p + l) : "memory");
}

/* MoE router: stream static router weights [E x dim] through the DMA64 ring into VTCM, run HVX
 * dot products + softmax/sigmoid + Top-K -> ctx->moe_route[0..M-1] in cached DDR. */
static void run_router_topk(hex2_stream_t *s, uint32_t pc, const hex2_vm_inst_t *ins, hex2_mm_prof_t *prof) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    float rscale = 1.0f;
    if (ins->aux1 != 0U) memcpy(&rscale, &ins->aux1, sizeof(rscale));
    const uint32_t q0 = s->inst_chunk0[pc], q1 = s->inst_chunk0[pc + 1U];
    const uint32_t s_id = HEX2_MM_SRC(ins->flags);
    for (uint32_t q = q0; q < q1; ++q) {
        const hex2_chunk_t *ch = &s->chunks[q];
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        while (s->pq <= q) stream_pump(s);
        const uint32_t rslot = q % s->ring_slots;
        stream_wait(s, s->chunk_seq[rslot]);
        const uint64_t t1 = HAP_perf_get_qtimer_count();
        if (q == 0U) prof->first += t1 - t0;
        else prof->wait += t1 - t0;

        pool->M = s->M;
        pool->K = ins->k;
        pool->src0 = ctx->slot[s_id];
        pool->fmt = ins->fmt;
        pool->ntiles = ch->ntiles;
        pool->tile_bytes = ins->tile_bytes;
        pool->tiles = s->ring[rslot];
        pool->router_E = ins->n;
        pool->router_e0 = ch->tile0;
        pool->router_topk = ins->aux0;
        pool->router_flags = ins->flags;
        pool->router_scale = rscale;
        pool->router_finalize = (q + 1U == q1) ? 1U : 0U;
        pool->router_logits = ctx->moe_logits;
        pool->moe_route = ctx->moe_route;
        pool_run(s, HEX2_JOB_ROUTER_TOPK);
        s->consumed = q + 1U;
        stream_pump(s);
        prof->hvx += HAP_perf_get_qtimer_count() - t1;
    }
}

/* Dynamic ring state for Regime 1 HEX2_OP_EXPERT_FFN (all 4 ring slots owned exclusively). */
typedef struct {
    hex2_stream_t *s;
    const hex2_expert_loc_t *etab;
    const hex2_moe_group_t *groups;
    uint32_t n_groups;
    uint32_t gu_ntiles, gu_tb, gu_per;
    uint32_t dn_ntiles, dn_tb, dn_per;
    uint32_t prod_u, prod_phase, prod_t0;
    uint32_t pq, consumed;
    uint32_t seq[HEX2_RING_SLOTS];
} moe_dyn_t;

static void moe_dyn_pump(moe_dyn_t *d) {
    hex2_ctx_t *ctx = d->s->ctx;
    while (d->pq < d->consumed + HEX2_RING_SLOTS && d->prod_u < d->n_groups) {
        const hex2_expert_loc_t *loc = &d->etab[d->groups[d->prod_u].exp_id];
        uint32_t arena, off, ntiles, tb, per;
        if (d->prod_phase == 0U) {
            arena = loc->gate_arena; off = loc->gate_off;
            ntiles = d->gu_ntiles; tb = d->gu_tb; per = d->gu_per;
        } else if (d->prod_phase == 1U) {
            arena = loc->up_arena; off = loc->up_off;
            ntiles = d->gu_ntiles; tb = d->gu_tb; per = d->gu_per;
        } else {
            arena = loc->down_arena; off = loc->down_off;
            ntiles = d->dn_ntiles; tb = d->dn_tb; per = d->dn_per;
        }
        const uint32_t nt = (ntiles - d->prod_t0 < per) ? (ntiles - d->prod_t0) : per;
        const uint32_t bytes = nt * tb;
        const uint8_t *src = (const uint8_t *)ctx->arena_map[arena] + off + (uint64_t)d->prod_t0 * tb;
        const uint32_t slot = d->pq % HEX2_RING_SLOTS;
        d->seq[slot] = hex2_dmaq_push(&ctx->dmaq, d->s->ring[slot], src, bytes);
        d->s->bytes += bytes;
        d->pq++;
        d->prod_t0 += nt;
        if (d->prod_t0 >= ntiles) {
            d->prod_t0 = 0U;
            if (++d->prod_phase == 3U) {
                d->prod_phase = 0U;
                d->prod_u++;
            }
        }
    }
}

static void moe_dyn_wait(moe_dyn_t *d, uint32_t seq) {
    while (!hex2_dmaq_done(&d->s->ctx->dmaq, seq)) {
        moe_dyn_pump(d);
        uint32_t st;
        __asm__ volatile("%0 = dmpoll" : "=r"(st) :: "memory");
        (void)st;
    }
}

/* Regime 1 on-DSP resident MoE FFN: groups M tokens by unique active expert, dynamically streams
 * gate/up/down weight tiles via DMA64 through the VTCM ring (static prefetch fenced at pc), and
 * accumulates weighted outputs into dst. Preserves slot[src] (e.g. SLOT_XNORM) intact. */
static void run_expert_ffn(hex2_stream_t *s, uint32_t pc, const hex2_vm_inst_t *ins,
                           uint32_t *qsrc, hex2_mm_prof_t *prof, uint64_t *tm,
                           hex2_op_profile_t *op_prof) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint32_t M = s->M, ffn_e = ins->n, dim = ins->k, E = ins->aux1;
    const uint32_t gu_fmt = HEX2_EFFN_GU_FMT(ins->fmt), dn_fmt = HEX2_EFFN_DN_FMT(ins->fmt);
    const uint32_t s_id = HEX2_MM_SRC(ins->flags), d_id = HEX2_MM_DST(ins->flags);
    const uint32_t add_to_dst = (ins->flags & HEX2_MM_ADD_TO_DST) != 0U;
    const uint32_t act = HEX2_EFFN_ACT(ins->flags);

    /* Ensure static producer has reached and fenced at pc before taking ownership of ring slots. */
    while (s->pp < pc) stream_pump(s);
    dc_inv_range(ctx->moe_route, M * (uint32_t)sizeof(hex2_moe_route_t));

    if (!add_to_dst) memset(ctx->slot[d_id], 0, (size_t)M * dim * sizeof(float));

    /* Group active (token, weight) pairs by unique expert ID across M tokens */
    hex2_moe_group_t *groups = ctx->moe_groups;
    uint32_t n_groups = 0U;
    for (uint32_t m = 0U; m < M; ++m) {
        const hex2_moe_route_t *rt = &ctx->moe_route[m];
        uint32_t nu = rt->n_used;
        if (nu > HEX2_MOE_MAX_TOPK) nu = HEX2_MOE_MAX_TOPK;
        for (uint32_t ki = 0U; ki < nu; ++ki) {
            const uint16_t eid = rt->exp_id[ki];
            if (eid >= E) continue;
            uint32_t g = 0U;
            while (g < n_groups && groups[g].exp_id != eid) ++g;
            if (g == n_groups) {
                if (n_groups >= HEX2_MOE_MAX_GROUPS) continue;
                groups[g].exp_id = eid;
                groups[g].count = 0U;
                n_groups++;
            }
            if (groups[g].count < HEX2_GEMV_MAX_M) {
                const uint32_t idx = groups[g].count++;
                groups[g].tok[idx] = (uint8_t)m;
                groups[g].weight[idx] = rt->weight[ki];
            }
        }
    }
    if (n_groups == 0U) {
        s->pp = pc + 1U;
        stream_pump(s);
        return;
    }

    /* Quantize src activations ONCE for all active experts' gate/up projections */
    const uint32_t ablk_gu = (gu_fmt == HEX2_W4G32_Q4_K || gu_fmt == HEX2_W6G16_Q6_K) ? 256U : 32U;
    const uint32_t ablk_dn = (dn_fmt == HEX2_W4G32_Q4_K || dn_fmt == HEX2_W6G16_Q6_K) ? 256U : 32U;
    if (*qsrc != (s_id | (ablk_gu << 8))) {
        const uint64_t tq0 = HAP_perf_get_qtimer_count();
        pool->M = M;
        pool->K = dim;
        pool->src0 = ctx->slot[s_id];
        pool->act_stride = ctx->act_stride;
        pool->ablk = ablk_gu;
        pool->bits_fwht = 0U;
        pool->aq = ctx->aq;
        pool->as = ctx->as;
        pool->asum16 = ctx->asum16;
        pool_run(s, HEX2_JOB_QUANT);
        *qsrc = s_id | (ablk_gu << 8);
        const uint64_t dq = HAP_perf_get_qtimer_count() - tq0;
        tm[1] += dq;
        if (__builtin_expect(op_prof != NULL, 0)) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_QUANT, dq);
    }

    const uint32_t gu_ntiles = ffn_e / HEX2_TILE_ROWS, dn_ntiles = dim / HEX2_TILE_ROWS;
    const uint32_t gu_sbk = (gu_fmt == HEX2_W4G32_Q4_K || gu_fmt == HEX2_W6G16_Q6_K) ? 256U : 64U;
    const uint32_t dn_sbk = (dn_fmt == HEX2_W4G32_Q4_K || dn_fmt == HEX2_W6G16_Q6_K) ? 256U : 64U;

    moe_dyn_t dyn;
    memset(&dyn, 0, sizeof(dyn));
    dyn.s = s;
    dyn.etab = (const hex2_expert_loc_t *)((const uint8_t *)ctx->arena_map[0] + ctx->ext_moe_table_off + ins->w_off);
    /* Invalidate DSP L2 cache for dynamic SLRU expert-slab table hot-patching. */
    dc_inv_range(dyn.etab, E * (uint32_t)sizeof(hex2_expert_loc_t));
    dyn.groups = groups;
    dyn.n_groups = n_groups;
    dyn.gu_ntiles = gu_ntiles;
    dyn.gu_tb = ins->tile_bytes;
    dyn.gu_per = pick_chunk_tiles(gu_ntiles, ctx->slot_bytes / ins->tile_bytes, pool->n_workers);
    dyn.dn_ntiles = dn_ntiles;
    dyn.dn_tb = ins->aux0;
    dyn.dn_per = pick_chunk_tiles(dn_ntiles, ctx->slot_bytes / ins->aux0, pool->n_workers);

    moe_dyn_pump(&dyn);

    for (uint32_t u = 0U; u < n_groups; ++u) {
        const uint32_t mc = groups[u].count;
        for (uint32_t i = 0U; i < mc; ++i) {
            ctx->moe_tok_idx[i] = groups[u].tok[i];
            ctx->moe_tok_scale[i] = groups[u].weight[i];
        }
        dc_clean_range_dsp(ctx->moe_tok_idx, mc * (uint32_t)sizeof(uint32_t));
        dc_clean_range_dsp(ctx->moe_tok_scale, mc * (uint32_t)sizeof(float));

        /* Phases 0 (gate -> SLOT_Q) and 1 (up -> SLOT_K) */
        for (uint32_t phase = 0U; phase < 2U; ++phase) {
            float *dst_slot = (phase == 0U) ? ctx->slot[HEX2_SLOT_Q] : ctx->slot[HEX2_SLOT_K];
            const uint64_t p_wait0 = prof->wait, p_tm2_0 = tm[2];
            for (uint32_t t0 = 0U; t0 < gu_ntiles; t0 += dyn.gu_per) {
                const uint32_t nt = (gu_ntiles - t0 < dyn.gu_per) ? (gu_ntiles - t0) : dyn.gu_per;
                const uint64_t tw0 = HAP_perf_get_qtimer_count();
                moe_dyn_pump(&dyn);
                const uint32_t rslot = dyn.consumed % HEX2_RING_SLOTS;
                moe_dyn_wait(&dyn, dyn.seq[rslot]);
                const uint64_t tw1 = HAP_perf_get_qtimer_count();
                prof->wait += tw1 - tw0;

                pool->M = mc;
                pool->K = dim;
                pool->act_stride = ctx->act_stride;
                pool->aq = ctx->aq;
                pool->as = ctx->as;
                pool->asum16 = ctx->asum16;
                pool->fmt = gu_fmt;
                pool->ntiles = nt;
                pool->tile_bytes = dyn.gu_tb;
                pool->row0 = t0 * HEX2_TILE_ROWS;
                pool->dst = dst_slot;
                pool->dst_stride = ffn_e;
                pool->accumulate = 0U;
                pool->half_res = 0U;
                pool->tiles = s->ring[rslot];
                pool->bias = NULL;
                pool->ksplit = pick_ksplit(nt, dim / gu_sbk, pool->n_workers);
                pool->part = ctx->gemv_part;
                pool->src_tok = ctx->moe_tok_idx;
                pool->dst_tok = NULL;
                pool->out_scale = NULL;
                pool_run(s, HEX2_JOB_GEMV);
                dyn.consumed++;
                s->dyn_chunks++;
                moe_dyn_pump(&dyn);
                const uint64_t tw2 = HAP_perf_get_qtimer_count();
                prof->hvx += tw2 - tw1;
                tm[2] += tw2 - tw0;
            }
            if (__builtin_expect(op_prof != NULL, 0)) {
                op_prof_add_mm(op_prof, gu_fmt, tm[2] - p_tm2_0, 0ULL, prof->wait - p_wait0,
                               (uint64_t)gu_ntiles * (uint64_t)dyn.gu_tb,
                               (uint64_t)mc * (uint64_t)ffn_e * (uint64_t)dim);
            }
        }

        /* Gated activation in-place into SLOT_Q (keeps SLOT_XNORM untouched) */
        {
            const uint64_t ta0 = HAP_perf_get_qtimer_count();
            pool->M = mc;
            pool->N = ffn_e;
            pool->act = act;
            pool->swiglu_mode = HEX2_SWIGLU_SWIGLU;
            pool->src0 = ctx->slot[HEX2_SLOT_Q];
            pool->src1 = ctx->slot[HEX2_SLOT_K];
            pool->dst = ctx->slot[HEX2_SLOT_Q];
            pool_run(s, HEX2_JOB_SWIGLU);
            tm[4] += HAP_perf_get_qtimer_count() - ta0;
        }

        /* Quantize h into dedicated moe_aq (keeps ctx->aq valid for remaining experts) */
        {
            const uint64_t tq0 = HAP_perf_get_qtimer_count();
            pool->M = mc;
            pool->K = ffn_e;
            pool->src0 = ctx->slot[HEX2_SLOT_Q];
            pool->act_stride = ctx->act_stride;
            pool->ablk = ablk_dn;
            pool->bits_fwht = 0U;
            pool->aq = ctx->moe_aq;
            pool->as = ctx->moe_as;
            pool->asum16 = ctx->moe_asum16;
            pool_run(s, HEX2_JOB_QUANT);
            const uint64_t dq = HAP_perf_get_qtimer_count() - tq0;
            tm[1] += dq;
            if (__builtin_expect(op_prof != NULL, 0)) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_QUANT, dq);
        }

        /* Phase 2 (down -> weighted accumulate into slot[d_id]) */
        {
            const uint64_t p_wait0 = prof->wait, p_tm2_0 = tm[2];
            for (uint32_t t0 = 0U; t0 < dn_ntiles; t0 += dyn.dn_per) {
                const uint32_t nt = (dn_ntiles - t0 < dyn.dn_per) ? (dn_ntiles - t0) : dyn.dn_per;
                const uint64_t tw0 = HAP_perf_get_qtimer_count();
                moe_dyn_pump(&dyn);
                const uint32_t rslot = dyn.consumed % HEX2_RING_SLOTS;
                moe_dyn_wait(&dyn, dyn.seq[rslot]);
                const uint64_t tw1 = HAP_perf_get_qtimer_count();
                prof->wait += tw1 - tw0;

                pool->M = mc;
                pool->K = ffn_e;
                pool->act_stride = ctx->act_stride;
                pool->aq = ctx->moe_aq;
                pool->as = ctx->moe_as;
                pool->asum16 = ctx->moe_asum16;
                pool->fmt = dn_fmt;
                pool->ntiles = nt;
                pool->tile_bytes = dyn.dn_tb;
                pool->row0 = t0 * HEX2_TILE_ROWS;
                pool->dst = ctx->slot[d_id];
                pool->dst_stride = dim;
                pool->accumulate = 1U;
                pool->half_res = 0U;
                pool->tiles = s->ring[rslot];
                pool->bias = NULL;
                pool->ksplit = pick_ksplit(nt, ffn_e / dn_sbk, pool->n_workers);
                pool->part = ctx->gemv_part;
                pool->src_tok = NULL;
                pool->dst_tok = ctx->moe_tok_idx;
                pool->out_scale = ctx->moe_tok_scale;
                pool_run(s, HEX2_JOB_GEMV);
                dyn.consumed++;
                s->dyn_chunks++;
                moe_dyn_pump(&dyn);
                const uint64_t tw2 = HAP_perf_get_qtimer_count();
                prof->hvx += tw2 - tw1;
                tm[2] += tw2 - tw0;
            }
            if (__builtin_expect(op_prof != NULL, 0)) {
                op_prof_add_mm(op_prof, dn_fmt, tm[2] - p_tm2_0, 0ULL, prof->wait - p_wait0,
                               (uint64_t)dn_ntiles * (uint64_t)dyn.dn_tb,
                               (uint64_t)mc * (uint64_t)dim * (uint64_t)ffn_e);
            }
        }
    }

    if ((*qsrc & 0xFFU) == d_id || (*qsrc & 0xFFU) == HEX2_SLOT_Q || (*qsrc & 0xFFU) == HEX2_SLOT_K)
        *qsrc = 0xFFFFFFFFU;

    /* Release static DMA64 fence now that all dynamic ring chunks have retired */
    s->pp = pc + 1U;
    stream_pump(s);
}

/* ------------------------------------------------------------------ HMX (prefill) */

#define HEX2_HMX_BIAS_NONE 0U
#define HEX2_HMX_BIAS_FP16 1U
#define HEX2_HMX_BIAS_N2X  2U
#define HEX2_HMX_BIAS_SC   3U
#define HEX2_HMX_BIAS_C    4U

/* Runtime-checked SDK 6.7 HAP_COMPUTE_RES_HMX_LOCK4 with transparent fallback to hmx_lock. */
static int hmx_lock_acquire(hex2_ctx_t *ctx) {
    ctx->hmx_use_lock4 = 0;
    ctx->hmx_busy = NULL;
#if __HEXAGON_ARCH__ >= 81 && defined(HAP_COMPUTE_RES_HMX_LOCK4)
    unsigned int caps = 0U;
    if (HAP_compute_res_query_capability(HAP_COMPUTE_RES_PREEMPTION_CAPABILITY, &caps) == 0 &&
        (caps & HAP_COMPUTE_RES_HMX_LOCK4) != 0U) {
        unsigned int *busy = NULL;
        if (HAP_compute_res_hmx_lock4(ctx->vtcm_id, &busy, 1000000U) == 0 && busy != NULL) {
            ctx->hmx_busy = busy;
            ctx->hmx_use_lock4 = 1;
            return 1;
        }
    }
#endif
    return HAP_compute_res_hmx_lock(ctx->vtcm_id) == 0 ? 1 : 0;
}

static void hmx_lock_release(hex2_ctx_t *ctx) {
    if (!ctx->hmx_locked) return;
#if __HEXAGON_ARCH__ >= 81 && defined(HAP_COMPUTE_RES_HMX_LOCK4)
    if (ctx->hmx_use_lock4) {
        if (ctx->hmx_busy) __atomic_store_n(ctx->hmx_busy, 0U, __ATOMIC_RELEASE);
        (void)HAP_compute_res_hmx_unlock4(ctx->vtcm_id, ctx->hmx_busy);
        ctx->hmx_busy = NULL;
        ctx->hmx_use_lock4 = 0;
        ctx->hmx_locked = 0;
        return;
    }
#endif
    (void)HAP_compute_res_hmx_unlock(ctx->vtcm_id);
    ctx->hmx_locked = 0;
}

static inline void hmx_cs_enter(hex2_ctx_t *ctx) {
    if (ctx->hmx_busy) __atomic_store_n(ctx->hmx_busy, 1U, __ATOMIC_RELEASE);
}

static inline void hmx_cs_exit(hex2_ctx_t *ctx) {
    if (ctx->hmx_busy) __atomic_store_n(ctx->hmx_busy, 0U, __ATOMIC_RELEASE);
}

/* FP16 activation tiles x FP16 weight tiles; deep mode consumes up to 32 consecutive K tiles per
 * packet (inclusive byte range) */
static inline void hmx_dot_hf(const void *a, const void *w, uint32_t range) {
    __asm__ volatile(
        "{ activation.hf = mxmem(%0, %2):deep\n"
        "  weight.hf = mxmem(%1, %2) }"
        :: "r"(a), "r"(w), "r"(range) : "memory");
}

/* Output conversion: scale 1.0 (binary16 in each low halfword), bias 0, for all 32 columns */
static void hmx_identity_bias(uint8_t *table) {
    volatile uint32_t *sb = (volatile uint32_t *)table;
    #pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t c = 0U; c < 32U; ++c) {
        sb[c] = 0x3c00U;
        sb[32U + c] = 0U;
    }
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(table) : "memory");
    __asm__ volatile("syncht" ::: "memory");
}

/* Native 4-bit weight.n:2x bias (2 banks, 512 B, auto-shift right by `shift`). */
static void hmx_w4_load_bias(uint8_t *table, uint32_t shift) {
    volatile uint32_t *w = (volatile uint32_t *)table;
    #pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t digit = 0U; digit < 2U; ++digit) {
        for (uint32_t col = 0U; col < 32U; ++col) {
            w[digit * 64U + col] = (20U - shift - 8U * digit) << 10;
            w[digit * 64U + 32U + col] = 0U;
        }
        const uint32_t rs = (uint32_t)(uintptr_t)(table + 256U * digit) | digit;
        __asm__ volatile("bias = mxmem2(%0)" :: "r"(rs) : "memory");
    }
    __asm__ volatile("syncht" ::: "memory");
}

/* Native 2-bit weight.sc / integer bias (4 banks, 1024 B, exact 3-plane 24-bit output). */
static void hmx_i8_load_bias(uint8_t *table) {
    volatile uint32_t *w = (volatile uint32_t *)table;
    #pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t b = 0U; b < 4U; ++b) {
        for (uint32_t col = 0U; col < 32U; ++col) {
            w[b * 64U + col] = (24U - 8U * b) << 10;
            w[b * 64U + 32U + col] = 0U;
        }
    }
    for (uint32_t b = 0U; b < 4U; ++b) {
        const uint32_t rs = (uint32_t)(uintptr_t)(table + 256U * b) | b;
        __asm__ volatile("bias = mxmem2(%0)" :: "r"(rs) : "memory");
    }
    __asm__ volatile("syncht" ::: "memory");
}

static void hmx_ensure_bias(hex2_ctx_t *ctx, uint8_t *bias_buf, uint32_t mode, uint32_t shift) {
    const uint32_t is_i8_req = (mode == HEX2_HMX_BIAS_SC || mode == HEX2_HMX_BIAS_C);
    const uint32_t is_i8_cur = (ctx->hmx_bias_mode == HEX2_HMX_BIAS_SC || ctx->hmx_bias_mode == HEX2_HMX_BIAS_C);
    if (is_i8_req && is_i8_cur) {
        ctx->hmx_bias_mode = mode;
        return;
    }
    if (ctx->hmx_bias_mode == mode && (mode != HEX2_HMX_BIAS_N2X || ctx->hmx_w4_shift == shift))
        return;
    if (mode == HEX2_HMX_BIAS_FP16) {
        hmx_identity_bias(bias_buf);
    } else if (mode == HEX2_HMX_BIAS_N2X) {
        hmx_w4_load_bias(bias_buf, shift);
        ctx->hmx_w4_shift = shift;
    } else if (is_i8_req) {
        hmx_i8_load_bias(bias_buf);
    }
    ctx->hmx_bias_mode = mode;
}

static inline void hmx_w4_mac(const uint8_t *__restrict a, const uint8_t *__restrict b, uint32_t groups) {
    __asm__ volatile(
        "{ activation.ub=mxmem(%0,%1):deep\n"
        "  weight.n=mxmem(%2,%3):2x }"
        :: "r"(a), "r"(groups * 2048U - 1U), "r"(b), "r"(groups * 1024U - 1U) : "memory");
}

static inline void hmx_w4_dot(const uint8_t *__restrict a, const uint8_t *__restrict b, uint32_t groups) {
    for (uint32_t g = 0U; g < groups; g += 32U) {
        const uint32_t count = (groups - g < 32U) ? (groups - g) : 32U;
        hmx_w4_mac(a + (size_t)g * 2048U, b + (size_t)g * 1024U, count);
    }
}

/* Store 64x64 two-plane U8 accumulator tile in :cm layout; 0x1002 clears & swaps accumulator bank. */
static inline void hmx_w4_store_cm_swap(uint8_t *c) {
    __asm__ volatile(
        "cvt.ub=acc(%0):sc0\n\tmxmem(%3,%7):cm=cvt\n\t"
        "cvt.ub=acc(%1):sc0\n\tmxmem(%4,%7):cm=cvt\n\t"
        "cvt.ub=acc(%0):sc1\n\tmxmem(%5,%7):cm=cvt\n\t"
        "cvt.ub=acc(%2):sc1\n\tmxmem(%6,%7):cm=cvt"
        :: "r"(3), "r"(0x1003), "r"(0x1002), "r"(c), "r"(c + 2048U), "r"(c + 4096U),
           "r"(c + 6144U), "r"(0x7e0U) : "memory");
}

/* Native 4-bit weight.n:2x panel loop over strided 64-row tiles (tile_bytes = 32*K + 1024).
 * Continuous dual-bank mxswapacc + 0x1002 clear-swap overlaps MAC(tile i) with CVT/ST(tile i-1)
 * across all ntiles & row blocks (1 mxclracc total, verified 0-ULP on mv81 & mv79). */
static __attribute__((noinline)) void hmx_bits_n2x_panel_strided(
    const uint8_t *a, const uint8_t *b, uint32_t tile_bytes, uint8_t *out,
    uint32_t m_pad, uint32_t ntiles, uint32_t k) {
    const uint32_t k_tiles = k / 32U;
    if (!ntiles || !m_pad) return;
    __asm__ volatile("mxclracc" ::: "memory");
    hmx_w4_dot(a, b, k_tiles);
    uint8_t *prev_out = out;
    out += 8192U;
    uint32_t first = 1U;
    for (uint32_t row = 0U; row < m_pad; row += 64U) {
        const uint8_t *ar = a + (size_t)row * k;
        for (uint32_t ti = first ? 1U : 0U; ti < ntiles; ++ti, out += 8192U) {
            __asm__ volatile("mxswapacc" ::: "memory");
            hmx_w4_dot(ar, b + (size_t)ti * tile_bytes, k_tiles);
            __asm__ volatile("mxswapacc" ::: "memory");
            hmx_w4_store_cm_swap(prev_out);
            prev_out = out;
        }
        first = 0U;
    }
    hmx_w4_store_cm_swap(prev_out);
    __asm__ volatile("syncht" ::: "memory");
}

static inline void hmx_bits_sc_dot(const uint8_t *__restrict a, const uint8_t *__restrict b, uint32_t k_tiles) {
    for (uint32_t kt = 0U; kt < k_tiles; kt += 32U) {
        const uint32_t cnt = (k_tiles - kt < 32U) ? (k_tiles - kt) : 32U;
        __asm__ volatile(
            "{ activation.ub=mxmem(%0,%1):deep\n"
            "  weight.sc=mxmem(%2,%3) }"
            :: "r"(a + (size_t)kt * 2048U), "r"(cnt * 2048U - 1U),
               "r"(b + (size_t)kt * 256U),  "r"(cnt * 256U - 1U) : "memory");
    }
}

static inline void hmx_bits_c_dot(const uint8_t *__restrict a, const uint8_t *__restrict b, uint32_t k_tiles) {
    for (uint32_t kt = 0U; kt < k_tiles; kt += 32U) {
        const uint32_t cnt = (k_tiles - kt < 32U) ? (k_tiles - kt) : 32U;
        __asm__ volatile(
            "{ activation.ub=mxmem(%0,%1):deep\n"
            "  weight.c=mxmem(%2,%3) }"
            :: "r"(a + (size_t)kt * 2048U), "r"(cnt * 2048U - 1U),
               "r"(b + (size_t)kt * 256U),  "r"(cnt * 256U - 1U) : "memory");
    }
}

/* Store 64x32 accumulator tile in :cm 3-plane layout; 0xA002 automatically clears & swaps accumulator. */
static inline void hmx_bits_store_3plane_swap(uint8_t *out) {
    __asm__ volatile(
        "cvt.ub = acc(%0)\n\tmxmem(%3, %6):cm = cvt\n\t"
        "cvt.ub = acc(%1)\n\tmxmem(%4, %6):cm = cvt\n\t"
        "cvt.ub = acc(%2)\n\tmxmem(%5, %6):cm = cvt"
        :: "r"(0x8003U), "r"(0x9003U), "r"(0xA002U),
           "r"(out), "r"(out + 2048U), "r"(out + 4096U), "r"(0x7e0U) : "memory");
}

/* Native 2-bit weight.sc panel loop over strided 64-row (2x32) tiles (tile_bytes = 16*K + 384).
 * Continuous dual-bank mxswapacc + 0xA002 overlaps MAC(half j) with CVT/ST(half j-1) across all tiles. */
static __attribute__((noinline)) void hmx_bits_sc_panel_strided(
    const uint8_t *a, const uint8_t *b, uint32_t tile_bytes, uint8_t *out,
    uint32_t m_pad, uint32_t ntiles, uint32_t k) {
    const uint32_t k_tiles = k / 32U;
    const uint32_t b_n32_bytes = k * 8U;
    if (!ntiles || !m_pad) return;
    __asm__ volatile("mxclracc" ::: "memory");
    hmx_bits_sc_dot(a, b, k_tiles);
    uint8_t *prev_out = out;
    out += 6144U;
    uint32_t first = 1U;
    for (uint32_t row = 0U; row < m_pad; row += 64U) {
        const uint8_t *ar = a + (size_t)row * k;
        for (uint32_t ti = 0U; ti < ntiles; ++ti) {
            const uint8_t *bt = b + (size_t)ti * tile_bytes;
            for (uint32_t half = first ? 1U : 0U; half < 2U; ++half, out += 6144U) {
                __asm__ volatile("mxswapacc" ::: "memory");
                hmx_bits_sc_dot(ar, bt + (half ? b_n32_bytes : 0U), k_tiles);
                __asm__ volatile("mxswapacc" ::: "memory");
                hmx_bits_store_3plane_swap(prev_out);
                prev_out = out;
            }
            first = 0U;
        }
    }
    hmx_bits_store_3plane_swap(prev_out);
    __asm__ volatile("syncht" ::: "memory");
}

/* Native 2-bit weight.c ({0,+1,-2,-1} ternary with zero) panel loop over strided 64-row (2x32) tiles. */
static __attribute__((noinline)) void hmx_bits_c_panel_strided(
    const uint8_t *a, const uint8_t *b, uint32_t tile_bytes, uint8_t *out,
    uint32_t m_pad, uint32_t ntiles, uint32_t k) {
    const uint32_t k_tiles = k / 32U;
    const uint32_t b_n32_bytes = k * 8U;
    if (!ntiles || !m_pad) return;
    __asm__ volatile("mxclracc" ::: "memory");
    hmx_bits_c_dot(a, b, k_tiles);
    uint8_t *prev_out = out;
    out += 6144U;
    uint32_t first = 1U;
    for (uint32_t row = 0U; row < m_pad; row += 64U) {
        const uint8_t *ar = a + (size_t)row * k;
        for (uint32_t ti = 0U; ti < ntiles; ++ti) {
            const uint8_t *bt = b + (size_t)ti * tile_bytes;
            for (uint32_t half = first ? 1U : 0U; half < 2U; ++half, out += 6144U) {
                __asm__ volatile("mxswapacc" ::: "memory");
                hmx_bits_c_dot(ar, bt + (half ? b_n32_bytes : 0U), k_tiles);
                __asm__ volatile("mxswapacc" ::: "memory");
                hmx_bits_store_3plane_swap(prev_out);
                prev_out = out;
            }
            first = 0U;
        }
    }
    hmx_bits_store_3plane_swap(prev_out);
    __asm__ volatile("syncht" ::: "memory");
}

static inline void hmx_bits_panel_dispatch(uint32_t fmt, const uint8_t *__restrict a,
                                           const uint8_t *__restrict b, uint32_t tile_bytes,
                                           uint8_t *__restrict out,
                                           uint32_t m_pad, uint32_t ntiles, uint32_t k) {
    if (fmt == HEX2_W4_HMX_N2X)     hmx_bits_n2x_panel_strided(a, b, tile_bytes, out, m_pad, ntiles, k);
    else if (fmt == HEX2_W2_HMX_SC) hmx_bits_sc_panel_strided(a, b, tile_bytes, out, m_pad, ntiles, k);
    else                            hmx_bits_c_panel_strided(a, b, tile_bytes, out, m_pad, ntiles, k);
}

/* Native HMX (N2X / SC / C) overlapped prefill matmul:
 *   HMX(chunk q): reads A_u8 + ring[q % ring_slots] -> writes digits to pf_e[q & 1]
 *   HVX(chunk q-1): reads pf_e[(q-1) & 1] + w_scale/w_sum from ring[(q-1) % ring_slots] -> writes dst
 *   DMA(chunk q+1): prefetches into ring[(q+1) % ring_slots] when ring_slots == 3
 *   Single-chunk fast path (q1 - q0 == 1 && ntiles >= 4): splits into 2 halves over pf_e[0..1]
 *   so HMX(half 1) overlaps with HVX(half 0) without releasing ring[rslot] until both complete. */
static void pf_matmul_bits(hex2_stream_t *s, uint32_t pc, const hex2_vm_inst_t *ins,
                           const uint8_t *__restrict A_u8, uint32_t role,
                           uint8_t *__restrict dst_fp16, float *__restrict dst_f32,
                           const uint8_t *__restrict sram, uint32_t shift,
                           hex2_mm_prof_t *prof, uint64_t *t_pf_out) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint32_t is_n2x = (ins->fmt == HEX2_W4_HMX_N2X);
    const uint32_t m_pad = (s->M + 63U) & ~63U;
    const uint32_t q0 = s->inst_chunk0[pc], q1 = s->inst_chunk0[pc + 1U];
    const uint32_t out_fp16 = (role != HEX2_PF_FP32) ? 1U : 0U;

    if (q1 == q0 + 1U && s->chunks[q0].ntiles >= 4U) {
        const hex2_chunk_t *ch = &s->chunks[q0];
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        while (s->pq <= q0) stream_pump(s);
        hex2_l2fetch_1d(ctx->pf_a_scale, s->M * 4U);
        if (!out_fp16 && ctx->sram_stream && (ins->flags & HEX2_MM_BIAS))
            hex2_l2fetch_1d(sram + ins->aux0 + (size_t)ch->tile0 * 64U * 4U, ch->ntiles * 64U * 4U);
        const uint32_t rslot = q0 % s->ring_slots;
        stream_wait(s, s->chunk_seq[rslot]);
        const uint64_t t1 = HAP_perf_get_qtimer_count();
        if (q0 == 0U) prof->first += t1 - t0;
        else prof->wait += t1 - t0;

        const uint32_t nt0 = ch->ntiles >> 1, nt1 = ch->ntiles - nt0;
        const uint8_t *base = s->ring[rslot];
        const uint8_t *b1 = base + (size_t)nt0 * ins->tile_bytes;

        const uint64_t th0 = HAP_perf_get_qtimer_count();
        hmx_bits_panel_dispatch(ins->fmt, A_u8, base, ins->tile_bytes, ctx->pf_e[0], m_pad, nt0, ins->k);
        prof->hmx += HAP_perf_get_qtimer_count() - th0;

        pool->M = s->M;
        pool->K = ins->k;
        pool->fmt = ins->fmt;
        pool->ntiles = nt0;
        pool->tile_bytes = ins->tile_bytes;
        pool->row0 = ch->tile0 * 64U;
        pool->tiles = base;
        pool->c_in = ctx->pf_e[0];
        pool->bits_a_scale = ctx->pf_a_scale;
        pool->bits_shift = shift;
        pool->bits_round_shift = is_n2x ? 1U : 0U;
        pool->bits_out_fp16 = out_fp16;
        pool->bits_dst_fp16 = dst_fp16;
        pool->dst = dst_f32;
        pool->dst_stride = ins->n;
        pool->accumulate = (!out_fp16 && (ins->flags & HEX2_MM_ADD_TO_DST)) ? 1U : 0U;
        pool->half_res = (!out_fp16 && (ins->flags & HEX2_MM_HALF_RES)) ? 1U : 0U;
        pool->bias = (!out_fp16 && (ins->flags & HEX2_MM_BIAS)) ? (const float *)(sram + ins->aux0) : NULL;
        hex2_hvx_pool_kick(pool, HEX2_JOB_PF_BITS_OUT);

        /* Overlap HMX(half 1) into pf_e[1] with HVX epilogue(half 0) reading pf_e[0]. */
        const uint64_t th1 = HAP_perf_get_qtimer_count();
        hmx_bits_panel_dispatch(ins->fmt, A_u8, b1, ins->tile_bytes, ctx->pf_e[1], m_pad, nt1, ins->k);
        prof->hmx += HAP_perf_get_qtimer_count() - th1;

        const uint64_t tw0 = HAP_perf_get_qtimer_count();
        pool_wait(s);
        *t_pf_out += HAP_perf_get_qtimer_count() - tw0;

        pool->ntiles = nt1;
        pool->row0 = (ch->tile0 + nt0) * 64U;
        pool->tiles = b1;
        pool->c_in = ctx->pf_e[1];
        hex2_hvx_pool_kick(pool, HEX2_JOB_PF_BITS_OUT);

        const uint64_t tw1 = HAP_perf_get_qtimer_count();
        pool_wait(s);
        *t_pf_out += HAP_perf_get_qtimer_count() - tw1;
        s->consumed = q1;
        stream_pump(s);
        return;
    }

    for (uint32_t q = q0; q < q1; ++q) {
        const hex2_chunk_t *ch = &s->chunks[q];
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        while (s->pq <= q) stream_pump(s);
        if (q == q0) hex2_l2fetch_1d(ctx->pf_a_scale, s->M * 4U);
        if (!out_fp16 && ctx->sram_stream && (ins->flags & HEX2_MM_BIAS))
            hex2_l2fetch_1d(sram + ins->aux0 + (size_t)ch->tile0 * 64U * 4U, ch->ntiles * 64U * 4U);
        const uint32_t rslot = q % s->ring_slots;
        stream_wait(s, s->chunk_seq[rslot]);
        const uint64_t t1 = HAP_perf_get_qtimer_count();
        if (q == 0U) prof->first += t1 - t0;
        else prof->wait += t1 - t0;

        /* Run HMX on chunk q (overlaps with HVX epilogue of chunk q - 1). */
        const uint64_t th = HAP_perf_get_qtimer_count();
        hmx_bits_panel_dispatch(ins->fmt, A_u8, s->ring[rslot], ins->tile_bytes, ctx->pf_e[q & 1U], m_pad, ch->ntiles, ins->k);
        prof->hmx += HAP_perf_get_qtimer_count() - th;

        /* Wait for chunk q - 1's HVX epilogue before releasing ring[(q-1) % ring_slots] and reusing pf_e. */
        if (q > q0) {
            const uint64_t tw = HAP_perf_get_qtimer_count();
            pool_wait(s);
            *t_pf_out += HAP_perf_get_qtimer_count() - tw;
            s->consumed = q;
            stream_pump(s);
        }

        /* Kick HVX epilogue for chunk q (reads pf_e[q & 1] and ring[rslot] metadata). */
        pool->M = s->M;
        pool->K = ins->k;
        pool->fmt = ins->fmt;
        pool->ntiles = ch->ntiles;
        pool->tile_bytes = ins->tile_bytes;
        pool->row0 = ch->tile0 * 64U;
        pool->tiles = s->ring[rslot];
        pool->c_in = ctx->pf_e[q & 1U];
        pool->bits_a_scale = ctx->pf_a_scale;
        pool->bits_shift = shift;
        pool->bits_round_shift = is_n2x ? 1U : 0U;
        pool->bits_out_fp16 = out_fp16;
        pool->bits_dst_fp16 = dst_fp16;
        pool->dst = dst_f32;
        pool->dst_stride = ins->n;
        pool->accumulate = (!out_fp16 && (ins->flags & HEX2_MM_ADD_TO_DST)) ? 1U : 0U;
        pool->half_res = (!out_fp16 && (ins->flags & HEX2_MM_HALF_RES)) ? 1U : 0U;
        pool->bias = (!out_fp16 && (ins->flags & HEX2_MM_BIAS)) ? (const float *)(sram + ins->aux0) : NULL;
        hex2_hvx_pool_kick(pool, HEX2_JOB_PF_BITS_OUT);
    }

    if (q1 > q0) {
        const uint64_t tw = HAP_perf_get_qtimer_count();
        pool_wait(s);
        *t_pf_out += HAP_perf_get_qtimer_count() - tw;
        s->consumed = q1;
        stream_pump(s);
    }
}

/* Native HMX (N2X / SC / C) overlapped encoder matmul for step_exec_encode.
 * Fast path (M_total <= ctx->enc_t_blk): activations are pre-quantized in ctx->enc_au8 / enc_a_scale,
 * and HMX overlaps with HVX across both 64-row blocks AND weight chunk boundaries while ring[(q-1)%3]
 * is released ONLY after HVX completes the last row block of chunk (q-1) (zero DMA-over-HVX race).
 * Single-chunk short-clip fast path (M_total <= 64 && q1 == q0 + 1 && ntiles >= 4): splits into 2 halves
 * across enc_e[0..1] so HMX(half 1) overlaps with HVX(half 0).
 * Long-clip path (M_total > ctx->enc_t_blk): streams each weight chunk q ONCE from DDR and quantizes
 * enc_t_blk strips inside chunk q so DDR weight traffic stays 1x even for long audio clips. */
static void enc_matmul_bits(hex2_stream_t *s, uint32_t pc, const hex2_vm_inst_t *ins,
                            const float *__restrict src_f32, uint32_t M_total, uint32_t fwht,
                            float *__restrict dst_f32, const uint8_t *__restrict sram, uint32_t shift,
                            hex2_mm_prof_t *prof, uint64_t *t_quant, uint64_t *t_pf_out) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint32_t is_n2x = (ins->fmt == HEX2_W4_HMX_N2X);
    const uint32_t q0 = s->inst_chunk0[pc], q1 = s->inst_chunk0[pc + 1U];
    const float *bias_ptr = (ins->flags & HEX2_MM_BIAS) ? (const float *)(sram + ins->aux0) : NULL;
    const uint32_t accum = (ins->flags & HEX2_MM_ADD_TO_DST) ? 1U : 0U;
    const uint32_t half_r = (ins->flags & HEX2_MM_HALF_RES) ? 1U : 0U;

    if (M_total <= ctx->enc_t_blk) {
        if (M_total <= 64U && q1 == q0 + 1U && s->chunks[q0].ntiles >= 4U) {
            const hex2_chunk_t *ch = &s->chunks[q0];
            const uint64_t t0 = HAP_perf_get_qtimer_count();
            while (s->pq <= q0) stream_pump(s);
            hex2_l2fetch_1d(ctx->enc_a_scale, M_total * 4U);
            if (ctx->sram_stream && bias_ptr)
                hex2_l2fetch_1d(sram + ins->aux0 + (size_t)ch->tile0 * 64U * 4U, ch->ntiles * 64U * 4U);
            const uint32_t rslot = q0 % s->ring_slots;
            stream_wait(s, s->chunk_seq[rslot]);
            const uint64_t t1 = HAP_perf_get_qtimer_count();
            if (q0 == 0U) prof->first += t1 - t0;
            else prof->wait += t1 - t0;

            const uint32_t nt0 = ch->ntiles >> 1, nt1 = ch->ntiles - nt0;
            const uint8_t *base = s->ring[rslot];
            const uint8_t *b1 = base + (size_t)nt0 * ins->tile_bytes;

            const uint64_t th0 = HAP_perf_get_qtimer_count();
            hmx_bits_panel_dispatch(ins->fmt, ctx->enc_au8, base, ins->tile_bytes, ctx->enc_e[0], 64U, nt0, ins->k);
            prof->hmx += HAP_perf_get_qtimer_count() - th0;

            pool->M = M_total;
            pool->K = ins->k;
            pool->fmt = ins->fmt;
            pool->ntiles = nt0;
            pool->tile_bytes = ins->tile_bytes;
            pool->row0 = ch->tile0 * 64U;
            pool->tiles = base;
            pool->c_in = ctx->enc_e[0];
            pool->bits_a_scale = ctx->enc_a_scale;
            pool->bits_shift = shift;
            pool->bits_round_shift = is_n2x ? 1U : 0U;
            pool->bits_out_fp16 = 0U;
            pool->bits_dst_fp16 = NULL;
            pool->dst = dst_f32;
            pool->dst_stride = ins->n;
            pool->accumulate = accum;
            pool->half_res = half_r;
            pool->bias = bias_ptr;
            hex2_hvx_pool_kick(pool, HEX2_JOB_PF_BITS_OUT);

            const uint64_t th1 = HAP_perf_get_qtimer_count();
            hmx_bits_panel_dispatch(ins->fmt, ctx->enc_au8, b1, ins->tile_bytes, ctx->enc_e[1], 64U, nt1, ins->k);
            prof->hmx += HAP_perf_get_qtimer_count() - th1;

            const uint64_t tw0 = HAP_perf_get_qtimer_count();
            pool_wait(s);
            *t_pf_out += HAP_perf_get_qtimer_count() - tw0;

            pool->ntiles = nt1;
            pool->row0 = (ch->tile0 + nt0) * 64U;
            pool->tiles = b1;
            pool->c_in = ctx->enc_e[1];
            hex2_hvx_pool_kick(pool, HEX2_JOB_PF_BITS_OUT);

            const uint64_t tw1 = HAP_perf_get_qtimer_count();
            pool_wait(s);
            *t_pf_out += HAP_perf_get_qtimer_count() - tw1;
            s->consumed = q1;
            stream_pump(s);
            return;
        }
        uint32_t hvx_inflight = 0U, hvx_last_of_q = 0U, hvx_q = 0U, ping = 0U;
        for (uint32_t q = q0; q < q1; ++q) {
            const hex2_chunk_t *ch = &s->chunks[q];
            const uint64_t t0 = HAP_perf_get_qtimer_count();
            while (s->pq <= q) stream_pump(s);
            if (q == q0) hex2_l2fetch_1d(ctx->enc_a_scale, M_total * 4U);
            if (ctx->sram_stream && bias_ptr)
                hex2_l2fetch_1d(sram + ins->aux0 + (size_t)ch->tile0 * 64U * 4U, ch->ntiles * 64U * 4U);
            const uint32_t rslot = q % s->ring_slots;
            stream_wait(s, s->chunk_seq[rslot]);
            const uint64_t t1 = HAP_perf_get_qtimer_count();
            if (q == 0U) prof->first += t1 - t0;
            else prof->wait += t1 - t0;

            for (uint32_t row_blk = 0U; row_blk < M_total; row_blk += 64U) {
                const uint32_t cur_m = (M_total - row_blk < 64U) ? (M_total - row_blk) : 64U;
                const uint32_t is_last_blk = (row_blk + 64U >= M_total) ? 1U : 0U;
                const uint8_t *a_blk = ctx->enc_au8 + (size_t)row_blk * ins->k;
                const uint64_t th = HAP_perf_get_qtimer_count();
                hmx_bits_panel_dispatch(ins->fmt, a_blk, s->ring[rslot], ins->tile_bytes, ctx->enc_e[ping], 64U, ch->ntiles, ins->k);
                prof->hmx += HAP_perf_get_qtimer_count() - th;

                if (hvx_inflight) {
                    const uint64_t tw = HAP_perf_get_qtimer_count();
                    pool_wait(s);
                    *t_pf_out += HAP_perf_get_qtimer_count() - tw;
                    if (hvx_last_of_q) {
                        s->consumed = hvx_q + 1U;
                        stream_pump(s);
                    }
                }

                pool->M = cur_m;
                pool->K = ins->k;
                pool->fmt = ins->fmt;
                pool->ntiles = ch->ntiles;
                pool->tile_bytes = ins->tile_bytes;
                pool->row0 = ch->tile0 * 64U;
                pool->tiles = s->ring[rslot];
                pool->c_in = ctx->enc_e[ping];
                pool->bits_a_scale = ctx->enc_a_scale + row_blk;
                pool->bits_shift = shift;
                pool->bits_round_shift = is_n2x ? 1U : 0U;
                pool->bits_out_fp16 = 0U;
                pool->bits_dst_fp16 = NULL;
                pool->dst = dst_f32 + (size_t)row_blk * ins->n;
                pool->dst_stride = ins->n;
                pool->accumulate = accum;
                pool->half_res = half_r;
                pool->bias = bias_ptr;
                hex2_hvx_pool_kick(pool, HEX2_JOB_PF_BITS_OUT);
                hvx_inflight = 1U;
                hvx_last_of_q = is_last_blk;
                hvx_q = q;
                ping ^= 1U;
            }
        }
        if (hvx_inflight) {
            const uint64_t tw = HAP_perf_get_qtimer_count();
            pool_wait(s);
            *t_pf_out += HAP_perf_get_qtimer_count() - tw;
            s->consumed = q1;
            stream_pump(s);
        }
        return;
    }

    for (uint32_t q = q0; q < q1; ++q) {
        const hex2_chunk_t *ch = &s->chunks[q];
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        while (s->pq <= q) stream_pump(s);
        if (ctx->sram_stream && bias_ptr)
            hex2_l2fetch_1d(sram + ins->aux0 + (size_t)ch->tile0 * 64U * 4U, ch->ntiles * 64U * 4U);
        const uint32_t rslot = q % s->ring_slots;
        stream_wait(s, s->chunk_seq[rslot]);
        const uint64_t t1 = HAP_perf_get_qtimer_count();
        if (q == 0U) prof->first += t1 - t0;
        else prof->wait += t1 - t0;

        uint32_t hvx_inflight = 0U, ping = 0U;
        for (uint32_t t0_row = 0U; t0_row < M_total; t0_row += ctx->enc_t_blk) {
            const uint32_t cur_T = (M_total - t0_row < ctx->enc_t_blk) ? (M_total - t0_row) : ctx->enc_t_blk;
            if (hvx_inflight) {
                const uint64_t tw = HAP_perf_get_qtimer_count();
                pool_wait(s);
                *t_pf_out += HAP_perf_get_qtimer_count() - tw;
                hvx_inflight = 0U;
            }
            const uint64_t tq0 = HAP_perf_get_qtimer_count();
            pool->M = cur_T;
            pool->K = ins->k;
            pool->bits_src_fp16 = 0U;
            pool->bits_src_stride = ins->k;
            pool->bits_k0 = 0U;
            pool->bits_fwht = fwht;
            pool->src0 = src_f32 + (size_t)t0_row * ins->k;
            pool->bits_a_fp16 = NULL;
            pool->a_out = ctx->enc_au8;
            pool->bits_a_scale = ctx->enc_a_scale;
            pool->row_scale = NULL;
            pool_run(s, HEX2_JOB_PF_QUANT_U8_SM);
            *t_quant += HAP_perf_get_qtimer_count() - tq0;

            for (uint32_t row_blk = 0U; row_blk < cur_T; row_blk += 64U) {
                const uint32_t cur_m = (cur_T - row_blk < 64U) ? (cur_T - row_blk) : 64U;
                const uint8_t *a_blk = ctx->enc_au8 + (size_t)row_blk * ins->k;
                const uint64_t th = HAP_perf_get_qtimer_count();
                hmx_bits_panel_dispatch(ins->fmt, a_blk, s->ring[rslot], ins->tile_bytes, ctx->enc_e[ping], 64U, ch->ntiles, ins->k);
                prof->hmx += HAP_perf_get_qtimer_count() - th;

                if (hvx_inflight) {
                    const uint64_t tw = HAP_perf_get_qtimer_count();
                    pool_wait(s);
                    *t_pf_out += HAP_perf_get_qtimer_count() - tw;
                }

                pool->M = cur_m;
                pool->K = ins->k;
                pool->fmt = ins->fmt;
                pool->ntiles = ch->ntiles;
                pool->tile_bytes = ins->tile_bytes;
                pool->row0 = ch->tile0 * 64U;
                pool->tiles = s->ring[rslot];
                pool->c_in = ctx->enc_e[ping];
                pool->bits_a_scale = ctx->enc_a_scale + row_blk;
                pool->bits_shift = shift;
                pool->bits_round_shift = is_n2x ? 1U : 0U;
                pool->bits_out_fp16 = 0U;
                pool->bits_dst_fp16 = NULL;
                pool->dst = dst_f32 + (size_t)(t0_row + row_blk) * ins->n;
                pool->dst_stride = ins->n;
                pool->accumulate = accum;
                pool->half_res = half_r;
                pool->bias = bias_ptr;
                hex2_hvx_pool_kick(pool, HEX2_JOB_PF_BITS_OUT);
                hvx_inflight = 1U;
                ping ^= 1U;
            }
        }
        if (hvx_inflight) {
            const uint64_t tw = HAP_perf_get_qtimer_count();
            pool_wait(s);
            *t_pf_out += HAP_perf_get_qtimer_count() - tw;
        }
        s->consumed = q + 1U;
        stream_pump(s);
    }
}

static inline void hmx_dot_k(const uint8_t *__restrict a, const uint8_t *__restrict w, uint32_t k_bytes) {
    const uint32_t deep = 32U * HEX2_HMX_TILE_BYTES;
    uint32_t off = 0U;
    for (; k_bytes - off > deep; off += deep) hmx_dot_hf(a + off, w + off, deep - 1U);
    hmx_dot_hf(a + off, w + off, k_bytes - off - 1U);
}

static inline void hmx_store_hf(uint8_t *dst) {
    __asm__ volatile("mxmem(%0, %1):after.hf = acc" :: "r"(dst), "r"(0) : "memory");
}

/* C[mt][c0 + t] = A[mt] x E[t] for Mt row tiles and nt column tiles (k_bytes = K/32 tiles x 2048; A's row
 * tiles are a_mt_stride apart) */
static void hmx_chunk(hex2_stream_t *s, const uint8_t *__restrict A, uint32_t Mt, uint32_t a_mt_stride, const uint8_t *__restrict E, uint32_t nt,
                      uint32_t k_bytes, uint8_t *__restrict C, uint32_t c_mt_stride) {
    for (uint32_t t = 0U; t < nt; ++t) {
        const uint8_t *w = E + (size_t)t * k_bytes;
        for (uint32_t mt = 0U; mt < Mt; ++mt) {
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_k(A + (size_t)mt * a_mt_stride, w, k_bytes);
            hmx_store_hf(C + (size_t)mt * c_mt_stride + (size_t)t * HEX2_HMX_TILE_BYTES);
        }
    }
    stream_pump(s);
    /* drain HMX stores (and reads of E) before HVX touches C or refills E */
    __asm__ volatile("syncht" ::: "memory");
}

/* One prefill matmul: C (FP16 output tiles, N = ins->n) = A x W. Per chunk: HVX dequantizes chunk q into
 * E[q & 1] while HMX multiplies chunk q - 1; the ring slot is released once its dequant is done. */
static void pf_matmul(hex2_stream_t *s, uint32_t pc, const hex2_vm_inst_t *ins, const uint8_t *__restrict A, uint32_t Mt,
                      uint32_t a_mt_stride, uint8_t *__restrict C, hex2_mm_prof_t *prof) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint32_t k_bytes = (ins->k / 32U) * HEX2_HMX_TILE_BYTES;
    const uint32_t c_mt_stride = (ins->n / 32U) * HEX2_HMX_TILE_BYTES;
    const uint32_t q0 = s->inst_chunk0[pc], q1 = s->inst_chunk0[pc + 1U];
    for (uint32_t q = q0; q <= q1; ++q) {
        if (q < q1) {
            const uint64_t t0 = HAP_perf_get_qtimer_count();
            while (s->pq <= q) stream_pump(s);
            const uint32_t rslot = q % s->ring_slots;
            stream_wait(s, s->chunk_seq[rslot]);
            const uint64_t t1 = HAP_perf_get_qtimer_count();
            if (q == 0U) prof->first += t1 - t0;
            else prof->wait += t1 - t0;
            const hex2_chunk_t *ch = &s->chunks[q];
            pool->fmt = ins->fmt;
            pool->K = ins->k;
            pool->ntiles = ch->ntiles;
            pool->tile_bytes = ins->tile_bytes;
            pool->tiles = s->ring[rslot];
            pool->e_out = ctx->pf_e[q & 1U];
            hex2_hvx_pool_kick(pool, HEX2_JOB_PF_DEQ);
        }
        if (q > q0) {
            const hex2_chunk_t *cp = &s->chunks[q - 1U];
            const uint64_t th = HAP_perf_get_qtimer_count();
            hmx_chunk(s, A, Mt, a_mt_stride, ctx->pf_e[(q - 1U) & 1U], cp->ntiles, k_bytes,
                      C + (size_t)cp->tile0 * HEX2_HMX_TILE_BYTES, c_mt_stride);
            prof->hmx += HAP_perf_get_qtimer_count() - th;
        }
        if (q < q1) {
            const uint64_t tw = HAP_perf_get_qtimer_count();
            pool_wait(s);
            s->consumed = q + 1U;
            stream_pump(s);
            prof->hvx += HAP_perf_get_qtimer_count() - tw;
        }
    }
}

/* Latest CPU co-streaming event count (CPU stores reach DSP loads after dcinva: IO-coherent reads) */
static inline uint32_t read_cpu_evt(hex2_ctx_t *ctx) {
    __asm__ volatile("dcinva(%0)" :: "r"(&ctx->mbox->cpu_evt) : "memory");
    return ctx->mbox->cpu_evt;
}

/* DSP-written mailbox line -> memory (the CPU sees it after the clean) */
static inline void mbox_publish(hex2_ctx_t *ctx) {
    __asm__ volatile("dccleana(%0)" :: "r"(&ctx->mbox->done_seq) : "memory");
    __asm__ volatile("syncht" ::: "memory");
}

/* Stream state for a step; the layout (decode or prefill) decides chunks, ring and KV staging */
static inline const hex2_seq_table_t *seq_table_ptr(const hex2_ctx_t *ctx) {
    return (const hex2_seq_table_t *)(const void *)((const uint8_t *)ctx->step + HEX2_WORK_SEQ_OFF);
}

static void stream_init(hex2_stream_t *s, hex2_ctx_t *ctx, const hex2_step_desc_t *step, int prefill) {
    const hex2_header_t *hdr = (const hex2_header_t *)ctx->arena_map[0];
    memset(s, 0, sizeof(*s));
    s->ctx = ctx;
    s->prog = prefill ? ctx->pf_prog : (const hex2_vm_inst_t *)((const uint8_t *)ctx->arena_map[0] + hdr->manifest_off);
    s->n_inst = prefill ? ctx->pf_n_inst : hdr->n_instructions;
    s->kv_dim = hdr->n_kv_heads * hdr->head_dim;
    s->cross_kv_dim = ctx->cross_kv_heads * hdr->head_dim;
    s->kv_rows = prefill ? (ctx->pf.kv_staged ? hdr->max_seq : 32U * HEX2_PF_LT_BLK) : ctx->kv_rows;
    s->kv_fmt = ctx->kv_fmt;
    s->M = step->m;
    s->enc_len = step->enc_len;
    if (step->flags & HEX2_STEP_MULTI_SEQ) {
        const hex2_seq_table_t *seq = seq_table_ptr(ctx);
        s->multi_seq = 1U;
        s->seq_base = seq->kv_base;
        s->seq_pos = seq->kv_pos;
        uint32_t single = 1U, max_end = 0U;
        const uint32_t b0 = seq->kv_base[0], p0 = seq->kv_pos[0];
        for (uint32_t r = 0U; r < s->M; ++r) {
            if (seq->kv_base[r] != b0 || seq->kv_pos[r] != p0 + r) single = 0U;
            const uint32_t e = seq->kv_base[r] + seq->kv_pos[r] + 1U;
            if (e > max_end) max_end = e;
        }
        s->seq_single_base = single;
        s->kv_end = max_end;
        s->pos0 = p0;
        s->staged = single ? ((p0 + s->M) <= s->kv_rows) : (max_end <= s->kv_rows);
    } else {
        s->staged = step->kv_len <= s->kv_rows;
        s->pos0 = step->kv_len - step->m;
        s->kv_end = step->kv_len;
    }
    s->chunks = prefill ? ctx->pf_chunks : ctx->chunks;
    s->inst_chunk0 = prefill ? ctx->pf_inst_chunk0 : ctx->inst_chunk0;
    s->ring = prefill ? ctx->pf_ring : ctx->ring;
    s->kv_stage = prefill ? ctx->pf_kv_stage : ctx->kv_stage;
    s->prefill = prefill ? 1U : 0U;
    s->ring_slots = prefill ? ctx->pf.ring_slots : HEX2_RING_SLOTS;
}

/* RoPE tables for the step's positions (overlaps the first weight DMAs):
 * x' = x*C + swap(x)*S with swap = adjacent pairs (C = c0 c0 c1 c1.., S = -s0 s0 -s1 s1..)
 * or halves for NEOX (C = c.. c.., S = -s.. s..) */
static void rope_tables(hex2_ctx_t *ctx, const hex2_header_t *hdr, uint32_t pos0, uint32_t M,
                        const uint32_t *seq_pos) {
    if (hdr->rope_dim == 0U) return;
    const uint32_t hd = hdr->head_dim, half = hd / 2U;
    const float *inv_freq = (const float *)(ctx->sram_base + hdr->sram_rope_freq_off);
    for (uint32_t r = 0U; r < M; ++r) {
        const float pos = seq_pos ? (float)seq_pos[r] : (float)(pos0 + r);
        float *C = ctx->rope_c + r * hd, *S = ctx->rope_s + r * hd;
        for (uint32_t i = 0U; i < half; ++i) {
            const float ang = pos * inv_freq[i];
            const float c = cosf(ang), sn = sinf(ang);
            const uint32_t a = ctx->rope_neox ? i : 2U * i, b = ctx->rope_neox ? i + half : 2U * i + 1U;
            C[a] = c;
            C[b] = c;
            S[a] = -sn;
            S[b] = sn;
        }
    }
    /* scalar stores -> HVX loads (L2) */
    for (uint32_t l = 0U; l < M * hd * 4U; l += 32U) {
        __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)ctx->rope_c + l) : "memory");
        __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)ctx->rope_s + l) : "memory");
    }
}

static void set_attn_params(hex2_ctx_t *ctx, const hex2_header_t *hdr, const hex2_vm_inst_t *ins, hex2_stream_t *s,
                            float *const *slot) {
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint8_t *sram = ctx->sram_base;
    pool->M = s->M;
    pool->n_heads = hdr->n_heads;
    pool->n_kv = hdr->n_kv_heads;
    pool->hd = hdr->head_dim;
    pool->neox = (ins->flags & HEX2_ATT_NEOX) ? 1U : 0U;
    pool->qk_norm = (ins->flags & HEX2_ATT_QK_NORM) ? 1U : 0U;
    pool->no_rope = (ins->flags & HEX2_ATT_NO_ROPE) ? 1U : 0U;
    pool->non_causal = 0U;
    pool->q_gamma = (const float *)(sram + ins->aux0);
    pool->k_gamma = (const float *)(sram + ins->aux1);
    pool->eps = hdr->rms_eps;
    pool->group = ctx->attn_group;
    pool->kv_fmt = ctx->kv_fmt;
    pool->pos0 = s->pos0;
    pool->multi_seq = (s->multi_seq && !s->seq_single_base) ? 1U : 0U;
    pool->multi_seq_staged = (pool->multi_seq && s->staged) ? 1U : 0U;
    pool->seq_base = pool->multi_seq ? s->seq_base : NULL;
    pool->seq_pos = pool->multi_seq ? s->seq_pos : NULL;
    pool->rope_c = ctx->rope_c;
    pool->rope_s = ctx->rope_s;
    pool->q_buf = slot[HEX2_SLOT_Q];
    pool->k_buf = slot[HEX2_SLOT_K];
    pool->v_buf = slot[HEX2_SLOT_V];
    pool->attn_out = slot[HEX2_SLOT_OUT];
    pool->att_state = ctx->decode_state;
    pool->kv_len = pool->multi_seq ? s->kv_end : (s->pos0 + s->M);
    pool->tile_start = 0;
    pool->tile_rows = pool->kv_len;
    pool->append = s->staged ? s->pos0 : 0U;
    pool->kv = kv_window(s, !s->prefill && !s->staged && !pool->multi_seq);
    if (s->staged || !s->prefill) {
        while (s->kv_issued <= s->attn_done) stream_pump(s);
        if (s->kv_has_seq) stream_wait(s, s->kv_seq);
    }
    if (s->wb_pending) stream_wait(s, s->wb_seq);
}

static void kv_append(hex2_stream_t *s, hex2_kv_t layer) {
    hex2_hvx_pool_t *p = &s->ctx->hvx_pool;
    if (p->multi_seq) {
        uint32_t last_seq = 0U;
        for (uint32_t r = 0U; r < s->M; ) {
            const uint32_t dst_r0 = s->seq_base[r] + s->seq_pos[r];
            const uint32_t src_r0 = s->staged ? dst_r0 : r;
            uint32_t run = 1U;
            while (r + run < s->M &&
                   s->seq_base[r + run] + s->seq_pos[r + run] == dst_r0 + run &&
                   (s->staged ? (s->seq_base[r + run] + s->seq_pos[r + run]) : (r + run)) == src_r0 + run) {
                run++;
            }
            last_seq = kv_copy(s, layer, dst_r0, p->kv, src_r0, run);
            r += run;
        }
        s->wb_seq = last_seq;
        s->wb_pending = 1;
        return;
    }
    const uint32_t dst_row = (s->multi_seq && s->seq_single_base) ? (s->seq_base[0] + s->pos0) : s->pos0;
    s->wb_seq = kv_copy(s, layer, dst_row, p->kv, p->append, s->M);
    s->wb_pending = 1;
}

static int multi_seq_tile_active(const hex2_stream_t *s, uint32_t t, uint32_t tile) {
    const uint32_t tend = t + tile;
    for (uint32_t r = 0U; r < s->M; ++r) {
        const uint32_t b = s->seq_base[r];
        const uint32_t e = b + s->seq_pos[r] + 1U;
        if (b < tend && e > t) return 1;
    }
    return 0;
}

static void run_attention(hex2_stream_t *s, const hex2_header_t *hdr, const hex2_vm_inst_t *ins, float *const *slot) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *p = &ctx->hvx_pool;
    const hex2_kv_t layer = ctx->kv[ins->layer];
    set_attn_params(ctx, hdr, ins, s, slot);
    if (s->staged) {
        pool_run(s, HEX2_JOB_ATTN);
        kv_append(s, layer);
    } else if (p->multi_seq) {
        /* Unstaged multi-sequence attention: write M new rows via ATTN_PREP, flush to DDR,
         * then stream ONLY KV tiles overlapping at least one active [seq_base[r], seq_base[r]+seq_pos[r]]. */
        p->kv = kv_window(s, s->prefill ? 0U : 1U);
        p->append = 0U;
        pool_run(s, HEX2_JOB_ATTN_PREP);
        kv_append(s, layer);
        stream_wait(s, s->wb_seq);
        s->wb_pending = 0;
        const uint32_t tile = s->kv_rows;
        if (s->prefill) {
            /* Prefill VTCM has 1 KV window (slot 0); stream active tiles synchronously. */
            for (uint32_t t = 0U; t < p->kv_len; t += tile) {
                if (!multi_seq_tile_active(s, t, tile)) continue;
                const uint32_t rows = (t + tile < p->kv_len) ? tile : (p->kv_len - t);
                const uint32_t seq = kv_copy(s, kv_window(s, 0U), 0U, layer, t, rows);
                stream_wait(s, seq);
                p->kv = kv_window(s, 0U);
                p->tile_start = t;
                p->tile_rows = rows;
                pool_run(s, HEX2_JOB_ATTN_TILE);
            }
        } else {
            /* Decode VTCM has 2 KV windows (slots 0 & 1); double-buffer active tiles. */
            uint32_t cur_t = p->kv_len;
            for (uint32_t t = 0U; t < p->kv_len; t += tile) {
                if (multi_seq_tile_active(s, t, tile)) { cur_t = t; break; }
            }
            if (cur_t < p->kv_len) {
                uint32_t slot_id = 0U;
                uint32_t cur_rows = (cur_t + tile < p->kv_len) ? tile : (p->kv_len - cur_t);
                uint32_t seq = kv_copy(s, kv_window(s, slot_id), 0U, layer, cur_t, cur_rows);
                while (cur_t < p->kv_len) {
                    uint32_t next_t = p->kv_len;
                    for (uint32_t t = cur_t + tile; t < p->kv_len; t += tile) {
                        if (multi_seq_tile_active(s, t, tile)) { next_t = t; break; }
                    }
                    stream_wait(s, seq);
                    uint32_t next_seq = 0U, next_rows = 0U;
                    if (next_t < p->kv_len) {
                        next_rows = (next_t + tile < p->kv_len) ? tile : (p->kv_len - next_t);
                        next_seq = kv_copy(s, kv_window(s, slot_id ^ 1U), 0U, layer, next_t, next_rows);
                    }
                    p->kv = kv_window(s, slot_id);
                    p->tile_start = cur_t;
                    p->tile_rows = cur_rows;
                    pool_run(s, HEX2_JOB_ATTN_TILE);
                    cur_t = next_t;
                    cur_rows = next_rows;
                    seq = next_seq;
                    slot_id ^= 1U;
                }
            }
        }
    } else {
        /* Slot 0 was prefetched with the weights. Slot 1 holds the new rows until
         * their ordered DMA writeback completes. A multi-token step may straddle tile 0. */
        const uint32_t kv_base0 = (s->multi_seq && s->seq_single_base) ? s->seq_base[0] : 0U;
        pool_run(s, HEX2_JOB_ATTN_PREP);
        kv_append(s, layer);
        const uint32_t tile = s->kv_rows;
        uint32_t seq = s->wb_seq;
        if (s->pos0 < tile) {
            stream_wait(s, s->wb_seq);
            s->wb_pending = 0;
            seq = kv_copy(s, kv_window(s, 0), s->pos0, layer, kv_base0 + s->pos0, tile - s->pos0);
        }
        for (uint32_t t = 0, slot_id = 0; t < p->kv_len; t += tile, slot_id ^= 1U) {
            stream_wait(s, seq);
            if (t == 0) s->wb_pending = 0;
            const uint32_t next = t + tile;
            if (next < p->kv_len) {
                const uint32_t n = p->kv_len - next;
                seq = kv_copy(s, kv_window(s, slot_id ^ 1U), 0, layer, kv_base0 + next, n < tile ? n : tile);
            }
            p->kv = kv_window(s, slot_id);
            p->tile_start = t;
            p->tile_rows = next < p->kv_len ? tile : p->kv_len - t;
            pool_run(s, HEX2_JOB_ATTN_TILE);
        }
    }
    s->attn_done++;
    stream_pump(s);
}

/* Decoder non-causal cross-attention reading ctx->cross_kv[layer][0..enc_len-1] */
static void run_cross_attn(hex2_stream_t *s, const hex2_header_t *hdr, const hex2_vm_inst_t *ins, float *const *slot) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *p = &ctx->hvx_pool;
    const hex2_kv_t layer = ctx->cross_kv[ins->layer];
    const uint32_t enc_len = s->enc_len;
    const uint32_t cross_dim = s->cross_kv_dim;
    p->M = s->M;
    p->n_heads = hdr->n_heads;
    p->n_kv = ctx->cross_kv_heads;
    p->hd = hdr->head_dim;
    p->neox = 0U;
    p->qk_norm = (ins->flags & HEX2_ATT_QK_NORM) ? 1U : 0U;
    p->q_gamma = p->qk_norm ? (const float *)(ctx->sram_base + ins->aux0) : NULL;
    p->eps = hdr->rms_eps;
    p->no_rope = 1U;
    p->non_causal = 1U;
    p->group = ctx->cross_attn_group;
    p->kv_fmt = ctx->kv_fmt;
    p->pos0 = 0U;
    p->q_buf = slot[HEX2_SLOT_Q];
    p->attn_out = slot[HEX2_SLOT_OUT];
    p->att_state = ctx->decode_state;
    p->kv_len = enc_len;
    while (s->kv_issued <= s->attn_done) stream_pump(s);
    if (s->kv_has_seq) stream_wait(s, s->kv_seq);
    if (s->wb_pending) {
        stream_wait(s, s->wb_seq);
        s->wb_pending = 0;
    }
    if (enc_len <= s->kv_rows) {
        p->kv = kv_window_dim(s, 0, cross_dim);
        p->tile_start = 0U;
        p->tile_rows = enc_len;
        pool_run(s, HEX2_JOB_ATTN_TILE);
    } else {
        const uint32_t tile = s->kv_rows;
        uint32_t seq = s->kv_seq;
        for (uint32_t t = 0U, slot_id = 0U; t < enc_len; t += tile, slot_id ^= 1U) {
            if (t > 0U) stream_wait(s, seq);
            const uint32_t next = t + tile;
            if (next < enc_len) {
                const uint32_t n = enc_len - next;
                seq = kv_copy_dim(s, kv_window_dim(s, slot_id ^ 1U, cross_dim), 0U, layer, next, n < tile ? n : tile, cross_dim);
            }
            p->kv = kv_window_dim(s, slot_id, cross_dim);
            p->tile_start = t;
            p->tile_rows = next < enc_len ? tile : enc_len - t;
            pool_run(s, HEX2_JOB_ATTN_TILE);
        }
    }
    s->attn_done++;
    stream_pump(s);
}

/* S = Q K^T for one KV head: Q activation tiles [mqt][hd/32], K^T weight tiles [lt][hd/32] -> S [mqt][lt] */
static void hmx_attn_scores(const uint8_t *__restrict Q, uint32_t mqt, const uint8_t *__restrict KT,
                            uint32_t lt, uint32_t hd_bytes, uint8_t *__restrict S) {
    for (uint32_t j = 0U; j < lt; ++j) {
        const uint8_t *kt = KT + (size_t)j * hd_bytes;
        for (uint32_t mt = 0U; mt < mqt; ++mt) {
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_hf(Q + (size_t)mt * hd_bytes, kt, hd_bytes - 1U);
            hmx_store_hf(S + ((size_t)mt * lt + j) * HEX2_HMX_TILE_BYTES);
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

/* O = P V for one KV head (heads h0 .. h0 + rep - 1): P [mqt][lt], V weight tiles [hd/32][lt]; output tile of
 * query tile mt = (g, row tile rt) goes to the o-proj activation tiles A [rt][q_dim/32] at k-tile (h0+g)*hd/32 + nt */
static void hmx_attn_out(const uint8_t *__restrict P, uint32_t mqt, uint32_t lt, const uint8_t *__restrict VT, uint32_t hdt,
                         uint8_t *__restrict A, uint32_t rtiles, uint32_t h0, uint32_t qdt) {
    const uint32_t k_bytes = lt * HEX2_HMX_TILE_BYTES;
    for (uint32_t nt = 0U; nt < hdt; ++nt) {
        const uint8_t *w = VT + (size_t)nt * k_bytes;
        for (uint32_t mt = 0U; mt < mqt; ++mt) {
            const uint32_t g = mt / rtiles, rt = mt - g * rtiles;
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_k(P + (size_t)mt * k_bytes, w, k_bytes);
            hmx_store_hf(A + ((size_t)rt * qdt + (h0 + g) * hdt + nt) * HEX2_HMX_TILE_BYTES);
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

/* Q stays packed across blocks. The up buffer doubles as a DMA window, pf_a as the
 * temporary P V output. Neither aliases the weight ring or the FP32 online state. */
static void run_attention_pf(hex2_stream_t *s, const hex2_header_t *hdr, const hex2_vm_inst_t *ins, uint64_t *t_hmx) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *p = &ctx->hvx_pool;
    const hex2_kv_t layer = ctx->kv[ins->layer];
    set_attn_params(ctx, hdr, ins, s, ctx->pf_slot);
    const uint32_t nv = p->hd / 32U, rep = p->n_heads / p->n_kv, rt = (s->M + 31U) / 32U, mqt = rep * rt;
    const uint32_t lt = (p->kv_len + 31U) / 32U, block = lt < HEX2_PF_LT_BLK ? lt : HEX2_PF_LT_BLK;
    const uint32_t hd_bytes = nv * HEX2_HMX_TILE_BYTES, q_bytes = p->n_kv * mqt * hd_bytes;
    const uint32_t per = (2U * nv + mqt) * block * HEX2_HMX_TILE_BYTES;
    const uint32_t state = mqt * 32U * 3U * sizeof(float), acc = mqt * nv * 4096U;
    p->att_online = lt > block;
    uint32_t nb = (2U * ctx->pf.e_bytes - q_bytes) / (per + (p->att_online ? acc + state : 0U));
    if (nb > p->n_kv) nb = p->n_kv;
    p->att_qt = ctx->pf_e[0];
    p->att_kt = p->att_qt + q_bytes;
    p->att_vt = p->att_kt + nb * block * hd_bytes;
    p->att_s = p->att_vt + nb * block * hd_bytes;
    p->att_acc = (float *)(p->att_kt + nb * per);
    if (p->att_online) p->att_state = p->att_acc + nb * (acc / sizeof(float));
    p->a_out = ctx->pf_a;
    pool_run(s, HEX2_JOB_PF_ATT_PREP);
    kv_append(s, layer);
    if (!s->staged) {
        /* Wait for ordered writeback before reusing p->kv as the block DMA destination. */
        stream_wait(s, s->wb_seq);
        s->wb_pending = 0;
    }
    for (uint32_t kh = 0; kh < p->n_kv; kh += nb) {
        p->att_kh0 = kh;
        p->att_nb = p->n_kv - kh < nb ? p->n_kv - kh : nb;
        for (uint32_t jt = 0; jt < lt; jt += block) {
            const uint32_t n = lt - jt < block ? lt - jt : block;
            const uint32_t kb = n * hd_bytes, sb = mqt * n * HEX2_HMX_TILE_BYTES;
            p->att_lt = n;
            p->tile_start = jt * 32U;
            p->tile_rows = jt + n < lt ? n * 32U : p->kv_len - p->tile_start;
            if (!s->staged) {
                const uint32_t kv_base0 = (s->multi_seq && s->seq_single_base) ? s->seq_base[0] : 0U;
                stream_wait(s, kv_copy(s, p->kv, 0, layer, kv_base0 + p->tile_start, p->tile_rows));
            }
            p->append = s->staged ? p->tile_start : 0U;
            pool_run(s, HEX2_JOB_PF_ATT_KV);
            uint64_t th = HAP_perf_get_qtimer_count();
            for (uint32_t b = 0; b < p->att_nb; ++b)
                hmx_attn_scores(p->att_qt + (kh + b) * mqt * hd_bytes, mqt, p->att_kt + b * kb,
                                n, hd_bytes, p->att_s + b * sb);
            *t_hmx += HAP_perf_get_qtimer_count() - th;
            pool_run(s, HEX2_JOB_PF_ATT_SOFTMAX);
            th = HAP_perf_get_qtimer_count();
            for (uint32_t b = 0; b < p->att_nb; ++b)
                hmx_attn_out(p->att_s + b * sb, mqt, n, p->att_vt + b * kb, nv,
                             ctx->pf_a, rt, (kh + b) * rep, p->n_heads * nv);
            *t_hmx += HAP_perf_get_qtimer_count() - th;
            if (p->att_online) pool_run(s, HEX2_JOB_PF_ATT_ACCUM);
        }
    }
    if (s->wb_pending) {
        stream_wait(s, s->wb_seq);
        s->wb_pending = 0;
    }
    s->attn_done++;
    stream_pump(s);
}

/* Wait for the CPU's partial sums of this split FFN and add them into dst [M x n] */
static void run_cpu_add(hex2_stream_t *s, const hex2_vm_inst_t *ins, float *dst, uint64_t *t_wait, uint64_t *t_job) {
    hex2_ctx_t *ctx = s->ctx;
    const uint64_t ts = HAP_perf_get_qtimer_count();
    const uint32_t want = ctx->evt_add + 1U;
    while ((int32_t)(read_cpu_evt(ctx) - want) < 0) {
        stream_pump(s);
        __asm__ volatile("pause(#8)" ::: "memory");
    }
    const uint64_t tw = HAP_perf_get_qtimer_count();
    *t_wait += tw - ts;
    ctx->evt_add = want;
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    pool->M = s->M;
    pool->N = ins->n;
    pool->src0 = (const float *)((uint8_t *)ctx->work_map + HEX2_WORK_PART_OFF);
    pool->dst = dst;
    pool_run(s, HEX2_JOB_ADD);
    *t_job += HAP_perf_get_qtimer_count() - tw;
}

static void step_telemetry(hex2_step_desc_t *step, const hex2_stream_t *s, const uint64_t *tm, const hex2_mm_prof_t *mprof,
                           uint32_t n_sync, uint32_t max_layer) {
    step->t_norm = (uint32_t)tm[0];
    step->t_quant = (uint32_t)tm[1];
    step->t_mat = (uint32_t)tm[2];
    step->t_attn = (uint32_t)tm[3];
    step->t_swiglu = (uint32_t)tm[4];
    step->t_sync_wait = (uint32_t)tm[5];
    step->t_sync_job = (uint32_t)tm[6];
    step->t_pf_out = (uint32_t)tm[7];
    step->t_mat_wait = (uint32_t)mprof->wait;
    step->t_mat_hvx = (uint32_t)mprof->hvx;
    step->t_first = (uint32_t)mprof->first;
    step->t_hmx = (uint32_t)mprof->hmx;
    step->weight_bytes = s->bytes;
    step->n_chunks = s->consumed + s->dyn_chunks;
    step->t_dma_idle = (uint32_t)s->dma_idle;
    step->n_sync = n_sync;
    step->layers_executed = max_layer;
}

/* Generic 3-layer hidden-state tap (DMA SLOT_X on layer entry; lazy-wait before SLOT_X writes). */
typedef struct {
    uint32_t active;
    uint32_t n_taps;
    uint32_t plane_bytes;
    uint32_t prev_layer;
    uint32_t pending;
    uint32_t seq[3];
    uint32_t layers[3];
} hex2_tap_t;

static inline int tap_init(hex2_tap_t *t, const hex2_step_desc_t *step, uint32_t M, uint32_t dim) {
    memset(t, 0, sizeof(*t));
    t->prev_layer = 0xFFFFFFFFU;
    if (!(step->flags & HEX2_STEP_TAP_HIDDEN) || step->n_taps == 0U) return 0;
    const uint32_t n = step->n_taps;
    const uint32_t pb = M * dim * 4U;
    if (n > 3U || (uint64_t)n * (uint64_t)pb > HEX2_WORK_TAP_BYTES) return -1;
    t->active = 1U;
    t->n_taps = n;
    t->plane_bytes = pb;
    for (uint32_t i = 0U; i < n; ++i) t->layers[i] = step->tap_layers[i];
    return 0;
}

static inline void tap_wait_x(hex2_tap_t *t, hex2_stream_t *s) {
    for (uint32_t i = 0U; i < t->pending; ++i) stream_wait(s, t->seq[i]);
    t->pending = 0U;
}

static inline void tap_on_layer(hex2_tap_t *__restrict t, hex2_stream_t *__restrict s, uint32_t layer,
                                const float *__restrict X) {
    if (!t->active || layer == t->prev_layer) return;
    t->prev_layer = layer;
    uint8_t *work = (uint8_t *)s->ctx->work_map;
    for (uint32_t i = 0U; i < t->n_taps; ++i) {
        if (t->layers[i] == layer) {
            if (t->pending >= 3U) tap_wait_x(t, s);
            t->seq[t->pending++] = hex2_dmaq_push(
                &s->ctx->dmaq,
                work + HEX2_WORK_TAP_OFF + i * t->plane_bytes,
                X,
                t->plane_bytes);
        }
    }
}

/* Prefill step: FP16 HMX matmuls on dequantized exact tiles, FP32 residual / attention (see the file
 * header). The tokens' FP32 output rows go to OUT like a decode step. */
static int step_exec_prefill(hex2_ctx_t *ctx, hex2_step_desc_t *step, uint64_t t_step0) {
    const hex2_header_t *hdr = (const hex2_header_t *)ctx->arena_map[0];
    uint8_t *work = (uint8_t *)ctx->work_map;
    const uint32_t M = step->m, Mt = (M + 31U) / 32U, dim = hdr->dim;
    if (!ctx->pf.mp || !ctx->hmx_locked) return AEE_EUNSUPPORTED;
    if (M > ctx->pf.mp) return AEE_EBADPARM;
    hex2_tap_t tap;
    if (tap_init(&tap, step, M, dim) != 0) return AEE_EBADPARM;
    const uint8_t *sram = ctx->sram_base;
    const uint32_t dump = (step->flags & HEX2_STEP_DUMP) ? 1U : 0U;
    const int prof_on = (step->flags & HEX2_STEP_PROFILE) != 0U;
    hex2_op_profile_t *op_prof = op_prof_ptr(ctx);
    if (__builtin_expect(prof_on, 0)) op_prof_begin(op_prof, 1U, M);
    float *const *slot = ctx->pf_slot;
    float *X = slot[HEX2_SLOT_X];

    hex2_stream_t s;
    stream_init(&s, ctx, step, 1);
    const uint32_t in_seq = hex2_dmaq_push(&ctx->dmaq, X, work + HEX2_WORK_IN_OFF, M * dim * 4U);
    stream_pump(&s);
    rope_tables(ctx, hdr, s.pos0, M, s.multi_seq ? s.seq_pos : NULL);
    ctx->hmx_bias_mode = HEX2_HMX_BIAS_NONE;
    ctx->hmx_w4_shift = 0xFFFFFFFFU;
    hmx_cs_enter(ctx);
    stream_wait(&s, in_seq);

    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint8_t *xn_a = NULL;   /* FP16 activation tiles holding XNORM (RMSNorm output or SwiGLU result) */
    uint32_t xn_k = 0U;
    uint32_t a_holds_out = 0U;    /* pf_a holds the packed attention output */
    uint32_t out_is_fp32 = 0U;    /* 1 when multi-seq attention wrote FP32 into ctx->pf_g */
    /* Cached U8 spatial-major activation buffer across back-to-back native HMX projections (Q/K/V, Gate/Up). */
    uint32_t au8_valid = 0U, au8_sid = 0U, au8_src_is_g = 0U, au8_k = 0U, au8_k0 = 0U, au8_fwht = 0U;
    uint8_t *au8_ptr = NULL;
    uint64_t tm[8] = { 0 };       /* norm, pack, mat, attn, swiglu, sync wait, sync job, out */
    hex2_mm_prof_t mprof = { 0, 0, 0, 0 };
    uint32_t n_sync = 0U, max_layer = 0U, pc;
    const void *dump_src = NULL;
    uint32_t dump_bytes = 0U;

    for (pc = 0U; pc < s.n_inst; ++pc) {
        const hex2_vm_inst_t *ins = &s.prog[pc];
        if (ins->op == HEX2_OP_HALT) break;
        s.pf_layer = ins->layer;
        tap_on_layer(&tap, &s, ins->layer, X);
        if (ins->layer < hdr->n_layers && ins->layer + 1U > max_layer) max_layer = ins->layer + 1U;
        uint64_t ts = HAP_perf_get_qtimer_count();

        if (ins->op == HEX2_OP_RMSNORM) {
            const int final = (ins->flags & 1U) != 0;
            const int exp = !final && pc + 1U < s.n_inst && s.prog[pc + 1U].op == HEX2_OP_CPU_EXPORT;
            if (final) tap_wait_x(&tap, &s);
            pool->M = M;
            pool->K = dim;
            pool->src0 = X;
            pool->gamma = (const float *)(sram + ins->aux0);
            pool->eps = hdr->rms_eps;
            pool->a_out = final ? NULL : ctx->pf_a;
            pool->dst = final ? X : exp ? (float *)(work + HEX2_WORK_EXP_OFF) : NULL;
            pool->dst_clean = exp ? 1U : 0U;
            pool_run(&s, HEX2_JOB_PF_NORM);
            if (!final) { xn_a = ctx->pf_a; xn_k = dim; a_holds_out = 0U; }
            au8_valid = 0U;
            dump_src = final ? (const void *)X : ctx->pf_a;
            dump_bytes = final ? M * dim * 4U : Mt * (dim / 32U) * HEX2_HMX_TILE_BYTES;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[0] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_RMSNORM, dt);
        } else if (ins->op == HEX2_OP_MATMUL) {
            const uint32_t s_id = HEX2_MM_SRC(ins->flags), d_id = HEX2_MM_DST(ins->flags), role = ctx->pf_role[pc];
            const uint64_t hmx0 = mprof.hmx, wait0 = mprof.wait, first0 = mprof.first, pfout0 = tm[7];
            uint64_t t_mm0 = ts;
            if (hex2_is_native_hmx_fmt(ins->fmt)) {
                uint32_t src_is_fp16 = 1U, src_is_g = 0U, a_k = 0U;
                const uint8_t *src_fp16 = NULL;
                const float *src_fp32 = NULL;
                uint8_t *au8_buf = NULL;
                if (s_id == HEX2_SLOT_OUT) {
                    if (!a_holds_out) return AEE_EBADSTATE;
                    if (out_is_fp32) {
                        src_is_fp16 = 0U;
                        src_fp32 = (const float *)ctx->pf_g;
                    } else {
                        src_fp16 = ctx->pf_a;
                    }
                    a_k = hdr->n_heads * hdr->head_dim;
                    au8_buf = ctx->pf_au8;
                } else if (s_id == HEX2_SLOT_XNORM) {
                    if (!xn_a) return AEE_EBADSTATE;
                    src_fp16 = xn_a;
                    a_k = xn_k;
                    src_is_g = (xn_a == ctx->pf_g) ? 1U : 0U;
                    au8_buf = src_is_g ? ctx->pf_u : ctx->pf_au8;
                } else if (s_id == HEX2_SLOT_X) {
                    src_is_fp16 = 0U;
                    src_fp32 = slot[HEX2_SLOT_X];
                    a_k = dim;
                    au8_buf = ctx->pf_au8;
                } else {
                    return AEE_EBADSTATE;
                }
                if (!au8_buf || (ins->aux1 % 32U) || ins->aux1 + ins->k > a_k) return AEE_EBADSTATE;
                const uint32_t fwht = (ins->flags & HEX2_MM_FWHT128) ? 1U : 0U;
                if (fwht && (ins->k % 128U)) return AEE_EBADPARM;
                if (!au8_valid || au8_sid != s_id || au8_src_is_g != src_is_g ||
                    au8_k != ins->k || au8_k0 != ins->aux1 || au8_fwht != fwht || au8_ptr != au8_buf) {
                    const uint64_t tq0 = HAP_perf_get_qtimer_count();
                    pool->M = M;
                    pool->K = ins->k;
                    pool->bits_src_fp16 = src_is_fp16;
                    pool->bits_src_stride = a_k;
                    pool->bits_k0 = ins->aux1;
                    pool->bits_fwht = fwht;
                    pool->src0 = src_fp32;
                    pool->bits_a_fp16 = src_fp16;
                    pool->a_out = au8_buf;
                    pool->bits_a_scale = ctx->pf_a_scale;
                    pool->row_scale = src_is_g ? ctx->pf_row_scale : NULL;
                    pool_run(&s, HEX2_JOB_PF_QUANT_U8_SM);
                    au8_valid = 1U;
                    au8_sid = s_id;
                    au8_src_is_g = src_is_g;
                    au8_k = ins->k;
                    au8_k0 = ins->aux1;
                    au8_fwht = fwht;
                    au8_ptr = au8_buf;
                    const uint64_t tq1 = HAP_perf_get_qtimer_count();
                    const uint64_t dq = tq1 - tq0;
                    tm[1] += dq;
                    t_mm0 = tq1;
                    if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_QUANT, dq);
                }
                const uint32_t is_n2x = (ins->fmt == HEX2_W4_HMX_N2X);
                const uint32_t shift = is_n2x ? ((ins->k <= 512U) ? 4U : (ins->k <= 2048U) ? 5U : 6U) : 0U;
                const uint32_t bmode = is_n2x ? HEX2_HMX_BIAS_N2X
                                              : (ins->fmt == HEX2_W2_HMX_SC ? HEX2_HMX_BIAS_SC : HEX2_HMX_BIAS_C);
                hmx_ensure_bias(ctx, ctx->pf_bias, bmode, shift);
                if (role == HEX2_PF_FP32 && d_id == HEX2_SLOT_X) tap_wait_x(&tap, &s);
                uint8_t *dst_fp16 = (role == HEX2_PF_GATE) ? ctx->pf_g : (role == HEX2_PF_UP) ? ctx->pf_u : NULL;
                float *dst_f32 = (role == HEX2_PF_FP32) ? slot[d_id] : NULL;
                pf_matmul_bits(&s, pc, ins, au8_buf, role, dst_fp16, dst_f32, sram, shift, &mprof, &tm[7]);
                if (role == HEX2_PF_FP32 && d_id == HEX2_SLOT_X && au8_sid == HEX2_SLOT_X) au8_valid = 0U;
                if (role == HEX2_PF_FP32) {
                    dump_src = slot[d_id];
                    dump_bytes = M * ins->n * 4U;
                } else {
                    dump_src = dst_fp16;
                    dump_bytes = Mt * (ins->n / 32U) * HEX2_HMX_TILE_BYTES;
                }
                const uint64_t t_end = HAP_perf_get_qtimer_count();
                tm[2] += t_end - ts;
                if (__builtin_expect(prof_on, 0)) {
                    const uint64_t dt_mm = t_end - t_mm0;
                    op_prof_add_op(op_prof, HEX2_OP_MATMUL, dt_mm);
                    op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_PF_OUT, tm[7] - pfout0);
                    op_prof_add_mm(op_prof, ins->fmt, dt_mm, mprof.hmx - hmx0,
                                   (mprof.wait - wait0) + (mprof.first - first0),
                                   (uint64_t)(ins->n / hex2_tile_rows(ins->fmt)) * (uint64_t)ins->tile_bytes,
                                   (uint64_t)M * (uint64_t)ins->n * (uint64_t)ins->k);
                }
            } else {
                /* A = the source's activation tiles from input column aux1 (prefill programs split ffn_down) */
                const uint8_t *A;
                uint32_t a_k;
                if (s_id == HEX2_SLOT_OUT) {
                    if (!a_holds_out || out_is_fp32) return AEE_EUNSUPPORTED;
                    A = ctx->pf_a;
                    a_k = hdr->n_heads * hdr->head_dim;
                } else {
                    if (!xn_a) return AEE_EBADSTATE;
                    A = xn_a;
                    a_k = xn_k;
                }
                if (ins->aux1 % 32U || ins->aux1 + ins->k > a_k) return AEE_EBADSTATE;
                A += (size_t)(ins->aux1 / 32U) * HEX2_HMX_TILE_BYTES;
                uint8_t *C = role == HEX2_PF_GATE ? ctx->pf_g : role == HEX2_PF_UP ? ctx->pf_u : ctx->pf_c;
                hmx_ensure_bias(ctx, ctx->pf_bias, HEX2_HMX_BIAS_FP16, 0U);
                pf_matmul(&s, pc, ins, A, Mt, (a_k / 32U) * HEX2_HMX_TILE_BYTES, C, &mprof);
                if ((role == HEX2_PF_FP32 && d_id == HEX2_SLOT_X && au8_sid == HEX2_SLOT_X) ||
                    (au8_ptr == ctx->pf_u && (role == HEX2_PF_UP || role == HEX2_PF_FP32))) {
                    au8_valid = 0U;
                }
                if (role == HEX2_PF_FP32) {
                    if (d_id == HEX2_SLOT_X) tap_wait_x(&tap, &s);
                    const uint64_t to = HAP_perf_get_qtimer_count();
                    pool->M = M;
                    pool->N = ins->n;
                    pool->c_in = C;
                    pool->dst = slot[d_id];
                    pool->dst_stride = ins->n;
                    pool->accumulate = (ins->flags & HEX2_MM_ADD_TO_DST) ? 1U : 0U;
                    pool->bias = (ins->flags & HEX2_MM_BIAS) ? (const float *)(sram + ins->aux0) : NULL;
                    pool->row_scale = (s_id != HEX2_SLOT_OUT && xn_a == ctx->pf_g) ? ctx->pf_row_scale : NULL;
                    pool_run(&s, HEX2_JOB_PF_OUT);
                    tm[7] += HAP_perf_get_qtimer_count() - to;
                    dump_src = slot[d_id];
                    dump_bytes = M * ins->n * 4U;
                } else {
                    dump_src = C;
                    dump_bytes = Mt * (ins->n / 32U) * HEX2_HMX_TILE_BYTES;
                }
                const uint64_t dt_mm = HAP_perf_get_qtimer_count() - ts;
                tm[2] += dt_mm;
                if (__builtin_expect(prof_on, 0)) {
                    op_prof_add_op(op_prof, HEX2_OP_MATMUL, dt_mm);
                    if (role == HEX2_PF_FP32) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_PF_OUT, tm[7] - pfout0);
                    op_prof_add_mm(op_prof, ins->fmt, dt_mm, mprof.hmx - hmx0,
                                   (mprof.wait - wait0) + (mprof.first - first0),
                                   (uint64_t)(ins->n / hex2_tile_rows(ins->fmt)) * (uint64_t)ins->tile_bytes,
                                   (uint64_t)M * (uint64_t)ins->n * (uint64_t)ins->k);
                }
            }
        } else if (ins->op == HEX2_OP_ATTENTION) {
            if (s.multi_seq && !s.seq_single_base) {
                /* Multi-sequence concurrent decode on HMX: run exact per-row HVX attention,
                 * placing FP32 [M x q_dim] into idle ctx->pf_g for native HMX O-proj. */
                const uint32_t q_dim = hdr->n_heads * hdr->head_dim;
                if ((size_t)M * q_dim * 4U > (size_t)Mt * 32U * hdr->ffn_dim * 2U) return AEE_EBADPARM;
                float *ms_slot[HEX2_N_SLOTS];
                for (uint32_t si = 0U; si < HEX2_N_SLOTS; ++si) ms_slot[si] = slot[si];
                ms_slot[HEX2_SLOT_OUT] = (float *)ctx->pf_g;
                run_attention(&s, hdr, ins, ms_slot);
                if (s.wb_pending) {
                    stream_wait(&s, s.wb_seq);
                    s.wb_pending = 0;
                }
                a_holds_out = 1U;
                out_is_fp32 = 1U;
                if (xn_a == ctx->pf_g || xn_a == ctx->pf_a) xn_a = NULL;
                au8_valid = 0U;
                dump_src = ctx->pf_g;
                dump_bytes = M * q_dim * 4U;
            } else {
                /* the output lands in pf_a as the o-proj's activation tiles */
                hmx_ensure_bias(ctx, ctx->pf_bias, HEX2_HMX_BIAS_FP16, 0U);
                run_attention_pf(&s, hdr, ins, &mprof.hmx);
                a_holds_out = 1U;
                out_is_fp32 = 0U;
                if (xn_a == ctx->pf_a) xn_a = NULL;
                au8_valid = 0U;
                dump_src = ctx->pf_a;
                dump_bytes = Mt * hdr->n_heads * hdr->head_dim / 32U * HEX2_HMX_TILE_BYTES;
            }
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[3] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_ATTENTION, dt);
        } else if (ins->op == HEX2_OP_SWIGLU) {
            pool->M = M;
            pool->N = ins->n;
            pool->g_io = (uint16_t *)ctx->pf_g;
            pool->u_in = (const uint16_t *)ctx->pf_u;
            pool->row_scale = ctx->pf_row_scale;
            pool_run(&s, HEX2_JOB_PF_SWIGLU);
            xn_a = ctx->pf_g;
            xn_k = ins->n;
            au8_valid = 0U;
            dump_src = ctx->pf_g;
            dump_bytes = Mt * (ins->n / 32U) * HEX2_HMX_TILE_BYTES;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[4] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_SWIGLU, dt);
        } else if (ins->op == HEX2_OP_CPU_EXPORT) {
            /* the RMSNorm before it wrote and cleaned the export rows */
            ctx->mbox->dsp_evt = ++ctx->evt_exp;
            mbox_publish(ctx);
            n_sync++;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[6] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_CPU_EXPORT, dt);
        } else if (ins->op == HEX2_OP_CPU_ADD) {
            const uint64_t w0 = tm[5], j0 = tm[6];
            tap_wait_x(&tap, &s);
            run_cpu_add(&s, ins, X, &tm[5], &tm[6]);
            au8_valid = 0U;
            n_sync++;
            if (__builtin_expect(prof_on, 0)) {
                const uint64_t dw = tm[5] - w0, dj = tm[6] - j0;
                op_prof_add_op(op_prof, HEX2_OP_CPU_ADD, dw + dj);
                op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_SYNC_WAIT, dw);
            }
        } else {
            if (__builtin_expect(prof_on, 0))
                op_prof_add_op(op_prof, op_prof_vm_slot(ins->op), HAP_perf_get_qtimer_count() - ts);
        }
        if (dump && pc == step->dump_pc) break;
    }

    hex2_dmaq_drain(&ctx->dmaq);
    step_telemetry(step, &s, tm, &mprof, n_sync, max_layer);
    if (dump && dump_src) {
        (void)hex2_dmaq_push(&ctx->dmaq, work + HEX2_WORK_OUT_OFF, dump_src, dump_bytes);
        step->dump_pc = pc;
    } else {
        (void)hex2_dmaq_push(&ctx->dmaq, work + HEX2_WORK_OUT_OFF, X, M * dim * 4U);
    }
    step->t_total = (uint32_t)(HAP_perf_get_qtimer_count() - t_step0);
    (void)hex2_dmaq_push(&ctx->dmaq, work + HEX2_WORK_STEP_OFF, step, (uint32_t)sizeof(hex2_step_desc_t));
    if (__builtin_expect(prof_on, 0)) op_prof_flush(ctx, op_prof);
    hex2_dmaq_drain(&ctx->dmaq);
    return AEE_SUCCESS;
}

/* Track C ASR encoder step (HEX2_STEP_ENCODE): runs enc_prog (Conformer or Cohere v2 RoPE
 * Transformer + enc_dec_proj + cross_kv[0..dec_layers-1] population) over [enc_len x enc_dim]
 * FP32 input at HEX2_WORK_IN_OFF. Native HMX (N2X / SC) matmuls run on HMX at 82.71 TOPS
 * overlapped with HVX epilogues and 3-slot DMA64 streaming when enc_hmx_ready && hmx_locked. */
static int step_exec_encode(hex2_ctx_t *ctx, hex2_step_desc_t *step, uint64_t t_step0) {
    if (!ctx->is_asr || !ctx->enc_prog || !ctx->enc_n_inst) return AEE_EUNSUPPORTED;
    const hex2_header_t *hdr = (const hex2_header_t *)ctx->arena_map[0];
    uint8_t *work = (uint8_t *)ctx->work_map;
    const uint32_t T = step->enc_len;
    const uint32_t enc_dim = ctx->enc_dim, enc_ffn = ctx->enc_ffn_dim;
    const uint32_t cross_kv_dim = ctx->cross_kv_heads * hdr->head_dim;
    const uint32_t max_in_bytes = HEX2_WORK_KV_OFF - HEX2_WORK_IN_OFF;
    if (T == 0U || T > ctx->enc_max_seq || T > hdr->max_seq ||
        (uint64_t)T * enc_dim * 4U > max_in_bytes) return AEE_EBADPARM;

    const uint32_t enc_has_rel_pos = ctx->enc_has_rel_pos;
    uint32_t enc_has_bidir = 0U, enc_bidir_neox = 1U, enc_has_non_native = 0U;
    for (uint32_t pc = 0U; pc < ctx->enc_n_inst; ++pc) {
        const hex2_vm_inst_t *ins = &ctx->enc_prog[pc];
        if (ins->op == HEX2_OP_ATTENTION && (ins->flags & HEX2_ATT_BIDIR)) {
            if (!enc_has_bidir) enc_bidir_neox = (ins->flags & HEX2_ATT_NEOX) ? 1U : 0U;
            enc_has_bidir = 1U;
        } else if (ins->op == HEX2_OP_MATMUL && !hex2_is_native_hmx_fmt(ins->fmt)) {
            enc_has_non_native = 1U;
        }
    }
    const uint32_t use_enc_hmx = (ctx->enc_hmx_ready && ctx->hmx_locked) ? 1U : 0U;
    const uint32_t need_hvx_q = (!use_enc_hmx || enc_has_non_native) ? 1U : 0U;

    const uint32_t pos_len = 2U * T - 1U;
    const uint32_t enc_qkv = umax(enc_dim, cross_kv_dim);
    const uint32_t xn_w = umax(hdr->dim, umax(enc_dim, enc_ffn));
    const uint32_t k_off_w = umax(3U * enc_qkv, enc_ffn);
    const uint32_t big_w = k_off_w + umax(enc_qkv, enc_ffn);
    const uint32_t act_st = (umax(hdr->max_k, xn_w) + 127U) & ~127U;

    float   *enc_x      = (float *)memalign(128, (size_t)T * enc_dim * sizeof(float));
    float   *enc_xn     = (float *)memalign(128, (size_t)T * xn_w * sizeof(float));
    float   *enc_big    = (float *)memalign(128, (size_t)T * big_w * sizeof(float));
    float   *enc_pos    = enc_has_rel_pos ? (float *)memalign(128, (size_t)pos_len * enc_dim * sizeof(float)) : NULL;
    float   *enc_pos_p  = enc_has_rel_pos ? (float *)memalign(128, (size_t)pos_len * enc_dim * sizeof(float)) : NULL;
    int8_t  *enc_aq     = need_hvx_q ? (int8_t *)memalign(128, (size_t)T * act_st) : NULL;
    float   *enc_as     = need_hvx_q ? (float *)memalign(128, (size_t)T * (act_st / 32U) * sizeof(float)) : NULL;
    int32_t *enc_asum16 = need_hvx_q ? (int32_t *)memalign(128, (size_t)T * (act_st / 16U) * sizeof(int32_t)) : NULL;
    int8_t  *pos_aq     = (enc_has_rel_pos && need_hvx_q) ? (int8_t *)memalign(128, (size_t)pos_len * enc_dim) : NULL;
    float   *pos_as     = (enc_has_rel_pos && need_hvx_q) ? (float *)memalign(128, (size_t)pos_len * (enc_dim / 32U) * sizeof(float)) : NULL;
    int32_t *pos_asum16 = (enc_has_rel_pos && need_hvx_q) ? (int32_t *)memalign(128, (size_t)pos_len * (enc_dim / 16U) * sizeof(int32_t)) : NULL;
    float   *div_term   = enc_has_rel_pos ? (float *)malloc((enc_dim / 2U) * sizeof(float)) : NULL;
    float   *enc_rope_c = enc_has_bidir ? (float *)memalign(128, (size_t)T * ctx->enc_head_dim * sizeof(float)) : NULL;
    float   *enc_rope_s = enc_has_bidir ? (float *)memalign(128, (size_t)T * ctx->enc_head_dim * sizeof(float)) : NULL;

    int rc = AEE_SUCCESS;
    if (!enc_x || !enc_xn || !enc_big ||
        (enc_has_rel_pos && (!enc_pos || !enc_pos_p || !div_term)) ||
        (need_hvx_q && (!enc_aq || !enc_as || !enc_asum16)) ||
        (enc_has_rel_pos && need_hvx_q && (!pos_aq || !pos_as || !pos_asum16)) ||
        (enc_has_bidir && (!enc_rope_c || !enc_rope_s))) {
        rc = AEE_ENOMEMORY;
        goto cleanup;
    }

    /* Slot table: Q/V/OUT live in [0 .. 3*enc_qkv), K lives at k_off_w = max(3*enc_qkv, enc_ffn)
     * so SwiGLU gate (Q: [T x enc_ffn]) and up (K: [T x enc_ffn]) never overlap. */
    float *eslot[8];
    eslot[HEX2_SLOT_X]     = enc_x;
    eslot[HEX2_SLOT_XNORM] = enc_xn;
    eslot[HEX2_SLOT_Q]     = enc_big;
    eslot[HEX2_SLOT_V]     = enc_big + (size_t)T * enc_qkv;
    eslot[HEX2_SLOT_OUT]   = enc_big + (size_t)2U * T * enc_qkv;
    eslot[HEX2_SLOT_K]     = enc_big + (size_t)T * k_off_w;
    eslot[HEX2_SLOT_POS]   = enc_pos;
    eslot[HEX2_SLOT_POS_P] = enc_pos_p;

    /* Copy host-written [T x enc_dim] input from workspace and clean L1D -> L2 for HVX loads. */
    const uint32_t in_bytes = T * enc_dim * 4U;
    dc_inv_range(work + HEX2_WORK_IN_OFF, in_bytes);
    memcpy(enc_x, work + HEX2_WORK_IN_OFF, in_bytes);
    dc_clean_range_dsp(enc_x, in_bytes);

    /* Sinusoidal relative positional embedding (NeMo/Cohere v1): pos = (T-1) - i. */
    if (enc_has_rel_pos) {
        const uint32_t half = enc_dim / 2U;
        const float neg_ln = -logf(10000.0f) / (float)enc_dim;
        for (uint32_t k = 0U; k < half; ++k) div_term[k] = expf((float)(2U * k) * neg_ln);
        for (uint32_t i = 0U; i < pos_len; ++i) {
            const float pos = (float)((int32_t)(T - 1U) - (int32_t)i);
            float *row = enc_pos + (size_t)i * enc_dim;
            for (uint32_t k = 0U; k < half; ++k) {
                const float ang = pos * div_term[k];
                row[2U * k]      = sinf(ang);
                row[2U * k + 1U] = cosf(ang);
            }
        }
        dc_clean_range_dsp(enc_pos, pos_len * enc_dim * 4U);
        __asm__ volatile("syncht" ::: "memory");
    }

    /* Encoder RoPE tables [T x enc_head_dim] for bidirectional NeoX/pair attention (Cohere v2). */
    if (enc_has_bidir) {
        const uint32_t hd = ctx->enc_head_dim, half = hd / 2U;
        const float neg_ln = -logf(ctx->enc_rope_theta) / (float)hd;
        float inv_f[128];
        for (uint32_t i = 0U; i < half; ++i) inv_f[i] = expf((float)(2U * i) * neg_ln);
        for (uint32_t r = 0U; r < T; ++r) {
            const float pos = (float)r;
            float *C = enc_rope_c + (size_t)r * hd;
            float *S = enc_rope_s + (size_t)r * hd;
            for (uint32_t i = 0U; i < half; ++i) {
                const float ang = pos * inv_f[i];
                const float c = cosf(ang), sn = sinf(ang);
                const uint32_t a = enc_bidir_neox ? i : (2U * i);
                const uint32_t b = enc_bidir_neox ? (i + half) : (2U * i + 1U);
                C[a] = c;
                C[b] = c;
                S[a] = -sn;
                S[b] = sn;
            }
        }
        dc_clean_range_dsp(enc_rope_c, T * hd * 4U);
        dc_clean_range_dsp(enc_rope_s, T * hd * 4U);
        __asm__ volatile("syncht" ::: "memory");
    }

    if (use_enc_hmx) {
        ctx->hmx_bias_mode = HEX2_HMX_BIAS_NONE;
        ctx->hmx_w4_shift = 0xFFFFFFFFU;
        hmx_cs_enter(ctx);
    }

    hex2_stream_t s;
    memset(&s, 0, sizeof(s));
    s.ctx = ctx;
    s.prog = ctx->enc_prog;
    s.n_inst = ctx->enc_n_inst;
    s.kv_dim = hdr->n_kv_heads * hdr->head_dim;
    s.cross_kv_dim = cross_kv_dim;
    s.kv_rows = ctx->enc_hmx_ready ? ctx->enc_kv_rows : ctx->kv_rows;
    s.kv_fmt = ctx->kv_fmt;
    s.staged = 1U;
    s.M = T;
    s.enc_len = T;
    s.chunks = ctx->enc_chunks;
    s.inst_chunk0 = ctx->enc_inst_chunk0;
    s.ring = ctx->enc_hmx_ready ? ctx->enc_ring : ctx->ring;
    s.kv_stage = ctx->enc_hmx_ready ? ctx->enc_kv_stage : ctx->kv_stage;
    s.ring_slots = ctx->enc_hmx_ready ? ctx->enc_ring_slots : HEX2_RING_SLOTS;
    stream_pump(&s);

    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint8_t *sram = ctx->sram_base;
    const int prof_on = (step->flags & HEX2_STEP_PROFILE) != 0U;
    hex2_op_profile_t *op_prof = op_prof_ptr(ctx);
    if (__builtin_expect(prof_on, 0)) op_prof_begin(op_prof, 2U, T);
    uint32_t pos_ablk = 0U;
    uint32_t qsrc = 0xFFFFFFFFU;
    uint32_t qsrc_k = 0U;
    uint32_t enc_au8_valid = 0U, enc_au8_sid = 0U, enc_au8_m = 0U, enc_au8_k = 0U, enc_au8_fwht = 0U;
    uint32_t max_layer = 0U;
    uint64_t tm[8] = { 0 };
    hex2_mm_prof_t mprof = { 0, 0, 0, 0 };

    for (uint32_t pc = 0U; pc < s.n_inst; ++pc) {
        const hex2_vm_inst_t *ins = &s.prog[pc];
        if (ins->op == HEX2_OP_HALT) break;
        if (ins->layer < ctx->enc_layers && ins->layer + 1U > max_layer) max_layer = ins->layer + 1U;
        uint64_t ts = HAP_perf_get_qtimer_count();

        if (ins->op == HEX2_OP_RMSNORM) {
            const uint32_t s_id = HEX2_NORM_SRC(ins->flags);
            const uint32_t d_id = (ins->flags & HEX2_NORM_INPLACE) ? HEX2_SLOT_X : HEX2_SLOT_XNORM;
            if (s_id >= 8U || !eslot[s_id] || !eslot[d_id]) {
                hex2_dmaq_drain(&ctx->dmaq);
                rc = AEE_EBADPARM;
                goto cleanup;
            }
            const uint32_t is_ln = (ins->flags & HEX2_NORM_LAYERNORM) != 0U;
            pool->M = T;
            pool->K = ins->k ? ins->k : enc_dim;
            pool->src0 = eslot[s_id];
            pool->dst = eslot[d_id];
            pool->gamma = (const float *)(sram + ins->aux0);
            pool->beta = (is_ln && ins->aux1) ? (const float *)(sram + ins->aux1) : NULL;
            pool->eps = ctx->enc_ln_eps;
            pool_run(&s, is_ln ? HEX2_JOB_LAYERNORM : HEX2_JOB_RMSNORM);
            if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
            if (enc_au8_valid && enc_au8_sid == d_id) enc_au8_valid = 0U;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[0] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_RMSNORM, dt);
        } else if (ins->op == HEX2_OP_MATMUL) {
            const uint32_t s_id = HEX2_MM_SRC(ins->flags), d_id = HEX2_MM_DST(ins->flags);
            if (s_id >= 8U || d_id >= 8U || !eslot[s_id] || !eslot[d_id]) {
                hex2_dmaq_drain(&ctx->dmaq);
                rc = AEE_EBADPARM;
                goto cleanup;
            }
            const uint32_t is_native = hex2_is_native_hmx_fmt(ins->fmt);
            const uint32_t fwht = (ins->flags & HEX2_MM_FWHT128) ? 1U : 0U;
            const uint32_t M_mm = (s_id == HEX2_SLOT_POS) ? pos_len : T;
            const uint64_t hmx0 = mprof.hmx, wait0 = mprof.wait, first0 = mprof.first, pfout0 = tm[7];
            if (is_native && use_enc_hmx) {
                if (M_mm <= ctx->enc_t_blk) {
                    if (!enc_au8_valid || enc_au8_sid != s_id || enc_au8_m != M_mm ||
                        enc_au8_k != ins->k || enc_au8_fwht != fwht) {
                        const uint64_t tq0 = HAP_perf_get_qtimer_count();
                        pool->M = M_mm;
                        pool->K = ins->k;
                        pool->bits_src_fp16 = 0U;
                        pool->bits_src_stride = ins->k;
                        pool->bits_k0 = 0U;
                        pool->bits_fwht = fwht;
                        pool->src0 = eslot[s_id];
                        pool->bits_a_fp16 = NULL;
                        pool->a_out = ctx->enc_au8;
                        pool->bits_a_scale = ctx->enc_a_scale;
                        pool->row_scale = NULL;
                        pool_run(&s, HEX2_JOB_PF_QUANT_U8_SM);
                        enc_au8_valid = 1U;
                        enc_au8_sid = s_id;
                        enc_au8_m = M_mm;
                        enc_au8_k = ins->k;
                        enc_au8_fwht = fwht;
                        const uint64_t tq1 = HAP_perf_get_qtimer_count();
                        const uint64_t dq = tq1 - tq0;
                        tm[1] += dq;
                        ts = tq1;
                        if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_QUANT, dq);
                    }
                } else {
                    enc_au8_valid = 0U;
                }
                const uint32_t is_n2x = (ins->fmt == HEX2_W4_HMX_N2X);
                const uint32_t shift = is_n2x ? ((ins->k <= 512U) ? 4U : (ins->k <= 2048U) ? 5U : 6U) : 0U;
                const uint32_t bmode = is_n2x ? HEX2_HMX_BIAS_N2X
                                              : (ins->fmt == HEX2_W2_HMX_SC ? HEX2_HMX_BIAS_SC : HEX2_HMX_BIAS_C);
                hmx_ensure_bias(ctx, ctx->enc_bias, bmode, shift);
                const uint64_t q_inner0 = tm[1];
                enc_matmul_bits(&s, pc, ins, eslot[s_id], M_mm, fwht, eslot[d_id], sram, shift, &mprof, &tm[1], &tm[7]);
                if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
                if (enc_au8_valid && enc_au8_sid == d_id) enc_au8_valid = 0U;
                const uint64_t dt_raw = HAP_perf_get_qtimer_count() - ts;
                tm[2] += dt_raw;
                if (__builtin_expect(prof_on, 0)) {
                    const uint64_t dq_in = tm[1] - q_inner0;
                    if (dq_in != 0ULL) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_QUANT, dq_in);
                    const uint64_t dt_mm = (dt_raw > dq_in) ? (dt_raw - dq_in) : 0ULL;
                    op_prof_add_op(op_prof, HEX2_OP_MATMUL, dt_mm);
                    op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_PF_OUT, tm[7] - pfout0);
                    op_prof_add_mm(op_prof, ins->fmt, dt_mm, mprof.hmx - hmx0,
                                   (mprof.wait - wait0) + (mprof.first - first0),
                                   (uint64_t)(ins->n / hex2_tile_rows(ins->fmt)) * (uint64_t)ins->tile_bytes,
                                   (uint64_t)M_mm * (uint64_t)ins->n * (uint64_t)ins->k);
                }
            } else {
                const uint32_t ablk = is_native ? HEX2_ABLK_PER_ROW
                    : ((ins->fmt == HEX2_W4G32_Q4_K || ins->fmt == HEX2_W6G16_Q6_K) ? 256U : 32U);
                if (s_id == HEX2_SLOT_POS) {
                    const uint32_t pkey = ablk | (fwht << 20);
                    if (pos_ablk != pkey) {
                        pool->M = pos_len;
                        pool->K = ins->k;
                        pool->src0 = enc_pos;
                        pool->act_stride = enc_dim;
                        pool->ablk = ablk;
                        pool->bits_fwht = fwht;
                        pool->aq = pos_aq;
                        pool->as = pos_as;
                        pool->asum16 = pos_asum16;
                        pool_run(&s, HEX2_JOB_QUANT);
                        pos_ablk = pkey;
                        const uint64_t tq = HAP_perf_get_qtimer_count();
                        const uint64_t dq = tq - ts;
                        tm[1] += dq;
                        ts = tq;
                        if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_QUANT, dq);
                    }
                    run_matmul_ext(&s, pc, ins, eslot[d_id], sram, pos_len, enc_dim,
                                   pos_aq, pos_as, pos_asum16, 0U, &mprof);
                } else {
                    const uint32_t qkey = s_id | (ablk << 8) | (fwht << 20);
                    if (qsrc != qkey || qsrc_k != ins->k) {
                        pool->M = T;
                        pool->K = ins->k;
                        pool->src0 = eslot[s_id];
                        pool->act_stride = act_st;
                        pool->ablk = ablk;
                        pool->bits_fwht = fwht;
                        pool->aq = enc_aq;
                        pool->as = enc_as;
                        pool->asum16 = enc_asum16;
                        pool_run(&s, HEX2_JOB_QUANT);
                        qsrc = qkey;
                        qsrc_k = ins->k;
                        const uint64_t tq = HAP_perf_get_qtimer_count();
                        const uint64_t dq = tq - ts;
                        tm[1] += dq;
                        ts = tq;
                        if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_QUANT, dq);
                    }
                    run_matmul_ext(&s, pc, ins, eslot[d_id], sram, T, act_st,
                                   enc_aq, enc_as, enc_asum16, 0U, &mprof);
                    if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
                    if (enc_au8_valid && enc_au8_sid == d_id) enc_au8_valid = 0U;
                }
                const uint64_t dt_mm = HAP_perf_get_qtimer_count() - ts;
                tm[2] += dt_mm;
                if (__builtin_expect(prof_on, 0)) {
                    op_prof_add_op(op_prof, HEX2_OP_MATMUL, dt_mm);
                    op_prof_add_mm(op_prof, ins->fmt, dt_mm, mprof.hmx - hmx0,
                                   (mprof.wait - wait0) + (mprof.first - first0),
                                   (uint64_t)(ins->n / hex2_tile_rows(ins->fmt)) * (uint64_t)ins->tile_bytes,
                                   (uint64_t)M_mm * (uint64_t)ins->n * (uint64_t)ins->k);
                }
            }
        } else if (ins->op == HEX2_OP_SWIGLU) {
            const uint32_t mode = HEX2_SWIGLU_MODE(ins->flags);
            const uint32_t d_id = (mode == HEX2_SWIGLU_SILU) ? HEX2_SLOT_Q : HEX2_SLOT_XNORM;
            pool->M = T;
            pool->N = ins->n;
            pool->act = HEX2_ACT_SWIGLU;
            pool->swiglu_mode = mode;
            pool->src0 = eslot[HEX2_SLOT_Q];
            pool->src1 = eslot[HEX2_SLOT_K];
            pool->dst = eslot[d_id];
            pool_run(&s, HEX2_JOB_SWIGLU);
            if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
            if (enc_au8_valid && enc_au8_sid == d_id) enc_au8_valid = 0U;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[4] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_SWIGLU, dt);
        } else if (ins->op == HEX2_OP_CONV_DW) {
            pool->M = T;
            pool->N = ins->n;
            pool->K = ins->k;
            pool->act = ins->flags;
            pool->src0 = eslot[HEX2_SLOT_XNORM];
            pool->dst = eslot[HEX2_SLOT_Q];
            pool->gamma = (const float *)(sram + ins->aux0);
            pool->bias = ins->aux1 ? (const float *)(sram + ins->aux1) : NULL;
            pool_run(&s, HEX2_JOB_CONV_DW);
            if ((qsrc & 0xFFU) == HEX2_SLOT_Q) qsrc = 0xFFFFFFFFU;
            if (enc_au8_valid && enc_au8_sid == HEX2_SLOT_Q) enc_au8_valid = 0U;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[4] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_CONV_DW, dt);
        } else if (ins->op == HEX2_OP_REL_POS_ATTN) {
            if (!eslot[HEX2_SLOT_POS_P]) {
                hex2_dmaq_drain(&ctx->dmaq);
                rc = AEE_EBADPARM;
                goto cleanup;
            }
            pool->M = T;
            pool->n_heads = ctx->enc_heads;
            pool->hd = ctx->enc_head_dim;
            pool->q_buf = eslot[HEX2_SLOT_Q];
            pool->k_buf = eslot[HEX2_SLOT_K];
            pool->v_buf = eslot[HEX2_SLOT_V];
            pool->src1 = eslot[HEX2_SLOT_POS_P];
            pool->attn_out = eslot[HEX2_SLOT_OUT];
            pool->q_gamma = (const float *)(sram + ins->aux0);
            pool->k_gamma = (const float *)(sram + ins->aux1);
            pool_run(&s, HEX2_JOB_REL_POS_ATTN);
            if ((qsrc & 0xFFU) == HEX2_SLOT_OUT) qsrc = 0xFFFFFFFFU;
            if (enc_au8_valid && enc_au8_sid == HEX2_SLOT_OUT) enc_au8_valid = 0U;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[3] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_REL_POS_ATTN, dt);
        } else if (ins->op == HEX2_OP_ATTENTION && (ins->flags & HEX2_ATT_BIDIR)) {
            pool->M = T;
            pool->n_heads = ctx->enc_heads;
            pool->hd = ctx->enc_head_dim;
            pool->neox = (ins->flags & HEX2_ATT_NEOX) ? 1U : 0U;
            pool->qk_norm = (ins->flags & HEX2_ATT_QK_NORM) ? 1U : 0U;
            pool->no_rope = (ins->flags & HEX2_ATT_NO_ROPE) ? 1U : 0U;
            pool->q_gamma = pool->qk_norm ? (const float *)(sram + ins->aux0) : NULL;
            pool->k_gamma = pool->qk_norm ? (const float *)(sram + ins->aux1) : NULL;
            pool->eps = ctx->enc_ln_eps;
            pool->rope_c = enc_rope_c;
            pool->rope_s = enc_rope_s;
            pool->q_buf = eslot[HEX2_SLOT_Q];
            pool->k_buf = eslot[HEX2_SLOT_K];
            pool->v_buf = eslot[HEX2_SLOT_V];
            pool->attn_out = eslot[HEX2_SLOT_OUT];
            pool->att_kt = use_enc_hmx ? ctx->enc_e[0] : NULL;
            pool->att_vt = use_enc_hmx ? ctx->enc_e[1] : NULL;
            pool->att_lt = use_enc_hmx ? ctx->enc_e_bytes : 0U;
            pool_run(&s, HEX2_JOB_BIDIR_ATTN);
            if ((qsrc & 0xFFU) == HEX2_SLOT_OUT || (qsrc & 0xFFU) == HEX2_SLOT_Q || (qsrc & 0xFFU) == HEX2_SLOT_K)
                qsrc = 0xFFFFFFFFU;
            if (enc_au8_valid && (enc_au8_sid == HEX2_SLOT_OUT || enc_au8_sid == HEX2_SLOT_Q || enc_au8_sid == HEX2_SLOT_K))
                enc_au8_valid = 0U;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[3] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_ATTENTION, dt);
        } else if (ins->op == HEX2_OP_CROSS_ATTN && (ins->flags & HEX2_XATTN_WRITE_KV)) {
            const uint32_t tile = s.kv_rows;
            const hex2_kv_t dst_layer = ctx->cross_kv[ins->layer];
            const uint32_t qkn = (ins->flags & HEX2_ATT_QK_NORM) ? 1U : 0U;
            const float *kg = qkn ? (const float *)(sram + ins->aux1) : NULL;
            for (uint32_t t0 = 0U; t0 < T; t0 += tile) {
                const uint32_t n = (T - t0 < tile) ? (T - t0) : tile;
                pool->M = n;
                pool->n_kv = ctx->cross_kv_heads;
                pool->hd = hdr->head_dim;
                pool->kv_fmt = ctx->kv_fmt;
                pool->qk_norm = qkn;
                pool->k_gamma = kg;
                pool->eps = hdr->rms_eps;
                pool->append = 0U;
                pool->k_buf = eslot[HEX2_SLOT_K] + (size_t)t0 * cross_kv_dim;
                pool->v_buf = eslot[HEX2_SLOT_V] + (size_t)t0 * cross_kv_dim;
                pool->kv = kv_window_dim(&s, 0, cross_kv_dim);
                pool_run(&s, HEX2_JOB_CROSS_KV_WRITE);
                stream_wait(&s, kv_copy_dim(&s, dst_layer, t0, kv_window_dim(&s, 0, cross_kv_dim), 0U, n, cross_kv_dim));
            }
            if ((qsrc & 0xFFU) == HEX2_SLOT_K) qsrc = 0xFFFFFFFFU;
            if (enc_au8_valid && enc_au8_sid == HEX2_SLOT_K) enc_au8_valid = 0U;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[3] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_CROSS_ATTN, dt);
        } else {
            if (__builtin_expect(prof_on, 0))
                op_prof_add_op(op_prof, op_prof_vm_slot(ins->op), HAP_perf_get_qtimer_count() - ts);
        }
    }

    hex2_dmaq_drain(&ctx->dmaq);
    step_telemetry(step, &s, tm, &mprof, 0U, max_layer);
    step->t_total = (uint32_t)(HAP_perf_get_qtimer_count() - t_step0);
    (void)hex2_dmaq_push(&ctx->dmaq, work + HEX2_WORK_STEP_OFF, step, (uint32_t)sizeof(hex2_step_desc_t));
    if (__builtin_expect(prof_on, 0)) op_prof_flush(ctx, op_prof);
    hex2_dmaq_drain(&ctx->dmaq);

cleanup:
    free(enc_rope_s);
    free(enc_rope_c);
    free(div_term);
    free(pos_asum16);
    free(pos_as);
    free(pos_aq);
    free(enc_asum16);
    free(enc_as);
    free(enc_aq);
    free(enc_pos_p);
    free(enc_pos);
    free(enc_big);
    free(enc_xn);
    free(enc_x);
    return rc;
}

/* One forward step for the descriptor at HEX2_WORK_STEP_OFF (input at IN, output at OUT) */
static int step_exec(hex2_ctx_t *ctx) {
    const hex2_header_t *hdr = (const hex2_header_t *)ctx->arena_map[0];
    uint8_t *work = (uint8_t *)ctx->work_map;
    const uint32_t step_off = HEX2_WORK_STEP_OFF, in_hidden_off = HEX2_WORK_IN_OFF, out_hidden_off = HEX2_WORK_OUT_OFF;
    const uint64_t t_step0 = HAP_perf_get_qtimer_count();

    hex2_step_desc_t *step = ctx->step;
    hex2_dmaq_wait(&ctx->dmaq, hex2_dmaq_push(&ctx->dmaq, step, work + step_off, (uint32_t)sizeof(hex2_step_desc_t)));
    if (step->flags & HEX2_STEP_ENCODE) {
        const int rc = step_exec_encode(ctx, step, t_step0);
        hmx_cs_exit(ctx);
        return rc;
    }
    const uint32_t M = step->m;
    if (step->flags & HEX2_STEP_MULTI_SEQ) {
        if (M == 0U || M > HEX2_MAX_SEQ_BATCH) return AEE_EBADPARM;
        hex2_dmaq_wait(&ctx->dmaq, hex2_dmaq_push(&ctx->dmaq, (uint8_t *)step + HEX2_WORK_SEQ_OFF,
                                                  work + HEX2_WORK_SEQ_OFF, (uint32_t)sizeof(hex2_seq_table_t)));
        const hex2_seq_table_t *seq = seq_table_ptr(ctx);
        for (uint32_t r = 0U; r < M; ++r) {
            if (seq->kv_base[r] >= hdr->max_seq || seq->kv_pos[r] >= hdr->max_seq - seq->kv_base[r])
                return AEE_EBADPARM;
        }
    } else {
        if (M == 0U || step->kv_len > hdr->max_seq || step->kv_len < M) return AEE_EBADPARM;
    }
    if (ctx->is_asr && (step->enc_len == 0U || step->enc_len > hdr->max_seq)) return AEE_EBADPARM;
    if (step->flags & HEX2_STEP_PREFILL) {
        const int rc = step_exec_prefill(ctx, step, t_step0);
        hmx_cs_exit(ctx);
        return rc;
    }
    if (M > ctx->m_cap) return AEE_EBADPARM;

    const uint32_t dim = hdr->dim;
    hex2_tap_t tap;
    if (tap_init(&tap, step, M, dim) != 0) return AEE_EBADPARM;
    const uint8_t *sram = ctx->sram_base;
    const uint32_t dump = (step->flags & HEX2_STEP_DUMP) ? 1U : 0U;
    const int prof_on = (step->flags & HEX2_STEP_PROFILE) != 0U;
    hex2_op_profile_t *op_prof = op_prof_ptr(ctx);
    if (__builtin_expect(prof_on, 0)) op_prof_begin(op_prof, 0U, M);

    hex2_stream_t s;
    stream_init(&s, ctx, step, 0);

    const uint32_t in_seq = hex2_dmaq_push(&ctx->dmaq, ctx->slot[HEX2_SLOT_X], work + in_hidden_off, M * dim * 4U);
    stream_pump(&s);
    rope_tables(ctx, hdr, s.pos0, M, s.multi_seq ? s.seq_pos : NULL);
    stream_wait(&s, in_seq);

    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    uint32_t qsrc = 0xFFFFFFFFU; /* (slot | ablk << 8 | fwht << 20) whose quantized copy is in aq */
    uint32_t qsrc_k = 0U;
    uint32_t max_layer = 0U;
    uint64_t tm[8] = { 0 };      /* norm, quant, mat, attn, swiglu, sync wait, sync job, - */
    uint32_t n_sync = 0U;
    hex2_mm_prof_t mprof = { 0, 0, 0, 0 };
    uint32_t dump_slot = HEX2_N_SLOTS, dump_width = 0U, pc = 0U;

    for (pc = 0U; pc < s.n_inst; ++pc) {
        const hex2_vm_inst_t *ins = &s.prog[pc];
        if (ins->op == HEX2_OP_HALT) break;
        tap_on_layer(&tap, &s, ins->layer, ctx->slot[HEX2_SLOT_X]);
        if (ins->layer < hdr->n_layers && ins->layer + 1U > max_layer) max_layer = ins->layer + 1U;
        uint64_t ts = HAP_perf_get_qtimer_count();

        if (ins->op == HEX2_OP_RMSNORM) {
            const uint32_t d_id = (ins->flags & HEX2_NORM_INPLACE) ? HEX2_SLOT_X : HEX2_SLOT_XNORM;
            const uint32_t is_ln = (ins->flags & HEX2_NORM_LAYERNORM) != 0U;
            if (d_id == HEX2_SLOT_X) tap_wait_x(&tap, &s);
            pool->M = M;
            pool->K = dim;
            pool->src0 = ctx->slot[HEX2_SLOT_X];
            pool->dst = ctx->slot[d_id];
            pool->gamma = (const float *)(sram + ins->aux0);
            pool->beta = (is_ln && ins->aux1) ? (const float *)(sram + ins->aux1) : NULL;
            pool->eps = hdr->rms_eps;
            pool_run(&s, is_ln ? HEX2_JOB_LAYERNORM : HEX2_JOB_RMSNORM);
            if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
            dump_slot = d_id; dump_width = dim;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[0] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_RMSNORM, dt);
        } else if (ins->op == HEX2_OP_MATMUL) {
            const uint32_t s_id = HEX2_MM_SRC(ins->flags), d_id = HEX2_MM_DST(ins->flags);
            const uint32_t is_native = hex2_is_native_hmx_fmt(ins->fmt);
            /* activation scale granularity: per-row whole-K for native HMX N2X/SC,
             * Q8_K (256) for K-quants, Q8_0 (32) otherwise. Track fwht bit separately so
             * rotated and unrotated quantized buffers are never aliased across back-to-back ops. */
            const uint32_t ablk = is_native ? HEX2_ABLK_PER_ROW
                                : (ins->fmt == HEX2_W4G32_Q4_K || ins->fmt == HEX2_W6G16_Q6_K) ? 256U : 32U;
            const uint32_t fwht = (ins->flags & HEX2_MM_FWHT128) ? 1U : 0U;
            const uint32_t qkey = s_id | (ablk << 8) | (fwht << 20);
            if (qsrc != qkey || qsrc_k != ins->k) {
                pool->M = M;
                pool->K = ins->k;
                pool->src0 = ctx->slot[s_id];
                pool->act_stride = ctx->act_stride;
                pool->ablk = ablk;
                pool->bits_fwht = fwht;
                pool->aq = ctx->aq;
                pool->as = ctx->as;
                pool->asum16 = ctx->asum16;
                pool_run(&s, HEX2_JOB_QUANT);
                qsrc = qkey;
                qsrc_k = ins->k;
                const uint64_t tq = HAP_perf_get_qtimer_count();
                const uint64_t dq = tq - ts;
                tm[1] += dq;
                ts = tq;
                if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_QUANT, dq);
            }
            if (d_id == HEX2_SLOT_X) tap_wait_x(&tap, &s);
            const uint64_t hmx0 = mprof.hmx, wait0 = mprof.wait, first0 = mprof.first;
            run_matmul(&s, pc, ins, ctx->slot[d_id], sram, &mprof);
            if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
            dump_slot = d_id; dump_width = ins->n;
            const uint64_t dt_mm = HAP_perf_get_qtimer_count() - ts;
            tm[2] += dt_mm;
            if (__builtin_expect(prof_on, 0)) {
                op_prof_add_op(op_prof, HEX2_OP_MATMUL, dt_mm);
                op_prof_add_mm(op_prof, ins->fmt, dt_mm, mprof.hmx - hmx0,
                               (mprof.wait - wait0) + (mprof.first - first0),
                               (uint64_t)(ins->n / hex2_tile_rows(ins->fmt)) * (uint64_t)ins->tile_bytes,
                               (uint64_t)M * (uint64_t)ins->n * (uint64_t)ins->k);
            }
        } else if (ins->op == HEX2_OP_ATTENTION) {
            run_attention(&s, hdr, ins, ctx->slot);
            if ((qsrc & 0xFFU) == HEX2_SLOT_OUT || (qsrc & 0xFFU) == HEX2_SLOT_Q || (qsrc & 0xFFU) == HEX2_SLOT_K)
                qsrc = 0xFFFFFFFFU;
            dump_slot = HEX2_SLOT_OUT; dump_width = hdr->n_heads * hdr->head_dim;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[3] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_ATTENTION, dt);
        } else if (ins->op == HEX2_OP_CROSS_ATTN) {
            run_cross_attn(&s, hdr, ins, ctx->slot);
            if ((qsrc & 0xFFU) == HEX2_SLOT_OUT || (qsrc & 0xFFU) == HEX2_SLOT_Q) qsrc = 0xFFFFFFFFU;
            dump_slot = HEX2_SLOT_OUT; dump_width = hdr->n_heads * hdr->head_dim;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[3] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_CROSS_ATTN, dt);
        } else if (ins->op == HEX2_OP_SWIGLU) {
            const uint32_t mode = HEX2_SWIGLU_MODE(ins->flags);
            const uint32_t d_id = (mode == HEX2_SWIGLU_SILU) ? HEX2_SLOT_Q : HEX2_SLOT_XNORM;
            pool->M = M;
            pool->N = ins->n;
            pool->act = HEX2_ACT_SWIGLU;
            pool->swiglu_mode = mode;
            pool->src0 = ctx->slot[HEX2_SLOT_Q];
            pool->src1 = ctx->slot[HEX2_SLOT_K];
            pool->dst = ctx->slot[d_id];
            pool_run(&s, HEX2_JOB_SWIGLU);
            if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
            dump_slot = d_id; dump_width = ins->n;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[4] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_SWIGLU, dt);
        } else if (ins->op == HEX2_OP_ROUTER_TOPK) {
            run_router_topk(&s, pc, ins, &mprof);
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[2] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_ROUTER_TOPK, dt);
        } else if (ins->op == HEX2_OP_EXPERT_FFN) {
            if (HEX2_MM_DST(ins->flags) == HEX2_SLOT_X) tap_wait_x(&tap, &s);
            run_expert_ffn(&s, pc, ins, &qsrc, &mprof, tm, prof_on ? op_prof : NULL);
            dump_slot = HEX2_MM_DST(ins->flags); dump_width = ins->k;
            if (__builtin_expect(prof_on, 0))
                op_prof_add_op(op_prof, HEX2_OP_EXPERT_FFN, HAP_perf_get_qtimer_count() - ts);
        } else if (ins->op == HEX2_OP_CPU_EXPORT) {
            /* HVX copy to the cached workspace + dccleana per line; then publish the event */
            pool->M = M;
            pool->N = ins->n;
            pool->src0 = ctx->slot[HEX2_MM_SRC(ins->flags)];
            pool->dst = (float *)(work + HEX2_WORK_EXP_OFF);
            pool_run(&s, HEX2_JOB_EXPORT);
            if (ins->flags & HEX2_EXP_MOE_ROUTE) {
                const uint32_t r_off = hex2_exp_route_off(M, ins->n);
                const uint32_t r_bytes = M * (uint32_t)sizeof(hex2_moe_route_t);
                if (r_off + r_bytes > HEX2_WORK_ROWS_BYTES) {
                    hex2_dmaq_drain(&ctx->dmaq);
                    return AEE_EBADPARM;
                }
                dc_inv_range(ctx->moe_route, r_bytes);
                uint8_t *dst_r = work + HEX2_WORK_EXP_OFF + r_off;
                memcpy(dst_r, ctx->moe_route, r_bytes);
                dc_clean_range_dsp(dst_r, r_bytes);
                __asm__ volatile("syncht" ::: "memory");
            }
            ctx->mbox->dsp_evt = ++ctx->evt_exp;
            mbox_publish(ctx);
            n_sync++;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[6] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_CPU_EXPORT, dt);
        } else if (ins->op == HEX2_OP_CPU_ADD) {
            const uint32_t d_id = HEX2_MM_DST(ins->flags);
            const uint64_t w0 = tm[5], j0 = tm[6];
            if (d_id == HEX2_SLOT_X) tap_wait_x(&tap, &s);
            run_cpu_add(&s, ins, ctx->slot[d_id], &tm[5], &tm[6]);
            if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
            n_sync++;
            if (__builtin_expect(prof_on, 0)) {
                const uint64_t dw = tm[5] - w0, dj = tm[6] - j0;
                op_prof_add_op(op_prof, HEX2_OP_CPU_ADD, dw + dj);
                op_prof_add_op(op_prof, HEX2_OP_PROF_SLOT_SYNC_WAIT, dw);
            }
        } else {
            if (__builtin_expect(prof_on, 0))
                op_prof_add_op(op_prof, op_prof_vm_slot(ins->op), HAP_perf_get_qtimer_count() - ts);
        }
        if (dump && pc == step->dump_pc) break;
    }

    /* Let in-flight prefetches land before reusing the queue for the output */
    hex2_dmaq_drain(&ctx->dmaq);
    step_telemetry(step, &s, tm, &mprof, n_sync, max_layer);

    if (dump && dump_slot < HEX2_N_SLOTS) {
        /* [dst slot FP32 M x width][+1 MiB: int8 activations of the last quantized source][+1.5 MiB: scales] */
        (void)hex2_dmaq_push(&ctx->dmaq, work + out_hidden_off, ctx->slot[dump_slot], M * dump_width * 4U);
        /* aq/as live in cached DDR (possibly dirty in L2): bounce them through VTCM for the bypass DMA */
        uint8_t *bounce = ctx->ring[0];
        memcpy(bounce, ctx->aq, ctx->act_stride);
        memcpy(bounce + ctx->act_stride, ctx->as, ctx->act_stride / 32U * 4U);
        (void)hex2_dmaq_push(&ctx->dmaq, work + out_hidden_off + 1024U * 1024U, bounce, ctx->act_stride);
        (void)hex2_dmaq_push(&ctx->dmaq, work + out_hidden_off + 1536U * 1024U, bounce + ctx->act_stride, ctx->act_stride / 32U * 4U);
        step->dump_pc = pc;
    } else {
        (void)hex2_dmaq_push(&ctx->dmaq, work + out_hidden_off, ctx->slot[HEX2_SLOT_X], M * dim * 4U);
    }
    step->t_total = (uint32_t)(HAP_perf_get_qtimer_count() - t_step0);
    (void)hex2_dmaq_push(&ctx->dmaq, work + step_off, step, (uint32_t)sizeof(hex2_step_desc_t));
    if (__builtin_expect(prof_on, 0)) op_prof_flush(ctx, op_prof);
    hex2_dmaq_drain(&ctx->dmaq);
    return AEE_SUCCESS;
}

#define HEX2_SERVE_IDLE_TICKS (19200000ULL * 10ULL) /* return after 10 s without a step */

AEEResult hex2_serve(remote_handle64 h, uint32 *steps_done) {
    hex2_ctx_t *ctx = (hex2_ctx_t *)(uintptr_t)h;
    *steps_done = 0U;
    if (!ctx || !ctx->initialized) return AEE_EBADSTATE;
    hex2_mbox_t *mb = ctx->mbox;
    /* VTCM contents do not survive the idle time between FastRPC calls (measured: SEG_SRAM read back as
     * garbage after >= 1 s idle following init_session), so re-pin SEG_SRAM on every serve() entry.
     * Everything else in VTCM is rewritten by each step. */
    {
        const hex2_header_t *hdr = (const hex2_header_t *)ctx->arena_map[0];
        if (!ctx->sram_stream && hdr->sram_bytes)
            memcpy(ctx->vtcm_base, (const uint8_t *)ctx->arena_map[0] + hdr->sram_off, (size_t)hdr->sram_bytes);
    }
    /* HMX belongs to this (VM) thread for the whole serve() call (uses SDK 6.7 lock4 when supported). */
    ctx->hmx_locked = (ctx->pf.mp || ctx->enc_hmx_ready) && ctx->hmx_voted && hmx_lock_acquire(ctx);
    ctx->hmx_bias_mode = HEX2_HMX_BIAS_NONE;
    ctx->hmx_w4_shift = 0xFFFFFFFFU;
    mb->serving = 1U;
    mbox_publish(ctx);
    uint64_t idle0 = HAP_perf_get_qtimer_count();
    uint32_t n = 0U;
    for (;;) {
        __asm__ volatile("dcinva(%0)" :: "r"(&mb->go_seq) : "memory");
        if (mb->stop) break;
        const uint32_t go = mb->go_seq;
        if (go != ctx->done_seq) {
            const int rc = step_exec(ctx);
            ctx->done_seq = go;
            mb->status = rc;
            mb->done_seq = go;
            mbox_publish(ctx);
            n++;
            idle0 = HAP_perf_get_qtimer_count();
            continue;
        }
        if (HAP_perf_get_qtimer_count() - idle0 > HEX2_SERVE_IDLE_TICKS) break;
        __asm__ volatile("pause(#16)" ::: "memory");
    }
    hmx_lock_release(ctx);
    mb->serving = 0U;
    mbox_publish(ctx);
    *steps_done = n;
    return AEE_SUCCESS;
}


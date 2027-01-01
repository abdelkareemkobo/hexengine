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

static inline void *hex2_hap_mmap(void *addr, size_t len, int prot, int flags, int fd, long offset) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ <= 73)
    if (len > (size_t)0x7FFFFFFFU) return (void *)-1;
    return HAP_mmap(addr, (int)len, prot, flags, fd, offset);
#else
    return HAP_mmap2(addr, len, prot, flags, fd, offset);
#endif
}

static inline int hex2_hap_munmap(void *addr, size_t len) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ <= 73)
    return HAP_munmap(addr, (int)len);
#else
    return HAP_munmap2(addr, len);
#endif
}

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
    uint32_t kv_staged;     /* whole layer resident */
    uint32_t kv_slots;      /* one or two KV windows */
    uint32_t kv_tiles;      /* 32-row tiles per DMA window */
    uint32_t att_tiles;     /* keep softmax and PV reduction boundaries independent of DMA size */
    uint32_t e_bytes;       /* one FP16 weight (or native HMX digit) buffer (two, double-buffered) */
    uint32_t slot_bytes;    /* one exact-tile ring slot */
    uint32_t ring_slots;    /* weight ring depth (2 for FP16-only, 3 when native HMX fits) */
    uint32_t c_tiles_cap;   /* max column tiles per chunk for chunk-pipelined HEX2_PF_FP32 PF_OUT */
    uint32_t c_buf_bytes;   /* one ping-pong pf_c buffer size (two, double-buffered) */
    uint32_t off_x, off_q, off_k, off_v, off_out, off_att_c, off_g, off_u, off_a, off_au8, off_c, off_bias, off_kv, off_e, off_ring;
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
    uint8_t  *conv_slab, *conv_stage;
    uint32_t  conv_bytes, conv_layer_bytes, conv_stage_bytes, conv_hist_bytes, n_conv_layers, n_conv_slots, d_conv;
    uint32_t  dn_spec, dn_hv, dn_hk, dn_dh, dn_conv_dim, dn_val_dim, dn_stage_heads, dn_stage_bufs;
    float    *dn_ddr_scratch; /* cached DDR [dn_stage_heads x 2 x 32 x dn_dh] for chunkwise prefill */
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
    float    *rope_c_swa, *rope_s_swa;
    const hex2_ext_hdr_t *ext;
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
    uint8_t  *pf_a, *pf_au8, *pf_c[2], *pf_att_c, *pf_g, *pf_u, *pf_e[2], *pf_bias;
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
    uint32_t dn_issued, dn_done;
    uint32_t dn_hist_seq, dn_scale_seq, dn_w0_seq;
    /* consumer */
    uint32_t consumed;
    uint32_t dyn_chunks;
    uint32_t attn_done;
    uint32_t wb_seq, wb_pending;
    uint32_t conv_slot, conv_action, conv_aux, conv_seq, conv_pending;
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
    if (ctx->conv_slab) hex2_hap_munmap(ctx->conv_slab, ctx->conv_bytes);
    ctx->conv_stage = ctx->conv_slab = NULL;
    ctx->conv_bytes = 0U;
    ctx->conv_layer_bytes = ctx->conv_stage_bytes = ctx->conv_hist_bytes = 0U;
    ctx->n_conv_layers = ctx->n_conv_slots = ctx->d_conv = 0U;
    ctx->dn_spec = ctx->dn_hv = ctx->dn_hk = ctx->dn_dh = ctx->dn_conv_dim = ctx->dn_val_dim = ctx->dn_stage_heads = ctx->dn_stage_bufs = 0U;
    free(ctx->dn_ddr_scratch);
    ctx->dn_ddr_scratch = NULL;
    while (ctx->n_slabs) {
        const uint32_t i = --ctx->n_slabs;
        hex2_hap_munmap(ctx->slab[i], ctx->slab_bytes[i]);
    }
    if (ctx->work_map) {
        hex2_hap_munmap(ctx->work_map, (size_t)ctx->work_bytes);
        ctx->work_map = NULL;
    }
    while (ctx->n_arenas) {
        ctx->n_arenas--;
        hex2_hap_munmap(ctx->arena_map[ctx->n_arenas], (size_t)ctx->arena_bytes[ctx->n_arenas]);
        ctx->arena_map[ctx->n_arenas] = NULL;
    }
    ctx->mbox = NULL;
    free(ctx->aq);
    free(ctx->as);
    free(ctx->asum16);
    free(ctx->rope_c);
    free(ctx->rope_s);
    free(ctx->rope_c_swa);
    free(ctx->rope_s_swa);
    ctx->rope_c_swa = ctx->rope_s_swa = NULL;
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

static inline uint32_t umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

/* VTCM bytes needed for everything except the weight ring, for m tokens */
static uint32_t layout_bytes(const hex2_header_t *hdr, const hex2_ctx_t *ctx, uint32_t sram_pin_bytes, uint32_t ffn_max, uint32_t m, uint32_t kv_stage_bytes) {
    const uint32_t q_dim = hdr->n_heads * hdr->head_dim, kv_dim = hdr->n_kv_heads * hdr->head_dim;
    const uint32_t ffn = ffn_max, dim = hdr->dim;
    const uint32_t conv_bytes = ctx->conv_stage_bytes;
    const uint32_t dn_ba = ctx->dn_spec ? HEX2_DELTANET_BA_STRIDE(ctx->dn_hv) : 0U;
    const uint32_t w_xn = umax(umax(dim, ffn), ctx->dn_val_dim);
    const uint32_t w_q = umax(umax(q_dim, ffn), ctx->dn_conv_dim ? ctx->dn_conv_dim : (conv_bytes ? 3U * dim : dim));
    const uint32_t w_k = umax(umax(kv_dim, ffn), ctx->dn_val_dim);
    const uint32_t w_v = umax(kv_dim, dn_ba);
    uint32_t b = align4k(sram_pin_bytes) + 4096U;
    b += align4k(m * dim * 4U) + align4k(m * w_xn * 4U) + align4k(m * w_q * 4U) + align4k(m * w_k * 4U)
       + align4k(m * w_v * 4U) + align4k(m * q_dim * 4U);
    b += conv_bytes + kv_stage_bytes + align4k(m * hdr->n_heads * 2U * sizeof(float));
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
                        const uint8_t *pf_role, uint32_t pf_c_tiles,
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
                if (!is_native && pf_role && pf_role[pc] == HEX2_PF_FP32 && pf_c_tiles && pf_c_tiles < tpc)
                    tpc = pf_c_tiles;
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
        if (in->op == HEX2_OP_CPU_EXPORT && (pc == 0U || prog[pc - 1U].op != HEX2_OP_RMSNORM || (prog[pc - 1U].flags & (HEX2_NORM_INPLACE | HEX2_NORM_ADD_TO_X))))
            return -1;
        if (in->op == HEX2_OP_RMSNORM && HEX2_NORM_SRC(in->flags) != HEX2_SLOT_X &&
            HEX2_NORM_SRC(in->flags) != HEX2_SLOT_Q) return -1;
        if (in->op == HEX2_OP_SWIGLU && HEX2_SWIGLU_MODE(in->flags) == HEX2_SWIGLU_SIGMOID_MUL) {
            if (pc < 2 || prog[pc - 2U].op != HEX2_OP_ATTENTION || prog[pc - 1U].op != HEX2_OP_MATMUL ||
                HEX2_MM_SRC(prog[pc - 1U].flags) != HEX2_SLOT_XNORM || HEX2_MM_DST(prog[pc - 1U].flags) != HEX2_SLOT_Q ||
                prog[pc - 1U].n != ((in->n + 31U) & ~31U)) return -1;
        }
        if (in->op == HEX2_OP_SHORTCONV) {
            if (!pc || pc + 1U >= n || prog[pc - 1U].op != HEX2_OP_MATMUL ||
                HEX2_MM_DST(prog[pc - 1U].flags) != HEX2_SLOT_Q || prog[pc - 1U].n != 3U * in->n ||
                prog[pc + 1U].op != HEX2_OP_MATMUL || HEX2_MM_SRC(prog[pc + 1U].flags) != HEX2_SLOT_XNORM ||
                !((HEX2_MM_DST(prog[pc + 1U].flags) == HEX2_SLOT_X && (prog[pc + 1U].flags & HEX2_MM_ADD_TO_DST)) ||
                  (HEX2_MM_DST(prog[pc + 1U].flags) == HEX2_SLOT_Q && !(prog[pc + 1U].flags & HEX2_MM_ADD_TO_DST))))
                return -1;
            continue;
        }
        if (in->op == HEX2_OP_DELTANET) {
            const uint32_t hv = (in->fmt >> 8) & 0xFFU, hk = in->fmt & 0xFFU;
            const uint32_t dh = hv ? (in->n / hv) : 0U;
            const uint32_t cdim = HEX2_DELTANET_CONV_DIM(hv, hk, dh);
            const uint32_t ba = HEX2_DELTANET_BA_STRIDE(hv);
            if (pc < 3U || pc + 1U >= n || !hv || !hk || !dh || hv * dh != in->n ||
                prog[pc - 3U].op != HEX2_OP_MATMUL || HEX2_MM_DST(prog[pc - 3U].flags) != HEX2_SLOT_Q || prog[pc - 3U].n != cdim ||
                prog[pc - 2U].op != HEX2_OP_MATMUL || HEX2_MM_DST(prog[pc - 2U].flags) != HEX2_SLOT_K || prog[pc - 2U].n != in->n ||
                prog[pc - 1U].op != HEX2_OP_MATMUL || HEX2_MM_DST(prog[pc - 1U].flags) != HEX2_SLOT_V || prog[pc - 1U].n != ba ||
                prog[pc + 1U].op != HEX2_OP_MATMUL || HEX2_MM_SRC(prog[pc + 1U].flags) != HEX2_SLOT_XNORM || prog[pc + 1U].k != in->n ||
                !((HEX2_MM_DST(prog[pc + 1U].flags) == HEX2_SLOT_X && (prog[pc + 1U].flags & HEX2_MM_ADD_TO_DST)) ||
                  (HEX2_MM_DST(prog[pc + 1U].flags) == HEX2_SLOT_Q && !(prog[pc + 1U].flags & HEX2_MM_ADD_TO_DST))))
                return -1;
            continue;
        }
        if (in->op != HEX2_OP_MATMUL) continue;
        const uint32_t s_id = HEX2_MM_SRC(in->flags), d_id = HEX2_MM_DST(in->flags);
        if (s_id != HEX2_SLOT_XNORM && s_id != HEX2_SLOT_OUT &&
            !(hex2_is_native_hmx_fmt(in->fmt) && s_id == HEX2_SLOT_X)) return -1;
        if (pc + 2U < n && prog[pc + 1U].op == HEX2_OP_MATMUL && prog[pc + 2U].op == HEX2_OP_SWIGLU &&
            HEX2_SWIGLU_MODE(prog[pc + 2U].flags) != HEX2_SWIGLU_SIGMOID_MUL) {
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
    uint32_t after_swiglu = 0U, has_conv = 0U, min_kv = kv_dim, gate = 0U, post = 0U;
    uint32_t dn_conv = 0U, dn_val = 0U, dn_ba = 0U;
    for (uint32_t pc = 0U; pc < n_inst; ++pc) {
        const hex2_vm_inst_t *in = &prog[pc];
        if (in->op == HEX2_OP_ATTENTION && in->k && in->k < min_kv) min_kv = in->k;
        if (in->op == HEX2_OP_SHORTCONV) { has_conv = 1U; after_swiglu = 0U; continue; }
        if (in->op == HEX2_OP_DELTANET) {
            const uint32_t hv = (in->fmt >> 8) & 0xFFU, hk = in->fmt & 0xFFU;
            const uint32_t dh = hv ? (in->n / hv) : 0U;
            dn_conv = umax(dn_conv, HEX2_DELTANET_CONV_DIM(hv, hk, dh));
            dn_val = umax(dn_val, in->n);
            dn_ba = umax(dn_ba, HEX2_DELTANET_BA_STRIDE(hv));
            has_conv = 1U;
            after_swiglu = 0U;
            continue;
        }
        if (in->op == HEX2_OP_SWIGLU) {
            after_swiglu = HEX2_SWIGLU_MODE(in->flags) != HEX2_SWIGLU_SIGMOID_MUL;
            if (!after_swiglu) gate = umax(gate, (in->n + 31U) & ~31U);
            continue;
        }
        if (in->op == HEX2_OP_RMSNORM && HEX2_NORM_SRC(in->flags) == HEX2_SLOT_Q) post = dim;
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
    pl->off_k = pl->off_q + align4k(mp * umax(q_dim, dn_conv) * 4U);
    pl->off_v = pl->off_k + align4k(mp * umax(kv_dim, dn_val) * 4U);
    uint32_t qkv_end = pl->off_v + align4k(mp * umax(kv_dim, dn_ba) * 4U);
    if (has_conv && !dn_conv) qkv_end = umax(qkv_end, pl->off_q + align4k(mp * 3U * dim * 4U));
    /* After KV append, QKV holds the padded gate and FP32 attention rows.
     * Gated attention reuses dead Q for its PV FP16 tiles when gate >= q_dim/2 (e.g. Qwen3.5),
     * otherwise appends att_c right after off_out. FFN down writes post-norm input to Q while G/U are live. */
    pl->off_out = u1 + align4k(mp * gate * 4U);
    qkv_end = umax(qkv_end, pl->off_out + align4k(mp * q_dim * 4U));
    const uint32_t att_c_bytes = align4k(mp * q_dim * 2U);
    if (gate) {
        if (align4k(mp * gate * 4U) >= att_c_bytes) {
            pl->off_att_c = pl->off_q;
        } else {
            pl->off_att_c = pl->off_out + align4k(mp * q_dim * 4U);
            qkv_end = umax(qkv_end, pl->off_att_c + att_c_bytes);
        }
    }
    pl->off_g = u1 + align4k(mp * post * 4U);
    const uint32_t g_bytes = align4k(mp * ffn_n * 2U);
    pl->off_u = pl->off_g + g_bytes;
    const uint32_t gu_end = pl->off_u + g_bytes;
    /* Double-buffered chunk-pipelined PF_OUT shrinks pf_c from mp*c_n*2 (up to 1.5 MiB!) to 2x64..128 KiB
     * and overlaps PF_OUT(q-2) + PF_DEQ(q) with HMX(q-1) with zero extra worker pool wakeups. */
    const uint32_t c_ntiles = (c_n + 31U) / 32U;
    const uint32_t c_cap = (mp > 64U && max_fp16_k >= 2048U) ? 8U : 16U;
    const uint32_t c_tiles_cap = (c_ntiles && c_ntiles < c_cap) ? c_ntiles : (c_ntiles ? c_cap : 1U);
    const uint32_t c_buf_bytes = align4k(mp * c_tiles_cap * 32U * 2U);
    const uint32_t c_bytes = 2U * c_buf_bytes;
    /* pf_c is disjoint in lifetime from pf_u (unused during gate/up; pf_u dead during ffn_down) and sits above qkv */
    pl->off_c = umax(qkv_end, pl->off_u);
    /* The tail of the up buffer is free until attention has consumed K/V.
     * Keep the window disjoint from the HMX projection output in pf_c. */
    const uint32_t kv_default = pl->off_c + c_bytes;
    const uint32_t act_base = umax(gu_end, kv_default);
    /* Hybrid DeltaNet layers leave a dead hole between Attention's Q/OUT and off_k during Attention
     * layers, where non-staged KV windows (prefetched only when ins->layer == s->pf_layer) fit for free! */
    uint32_t att_q_end = umax(pl->off_q + align4k(mp * q_dim * 4U), pl->off_out + align4k(mp * q_dim * 4U));
    if (gate && pl->off_att_c != pl->off_q)
        att_q_end = umax(att_q_end, pl->off_att_c + att_c_bytes);
    const int small = hdr->head_dim == 256U && usable <= 4194304U;
    const uint32_t bt_hi = small ? 8U : HEX2_PF_LT_BLK;
    const uint32_t bt_lo = (mp >= 64U) ? 2U : bt_hi;
    const uint32_t mqt = q_dim / min_kv * (mp / 32U), nv = hdr->head_dim / 32U;
    const uint32_t e_mm = has_fp16_mm ? (HEX2_TILE_ROWS * max_fp16_k * 2U) : (mt64 * 12288U);
    const uint32_t multi_m = (mp < HEX2_MAX_SEQ_BATCH) ? mp : HEX2_MAX_SEQ_BATCH;
    const uint32_t multi = multi_m * q_dim * 4U + align4k(multi_m * hdr->n_heads * 2U * sizeof(float));
    /* One 32 x 10752 FP16 tile takes 672 KiB. Use 32 KiB granule for conv models on 4 MiB or mp > 64. */
    const uint32_t granule = (has_conv && (usable <= 4194304U || mp > 64U)) ? 32768U : 65536U;
    const uint32_t rs_hi = has_native ? 3U : HEX2_PF_RING_SLOTS;
    for (uint32_t base_tiles = bt_hi; base_tiles >= bt_lo; base_tiles >>= 1) {
        const int full = (!small && kv_fmt == HEX2_KV_Q4_0) ||
            (usable > 4194304U && hex2_kv_layer_bytes_fmt(32U * base_tiles, kv_dim, kv_fmt) <= 600U * 1024U);
        const uint32_t att = mp * q_dim * 2U + (2U * nv + mqt) * base_tiles * HEX2_HMX_TILE_BYTES
                           + mqt * nv * 4096U + align4k(mqt * 32U * 3U * sizeof(float));
        const uint32_t e_min = umax(umax(e_mm, e_floor), umax(att, multi) / 2U);
        /* Try two windows only at full ring depth, then exhaust the original one-window plan.
         * kv_stage must always hold at least mp rows so attn_prep can stage all M appended KV rows.
         * Two-window ping-pong also requires kv_tiles to divide base_tiles so every attention block
         * and multi-seq tile boundary aligns cleanly with the DMA window size. */
        const uint32_t kv_min_tiles = mp / 32U;
        for (uint32_t rs = rs_hi, kv_slots = (kv_staged || base_tiles < kv_min_tiles) ? 1U : 2U; rs >= HEX2_PF_RING_SLOTS; ) {
            const uint32_t kv_tiles0 = kv_slots == 1U || full ? base_tiles : base_tiles >> 1;
            const uint32_t kv_tiles = kv_tiles0 >= kv_min_tiles
                ? kv_tiles0
                : (kv_slots == 2U ? base_tiles : kv_min_tiles);
            off = act_base;
            pl->off_kv = kv_default;
            if (!kv_staged) {
                const uint32_t kv_win = align4k(kv_slots * hex2_kv_layer_bytes_fmt(32U * kv_tiles, kv_dim, kv_fmt));
                if (dn_conv && att_q_end + kv_win <= pl->off_k) {
                    pl->off_kv = att_q_end;
                } else {
                    off = umax(off, align4k(pl->off_kv + kv_win));
                }
            }
            pl->off_a = off; off += align4k(mp * umax(umax(dim, q_dim), dn_val) * 2U);
            if (max_native_non_ffn_k) {
                pl->off_au8 = off;
                off += align4k(mt64 * 64U * max_native_non_ffn_k);
            }
            pl->off_bias = off; off += 4096U;
            if (kv_staged) {
                pl->off_kv = off;
                off += hex2_kv_layer_bytes_fmt(hdr->max_seq, kv_dim, kv_fmt);
            }
            const uint32_t rem = off < usable ? usable - off : 0U;
            const uint32_t n_pass = ((has_native && !has_fp16_mm) || (mp >= 64U && has_fp16_mm && !has_native)) ? 2U : 1U;
            for (uint32_t pass = 0U; pass < n_pass; ++pass) {
                const uint32_t s_floor = (pass == 0U && has_native && !has_fp16_mm) ? umax(max_tile, 512U * 1024U) : max_tile;
                const uint32_t tight_ring = (pass == 1U && mp >= 64U && has_fp16_mm && !has_native) ? 1U : 0U;
                for (uint32_t e = (rem / 2U) & ~(granule - 1U); e >= e_min && e >= 65536U; e -= granule) {
                    uint32_t s = s_floor;
                    if (has_fp16_mm && !tight_ring) {
                        for (uint32_t pc = 0U; pc < n_inst; ++pc) {
                            const hex2_vm_inst_t *in = &prog[pc];
                            if (in->op != HEX2_OP_MATMUL || hex2_is_native_hmx_fmt(in->fmt)) continue;
                            uint32_t t = e / (HEX2_TILE_ROWS * in->k * 2U);
                            if (t > in->n / HEX2_TILE_ROWS) t = in->n / HEX2_TILE_ROWS;
                            if (role[pc] == HEX2_PF_FP32 && t > c_tiles_cap) t = c_tiles_cap;
                            s = umax(s, t * in->tile_bytes);
                        }
                    }
                    s = align4k(s);
                    /* +4 KiB gap between pf_e[0] and pf_e[1] prevents power-of-2 (e.g. 1 MiB) VTCM bank aliasing */
                    const uint32_t e_gap = ((e & (e - 1U)) == 0U) ? 4096U : 0U;
                    if (2U * e + e_gap + rs * s <= rem) {
                        pl->mp = mp;
                        pl->kv_staged = kv_staged;
                        pl->kv_slots = kv_slots;
                        pl->kv_tiles = kv_tiles;
                        pl->att_tiles = base_tiles;
                        pl->e_bytes = e;
                        pl->ring_slots = rs;
                        pl->c_tiles_cap = c_tiles_cap;
                        pl->c_buf_bytes = c_buf_bytes;
                        pl->slot_bytes = (has_native || tight_ring) ? (((rem - 2U * e - e_gap) / rs) & ~4095U) : s;
                        pl->off_e = off;
                        pl->off_ring = off + 2U * e + e_gap;
                        return 0;
                    }
                }
            }
            if (kv_slots == 2U) kv_slots = 1U;
            else --rs;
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

    void *w = hex2_hap_mmap(NULL, (size_t)work_bytes, HAP_PROT_READ | HAP_PROT_WRITE, 0, work_fd, 0);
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
        void *m = hex2_hap_mmap(NULL, (size_t)at->a[i].bytes, HAP_PROT_READ, 0, at->a[i].fd, 0);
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
        (hdr->head_dim != 64U && hdr->head_dim != 128U && hdr->head_dim != 256U) || !hdr->n_layers || hdr->n_layers > HEX2_MAX_LAYERS ||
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
        if (ext->magic != HEX2_EXT_MAGIC || ext->size < sizeof(hex2_ext_hdr_t) ||
            ext->sliding_window > HEX2_MAX_SEQ ||
            !isfinite(ext->attn_logit_softcap) || ext->attn_logit_softcap < 0.0f ||
            !isfinite(ext->post_norm_eps) || ext->post_norm_eps < 0.0f) {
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
    ctx->ext = ext;
    if (hdr->rope_dim > hdr->head_dim || (hdr->rope_dim & 1U) ||
        (hdr->rope_dim && (uint64_t)hdr->sram_rope_freq_off + hdr->rope_dim * 2U > hdr->sram_bytes) ||
        (ext && ext->sram_rope_freq_swa_off && ((ext->sram_rope_freq_swa_off & 3U) ||
         (uint64_t)ext->sram_rope_freq_swa_off + hdr->rope_dim * 2U > hdr->sram_bytes))) {
        ctx_cleanup(ctx);
        return AEE_EBADPARM;
    }
    if (ext && ext->n_conv_layers) {
        const hex2_conv_table_t *ct = (const hex2_conv_table_t *)((uint8_t *)w + HEX2_WORK_CONV_TABLE_OFF);
        dc_inv_range(ct, sizeof(*ct));
        const uint32_t spec = ext->pad;
        uint32_t expect_dim = hdr->dim;
        uint32_t hist_bytes = 0U, stride = 0U, stage_bytes = 0U;
        uint32_t hv = 0U, hk = 0U, dh = 0U, stage_heads = 0U;
        if (ext->shortconv_l_cache < 2U || ext->shortconv_l_cache > 8U ||
            ext->n_conv_layers > hdr->n_layers || !hdr->dim || hdr->dim > 65536U || hdr->dim % 32U ||
            ct->fd < 0 || ct->n_conv_layers != ext->n_conv_layers ||
            ct->d_conv != ext->shortconv_l_cache - 1U || !ct->n_slots || ct->n_slots > 255U) {
            ctx_cleanup(ctx);
            return AEE_EBADPARM;
        }
        if (spec) {
            hv = HEX2_DELTANET_HV(spec);
            hk = HEX2_DELTANET_HK(spec);
            dh = HEX2_DELTANET_DHEAD(spec);
            expect_dim = HEX2_DELTANET_CONV_DIM(hv, hk, dh);
            if (!hv || !hk || (hv % hk) || !dh || (dh % 32U) || dh > 256U || expect_dim > 65536U) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
            hist_bytes = hex2_conv_hist_bytes(ct->d_conv, expect_dim);
            stride = hex2_conv_layer_bytes(ct->d_conv, expect_dim, spec);
            /* Fit all <=16 FP16 heads (<=512 KiB) in 1 single wave (same 588 KiB VTCM as 2x8!) so
             * stream_pump prefetches the entire layer + ssm_out concurrently with zero DMA fence! */
            stage_heads = (dh == 128U && hv <= 16U) ? hv : ((dh == 128U && hv >= 8U) ? 8U : ((hv < 4U) ? hv : 4U));
            const uint32_t dn_head_bytes = (dh == 128U) ? 32768U : (dh * dh * 4U);
            const uint32_t wave_bytes = stage_heads * dn_head_bytes;
            const uint32_t scale_bytes = (dh == 128U) ? ((hv * 4U + 127U) & ~127U) : 0U;
            const uint32_t nbufs = (hv > stage_heads) ? 2U : 1U;
            stage_bytes = align4k(hist_bytes + nbufs * wave_bytes + scale_bytes);
            ctx->dn_stage_bufs = nbufs;
            const uint32_t ddr_heads = (stage_heads < 4U) ? stage_heads : 4U;
            ctx->dn_ddr_scratch = (float *)memalign(128, (size_t)ddr_heads * 2U * 32U * dh * sizeof(float));
            if (!ctx->dn_ddr_scratch) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        } else {
            hist_bytes = align4k(ct->d_conv * expect_dim * 4U);
            stride = hist_bytes;
            stage_bytes = stride;
        }
        if (ct->dim != expect_dim || (uint64_t)ct->n_slots * ct->n_conv_layers * stride > ct->bytes) {
            ctx_cleanup(ctx);
            return AEE_EBADPARM;
        }
        void *m = hex2_hap_mmap(NULL, ct->bytes, HAP_PROT_READ | HAP_PROT_WRITE, 0, ct->fd, 0);
        if (!m || m == (void *)-1) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        ctx->conv_slab = (uint8_t *)m;
        ctx->conv_bytes = ct->bytes;
        ctx->conv_layer_bytes = stride;
        ctx->conv_stage_bytes = stage_bytes;
        ctx->conv_hist_bytes = hist_bytes;
        ctx->n_conv_layers = ct->n_conv_layers;
        ctx->n_conv_slots = ct->n_slots;
        ctx->d_conv = ct->d_conv;
        ctx->dn_spec = spec;
        ctx->dn_hv = hv;
        ctx->dn_hk = hk;
        ctx->dn_dh = dh;
        ctx->dn_conv_dim = spec ? expect_dim : 0U;
        ctx->dn_val_dim = spec ? hv * dh : 0U;
        ctx->dn_stage_heads = stage_heads;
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
        void *m = hex2_hap_mmap(NULL, (size_t)n, HAP_PROT_READ | HAP_PROT_WRITE, 0, kt->slabs.a[i].fd, 0);
        if (!m || m == (void *)-1) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        ctx->slab[i] = m;
        ctx->slab_bytes[i] = (uint32_t)n;
        ctx->n_slabs++;
    }
    const uint32_t total_kv_layers = ctx->is_asr ? (2U * hdr->n_layers) : hdr->n_layers;
    for (uint32_t l = 0; l < total_kv_layers; ++l) {
        const uint32_t a = kt->arena[l], off = kt->off[l];
        if (a == 0xFFFFFFFFU && !ctx->is_asr) continue;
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
    /* On a 4 MiB page the hybrid projections need the space otherwise pinned
     * by the norms and taps. These immutable weights can use the DDR view. */
    ctx->sram_stream = (hdr->runtime_flags & HEX2_HDR_SRAM_STREAM) || hdr->sram_bytes > 1536U * 1024U ||
                       ((ctx->d_conv || hdr->head_dim == 256U || (ext && ext->sliding_window)) && usable <= want4);
    const uint32_t sram_pin_bytes = ctx->sram_stream ? 0U : (uint32_t)hdr->sram_bytes;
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
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ <= 73)
        /* Scan decoder, prefill and encoder before allocating chunks. FP16 HMX remains available. */
        if (ins->op == HEX2_OP_MATMUL && hex2_is_native_hmx_fmt(ins->fmt)) {
            ctx_cleanup(ctx);
            return AEE_EUNSUPPORTED;
        }
#endif
        if (ins->op == HEX2_OP_ATTENTION) {
            const uint32_t layer_lim = (ctx->is_asr && pc >= dec_scan_n) ? ctx->enc_layers : hdr->n_layers;
            if (((ins->flags & HEX2_ATT_SWA) && (!ext || !ext->sliding_window)) ||
                ((ins->flags & HEX2_ATT_SCALE_EMBD) && hdr->dim < hdr->n_heads) ||
                ins->layer >= layer_lim || (pc < dec_scan_n && kt->arena[ins->layer] >= ctx->n_slabs) ||
                (ctx->d_conv && (!ins->k || ins->k > self_kv_dim || ins->k % 128U ||
                                 (ins->k % hdr->head_dim) || (hdr->n_heads * hdr->head_dim) % ins->k))) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
        } else if (pc < dec_scan_n && ins->op == HEX2_OP_RMSNORM && HEX2_NORM_SRC(ins->flags) >= HEX2_N_SLOTS) {
            ctx_cleanup(ctx);
            return AEE_EBADPARM;
        } else if (pc < dec_scan_n && ins->op == HEX2_OP_SWIGLU && HEX2_SWIGLU_MODE(ins->flags) == HEX2_SWIGLU_SIGMOID_MUL) {
            if (ins->k ? (ins->k != hdr->head_dim || ins->n != hdr->n_heads) : ins->n != hdr->head_dim * hdr->n_heads) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
        } else if (ins->op == HEX2_OP_SHORTCONV) {
            if (pc >= dec_scan_n || ctx->dn_spec || ins->layer >= ctx->n_conv_layers || ins->n != hdr->dim ||
                ins->k != ctx->d_conv + 1U || (ins->flags & ~HEX2_SC_NO_WRITE) || (ins->aux0 & 127U) ||
                (uint64_t)ins->aux0 + ins->k * ins->n * 4U > hdr->sram_bytes) {
                ctx_cleanup(ctx);
                return AEE_EBADPARM;
            }
        } else if (ins->op == HEX2_OP_DELTANET) {
            if (pc >= dec_scan_n || !ctx->dn_spec || ins->layer >= ctx->n_conv_layers ||
                ins->n != ctx->dn_val_dim || ins->k != ctx->d_conv + 1U ||
                ins->fmt != (uint16_t)((ctx->dn_hv << 8) | ctx->dn_hk) ||
                (ins->flags & ~HEX2_SC_NO_WRITE) || (ins->aux0 & 127U) || (ins->aux1 & 127U) ||
                (uint64_t)ins->aux0 + (uint64_t)ins->k * ctx->dn_conv_dim * 4U > hdr->sram_bytes ||
                (uint64_t)ins->aux1 + (uint64_t)HEX2_DELTANET_PARAMS_FLOATS(ctx->dn_hv, ctx->dn_dh) * 4U > hdr->sram_bytes) {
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
            const uint32_t need = layout_bytes(hdr, ctx, sram_pin_bytes, ffn_max, m_opts[i], kvb);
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
    if (ctx->d_conv) { ctx->conv_stage = v + off; off += ctx->conv_stage_bytes; }
    const uint32_t pf_base = off;
    {
        const uint32_t q_dim = hdr->n_heads * hdr->head_dim, ffn = ffn_max, dim = hdr->dim;
        const uint32_t dn_ba = ctx->dn_spec ? HEX2_DELTANET_BA_STRIDE(ctx->dn_hv) : 0U;
        const uint32_t widths[HEX2_N_SLOTS] = {
            dim, umax(umax(dim, ffn), ctx->dn_val_dim),
            umax(umax(q_dim, ffn), ctx->dn_conv_dim ? ctx->dn_conv_dim : (ctx->d_conv ? 3U * dim : dim)),
            umax(umax(self_kv_dim, ffn), ctx->dn_val_dim),
            umax(self_kv_dim, dn_ba), q_dim,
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
    ctx->pf_prog = hdr->pf_n_instructions ? prog + hdr->n_instructions : prog;
    ctx->pf_n_inst = hdr->pf_n_instructions ? hdr->pf_n_instructions : hdr->n_instructions;
    if (with_hmx && !ctx->is_asr) {
        ctx->pf_role = (uint8_t *)calloc(ctx->pf_n_inst + 1U, 1U);
        if (!ctx->pf_role) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        if (pf_roles(ctx->pf_prog, ctx->pf_n_inst, ctx->pf_role) == 0) {
            /* Prefer largest mp (128 -> 96 -> 64 -> 32) to amortize HVX PF_DEQ over more HMX row tiles! */
            static const uint32_t pf_opts[8][3] = {
                { 128U, 1U,  512U * 1024U }, { 128U, 0U, 0U },
                {  96U, 1U,  512U * 1024U }, {  96U, 0U, 0U },
                {  64U, 1U, 1024U * 1024U }, {  64U, 0U, 0U },
                {  32U, 1U, 1024U * 1024U }, {  32U, 0U, 0U },
            };
            for (uint32_t i = 0U; i < 8U && !ctx->pf.mp; ++i)
                (void)pf_plan(hdr, ctx->pf_prog, ctx->pf_n_inst, ctx->pf_role, pf_base, usable,
                              pf_opts[i][0], pf_opts[i][1], pf_opts[i][2], &ctx->pf);
        }
    }
    const uint32_t rows_cap = umax(m_cap, ctx->pf.mp);
    ctx->rope_c = (float *)memalign(128, rows_cap * hdr->head_dim * 4U);
    ctx->rope_s = (float *)memalign(128, rows_cap * hdr->head_dim * 4U);
    if (ext && ext->sram_rope_freq_swa_off) {
        ctx->rope_c_swa = (float *)memalign(128, rows_cap * hdr->head_dim * 4U);
        ctx->rope_s_swa = (float *)memalign(128, rows_cap * hdr->head_dim * 4U);
        if (!ctx->rope_c_swa || !ctx->rope_s_swa) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
    }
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
    if (build_chunks(ctx, prog, hdr->n_instructions, ctx->slot_bytes, 0U, 0U, 0U, NULL, 0U, &ctx->chunks, &ctx->inst_chunk0, &ctx->n_chunks) != 0) {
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
        if (build_chunks(ctx, ctx->enc_prog, ctx->enc_n_inst, enc_sb, enc_eb, enc_mp, ctx->enc_hmx_ready, NULL, 0U,
                         &ctx->enc_chunks, &ctx->enc_inst_chunk0, &ctx->enc_n_chunks) != 0) {
            ctx_cleanup(ctx);
            return AEE_ENOMEMORY;
        }
    }
    if (ctx->pf.mp) {
        const hex2_pf_plan_t *pl = &ctx->pf;
        if (build_chunks(ctx, ctx->pf_prog, ctx->pf_n_inst, pl->slot_bytes, pl->e_bytes, pl->mp, 0U,
                         ctx->pf_role, pl->c_tiles_cap,
                         &ctx->pf_chunks, &ctx->pf_inst_chunk0, &ctx->pf_n_chunks) != 0) {
            ctx_cleanup(ctx);
            return AEE_ENOMEMORY;
        }
        ctx->pf_slot[HEX2_SLOT_X] = (float *)(v + pl->off_x);
        ctx->pf_slot[HEX2_SLOT_Q] = (float *)(v + pl->off_q);
        ctx->pf_slot[HEX2_SLOT_K] = (float *)(v + pl->off_k);
        ctx->pf_slot[HEX2_SLOT_V] = (float *)(v + pl->off_v);
        ctx->pf_slot[HEX2_SLOT_OUT] = (float *)(v + pl->off_out);
        ctx->pf_slot[HEX2_SLOT_XNORM] = NULL;
        ctx->pf_g = v + pl->off_g;
        ctx->pf_u = v + pl->off_u;
        ctx->pf_a = v + pl->off_a;
        ctx->pf_au8 = pl->off_au8 ? (v + pl->off_au8) : NULL;
        ctx->pf_c[0] = v + pl->off_c;
        ctx->pf_c[1] = v + pl->off_c + pl->c_buf_bytes;
        ctx->pf_att_c = pl->off_att_c ? (v + pl->off_att_c) : NULL;
        ctx->pf_bias = v + pl->off_bias;
        ctx->pf_kv_stage = v + pl->off_kv;
        ctx->pf_e[0] = v + pl->off_e;
        ctx->pf_e[1] = v + pl->off_e + pl->e_bytes + (((pl->e_bytes & (pl->e_bytes - 1U)) == 0U) ? 4096U : 0U);
        const uint32_t pf_scale_cap = umax(HEX2_MAX_TOKENS, pl->mp);
        ctx->pf_row_scale = (float *)memalign(128, pf_scale_cap * sizeof(float));
        ctx->pf_a_scale = (float *)memalign(128, pf_scale_cap * sizeof(float));
        if (!ctx->pf_row_scale || !ctx->pf_a_scale) { ctx_cleanup(ctx); return AEE_ENOMEMORY; }
        for (uint32_t s = 0U; s < pl->ring_slots; ++s) ctx->pf_ring[s] = v + pl->off_ring + s * pl->slot_bytes;
        ctx->hmx_voted = hex2_vote_hmx(ctx, 1) == 0;
    }

    /* Attention work split: G q heads per item (G*NV <= 16), minimizing rounds x G for M = 1 */
    const uint32_t n_workers = ctx->hvx_pool.n_workers;
    {
        const uint32_t rep = hdr->n_heads / hdr->n_kv_heads, nv = hdr->head_dim / 32U;
        uint32_t best_g = 1U, best_cost = 0xFFFFFFFFU;
        for (uint32_t g = 1U; g <= 4U; g <<= 1) {
            if (rep % g || g * nv > 16U) continue;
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
            if (rep % g || g * nv > 16U) continue;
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

static inline uint32_t kv_first(uint32_t pos, uint32_t window) {
    return window && pos + 1U > window ? pos + 1U - window : 0U;
}

static inline uint8_t *conv_layer(hex2_ctx_t *ctx, uint32_t slot, uint32_t layer);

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
            const uint32_t width = ctx->d_conv ? ins->k : s->kv_dim;
            /* A single-block prefill borrows the up buffer after the previous FFN. */
            if (s->prefill && !ctx->pf.kv_staged && ins->layer != s->pf_layer) return;
            if (s->multi_seq && !s->seq_single_base) {
                if (s->staged) {
                    const uint32_t rows = s->kv_end < s->kv_rows ? s->kv_end : s->kv_rows;
                    if (rows) s->kv_seq = kv_copy_dim(s, kv_window_dim(s, 0, width), 0, ctx->kv[ins->layer], 0, rows, width);
                    s->kv_has_seq = rows != 0;
                } else {
                    s->kv_has_seq = 0;
                }
            } else {
                const uint32_t base = s->multi_seq ? s->seq_base[0] : 0U;
                const uint32_t swa = !s->staged && (ins->flags & HEX2_ATT_SWA) ? ctx->ext->sliding_window : 0U;
                const uint32_t first = kv_first(s->pos0, swa);
                const uint32_t prior = s->pos0 - first;
                const uint32_t rows = prior < s->kv_rows ? prior : s->kv_rows;
                if (rows) s->kv_seq = kv_copy_dim(s, kv_window_dim(s, 0, width), 0, ctx->kv[ins->layer], base + first, rows, width);
                s->kv_has_seq = rows != 0;
            }
            s->kv_issued++;
        } else if (ins->op == HEX2_OP_CROSS_ATTN && !(ins->flags & HEX2_XATTN_WRITE_KV) && !s->prefill) {
            if (s->kv_issued != s->attn_done) return;
            const uint32_t rows = s->enc_len < s->kv_rows ? s->enc_len : s->kv_rows;
            if (rows) s->kv_seq = kv_copy_dim(s, kv_window_dim(s, 0, s->cross_kv_dim), 0, ctx->cross_kv[ins->layer], 0, rows, s->cross_kv_dim);
            s->kv_has_seq = rows != 0;
            s->kv_issued++;
        } else if (ins->op == HEX2_OP_DELTANET) {
            if (s->dn_issued != s->dn_done) return;
            if (s->conv_pending && !hex2_dmaq_done(&ctx->dmaq, s->conv_seq)) return;
            s->conv_pending = 0U;
            const uint32_t use_fp16_s = (ctx->dn_dh == 128U) ? 1U : 0U;
            const uint32_t head_bytes = use_fp16_s ? 32768U : (ctx->dn_dh * ctx->dn_dh * 4U);
            const uint32_t nbufs = ctx->dn_stage_bufs ? ctx->dn_stage_bufs : 1U;
            const uint32_t wave_stride = ctx->dn_stage_heads * head_bytes;
            const uint32_t scale_bytes = use_fp16_s ? ((ctx->dn_hv * 4U + 127U) & ~127U) : 0U;
            const uint32_t w0_heads = (ctx->dn_hv < ctx->dn_stage_heads) ? ctx->dn_hv : ctx->dn_stage_heads;
            const uint32_t w0_bytes = w0_heads * head_bytes;
            uint8_t *layer = conv_layer(ctx, s->conv_slot, ins->layer);
            uint8_t *ssm_buf0 = ctx->conv_stage + ctx->conv_hist_bytes;
            uint8_t *scale_buf = ctx->conv_stage + ctx->conv_hist_bytes + nbufs * wave_stride;
            uint8_t *ddr_scales = layer + ctx->conv_hist_bytes + ctx->dn_hv * head_bytes;
            s->dn_hist_seq = hex2_dmaq_push(&ctx->dmaq, ctx->conv_stage, layer, ctx->conv_hist_bytes);
            s->bytes += ctx->conv_hist_bytes;
            if (scale_bytes) {
                s->dn_scale_seq = hex2_dmaq_push(&ctx->dmaq, scale_buf, ddr_scales, scale_bytes);
                s->bytes += scale_bytes;
            }
            s->dn_w0_seq = hex2_dmaq_push(&ctx->dmaq, ssm_buf0, layer + ctx->conv_hist_bytes, w0_bytes);
            s->bytes += w0_bytes;
            s->dn_issued++;
            /* Multi-wave DeltaNet fences here until run_deltanet launches its final wave.
             * Single-wave DeltaNet (all heads fit in conv_stage) advances s->pp++ immediately
             * so ssm_out prefetches concurrently behind the state read! */
            if (ctx->dn_stage_heads < ctx->dn_hv) return;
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
 * tiles are a_mt_stride apart). Dual-bank mxswapacc.hf overlaps MAC(tile i) with FP16 store(tile i-1). */
static void hmx_chunk(hex2_stream_t *s, const uint8_t *__restrict A, uint32_t Mt, uint32_t a_mt_stride, const uint8_t *__restrict E, uint32_t nt,
                      uint32_t k_bytes, uint8_t *__restrict C, uint32_t c_mt_stride) {
    uint8_t *prev_c = NULL;
    for (uint32_t t = 0U; t < nt; ++t) {
        const uint8_t *w = E + (size_t)t * k_bytes;
        for (uint32_t mt = 0U; mt < Mt; ++mt) {
            if (prev_c) {
                hmx_store_hf(prev_c);
                __asm__ volatile("mxswapacc.hf" ::: "memory");
            }
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_k(A + (size_t)mt * a_mt_stride, w, k_bytes);
            prev_c = C + (size_t)mt * c_mt_stride + (size_t)t * HEX2_HMX_TILE_BYTES;
        }
    }
    if (prev_c) hmx_store_hf(prev_c);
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

/* Double-buffered chunk-pipelined FP32 prefill matmul: HMX writes chunk q - 1 into pf_c[(q-1)&1]
 * while HVX runs fused PF_DEQ(chunk q) -> pf_e[q&1] + PF_OUT(chunk q-2) from pf_c[(q-2)&1] -> dst_f32
 * in ONE single worker pool dispatch (zero extra barriers, full HMX || HVX overlap). */
static void pf_matmul_f32(hex2_stream_t *s, uint32_t pc, const hex2_vm_inst_t *ins,
                          const uint8_t *__restrict A, uint32_t Mt, uint32_t a_mt_stride,
                          float *__restrict dst_f32, const float *__restrict bias_base,
                          const float *__restrict row_scale, hex2_mm_prof_t *prof, uint64_t *t_pf_out) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint32_t k_bytes = (ins->k / 32U) * HEX2_HMX_TILE_BYTES;
    const uint32_t q0 = s->inst_chunk0[pc], q1 = s->inst_chunk0[pc + 1U];
    const uint32_t accum = (ins->flags & HEX2_MM_ADD_TO_DST) ? 1U : 0U;
    for (uint32_t q = q0; q <= q1; ++q) {
        const int do_deq = (q < q1);
        const int do_out = (q >= q0 + 2U);
        if (do_deq) {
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
        }
        if (do_out) {
            const hex2_chunk_t *co = &s->chunks[q - 2U];
            pool->M = s->M;
            pool->N = co->ntiles * 32U;
            pool->c_in = ctx->pf_c[(q - 2U) & 1U];
            pool->dst = dst_f32 + (size_t)co->tile0 * 32U;
            pool->dst_stride = ins->n;
            pool->accumulate = accum;
            pool->bias = bias_base ? (bias_base + (size_t)co->tile0 * 32U) : NULL;
            pool->row_scale = (float *)row_scale;
        }
        if (do_deq && do_out) hex2_hvx_pool_kick(pool, HEX2_JOB_PF_DEQ_OUT);
        else if (do_deq)      hex2_hvx_pool_kick(pool, HEX2_JOB_PF_DEQ);
        else if (do_out)      hex2_hvx_pool_kick(pool, HEX2_JOB_PF_OUT);
        if (q > q0) {
            const hex2_chunk_t *cp = &s->chunks[q - 1U];
            const uint64_t th = HAP_perf_get_qtimer_count();
            hmx_chunk(s, A, Mt, a_mt_stride, ctx->pf_e[(q - 1U) & 1U], cp->ntiles, k_bytes,
                      ctx->pf_c[(q - 1U) & 1U], cp->ntiles * HEX2_HMX_TILE_BYTES);
            prof->hmx += HAP_perf_get_qtimer_count() - th;
        }
        if (do_deq || do_out) {
            const uint64_t tw = HAP_perf_get_qtimer_count();
            pool_wait(s);
            if (do_deq) {
                s->consumed = q + 1U;
                stream_pump(s);
                prof->hvx += HAP_perf_get_qtimer_count() - tw;
            } else {
                *t_pf_out += HAP_perf_get_qtimer_count() - tw;
            }
        }
    }
    if (q1 > q0) {
        const hex2_chunk_t *co = &s->chunks[q1 - 1U];
        const uint64_t to = HAP_perf_get_qtimer_count();
        pool->M = s->M;
        pool->N = co->ntiles * 32U;
        pool->c_in = ctx->pf_c[(q1 - 1U) & 1U];
        pool->dst = dst_f32 + (size_t)co->tile0 * 32U;
        pool->dst_stride = ins->n;
        pool->accumulate = accum;
        pool->bias = bias_base ? (bias_base + (size_t)co->tile0 * 32U) : NULL;
        pool->row_scale = (float *)row_scale;
        pool_run(s, HEX2_JOB_PF_OUT);
        *t_pf_out += HAP_perf_get_qtimer_count() - to;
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
    s->kv_rows = prefill ? (ctx->pf.kv_staged ? hdr->max_seq : 32U * ctx->pf.kv_tiles) : ctx->kv_rows;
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
static void fill_rope(const hex2_ctx_t *ctx, const hex2_header_t *hdr, uint32_t pos0, uint32_t M,
                      const uint32_t *seq_pos, uint32_t freq_off, float *__restrict cos_table,
                      float *__restrict sin_table) {
    if (hdr->rope_dim == 0U) return;
    const uint32_t hd = hdr->head_dim, half = hdr->rope_dim / 2U;
    const float *inv_freq = (const float *)(ctx->sram_base + freq_off);
    for (uint32_t r = 0U; r < M; ++r) {
        const float pos = seq_pos ? (float)seq_pos[r] : (float)(pos0 + r);
        float *C = cos_table + r * hd, *S = sin_table + r * hd;
        for (uint32_t i = hdr->rope_dim; i < hd; ++i) { C[i] = 1.0f; S[i] = 0.0f; }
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
        __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)cos_table + l) : "memory");
        __asm__ volatile("dccleana(%0)" :: "r"((uint8_t *)sin_table + l) : "memory");
    }
}

static void rope_tables(hex2_ctx_t *ctx, const hex2_header_t *hdr, uint32_t pos0, uint32_t M,
                        const uint32_t *seq_pos) {
    fill_rope(ctx, hdr, pos0, M, seq_pos, hdr->sram_rope_freq_off, ctx->rope_c, ctx->rope_s);
    if (ctx->rope_c_swa)
        fill_rope(ctx, hdr, pos0, M, seq_pos, ctx->ext->sram_rope_freq_swa_off, ctx->rope_c_swa, ctx->rope_s_swa);
}

static float norm_eps(const hex2_ctx_t *ctx, const hex2_header_t *hdr, uint32_t flags) {
    return (flags & HEX2_NORM_POST_EPS) && ctx->ext && ctx->ext->post_norm_eps > 0.0f
        ? ctx->ext->post_norm_eps : hdr->rms_eps;
}

static void set_attn_params(hex2_ctx_t *ctx, const hex2_header_t *hdr, const hex2_vm_inst_t *ins, hex2_stream_t *s,
                            float *const *slot) {
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    const uint8_t *sram = ctx->sram_base;
    pool->M = s->M;
    pool->n_heads = hdr->n_heads;
    if (ctx->d_conv) s->kv_dim = ins->k;
    pool->n_kv = ctx->d_conv ? ins->k / hdr->head_dim : hdr->n_kv_heads;
    pool->hd = hdr->head_dim;
    const uint32_t scale_dim = (ins->flags & HEX2_ATT_SCALE_EMBD) ? hdr->dim / hdr->n_heads : hdr->head_dim;
    pool->q_scale = 1.0f / sqrtf((float)scale_dim);
    pool->neox = (ins->flags & HEX2_ATT_NEOX) ? 1U : 0U;
    pool->qk_norm = (ins->flags & HEX2_ATT_QK_NORM) ? 1U : 0U;
    pool->rope_dim = hdr->rope_dim;
    pool->no_rope = !hdr->rope_dim || (ins->flags & HEX2_ATT_NO_ROPE);
    pool->non_causal = 0U;
    pool->q_gamma = (const float *)(sram + ins->aux0);
    pool->k_gamma = (const float *)(sram + ins->aux1);
    pool->eps = hdr->rms_eps;
    pool->group = pool->n_kv == hdr->n_kv_heads ? ctx->attn_group : 1U;
    pool->kv_fmt = ctx->kv_fmt;
    pool->pos0 = s->pos0;
    pool->multi_seq = (s->multi_seq && !s->seq_single_base) ? 1U : 0U;
    pool->multi_seq_staged = (pool->multi_seq && s->staged) ? 1U : 0U;
    pool->seq_base = pool->multi_seq ? s->seq_base : NULL;
    pool->seq_pos = pool->multi_seq ? s->seq_pos : NULL;
    pool->sliding_window = (ins->flags & HEX2_ATT_SWA) ? ctx->ext->sliding_window : 0U;
    pool->attn_logit_softcap = ctx->ext ? ctx->ext->attn_logit_softcap : 0.0f;
    const int local = pool->sliding_window && ctx->rope_c_swa;
    pool->rope_c = local ? ctx->rope_c_swa : ctx->rope_c;
    pool->rope_s = local ? ctx->rope_s_swa : ctx->rope_s;
    pool->q_buf = slot[HEX2_SLOT_Q];
    pool->k_buf = slot[HEX2_SLOT_K];
    pool->v_buf = slot[HEX2_SLOT_V];
    pool->attn_out = slot[HEX2_SLOT_OUT];
    pool->att_state = s->prefill ? (float *)ctx->pf_e[0] : ctx->decode_state;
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
        if (b + kv_first(s->seq_pos[r], s->ctx->hvx_pool.sliding_window) < tend && e > t) return 1;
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
        uint32_t tile = s->kv_rows;
        if (s->prefill && ctx->pf.kv_tiles < ctx->pf.att_tiles) {
            /* Join half windows only if the split would cut a 128-row HVX reduction. */
            for (uint32_t r = 0U; r < s->M; ++r) {
                const uint32_t first = s->seq_base[r] + kv_first(s->seq_pos[r], p->sliding_window);
                const uint32_t mid = (first & ~(2U * tile - 1U)) + tile;
                if (first % HEX2_KV_TILE_POS && first < mid && s->seq_base[r] + s->seq_pos[r] >= mid) {
                    tile *= 2U;
                    break;
                }
            }
        }
        if (s->prefill && (ctx->pf.kv_slots < 2U || tile != s->kv_rows)) {
            p->kv = hex2_kv_view_fmt(s->kv_stage, tile, s->kv_dim, s->kv_fmt);
            for (uint32_t t = 0U; t < p->kv_len; t += tile) {
                if (!multi_seq_tile_active(s, t, tile)) continue;
                const uint32_t rows = (t + tile < p->kv_len) ? tile : (p->kv_len - t);
                stream_wait(s, kv_copy(s, p->kv, 0U, layer, t, rows));
                p->tile_start = t;
                p->tile_rows = rows;
                pool_run(s, HEX2_JOB_ATTN_TILE);
            }
        } else {
            /* Double-buffer active tiles for decode and two-window prefill. */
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
        /* Slot 0 holds prior rows starting at first. Slot 1 holds the new rows until
         * their ordered DMA writeback completes. A multi-token step may straddle tile 0. */
        const uint32_t kv_base0 = (s->multi_seq && s->seq_single_base) ? s->seq_base[0] : 0U;
        pool_run(s, HEX2_JOB_ATTN_PREP);
        kv_append(s, layer);
        const uint32_t tile = s->kv_rows;
        uint32_t seq = s->wb_seq;
        const uint32_t first = kv_first(s->pos0, p->sliding_window);
        const uint32_t prior = s->pos0 - first;
        if (prior < tile) {
            const uint32_t room = tile - prior;
            stream_wait(s, s->wb_seq);
            s->wb_pending = 0;
            seq = kv_copy(s, kv_window(s, 0), prior, layer, kv_base0 + s->pos0, room < s->M ? room : s->M);
        }
        for (uint32_t t = first, slot_id = 0; t < p->kv_len; t += tile, slot_id ^= 1U) {
            stream_wait(s, seq);
            if (t == first) s->wb_pending = 0;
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
    p->q_scale = 1.0f / sqrtf((float)hdr->head_dim);
    p->neox = 0U;
    p->qk_norm = (ins->flags & HEX2_ATT_QK_NORM) ? 1U : 0U;
    p->q_gamma = p->qk_norm ? (const float *)(ctx->sram_base + ins->aux0) : NULL;
    p->eps = hdr->rms_eps;
    p->no_rope = 1U;
    p->non_causal = 1U;
    p->sliding_window = 0U;
    p->attn_logit_softcap = 0.0f;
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
    uint8_t *prev_c = NULL;
    for (uint32_t j = 0U; j < lt; ++j) {
        const uint8_t *kt = KT + (size_t)j * hd_bytes;
        for (uint32_t mt = 0U; mt < mqt; ++mt) {
            if (prev_c) {
                hmx_store_hf(prev_c);
                __asm__ volatile("mxswapacc.hf" ::: "memory");
            }
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_hf(Q + (size_t)mt * hd_bytes, kt, hd_bytes - 1U);
            prev_c = S + ((size_t)mt * lt + j) * HEX2_HMX_TILE_BYTES;
        }
    }
    if (prev_c) hmx_store_hf(prev_c);
    __asm__ volatile("syncht" ::: "memory");
}

/* O = P V for one KV head (heads h0 .. h0 + rep - 1): P [mqt][lt], V weight tiles [hd/32][lt]; output tile of
 * query tile mt = (g, row tile rt) goes to the o-proj activation tiles A [rt][q_dim/32] at k-tile (h0+g)*hd/32 + nt */
static void hmx_attn_out(const uint8_t *__restrict P, uint32_t mqt, uint32_t lt, const uint8_t *__restrict VT, uint32_t hdt,
                         uint8_t *__restrict A, uint32_t rtiles, uint32_t h0, uint32_t qdt) {
    const uint32_t k_bytes = lt * HEX2_HMX_TILE_BYTES;
    uint8_t *prev_c = NULL;
    for (uint32_t nt = 0U; nt < hdt; ++nt) {
        const uint8_t *w = VT + (size_t)nt * k_bytes;
        for (uint32_t mt = 0U; mt < mqt; ++mt) {
            const uint32_t g = mt / rtiles, rt = mt - g * rtiles;
            if (prev_c) {
                hmx_store_hf(prev_c);
                __asm__ volatile("mxswapacc.hf" ::: "memory");
            }
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_k(P + (size_t)mt * k_bytes, w, k_bytes);
            prev_c = A + ((size_t)rt * qdt + (h0 + g) * hdt + nt) * HEX2_HMX_TILE_BYTES;
        }
    }
    if (prev_c) hmx_store_hf(prev_c);
    __asm__ volatile("syncht" ::: "memory");
}

/* Q stays packed across blocks. The up buffer doubles as a DMA window.
 * PV uses pf_a unless the attention gate still needs the pre-norm tiles. */
static void run_attention_pf(hex2_stream_t *s, const hex2_header_t *hdr, const hex2_vm_inst_t *ins, uint64_t *t_hmx) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *p = &ctx->hvx_pool;
    const hex2_kv_t layer = ctx->kv[ins->layer];
    set_attn_params(ctx, hdr, ins, s, ctx->pf_slot);
    const uint32_t nv = p->hd / 32U, rep = p->n_heads / p->n_kv, rt = (s->M + 31U) / 32U, mqt = rep * rt;
    /* Rebase only the read view. KV append and RoPE keep absolute positions. */
    const uint32_t skip = kv_first(p->pos0, p->sliding_window);
    p->pos0 -= skip;
    p->kv_len -= skip;
    const uint32_t lt = (p->kv_len + 31U) / 32U, block = lt < ctx->pf.att_tiles ? lt : ctx->pf.att_tiles;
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
    /* The gate still needs the pre-norm tiles in pf_a. Use pf_att_c (dead Q or dedicated scratch)
     * for PV, then expand to SLOT_OUT before the gate projection. */
    const int gated = ctx->pf.off_out != ctx->pf.off_q;
    p->a_out = gated ? ctx->pf_att_c : ctx->pf_a;
    const uint32_t kv_base0 = (s->multi_seq && s->seq_single_base) ? s->seq_base[0] : 0U;
    const int ping_pong = !s->staged && ctx->pf.kv_slots == 2U && lt > block;
    uint32_t seq = 0U, kv_slot = 0U;
    pool_run(s, HEX2_JOB_PF_ATT_PREP);
    kv_append(s, layer);
    if (!s->staged) {
        /* Wait for ordered writeback before reusing p->kv as the block DMA destination. */
        stream_wait(s, s->wb_seq);
        s->wb_pending = 0;
        if (lt <= block) {
            /* One read serves every head batch. Join two half windows if needed. */
            if (p->kv_len > s->kv_rows)
                p->kv = hex2_kv_view_fmt(s->kv_stage, p->kv_len, s->kv_dim, s->kv_fmt);
            stream_wait(s, kv_copy(s, p->kv, 0U, layer, kv_base0 + skip, p->kv_len));
        } else if (ping_pong) {
            const uint32_t first_blk = block * 32U < p->kv_len ? block * 32U : p->kv_len;
            seq = kv_copy(s, kv_window(s, 0U), 0U, layer, kv_base0 + skip,
                          first_blk < s->kv_rows ? first_blk : s->kv_rows);
        }
    }
    for (uint32_t kh = 0; kh < p->n_kv; kh += nb) {
        p->att_kh0 = kh;
        p->att_nb = p->n_kv - kh < nb ? p->n_kv - kh : nb;
        for (uint32_t jt = 0; jt < lt; jt += block) {
            const uint32_t n = lt - jt < block ? lt - jt : block;
            const uint32_t kb = n * hd_bytes, sb = mqt * n * HEX2_HMX_TILE_BYTES;
            const uint32_t rows = jt + n < lt ? n * 32U : p->kv_len - jt * 32U;
            p->att_lt = n;
            p->append = s->staged ? skip + jt * 32U : 0U;
            /* Pack one or two windows into the original attention block before softmax. */
            const uint32_t window = ping_pong ? s->kv_rows : rows;
            for (uint32_t off = 0U; off < rows; off += window) {
                const uint32_t cur = rows - off < window ? rows - off : window;
                if (ping_pong) {
                    stream_wait(s, seq);
                    uint32_t next = jt * 32U + off + cur, next_kh = kh;
                    if (next >= p->kv_len) { next = 0U; next_kh += nb; }
                    if (next_kh < p->n_kv) {
                        const uint32_t left = p->kv_len - next;
                        const uint32_t blk_rem = block * 32U - (next % (block * 32U));
                        uint32_t take = left < window ? left : window;
                        if (take > blk_rem) take = blk_rem;
                        seq = kv_copy(s, kv_window(s, kv_slot ^ 1U), 0U, layer, kv_base0 + skip + next, take);
                    }
                    p->kv = kv_window(s, kv_slot);
                    kv_slot ^= 1U;
                } else if (!s->staged && lt > block) {
                    stream_wait(s, kv_copy(s, p->kv, 0U, layer, kv_base0 + skip + jt * 32U, rows));
                }
                p->tile_start = off;
                p->tile_rows = cur;
                pool_run(s, HEX2_JOB_PF_ATT_KV);
            }
            p->tile_start = jt * 32U;
            p->tile_rows = rows;
            uint64_t th = HAP_perf_get_qtimer_count();
            for (uint32_t b = 0; b < p->att_nb; ++b)
                hmx_attn_scores(p->att_qt + (kh + b) * mqt * hd_bytes, mqt, p->att_kt + b * kb,
                                n, hd_bytes, p->att_s + b * sb);
            *t_hmx += HAP_perf_get_qtimer_count() - th;
            pool_run(s, HEX2_JOB_PF_ATT_SOFTMAX);
            th = HAP_perf_get_qtimer_count();
            for (uint32_t b = 0; b < p->att_nb; ++b)
                hmx_attn_out(p->att_s + b * sb, mqt, n, p->att_vt + b * kb, nv,
                             p->a_out, rt, (kh + b) * rep, p->n_heads * nv);
            *t_hmx += HAP_perf_get_qtimer_count() - th;
            if (p->att_online) pool_run(s, HEX2_JOB_PF_ATT_ACCUM);
        }
    }
    if (gated) {
        p->N = p->dst_stride = p->n_heads * p->hd;
        p->c_in = ctx->pf_att_c;
        p->dst = ctx->pf_slot[HEX2_SLOT_OUT];
        p->accumulate = 0U;
        p->bias = p->row_scale = NULL;
        pool_run(s, HEX2_JOB_PF_OUT);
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

/* The slab is DMA-only. Even a checkpoint copy must bounce through VTCM
 * because the DMA queue bypasses the DSP caches. */
static inline uint8_t *conv_layer(hex2_ctx_t *ctx, uint32_t slot, uint32_t layer) {
    return ctx->conv_slab + (slot * ctx->n_conv_layers + layer) * ctx->conv_layer_bytes;
}

static void conv_copy(hex2_ctx_t *ctx, uint32_t dst, uint32_t src, int zero) {
    const uint32_t bytes = ctx->conv_layer_bytes;
    const uint32_t step = ctx->conv_stage_bytes;
    if (zero) memset(ctx->conv_stage, 0, bytes < step ? bytes : step);
    for (uint32_t i = 0; i < ctx->n_conv_layers; ++i) {
        for (uint32_t off = 0; off < bytes; off += step) {
            const uint32_t chunk = (bytes - off < step) ? (bytes - off) : step;
            if (!zero)
                hex2_dmaq_wait(&ctx->dmaq, hex2_dmaq_push(&ctx->dmaq, ctx->conv_stage, conv_layer(ctx, src, i) + off, chunk));
            hex2_dmaq_wait(&ctx->dmaq, hex2_dmaq_push(&ctx->dmaq, conv_layer(ctx, dst, i) + off, ctx->conv_stage, chunk));
        }
    }
}

static int conv_begin(hex2_stream_t *s) {
    hex2_ctx_t *ctx = s->ctx;
    if (s->multi_seq && !s->seq_single_base) return AEE_EBADPARM;
    dc_inv_range(ctx->work_map, 4096U);
    const hex2_conv_ctrl_t *ctrl = (const hex2_conv_ctrl_t *)((uint8_t *)ctx->work_map + HEX2_WORK_CONV_CTRL_OFF);
    if (ctrl->magic != HEX2_CONV_CTRL_MAGIC) return AEE_SUCCESS; /* stream_init zeroed slot and action */
    const uint32_t a = ctrl->action;
    if (a > HEX2_CONV_ACT_ZERO_SNAP || ctrl->active_slot >= ctx->n_conv_slots ||
        ((a == HEX2_CONV_ACT_SNAP || a == HEX2_CONV_ACT_RESTORE || a == HEX2_CONV_ACT_ZERO_SNAP) &&
         ctrl->aux_slot >= ctx->n_conv_slots)) return AEE_EBADPARM;
    s->conv_slot = ctrl->active_slot;
    s->conv_aux = ctrl->aux_slot;
    s->conv_action = a;
    if (a == HEX2_CONV_ACT_ZERO || a == HEX2_CONV_ACT_ZERO_SNAP || a == HEX2_CONV_ACT_RESTORE)
        conv_copy(ctx, s->conv_slot, s->conv_aux, a != HEX2_CONV_ACT_RESTORE);
    return AEE_SUCCESS;
}

static void conv_finish(hex2_stream_t *s) {
    /* The caller drained the queue, including the last layer write. */
    if (s->conv_action == HEX2_CONV_ACT_SNAP || s->conv_action == HEX2_CONV_ACT_ZERO_SNAP)
        conv_copy(s->ctx, s->conv_aux, s->conv_slot, 0);
}

static void run_shortconv(hex2_stream_t *s, const hex2_vm_inst_t *ins, float *const *slot) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *p = &ctx->hvx_pool;
    uint8_t *layer = conv_layer(ctx, s->conv_slot, ins->layer);
    if (s->conv_pending) stream_wait(s, s->conv_seq);
    stream_wait(s, hex2_dmaq_push(&ctx->dmaq, ctx->conv_stage, layer, ctx->conv_layer_bytes));
    s->bytes += ctx->conv_layer_bytes;
    p->M = s->M;
    p->K = ins->n;
    p->src0 = slot[HEX2_SLOT_Q];
    p->gamma = (const float *)(ctx->sram_base + ins->aux0);
    p->conv_state = (float *)ctx->conv_stage;
    p->d_conv = ctx->d_conv;
    p->skip_state_write = ins->flags & HEX2_SC_NO_WRITE;
    p->dst = s->prefill ? NULL : slot[HEX2_SLOT_XNORM];
    p->a_out = s->prefill ? ctx->pf_a : NULL;
    pool_run(s, HEX2_JOB_SHORTCONV);
    s->conv_pending = !p->skip_state_write;
    if (s->conv_pending) {
        s->conv_seq = hex2_dmaq_push(&ctx->dmaq, layer, ctx->conv_stage, ctx->conv_layer_bytes);
        s->bytes += ctx->conv_layer_bytes;
    }
}

static void dn_hmx_pass1(uint8_t *scratch, uint8_t *qk_cache, uint32_t reuse_qk,
                         const uint8_t *sub_ssm, uint32_t sub, uint32_t head_bytes) {
    const uint32_t hmx_head_bytes = 42U * HEX2_HMX_TILE_BYTES;
    const uint32_t qk_head_bytes  = 14U * HEX2_HMX_TILE_BYTES;
    uint8_t *prev_c = NULL;
    for (uint32_t b = 0U; b < sub; ++b) {
        uint8_t *hb = scratch + (size_t)b * hmx_head_bytes;
        uint8_t *qk = qk_cache ? (qk_cache + (size_t)b * qk_head_bytes) : NULL;
        const uint8_t *A_K  = qk ? (qk + 0U * HEX2_HMX_TILE_BYTES) : (hb + 0U  * HEX2_HMX_TILE_BYTES);
        const uint8_t *A_Q  = qk ? (qk + 4U * HEX2_HMX_TILE_BYTES) : (hb + 4U  * HEX2_HMX_TILE_BYTES);
        const uint8_t *W_S  = sub_ssm + (size_t)b * head_bytes;
        const uint8_t *W_KT = qk ? (qk + 8U * HEX2_HMX_TILE_BYTES) : (hb + 24U * HEX2_HMX_TILE_BYTES);
        uint8_t *C_KS = hb + 32U * HEX2_HMX_TILE_BYTES;
        uint8_t *C_QS = hb + 36U * HEX2_HMX_TILE_BYTES;
        uint8_t *C_KK = qk ? (qk + 12U * HEX2_HMX_TILE_BYTES) : (hb + 40U * HEX2_HMX_TILE_BYTES);
        uint8_t *C_QK = qk ? (qk + 13U * HEX2_HMX_TILE_BYTES) : (hb + 41U * HEX2_HMX_TILE_BYTES);
        for (uint32_t nt = 0U; nt < 4U; ++nt) {
            const uint8_t *ws_n = W_S + (size_t)nt * 4U * HEX2_HMX_TILE_BYTES;
            if (prev_c) { hmx_store_hf(prev_c); __asm__ volatile("mxswapacc.hf" ::: "memory"); }
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_hf(A_K, ws_n, 4U * HEX2_HMX_TILE_BYTES - 1U);
            prev_c = C_KS + (size_t)nt * HEX2_HMX_TILE_BYTES;
            hmx_store_hf(prev_c);
            __asm__ volatile("mxswapacc.hf" ::: "memory");
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_hf(A_Q, ws_n, 4U * HEX2_HMX_TILE_BYTES - 1U);
            prev_c = C_QS + (size_t)nt * HEX2_HMX_TILE_BYTES;
        }
        if (!reuse_qk) {
            if (prev_c) { hmx_store_hf(prev_c); __asm__ volatile("mxswapacc.hf" ::: "memory"); }
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_hf(A_K, W_KT, 4U * HEX2_HMX_TILE_BYTES - 1U);
            prev_c = C_KK;
            hmx_store_hf(prev_c);
            __asm__ volatile("mxswapacc.hf" ::: "memory");
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_hf(A_Q, W_KT, 4U * HEX2_HMX_TILE_BYTES - 1U);
            prev_c = C_QK;
        }
    }
    if (prev_c) hmx_store_hf(prev_c);
    __asm__ volatile("syncht" ::: "memory");
}

static void dn_hmx_pass2(uint8_t *scratch, uint32_t sub, uint32_t do_ds) {
    const uint32_t hmx_head_bytes = 42U * HEX2_HMX_TILE_BYTES;
    /* Pass 2a: C_WD = A_T @ W_BRHS (pipelined across all heads in batch) */
    uint8_t *prev_c = NULL;
    for (uint32_t b = 0U; b < sub; ++b) {
        uint8_t *hb = scratch + (size_t)b * hmx_head_bytes;
        uint8_t *C_WD         = hb + 0U  * HEX2_HMX_TILE_BYTES;
        const uint8_t *W_BRHS = hb + 32U * HEX2_HMX_TILE_BYTES;
        const uint8_t *A_T    = hb + 40U * HEX2_HMX_TILE_BYTES;
        for (uint32_t nt = 0U; nt < 4U; ++nt) {
            if (prev_c) { hmx_store_hf(prev_c); __asm__ volatile("mxswapacc.hf" ::: "memory"); }
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_hf(A_T, W_BRHS + (size_t)nt * HEX2_HMX_TILE_BYTES, HEX2_HMX_TILE_BYTES - 1U);
            prev_c = C_WD + (size_t)nt * HEX2_HMX_TILE_BYTES;
        }
    }
    if (prev_c) hmx_store_hf(prev_c);
    __asm__ volatile("syncht" ::: "memory");
    /* Pass 2b: C_OI = A_P @ C_WD, C_DS = A_KD_T @ C_WD (pipelined across all heads in batch) */
    prev_c = NULL;
    for (uint32_t b = 0U; b < sub; ++b) {
        uint8_t *hb = scratch + (size_t)b * hmx_head_bytes;
        const uint8_t *C_WD   = hb + 0U  * HEX2_HMX_TILE_BYTES;
        uint8_t *C_OI         = hb + 4U  * HEX2_HMX_TILE_BYTES;
        uint8_t *C_DS         = hb + 8U  * HEX2_HMX_TILE_BYTES;
        const uint8_t *A_KD_T = hb + 28U * HEX2_HMX_TILE_BYTES;
        const uint8_t *A_P    = hb + 41U * HEX2_HMX_TILE_BYTES;
        for (uint32_t nt = 0U; nt < 4U; ++nt) {
            const uint8_t *wd_n = C_WD + (size_t)nt * HEX2_HMX_TILE_BYTES;
            if (prev_c) { hmx_store_hf(prev_c); __asm__ volatile("mxswapacc.hf" ::: "memory"); }
            __asm__ volatile("mxclracc.hf" ::: "memory");
            hmx_dot_hf(A_P, wd_n, HEX2_HMX_TILE_BYTES - 1U);
            prev_c = C_OI + (size_t)nt * HEX2_HMX_TILE_BYTES;
            if (do_ds) {
                for (uint32_t mt = 0U; mt < 4U; ++mt) {
                    hmx_store_hf(prev_c);
                    __asm__ volatile("mxswapacc.hf" ::: "memory");
                    __asm__ volatile("mxclracc.hf" ::: "memory");
                    hmx_dot_hf(A_KD_T + (size_t)mt * HEX2_HMX_TILE_BYTES, wd_n, HEX2_HMX_TILE_BYTES - 1U);
                    prev_c = C_DS + ((size_t)mt * 4U + nt) * HEX2_HMX_TILE_BYTES;
                }
            }
        }
    }
    if (prev_c) hmx_store_hf(prev_c);
    __asm__ volatile("syncht" ::: "memory");
}

static void run_deltanet(hex2_stream_t *s, const hex2_header_t *hdr, const hex2_vm_inst_t *ins, float *const *slot, uint32_t quant_ablk) {
    hex2_ctx_t *ctx = s->ctx;
    hex2_hvx_pool_t *p = &ctx->hvx_pool;
    uint8_t *layer = conv_layer(ctx, s->conv_slot, ins->layer);
    const uint32_t no_write = (ins->flags & HEX2_SC_NO_WRITE) ? 1U : 0U;
    const uint32_t use_fp16_s = (ctx->dn_dh == 128U) ? 1U : 0U;
    const uint32_t head_bytes = use_fp16_s ? 32768U : (ctx->dn_dh * ctx->dn_dh * 4U);
    const uint32_t wave_stride = ctx->dn_stage_heads * head_bytes;
    const uint32_t nbufs = ctx->dn_stage_bufs ? ctx->dn_stage_bufs : 1U;
    const uint32_t scale_bytes = use_fp16_s ? ((ctx->dn_hv * 4U + 127U) & ~127U) : 0U;
    uint8_t *ssm_buf[2] = {
        ctx->conv_stage + ctx->conv_hist_bytes,
        ctx->conv_stage + ctx->conv_hist_bytes + (nbufs > 1U ? wave_stride : 0U),
    };
    uint8_t *scale_buf = ctx->conv_stage + ctx->conv_hist_bytes + nbufs * wave_stride;
    uint8_t *ddr_scales = layer + ctx->conv_hist_bytes + ctx->dn_hv * head_bytes;

    /* Phase 1: stream_pump already prefetched conv_hist, s_scales, and wave-0 S_T ahead of future matmuls! */
    while (s->dn_issued <= s->dn_done) {
        stream_pump(s);
        if (s->dn_issued <= s->dn_done && s->conv_pending) {
            stream_wait(s, s->conv_seq);
            s->conv_pending = 0U;
        }
    }
    const uint32_t hist_seq = s->dn_hist_seq;
    const uint32_t scale_rd_seq = s->dn_scale_seq;
    uint32_t rd_seq[2] = { s->dn_w0_seq, 0U };
    uint32_t wb_seq[2] = { 0U, 0U };
    uint32_t wb_pend[2] = { 0U, 0U };
    if (ctx->sram_stream) {
        hex2_l2fetch_1d(ctx->sram_base + ins->aux0, (ctx->d_conv + 1U) * ctx->dn_conv_dim * 4U);
        hex2_l2fetch_1d(ctx->sram_base + ins->aux1, HEX2_DELTANET_PARAMS_FLOATS(ctx->dn_hv, ctx->dn_dh) * 4U);
    }

    stream_wait(s, hist_seq);
    p->M = s->M;
    p->K = ctx->dn_conv_dim;
    p->dst = slot[HEX2_SLOT_Q];
    p->gamma = (const float *)(ctx->sram_base + ins->aux0);
    p->conv_state = (float *)ctx->conv_stage;
    p->d_conv = ctx->d_conv;
    p->skip_state_write = no_write;
    p->dn_hv = ctx->dn_hv;
    p->dn_hk = ctx->dn_hk;
    p->dn_dh = ctx->dn_dh;
    p->eps = hdr->rms_eps;
    pool_run(s, HEX2_JOB_DELTANET_CONV);
    if (!no_write) {
        (void)hex2_dmaq_push(&ctx->dmaq, layer, ctx->conv_stage, ctx->conv_hist_bytes);
        s->bytes += ctx->conv_hist_bytes;
    }
    if (scale_bytes) stream_wait(s, scale_rd_seq);
    p->dn_s_scales = scale_bytes ? (float *)scale_buf : NULL;

    /* Phase 2: double-buffered ping-pong DMA || HVX over S_T waves.
     * Prefill with M >= 4 and dh == 128 runs chunkwise WY-form on HMX with ping-pong pf_e[0..1]
     * HVX || HMX overlap + 4x shared Q/K/KT/KK/QK cache when hk == 4! */
    const uint32_t hmx_head_bytes = 42U * HEX2_HMX_TILE_BYTES;
    const uint32_t qk_cache_bytes = 4U * 14U * HEX2_HMX_TILE_BYTES;
    const uint32_t hmx_batch = (ctx->dn_stage_heads < 4U) ? ctx->dn_stage_heads : 4U;
    const uint32_t use_hmx = (s->prefill && s->M >= 4U && ctx->dn_dh == 128U && ctx->hmx_locked &&
                              ctx->pf.e_bytes >= hmx_batch * hmx_head_bytes && ctx->dn_ddr_scratch) ? 1U : 0U;
    const uint32_t chunk_need = ctx->dn_stage_heads * 3U * 32U * ctx->dn_dh * 4U;
    const uint32_t use_chunk = (!use_hmx && !use_fp16_s && s->prefill && s->M >= 4U && ctx->pf.e_bytes >= chunk_need && ctx->dn_ddr_scratch) ? 1U : 0U;
    const uint32_t job_kind = use_chunk ? HEX2_JOB_DELTANET_CHUNK : HEX2_JOB_DELTANET_STEP;
    if (use_hmx) hmx_ensure_bias(ctx, ctx->pf_bias, HEX2_HMX_BIAS_FP16, 0U);
    p->src0 = slot[HEX2_SLOT_Q];
    p->src1 = slot[HEX2_SLOT_K];
    p->dn_ba = slot[HEX2_SLOT_V];
    p->beta = (const float *)(ctx->sram_base + ins->aux1);
    p->dst = s->prefill ? NULL : slot[HEX2_SLOT_XNORM];
    p->a_out = s->prefill ? ctx->pf_a : NULL;
    p->dn_quant_ablk = (!s->prefill && quant_ablk == 32U) ? 32U : 0U;
    p->dn_chunk_scratch = (use_hmx || use_chunk) ? ctx->pf_e[0] : NULL;
    p->dn_qk_cache = NULL;
    p->dn_slot = 0U;
    p->dn_qk_reuse = 0U;
    p->dn_ddr_scratch = ctx->dn_ddr_scratch;

    uint32_t last_wb_seq = 0U, last_wb_pend = 0U;
    const uint32_t n_waves = (ctx->dn_hv + ctx->dn_stage_heads - 1U) / ctx->dn_stage_heads;
    for (uint32_t w = 0U; w < n_waves; ++w) {
        const uint32_t buf = (nbufs > 1U) ? (w & 1U) : 0U;
        const uint32_t h0 = w * ctx->dn_stage_heads;
        const uint32_t wh = (ctx->dn_hv - h0 < ctx->dn_stage_heads) ? (ctx->dn_hv - h0) : ctx->dn_stage_heads;
        const uint32_t wbytes = wh * head_bytes;
        uint8_t *ddr_s = layer + ctx->conv_hist_bytes + h0 * head_bytes;

        /* Ensure this wave's DMA read has landed */
        if (w > 0U && nbufs == 1U) {
            if (wb_pend[0]) { stream_wait(s, wb_seq[0]); wb_pend[0] = 0U; }
            rd_seq[0] = hex2_dmaq_push(&ctx->dmaq, ssm_buf[0], ddr_s, wbytes);
            s->bytes += wbytes;
        }
        stream_wait(s, rd_seq[buf]);

        /* Prefetch wave w+1 into the alternate buffer while HVX/HMX computes wave w! */
        if (nbufs > 1U && w + 1U < n_waves) {
            const uint32_t nbuf = buf ^ 1U;
            const uint32_t nh0 = (w + 1U) * ctx->dn_stage_heads;
            const uint32_t nwh = (ctx->dn_hv - nh0 < ctx->dn_stage_heads) ? (ctx->dn_hv - nh0) : ctx->dn_stage_heads;
            const uint32_t nwbytes = nwh * head_bytes;
            if (wb_pend[nbuf]) { stream_wait(s, wb_seq[nbuf]); wb_pend[nbuf] = 0U; }
            rd_seq[nbuf] = hex2_dmaq_push(&ctx->dmaq, ssm_buf[nbuf], layer + ctx->conv_hist_bytes + nh0 * head_bytes, nwbytes);
            s->bytes += nwbytes;
            /* Once the final wave's read is queued, release stream_pump so ssm_out prefetches across waves w & w+1!
             * All final writebacks are strictly FIFO-ordered behind s->conv_seq so no wb_seq[other] wait is needed. */
            if (w + 1U == n_waves - 1U) {
                s->dn_done++;
                s->pp++;
                stream_pump(s);
            }
        }

        if (use_hmx) {
            uint8_t *qk_cache = ((h0 % 4U) == 0U && ctx->dn_hk == 4U && wh > 4U &&
                                 ctx->pf.e_bytes >= 4U * hmx_head_bytes + qk_cache_bytes)
                                ? (ctx->pf_e[0] + 4U * hmx_head_bytes) : NULL;
            p->dn_qk_cache = qk_cache;
            for (uint32_t m0 = 0U; m0 < s->M; m0 += 32U) {
                const uint32_t C = (s->M - m0 < 32U) ? (s->M - m0) : 32U;
                const uint32_t do_ds = !(no_write && m0 + C >= s->M);
                p->dn_m0 = m0;
                p->dn_c = C;
                for (uint32_t b0 = 0U; b0 < wh; b0 += 8U) {
                    const uint32_t sub0 = (wh - b0 < 4U) ? (wh - b0) : 4U;
                    const uint32_t sub1 = (b0 + 4U < wh) ? ((wh - (b0 + 4U) < 4U) ? (wh - (b0 + 4U)) : 4U) : 0U;
                    uint8_t *ssm0 = ssm_buf[buf] + (size_t)b0 * head_bytes;
                    uint8_t *ssm1 = ssm0 + 4U * head_bytes;
                    const uint32_t reuse0 = (qk_cache != NULL && b0 > 0U) ? 1U : 0U;
                    const uint32_t reuse1 = (qk_cache != NULL) ? 1U : 0U;

                    if (sub1 == 0U) {
                        p->dn_slot = 0U;
                        p->dn_chunk_scratch = ctx->pf_e[0];
                        p->dn_ssm_stage = (float *)ssm0;
                        p->dn_h0 = h0 + b0;
                        p->dn_wave_heads = sub0;
                        p->dn_qk_reuse = reuse0;
                        pool_run(s, HEX2_JOB_DELTANET_HMX_PREP);
                        dn_hmx_pass1(ctx->pf_e[0], qk_cache, reuse0, ssm0, sub0, head_bytes);
                        pool_run(s, HEX2_JOB_DELTANET_HMX_MID);
                        dn_hmx_pass2(ctx->pf_e[0], sub0, do_ds);
                        pool_run(s, HEX2_JOB_DELTANET_HMX_OUT);
                    } else {
                        /* 2-slot ping-pong across pf_e[0] (g0) and pf_e[1] (g1): 100% of HMX passes overlap HVX! */
                        p->dn_slot = 0U;
                        p->dn_chunk_scratch = ctx->pf_e[0];
                        p->dn_ssm_stage = (float *)ssm0;
                        p->dn_h0 = h0 + b0;
                        p->dn_wave_heads = sub0;
                        p->dn_qk_reuse = reuse0;
                        pool_run(s, HEX2_JOB_DELTANET_HMX_PREP);

                        /* Overlap HVX PREP(g1) || HMX Pass 1(g0) */
                        p->dn_slot = 1U;
                        p->dn_chunk_scratch = ctx->pf_e[1];
                        p->dn_ssm_stage = (float *)ssm1;
                        p->dn_h0 = h0 + b0 + 4U;
                        p->dn_wave_heads = sub1;
                        p->dn_qk_reuse = reuse1;
                        hex2_hvx_pool_kick(p, HEX2_JOB_DELTANET_HMX_PREP);
                        dn_hmx_pass1(ctx->pf_e[0], qk_cache, reuse0, ssm0, sub0, head_bytes);
                        pool_wait(s);

                        /* Overlap HVX MID(g0) || HMX Pass 1(g1) */
                        p->dn_slot = 0U;
                        p->dn_chunk_scratch = ctx->pf_e[0];
                        p->dn_ssm_stage = (float *)ssm0;
                        p->dn_h0 = h0 + b0;
                        p->dn_wave_heads = sub0;
                        hex2_hvx_pool_kick(p, HEX2_JOB_DELTANET_HMX_MID);
                        dn_hmx_pass1(ctx->pf_e[1], qk_cache, reuse1, ssm1, sub1, head_bytes);
                        pool_wait(s);

                        /* Overlap HVX MID(g1) || HMX Pass 2(g0) */
                        p->dn_slot = 1U;
                        p->dn_chunk_scratch = ctx->pf_e[1];
                        p->dn_ssm_stage = (float *)ssm1;
                        p->dn_h0 = h0 + b0 + 4U;
                        p->dn_wave_heads = sub1;
                        hex2_hvx_pool_kick(p, HEX2_JOB_DELTANET_HMX_MID);
                        dn_hmx_pass2(ctx->pf_e[0], sub0, do_ds);
                        pool_wait(s);

                        /* Overlap HVX OUT(g0) || HMX Pass 2(g1) */
                        p->dn_slot = 0U;
                        p->dn_chunk_scratch = ctx->pf_e[0];
                        p->dn_ssm_stage = (float *)ssm0;
                        p->dn_h0 = h0 + b0;
                        p->dn_wave_heads = sub0;
                        hex2_hvx_pool_kick(p, HEX2_JOB_DELTANET_HMX_OUT);
                        dn_hmx_pass2(ctx->pf_e[1], sub1, do_ds);
                        pool_wait(s);

                        /* Finish HVX OUT(g1) */
                        p->dn_slot = 1U;
                        p->dn_chunk_scratch = ctx->pf_e[1];
                        p->dn_ssm_stage = (float *)ssm1;
                        p->dn_h0 = h0 + b0 + 4U;
                        p->dn_wave_heads = sub1;
                        pool_run(s, HEX2_JOB_DELTANET_HMX_OUT);
                    }
                }
            }
            p->dn_qk_cache = NULL;
            p->dn_slot = 0U;
            p->dn_qk_reuse = 0U;
        } else {
            p->dn_ssm_stage = (float *)ssm_buf[buf];
            p->dn_h0 = h0;
            p->dn_wave_heads = wh;
            pool_run(s, job_kind);
        }

        if (!no_write) {
            wb_seq[buf] = hex2_dmaq_push(&ctx->dmaq, ddr_s, ssm_buf[buf], wbytes);
            s->bytes += wbytes;
            wb_pend[buf] = 1U;
            last_wb_seq = wb_seq[buf];
            last_wb_pend = 1U;
        }
    }
    /* Strictly FIFO dmaq: all prior wave writebacks complete before scale_wb/last_wb_seq! */
    if (!no_write && scale_bytes) {
        last_wb_seq = hex2_dmaq_push(&ctx->dmaq, ddr_scales, scale_buf, scale_bytes);
        s->bytes += scale_bytes;
        last_wb_pend = 1U;
    }
    s->conv_pending = last_wb_pend;
    s->conv_seq = last_wb_seq;
    if (n_waves == 1U) {
        s->dn_done++;
        stream_pump(s);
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
    if (ctx->d_conv && conv_begin(&s) != AEE_SUCCESS) return AEE_EBADPARM;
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
    uint32_t out_is_fp32 = 0U;    /* FP32 attention rows are live in SLOT_OUT */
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
            const int final = (ins->flags & (HEX2_NORM_INPLACE | HEX2_NORM_ADD_TO_X)) != 0;
            const int exp = !final && pc + 1U < s.n_inst && s.prog[pc + 1U].op == HEX2_OP_CPU_EXPORT;
            if (final) tap_wait_x(&tap, &s);
            pool->M = M;
            pool->K = dim;
            pool->src0 = slot[HEX2_NORM_SRC(ins->flags)];
            pool->gamma = (const float *)(sram + ins->aux0);
            pool->eps = norm_eps(ctx, hdr, ins->flags);
            pool->accumulate = (ins->flags & HEX2_NORM_ADD_TO_X) != 0;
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
                        src_fp32 = slot[HEX2_SLOT_OUT];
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
                    if (!a_holds_out) return AEE_EBADSTATE;
                    a_k = hdr->n_heads * hdr->head_dim;
                    if (out_is_fp32) {
                        pool->M = M;
                        pool->K = a_k;
                        pool->src0 = slot[HEX2_SLOT_OUT];
                        pool->a_out = ctx->pf_a;
                        pool_run(&s, HEX2_JOB_PF_PACK);
                        out_is_fp32 = 0U;
                        xn_a = NULL;
                    }
                    A = ctx->pf_a;
                } else {
                    if (!xn_a) return AEE_EBADSTATE;
                    A = xn_a;
                    a_k = xn_k;
                }
                if (ins->aux1 % 32U || ins->aux1 + ins->k > a_k) return AEE_EBADSTATE;
                A += (size_t)(ins->aux1 / 32U) * HEX2_HMX_TILE_BYTES;
                hmx_ensure_bias(ctx, ctx->pf_bias, HEX2_HMX_BIAS_FP16, 0U);
                if (role == HEX2_PF_FP32) {
                    if (d_id == HEX2_SLOT_X) tap_wait_x(&tap, &s);
                    const float *bias_base = (ins->flags & HEX2_MM_BIAS) ? (const float *)(sram + ins->aux0) : NULL;
                    const float *rscale = (s_id != HEX2_SLOT_OUT && xn_a == ctx->pf_g) ? ctx->pf_row_scale : NULL;
                    pf_matmul_f32(&s, pc, ins, A, Mt, (a_k / 32U) * HEX2_HMX_TILE_BYTES,
                                  slot[d_id], bias_base, rscale, &mprof, &tm[7]);
                    if ((d_id == HEX2_SLOT_X && au8_sid == HEX2_SLOT_X) || au8_ptr == ctx->pf_u) au8_valid = 0U;
                    dump_src = slot[d_id];
                    dump_bytes = M * ins->n * 4U;
                } else {
                    uint8_t *C = (role == HEX2_PF_GATE) ? ctx->pf_g : ctx->pf_u;
                    pf_matmul(&s, pc, ins, A, Mt, (a_k / 32U) * HEX2_HMX_TILE_BYTES, C, &mprof);
                    if (au8_ptr == ctx->pf_u && role == HEX2_PF_UP) au8_valid = 0U;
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
        } else if (ins->op == HEX2_OP_SHORTCONV) {
            run_shortconv(&s, ins, slot);
            xn_a = ctx->pf_a;
            xn_k = dim;
            a_holds_out = au8_valid = 0U;
            dump_src = NULL;
            if (__builtin_expect(prof_on, 0))
                op_prof_add_op(op_prof, op_prof_vm_slot(ins->op), HAP_perf_get_qtimer_count() - ts);
        } else if (ins->op == HEX2_OP_DELTANET) {
            run_deltanet(&s, hdr, ins, slot, 0U);
            xn_a = ctx->pf_a;
            xn_k = ins->n;
            a_holds_out = au8_valid = 0U;
            dump_src = NULL;
            if (__builtin_expect(prof_on, 0))
                op_prof_add_op(op_prof, op_prof_vm_slot(ins->op), HAP_perf_get_qtimer_count() - ts);
        } else if (ins->op == HEX2_OP_ATTENTION) {
            const uint32_t q_dim = hdr->n_heads * hdr->head_dim;
            if (s.multi_seq && !s.seq_single_base) {
                /* Keep online state and output disjoint from Q until the last KV tile. */
                const uint32_t state = align4k(M * hdr->n_heads * 2U * sizeof(float));
                if (state + M * q_dim * 4U > 2U * ctx->pf.e_bytes) return AEE_EBADPARM;
                float *ms_slot[HEX2_N_SLOTS];
                for (uint32_t si = 0U; si < HEX2_N_SLOTS; ++si) ms_slot[si] = slot[si];
                ms_slot[HEX2_SLOT_OUT] = (float *)(ctx->pf_e[0] + state);
                run_attention(&s, hdr, ins, ms_slot);
                if (s.wb_pending) {
                    stream_wait(&s, s.wb_seq);
                    s.wb_pending = 0;
                }
                memcpy(slot[HEX2_SLOT_OUT], ms_slot[HEX2_SLOT_OUT], M * q_dim * 4U);
                out_is_fp32 = 1U;
            } else {
                hmx_ensure_bias(ctx, ctx->pf_bias, HEX2_HMX_BIAS_FP16, 0U);
                run_attention_pf(&s, hdr, ins, &mprof.hmx);
                out_is_fp32 = ctx->pf.off_out != ctx->pf.off_q;
            }
            a_holds_out = 1U;
            au8_valid = 0U;
            if (!out_is_fp32) xn_a = NULL;
            dump_src = out_is_fp32 ? (const void *)slot[HEX2_SLOT_OUT] : ctx->pf_a;
            dump_bytes = out_is_fp32 ? M * q_dim * 4U : Mt * (q_dim / 32U) * HEX2_HMX_TILE_BYTES;
            const uint64_t dt = HAP_perf_get_qtimer_count() - ts;
            tm[3] += dt;
            if (__builtin_expect(prof_on, 0)) op_prof_add_op(op_prof, HEX2_OP_ATTENTION, dt);
        } else if (ins->op == HEX2_OP_SWIGLU) {
            pool->M = M;
            pool->N = ins->n;
            pool->swiglu_mode = HEX2_SWIGLU_MODE(ins->flags);
            if (pool->swiglu_mode == HEX2_SWIGLU_SIGMOID_MUL) {
                if (!a_holds_out || !out_is_fp32) return AEE_EBADSTATE;
                pool->K = ins->k;
                pool->src0 = slot[HEX2_SLOT_Q];
                pool->dst = slot[HEX2_SLOT_OUT];
                pool_run(&s, HEX2_JOB_SWIGLU);
                dump_src = slot[HEX2_SLOT_OUT];
                dump_bytes = M * hdr->n_heads * hdr->head_dim * 4U;
            } else {
                pool->g_io = (uint16_t *)ctx->pf_g;
                pool->u_in = (const uint16_t *)ctx->pf_u;
                pool->row_scale = ctx->pf_row_scale;
                pool_run(&s, HEX2_JOB_PF_SWIGLU);
                xn_a = ctx->pf_g;
                xn_k = ins->n;
                dump_src = ctx->pf_g;
                dump_bytes = Mt * (ins->n / 32U) * HEX2_HMX_TILE_BYTES;
            }
            au8_valid = 0U;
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
            run_cpu_add(&s, ins, slot[HEX2_MM_DST(ins->flags)], &tm[5], &tm[6]);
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
    if (ctx->d_conv && !dump) conv_finish(&s);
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
            pool->accumulate = 0U;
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

static inline uint32_t lookahead_quant_ablk(const hex2_vm_inst_t *prog, uint32_t n_inst,
                                            uint32_t pc, uint32_t expected_k) {
    uint32_t nxt = pc + 1U;
    if (nxt < n_inst && prog[nxt].op == HEX2_OP_CPU_EXPORT &&
        HEX2_MM_SRC(prog[nxt].flags) == HEX2_SLOT_XNORM) ++nxt;
    if (nxt >= n_inst) return 0U;
    const hex2_vm_inst_t *mm = &prog[nxt];
    if (mm->op != HEX2_OP_MATMUL || HEX2_MM_SRC(mm->flags) != HEX2_SLOT_XNORM ||
        mm->k != expected_k || hex2_is_native_hmx_fmt(mm->fmt) || (mm->flags & HEX2_MM_FWHT128)) return 0U;
    return (mm->fmt == HEX2_W4G32_Q4_K || mm->fmt == HEX2_W6G16_Q6_K) ? 256U : 32U;
}

static inline void set_quant_params(hex2_ctx_t *ctx, uint32_t ablk, uint32_t fwht) {
    hex2_hvx_pool_t *pool = &ctx->hvx_pool;
    pool->act_stride = ctx->act_stride;
    pool->ablk = ablk;
    pool->bits_fwht = fwht;
    pool->aq = ctx->aq;
    pool->as = ctx->as;
    pool->asum16 = ctx->asum16;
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
    if (ctx->d_conv && conv_begin(&s) != AEE_SUCCESS) return AEE_EBADPARM;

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
            const uint32_t d_id = (ins->flags & (HEX2_NORM_INPLACE | HEX2_NORM_ADD_TO_X)) ? HEX2_SLOT_X : HEX2_SLOT_XNORM;
            const uint32_t is_ln = (ins->flags & HEX2_NORM_LAYERNORM) != 0U;
            if (d_id == HEX2_SLOT_X) tap_wait_x(&tap, &s);
            pool->M = M;
            pool->K = dim;
            pool->src0 = ctx->slot[HEX2_NORM_SRC(ins->flags)];
            pool->dst = ctx->slot[d_id];
            pool->gamma = (const float *)(sram + ins->aux0);
            pool->beta = (is_ln && ins->aux1) ? (const float *)(sram + ins->aux1) : NULL;
            pool->eps = norm_eps(ctx, hdr, ins->flags);
            pool->accumulate = (ins->flags & HEX2_NORM_ADD_TO_X) != 0;
            const uint32_t ablk = !dump && !is_ln && d_id == HEX2_SLOT_XNORM
                ? lookahead_quant_ablk(s.prog, s.n_inst, pc, dim) : 0U;
            if (ablk && dim % (ablk == 256U ? 256U : 128U) == 0U) {
                set_quant_params(ctx, ablk, 0U);
                pool_run(&s, HEX2_JOB_RMSNORM_QUANT);
                qsrc = HEX2_SLOT_XNORM | (ablk << 8);
                qsrc_k = dim;
            } else {
                pool_run(&s, is_ln ? HEX2_JOB_LAYERNORM : HEX2_JOB_RMSNORM);
                if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
            }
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
                set_quant_params(ctx, ablk, fwht);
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
        } else if (ins->op == HEX2_OP_SHORTCONV) {
            run_shortconv(&s, ins, ctx->slot);
            qsrc = 0xFFFFFFFFU;
            dump_slot = HEX2_SLOT_XNORM;
            dump_width = dim;
            if (__builtin_expect(prof_on, 0))
                op_prof_add_op(op_prof, op_prof_vm_slot(ins->op), HAP_perf_get_qtimer_count() - ts);
        } else if (ins->op == HEX2_OP_DELTANET) {
            const uint32_t ablk = (!dump && ctx->dn_dh == 128U) ? lookahead_quant_ablk(s.prog, s.n_inst, pc, ins->n) : 0U;
            if (ablk == 32U) set_quant_params(ctx, 32U, 0U);
            run_deltanet(&s, hdr, ins, ctx->slot, ablk);
            if (ablk == 32U) {
                qsrc = HEX2_SLOT_XNORM | (32U << 8);
                qsrc_k = ins->n;
            } else {
                qsrc = 0xFFFFFFFFU;
            }
            dump_slot = HEX2_SLOT_XNORM;
            dump_width = ins->n;
            if (__builtin_expect(prof_on, 0))
                op_prof_add_op(op_prof, op_prof_vm_slot(ins->op), HAP_perf_get_qtimer_count() - ts);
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
            const uint32_t d_id = mode == HEX2_SWIGLU_SIGMOID_MUL ? HEX2_SLOT_OUT :
                                  mode == HEX2_SWIGLU_SILU ? HEX2_SLOT_Q : HEX2_SLOT_XNORM;
            pool->K = ins->k;
            pool->M = M;
            pool->N = ins->n;
            pool->act = HEX2_ACT_SWIGLU;
            pool->swiglu_mode = mode;
            pool->src0 = ctx->slot[HEX2_SLOT_Q];
            pool->src1 = ctx->slot[HEX2_SLOT_K];
            pool->dst = ctx->slot[d_id];
            const int can_fuse = mode == HEX2_SWIGLU_SWIGLU || mode == HEX2_SWIGLU_GEGLU;
            const uint32_t ablk = !dump && d_id == HEX2_SLOT_XNORM && can_fuse
                ? lookahead_quant_ablk(s.prog, s.n_inst, pc, ins->n) : 0U;
            if (ablk && ins->n % (ablk == 256U ? 256U : 128U) == 0U) {
                set_quant_params(ctx, ablk, 0U);
                pool_run(&s, HEX2_JOB_SWIGLU_QUANT);
                qsrc = HEX2_SLOT_XNORM | (ablk << 8);
                qsrc_k = ins->n;
            } else {
                pool_run(&s, HEX2_JOB_SWIGLU);
                if ((qsrc & 0xFFU) == d_id) qsrc = 0xFFFFFFFFU;
            }
            dump_slot = d_id; dump_width = d_id == HEX2_SLOT_OUT ? hdr->n_heads * hdr->head_dim : ins->n;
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
    if (ctx->d_conv && !dump) conv_finish(&s);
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


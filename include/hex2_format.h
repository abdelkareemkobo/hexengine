#ifndef HEX2_FORMAT_H
#define HEX2_FORMAT_H

#include <stdint.h>

/*
 * HexEngine v2 - .hex2 model binary (version 3).
 * All segments are 2 MiB aligned for zero-copy dma-buf sharing:
 *   SEG_MANIFEST : layer-VM bytecode (hex2_vm_inst_t[]); model structure lives here, not in the DSP code
 *   SEG_SRAM     : pinned in VTCM: FP32 RMSNorm gammas, QKV biases, q/k-norm gammas, RoPE inv_freq
 *   SEG_TILES    : matmul weights in exact grouped formats (hex2_wfmt_t), 32-row tiles
 *   SEG_VOCAB    : host LM head: INT8 per-row [vocab_rows/16][K/4][16][4] + FP32 row scales
 *                  + FP16 token embeddings [vocab_size x dim]
 *
 * Weight formats keep the GGUF quantization grid byte-exact (codes and scale factors are copied,
 * never re-quantized). A tile holds 32 output rows x K and is a sequence of superblocks (SB);
 * every region is 128-byte aligned. "Code vector e" of a 32-k group holds, at byte 4*r + j,
 * the code of row r at k = 4*e + j (e = 0..7), i.e. what one vrmpy(Vub, Rb) consumes.
 *   PACK4: 4 vectors per group; vector c: low nibble = code vector 2c, high nibble = code vector 2c+1.
 *   PACK6: PACK4 low 4 bits, then 2 vectors H0,H1; bits [2(e&3)+1 : 2(e&3)] of H[e>>2] = code bits 5:4.
 *   PACK8: 8 vectors per group, one byte per code.
 * Activations are quantized on the DSP to symmetric int8 with one scale per 32 k for legacy formats
 * (llama.cpp Q8_0) and per 256 k for K-quants (llama.cpp Q8_K), plus per-16 sums for the offsets/mins.
 * Prefill steps (M > 1, HEX2_STEP_PREFILL) instead dequantize the same tiles on HVX to FP16 HMX weight
 * tiles in VTCM (32 k x 32 n, vector v = k pair (2v, 2v+1), halfword 2n + (k & 1)) and multiply FP16
 * activation tiles (32 m x 32 k, vector p = rows (2p, 2p+1), halfword 2k + (m & 1)) on HMX.
 *
 * DSP image: the host does not hand the .hex2 file to the DSP. It builds an image from it (header,
 * manifest, SEG_SRAM and the DSP's share of SEG_TILES) split over weight arenas (rpcmem buffers of
 * <= HEX2_ARENA_MAX_BYTES, so they fit the holes of the DSP's 32-bit address space). In the image,
 * a MATMUL's tiles live in arena `arena` at byte offset `w_off`. With CPU co-streaming the host
 * removes the CPU's FFN neurons from the main program (gate/up rows, down K-columns) and inserts
 * CPU_EXPORT / CPU_ADD instructions around each split FFN (see HEX2_OP_CPU_*). When the DSP can also map
 * the CPU's neurons, the image adds a prefill program without CPU syncs: full-width gate/up (the CPU rows
 * are stored right after the DSP rows of the same tiles) and ffn_down as two matmuls, the DSP K-prefix
 * tiles plus K-suffix tiles holding the CPU's columns (aux1 = first input column).
 */

#define HEX2_MAGIC          0x32584548U /* "HEX2" */
#define HEX2_VERSION        3U
#define HEX2_SEG_ALIGN      (2U * 1024U * 1024U)
#define HEX2_MAX_LAYERS     128U
#define HEX2_MAX_TOKENS     64U   /* max M per step (HMX prefill); the GEMV path takes up to HEX2_GEMV_MAX_M */
#define HEX2_GEMV_MAX_M     16U
#define HEX2_MAX_SEQ        49152U
#define HEX2_TILE_ROWS      32U
#define HEX2_MAX_ARENAS     24U
#define HEX2_HMX_TILE_BYTES 2048U /* 32 x 32 FP16 */
#define HEX2_ARENA_MAX_BYTES (256U * 1024U * 1024U)

typedef enum {
    /* SB = 64 k:  PACK4 codes (2 groups, 1024 B) | f16 d[2][32] (128 B)                 w = d*(q-8)       */
    HEX2_W4G32_Q4_0 = 1,
    /* SB = 64 k:  PACK4 codes (1024 B) | f16 d[2][32] | f16 m[2][32]                     w = d*q + m       */
    HEX2_W4G32_Q4_1 = 2,
    /* SB = 256 k: PACK4 codes (8 groups, 4096 B) | f16 d[32],dmin[32] (128 B) | u8 sc[8][32] | u8 m[8][32]
     *                                                                                    w = d*sc*q - dmin*m */
    HEX2_W4G32_Q4_K = 3,
    /* SB = 256 k: PACK6 codes (8 groups, 6144 B) | f16 d[32] + 64 B pad | i8 sc[16][32] (per 16 k)
     *                                                                                    w = d*sc*(q-32)   */
    HEX2_W6G16_Q6_K = 4,
    /* SB = 64 k:  PACK8 codes (2 groups, 2048 B) | f16 d[2][32]                          w = d*(q-128)     */
    HEX2_W8G32_Q8_0 = 5,
    /* Unquantized row-major weights (e.g. exact MoE router gates [E x dim]) */
    HEX2_W_FP32     = 6,
    HEX2_W_FP16     = 7,
    /* Native Hexagon v81 HMX 64-row tile formats:
     *   HEX2_W4_HMX_N2X (1024-B aligned, tile_bytes = 32*K + 1024):
     *     [0 .. 32*K - 1]           : weight.n:2x [K/32][1024 B] (lo32 low nibble, hi32 high nibble)
     *     [32*K .. 32*K + 127]      : FP16 w_scale[64] (128 B)
     *     [32*K + 128 .. 32*K + 383]: INT32 w_sum[64] (256 B)
     *     [32*K + 384 .. 32*K + 1023]: 640 B zero pad
     *   HEX2_W2_HMX_SC (128-B aligned, tile_bytes = 16*K + 384):
     *     [0 .. 8*K - 1]            : weight.sc lo32 [K/32][256 B] (codes {0:+2, 1:+1, 2:-2, 3:-1})
     *     [8*K .. 16*K - 1]         : weight.sc hi32 [K/32][256 B]
     *     [16*K .. 16*K + 127]      : FP16 w_scale[64] (128 B)
     *     [16*K + 128 .. 16*K + 383]: INT32 w_sum[64] (256 B)
     *   HEX2_W2_HMX_C (128-B aligned, tile_bytes = 16*K + 384):
     *     [0 .. 8*K - 1]            : weight.c lo32 [K/32][256 B] (codes {0:0, 1:+1, 2:-2, 3:-1})
     *     [8*K .. 16*K - 1]         : weight.c hi32 [K/32][256 B]
     *     [16*K .. 16*K + 127]      : FP16 w_scale[64] (128 B)
     *     [16*K + 128 .. 16*K + 383]: INT32 w_sum[64] (256 B) */
    HEX2_W4_HMX_N2X = 8,
    HEX2_W2_HMX_SC  = 9,
    HEX2_W2_HMX_C   = 10,
} hex2_wfmt_t;

static inline uint32_t hex2_is_native_hmx_fmt(uint32_t fmt) {
    return fmt == HEX2_W4_HMX_N2X || fmt == HEX2_W2_HMX_SC || fmt == HEX2_W2_HMX_C;
}

static inline uint32_t hex2_tile_rows(uint32_t fmt) {
    return hex2_is_native_hmx_fmt(fmt) ? 64U : HEX2_TILE_ROWS;
}

typedef enum {
    HEX2_OP_HALT        = 0,
    HEX2_OP_RMSNORM     = 1, /* x -> xnorm (flags bit0: in place on x, used for output_norm); aux0 = gamma */
    HEX2_OP_MATMUL      = 2, /* GEMV/GEMM over a weight tile stream, see HEX2_MM_* flags */
    HEX2_OP_ATTENTION   = 3, /* [q/k RMSNorm] + RoPE + Q8_0/Q4_0 KV append + causal GQA softmax attention */
    HEX2_OP_SWIGLU      = 4, /* SiLU(gate slot Q) * up slot K -> xnorm, width n */
    HEX2_OP_CPU_EXPORT  = 5, /* copy slot HEX2_MM_SRC(flags) [M x n] to the workspace export buffer, publish dsp_evt */
    HEX2_OP_CPU_ADD     = 6, /* wait for the next cpu_evt, slot HEX2_MM_DST(flags) [M x n] += workspace partial buffer */
    HEX2_OP_ROUTER_TOPK = 7, /* DMA-streamed MoE router [E x dim] -> softmax/sigmoid + Top-K -> moe_route[M] */
    HEX2_OP_EXPERT_FFN  = 8, /* On-DSP resident MoE FFN over routed experts (Regime 1) */
    HEX2_OP_REL_POS_ATTN = 9, /* Bidirectional Transformer-XL relative-position MHSA (enc_head_dim % 32 == 0) */
    HEX2_OP_CONV_DW     = 10, /* 1D depthwise conv over [T x D] with folded BN (aux0 = w[k x D], aux1 = b[D]) */
    HEX2_OP_CROSS_ATTN  = 11, /* bit0 WRITE_KV: encoder writes cross_kv[layer]; bit0=0: decoder cross-attn */
} hex2_vm_op_t;

/* RMSNORM / LayerNorm flags */
#define HEX2_NORM_INPLACE   (1U << 0)  /* write back to SLOT_X */
#define HEX2_NORM_LAYERNORM (1U << 1)  /* LayerNorm(x, gamma=aux0, beta=aux1) instead of RMSNorm */
#define HEX2_NORM_POST_EPS  (1U << 2)  /* use ext_hdr.post_norm_eps instead of hdr->rms_eps */
#define HEX2_NORM_ADD_TO_X  (1U << 3)  /* residual add: SLOT_X += norm(SLOT_SRC) */
#define HEX2_NORM_SRC(f)    (((f) >> 4) & 0xFU) /* source slot (0 = SLOT_X default) */

/* MATMUL flags */
#define HEX2_MM_SRC(f)      ((f) & 0xFU)
#define HEX2_MM_DST(f)      (((f) >> 4) & 0xFU)
#define HEX2_MM_ADD_TO_DST  (1U << 8)  /* dst += W x (residual add) */
#define HEX2_MM_BIAS        (1U << 9)  /* + FP32 bias[n] at SEG_SRAM offset aux0 */
#define HEX2_MM_HALF_RES    (1U << 10) /* scale matmul (+ bias) output by 0.5f before store/add (Macaron FF) */
#define HEX2_MM_FWHT128     (1U << 11) /* deterministic randomized FWHT-128 on activations before quant (K % 128 == 0) */

/* SWIGLU flags[3:0] activation mode */
#define HEX2_SWIGLU_MODE(f) ((f) & 0xFU)
#define HEX2_SWIGLU_SWIGLU  0U /* SiLU(Q) * K -> XNORM (default v0.2) */
#define HEX2_SWIGLU_SILU    1U /* SiLU(Q) -> Q (in-place, Conformer FF) */
#define HEX2_SWIGLU_RELU        2U /* ReLU(Q) -> XNORM (ASR decoder FFN) */
#define HEX2_SWIGLU_GLU         3U /* Q[0..D) * sigmoid(Q[D..2D)) -> XNORM (Conformer conv) */
#define HEX2_SWIGLU_SIGMOID_MUL 4U /* OUT[0..n) *= sigmoid(Q[0..n)) (gated attention) */

/* CONV_DW flags */
#define HEX2_CONV_SILU      (1U << 0)  /* apply SiLU after depthwise conv + folded BN */

/* CROSS_ATTN flags */
#define HEX2_XATTN_WRITE_KV (1U << 0)  /* encoder tail: quantize K/V and write cross_kv[layer] */

/* CPU_EXPORT flags (bits [3:0] = src slot) */
#define HEX2_EXP_MOE_ROUTE  (1U << 8)  /* append moe_route[0..M-1] after FP32 activations (Regime 2) */

/* ROUTER_TOPK flags (bits [3:0] = src slot) */
#define HEX2_RTR_SIGMOID     (1U << 4) /* sigmoid gating instead of softmax */
#define HEX2_RTR_RENORM      (1U << 5) /* renormalize top-K weights to sum to 1 */
#define HEX2_RTR_TOPK_FIRST  (1U << 6) /* select top-K on logits before softmax/sigmoid */
#define HEX2_RTR_CPU_OFFLOAD (1U << 7) /* Regime 2: host executes routed experts */

/* EXPERT_FFN fmt & flags (flags[3:0]=src, [7:4]=dst, bit 8=ADD_TO_DST, [11:10]=act) */
#define HEX2_EFFN_GU_FMT(f)  ((uint32_t)(f) & 0xFFU)
#define HEX2_EFFN_DN_FMT(f)  (((uint32_t)(f) >> 8) & 0xFFU)
#define HEX2_EFFN_ACT(f)     (((uint32_t)(f) >> 10) & 3U)
#define HEX2_ACT_SWIGLU      0U
#define HEX2_ACT_GEGLU       1U
#define HEX2_ACT_RELU        2U

/* ATTENTION flags */
#define HEX2_ATT_NEOX       (1U << 0)  /* rotate pairs (i, i + rope_dim/2) instead of (2i, 2i+1) */
#define HEX2_ATT_QK_NORM    (1U << 1)  /* per-head RMSNorm on q (gamma aux0) and k (gamma aux1) before RoPE */
#define HEX2_ATT_NO_ROPE    (1U << 2)  /* skip RoPE (ASR decoder with additive sinusoidal/learned pos emb) */
#define HEX2_ATT_SWA        (1U << 3)  /* sliding-window causal attention (window = ext_hdr.sliding_window) */
#define HEX2_ATT_BIDIR      (1U << 4)  /* bidirectional encoder self-attention (no causal mask, no KV cache) */

/* VTCM / DDR activation slot IDs (FP32, [M x width]) */
#define HEX2_SLOT_X         0U /* residual stream, width dim */
#define HEX2_SLOT_XNORM     1U /* normalized input / SwiGLU output, width max(dim, ffn) */
#define HEX2_SLOT_Q         2U /* q / gate, width max(q_dim, ffn) */
#define HEX2_SLOT_K         3U /* k / up, width max(kv_dim, ffn) */
#define HEX2_SLOT_V         4U /* v, width kv_dim */
#define HEX2_SLOT_OUT       5U /* attention output, width q_dim */
#define HEX2_N_SLOTS        6U
#define HEX2_SLOT_POS       6U /* encoder-only: sinusoidal pos_emb [(2*T-1) x enc_dim] */
#define HEX2_SLOT_POS_P     7U /* encoder-only: projected pos_emb [(2*T-1) x enc_dim] */
/* Prefill (HMX) steps keep X, Q, K, V, OUT as FP32 rows; XNORM exists only as FP16 HMX activation tiles
 * (RMSNorm output or the SwiGLU result), and gate/up write FP16 tiles consumed by SWIGLU. */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ffn_dim;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t vocab_size;
    uint32_t max_seq;
    float    rms_eps;
    float    rope_theta;

    uint64_t manifest_off, manifest_bytes;
    uint64_t sram_off,     sram_bytes;
    uint64_t tiles_off,    tiles_bytes;
    uint64_t vocab_off,    vocab_bytes;

    uint32_t n_instructions;
    uint32_t rope_dim;                  /* rotated dims per head (<= head_dim) */
    uint32_t sram_rope_freq_off;        /* FP32 inv_freq[rope_dim/2] in SEG_SRAM */
    uint32_t vocab_scales_off;          /* FP32[vocab_rows] within SEG_VOCAB */
    uint64_t vocab_emb_off;             /* FP16[vocab_size x dim] within SEG_VOCAB */
    uint32_t vocab_rows;                /* LM-head rows (vocab_size padded to 64; pad rows are zero) */
    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  eot_id;                    /* second stop token (-1 if none) */
    uint32_t max_k;                     /* largest matmul K (activation quant buffer width) */
    uint32_t pf_n_instructions;         /* DSP image only: prefill program right after the main manifest (0: none,
                                           prefill steps run the main program); 0 in .hex2 files */
    uint32_t runtime_flags;             /* v0.2 = 0 -> Q8_0 KV, dense decoder */
    uint32_t ext_off;                   /* v0.2 = 0 -> no ext header */
} hex2_header_t;

/* Header runtime_flags (bits [1:0]: KV cache format; bit 2: ASR; bit 4: MoE; bit 5: stream SEG_SRAM) */
#define HEX2_KV_Q8_0         0U
#define HEX2_KV_Q4_0         1U
#define HEX2_HDR_KV_FMT(f)   ((f) & 3U)
#define HEX2_HDR_ASR         (1U << 2)
#define HEX2_HDR_MOE         (1U << 4)
#define HEX2_HDR_SRAM_STREAM (1U << 5)

/* Extended header (64-B aligned in arena 0 at hdr->ext_off; absent when ext_off == 0) */
#define HEX2_EXT_MAGIC      0x33584548U /* "HEX3" */
#define HEX2_EXT_OFF_STD    192U        /* standard 64-B aligned offset right after 168-B header */
#define HEX2_MOE_MAX_TOPK   16U

typedef struct {
    uint32_t magic;            /* HEX2_EXT_MAGIC ("HEX3") */
    uint32_t size;             /* sizeof(hex2_ext_hdr_t) == 128 */
    /* Track B: Sparse MoE */
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t expert_ffn_dim;
    uint32_t moe_table_off;    /* byte offset of hex2_expert_loc_t[n_moe_layers * n_experts] in arena 0 / file */
    uint32_t n_moe_layers;
    uint32_t moe_flags;
    /* Track C: Encoder / ASR (zero-initialized for MoE-only models) */
    uint32_t enc_layers;
    uint32_t enc_dim;
    uint32_t enc_ffn_dim;
    uint32_t enc_heads;
    uint32_t enc_head_dim;
    uint32_t enc_max_seq;
    uint32_t enc_n_inst;
    uint32_t enc_conv_kernel;
    float    enc_ln_eps;
    /* Host SEG_VOCAB extensions for ASR decoder (0 when absent) */
    uint32_t vocab_bias_off;       /* FP32[vocab_rows] head.bias in SEG_VOCAB */
    uint32_t vocab_pos_off;        /* FP32[max_seq x dim] dec.embed.pos_enc in SEG_VOCAB */
    uint32_t vocab_emb_norm_w_off; /* FP32[dim] dec.embed.norm.weight in SEG_VOCAB */
    uint32_t vocab_emb_norm_b_off; /* FP32[dim] dec.embed.norm.bias in SEG_VOCAB */
    /* Generic hybrid-SWA / sandwich-norm / logit-cap decoder extensions (0 when unused) */
    uint32_t sliding_window;       /* SWA window size for layers with HEX2_ATT_SWA */
    float    post_norm_eps;        /* epsilon for HEX2_NORM_POST_EPS (0 -> hdr->rms_eps) */
    float    output_multiplier;    /* pre-softcap logit multiplier (0 -> 1.0) */
    float    final_logit_softcap;  /* T * tanh(z / T) softcap (0 -> disabled) */
    uint32_t cross_kv_heads;       /* bytes 100..103: 0 -> hdr->n_kv_heads (v1 compat); 8 for cohere_v2 */
    float    enc_rope_theta;       /* bytes 104..107: 0.0f -> 10000.0f */
    uint32_t _pad[5];              /* bytes 108..127 */
} hex2_ext_hdr_t;

/* Per-(moe_layer, expert) tile location (24 B).
 * In .hex2 files: 64-bit SEG_TILES offset split as ((uint64_t)*_arena << 32) | *_off.
 * In DSP images (arena 0): *_arena is the DSP arena index and *_off is the arena-relative byte offset. */
typedef struct {
    uint32_t gate_arena, gate_off;
    uint32_t up_arena,   up_off;
    uint32_t down_arena, down_off;
} hex2_expert_loc_t;

/* Compact per-token MoE routing result (100 B payload, padded to 128 B stride in DDR). */
typedef struct {
    uint16_t exp_id[HEX2_MOE_MAX_TOPK];
    float    weight[HEX2_MOE_MAX_TOPK];
    uint32_t n_used;
    uint32_t _pad[7];
} __attribute__((aligned(128))) hex2_moe_route_t;

/* Byte offset of moe_route[0..m-1] inside HEX2_WORK_EXP_OFF after [m x n] FP32 activations (128-B aligned). */
static inline uint32_t hex2_exp_route_off(uint32_t m, uint32_t n) {
    return (m * n * 4U + 127U) & ~127U;
}

typedef struct {
    uint16_t op;            /* hex2_vm_op_t */
    uint16_t layer;
    uint16_t fmt;           /* MATMUL: hex2_wfmt_t */
    uint16_t flags;         /* HEX2_MM_* / HEX2_ATT_* / RMSNORM bit0 */
    uint32_t n;
    uint32_t k;
    uint64_t w_off;         /* MATMUL: SEG_TILES offset of the first tile (tiles are contiguous) */
    uint32_t tile_bytes;    /* MATMUL: bytes per 32-row tile */
    uint32_t aux0;          /* SEG_SRAM offset: RMSNORM gamma / MATMUL bias / ATTENTION q_norm gamma */
    uint32_t aux1;          /* SEG_SRAM offset: ATTENTION k_norm gamma; MATMUL (prefill program): first input column */
    uint32_t arena;         /* MATMUL (DSP image): weight arena holding the tiles; 0 in .hex2 files */
} hex2_vm_inst_t;

/*
 * Workspace dma-buf layout (host <-> DSP). The buffer is cached on both sides; rpcmem is IO-coherent
 * for DSP reads (DSP loads after dcinva see CPU stores without CPU cache maintenance) and DSP stores
 * become visible to the CPU after dccleana (verified with a ping-pong probe: 0.5 us flag round trip).
 * DMA (bypass) transfers read and write memory directly. Each [M x dim] FP32 buffer holds
 * HEX2_WORK_ROWS_BYTES (M = 64 up to dim 8192).
 */
#define HEX2_WORK_ROWS_BYTES (2U * 1024U * 1024U)
#define HEX2_WORK_STEP_OFF    0U                  /* hex2_step_desc_t */
#define HEX2_WORK_SEQ_OFF     128U                /* hex2_seq_table_t (512 B, when HEX2_STEP_MULTI_SEQ) */
#define HEX2_WORK_OP_PROF_OFF 1024U               /* hex2_op_profile_t (inside [0..4096) step page & VTCM ctx->step) */
#define HEX2_WORK_MBOX_OFF    4096U               /* hex2_mbox_t */
#define HEX2_WORK_ARENA_OFF 8192U                 /* hex2_arena_table_t */
#define HEX2_WORK_KV_TABLE_OFF 12288U             /* hex2_kv_table_t */
#define HEX2_WORK_TAP_OFF   (64U * 1024U)         /* 3-layer hidden-state tap [3][M][dim] FP32 */
#define HEX2_WORK_TAP_BYTES (960U * 1024U)        /* 64 KiB .. 1 MiB (0 extra workspace RAM) */
#define HEX2_WORK_IN_OFF    (1U * 1024U * 1024U)  /* FP32 input hidden [M x dim] */
#define HEX2_WORK_OUT_OFF   (3U * 1024U * 1024U)  /* FP32 output hidden [M x dim] (+ debug dump) */
#define HEX2_WORK_EXP_OFF   (5U * 1024U * 1024U)  /* FP32 [M x n] DSP -> CPU (CPU_EXPORT) */
#define HEX2_WORK_PART_OFF  (7U * 1024U * 1024U)  /* FP32 [M x n] CPU -> DSP partial sums (CPU_ADD) */
#define HEX2_WORK_KV_OFF    (9U * 1024U * 1024U)  /* end of fixed workspace, KV in separate slabs */

/* Mailbox: one 128-byte line per writer. Counters are monotonic for the whole session. */
typedef struct {
    /* host-written */
    volatile uint32_t go_seq;   /* host posts step go_seq (descriptor at HEX2_WORK_STEP_OFF) */
    volatile uint32_t stop;     /* host asks serve() to return */
    volatile uint32_t cpu_evt;  /* CPU partial sums published (CPU_ADD waits for these) */
    uint32_t _pad0[29];
    /* DSP-written */
    volatile uint32_t done_seq; /* last finished step */
    volatile int32_t  status;   /* its result (AEE_SUCCESS or error) */
    volatile uint32_t dsp_evt;  /* CPU_EXPORT buffers published */
    volatile uint32_t serving;  /* 1 while serve() polls */
    uint32_t _pad1[28];
} hex2_mbox_t;

typedef struct {
    uint32_t n;                 /* arenas; arena 0 starts with the image header */
    uint32_t _pad;
    struct { int32_t fd; uint32_t _pad; uint64_t bytes; } a[HEX2_MAX_ARENAS];
} hex2_arena_table_t;

typedef struct {
    hex2_arena_table_t slabs;
    uint32_t arena[HEX2_MAX_LAYERS], off[HEX2_MAX_LAYERS];
} hex2_kv_table_t;

/* KV split planes in one layer (or one DMA window), each starting on a page:
 *   Q8_0: kq [rows x dim],     ks [rows x dim/16], vq [rows x dim],     vs [rows x dim/16] (1.0625 B/elem)
 *   Q4_0: kq [rows x dim / 2], ks [rows x dim/16], vq [rows x dim / 2], vs [rows x dim/16] (0.5625 B/elem)
 * All offsets are slab-relative. Only the sum across slabs needs 64 bits. */
static inline uint32_t hex2_kv_plane(uint32_t rows, uint32_t stride) {
    return (rows * stride + 4095U) & ~4095U;
}
static inline uint32_t hex2_kv_q_stride(uint32_t dim, uint32_t kv_fmt) {
    return (kv_fmt == HEX2_KV_Q4_0) ? (dim >> 1) : dim;
}
static inline uint32_t hex2_kv_q_plane(uint32_t rows, uint32_t dim, uint32_t kv_fmt) {
    return hex2_kv_plane(rows, hex2_kv_q_stride(dim, kv_fmt));
}
static inline uint32_t hex2_kv_s_plane(uint32_t rows, uint32_t dim) {
    return hex2_kv_plane(rows, dim >> 4);
}
static inline uint32_t hex2_kv_layer_bytes_fmt(uint32_t rows, uint32_t dim, uint32_t kv_fmt) {
    return 2U * (hex2_kv_q_plane(rows, dim, kv_fmt) + hex2_kv_s_plane(rows, dim));
}
static inline uint32_t hex2_kv_layer_bytes(uint32_t rows, uint32_t dim) {
    return hex2_kv_layer_bytes_fmt(rows, dim, HEX2_KV_Q8_0);
}
typedef struct { uint32_t kq, ks, vq, vs; } hex2_kv_offsets_t;
static inline hex2_kv_offsets_t hex2_kv_plane_offsets(uint32_t rows, uint32_t dim, uint32_t kv_fmt) {
    const uint32_t q = hex2_kv_q_plane(rows, dim, kv_fmt);
    const uint32_t s = hex2_kv_s_plane(rows, dim);
    const hex2_kv_offsets_t off = { 0U, q, q + s, 2U * q + s };
    return off;
}
typedef struct { int8_t *kq, *vq; uint16_t *ks, *vs; } hex2_kv_t;
static inline hex2_kv_t hex2_kv_view_fmt(void *base, uint32_t rows, uint32_t dim, uint32_t kv_fmt) {
    const hex2_kv_offsets_t o = hex2_kv_plane_offsets(rows, dim, kv_fmt);
    int8_t *b = (int8_t *)base;
    hex2_kv_t view = { b + o.kq, b + o.vq, (uint16_t *)(b + o.ks), (uint16_t *)(b + o.vs) };
    return view;
}
static inline hex2_kv_t hex2_kv_view(void *base, uint32_t rows, uint32_t dim) {
    return hex2_kv_view_fmt(base, rows, dim, HEX2_KV_Q8_0);
}

/* run_step flags */
#define HEX2_STEP_DUMP       (1U << 0)  /* stop after instruction dump_pc; copy its dst slot + quantized src to out */
#define HEX2_STEP_PREFILL    (1U << 1)  /* HMX path: exact codes dequantized to FP16 in VTCM, FP16 activations, M <= prefill cap */
#define HEX2_STEP_ENCODE     (1U << 2)  /* Track C ASR: run encoder program on [enc_len x enc_dim] input & populate cross_kv */
#define HEX2_STEP_TAP_HIDDEN (1U << 3)  /* DMA SLOT_X at input to layers tap_layers[0..2] into HEX2_WORK_TAP_OFF */
#define HEX2_STEP_PROFILE    (1U << 4)  /* opt-in per-op & per-wfmt roofline profile at HEX2_WORK_OP_PROF_OFF */
#define HEX2_STEP_MULTI_SEQ  (1U << 5)  /* per-row (kv_base[r], kv_pos[r]) inside hex2_seq_table_t at HEX2_WORK_SEQ_OFF */

#define HEX2_MAX_SEQ_BATCH   64U

typedef struct {
    uint32_t kv_base[HEX2_MAX_SEQ_BATCH]; /* physical KV start row in [0..max_seq) for row r */
    uint32_t kv_pos[HEX2_MAX_SEQ_BATCH];  /* logical RoPE & relative KV offset for row r (writes kv_base[r]+kv_pos[r]) */
} hex2_seq_table_t;

#define HEX2_OP_PROF_MAGIC          0x504F3248U /* "H2OP" */
#define HEX2_OP_PROF_OPS            16U         /* [0..11]=hex2_vm_op_t, 12=QUANT, 13=PF_OUT, 14=SYNC_WAIT, 15=OTHER */
#define HEX2_OP_PROF_FMTS           16U         /* indexed by hex2_wfmt_t (1..10) */
#define HEX2_OP_PROF_SLOT_QUANT     12U
#define HEX2_OP_PROF_SLOT_PF_OUT    13U
#define HEX2_OP_PROF_SLOT_SYNC_WAIT 14U
#define HEX2_OP_PROF_SLOT_OTHER     15U

typedef struct {
    uint32_t magic;                          /* HEX2_OP_PROF_MAGIC */
    uint32_t version;                        /* 1U */
    uint32_t step_kind;                      /* 0=decode, 1=prefill, 2=encode */
    uint32_t m_tokens;                       /* M or enc_len */
    uint64_t op_ticks[HEX2_OP_PROF_OPS];     /* 128 B */
    uint32_t op_calls[HEX2_OP_PROF_OPS];     /*  64 B */
    uint64_t fmt_ticks[HEX2_OP_PROF_FMTS];   /* 128 B: total MATMUL wall ticks */
    uint64_t fmt_hmx[HEX2_OP_PROF_FMTS];     /* 128 B: HMX issue ticks */
    uint64_t fmt_wait[HEX2_OP_PROF_FMTS];    /* 128 B: DMA wait ticks */
    uint64_t fmt_bytes[HEX2_OP_PROF_FMTS];   /* 128 B: exact weight bytes streamed */
    uint64_t fmt_macs[HEX2_OP_PROF_FMTS];    /* 128 B: exact M_mm * N * K */
    uint32_t fmt_calls[HEX2_OP_PROF_FMTS];   /*  64 B */
    uint32_t _pad[28];                       /* 112 B -> exact 1024 B (8 x 128B cachelines) */
} hex2_op_profile_t;

typedef struct {
    uint32_t m;                          /* tokens in this step, positions kv_len - m .. kv_len - 1 */
    uint32_t kv_len;                     /* valid KV positions including this step's tokens */
    uint32_t flags;
    uint32_t dump_pc;
    /* DSP -> host telemetry (QTimer ticks, 19.2 MHz) */
    uint32_t t_norm, t_quant, t_mat, t_attn, t_swiglu;
    uint32_t t_mat_wait;                 /* matmul time spent waiting for weight DMA */
    uint32_t t_mat_hvx;                  /* matmul time in HVX GEMV jobs */
    uint32_t t_first;                    /* first weight chunk wait (not overlapped) */
    uint64_t weight_bytes;               /* weight bytes streamed this step */
    uint32_t n_chunks;
    uint32_t layers_executed;
    uint32_t t_dma_idle;                 /* time the weight stream had nothing in flight while HVX jobs ran */
    uint32_t t_sync_wait;                /* CPU_ADD time waiting for the CPU partial sums */
    uint32_t t_sync_job;                 /* CPU_EXPORT + CPU_ADD HVX copy/add time */
    uint32_t n_sync;                     /* CPU_EXPORT + CPU_ADD instructions executed */
    uint32_t t_total;                    /* whole step on the DSP */
    /* prefill (HMX) steps: t_quant = activation packing, t_mat_hvx = VM waiting for dequant jobs */
    uint32_t t_hmx;                      /* HMX issue time (VM thread) */
    uint32_t t_pf_out;                   /* FP16 C -> FP32 row conversion */
    uint32_t enc_len;                    /* Track C ASR: encoder sequence length (frames in cross_kv) */
    uint32_t tap_layers[3];              /* 0-indexed layer IDs whose input SLOT_X is tapped (when HEX2_STEP_TAP_HIDDEN) */
    uint32_t n_taps;                     /* number of valid entries in tap_layers (0..3) */
} hex2_step_desc_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(HEX2_WORK_KV_TABLE_OFF + sizeof(hex2_kv_table_t) <= HEX2_WORK_TAP_OFF,
               "hex2_kv_table_t overlaps HEX2_WORK_TAP_OFF");
_Static_assert(HEX2_WORK_TAP_OFF + HEX2_WORK_TAP_BYTES == HEX2_WORK_IN_OFF,
               "HEX2_WORK_TAP buffer must fit inside [64 KiB, 1 MiB) before HEX2_WORK_IN_OFF");
_Static_assert(sizeof(hex2_step_desc_t) == 112U,
               "hex2_step_desc_t ABI size");
_Static_assert(sizeof(hex2_step_desc_t) <= HEX2_WORK_MBOX_OFF,
               "hex2_step_desc_t overlaps HEX2_WORK_MBOX_OFF");
_Static_assert(sizeof(hex2_op_profile_t) == 1024U,
               "hex2_op_profile_t must be 1024 B");
_Static_assert(sizeof(hex2_seq_table_t) == 512U,
               "hex2_seq_table_t must be 512 B");
_Static_assert(HEX2_WORK_SEQ_OFF >= sizeof(hex2_step_desc_t),
               "seq_table overlaps step_desc");
_Static_assert(HEX2_WORK_SEQ_OFF + sizeof(hex2_seq_table_t) <= HEX2_WORK_OP_PROF_OFF,
               "seq_table overlaps op_prof");
_Static_assert(HEX2_WORK_OP_PROF_OFF >= sizeof(hex2_step_desc_t),
               "op_prof overlaps step_desc");
_Static_assert(HEX2_WORK_OP_PROF_OFF + sizeof(hex2_op_profile_t) <= HEX2_WORK_MBOX_OFF,
               "op_prof overlaps mbox");
#endif

#endif /* HEX2_FORMAT_H */

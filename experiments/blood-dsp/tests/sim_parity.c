/*
 * Bit-exact parity test: Blood-on-DSP (vm_core.blood compiled to elf32-hexagon)
 * vs the frozen C planner from dsp/hex2_vm.c (before the Blood cutover).
 *
 * Executed natively on Qualcomm hexagon-sim --mv81 (Snapdragon X2 Elite)
 * AND hexagon-sim --mv79 (OnePlus Pad 3 / Snapdragon 8 Elite).
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "hex2_format.h"
#include "vm_core_blood.h"

#define COUNT(a) ((uint32_t)(sizeof(a) / sizeof((a)[0])))
#define REF_GEMV_MAX_ITEMS 64U
#define REF_PF_RING_SLOTS  2U
#define REF_PF_LT_BLK      16U
#define REF_PF_FP32        0U
#define REF_PF_GATE        1U
#define REF_PF_UP          2U

_Static_assert(sizeof(hex2_header_t) == sizeof(blood_dsp_vm_core_Hex2Header), "header size mismatch");
_Static_assert(sizeof(hex2_vm_inst_t) == sizeof(blood_dsp_vm_core_Hex2VmInst), "inst size mismatch");
_Static_assert(sizeof(blood_dsp_vm_core_Hex2PfPlan) == 88U, "pf_plan size mismatch");
_Static_assert(sizeof(blood_dsp_vm_core_Hex2BloodChunk) == 32U, "chunk size mismatch");

/* ============================================================================
 * Frozen scalar oracle (hex2_vm.c:83-107,424-731). Keep the plan layout
 * independent of the generated header. Chunk sources are (arena, offset)
 * instead of mapped pointers; the harness supplies both passes' storage.
 * ============================================================================ */

static inline uint32_t ref_align4k(uint32_t x) { return (x + 4095U) & ~4095U; }
static inline uint32_t ref_umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

static uint32_t ref_pick_ksplit(uint32_t nt, uint32_t nsb, uint32_t n_workers) {
    if (nt >= n_workers) return 1U;
    if (nsb && nt * nsb <= n_workers) return nsb;
    uint32_t best = 1U;
    float best_cost = 1e30f;
    for (uint32_t ks = 1U; ks <= n_workers && ks <= nsb && nt * ks <= REF_GEMV_MAX_ITEMS; ++ks) {
        const float cost = (float)((nt * ks + n_workers - 1U) / n_workers) / (float)ks;
        if (cost < best_cost - 1e-6f) { best_cost = cost; best = ks; }
    }
    return best;
}

typedef struct {
    uint32_t mp, kv_staged, kv_slots, kv_tiles, att_tiles;
    uint32_t e_bytes, slot_bytes, ring_slots;
    uint32_t off_x, off_q, off_k, off_v, off_out, off_g, off_u, off_a, off_au8, off_c, off_bias, off_kv, off_e, off_ring;
} ref_pf_plan_t;

static uint32_t ref_layout_bytes(const uint32_t *widths, uint32_t base, uint32_t n_heads, uint32_t m, uint32_t kv_stage_bytes) {
    uint32_t b = base + kv_stage_bytes + ref_align4k(m * n_heads * 2U * sizeof(float));
    for (uint32_t i = 0U; i < HEX2_N_SLOTS; ++i) b += ref_align4k(m * widths[i] * 4U);
    return b;
}

static uint32_t ref_pick_chunk_tiles(uint32_t ntiles, uint32_t tpc, uint32_t n_workers) {
    if (tpc >= n_workers) tpc -= tpc % n_workers;
    if (ntiles <= tpc) return ntiles;
    if (tpc == 0U) tpc = 1U;
    const uint32_t nc = (ntiles + tpc - 1U) / tpc;
    uint32_t per = (ntiles + nc - 1U) / nc;
    if (per >= n_workers) per = (per + n_workers - 1U) / n_workers * n_workers;
    return per > tpc ? tpc : per;
}

static int ref_pf_roles(const hex2_vm_inst_t *prog, uint32_t n, uint8_t *role) {
    for (uint32_t pc = 0U; pc < n; ++pc) {
        const hex2_vm_inst_t *in = &prog[pc];
        role[pc] = REF_PF_FP32;
        if (in->op == HEX2_OP_ROUTER_TOPK || in->op == HEX2_OP_EXPERT_FFN ||
            in->op == HEX2_OP_REL_POS_ATTN || in->op == HEX2_OP_CONV_DW || in->op == HEX2_OP_CROSS_ATTN) return -1;
        if (in->op == HEX2_OP_CPU_EXPORT && (pc == 0U || prog[pc - 1U].op != HEX2_OP_RMSNORM ||
            (prog[pc - 1U].flags & (HEX2_NORM_INPLACE | HEX2_NORM_ADD_TO_X)))) return -1;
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
        if (in->op != HEX2_OP_MATMUL) continue;
        const uint32_t s_id = HEX2_MM_SRC(in->flags), d_id = HEX2_MM_DST(in->flags);
        if (s_id != HEX2_SLOT_XNORM && s_id != HEX2_SLOT_OUT &&
            !(hex2_is_native_hmx_fmt(in->fmt) && s_id == HEX2_SLOT_X)) return -1;
        if (pc + 2U < n && prog[pc + 1U].op == HEX2_OP_MATMUL && prog[pc + 2U].op == HEX2_OP_SWIGLU &&
            HEX2_SWIGLU_MODE(prog[pc + 2U].flags) != HEX2_SWIGLU_SIGMOID_MUL) {
            const hex2_vm_inst_t *up = &prog[pc + 1U], *sw = &prog[pc + 2U];
            if (d_id != HEX2_SLOT_Q || HEX2_MM_DST(up->flags) != HEX2_SLOT_K || s_id != HEX2_SLOT_XNORM ||
                HEX2_MM_SRC(up->flags) != HEX2_SLOT_XNORM || up->n != in->n || sw->n != in->n || up->k != in->k ||
                ((in->flags | up->flags) & (HEX2_MM_ADD_TO_DST | HEX2_MM_BIAS))) return -1;
            role[pc] = REF_PF_GATE;
            role[pc + 1U] = REF_PF_UP;
            pc++;
            continue;
        }
        if (d_id == HEX2_SLOT_XNORM || d_id == HEX2_SLOT_OUT) return -1;
    }
    return 0;
}

typedef blood_dsp_vm_core_Hex2BloodChunk ref_chunk_t;

static int ref_pf_plan(const hex2_header_t *hdr, const hex2_vm_inst_t *prog, uint32_t n_inst, const uint8_t *role,
                       uint32_t base, uint32_t usable, uint32_t mp, uint32_t kv_staged, uint32_t e_floor,
                       ref_pf_plan_t *pl) {
    const uint32_t q_dim = hdr->n_heads * hdr->head_dim, kv_dim = hdr->n_kv_heads * hdr->head_dim, dim = hdr->dim;
    const uint32_t kv_fmt = HEX2_HDR_KV_FMT(hdr->runtime_flags);
    uint32_t ffn_n = 0U, c_n = 0U, max_fp16_k = 0U, max_tile = 0U;
    uint32_t has_native = 0U, has_fp16_mm = 0U, max_native_non_ffn_k = 0U;
    uint32_t after_swiglu = 0U, has_conv = 0U, min_kv = kv_dim, gate = 0U, post = 0U;
    uint32_t q_width = q_dim, k_width = kv_dim, v_width = kv_dim, dn_val = 0U, q_alone = 0U;
    for (uint32_t pc = 0U; pc < n_inst; ++pc) {
        const hex2_vm_inst_t *in = &prog[pc];
        if (in->op == HEX2_OP_ATTENTION && in->k && in->k < min_kv) min_kv = in->k;
        if (in->op == HEX2_OP_SHORTCONV || in->op == HEX2_OP_DELTANET) {
            if (in->op == HEX2_OP_DELTANET) dn_val = ref_umax(dn_val, in->n);
            has_conv = 1U;
            after_swiglu = 0U;
            continue;
        }
        if (in->op == HEX2_OP_SWIGLU) {
            after_swiglu = HEX2_SWIGLU_MODE(in->flags) != HEX2_SWIGLU_SIGMOID_MUL;
            if (!after_swiglu) gate = ref_umax(gate, (in->n + 31U) & ~31U);
            continue;
        }
        if (in->op == HEX2_OP_RMSNORM && HEX2_NORM_SRC(in->flags) == HEX2_SLOT_Q) post = dim;
        if (in->op == HEX2_OP_RMSNORM || in->op == HEX2_OP_ATTENTION) { after_swiglu = 0U; continue; }
        if (in->op != HEX2_OP_MATMUL) continue;
        max_tile = ref_umax(max_tile, in->tile_bytes);
        if (hex2_is_native_hmx_fmt(in->fmt)) {
            has_native = 1U;
            const uint32_t s_id = HEX2_MM_SRC(in->flags);
            if (!(s_id == HEX2_SLOT_XNORM && after_swiglu))
                max_native_non_ffn_k = ref_umax(max_native_non_ffn_k, in->k);
        } else {
            has_fp16_mm = 1U;
            max_fp16_k = ref_umax(max_fp16_k, in->k);
        }
        if (role[pc] == REF_PF_FP32) {
            c_n = ref_umax(c_n, in->n);
            const uint32_t dst = HEX2_MM_DST(in->flags);
            if (dst == HEX2_SLOT_X && in->n > dim) return -1;
            if (dst == HEX2_SLOT_Q) {
                if (pc + 1U < n_inst && prog[pc + 1U].op == HEX2_OP_MATMUL && HEX2_MM_DST(prog[pc + 1U].flags) == HEX2_SLOT_K)
                    q_width = ref_umax(q_width, in->n);
                else q_alone = ref_umax(q_alone, in->n);
            }
            if (dst == HEX2_SLOT_K) k_width = ref_umax(k_width, in->n);
            if (dst == HEX2_SLOT_V) v_width = ref_umax(v_width, in->n);
        } else ffn_n = ref_umax(ffn_n, in->n);
    }
    memset(pl, 0, sizeof(*pl));
    if (mp * dim * 4U > HEX2_WORK_ROWS_BYTES) return -1;
    const uint32_t mt64 = (mp + 63U) / 64U;
    uint32_t off = base;
    pl->off_x = off; off += ref_align4k(mp * dim * 4U);
    const uint32_t u1 = off;
    pl->off_q = u1;
    pl->off_k = pl->off_q + ref_align4k(mp * q_width * 4U);
    pl->off_v = pl->off_k + ref_align4k(mp * k_width * 4U);
    uint32_t qkv_end = pl->off_v + ref_align4k(mp * v_width * 4U);
    qkv_end = ref_umax(qkv_end, pl->off_q + ref_align4k(mp * q_alone * 4U));
    pl->off_out = u1 + ref_align4k(mp * gate * 4U);
    qkv_end = ref_umax(qkv_end, pl->off_out + ref_align4k(mp * q_dim * 4U));
    pl->off_g = u1 + ref_align4k(mp * post * 4U);
    const uint32_t g_bytes = ref_align4k(mp * ffn_n * 2U);
    pl->off_u = pl->off_g + g_bytes;
    const uint32_t gu_end = pl->off_u + g_bytes;
    pl->off_c = ref_umax(qkv_end, pl->off_u);
    pl->off_kv = pl->off_c + ref_align4k(mp * c_n * 2U);
    const uint32_t act_base = ref_umax(gu_end, pl->off_kv);
    const int small = hdr->head_dim == 256U && usable <= 4194304U;
    const uint32_t base_tiles = small ? 8U : REF_PF_LT_BLK;
    const int full = (!small && kv_fmt == HEX2_KV_Q4_0) ||
        (usable > 4194304U && hex2_kv_layer_bytes_fmt(32U * base_tiles, kv_dim, kv_fmt) <= 600U * 1024U);
    const uint32_t mqt = q_dim / min_kv * (mp / 32U), nv = hdr->head_dim / 32U;
    const uint32_t att = mp * q_dim * 2U + (2U * nv + mqt) * base_tiles * HEX2_HMX_TILE_BYTES
                       + mqt * nv * 4096U + ref_align4k(mqt * 32U * 3U * sizeof(float));
    const uint32_t e_mm = has_fp16_mm ? (HEX2_TILE_ROWS * max_fp16_k * 2U) : (mt64 * 12288U);
    const uint32_t multi = mp * q_dim * 4U + ref_align4k(mp * hdr->n_heads * 2U * sizeof(float));
    const uint32_t e_min = ref_umax(ref_umax(e_mm, e_floor), ref_umax(att, multi) / 2U);
    const uint32_t granule = has_conv && usable <= 4194304U ? 32768U : 65536U;
    const uint32_t rs_hi = has_native ? 3U : REF_PF_RING_SLOTS;
    for (uint32_t rs = rs_hi, kv_slots = kv_staged ? 1U : 2U; rs >= REF_PF_RING_SLOTS; ) {
        const uint32_t kv_tiles = kv_slots == 1U || full ? base_tiles : base_tiles >> 1;
        off = act_base;
        if (!kv_staged)
            off = ref_umax(off, ref_align4k(pl->off_kv + kv_slots * hex2_kv_layer_bytes_fmt(32U * kv_tiles, kv_dim, kv_fmt)));
        pl->off_a = off; off += ref_align4k(mp * ref_umax(ref_umax(dim, q_dim), dn_val) * 2U);
        if (max_native_non_ffn_k) {
            pl->off_au8 = off;
            off += ref_align4k(mt64 * 64U * max_native_non_ffn_k);
        }
        pl->off_bias = off; off += 4096U;
        if (kv_staged) {
            pl->off_kv = off;
            off += hex2_kv_layer_bytes_fmt(hdr->max_seq, kv_dim, kv_fmt);
        }
        const uint32_t rem = off < usable ? usable - off : 0U;
        const uint32_t n_pass = (has_native && !has_fp16_mm) ? 2U : 1U;
        for (uint32_t pass = 0U; pass < n_pass; ++pass) {
            const uint32_t s_floor = (pass == 0U && has_native && !has_fp16_mm) ? ref_umax(max_tile, 512U * 1024U) : max_tile;
            for (uint32_t e = (rem / 2U) & ~(granule - 1U); e >= e_min && e >= 65536U; e -= granule) {
                uint32_t s = s_floor;
                if (has_fp16_mm) {
                    for (uint32_t pc = 0U; pc < n_inst; ++pc) {
                        const hex2_vm_inst_t *in = &prog[pc];
                        if (in->op != HEX2_OP_MATMUL || hex2_is_native_hmx_fmt(in->fmt)) continue;
                        uint32_t t = e / (HEX2_TILE_ROWS * in->k * 2U);
                        if (t > in->n / HEX2_TILE_ROWS) t = in->n / HEX2_TILE_ROWS;
                        s = ref_umax(s, t * in->tile_bytes);
                    }
                }
                const uint32_t e_gap = ((e & (e - 1U)) == 0U) ? 4096U : 0U;
                if (2U * e + e_gap > rem) continue;
                const uint32_t capacity = ((rem - 2U * e - e_gap) / rs) & ~4095U;
                if (capacity >= s) {
                    pl->mp = mp;
                    pl->kv_staged = kv_staged;
                    pl->kv_slots = kv_slots;
                    pl->kv_tiles = kv_tiles;
                    pl->att_tiles = base_tiles;
                    pl->e_bytes = e;
                    pl->ring_slots = rs;
                    pl->slot_bytes = has_native ? capacity : ref_align4k(s);
                    pl->off_e = off;
                    pl->off_ring = off + 2U * e + e_gap;
                    return 0;
                }
            }
        }
        if (kv_slots == 2U) kv_slots = 1U;
        else --rs;
    }
    return -1;
}

static int ref_build_chunks(const hex2_vm_inst_t *prog, uint32_t n_inst,
                            const uint64_t *arena_bytes, uint32_t n_arenas,
                            uint32_t slot_bytes, uint32_t e_bytes, uint32_t pf_mp, uint32_t native_only_e,
                            uint32_t n_workers, ref_chunk_t *chunks_out, uint32_t chunks_cap,
                            uint32_t *inst_chunk0_out, uint32_t *n_out) {
    const uint32_t mt64 = (pf_mp + 63U) / 64U;
    uint32_t c = 0U;
    for (uint32_t pc = 0U; pc < n_inst; ++pc) {
        if (inst_chunk0_out) inst_chunk0_out[pc] = c;
        const hex2_vm_inst_t *ins = &prog[pc];
        if (ins->op == HEX2_OP_ROUTER_TOPK) {
            const uint32_t nrows = ins->n;
            if (ins->arena >= n_arenas || !nrows || !ins->tile_bytes ||
                ins->w_off + (uint64_t)nrows * ins->tile_bytes > arena_bytes[ins->arena]) return -1;
            const uint32_t rpc = slot_bytes / ins->tile_bytes;
            if (rpc == 0U) return -1;
            for (uint32_t e0 = 0U; e0 < nrows; e0 += rpc, ++c) {
                if (!chunks_out) continue;
                if (c >= chunks_cap) return -1;
                const uint32_t ne = (nrows - e0 < rpc) ? (nrows - e0) : rpc;
                ref_chunk_t *ch = &chunks_out[c];
                ch->arena = ins->arena;
                ch->pad = 0U;
                ch->w_off = ins->w_off + (uint64_t)e0 * ins->tile_bytes;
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
        if (ins->arena >= n_arenas || !ins->n || !ins->k || (ins->k % 32U) ||
            (ins->n % trows) || !ins->tile_bytes || ins->w_off > arena_bytes[ins->arena] ||
            (uint64_t)ntiles * ins->tile_bytes > arena_bytes[ins->arena] - ins->w_off) return -1;
        if ((ins->flags & HEX2_MM_FWHT128) && (!is_native || (ins->k % 128U))) return -1;
        if (!is_native) {
            static const uint16_t sb_bytes[] = { 0U, 1152U, 1280U, 4736U, 6784U, 2176U };
            const uint32_t sbk = ins->fmt == HEX2_W4G32_Q4_K || ins->fmt == HEX2_W6G16_Q6_K ? 256U : 64U;
            if (ins->k % sbk || ins->tile_bytes != (uint64_t)(ins->k / sbk) * sb_bytes[ins->fmt]) return -1;
        }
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
        const uint32_t per = ref_pick_chunk_tiles(ntiles, tpc, use_e ? 1U : n_workers);
        for (uint32_t t0 = 0U; t0 < ntiles; t0 += per, ++c) {
            if (!chunks_out) continue;
            if (c >= chunks_cap) return -1;
            const uint32_t nt = (ntiles - t0 < per) ? (ntiles - t0) : per;
            ref_chunk_t *ch = &chunks_out[c];
            ch->arena = ins->arena;
            ch->pad = 0U;
            ch->w_off = ins->w_off + (uint64_t)t0 * ins->tile_bytes;
            ch->bytes = nt * ins->tile_bytes;
            ch->tile0 = t0;
            ch->ntiles = nt;
            ch->ksplit = is_native
                ? 1U
                : ref_pick_ksplit(nt, ins->k / ((ins->fmt == HEX2_W4G32_Q4_K || ins->fmt == HEX2_W6G16_Q6_K) ? 256U : 64U), n_workers);
        }
    }
    if (inst_chunk0_out) inst_chunk0_out[n_inst] = c;
    *n_out = c;
    return 0;
}

/* ============================================================================
 * Helpers & Model Program Builders
 * ============================================================================ */

static uint32_t g_checks = 0U;
static uint32_t g_mismatches = 0U;

#define CHECK_EQ(tag, got, exp) do { \
    const long long actual_ = (got), expected_ = (exp); \
    g_checks++; \
    if (actual_ != expected_) { \
        printf("MISMATCH [%s] %s: got=%lld exp=%lld\n", (tag), #got, actual_, expected_); \
        g_mismatches++; \
    } \
} while (0)

static hex2_vm_inst_t mk_ins(uint16_t op, uint16_t fmt, uint16_t flags,
                             uint32_t n, uint32_t k, uint64_t w_off, uint32_t tb, uint32_t arena) {
    hex2_vm_inst_t ins;
    memset(&ins, 0, sizeof(ins));
    ins.op = op;
    ins.fmt = fmt;
    ins.flags = flags;
    ins.n = n;
    ins.k = k;
    ins.w_off = w_off;
    ins.tile_bytes = tb;
    ins.arena = arena;
    return ins;
}

static uint16_t mmf(uint32_t src, uint32_t dst, uint32_t extra) {
    return (uint16_t)((src & 0xFU) | ((dst & 0xFU) << 4) | extra);
}

static uint32_t tb_q4_0(uint32_t k) { return (k / 64U) * 1152U; }
static uint32_t tb_q4_1(uint32_t k) { return (k / 64U) * 1280U; }
static uint32_t tb_q4_k(uint32_t k) { return (k / 256U) * 4736U; }
static uint32_t tb_q6_k(uint32_t k) { return (k / 256U) * 6784U; }
static uint32_t tb_q8_0(uint32_t k) { return (k / 64U) * 2176U; }
static uint32_t tb_n2x(uint32_t k)  { return 32U * k + 1024U; }
static uint32_t tb_sc(uint32_t k)   { return 16U * k + 384U; }

static void verify_layout(const char *name, const uint32_t *widths, uint32_t base, uint32_t heads, uint32_t kvb) {
    static const uint32_t m_opts[] = { 16U, 8U, 4U, 1U, 3U, 15U };
    for (uint32_t i = 0; i < COUNT(m_opts); ++i) {
        const uint32_t m = m_opts[i];
        CHECK_EQ(name, hex2_blood_layout_bytes(widths, HEX2_N_SLOTS, base, heads, m, kvb),
                 ref_layout_bytes(widths, base, heads, m, kvb));
    }
}

static void verify_layout_edges(void) {
    uint32_t widths[HEX2_N_SLOTS + 1U] = { 1024U, 10752U, 6144U, 2048U, 32U, 1536U, 0U };
    verify_layout("mixed widths", widths, 4096U, 48U, 0U);
    verify_layout("mixed widths + KV", widths, 4096U * 17U, 48U, 552960U);
    widths[0] = 1025U;
    widths[4] = 0U;
    verify_layout("page boundaries", widths, 0U, 65U, 1U);

    /* Invalid sizes must not wrap around to an apparently usable VTCM layout. */
    CHECK_EQ("missing slot", hex2_blood_layout_bytes(widths, HEX2_N_SLOTS - 1U, 0, 1, 1, 0), UINT32_MAX);
    CHECK_EQ("extra slot", hex2_blood_layout_bytes(widths, COUNT(widths), 0, 1, 1, 0), UINT32_MAX);
    CHECK_EQ("empty widths", hex2_blood_layout_bytes(NULL, 0, 0, 1, 1, 0), UINT32_MAX);
    CHECK_EQ("base + KV", hex2_blood_layout_bytes(widths, HEX2_N_SLOTS, 4096, 1, 1, UINT32_MAX), UINT32_MAX);
    CHECK_EQ("sum of slots", hex2_blood_layout_bytes(widths, HEX2_N_SLOTS, 0xffff0000U, 1, 1, 0), UINT32_MAX);
    CHECK_EQ("head product", hex2_blood_layout_bytes(widths, HEX2_N_SLOTS, 0, 1U << 28, 2, 0), UINT32_MAX);
    CHECK_EQ("head alignment", hex2_blood_layout_bytes(widths, HEX2_N_SLOTS, 0, 0x1fffffffU, 1, 0), UINT32_MAX);
    widths[HEX2_SLOT_OUT] = 0x3fffffffU;
    CHECK_EQ("slot alignment", hex2_blood_layout_bytes(widths, HEX2_N_SLOTS, 0, 1, 1, 0), UINT32_MAX);
    widths[HEX2_SLOT_OUT] = 1U << 28;
    CHECK_EQ("slot product", hex2_blood_layout_bytes(widths, HEX2_N_SLOTS, 0, 1, 4, 0), UINT32_MAX);
}

enum { MAX_INST = 64, MAX_CHUNKS = 2048 };

static int verify_roles(const char *name, const hex2_vm_inst_t *prog, uint32_t n,
                        uint8_t *role_ref, uint8_t *role_blood) {
    memset(role_ref, 0xa5, n);
    memset(role_blood, 0x5a, n);
    const int r = ref_pf_roles(prog, n, role_ref);
    const int b = hex2_blood_pf_roles((const blood_dsp_vm_core_Hex2VmInst *)prog, n, role_blood, n);
    CHECK_EQ(name, b, r);
    if (r == 0) CHECK_EQ(name, memcmp(role_blood, role_ref, n), 0);
    return r;
}

static void expect_roles(const char *name, const hex2_vm_inst_t *prog, uint32_t n, int expected) {
    uint8_t role_ref[MAX_INST], role_blood[MAX_INST];
    CHECK_EQ(name, verify_roles(name, prog, n, role_ref, role_blood), expected);
}

static void verify_chunks(const char *name, const hex2_vm_inst_t *prog, uint32_t n_inst,
                          const uint64_t *arenas, uint32_t n_arenas, uint32_t slot, uint32_t e,
                          uint32_t mp, uint32_t native_only_e, int expected) {
    const blood_dsp_vm_core_Hex2VmInst *bprog = (const blood_dsp_vm_core_Hex2VmInst *)prog;
    static ref_chunk_t ch_r[MAX_CHUNKS], ch_b[MAX_CHUNKS];
    uint32_t i0_r[MAX_INST + 1], i0_b[MAX_INST + 1];
    for (uint32_t workers = 2; workers <= 8; workers += 2) {
        uint32_t nr = 0xdeadbeefU, nb = 0xcafebabeU;
        const int r1 = ref_build_chunks(prog, n_inst, arenas, n_arenas, slot, e, mp, native_only_e, workers,
                                        NULL, 0, NULL, &nr);
        const int b1 = hex2_blood_build_chunks(bprog, n_inst, arenas, n_arenas, slot, e, mp, native_only_e, workers,
                                               NULL, 0, NULL, 0, &nb);
        CHECK_EQ(name, b1, r1);
        CHECK_EQ(name, b1, expected);
        if (r1 != 0) continue;
        CHECK_EQ(name, nb, nr);
        CHECK_EQ(name, nr <= MAX_CHUNKS && n_inst <= MAX_INST, 1);
        if (nr > MAX_CHUNKS || n_inst > MAX_INST) return;

        const uint32_t cap = nr ? nr : 1U;
        memset(ch_b, 0xa5, cap * sizeof(*ch_b));
        memset(i0_b, 0xa5, (n_inst + 1U) * sizeof(*i0_b));
        uint32_t nr_fill = 0, nb_fill = UINT32_MAX;
        const int r2 = ref_build_chunks(prog, n_inst, arenas, n_arenas, slot, e, mp, native_only_e, workers,
                                        ch_r, cap, i0_r, &nr_fill);
        const int b2 = hex2_blood_build_chunks(bprog, n_inst, arenas, n_arenas, slot, e, mp, native_only_e, workers,
                                               ch_b, cap, i0_b, n_inst + 1U, &nb_fill);
        CHECK_EQ(name, b2, r2);
        CHECK_EQ(name, r2, 0);
        CHECK_EQ(name, nr_fill, nr);
        CHECK_EQ(name, nb_fill, nr_fill);
        CHECK_EQ(name, memcmp(i0_b, i0_r, (n_inst + 1U) * sizeof(*i0_r)), 0);
        CHECK_EQ(name, memcmp(ch_b, ch_r, nr * sizeof(*ch_r)), 0);
    }
}

static void verify_program(const char *name, const hex2_header_t *hdr,
                           const hex2_vm_inst_t *prog, uint32_t n_inst,
                           const uint64_t *arenas, uint32_t n_arenas,
                           uint32_t sram_pin, uint32_t usable, uint32_t native_only_e_enc) {
    const blood_dsp_vm_core_Hex2Header *bhdr = (const blood_dsp_vm_core_Hex2Header *)hdr;
    const blood_dsp_vm_core_Hex2VmInst *bprog = (const blood_dsp_vm_core_Hex2VmInst *)prog;
    const uint32_t q_dim = hdr->n_heads * hdr->head_dim;
    const uint32_t kv_dim = hdr->n_kv_heads * hdr->head_dim;
    const uint32_t kv_fmt = HEX2_HDR_KV_FMT(hdr->runtime_flags);
    const uint32_t widths[HEX2_N_SLOTS] = {
        hdr->dim, ref_umax(hdr->dim, hdr->ffn_dim), ref_umax(q_dim, hdr->ffn_dim),
        ref_umax(kv_dim, hdr->ffn_dim), kv_dim, q_dim
    };
    const uint32_t base = ref_align4k(sram_pin) + 4096U;
    verify_layout(name, widths, base, hdr->n_heads, 2U * hex2_kv_layer_bytes_fmt(128U, kv_dim, kv_fmt));
    verify_layout(name, widths, base, hdr->n_heads, hex2_kv_layer_bytes_fmt(hdr->max_seq, kv_dim, kv_fmt));
    verify_chunks(name, prog, n_inst, arenas, n_arenas, 1048576U, 0, 0, 0, 0);
    if (native_only_e_enc)
        verify_chunks(name, prog, n_inst, arenas, n_arenas, 524288U, 262144U, 64, 1, 0);

    uint8_t role_ref[MAX_INST], role_blood[MAX_INST];
    if (n_inst > MAX_INST || verify_roles(name, prog, n_inst, role_ref, role_blood) != 0) return;
    static const uint32_t opts[][3] = {
        { 64U, 1U, 1048576U }, { 64U, 0U, 0U }, { 32U, 1U, 1048576U }, { 32U, 0U, 0U },
        { 32U, 1U, 0U }, { 64U, 0U, 1048576U },
    };
    for (uint32_t i = 0U; i < COUNT(opts); ++i) {
        const uint32_t mp = opts[i][0], staged = opts[i][1], floor = opts[i][2];
        ref_pf_plan_t trial;
        blood_dsp_vm_core_Hex2PfPlan b;
        memset(&trial, 0x5a, sizeof(trial));
        memset(&b, 0x5a, sizeof(b));
        const int pr = ref_pf_plan(hdr, prog, n_inst, role_ref, base, usable, mp, staged, floor, &trial);
        /* The reference uses its output as scratch. On rejection Blood must clear
         * the entire plan, never publish scratch offsets or a previous mp. */
        const ref_pf_plan_t r = pr == 0 ? trial : (ref_pf_plan_t){0};
        const int pb = hex2_blood_pf_plan(bhdr, bprog, n_inst, role_blood, n_inst, base, usable, mp, staged, floor, &b);
        CHECK_EQ(name, pb, pr);
        /* Check the complete ABI image even when the planner runs out of space. */
        CHECK_EQ(name, memcmp(&b, &r, sizeof(r)), 0);
#define CHECK_FIELD(field) CHECK_EQ(name, b.field, r.field)
        CHECK_FIELD(mp); CHECK_FIELD(kv_staged); CHECK_FIELD(kv_slots); CHECK_FIELD(kv_tiles);
        CHECK_FIELD(att_tiles); CHECK_FIELD(e_bytes); CHECK_FIELD(slot_bytes); CHECK_FIELD(ring_slots);
        CHECK_FIELD(off_x); CHECK_FIELD(off_q); CHECK_FIELD(off_k); CHECK_FIELD(off_v); CHECK_FIELD(off_out);
        CHECK_FIELD(off_g); CHECK_FIELD(off_u); CHECK_FIELD(off_a); CHECK_FIELD(off_au8); CHECK_FIELD(off_c);
        CHECK_FIELD(off_bias); CHECK_FIELD(off_kv); CHECK_FIELD(off_e); CHECK_FIELD(off_ring);
#undef CHECK_FIELD
        if (pr == 0)
            verify_chunks(name, prog, n_inst, arenas, n_arenas, r.slot_bytes, r.e_bytes, r.mp, native_only_e_enc, 0);
    }
}

int main(void) {
    for (uint32_t workers = 2U; workers <= 8U; workers += 2U) {
        for (uint32_t nt = 0U; nt < 16U; ++nt) {
            for (uint32_t nsb = 0U; nsb < 64U; ++nsb) {
                CHECK_EQ("pick_ksplit", hex2_blood_pick_ksplit(nt, nsb, workers), ref_pick_ksplit(nt, nsb, workers));
            }
        }
        for (uint32_t nt = 0U; nt <= 96U; ++nt) {
            for (uint32_t tpc = 0U; tpc <= 33U; ++tpc) {
                CHECK_EQ("pick_chunk_tiles", hex2_blood_pick_chunk_tiles(nt, tpc, workers),
                         ref_pick_chunk_tiles(nt, tpc, workers));
            }
        }
    }
    verify_layout_edges();

    const uint64_t arenas[2] = { 256ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL };

    /* 2. Llama-3.2-1B (HVX Q4_0 + Q4_K + Q6_K, FP16 HMX prefill, Q8_0 KV) */
    {
        hex2_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 16; hdr.dim = 2048; hdr.ffn_dim = 8192;
        hdr.n_heads = 32; hdr.n_kv_heads = 8; hdr.head_dim = 64;
        hdr.max_seq = 4096; hdr.runtime_flags = HEX2_KV_Q8_0;
        const hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM,   0, 0, 2048, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4G32_Q4_0, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 2048, 2048, 0,         tb_q4_0(2048), 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4G32_Q4_0, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0),  512, 2048, 4000000,   tb_q4_0(2048), 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W6G16_Q6_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_V, 0),  512, 2048, 6000000,   tb_q6_k(2048), 0),
            mk_ins(HEX2_OP_ATTENTION, 0, 0, 2048, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_OUT,   HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 2048, 2048, 10000000, tb_q4_k(2048), 0),
            mk_ins(HEX2_OP_RMSNORM,   0, 0, 2048, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 8192, 2048, 20000000,  tb_q4_k(2048), 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0), 8192, 2048, 40000000,  tb_q4_k(2048), 0),
            mk_ins(HEX2_OP_SWIGLU,    0, 0, 8192, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W6G16_Q6_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 2048, 8192, 60000000, tb_q6_k(8192), 1),
        };
        verify_program("Llama-1B", &hdr, prog, (uint32_t)(sizeof(prog) / sizeof(prog[0])), arenas, 2U, 65536U, 8U * 1024U * 1024U, 0U);
    }

    /* 3. Qwen3-8B (HVX FP16 path, Q4_0 KV + CPU_EXPORT/CPU_ADD split) */
    {
        hex2_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 36; hdr.dim = 4096; hdr.ffn_dim = 12288;
        hdr.n_heads = 32; hdr.n_kv_heads = 8; hdr.head_dim = 128;
        hdr.max_seq = 4096; hdr.runtime_flags = HEX2_KV_Q4_0;
        const hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM,    0, 0, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 4096, 4096, 0,         tb_q4_k(4096), 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0), 1024, 4096, 12000000,  tb_q4_k(4096), 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W8G32_Q8_0, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_V, 0), 1024, 4096, 16000000,  tb_q8_0(4096), 0),
            mk_ins(HEX2_OP_ATTENTION,  0, HEX2_ATT_QK_NORM | HEX2_ATT_NEOX, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_OUT,   HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 4096, 4096, 24000000, tb_q4_k(4096), 0),
            mk_ins(HEX2_OP_RMSNORM,    0, 0, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_CPU_EXPORT, 0, HEX2_SLOT_XNORM, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 12288, 4096, 36000000, tb_q4_k(4096), 1),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0), 12288, 4096, 72000000, tb_q4_k(4096), 1),
            mk_ins(HEX2_OP_SWIGLU,     0, 0, 12288, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 4096, 12288, 108000000, tb_q4_k(12288), 1),
            mk_ins(HEX2_OP_CPU_ADD,    0, mmf(0, HEX2_SLOT_X, 0), 4096, 0, 0, 0, 0),
        };
        verify_program("Qwen3-8B-HVX", &hdr, prog, (uint32_t)(sizeof(prog) / sizeof(prog[0])), arenas, 2U, 131072U, 8U * 1024U * 1024U, 0U);
    }

    /* 4. Qwen3-8B (Native HMX N2X + SC + FWHT128, 3-slot ring, off_au8, bank-alias gap) */
    {
        hex2_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 36; hdr.dim = 4096; hdr.ffn_dim = 12288;
        hdr.n_heads = 32; hdr.n_kv_heads = 8; hdr.head_dim = 128;
        hdr.max_seq = 4096; hdr.runtime_flags = HEX2_KV_Q4_0;
        const hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM,   0, 0, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, HEX2_MM_FWHT128), 4096, 4096, 0,        tb_n2x(4096), 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, HEX2_MM_FWHT128), 1024, 4096, 10000000, tb_n2x(4096), 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_V, HEX2_MM_FWHT128), 1024, 4096, 14000000, tb_n2x(4096), 0),
            mk_ins(HEX2_OP_ATTENTION, 0, HEX2_ATT_QK_NORM | HEX2_ATT_NEOX, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_OUT,   HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 4096, 4096, 18000000, tb_n2x(4096), 0),
            mk_ins(HEX2_OP_RMSNORM,   0, 0, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W2_HMX_SC,  mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 12288, 4096, 0,        tb_sc(4096), 1),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W2_HMX_SC,  mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0), 12288, 4096, 20000000, tb_sc(4096), 1),
            mk_ins(HEX2_OP_SWIGLU,    0, 0, 12288, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W2_HMX_SC,  mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST | HEX2_MM_FWHT128), 4096, 12288, 40000000, tb_sc(12288), 1),
        };
        verify_program("Qwen3-8B-HMX-N2X-SC", &hdr, prog, (uint32_t)(sizeof(prog) / sizeof(prog[0])), arenas, 2U, 131072U, 8U * 1024U * 1024U, 0U);
    }

    /* 5. Qwen3-8B Hybrid (FP16 Q4_K attn + Native N2X FFN) */
    {
        hex2_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 36; hdr.dim = 4096; hdr.ffn_dim = 12288;
        hdr.n_heads = 32; hdr.n_kv_heads = 8; hdr.head_dim = 128;
        hdr.max_seq = 4096; hdr.runtime_flags = HEX2_KV_Q4_0;
        const hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM,   0, 0, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 4096, 4096, 0,        tb_q4_k(4096), 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_X,     HEX2_SLOT_K, 0), 1024, 4096, 10000000, tb_n2x(4096),  0),
            mk_ins(HEX2_OP_ATTENTION, 0, 0, 4096, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 12288, 4096, 0,       tb_n2x(4096),  1),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0), 12288, 4096, 30000000,tb_n2x(4096),  1),
            mk_ins(HEX2_OP_SWIGLU,    0, 0, 12288, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,    HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 4096, 12288, 60000000, tb_n2x(12288), 1),
        };
        verify_program("Qwen3-8B-Hybrid", &hdr, prog, (uint32_t)(sizeof(prog) / sizeof(prog[0])), arenas, 2U, 131072U, 8U * 1024U * 1024U, 0U);
    }

    /* 6. Cohere ASR v2 Encoder (Hybrid Q8_0 + N2X + SC with native_only_e=1, CONV_DW, CROSS_ATTN) */
    {
        hex2_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 24; hdr.dim = 1024; hdr.ffn_dim = 4096;
        hdr.n_heads = 16; hdr.n_kv_heads = 8; hdr.head_dim = 64;
        hdr.max_seq = 2048; hdr.runtime_flags = HEX2_KV_Q8_0 | HEX2_HDR_ASR;
        const hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM,    0, HEX2_NORM_LAYERNORM, 1024, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, HEX2_MM_BIAS), 1024, 1024, 0,       tb_n2x(1024), 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, HEX2_MM_BIAS),  512, 1024, 1000000, tb_n2x(1024), 0),
            mk_ins(HEX2_OP_ATTENTION,  0, HEX2_ATT_BIDIR | HEX2_ATT_QK_NORM | HEX2_ATT_NEOX, 1024, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W8G32_Q8_0, mmf(HEX2_SLOT_OUT,   HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 1024, 1024, 2000000, tb_q8_0(1024), 0),
            mk_ins(HEX2_OP_CONV_DW,    0, HEX2_CONV_SILU, 1024, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W2_HMX_SC,  mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, HEX2_MM_FWHT128), 4096, 1024, 4000000, tb_sc(1024), 0),
            mk_ins(HEX2_OP_MATMUL,     HEX2_W2_HMX_SC,  mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 1024, 4096, 6000000, tb_sc(4096), 0),
            mk_ins(HEX2_OP_CROSS_ATTN, 0, HEX2_XATTN_WRITE_KV, 512, 0, 0, 0, 0),
        };
        verify_program("Cohere-ASR-v2", &hdr, prog, (uint32_t)(sizeof(prog) / sizeof(prog[0])), arenas, 2U, 131072U, 8U * 1024U * 1024U, 1U);
    }

    /* 7. Sparse MoE (ROUTER_TOPK + EXPERT_FFN) */
    {
        hex2_header_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = HEX2_MAGIC; hdr.version = HEX2_VERSION;
        hdr.n_layers = 48; hdr.dim = 2048; hdr.ffn_dim = 768;
        hdr.n_heads = 32; hdr.n_kv_heads = 4; hdr.head_dim = 128;
        hdr.max_seq = 4096; hdr.runtime_flags = HEX2_KV_Q8_0 | HEX2_HDR_MOE;
        const hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM,     0, 0, 2048, 0, 0, 0, 0),
            mk_ins(HEX2_OP_ROUTER_TOPK, HEX2_W_FP32, 0, 128, 2048, 0, 8192U, 0),
            mk_ins(HEX2_OP_EXPERT_FFN,  0, 0, 768, 2048, 0, 0, 0),
        };
        verify_program("MoE-128E", &hdr, prog, (uint32_t)(sizeof(prog) / sizeof(prog[0])), arenas, 2U, 65536U, 8U * 1024U * 1024U, 0U);
    }

    /* 8. ShortConv's three-way projection uses Q alone. Both a residual
     * output and Q -> post-norm are legal; only the latter reserves Q with G/U. */
    {
        const hex2_header_t hdr = {
            .dim = 1536, .ffn_dim = 10752, .n_heads = 12, .n_kv_heads = 2,
            .head_dim = 128, .max_seq = 257, .runtime_flags = HEX2_KV_Q8_0
        };
        const uint16_t xn_q = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0);
        const uint16_t post = (HEX2_SLOT_Q << 4) | HEX2_NORM_ADD_TO_X | HEX2_NORM_POST_EPS;
        hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM, 0, 0, 1536, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, xn_q | HEX2_MM_FWHT128, 4608, 1536, 0, tb_sc(1536), 0),
            mk_ins(HEX2_OP_SHORTCONV, 0, 0, 1536, 3, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4_HMX_N2X, xn_q, 1536, 1536, 2097152, tb_n2x(1536), 0),
            mk_ins(HEX2_OP_RMSNORM, 0, post, 1536, 0, 0, 0, 0),
            mk_ins(HEX2_OP_RMSNORM, 0, 0, 1536, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_1, xn_q, 10752, 1536, 0, tb_q4_1(1536), 1),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0), 10752, 1536, 12582912, tb_q4_k(1536), 1),
            mk_ins(HEX2_OP_SWIGLU, 0, HEX2_SWIGLU_GEGLU, 10752, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_K, xn_q, 1536, 10752, 25165824, tb_q4_k(10752), 1),
            mk_ins(HEX2_OP_RMSNORM, 0, post, 1536, 0, 0, 0, 0),
        };
        verify_program("ShortConv post-norm", &hdr, prog, COUNT(prog), arenas, 2, 65537, 4194304, 0);
        verify_program("ShortConv post-norm large", &hdr, prog, COUNT(prog), arenas, 2, 65537, 8388608, 0);
        prog[3].flags = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST);
        verify_program("ShortConv residual", &hdr, prog, 4, arenas, 2, 65537, 4194304, 0);
        expect_roles("ShortConv missing input", &prog[2], 2, -1);
        expect_roles("ShortConv missing output", prog, 3, -1);
        prog[3].flags = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, 0);
        expect_roles("ShortConv overwrites X", prog, 4, -1);
        prog[3].flags = xn_q | HEX2_MM_ADD_TO_DST;
        expect_roles("ShortConv accumulates Q", prog, 4, -1);
        prog[3].flags = mmf(HEX2_SLOT_OUT, HEX2_SLOT_Q, 0);
        expect_roles("ShortConv output source", prog, 4, -1);
        prog[3].flags = xn_q;
        prog[1].n -= 64;
        expect_roles("ShortConv partial projection", prog, 4, -1);
        prog[1].n += 64;
        prog[1].flags = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0);
        expect_roles("ShortConv wrong input slot", prog, 4, -1);

        hex2_vm_inst_t *ffn = &prog[6];
        expect_roles("GEGLU", ffn, 3, 0);
        ffn[0].flags |= HEX2_MM_BIAS;
        expect_roles("gate bias", ffn, 3, -1);
        ffn[0].flags = xn_q;
        ffn[1].flags |= HEX2_MM_ADD_TO_DST;
        expect_roles("up residual", ffn, 3, -1);
        ffn[1].flags = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0);
        ffn[2].flags = HEX2_SWIGLU_SIGMOID_MUL;
        expect_roles("gate/up cannot feed sigmoid", ffn, 3, -1);
        ffn[2].flags = 0;
        ffn[1].k -= 256;
        expect_roles("gate/up unequal K", ffn, 3, -1);
    }

    /* 9. DeltaNet's Q/K/V slots hold conv, value and padded beta/alpha
     * respectively. The value activation outgrows both dim and q_dim. */
    {
        const hex2_header_t hdr = {
            .dim = 1024, .n_heads = 8, .n_kv_heads = 2, .head_dim = 128,
            .max_seq = 1025, .runtime_flags = HEX2_KV_Q4_0 | HEX2_HDR_SRAM_STREAM
        };
        const uint32_t conv = HEX2_DELTANET_CONV_DIM(16, 8, 128);
        const uint32_t ba = HEX2_DELTANET_BA_STRIDE(16);
        const hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM, 0, 0, 1024, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), conv, 1024, 0, tb_sc(1024), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_1, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0), 2048, 1024, 2097152, tb_q4_1(1024), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W8G32_Q8_0, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_V, 0), ba, 1024, 4194304, tb_q8_0(1024), 0),
            mk_ins(HEX2_OP_DELTANET, (16U << 8) | 8U, 0, 2048, 4, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 1024, 2048, 0, tb_sc(2048), 1),
        };
        verify_program("DeltaNet compact", &hdr, prog, COUNT(prog), arenas, 2, 196608, 4194304, 0);
        verify_program("DeltaNet staged", &hdr, prog, COUNT(prog), arenas, 2, 196608, 8388608, 0);

        /* The 48 beta/alpha pairs need 96 channels, wider than the 64-channel KV row. */
        const hex2_header_t narrow = {
            .dim = 1024, .n_heads = 16, .n_kv_heads = 1, .head_dim = 64,
            .max_seq = 4096, .runtime_flags = HEX2_KV_Q8_0
        };
        const hex2_vm_inst_t wide_v[] = {
            prog[0],
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, mmf(1, 2, 0), HEX2_DELTANET_CONV_DIM(48, 8, 64), 1024, 0, tb_sc(1024), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_1, mmf(1, 3, 0), 3072, 1024, 2097152, tb_q4_1(1024), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W8G32_Q8_0, mmf(1, 4, 0), HEX2_DELTANET_BA_STRIDE(48), 1024, 4194304, tb_q8_0(1024), 0),
            mk_ins(HEX2_OP_DELTANET, (48U << 8) | 8U, 0, 3072, 4, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, mmf(1, 0, HEX2_MM_ADD_TO_DST), 1024, 3072, 0, tb_sc(3072), 1),
        };
        verify_program("DeltaNet wide V", &narrow, wide_v, COUNT(wide_v), arenas, 2, 196608, 8388608, 0);
    }

    /* 10. Head gates pad to 32; elementwise gates need q_dim live next to OUT.
     * A narrower attention layer raises the transpose/scores scratch minimum. */
    {
        hex2_header_t hdr = {
            .dim = 2048, .n_heads = 8, .n_kv_heads = 4, .head_dim = 256,
            .max_seq = 513, .runtime_flags = HEX2_KV_Q8_0
        };
        hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM, 0, 0, 2048, 0, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 2048, 2048, 0, tb_q4_k(2048), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0), 512, 2048, 4194304, tb_q4_k(2048), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_K, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_V, 0), 512, 2048, 5242880, tb_q4_k(2048), 0),
            mk_ins(HEX2_OP_ATTENTION, 0, HEX2_ATT_SWA, 2048, 512, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W8G32_Q8_0, mmf(HEX2_SLOT_XNORM, HEX2_SLOT_Q, 0), 32, 2048, 6291456, tb_q8_0(2048), 0),
            mk_ins(HEX2_OP_SWIGLU, 0, HEX2_SWIGLU_SIGMOID_MUL, 8, 256, 0, 0, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, mmf(HEX2_SLOT_OUT, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST), 2048, 2048, 0, tb_sc(2048), 1),
        };
        verify_program("head gates small Q8", &hdr, prog, COUNT(prog), arenas, 2, 0, 4194304, 0);
        verify_program("head gates large Q8", &hdr, prog, COUNT(prog), arenas, 2, 0, 8388608, 0);
        hdr.runtime_flags = HEX2_KV_Q4_0;
        verify_program("head gates small Q4", &hdr, prog, COUNT(prog), arenas, 2, 0, 4194304, 0);
        verify_program("head gates full Q4", &hdr, prog, COUNT(prog), arenas, 2, 0, 4198400, 0);
        prog[5].n = 2048;
        expect_roles("gate padding mismatch", prog, COUNT(prog), -1);
        prog[6].n = 2048;
        prog[6].k = 0;
        verify_program("elementwise gates", &hdr, prog, COUNT(prog), arenas, 2, 0, 8388608, 0);
        expect_roles("gate without attention", &prog[5], 2, -1);
        prog[5].flags = mmf(HEX2_SLOT_OUT, HEX2_SLOT_Q, 0);
        expect_roles("gate wrong source", prog, COUNT(prog), -1);
        prog[5].flags = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_K, 0);
        expect_roles("gate wrong destination", prog, COUNT(prog), -1);
    }

    /* 11. At M=32 the 256 KiB expansion buffers require a 4 KiB bank gap.
     * Decrease free space through a single KV window, then a two-slot ring. */
    {
        const hex2_header_t hdr = {
            .dim = 1024, .n_heads = 8, .n_kv_heads = 4, .head_dim = 128,
            .max_seq = 4096, .runtime_flags = HEX2_KV_Q4_0
        };
        hex2_vm_inst_t proj = mk_ins(HEX2_OP_MATMUL, HEX2_W4_HMX_N2X, mmf(HEX2_SLOT_X, HEX2_SLOT_Q, 0),
                                     1024, 1024, 0, tb_n2x(1024), 0);
        const uint32_t budgets_kib[] = { 1784, 1496, 1460, 1456 };
        for (uint32_t i = 0; i < COUNT(budgets_kib); ++i)
            verify_program("window/ring fallback", &hdr, &proj, 1, arenas, 2, 0, budgets_kib[i] * 1024U, 0);
        proj.flags = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_X, HEX2_MM_ADD_TO_DST);
        proj.n += 64;
        verify_program("oversized residual", &hdr, &proj, 1, arenas, 2, 0, 8388608, 0);
        hex2_header_t wide = hdr;
        wide.dim = 8256;
        proj.n = wide.dim;
        verify_program("workspace row limit", &wide, &proj, 1, arenas, 2, 0, 8388608, 0);
    }

    /* 12. Role checks are independent of weight validity. */
    {
        hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_RMSNORM, 0, HEX2_NORM_LAYERNORM, 1024, 0, 0, 0, 0),
            mk_ins(HEX2_OP_CPU_EXPORT, 0, HEX2_SLOT_XNORM, 1024, 0, 0, 0, 0),
        };
        expect_roles("export after norm", prog, 2, 0);
        expect_roles("export first", prog + 1, 1, -1);
        prog[0].flags = HEX2_NORM_INPLACE;
        expect_roles("export after inplace", prog, 2, -1);
        prog[0].flags = HEX2_NORM_ADD_TO_X;
        expect_roles("export after residual", prog, 2, -1);
        prog[0].flags = HEX2_SLOT_K << 4;
        expect_roles("norm from K", prog, 1, -1);
        prog[0] = mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, mmf(HEX2_SLOT_X, HEX2_SLOT_Q, 0), 64, 128, 0, tb_sc(128), 0);
        expect_roles("native C from X", prog, 1, 0);
        prog[0].fmt = HEX2_W4G32_Q4_0;
        expect_roles("HVX from X", prog, 1, -1);
        prog[0].flags = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_OUT, 0);
        expect_roles("matmul into OUT", prog, 1, -1);
        prog[0].flags = mmf(HEX2_SLOT_XNORM, HEX2_SLOT_XNORM, 0);
        expect_roles("matmul into XNORM", prog, 1, -1);
        const uint16_t rejected[] = { HEX2_OP_EXPERT_FFN, HEX2_OP_REL_POS_ATTN, HEX2_OP_CONV_DW, HEX2_OP_CROSS_ATTN };
        for (uint32_t i = 0; i < COUNT(rejected); ++i) {
            prog[0].op = rejected[i];
            expect_roles("HVX only", prog, 1, -1);
        }
    }

    /* 13. Non-aligned worker groups, exact arena ends and expansion limits. */
    {
        const hex2_vm_inst_t prog[] = {
            mk_ins(HEX2_OP_ROUTER_TOPK, HEX2_W_FP32, 0, 137, 1024, 4096, 4096, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_1, mmf(1, 2, 0), 37 * 32, 256, 0, tb_q4_1(256), 1),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, mmf(1, 3, 0), 13 * 64, 256, arenas[1] - 13 * tb_sc(256), tb_sc(256), 1),
        };
        verify_chunks("uneven groups", prog, COUNT(prog), arenas, 2, 11 * tb_q4_1(256), 0, 0, 0, 0);
        verify_chunks("native only E", prog, COUNT(prog), arenas, 2, 65536, 12288, 64, 1, 0);
        verify_chunks("short native E", prog, COUNT(prog), arenas, 2, 65536, 12287, 64, 1, -1);
        verify_chunks("short FP16 E", prog, COUNT(prog), arenas, 2, 65536, 16383, 64, 0, -1);
        verify_chunks("two native blocks", prog, COUNT(prog), arenas, 2, 65536, 24576, 128, 0, 0);
        verify_chunks("short slot", prog + 1, 1, arenas, 2, tb_q4_1(256) - 1, 0, 0, 0, -1);

        /* Offsets are 64-bit even though the simulator itself is ILP32. */
        const uint64_t large_arena = (1ULL << 32) + 12U * tb_q4_1(256);
        hex2_vm_inst_t crossing = prog[1];
        crossing.arena = 0;
        crossing.w_off = large_arena - 37U * crossing.tile_bytes;
        verify_chunks("64-bit offset", &crossing, 1, &large_arena, 1, 7U * crossing.tile_bytes, 0, 0, 0, 0);
        ++crossing.w_off;
        verify_chunks("64-bit overrun", &crossing, 1, &large_arena, 1, 7U * crossing.tile_bytes, 0, 0, 0, -1);

        ref_chunk_t chunks[2];
        uint32_t i0[2], total;
        const blood_dsp_vm_core_Hex2VmInst *ins = (const blood_dsp_vm_core_Hex2VmInst *)&prog[2];
        CHECK_EQ("short chunks", hex2_blood_build_chunks(ins, 1, arenas, 2, 7 * tb_sc(256), 0, 0, 0, 6,
                                                          chunks, 1, i0, 2, &total), -1);
        CHECK_EQ("short index", hex2_blood_build_chunks(ins, 1, arenas, 2, 7 * tb_sc(256), 0, 0, 0, 6,
                                                        chunks, 2, i0, 1, &total), -1);
    }

    /* 14. Invalid format, shape, superblock stride, FWHT and byte spans. */
    {
        const hex2_vm_inst_t bad_cases[] = {
            mk_ins(HEX2_OP_MATMUL, HEX2_W_FP16,     mmf(1, 2, 0), 64, 128, 0, 8192, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4_HMX_N2X, mmf(1, 2, 0), 64, 128, 0, 4096, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_SC,  mmf(1, 2, 0), 64, 128, 0, 2048, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_0, mmf(1, 2, HEX2_MM_FWHT128), 64, 128, 0, tb_q4_0(128), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_0, mmf(1, 2, 0), 64, 128, arenas[0], tb_q4_0(128), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W_FP32, 0, 64, 128, 0, 16384, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C + 1U, 0, 64, 128, 0, tb_sc(128), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, 0, 64, 128, 0, tb_sc(128) - 128, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, 0, 32, 128, 0, tb_sc(128), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_C, HEX2_MM_FWHT128, 64, 192, 0, tb_sc(192), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_0, 0, 64, 256, 0, tb_q4_0(256) - 1, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_1, 0, 64, 256, 0, tb_q4_0(256), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_K, 0, 64, 256, 0, tb_q4_k(256) + 128, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W6G16_Q6_K, 0, 64, 256, 0, tb_q6_k(256) - 128, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W8G32_Q8_0, 0, 64, 256, 0, tb_q8_0(256) + 1, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_0, 0, 64, 96, 0, tb_q4_0(96), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_K, 0, 64, 384, 0, tb_q4_k(384), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W6G16_Q6_K, 0, 64, 320, 0, tb_q6_k(320), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W8G32_Q8_0, 0, 64, 256, UINT64_MAX - 1, tb_q8_0(256), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W8G32_Q8_0, 0, 64, 256, 0, tb_q8_0(256), 1),
            mk_ins(HEX2_OP_MATMUL, HEX2_W8G32_Q8_0, 0, 64, 256, 0, 0, 0),
            mk_ins(HEX2_OP_ROUTER_TOPK, HEX2_W_FP32, 0, 8, 1024, 0, 0, 0),
            mk_ins(HEX2_OP_ROUTER_TOPK, HEX2_W_FP32, 0, 8, 1024, arenas[0] - 32767, 4096, 0),
        };
        for (uint32_t i = 0U; i < COUNT(bad_cases); ++i)
            verify_chunks("bad_case", &bad_cases[i], 1, arenas, 1, 524288, 0, 0, 0, -1);
    }

    printf("HEX2 BLOOD-ON-DSP PARITY: checks=%u mismatches=%u\n", (unsigned)g_checks, (unsigned)g_mismatches);
    return g_mismatches ? 1 : 0;
}

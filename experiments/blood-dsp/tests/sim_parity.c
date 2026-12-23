/*
 * Bit-exact parity test: Blood-on-DSP (vm_core.blood compiled to elf32-hexagon)
 * vs verbatim reference logic from dsp/hex2_vm.c.
 *
 * Executed natively on Qualcomm hexagon-sim --mv81 (Snapdragon X2 Elite)
 * AND hexagon-sim --mv79 (OnePlus Pad 3 / Snapdragon 8 Elite).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hex2_format.h"
#include "vm_core_blood.h"

#define REF_HVX_WORKERS    8U
#define REF_GEMV_MAX_ITEMS 64U
#define REF_PF_RING_SLOTS  2U
#define REF_PF_LT_BLK      16U
#define REF_PF_FP32        0U
#define REF_PF_GATE        1U
#define REF_PF_UP          2U

_Static_assert(sizeof(hex2_header_t) == sizeof(blood_dsp_vm_core_Hex2Header), "header size mismatch");
_Static_assert(sizeof(hex2_vm_inst_t) == sizeof(blood_dsp_vm_core_Hex2VmInst), "inst size mismatch");
_Static_assert(sizeof(blood_dsp_vm_core_Hex2PfPlan) == 72U, "pf_plan size mismatch");
_Static_assert(sizeof(blood_dsp_vm_core_Hex2BloodChunk) == 32U, "chunk size mismatch");

/* ============================================================================
 * Verbatim reference functions from dsp/hex2_vm.c (lines 65-74, 360-583)
 * ============================================================================ */

static inline uint32_t ref_align4k(uint32_t x) { return (x + 4095U) & ~4095U; }
static inline uint32_t ref_umax(uint32_t a, uint32_t b) { return a > b ? a : b; }

static uint32_t ref_pick_ksplit(uint32_t nt, uint32_t nsb) {
    if (nt >= REF_HVX_WORKERS) return 1U;
    uint32_t best = 1U;
    float best_cost = 1e30f;
    for (uint32_t ks = 1U; ks <= REF_HVX_WORKERS && ks <= nsb && nt * ks <= REF_GEMV_MAX_ITEMS; ++ks) {
        const float cost = (float)((nt * ks + REF_HVX_WORKERS - 1U) / REF_HVX_WORKERS) / (float)ks;
        if (cost < best_cost - 1e-6f) { best_cost = cost; best = ks; }
    }
    return best;
}

static uint32_t ref_layout_bytes(const hex2_header_t *hdr, uint32_t sram_pin_bytes, uint32_t ffn_max, uint32_t m, uint32_t kv_stage_bytes) {
    const uint32_t q_dim = hdr->n_heads * hdr->head_dim, kv_dim = hdr->n_kv_heads * hdr->head_dim;
    const uint32_t ffn = ffn_max, dim = hdr->dim;
    const uint32_t w_xn = (dim > ffn) ? dim : ffn;
    const uint32_t w_q = (q_dim > ffn) ? q_dim : ffn;
    const uint32_t w_k = (kv_dim > ffn) ? kv_dim : ffn;
    uint32_t b = ref_align4k(sram_pin_bytes) + 4096U;
    b += ref_align4k(m * dim * 4U) + ref_align4k(m * w_xn * 4U) + ref_align4k(m * w_q * 4U) + ref_align4k(m * w_k * 4U)
       + ref_align4k(m * kv_dim * 4U) + ref_align4k(m * q_dim * 4U);
    b += kv_stage_bytes + ref_align4k(m * hdr->n_heads * 2U * sizeof(float));
    return b;
}

static int ref_pf_roles(const hex2_vm_inst_t *prog, uint32_t n, uint8_t *role) {
    for (uint32_t pc = 0U; pc < n; ++pc) {
        const hex2_vm_inst_t *in = &prog[pc];
        role[pc] = REF_PF_FP32;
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

typedef blood_dsp_vm_core_Hex2PfPlan ref_pf_plan_t;
typedef blood_dsp_vm_core_Hex2BloodChunk ref_chunk_t;

static int ref_pf_plan(const hex2_header_t *hdr, const hex2_vm_inst_t *prog, uint32_t n_inst, const uint8_t *role,
                       uint32_t base, uint32_t usable, uint32_t mp, uint32_t kv_staged, uint32_t e_floor,
                       ref_pf_plan_t *pl) {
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
        if (role[pc] == REF_PF_FP32) c_n = ref_umax(c_n, in->n);
        else ffn_n = ref_umax(ffn_n, in->n);
    }
    memset(pl, 0, sizeof(*pl));
    if (mp * dim * 4U > HEX2_WORK_ROWS_BYTES) return -1;
    const uint32_t mt64 = (mp + 63U) / 64U;
    uint32_t off = base;
    pl->off_x = off; off += ref_align4k(mp * dim * 4U);
    const uint32_t u1 = off;
    pl->off_q = u1;
    pl->off_k = pl->off_q + ref_align4k(mp * q_dim * 4U);
    pl->off_v = pl->off_k + ref_align4k(mp * kv_dim * 4U);
    const uint32_t qkv_end = pl->off_v + ref_align4k(mp * kv_dim * 4U);
    pl->off_g = u1;
    const uint32_t g_bytes = ref_align4k(mp * ffn_n * 2U);
    pl->off_u = pl->off_g + g_bytes;
    const uint32_t gu_end = pl->off_u + g_bytes;
    pl->off_c = ref_umax(qkv_end, pl->off_u);
    off = ref_umax(gu_end, pl->off_c + ref_align4k(mp * c_n * 2U));
    pl->off_kv = pl->off_c + ref_align4k(mp * c_n * 2U);
    if (!kv_staged) off = ref_umax(off, pl->off_kv + hex2_kv_layer_bytes_fmt(32U * REF_PF_LT_BLK, kv_dim, kv_fmt));
    pl->off_a = off; off += ref_align4k(mp * ref_umax(dim, q_dim) * 2U);
    if (max_native_non_ffn_k) {
        pl->off_au8 = off;
        off += ref_align4k(mt64 * 64U * max_native_non_ffn_k);
    }
    pl->off_bias = off; off += 4096U;
    if (kv_staged) pl->off_kv = off;
    if (kv_staged) off += hex2_kv_layer_bytes_fmt(hdr->max_seq, kv_dim, kv_fmt);
    if (off >= usable) return -1;
    const uint32_t rem = usable - off;
    const uint32_t mqt = hdr->n_heads / hdr->n_kv_heads * (mp / 32U), nv = hdr->head_dim / 32U;
    const uint32_t att = mp * q_dim * 2U + (2U * nv + mqt) * REF_PF_LT_BLK * HEX2_HMX_TILE_BYTES
                       + mqt * nv * 4096U + ref_align4k(mqt * 32U * 3U * sizeof(float));
    const uint32_t e_mm = has_fp16_mm ? (HEX2_TILE_ROWS * max_fp16_k * 2U) : (mt64 * 12288U);
    const uint32_t e_min = ref_umax(ref_umax(e_mm, e_floor), (att + 1U) / 2U);
    const uint32_t rs_hi = has_native ? 3U : REF_PF_RING_SLOTS;
    for (uint32_t rs = rs_hi; rs >= REF_PF_RING_SLOTS; --rs) {
        const uint32_t n_pass = (has_native && !has_fp16_mm) ? 2U : 1U;
        for (uint32_t pass = 0U; pass < n_pass; ++pass) {
            const uint32_t s_floor = (pass == 0U && has_native && !has_fp16_mm) ? ref_umax(max_tile, 512U * 1024U) : max_tile;
            for (uint32_t e = (rem / 2U) & ~65535U; e >= e_min && e >= 65536U; e -= 65536U) {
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
                s = ref_align4k(s);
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

static int ref_build_chunks(const hex2_vm_inst_t *prog, uint32_t n_inst,
                            const uint64_t *arena_bytes, uint32_t n_arenas,
                            uint32_t slot_bytes, uint32_t e_bytes, uint32_t pf_mp, uint32_t native_only_e,
                            ref_chunk_t *chunks_out, uint32_t chunks_cap,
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
        if (ins->fmt < HEX2_W4G32_Q4_0 || ins->fmt > HEX2_W2_HMX_SC ||
            ins->fmt == HEX2_W_FP32 || ins->fmt == HEX2_W_FP16) return -1;
        const uint32_t is_native = hex2_is_native_hmx_fmt(ins->fmt);
        const uint32_t trows = hex2_tile_rows(ins->fmt);
        const uint32_t ntiles = ins->n / trows;
        if (ins->arena >= n_arenas || !ins->n || !ins->k || (ins->k % 32U) ||
            (ins->n % trows) || !ins->tile_bytes ||
            ins->w_off + (uint64_t)ntiles * ins->tile_bytes > arena_bytes[ins->arena]) return -1;
        if ((ins->flags & HEX2_MM_FWHT128) && (!is_native || (ins->k % 128U))) return -1;
        if (ins->fmt == HEX2_W4_HMX_N2X && ins->tile_bytes != 32U * ins->k + 1024U) return -1;
        if (ins->fmt == HEX2_W2_HMX_SC  && ins->tile_bytes != 16U * ins->k + 384U)  return -1;
        uint32_t tpc = slot_bytes / ins->tile_bytes;
        const uint32_t use_e = (e_bytes != 0U) && (is_native || !native_only_e);
        if (use_e) {
            const uint32_t tile_e = is_native
                ? ((mt64 ? mt64 : 1U) * ((ins->fmt == HEX2_W4_HMX_N2X) ? 8192U : 12288U))
                : (HEX2_TILE_ROWS * ins->k * 2U);
            const uint32_t te = e_bytes / tile_e;
            if (te < tpc) tpc = te;
        } else if (tpc >= REF_HVX_WORKERS) {
            tpc &= ~(REF_HVX_WORKERS - 1U);
        }
        if (tpc == 0U) return -1;
        const uint32_t nc = (ntiles + tpc - 1U) / tpc;
        uint32_t per = (ntiles + nc - 1U) / nc;
        if (!use_e && per >= REF_HVX_WORKERS) per = (per + REF_HVX_WORKERS - 1U) & ~(REF_HVX_WORKERS - 1U);
        if (per > tpc) per = tpc;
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
                : ref_pick_ksplit(nt, ins->k / ((ins->fmt == HEX2_W4G32_Q4_K || ins->fmt == HEX2_W6G16_Q6_K) ? 256U : 64U));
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
    g_checks++; \
    if ((got) != (exp)) { \
        printf("MISMATCH [%s]: got=%llu exp=%llu\n", (tag), (unsigned long long)(got), (unsigned long long)(exp)); \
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
static uint32_t tb_q4_k(uint32_t k) { return (k / 256U) * 4736U; }
static uint32_t tb_q6_k(uint32_t k) { return (k / 256U) * 6784U; }
static uint32_t tb_q8_0(uint32_t k) { return (k / 64U) * 2176U; }
static uint32_t tb_n2x(uint32_t k)  { return 32U * k + 1024U; }
static uint32_t tb_sc(uint32_t k)   { return 16U * k + 384U; }

static void verify_program(const char *name,
                           const hex2_header_t *hdr,
                           const hex2_vm_inst_t *prog, uint32_t n_inst,
                           const uint64_t *arenas, uint32_t n_arenas,
                           uint32_t sram_pin, uint32_t usable,
                           uint32_t native_only_e_enc) {
    const blood_dsp_vm_core_Hex2Header *bhdr = (const blood_dsp_vm_core_Hex2Header *)hdr;
    const blood_dsp_vm_core_Hex2VmInst *bprog = (const blood_dsp_vm_core_Hex2VmInst *)prog;

    /* 1. layout_bytes across m in {16, 8, 4, 1} and kv_stage_bytes */
    static const uint32_t m_opts[4] = { 16U, 8U, 4U, 1U };
    const uint32_t q_dim = hdr->n_heads * hdr->head_dim;
    const uint32_t kv_dim = hdr->n_kv_heads * hdr->head_dim;
    const uint32_t kv_fmt = HEX2_HDR_KV_FMT(hdr->runtime_flags);
    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t kvb = hex2_kv_layer_bytes_fmt(128U, kv_dim, kv_fmt) * 2U;
        const uint32_t r_lb = ref_layout_bytes(hdr, sram_pin, hdr->ffn_dim, m_opts[i], kvb);
        const uint32_t b_lb = hex2_blood_layout_bytes(sram_pin, m_opts[i], hdr->dim, q_dim, kv_dim, hdr->ffn_dim, hdr->n_heads, kvb);
        CHECK_EQ(name, b_lb, r_lb);
    }

    /* 2. pf_roles */
    uint8_t role_ref[64], role_blood[64];
    memset(role_ref, 0xA5, sizeof(role_ref));
    memset(role_blood, 0xA5, sizeof(role_blood));
    const int r_rc = ref_pf_roles(prog, n_inst, role_ref);
    const int b_rc = hex2_blood_pf_roles(bprog, n_inst, role_blood, n_inst);
    CHECK_EQ(name, b_rc, r_rc);
    if (r_rc == 0) {
        CHECK_EQ(name, memcmp(role_blood, role_ref, n_inst), 0);
    }

    /* 3. pf_plan across all 4 DSP options if pf_roles passed */
    uint32_t pf_slot = 512U * 1024U, pf_e = 0U, pf_mp = 0U;
    if (r_rc == 0) {
        static const uint32_t pf_opts[4][3] = {
            { 64U, 1U, 1024U * 1024U },
            { 64U, 0U, 0U },
            { 32U, 1U, 1024U * 1024U },
            { 32U, 0U, 0U },
        };
        const uint32_t pf_base = ref_align4k(sram_pin) + 4096U;
        for (uint32_t i = 0U; i < 4U; ++i) {
            ref_pf_plan_t pl_r, pl_b;
            memset(&pl_r, 0x5A, sizeof(pl_r));
            memset(&pl_b, 0x5A, sizeof(pl_b));
            const int pr = ref_pf_plan(hdr, prog, n_inst, role_ref, pf_base, usable,
                                       pf_opts[i][0], pf_opts[i][1], pf_opts[i][2], &pl_r);
            const int pb = hex2_blood_pf_plan(bhdr, bprog, n_inst, role_blood, n_inst, pf_base, usable,
                                              pf_opts[i][0], pf_opts[i][1], pf_opts[i][2], &pl_b);
            CHECK_EQ(name, pb, pr);
            CHECK_EQ(name, memcmp(&pl_b, &pl_r, sizeof(pl_r)), 0);
            if (pr == 0 && pf_mp == 0U) {
                pf_slot = pl_r.slot_bytes;
                pf_e = pl_r.e_bytes;
                pf_mp = pl_r.mp;
            }
        }
    }

    /* 4. build_chunks: decode path (e_bytes=0) + prefill/encoder HMX path (e_bytes>0) */
    uint32_t slot_cases[2] = { 1024U * 1024U, pf_slot };
    uint32_t e_cases[2]    = { 0U, pf_e ? pf_e : (256U * 1024U) };
    uint32_t mp_cases[2]   = { 0U, pf_mp ? pf_mp : 64U };
    uint32_t no_cases[2]   = { 0U, native_only_e_enc };

    for (uint32_t mode = 0U; mode < 2U; ++mode) {
        if (mode == 1U && pf_e == 0U && !native_only_e_enc) continue;
        uint32_t n_ref_p1 = 0xDEADBEEFU, n_bld_p1 = 0xCAFEBABEU;
        const int r1 = ref_build_chunks(prog, n_inst, arenas, n_arenas,
                                        slot_cases[mode], e_cases[mode], mp_cases[mode], no_cases[mode],
                                        NULL, 0U, NULL, &n_ref_p1);
        const int b1 = hex2_blood_build_chunks(bprog, n_inst, arenas, n_arenas,
                                               slot_cases[mode], e_cases[mode], mp_cases[mode], no_cases[mode],
                                               NULL, 0U, NULL, 0U, &n_bld_p1);
        CHECK_EQ(name, b1, r1);
        if (r1 != 0) continue;
        CHECK_EQ(name, n_bld_p1, n_ref_p1);

        const uint32_t cap = n_ref_p1 ? n_ref_p1 : 1U;
        ref_chunk_t *ch_r = (ref_chunk_t *)calloc(cap, sizeof(ref_chunk_t));
        ref_chunk_t *ch_b = (ref_chunk_t *)calloc(cap, sizeof(ref_chunk_t));
        uint32_t *i0_r = (uint32_t *)calloc(n_inst + 1U, sizeof(uint32_t));
        uint32_t *i0_b = (uint32_t *)calloc(n_inst + 1U, sizeof(uint32_t));
        uint32_t n_ref_p2 = 0U, n_bld_p2 = 0U;

        const int r2 = ref_build_chunks(prog, n_inst, arenas, n_arenas,
                                        slot_cases[mode], e_cases[mode], mp_cases[mode], no_cases[mode],
                                        ch_r, cap, i0_r, &n_ref_p2);
        const int b2 = hex2_blood_build_chunks(bprog, n_inst, arenas, n_arenas,
                                               slot_cases[mode], e_cases[mode], mp_cases[mode], no_cases[mode],
                                               ch_b, cap, i0_b, n_inst + 1U, &n_bld_p2);
        CHECK_EQ(name, b2, r2);
        CHECK_EQ(name, n_bld_p2, n_ref_p2);
        CHECK_EQ(name, memcmp(i0_b, i0_r, (n_inst + 1U) * sizeof(uint32_t)), 0);
        CHECK_EQ(name, memcmp(ch_b, ch_r, n_ref_p2 * sizeof(ref_chunk_t)), 0);

        free(ch_r);
        free(ch_b);
        free(i0_r);
        free(i0_b);
    }
}

int main(void) {
    /* 1. Exhaustive pick_ksplit parity: nt in [0..16), nsb in [0..64) */
    for (uint32_t nt = 0U; nt < 16U; ++nt) {
        for (uint32_t nsb = 0U; nsb < 64U; ++nsb) {
            const uint32_t r = ref_pick_ksplit(nt, nsb);
            const uint32_t b = hex2_blood_pick_ksplit(nt, nsb);
            CHECK_EQ("pick_ksplit", b, r);
        }
    }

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

    /* 8. Negative / malformed edge cases */
    {
        uint32_t t_r = 0, t_b = 0;
        const hex2_vm_inst_t bad_cases[5] = {
            mk_ins(HEX2_OP_MATMUL, HEX2_W_FP16,     mmf(1, 2, 0), 64, 128, 0, 8192, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4_HMX_N2X, mmf(1, 2, 0), 64, 128, 0, 4096, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W2_HMX_SC,  mmf(1, 2, 0), 64, 128, 0, 2048, 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_0, mmf(1, 2, HEX2_MM_FWHT128), 64, 128, 0, tb_q4_0(128), 0),
            mk_ins(HEX2_OP_MATMUL, HEX2_W4G32_Q4_0, mmf(1, 2, 0), 64, 128, arenas[0], tb_q4_0(128), 0),
        };
        for (uint32_t i = 0U; i < 5U; ++i) {
            const int r = ref_build_chunks(&bad_cases[i], 1U, arenas, 1U, 524288U, 0U, 0U, 0U, NULL, 0U, NULL, &t_r);
            const int b = hex2_blood_build_chunks((const blood_dsp_vm_core_Hex2VmInst *)&bad_cases[i], 1U,
                                                  arenas, 1U, 524288U, 0U, 0U, 0U, NULL, 0U, NULL, 0U, &t_b);
            CHECK_EQ("bad_case", b, r);
            CHECK_EQ("bad_case_neg1", b, -1);
        }
    }

    printf("HEX2 BLOOD-ON-DSP PARITY: checks=%u mismatches=%u\n", (unsigned)g_checks, (unsigned)g_mismatches);
    return g_mismatches ? 1 : 0;
}

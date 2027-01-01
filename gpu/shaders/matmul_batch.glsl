// Each format supplies accumulate_block and the superblock dimensions.
// All kernels sum superblocks in four buckets and combine them as (0+1)+(2+3).
#if BM != 8 && BM != 16
#error Unsupported BM
#endif

void main() {
    const uint tile = gl_WorkGroupID.x;
    const uint m0   = gl_WorkGroupID.y * BM;
    const uint lid  = gl_LocalInvocationID.x;
    const bool has_bias = (pc.flags & (1u << 9))  != 0u;
    const bool half_res = (pc.flags & (1u << 10)) != 0u;
    const bool add_dst  = (pc.flags & (1u << 8))  != 0u;
    const uint n_sb     = pc.K >> SB_SHIFT;

    const uint r4 = lid & 7u;
    const uint my = (lid >> 3) & (BM / 4u - 1u);
    const uint ks = lid / (BM * 2u);
    const uint row0 = tile * 32u + r4 * 4u;
    const uint m_base = m0 + my * 4u;
    if (row0 >= pc.N) return;
    #if BM == 16
    // Both lanes of an XOR-32 pair always cover the same four tokens.
    if (m_base >= pc.M) return;
    #else
    // Keep the full subgroup active, reading the last padded quartet for idle lanes.
    const uint mc = min(m_base, ((pc.M + 3u) & ~3u) - 4u);
    #endif

    const uint tile_base4 = (pc.w_off_u32 + tile * pc.tile_u32) >> 2;
    const uint stride = SB_VEC4S;
    vec4 acc0 = vec4(0.0), acc1 = vec4(0.0), acc2 = vec4(0.0), acc3 = vec4(0.0);
    #if BM == 16
    vec4 hi0 = vec4(0.0), hi1 = vec4(0.0), hi2 = vec4(0.0), hi3 = vec4(0.0);
    #endif
    uint base4 = tile_base4 + ks * stride;
    for (uint sb = ks; sb < n_sb; sb += 4u, base4 += stride * 4u) {
        #if BM == 16
        accumulate_block(sb, base4, r4, m_base, acc0, acc1, acc2, acc3);
        if (sb + 2u < n_sb) {
            accumulate_block(sb + 2u, base4 + stride * 2u, r4, m_base, hi0, hi1, hi2, hi3);
        }
        #else
        accumulate_block(sb, base4, r4, mc, acc0, acc1, acc2, acc3);
        #endif
    }

    const vec4 bias = has_bias
        ? vec4(sram[pc.bias_off + row0 + 0u], sram[pc.bias_off + row0 + 1u],
               sram[pc.bias_off + row0 + 2u], sram[pc.bias_off + row0 + 3u])
        : vec4(0.0);
    #if BM == 16
    #define REDUCE(A, B) ((A) + subgroupShuffleXor((A), 32u)) + ((B) + subgroupShuffleXor((B), 32u))
    #else
    #define REDUCE(A, B) (A) + subgroupShuffleXor((A), 16u)
    #endif
    #define REDUCE_STORE(OFF, A, B) { \
        vec4 _v = REDUCE(A, B); \
        if (BM == 8) _v += subgroupShuffleXor(_v, 32u); \
        if (ks == 0u) store_row4(m_base + (OFF), row0, _v, bias, has_bias, half_res, add_dst); \
    }
    REDUCE_STORE(0u, acc0, hi0)
    REDUCE_STORE(1u, acc1, hi1)
    REDUCE_STORE(2u, acc2, hi2)
    REDUCE_STORE(3u, acc3, hi3)
    #undef REDUCE_STORE
    #undef REDUCE
}

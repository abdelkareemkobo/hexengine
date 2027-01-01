void store_row4(uint gm, uint row0, vec4 y, vec4 bias, bool has_bias, bool half_res, bool add_dst) {
    if (gm >= pc.M) return;
    if (has_bias) y += bias;
    if (half_res) y *= 0.5;
    const uint idx = pc.dst_off + gm * pc.N + row0;
    if (add_dst) {
        slots[idx + 0u] += y.x;
        slots[idx + 1u] += y.y;
        slots[idx + 2u] += y.z;
        slots[idx + 3u] += y.w;
    } else {
        slots[idx + 0u] = y.x;
        slots[idx + 1u] = y.y;
        slots[idx + 2u] = y.z;
        slots[idx + 3u] = y.w;
    }
}

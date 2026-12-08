/*
 * bench_hexengine.c — Standalone ZERO-PyTorch, ZERO-Python C99 benchmark of libhexengine.so
 * on Snapdragon X2 Elite:
 *   1. 8-layer 411M Llama/Qwen Transformer (d=2048, ff=5632, 16H) at seq=128, 256, 512, 1024
 *   2. 12-layer 243M Whisper-large-v3 Encoder (d=1280, ff=5120, 20H, 30s audio T=1500)
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hexengine.h"

static uint32_t rng_state = 123456789U;
static float rand_normal(float scale) {
    /* Fast Box-Muller-ish sum of 4 uniforms in [-1, 1] */
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) {
        rng_state = rng_state * 1664525U + 1013904223U;
        s += ((float)(rng_state >> 8) / 8388608.0f) - 1.0f;
    }
    return s * 0.5f * scale;
}

static float *alloc_rand(size_t n, float scale) {
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) p[i] = rand_normal(scale);
    return p;
}

static float *alloc_ones(size_t n) {
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; ++i) p[i] = 1.0f;
    return p;
}

static void bench_llama_8l(hex_quant_t qmode, const char *qname) {
    const uint32_t L = 8, D = 2048, FF = 5632, H = 16, HD = D / H, MAX_T = 1024;
    printf("\n=== Standalone libhexengine.so (ZERO PyTorch) | Llama 8L (411M) | mode=%s ===\n", qname);

    hex_engine_t *eng = hex_engine_create(600, 64, 6);
    if (!eng) { fprintf(stderr, "hex_engine_create failed\n"); exit(1); }
    hex_graph_t *g = hex_graph_create(eng, MAX_T);

    int t_x     = hex_graph_tensor(g, D);
    int t_norm  = hex_graph_tensor(g, D);
    int t_qkv   = hex_graph_tensor(g, 3 * D);
    int t_attn  = hex_graph_tensor(g, D);
    int t_proj  = hex_graph_tensor(g, D);
    int t_gu    = hex_graph_tensor(g, 2 * FF);
    int t_swi   = hex_graph_tensor(g, FF);

    float *ones_d = alloc_ones(D);
    float *w_qkv  = alloc_rand((size_t)3 * D * D, 1.0f / sqrtf((float)D));
    float *w_o    = alloc_rand((size_t)D * D, 1.0f / sqrtf((float)D));
    float *w_gu   = alloc_rand((size_t)2 * FF * D, 1.0f / sqrtf((float)D));
    float *w_down = alloc_rand((size_t)D * FF, 1.0f / sqrtf((float)FF));

    for (uint32_t l = 0; l < L; ++l) {
        int id_qkv  = hex_register_weight_f32(eng, w_qkv,  3 * D,  D,  qmode);
        int id_o    = hex_register_weight_f32(eng, w_o,    D,      D,  qmode);
        int id_gu   = hex_register_weight_f32(eng, w_gu,   2 * FF, D,  qmode);
        int id_down = hex_register_weight_f32(eng, w_down, D,      FF, qmode);
        if (id_qkv < 0 || id_o < 0 || id_gu < 0 || id_down < 0) {
            fprintf(stderr, "register_weight failed at layer %u\n", l);
            exit(1);
        }
        hex_op_rms_norm(g, t_norm, t_x, ones_d, D, 1e-6f);
        hex_op_linear(g, t_qkv, t_norm, id_qkv, NULL, HEX_EPI_NONE);
        hex_op_flash_attn(g, t_attn, t_qkv, 0, D, 2 * D, H, H, HD, 1);
        hex_op_linear(g, t_proj, t_attn, id_o, NULL, HEX_EPI_NONE);
        hex_op_add(g, t_x, t_x, t_proj, D);

        hex_op_rms_norm(g, t_norm, t_x, ones_d, D, 1e-6f);
        hex_op_linear(g, t_gu, t_norm, id_gu, NULL, HEX_EPI_NONE);
        hex_op_swiglu(g, t_swi, t_gu, FF);
        hex_op_linear(g, t_proj, t_swi, id_down, NULL, HEX_EPI_NONE);
        hex_op_add(g, t_x, t_x, t_proj, D);
    }
    hex_op_rms_norm(g, t_x, t_x, ones_d, D, 1e-6f);

    float *inp = alloc_rand((size_t)MAX_T * D, 1.0f);
    float *out = (float *)malloc((size_t)MAX_T * D * sizeof(float));

    const uint32_t seqs[] = { 128, 256, 512, 1024 };
    for (size_t si = 0; si < 4; ++si) {
        uint32_t T = seqs[si];
        hex_profile_t p = {0};
        /* Warmup */
        hex_graph_run(g, T, t_x, inp, t_x, out, &p);
        double best_ms = 1e9;
        hex_profile_t best = {0};
        for (int r = 0; r < 3; ++r) {
            int rc = hex_graph_run(g, T, t_x, inp, t_x, out, &p);
            if (rc != 0) { fprintf(stderr, "hex_graph_run failed rc=%d\n", rc); exit(1); }
            if (p.total_ms < best_ms) { best_ms = p.total_ms; best = p; }
        }
        /* Sanity check: zero NaNs */
        int nans = 0;
        for (size_t i = 0; i < (size_t)T * D; ++i) if (!isfinite(out[i])) nans++;
        double tok_s = (double)T * 1000.0 / best.total_ms;
        double lin_tops = (double)best.linear_flops / (best.linear_dsp_ms * 1e9);
        printf("seq=%4u | TOTAL=%6.2f ms (%7.1f tok/s) | lin=%5.2f ms (dsp=%5.2f [%4.1fT]) | "
               "attn=%5.2f ms (dsp=%5.2f) | norm=%4.2f | elem=%4.2f | NaNs=%d\n",
               T, best.total_ms, tok_s, best.linear_wall_ms, best.linear_dsp_ms, lin_tops,
               best.attn_wall_ms, best.attn_dsp_ms, best.norm_ms, best.elem_ms, nans);
    }

    free(inp); free(out); free(ones_d); free(w_qkv); free(w_o); free(w_gu); free(w_down);
    hex_graph_destroy(g);
    hex_engine_destroy(eng);
}

static void bench_whisper_30s(hex_quant_t qmode, const char *qname) {
    const uint32_t L = 12, D = 1280, FF = 5120, H = 20, HD = D / H, T = 1500;
    printf("\n=== Standalone libhexengine.so (ZERO PyTorch) | Whisper-large-v3 Enc 12L (243M, 30s T=1500) | mode=%s ===\n", qname);

    hex_engine_t *eng = hex_engine_create(450, 64, 6);
    if (!eng) { fprintf(stderr, "hex_engine_create failed\n"); exit(1); }
    hex_graph_t *g = hex_graph_create(eng, T);

    int t_x    = hex_graph_tensor(g, D);
    int t_norm = hex_graph_tensor(g, D);
    int t_qkv  = hex_graph_tensor(g, 3 * D);
    int t_attn = hex_graph_tensor(g, D);
    int t_proj = hex_graph_tensor(g, D);
    int t_ff   = hex_graph_tensor(g, FF);

    float *ones_d = alloc_ones(D);
    float *w_qkv  = alloc_rand((size_t)3 * D * D, 1.0f / sqrtf((float)D));
    float *w_o    = alloc_rand((size_t)D * D, 1.0f / sqrtf((float)D));
    float *w_fc1  = alloc_rand((size_t)FF * D, 1.0f / sqrtf((float)D));
    float *w_fc2  = alloc_rand((size_t)D * FF, 1.0f / sqrtf((float)FF));

    for (uint32_t l = 0; l < L; ++l) {
        int id_qkv = hex_register_weight_f32(eng, w_qkv, 3 * D, D,  qmode);
        int id_o   = hex_register_weight_f32(eng, w_o,   D,     D,  qmode);
        int id_fc1 = hex_register_weight_f32(eng, w_fc1, FF,    D,  qmode);
        int id_fc2 = hex_register_weight_f32(eng, w_fc2, D,     FF, qmode);
        if (id_qkv < 0 || id_o < 0 || id_fc1 < 0 || id_fc2 < 0) {
            fprintf(stderr, "register_weight failed at layer %u\n", l);
            exit(1);
        }
        hex_op_layer_norm(g, t_norm, t_x, ones_d, NULL, D, 1e-5f);
        hex_op_linear(g, t_qkv, t_norm, id_qkv, NULL, HEX_EPI_NONE);
        hex_op_flash_attn(g, t_attn, t_qkv, 0, D, 2 * D, H, H, HD, 0); /* bidirectional! */
        hex_op_linear(g, t_proj, t_attn, id_o, NULL, HEX_EPI_NONE);
        hex_op_add(g, t_x, t_x, t_proj, D);

        hex_op_layer_norm(g, t_norm, t_x, ones_d, NULL, D, 1e-5f);
        hex_op_linear(g, t_ff, t_norm, id_fc1, NULL, HEX_EPI_GELU); /* fused GELU! */
        hex_op_linear(g, t_proj, t_ff, id_fc2, NULL, HEX_EPI_NONE);
        hex_op_add(g, t_x, t_x, t_proj, D);
    }
    hex_op_layer_norm(g, t_x, t_x, ones_d, NULL, D, 1e-5f);

    float *inp = alloc_rand((size_t)T * D, 1.0f);
    float *out = (float *)malloc((size_t)T * D * sizeof(float));

    hex_profile_t p = {0};
    hex_graph_run(g, T, t_x, inp, t_x, out, &p);
    double best_ms = 1e9;
    hex_profile_t best = {0};
    for (int r = 0; r < 3; ++r) {
        int rc = hex_graph_run(g, T, t_x, inp, t_x, out, &p);
        if (rc != 0) { fprintf(stderr, "whisper run failed rc=%d\n", rc); exit(1); }
        if (p.total_ms < best_ms) { best_ms = p.total_ms; best = p; }
    }
    int nans = 0;
    for (size_t i = 0; i < (size_t)T * D; ++i) if (!isfinite(out[i])) nans++;
    printf("Whisper-30s (T=1500) | TOTAL=%6.2f ms (%6.1fx RT) | lin=%6.2f ms (dsp=%5.2f) | "
           "attn=%6.2f ms (dsp=%6.2f) | norm=%4.2f | elem=%4.2f | NaNs=%d\n",
           best.total_ms, 30000.0 / best.total_ms, best.linear_wall_ms, best.linear_dsp_ms,
           best.attn_wall_ms, best.attn_dsp_ms, best.norm_ms, best.elem_ms, nans);

    free(inp); free(out); free(ones_d); free(w_qkv); free(w_o); free(w_fc1); free(w_fc2);
    hex_graph_destroy(g);
    hex_engine_destroy(eng);
}

int main(void) {
    bench_llama_8l(HEX_QUANT_Q8_F16, "q8_f16");
    bench_llama_8l(HEX_QUANT_I8_F16, "i8_f16");
    bench_whisper_30s(HEX_QUANT_Q8_F16, "q8_f16");
    return 0;
}

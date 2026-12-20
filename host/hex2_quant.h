#ifndef HEX2_QUANT_H
#define HEX2_QUANT_H

/*
 * HexEngine v2 - self-contained GGUF block kernels for the CPU co-stream (NEON + dotprod + i8mm).
 *
 * Block layouts and arithmetic follow GGUF / ggml byte for byte: activation quantizers and M = 1 dot
 * products reproduce ggml's ARM NEON kernels (same integer sums, same float operations in the same
 * order), so results are bit-identical to libggml-cpu built with the same flags. The M > 1 GEMMs for
 * Q4_K / Q6_K (i8mm tiles) form the same per-superblock integer sums and float updates as the M = 1
 * kernels, so they are bit-identical to them too.
 */

#include <stddef.h>
#include <stdint.h>

/* GGUF tensor types (on-disk values) */
enum {
    HEX2_T_F32  = 0,
    HEX2_T_F16  = 1,
    HEX2_T_Q4_0 = 2,
    HEX2_T_Q4_1 = 3,
    HEX2_T_Q5_0 = 6,
    HEX2_T_Q5_1 = 7,
    HEX2_T_Q8_0 = 8,
    HEX2_T_Q8_1 = 9,
    HEX2_T_Q2_K = 10,
    HEX2_T_Q3_K = 11,
    HEX2_T_Q4_K = 12,
    HEX2_T_Q5_K = 13,
    HEX2_T_Q6_K = 14,
    HEX2_T_Q8_K = 15,
    HEX2_T_BF16 = 30,
};

/* Elements per block and bytes per block (0: type unknown here) */
int hex2_q_block_elems(int type);
size_t hex2_q_block_bytes(int type);
/* Bytes of a row of n elements (0: unknown type or n not a multiple of the block size) */
size_t hex2_q_row_size(int type, int64_t n);
const char *hex2_q_type_name(int type);

/* Activation type the weight type's dot product takes (-1: weight type not supported) */
int hex2_q_act_type(int wtype);
/* Quantize k floats (k a multiple of the block size) to act_type (Q8_0, Q8_1 or Q8_K) */
void hex2_q_quantize(int act_type, const float *x, void *y, int64_t k);
/* *s = dot(weight row vx, activation row vy) over n elements (M = 1 path) */
void hex2_q_vec_dot(int wtype, int n, float *s, const void *vx, const void *vy);

/* M > 1: activations of M tokens, quantized once per input and read by every row tile. For Q8_K the
 * token pairs (2p, 2p+1) are also stored interleaved for i8mm (8 values of 2p, then 8 of 2p+1), with
 * their scales and their 16/32-value sums split as 64*hi + lo (both int8) for the scale/min terms. */
typedef struct {
    int act_type, K, M;    /* M: tokens of the current input (set before hex2_q_acts_pair) */
    size_t row_bytes;      /* bytes of one quantized activation row */
    uint8_t *rows;         /* [2*ceil(M/2)][row_bytes] quantized rows */
    int8_t *pairs;         /* Q8_K: [pair][K/8][16] interleaved quants */
    float *dpair;          /* Q8_K: [pair][K/256][4] = d(2p), d(2p+1), d(2p), d(2p+1) */
    int8_t *s32;           /* Q8_K: [pair][K/256][2][16] hi, lo of the 8 sums of 32 (interleaved) */
    int8_t *s16;           /* Q8_K: [pair][K/256][2][2][16] (values 0-7, 8-15 of the 16 sums of 16) x (hi, lo) */
} hex2_q_acts_t;

/* Buffers for up to m_cap tokens of K elements; returns 0 or -1 (allocation) */
int hex2_q_acts_init(hex2_q_acts_t *a, int act_type, int K, int m_cap);
void hex2_q_acts_free(hex2_q_acts_t *a);
/* Quantize tokens 2p and 2p+1 of x ([a->M][K] floats; a token >= M becomes zeros) into a.
 * Call for every p < ceil(M/2) (pairs are independent: any thread). */
void hex2_q_acts_pair(hex2_q_acts_t *a, const float *x, int p);

/* Scratch bytes hex2_q_gemm needs per calling thread for weight rows of K elements */
size_t hex2_q_gemm_scratch(int K);
/* out[m * ldo + r] = dot(weight row r, token m) for rows r in [0, nr) and tokens m in [0, a->M).
 * W: nr rows of wrb bytes; scratch: hex2_q_gemm_scratch(K) bytes, 64-byte aligned. */
void hex2_q_gemm(int wtype, const void *W, size_t wrb, int nr, const hex2_q_acts_t *a, float *out, size_t ldo,
                 void *scratch);

#endif /* HEX2_QUANT_H */

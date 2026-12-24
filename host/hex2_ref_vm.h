#ifndef HEX2_REF_VM_H
#define HEX2_REF_VM_H

#include "hex2_format.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * HexEngine v3 - Portable pure-C CPU reference .hex2 VM executor.
 * Zero libcdsprpc, zero libggml, zero arch-specific intrinsics (runs on x86_64 and aarch64).
 */
typedef struct hex2_ref_vm hex2_ref_vm_t;

#define HEX2_REF_KV_AUTO UINT32_MAX

/* Load a .hex2 v3 file from disk.
 * max_seq: 0 uses hdr->max_seq; otherwise overrides KV cache row capacity.
 * kv_fmt:  HEX2_KV_Q8_0, HEX2_KV_Q4_0, or HEX2_REF_KV_AUTO (uses hdr->runtime_flags). */
hex2_ref_vm_t *hex2_ref_vm_open(const char *path, uint32_t max_seq, uint32_t kv_fmt);

/* Initialize directly from an in-memory .hex2 v3 image (caller retains ownership of data). */
hex2_ref_vm_t *hex2_ref_vm_open_mem(const uint8_t *data, size_t size, uint32_t max_seq, uint32_t kv_fmt);

void hex2_ref_vm_close(hex2_ref_vm_t *vm);
void hex2_ref_vm_reset_kv(hex2_ref_vm_t *vm);

const hex2_header_t  *hex2_ref_vm_header(const hex2_ref_vm_t *vm);
const hex2_ext_hdr_t *hex2_ref_vm_ext_header(const hex2_ref_vm_t *vm); /* NULL if absent */
uint32_t              hex2_ref_vm_kv_fmt(const hex2_ref_vm_t *vm);

/* Token embedding lookup (FP16 -> FP32, plus ASR pos_enc + LayerNorm when present). */
int hex2_ref_vm_embed(const hex2_ref_vm_t *vm, int32_t token_id, uint32_t pos, float *out);

/* Run the main (decoder) VM program for m tokens at positions [pos0 .. pos0 + m - 1].
 * hidden_in and hidden_out are [m x dim] FP32 buffers (may alias). */
int hex2_ref_vm_step(hex2_ref_vm_t *vm, const float *hidden_in, float *hidden_out,
                     uint32_t m, uint32_t pos0);

/* Run the Track C ASR encoder VM program for T frames [T x enc_dim], writing cross_kv. */
int hex2_ref_vm_encode(hex2_ref_vm_t *vm, const float *enc_in, uint32_t T);

/* Evaluate SEG_VOCAB INT8 SME-packed LM head (+ optional ASR bias) on hidden[dim].
 * If logits_out != NULL, writes all vocab_size logits. Returns greedy argmax token id or -1. */
int32_t hex2_ref_vm_lmhead(const hex2_ref_vm_t *vm, const float *hidden, float *logits_out);

/* Convenience: embed tokens[0..m-1] -> step -> lmhead on the last token. Returns argmax id or -1. */
int32_t hex2_ref_vm_forward_tokens(hex2_ref_vm_t *vm, const int32_t *tokens, uint32_t m,
                                   uint32_t pos0, float *out_top_logit);

/* Portable IEEE-754 binary16 <-> binary32 helpers. */
float    hex2_ref_f16_to_f32(uint16_t h);
uint16_t hex2_ref_f32_to_f16(float x);

#ifdef __cplusplus
}
#endif

#endif /* HEX2_REF_VM_H */

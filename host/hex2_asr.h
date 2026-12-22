#ifndef HEX2_ASR_H
#define HEX2_ASR_H

/*
 * HexEngine v3 (Track C) - Thin host ASR frontend for Cohere Transcribe (cohere_asr).
 * Zero external dependencies (no libggml, no libicuuc, no libjson-c):
 *   - 16-bit PCM WAV loader + multi-channel downmix + linear/box resampler to 16 kHz
 *   - Exact 128-bin log-Mel frontend using GGUF's frontend.mel_filterbank & frontend.window
 *   - 8x depthwise-separable Conv2D subsampling (enc.pre_encode.*) -> [T_enc x 1280] FP32
 *   - Decoder token + pos_enc + LayerNorm embedding builder, prompt prefix builder, UTF-8 printer
 */

#include "hex2_gguf.h"

#include <stdint.h>

/* Run WAV -> 128-bin log-Mel -> 8x Conv2D subsampling -> [out_T x out_dim] FP32 (caller frees *out_enc_in).
 * Returns 0 on success, -1 on error (diagnostic printed to stderr). */
int hex2_asr_frontend(const char *gguf_path, const hex2_gguf_t *gguf, const char *wav_path,
                      uint32_t max_enc_len, float **out_enc_in, uint32_t *out_T,
                      uint32_t *out_dim, double *out_audio_s);

/* Compute decoder input hidden state: LayerNorm(tok_emb[tok] + pos_enc[pos], norm_w, norm_b, eps). */
void hex2_asr_embed_tok(float *out, const __fp16 *emb_f16, const float *pos_enc,
                        const float *norm_w, const float *norm_b,
                        uint32_t dim, int tok, uint32_t pos, float eps);

/* Build Cohere Transcribe decoder prompt token IDs (10 tokens) for language `lang` (e.g. "en", "ar").
 * Returns prompt length (>0) on success, -1 if a required special token is missing from GGUF vocab. */
int hex2_asr_build_prompt(const hex2_gguf_t *gguf, const char *lang, int *out_ids, int max_ids);

/* Print SentencePiece UTF-8 transcript (skips <|...|> special tokens, maps U+2581 to space). */
void hex2_asr_print_tokens(const hex2_gguf_t *gguf, const int *ids, int n_ids);

#endif /* HEX2_ASR_H */

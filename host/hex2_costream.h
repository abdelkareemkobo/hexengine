#ifndef HEX2_COSTREAM_H
#define HEX2_COSTREAM_H

#include "hex2_format.h"
#include <stdint.h>

/* CPU share of one split FFN: neurons [f_dsp, ffn) as original GGUF blocks,
 * OR one Regime 2 offloaded MoE layer (n_experts > 0) reading directly from mmap'd GGUF. */
typedef struct {
    const void *gate;   /* dense: [R rows][row(dim)]; MoE 3D: base of expert 0 */
    const void *up;     /* dense: [R rows][row(dim)]; MoE 3D: base of expert 0 */
    const void *down;   /* dense: [dim rows][row(R)]; MoE 3D: base of expert 0 */
    int type_gate, type_up, type_down;  /* GGUF tensor types (hex2_quant.h): Q4_0, Q4_1, Q8_0, Q4_K, Q6_K */
    uint32_t R;         /* dense: CPU FFN neurons; MoE: expert_ffn_dim */
    uint32_t n_experts; /* 0: dense split FFN; >0: Regime 2 MoE offload */
    uint32_t act;       /* MoE activation: HEX2_ACT_SWIGLU / GEGLU / RELU */
    const void *const *gate_exps; /* optional 2D per-expert pointers [n_experts] (NULL -> contiguous 3D) */
    const void *const *up_exps;
    const void *const *down_exps;
} hex2_cs_layer_t;

typedef struct hex2_cs hex2_cs_t;

/* n_threads includes the calling thread (worker 0); cpus[t] pins worker t, the caller included (NULL: no pinning).
 * m_cap: max tokens per step. gemm_threads > 1: steps with M > 1 run tiled GEMMs on a second pool of
 * gemm_threads threads: the caller (thread 0, on its own core) plus workers pinned to
 * gemm_cpus[0 .. gemm_threads-2] (NULL: unpinned). gemm_threads <= 1: per-row workers for every step. */
hex2_cs_t *hex2_cs_create(uint32_t n_threads, const int *cpus, uint32_t dim, uint32_t m_cap,
                          uint32_t gemm_threads, const int *gemm_cpus,
                          const hex2_cs_layer_t *layers, uint32_t n_split,
                          hex2_mbox_t *mbox, const float *exp_buf, float *part_buf);
/* Wake the workers for mailbox step go_seq of M tokens (call before posting it to the DSP) */
void hex2_cs_begin(hex2_cs_t *cs, uint32_t M, uint32_t go_seq);
/* Run worker 0's share of the step; returns once its last split layer is done (0), or -1 when the
 * DSP finished the step without the expected exports (the co-stream state is then unusable) */
int hex2_cs_finish(hex2_cs_t *cs);
void hex2_cs_stats(const hex2_cs_t *cs, double *wait_ms_per_step, double *work_ms_per_step);
void hex2_cs_reset_stats(hex2_cs_t *cs);
void hex2_cs_destroy(hex2_cs_t *cs);

#endif /* HEX2_COSTREAM_H */

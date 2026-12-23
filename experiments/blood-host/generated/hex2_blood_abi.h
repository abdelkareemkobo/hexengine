#ifndef HEX2_BLOOD_ABI_H
#define HEX2_BLOOD_ABI_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct Hex2Header {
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
    float rms_eps;
    float rope_theta;
    uint64_t manifest_off;
    uint64_t manifest_bytes;
    uint64_t sram_off;
    uint64_t sram_bytes;
    uint64_t tiles_off;
    uint64_t tiles_bytes;
    uint64_t vocab_off;
    uint64_t vocab_bytes;
    uint32_t n_instructions;
    uint32_t rope_dim;
    uint32_t sram_rope_freq_off;
    uint32_t vocab_scales_off;
    uint64_t vocab_emb_off;
    uint32_t vocab_rows;
    int32_t bos_id;
    int32_t eos_id;
    int32_t eot_id;
    uint32_t max_k;
    uint32_t pf_n_instructions;
    uint32_t runtime_flags;
    uint32_t ext_off;
} Hex2Header;
_Static_assert(sizeof(Hex2Header) == 168, "Hex2Header: size");
_Static_assert(_Alignof(Hex2Header) == 8, "Hex2Header: align");
_Static_assert(offsetof(Hex2Header, magic) == 0, "Hex2Header.magic: offset");
_Static_assert(offsetof(Hex2Header, version) == 4, "Hex2Header.version: offset");
_Static_assert(offsetof(Hex2Header, n_layers) == 8, "Hex2Header.n_layers: offset");
_Static_assert(offsetof(Hex2Header, dim) == 12, "Hex2Header.dim: offset");
_Static_assert(offsetof(Hex2Header, ffn_dim) == 16, "Hex2Header.ffn_dim: offset");
_Static_assert(offsetof(Hex2Header, n_heads) == 20, "Hex2Header.n_heads: offset");
_Static_assert(offsetof(Hex2Header, n_kv_heads) == 24, "Hex2Header.n_kv_heads: offset");
_Static_assert(offsetof(Hex2Header, head_dim) == 28, "Hex2Header.head_dim: offset");
_Static_assert(offsetof(Hex2Header, vocab_size) == 32, "Hex2Header.vocab_size: offset");
_Static_assert(offsetof(Hex2Header, max_seq) == 36, "Hex2Header.max_seq: offset");
_Static_assert(offsetof(Hex2Header, rms_eps) == 40, "Hex2Header.rms_eps: offset");
_Static_assert(offsetof(Hex2Header, rope_theta) == 44, "Hex2Header.rope_theta: offset");
_Static_assert(offsetof(Hex2Header, manifest_off) == 48, "Hex2Header.manifest_off: offset");
_Static_assert(offsetof(Hex2Header, manifest_bytes) == 56, "Hex2Header.manifest_bytes: offset");
_Static_assert(offsetof(Hex2Header, sram_off) == 64, "Hex2Header.sram_off: offset");
_Static_assert(offsetof(Hex2Header, sram_bytes) == 72, "Hex2Header.sram_bytes: offset");
_Static_assert(offsetof(Hex2Header, tiles_off) == 80, "Hex2Header.tiles_off: offset");
_Static_assert(offsetof(Hex2Header, tiles_bytes) == 88, "Hex2Header.tiles_bytes: offset");
_Static_assert(offsetof(Hex2Header, vocab_off) == 96, "Hex2Header.vocab_off: offset");
_Static_assert(offsetof(Hex2Header, vocab_bytes) == 104, "Hex2Header.vocab_bytes: offset");
_Static_assert(offsetof(Hex2Header, n_instructions) == 112, "Hex2Header.n_instructions: offset");
_Static_assert(offsetof(Hex2Header, rope_dim) == 116, "Hex2Header.rope_dim: offset");
_Static_assert(offsetof(Hex2Header, sram_rope_freq_off) == 120, "Hex2Header.sram_rope_freq_off: offset");
_Static_assert(offsetof(Hex2Header, vocab_scales_off) == 124, "Hex2Header.vocab_scales_off: offset");
_Static_assert(offsetof(Hex2Header, vocab_emb_off) == 128, "Hex2Header.vocab_emb_off: offset");
_Static_assert(offsetof(Hex2Header, vocab_rows) == 136, "Hex2Header.vocab_rows: offset");
_Static_assert(offsetof(Hex2Header, bos_id) == 140, "Hex2Header.bos_id: offset");
_Static_assert(offsetof(Hex2Header, eos_id) == 144, "Hex2Header.eos_id: offset");
_Static_assert(offsetof(Hex2Header, eot_id) == 148, "Hex2Header.eot_id: offset");
_Static_assert(offsetof(Hex2Header, max_k) == 152, "Hex2Header.max_k: offset");
_Static_assert(offsetof(Hex2Header, pf_n_instructions) == 156, "Hex2Header.pf_n_instructions: offset");
_Static_assert(offsetof(Hex2Header, runtime_flags) == 160, "Hex2Header.runtime_flags: offset");
_Static_assert(offsetof(Hex2Header, ext_off) == 164, "Hex2Header.ext_off: offset");

typedef struct Hex2VmInst {
    uint16_t op;
    uint16_t layer;
    uint16_t fmt;
    uint16_t flags;
    uint32_t n;
    uint32_t k;
    uint64_t w_off;
    uint32_t tile_bytes;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t arena;
} Hex2VmInst;
_Static_assert(sizeof(Hex2VmInst) == 40, "Hex2VmInst: size");
_Static_assert(_Alignof(Hex2VmInst) == 8, "Hex2VmInst: align");
_Static_assert(offsetof(Hex2VmInst, op) == 0, "Hex2VmInst.op: offset");
_Static_assert(offsetof(Hex2VmInst, layer) == 2, "Hex2VmInst.layer: offset");
_Static_assert(offsetof(Hex2VmInst, fmt) == 4, "Hex2VmInst.fmt: offset");
_Static_assert(offsetof(Hex2VmInst, flags) == 6, "Hex2VmInst.flags: offset");
_Static_assert(offsetof(Hex2VmInst, n) == 8, "Hex2VmInst.n: offset");
_Static_assert(offsetof(Hex2VmInst, k) == 12, "Hex2VmInst.k: offset");
_Static_assert(offsetof(Hex2VmInst, w_off) == 16, "Hex2VmInst.w_off: offset");
_Static_assert(offsetof(Hex2VmInst, tile_bytes) == 24, "Hex2VmInst.tile_bytes: offset");
_Static_assert(offsetof(Hex2VmInst, aux0) == 28, "Hex2VmInst.aux0: offset");
_Static_assert(offsetof(Hex2VmInst, aux1) == 32, "Hex2VmInst.aux1: offset");
_Static_assert(offsetof(Hex2VmInst, arena) == 36, "Hex2VmInst.arena: offset");

typedef struct Hex2Mbox {
    uint32_t go_seq;
    uint32_t stop;
    uint32_t cpu_evt;
    uint32_t pad0[29];
    uint32_t done_seq;
    int32_t status;
    uint32_t dsp_evt;
    uint32_t serving;
    uint32_t pad1[28];
} Hex2Mbox;
_Static_assert(sizeof(Hex2Mbox) == 256, "Hex2Mbox: size");
_Static_assert(_Alignof(Hex2Mbox) == 4, "Hex2Mbox: align");
_Static_assert(offsetof(Hex2Mbox, go_seq) == 0, "Hex2Mbox.go_seq: offset");
_Static_assert(offsetof(Hex2Mbox, stop) == 4, "Hex2Mbox.stop: offset");
_Static_assert(offsetof(Hex2Mbox, cpu_evt) == 8, "Hex2Mbox.cpu_evt: offset");
_Static_assert(offsetof(Hex2Mbox, pad0) == 12, "Hex2Mbox.pad0: offset");
_Static_assert(offsetof(Hex2Mbox, done_seq) == 128, "Hex2Mbox.done_seq: offset");
_Static_assert(offsetof(Hex2Mbox, status) == 132, "Hex2Mbox.status: offset");
_Static_assert(offsetof(Hex2Mbox, dsp_evt) == 136, "Hex2Mbox.dsp_evt: offset");
_Static_assert(offsetof(Hex2Mbox, serving) == 140, "Hex2Mbox.serving: offset");
_Static_assert(offsetof(Hex2Mbox, pad1) == 144, "Hex2Mbox.pad1: offset");

typedef struct Hex2StepDesc {
    uint32_t m;
    uint32_t kv_len;
    uint32_t flags;
    uint32_t dump_pc;
    uint32_t t_norm;
    uint32_t t_quant;
    uint32_t t_mat;
    uint32_t t_attn;
    uint32_t t_swiglu;
    uint32_t t_mat_wait;
    uint32_t t_mat_hvx;
    uint32_t t_first;
    uint64_t weight_bytes;
    uint32_t n_chunks;
    uint32_t layers_executed;
    uint32_t t_dma_idle;
    uint32_t t_sync_wait;
    uint32_t t_sync_job;
    uint32_t n_sync;
    uint32_t t_total;
    uint32_t t_hmx;
    uint32_t t_pf_out;
    uint32_t enc_len;
    uint32_t tap_layers[3];
    uint32_t n_taps;
} Hex2StepDesc;
_Static_assert(sizeof(Hex2StepDesc) == 112, "Hex2StepDesc: size");
_Static_assert(_Alignof(Hex2StepDesc) == 8, "Hex2StepDesc: align");
_Static_assert(offsetof(Hex2StepDesc, m) == 0, "Hex2StepDesc.m: offset");
_Static_assert(offsetof(Hex2StepDesc, kv_len) == 4, "Hex2StepDesc.kv_len: offset");
_Static_assert(offsetof(Hex2StepDesc, flags) == 8, "Hex2StepDesc.flags: offset");
_Static_assert(offsetof(Hex2StepDesc, dump_pc) == 12, "Hex2StepDesc.dump_pc: offset");
_Static_assert(offsetof(Hex2StepDesc, t_norm) == 16, "Hex2StepDesc.t_norm: offset");
_Static_assert(offsetof(Hex2StepDesc, t_quant) == 20, "Hex2StepDesc.t_quant: offset");
_Static_assert(offsetof(Hex2StepDesc, t_mat) == 24, "Hex2StepDesc.t_mat: offset");
_Static_assert(offsetof(Hex2StepDesc, t_attn) == 28, "Hex2StepDesc.t_attn: offset");
_Static_assert(offsetof(Hex2StepDesc, t_swiglu) == 32, "Hex2StepDesc.t_swiglu: offset");
_Static_assert(offsetof(Hex2StepDesc, t_mat_wait) == 36, "Hex2StepDesc.t_mat_wait: offset");
_Static_assert(offsetof(Hex2StepDesc, t_mat_hvx) == 40, "Hex2StepDesc.t_mat_hvx: offset");
_Static_assert(offsetof(Hex2StepDesc, t_first) == 44, "Hex2StepDesc.t_first: offset");
_Static_assert(offsetof(Hex2StepDesc, weight_bytes) == 48, "Hex2StepDesc.weight_bytes: offset");
_Static_assert(offsetof(Hex2StepDesc, n_chunks) == 56, "Hex2StepDesc.n_chunks: offset");
_Static_assert(offsetof(Hex2StepDesc, layers_executed) == 60, "Hex2StepDesc.layers_executed: offset");
_Static_assert(offsetof(Hex2StepDesc, t_dma_idle) == 64, "Hex2StepDesc.t_dma_idle: offset");
_Static_assert(offsetof(Hex2StepDesc, t_sync_wait) == 68, "Hex2StepDesc.t_sync_wait: offset");
_Static_assert(offsetof(Hex2StepDesc, t_sync_job) == 72, "Hex2StepDesc.t_sync_job: offset");
_Static_assert(offsetof(Hex2StepDesc, n_sync) == 76, "Hex2StepDesc.n_sync: offset");
_Static_assert(offsetof(Hex2StepDesc, t_total) == 80, "Hex2StepDesc.t_total: offset");
_Static_assert(offsetof(Hex2StepDesc, t_hmx) == 84, "Hex2StepDesc.t_hmx: offset");
_Static_assert(offsetof(Hex2StepDesc, t_pf_out) == 88, "Hex2StepDesc.t_pf_out: offset");
_Static_assert(offsetof(Hex2StepDesc, enc_len) == 92, "Hex2StepDesc.enc_len: offset");
_Static_assert(offsetof(Hex2StepDesc, tap_layers) == 96, "Hex2StepDesc.tap_layers: offset");
_Static_assert(offsetof(Hex2StepDesc, n_taps) == 108, "Hex2StepDesc.n_taps: offset");

typedef struct Hex2ArenaEntry {
    int32_t fd;
    uint32_t pad;
    uint64_t bytes;
} Hex2ArenaEntry;
_Static_assert(sizeof(Hex2ArenaEntry) == 16, "Hex2ArenaEntry: size");
_Static_assert(_Alignof(Hex2ArenaEntry) == 8, "Hex2ArenaEntry: align");
_Static_assert(offsetof(Hex2ArenaEntry, fd) == 0, "Hex2ArenaEntry.fd: offset");
_Static_assert(offsetof(Hex2ArenaEntry, pad) == 4, "Hex2ArenaEntry.pad: offset");
_Static_assert(offsetof(Hex2ArenaEntry, bytes) == 8, "Hex2ArenaEntry.bytes: offset");

typedef struct Hex2ArenaTable {
    uint32_t n;
    uint32_t pad;
    Hex2ArenaEntry a[24];
} Hex2ArenaTable;
_Static_assert(sizeof(Hex2ArenaTable) == 392, "Hex2ArenaTable: size");
_Static_assert(_Alignof(Hex2ArenaTable) == 8, "Hex2ArenaTable: align");
_Static_assert(offsetof(Hex2ArenaTable, n) == 0, "Hex2ArenaTable.n: offset");
_Static_assert(offsetof(Hex2ArenaTable, pad) == 4, "Hex2ArenaTable.pad: offset");
_Static_assert(offsetof(Hex2ArenaTable, a) == 8, "Hex2ArenaTable.a: offset");

typedef struct Hex2KvTable {
    Hex2ArenaTable slabs;
    uint32_t arena[128];
    uint32_t off[128];
} Hex2KvTable;
_Static_assert(sizeof(Hex2KvTable) == 1416, "Hex2KvTable: size");
_Static_assert(_Alignof(Hex2KvTable) == 8, "Hex2KvTable: align");
_Static_assert(offsetof(Hex2KvTable, slabs) == 0, "Hex2KvTable.slabs: offset");
_Static_assert(offsetof(Hex2KvTable, arena) == 392, "Hex2KvTable.arena: offset");
_Static_assert(offsetof(Hex2KvTable, off) == 904, "Hex2KvTable.off: offset");

typedef struct Hex2GpuMatmulUniform {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t fmt;
} Hex2GpuMatmulUniform;
_Static_assert(sizeof(Hex2GpuMatmulUniform) == 16, "Hex2GpuMatmulUniform: size");
_Static_assert(_Alignof(Hex2GpuMatmulUniform) == 4, "Hex2GpuMatmulUniform: align");
_Static_assert(offsetof(Hex2GpuMatmulUniform, m) == 0, "Hex2GpuMatmulUniform.m: offset");
_Static_assert(offsetof(Hex2GpuMatmulUniform, n) == 4, "Hex2GpuMatmulUniform.n: offset");
_Static_assert(offsetof(Hex2GpuMatmulUniform, k) == 8, "Hex2GpuMatmulUniform.k: offset");
_Static_assert(offsetof(Hex2GpuMatmulUniform, fmt) == 12, "Hex2GpuMatmulUniform.fmt: offset");

#endif

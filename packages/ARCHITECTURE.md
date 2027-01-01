# HexEngine v0.4 - Pure-Blood Heterogeneous Architecture (Snapdragon X2 Elite)

> **Status:** Blueprint for the HexEngine v0.4 Blood workspace at the repository root. Verified baselines and milestone gates live in [MILESTONES.md](MILESTONES.md); coding idioms live in [AGENTS.md](AGENTS.md).

---

## 1. First Principles

**HexEngine v0.4 is a pure-Blood heterogeneous LLM inference engine** for Snapdragon X2 Elite (`qcom,glymur`, `48 GiB` LPDDR5X UMA):

- **Input is always standard `.gguf`** (`pkg/gguf`). No Python offline converter, no legacy `.hex2` files, no manual quantization step.
- **Blood is the single source of truth** for ABIs (`@derive(abi.C, abi.Wgsl)`), binary cache manifests (`@derive(bind.Pack)`), IR verification (`caps: []`), BPE tokenization & RFC 8259 JSON Schema automata (`caps: []`), orchestration, speculative batching (`StepBatch(M)`), HTTP/SSE serving, and formal verification (`pkg/verify`).
- **Measured wins only.** Any kernel, flag, or codec that does not win in thermally-fair paired runs on live silicon gets deleted (e.g., `LDXR`/`WFET` cache-line ping-pong, LZ4 over max-entropy FWHT sketches, legacy `.hex2` host runner, and in-process C-ABI baggage).

---

## 2. Six-Package Capability Firewall (`workspace.blood`)

Blood enforces strict capability isolation across the six workspace members.

| Package | Capabilities | Responsibility |
|---|---|---|
| **`packages/hexnpu_ir`** | `caps: []`, `test_caps: []` | Pure compiler-proven logic: `@repr(C) @derive(abi.C, abi.Wgsl)` ABI structs, `ChipProfile` & `HwCaps` (`X2EliteV81`, `S8EliteV79`, `X1EliteV73`), `preflight_estimate` (`PureNpu` / `CoStream` / `HybridGpu` / `Unsafe`), typed `NpuOp` IR + pure `verify_npu_ir` (VTCM `<= 8 MiB`, DMA/arena bounds, balanced `CpuExport`/`CpuAdd`), `KvFmt` (`Q8_0`/`Q4_0`) sizing, `HxmfV2Manifest` (`@derive(bind.Pack)`), `batch_scheduler` + `slru_moe` + `safetensors` + `kld_audit` + `thermal`, typed error enums (`GgufError`, `SchemaError`, `SessionError`, `PrefillError`, `SpecError`), `SpecSlot` (`@derive(std.SoA)`), `Suffix64` drafter, and Leviathan rejection math. |
| **`packages/hexnpu_tok`** | `caps: []`, `test_caps: []` | Pure GPT-2 BPE tokenizer parsed from GGUF or HF `tokenizer.json` bytes, injection-safe Llama-3 / Qwen3 / Muse-Glimmer templates (`allow_special=false` on user text), RFC 3629 streaming UTF-8 decoder (`pending_utf8` + `U+FFFD`), and RFC 8259 JSON Schema automaton (`GrammarSession` + `grammar_propose_forced_tokens`). |
| **`packages/hexnpu_cdsp`** | `Ffi` (`dlopen` / `oryon_*`) | Sole owner of Hexagon FastRPC + CPU ISA leaves: pure-Blood `fastrpc_dyn.blood` (`dlopen(libcdsprpc.so)` + QAIC marshaling, zero C FastRPC shim), `oryon_isa.c` (`AT_HWCAP2` runtime dispatch for `wfet` + SME-to-NEON fallback), linear `CdspSession`/`MappedArena`/`ProcessCdspGuard`/`ActiveCdspSlot`, direct `.gguf -> NPU` compiler (`Q4_0`/`Q4_1`/`Q4_K`/`Q6_K`/`Q8_0` + `--hxmf-hmx`/`--hxmf-mixed`/`--hxmf-sc`), zero-copy `GgufVocabSource` + 2-bit FWHT-128 `SketchLm`, `HxmfV2` shader-cache store, adaptive 12P/17C `SoCWorkerPool` co-stream, Cohere Transcribe ASR frontend/compiler, pure-Blood `EAGLE-3` drafter, composable `service`/`layer` `EngineRunner`, and `hexnpu doctor`/`diagnose`. |
| **`packages/hexnpu_gpu`** | `Ffi` (`Vulkan` `dlopen`) | Isolated Adreno X2-90 Vulkan `dp4acc` backend (`pkg/gpu` + `adreno_vk_shim.c`), `<= 1 GiB` SSBO sharding across `34.9 GiB` UMA, `48K` `Q4_0` KV + SWA-2048 rings, streaming BF16 `.safetensors` compiler, and `Gpu.Sim` deterministic verification proofs. Zero CDSP session dependency. |
| **`packages/hexnpu_serve`** | `.Net`, `.Clock` | CLI entrypoint (`hexnpu`), `pkg/http` OpenAI `/v1/chat/completions`, `/v1/audio/transcriptions`, and Anthropic `/v1/messages` SSE server, resident Adreno GPU serving (`--backend gpu|auto`), `pkg/trie` prefix KV reuse, `6s` idle CDSP release/resume, atomic server state publication, and deterministic `SimClock` server proofs. Zero FFI, zero `@export` symbols. |
| **`packages/hexnpu_cabi`** | `Ffi` (`cdylib`) | Optional decoupled C-ABI library (`libhexengine.so` / `hexengine.dll` + emitted `hexengine.h`) for embedding HexEngine in external hosts and apps. |

### Audio transcription

`POST /v1/audio/transcriptions` accepts a multipart `file` or a raw WAV or FLAC body.
The CLI uses the same decoder for `hexnpu asr <path>`. The file signature selects
`pkg/audio` for WAV (up to eight channels) or `pkg/flac` for native 16- or 24-bit
mono or stereo FLAC. Both paths downmix to mono, resample 8-192 kHz input to
16 kHz, then apply 0.97 pre-emphasis before the FP64 FFT.

### Minimal C / ISA Boundary (`packages/hexnpu_cdsp/c_src/` & `packages/hexnpu_gpu/c_src/`)
Every C leaf is audited with `hwkb audit --strict` (`0` issues):
- **`fastrpc_dyn.blood` (Pure Blood):** Replaced the old C `fastrpc_shim.c` and SDK headers (`-4,060` LOC deleted). Loads `libcdsprpc.so` dynamically at runtime with zero link-time dependency or `LD_LIBRARY_PATH` requirement.
- **`oryon_isa.c`:** Narrow ARM64 micro-leaves (`madv_dontneed`, atomic `AT_HWCAP2` runtime dispatch for `wfet` + `SME` `smopa`/`fmopa` with NEON fallback for non-SME `v73`/`v79`/Windows/Android CPUs, `i8mm` `SMMLA`/`USMMLA`, `bf16` `BFDOT`, `fcma` RoPE, `rpres` `rsqrt`/`recpe`), paired with pure-Blood `Reference` differential proofs.
- **`adreno_vk_shim.c`:** Narrow Vulkan `dlopen` leaf inside `packages/hexnpu_gpu` for Adreno X2-90 `dp4acc` compute pipelines.

---

## 3. Snapdragon X2 Elite Silicon Invariants (`hwkb`)

All architecture choices follow verified hardware measurements on `qcom,glymur`:

| Subsystem | Verified Capability | Critical Constraint / Trap |
|---|---|---|
| **Hexagon v81 NPU (HVX + HMX + DMA64)** | `8× HVX` (`128 B` vectors, `~128–146 GB/s` DRAM decode); `HMX` `weight.n:2x` `82.71 TOPS` (`M=1..64` flat wall: `27.19 ms` @ `M=1` vs `27.68 ms` @ `M=64` on 36L), `weight.f8` `20.64 TFLOPS`, `weight.c` `256 B` ternary; `8 MiB` VTCM. | Strictly **1 active CDSP session** at a time; never `kill -9` a live CDSP process or `rmmod fastrpc`; `~3.2–3.4 GiB` CDSP VA ceiling (`256 MiB` arena limit); `DMA64_BYPASS_CACHES = 1` mandatory (`bypass=0` is `3.7×` slower); grouped scales (`G=32/128`) suffer `9×–30×` HMX penalty; keep NPU `< 75 °C`. |
| **Oryon Gen-3 CPU (12 Prime + 6 Perf)** | `18` cores (`4.4–5.0 GHz` Prime, `3.6 GHz` Perf), `SME` (`smopa`/`fmopa`), `i8mm`, `bf16`, `dotprod`, `fcma`, `rpres`, `lrcpc3`, `53 MiB` L2. | **NEVER** global `+sve` or `-march=native` (Clang emits `SIGILL` SVE instructions; Oryon has `SME`, NOT `SVE`!). **NEVER** spin-pin `cpu0` (shared by FastRPC/IRQ/scheduler). Adaptive worker counts: `12` Prime cores for `M=1` co-stream, `17` cores (`cpu1..17`) for `M >= 2` batch verify & prefill. `par_map_dynamic` beats static chunking by `+14.1%` on heterogeneous 12P+6E workloads. |
| **Adreno X2-90 GPU (M4b Target)** | `21 MiB` on-chip GMEM (`1,281 GB/s`), Turnip/Vulkan `dp4acc` (`~40–60 TOPS`), `UBWC v6` hardware tile compression, `34.9 GiB` UMA allocation ceiling. | Unlocked via explicit Vulkan `VK_KHR_dynamic_rendering_local_read` / `dp4acc` paths; ideal for `> 3.2 GiB` models (`Muse-30B`) and `48K` context KV attention without CDSP VA pressure. |
| **Shared `19.2 MHz` QTimer** | Hardware-synchronized clock across Hexagon, Oryon, and Adreno (`Hex2StepDesc` exports `t_norm`, `t_quant`, `t_mat_wait`, `t_mat_hvx`, `t_sync_wait`, `t_attn`, `t_swiglu`, `t_hmx`, `t_total`). | Drives `hexnpu diagnose` bottleneck classification (DRAM vs DMA stall vs HVX/HMX vs CPU sync vs LM-head vs thermal) and DCVS ramp detection. |

---

## 4. Core Runtime Architecture

### A. Linear Typestate Resource Safety
Every hardware handle is a Blood `linear struct` whose destruction is compiler-enforced on every success, error, and cancellation path:
- `ProcessCdspGuard` -> `ActiveCdspSlot` -> `CdspSession` (`work: MappedArena`, `arenas: Vec<MappedArena>`, `kv_slabs: Vec<MappedArena>`)
- `GgufVocabSource` (`std.ReadMap` kept mapped zero-copy) inside `CompiledVocab` inside `LmHeadAssets`
- `SoCWorkerPool` (reusable persistent worker wave with per-step `workers_done` barrier, `stage=99` transient abort recovery, and `CancelToken` checks)

### B. Composable Service / Layer `EngineRunner`
`generate_stream_with_stops` and `generate_stream_spec` contain zero `if cpu_r` / `if use_sketch` / `if verify_sketch` branches. Behavior is composed via typed services and wrapping layers:
- `EmbedService`: `LiveHex2Embed` (zero-copy `CompiledVocab`) / `MockEmbed`
- `ComputeBackend`: `LivePureNpuBackend` / `LiveCoStreamBackend` / `MockComputeBackend`
- `LmHeadService`: `Sketch2BitLmHead` / `ExactInt8LmHead` / `MockLmHead`, wrapped by `OracleGateLayer` (bit-exact INT8 audit/fallback) and `HiddenAuditLmWrap` (NaN/Inf/`>60k` outlier check in `diagnose`)
- `SamplerService`: `PureSamplerLayer`, wrapped by `GrammarMaskSamplerLayer` (RFC 8259 JSON Schema constraints)
- `TelemetrySink`: `ChannelTelemetry` (`Channel<TokenEvent>`) / `NoopTelemetry`, wrapped by `TelemetryStatsWrap`

### C. Zero-Copy On-Demand Vocab & 2-Bit FWHT-128 Sketch LM-Head
On large-vocab models (`Qwen3-8B` `V=151,936`), materializing FP16 embeddings (`1.18 GiB`) and INT8 LM weights (`600 MiB`) bloats host RSS by `~1.78 GiB`. HexEngine v0.4 eliminates both:
1. `GgufVocabSource` holds the read-only `mmap_ro` `.gguf` file and drops tile/weight pages via `MADV_DONTNEED`.
2. Embeddings dequantize **only active `1..M` token rows** (`8 KiB/tok`) on demand.
3. The LM head builds a compact 2-bit FWHT-128 sketch (`149.5 MiB` on 8B, `63.6 MiB` on 1B) with `f32x4` SIMD scoring and reranks **only top-`K=256` candidate rows** directly from `.gguf` in exact FP32 (`f32x4.fma`) using preallocated `RerankChunk` scratch (`0` per-token heap allocs).
4. Verified `0/64` (1B) and `0/32` (8B) mismatches against `OracleGateLayer`, dropping `Qwen3-8B` warm RSS to **`1.89–1.98 GiB`** (`4.6×` lower than C).

### D. `HxmfV2` Automatic Compiled Shader-Cache
User input stays `.gguf`; on first run HexEngine automatically compiles and caches silicon-ready binary artifacts under `$XDG_CACHE_HOME/hexengine/hxmfv2/<16-hex-key>/`:
- **`manifest.bin` (`@derive(bind.Pack)`, `<= 64 KiB`):** Keyed by `(HXMF_V2_VERSION, canonical path, src_size, mtime_ns, ctime_ns, chip_profile_hash, ctx_len, req_cpu_r, kv_fmt_flag, mixed_prec, sketch_k_global)`. Validates every arena size (`> 0`, `<= 256 MiB`, `4 KiB`-aligned), `Hex2Header` equality with `arena_0[0..168]`, exact `sketch_raw_bytes`, and 64-bit chunked checksums over every payload file **before** touching CDSP.
- **`arena_<i>.bin` (raw `4 KiB`-aligned DMA tiles, NEVER compressed):** Loaded in parallel across 18 Oryon cores (`4 MiB` chunks -> `rpcmem_write` + inline checksum + `MADV_DONTNEED` + parallel `dc_clean`).
- **`sketch.bin` (raw 2-bit FWHT codes) & `costream.bin` (`"HCS1"` header + trailer checksum):** Parallel 18C load (`356.5 ms` total warm startup on `Qwen3-8B`, `94.1 ms` on `Llama-1B`).
- **Atomic publish:** Writes to `<key>.tmp.<pid>.<ns>`, moves existing cache aside to `<key>.old.<pid>.<ns>` before rename swap (restoring `.old` on failure), and sweeps stale staging dirs.
- **Native DSP `HEX2_KV_Q4_0` (`--kv q4|q8`):** Halves KV slabs (`76 -> 40 MiB` on 8B, `17 -> 9 MiB` on 1B) with zero DSP rebuild.
- **`SafeOracle` `--hxmf-mixed`:** Down-packs middle-layer `Q6_K` `ffn_down`/`attn_v` tensors to `HEX2_W4G32_Q4_0` (`-161.5 MiB` DSP stream, `13 -> 12` arenas on 8B) while protecting L0, L_last, and Q/K/O/gate/up.

### E. Unified `StepBatch(M)` Speculative & Forced-Grammar Engine
Exploits HMX's flat `M=4..64` compute wall with exact KV position commit/rollback on partial acceptance (exhaustively BFS-verified via `pkg/verify` + `verify.breaks`):
- **`Suffix64` (`--spec suffix`):** Pure `caps: []` zero-weight n-gram drafter (`1.88×` on 1B code -> `404 tok/s`, `1.55×` on 8B code -> `50.5 tok/s`).
- **`EAGLE-3` (`--spec eagle3`):** Pure-Blood 1-layer neural drafter loading `EAGLE3` `.gguf` directly, wired to Hexagon `HEX2_STEP_TAP_HIDDEN` 3-layer hidden taps (`+29.5%` on 1B prose -> `282 tok/s`).
- **Forced-Grammar Skipping:** When `GrammarSession` has a unique forced next-token chain, proposes `k` forced tokens in one `StepBatch(k)` verify step and skips the LM-head entirely when single-token forced.
- **Lossless Verification:** Greedy exact match + full-distribution Leviathan rejection sampling (`max(0, p-q)`).

### F. HTTP/SSE Server (`--serve`), Diagnostics & Verification
- **`--serve` (`packages/hexnpu_serve/src/server.blood`):** OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` SSE over `Channel<TokenEvent>` + `CancelToken`, `pkg/trie` `RadixMap` multi-turn KV prefix reuse, strict per-flight `(request_id, conn_id)` ownership + `429` busy guard, and `6s` idle CDSP release/resume - verified deterministically in `<1 ms` virtual time via `std.tasks.Tasks.Deterministic` + `std.tasks.SimClock`.
- **`hexnpu diagnose`:** Combines `OracleGateLayer` parity, NaN/outlier checks, `19.2 MHz` QTimer breakdown, and live NPU thermals into a plain-English bottleneck verdict.
- **Verification Discipline:** Every commit must clear `hwkb audit --strict` (`0` issues), `blood check --all-errors`, `blood lint packages/` (`0` findings), `blood lint --dead --entry hexnpu_serve.main packages/` (`0` dead definitions), `BLOOD_TEST_VM=1 blood test` across all 4 packages, and paired live Hexagon v81 sanity checks (`< 75 °C`, `power-saver` restored).

---

## 5. Living Roadmap & Verification Status

All active milestones, open Core tracks, verified hardware baselines, and the anti-bloat skip list live in one place: **[MILESTONES.md](MILESTONES.md)**.

---

## 6. Prior Art & Explicit Attribution

HexEngine v0.4 builds on and explicitly credits published engineering research from the open-source ecosystem:
- **Matt Suiche, *Model Internals* (`https://book.weightle.ss/`):** Credited for systematic runtime contract analysis across modern LLM architectures (fail-closed op flag validation, residual/hook-site contracts, physical layer vs visit ID / KV slot separation for looped transformers, per-layer mixed KV precision on hybrid SWA/NoPE models, MXFP4/NVFP4 scale-refit hazards, composite prefix-cache namespace isolation, and multi-turn `BFCLv3` gating for REAP MoEs).
- **Unsloth Dynamic 2.0 / 3.0 (`unsloth.ai`):** Credited for empirically mapping per-tensor KLD Pareto sensitivity (showing `o_proj`, `ffn_down`, and `attn_v` are highly sensitive while `ffn_gate` and `ffn_up` tolerate aggressive compression), demonstrating KLD + top-1 flip evaluation on chat/code/tool calibration over WikiText PPL, and documenting dense-layer KLD regressions under uniform `MXFP4`.
- **llama.cpp / GGML (`ggml-org/llama.cpp`):** Credited for the standard `.gguf` model container format, K-quant block layouts (`Q4_0`/`Q4_1`/`Q4_K`/`Q6_K`/`Q8_0`), and perplexity verification conventions.
- **Basalt (`jesdga95/basalt`) & Inferrax (`erfanzar/inferrax`):** Credited for inspiring single-architecture inference focus, bounded SLRU MoE expert pools, SafeTensors mixed-precision inspection, and full-vocab KLD audits.
- **BitNet b1.58 / TriLM (`microsoft/BitNet`), QTIP / EXL3 (`RelaxML/qtip`, `turboderp-org/exllamav3`), Any-Precision / T-MAC (`microsoft/T-MAC`), & ExecuTorch (`pytorch/executorch`):** Credited for Base-3 ternary (`log2(3)=1.585 bpw`), Hadamard incoherence + trellis/lattice coding + Hessian fractional bitrates, progressive bit-plane LUT-GEMM, and embedded zero-copy graph IR, inspiring our parked `HXMF-IR` R&D track in [MILESTONES.md](MILESTONES.md).

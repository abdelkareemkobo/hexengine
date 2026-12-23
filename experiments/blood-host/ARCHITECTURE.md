# HexEngine Blood-Native Architecture — First Principles for Snapdragon X2 Elite

> **Why this document exists:** `llama.cpp`, Genie/QNN, and traditional GPU runtimes treat Snapdragon X2 Elite through generic, lowest-common-denominator C/C++ abstractions. This document logs the **first-principles, Blood-native architecture** designed specifically around Snapdragon X2's unified heterogeneous silicon (`Hexagon v81 HMX + 8× HVX + 8 MiB VTCM + DMA64` + `18-core Oryon Gen-3 Prime/Efficiency + 32 MiB FlexCache + SME2` + `Adreno X2-90 dp4acc` + `Unified LPDDR5X`)—and explicitly calls out the **traditional inference traps** we refuse to carry over from C.

---

## 1. The Workspace Boundary (`workspace.blood`)

Instead of a monolithic C binary + Python compiler + external profiler scripts, HexEngine splits into **6 small Blood packages** with compiler-enforced capability boundaries:

```text
workspace.blood
├── pkg/hex-abi      [caps: []]       Single source of truth: @repr(C) @derive(abi.C, abi.Wgsl), typed NpuOp/GpuOp IR, GGUF/HXMF tile specs
├── pkg/hex-plan     [caps: []]       PURE planner (0 IO, 0 CDSP): Pre-flight safety, ChipProfile cost model, per-layer routing, VTCM/sync/arena verifier
├── pkg/hex-silicon  [ffi + linear]   Thin linear-typestate drivers: Hexagon CDSP (~166-line FastRPC shim), Oryon pool/SME2, Adreno Vulkan (pkg/gpu + WGSL)
├── pkg/hex-core     [service/layer]  Composable engine: SafeOracle, CoStream, Sketch2Bit, StepBatch(M), Radix Prefix KV, Multimodal (pkg/audio + pkg/image)
├── pkg/hex-lab      [verify/dylib]   Research & auto-tuner: OracleGateLayer, pkg/verify proofs, paired --against gates, --emit dylib hot-reload
└── pkg/hex-serve    [edge]           Thin skins over Channel<Event>: HTTP/WS (pkg/http), native BPE + pkg/grammar (cpu0-5), pkg/tui studio, --emit cdylib
```

- `hex-abi` and `hex-plan` declare **`caps: []`**: the compiler forbids them from touching disk, network, threads, or CDSP.
- `hex-core` depends only on typed `service`s, so the entire multi-unit orchestrator runs deterministically offline in `blood test --engine vm` (`Tasks.Deterministic` + `MockNpu` + `pkg/gpu` sim) with `bt1_` replay tokens.
- Only `hex-silicon` holds `ffi` + `linear struct` hardware lifetimes.

---

## 2. Breaking Out of Traditional Inference Thinking (6 Root Shifts)

Traditional inference engines carry six hidden assumptions designed for desktop x86 + discrete CUDA GPUs. On Snapdragon X2 Elite + Blood, breaking each assumption unlocks compound speed and capability gains:

### Shift 1: Adaptive Computation, Not Blind 100% Layer-by-Layer Execution
- **Old trap:** Run Layer `0 → N-1` sequentially, reading 100% of every weight matrix from DDR to emit 1 token.
- **Snapdragon X2 + Blood way:**
  - **Early-Exit Draft + HMX `M=K` Full Verification:** Easy tokens lock in at shallow depth; draft fast with shallow layers (`>50%` less DRAM traffic) and batch-verify all layers every `K` tokens on HMX's flat `M=4..64` wall—preserving **exact full-depth output**.
  - **Activation-Driven `DMA64` Dynamic Sparsity:** Measured Qwen3-8B `ffn_down` activations are **63.4% near-zero at `tau=0.15`** while keeping `99.89%` energy. Use `DMA64` `dmlink` scatter/gather rings driven by Blood's verified planner to skip dead columns/experts instead of reading 100% of DDR weights blindly.
  - **Cross-Layer `8 MiB VTCM` Wavefront Fusion (`LWT-SE`):** Keep activations resident inside `8 MiB VTCM` across waves rather than flushing intermediate tensors to DDR between ops.

### Shift 2: Session-Hot Subspace Residency, Not Immutable Dead Weight Walls
- **Old trap:** Treat every weight and every vocab row equally on every token.
- **Snapdragon X2 + Blood way:**
  - **Pin Hot Subspaces in `8 MiB VTCM` + `32 MiB FlexCache`:** In real coding, Arabic ASR, or agent sessions, ~4K tokens cover >95% of outputs and a small subset of MoE experts dominates. Use `pkg/cache` (TinyLFU) to keep session-hot vocab rows, hot MoE experts, and hot KV blocks resident in fast on-chip SRAM/FlexCache.
  - **Trade Idle Compute for DRAM Bandwidth:** During `M=1` decode, HMX/HVX compute (`82.7 TOPS`) sits mostly idle waiting on LPDDR5X. Use mixed-precision per-layer `TileFmt` (`HxmfV2` 3.25 bpw on bulk FFN + `W4G32`/`W8G32` on sensitive layers + 2-bit FWHT sketch LM-head), automatically promoted/verified per layer against `SafeOracle`.

### Shift 3: Semantic & Shared KV Graphs, Not Flat Linear `max_seq` Arrays
- **Old trap:** Allocate a flat `[max_seq × dim]` KV slab and linearly scan all `48K` tokens every step, re-prefilling shared prompts from scratch.
- **Snapdragon X2 + Blood way:**
  - **Hierarchical Block-Summary KV Tiering (`VTCM → FlexCache → Adreno → DDR → NVMe`):** Keep tiny per-block key centroids/summaries in VTCM/FlexCache; score summaries first in microseconds and only DMA/attend top-K relevant blocks + sink + sliding window, turning `48K` context from `O(N)` toward `O(1)` decode cost.
  - **Zero-Copy Multi-Agent Radix Prefix KV (`pkg/trie` + `pkg/kv` + `pkg/lz4`):** Share immutable prefix KV pages across turns and parallel coding subagents (system prompts, tool schemas, repo files), spilling compressed cold blocks to NVMe and proving rollback/eviction safety in `pkg/verify`.

### Shift 4: Grammar-Driven Forced Decoding & Zero-Cost Copy Speculation
- **Old trap:** Compute all 128,256 logits, sample 1 token, throw away the rest, and repeat—even when the next 10 JSON/code tokens are deterministic.
- **Snapdragon X2 + Blood way:**
  - **Skip Forward Passes on Forced Grammar Tokens:** When `pkg/grammar` (running asynchronously on `cpu0–5` during the DSP step) knows the next `K` tokens are forced (JSON keys, punctuation, tool syntax), emit them immediately and batch-prefill all `K` tokens in **one `M=K` HMX step** instead of `K` serial `M=1` steps.
  - **Zero-Cost `Suffix64` / Workspace Speculation:** Use `pkg/trie` on `cpu0–5` to match `n`-grams from the prompt/repo and feed free `M=8..16` candidate batches straight into HMX's flat wall.

### Shift 5: Unified Multi-Unit & Multi-Model Latent Pipelines (Not Isolated Request → Response)
- **Old trap:** Run one model on one accelerator per HTTP call, serializing everything through text/JSON/Python between audio, vision, draft, and main models.
- **Snapdragon X2 + Blood way:**
  - **Per-Layer & Per-Phase Routing:** Prefill on **HMX**; Decode split across **HVX + Oryon Prime (`FFN tail`) + Adreno `dp4acc` (`140.5 GB/s`, MoE/30B overflow)**; grammar/trie/audio/IO on **Oryon Efficiency (`cpu0–5`)**; exotic/new ops fall back cleanly per-layer to Oryon/Adreno for Day-1 GGUF support.
  - **Zero-Copy Unified-Memory Tensor Lifetimes (`linear struct SharedDmaTensor`):** Share `dma-buf` / `rpcmem` / Vulkan external FDs across CPU, NPU, and Adreno with compile-time cache-coherency typestates (`CpuDirty → CacheCleaned → DspOrGpuOwned → CacheInvalidated → CpuReadable`).
  - **Unified `StepBatch(M)`:** One primitive serves speculative draft verification (`EAGLE-3`/`MTP`/`Suffix64`), multi-request continuous batching, and multimodal frame batches on HMX's flat wall.
  - **Direct Latent Piping:** Stream `pkg/audio` (Cohere Nano `37 ms` ASR) or `pkg/image` encoder states directly into the LLM pipeline in one native process without Python/HTTP round-trips.

### Shift 6: Executable Hardware Intelligence & Live Research Lab
- **Old trap:** Hardcoded C heuristics (`cpu_frac = 0.2`) and disconnected Python benchmark/audit scripts.
- **Snapdragon X2 + Blood way:**
  - **Executable `ChipProfile`:** A typed `@derive(std.Json)` calibration record (`vtcm_bytes`, `hmx_tops`, `hvx_gbs`, `oryon_cores`, `adreno_dp4acc_gbs`, `thermal_cap`) calibrated in ~2 s on first boot so `hex-plan` adapts across Snapdragon `v73–v81`.
  - **Pure `needs {}` Pre-Flight Safety Estimator:** Inspects any GGUF in `<1 ms` (`pkg/gguf`) and returns `ModelFit` (`PureNpu`, `CoStream`, `HybridGpu`, or `Unsafe`) before allocating DMA/CDSP.
  - **Live `ThermalWrap` & Battery Governor:** Dynamically adjusts `cpu_frac` live (`<70 °C` plugged-in burst → `>74 °C` or battery smooth ramp to cool pure-NPU mode) with zero CDSP restart.
  - **Hot-Reloadable Architecture Lab (`--emit dylib --state-type ResidentState`):** Keep multi-GB weights, CDSP session, and KV resident while hot-swapping experimental passes/recipes in `<1 s`, auto-gated by `OracleGateLayer` (`pkg/verify.compare` + paired `--against` + `<75 °C` thermal gate).
  - **Capability-Sandboxed Plugins (`caps: []`) + Drop-In C-ABI (`--emit cdylib`):** Community recipes run sandboxed without Fs/Net/FFI access, while `libhexengine.so` + auto-generated `hexengine.h` lets `llama.cpp` or any external harness call HexEngine directly.

---

## 3. Disciplined 4-Milestone Build Plan (Silicon-Gated)

Keep `host/` (`v0.3`) untouched as the stable C baseline and `dsp/` as the lean Hexagon v81 VM. Every milestone requires bit-exact parity + measured silicon proof before advancing:

1. **Milestone 1 — Match/Beat C on `Llama-3.2-1B` (Active Now):**
   - Real single-source ABI (`generated/hex2_blood_abi.h` `#include`d), `0` lint warnings, reusable `SoCWorkerPool`, pure `preflight` + `npu_ir` verifier, composable `service`/`layer` + `Channel<TokenEvent>` core.
   - Add `MADV_DONTNEED` page-cache drop and keep only `ArmOryonIsa` micro-leaves that **measure faster** in paired runs (rejecting anything that regresses on silicon, like `LDXR`/`WFET` cache-line ping-pong).
   - **Gate:** `>= 245–251 tok/s` bit-exact, `0` lint, all `pkg/verify` proofs green, `hwkb audit --strict` clean, `power-saver` restored.
2. **Milestone 2 — Direct `.gguf → NPU` Across Real Models (Kill Offline Python `.hex2`):**
   - `pkg/gguf → preflight (ModelFit) → typed NpuOp IR (+ VTCM/sync/arena proof) → 18C PoolTasks tile packing (Q4_0/Q4_K/Q6_K/Q8_0) → RpcmemBuf (+ MADV_DONTNEED)`.
   - Per-op Oryon CPU fallback for any op `dsp/` doesn't implement yet (Day-1 model compatibility without DSP bloat).
   - **Gate:** Both **`Llama-3.2-1B`** and **`Qwen3-8B`** (plus a second arch/MoE) run directly from `.gguf` with matched PPL/tokens vs `llama.cpp`, `<75 °C` NPU, and measured RSS+DMA.
3. **Milestone 3 — Daily-Driver Usability, Diagnostics & Harness Interop:**
   - Native BPE tokenizer, chat templates, stop tokens, `pkg/grammar` JSON/tool-call masking (`cpu0–5`), `pkg/http` OpenAI/Anthropic SSE server with `pkg/trie` prefix KV reuse, 6s idle CDSP release/resume, and `--emit cdylib --emit-header hexengine.h` (`libhexengine.so` for `llama.cpp`/external harnesses).
   - Built-in `hexnpu diagnose` / bottleneck report (Section 10 below).
   - **Gate:** Usable as daily local backend for coding agents/CLI with zero CDSP hangs, zero KV corruption, and reliable tool calls.
4. **Milestone 4 — Compound Multi-Unit & Modality Multipliers (One at a Time, Gated Against Milestone 3):**
   - Unified `StepBatch(M)` (`EAGLE-3` / `Suffix64` / forced-grammar skipping on HMX's flat `M=4..64` wall).
   - `SharedDmaTensor` Adreno X2-90 offload (`dp4acc` + `21 MiB` GMEM local-read + `UBWC v6` sparse) for `30B MoE` / `48K` KV + `ThermalWrap` live governor.
   - Optional on-device `HxmfV2` packing (`~2.6 GiB` 8B) + overlapped `PF03` rotation.
   - Native multimodal (`pkg/audio` Cohere Nano/Parakeet, `pkg/image`) + `pkg/ui` live `19.2 MHz` SoC Studio.

---

## 4. Verified Snapdragon X2 Elite Silicon Goldmines (`hwkb` Cards)

Every item below is backed by live `qcom,glymur` measurements (`hwkb card hvx|hmx|dma|vtcm|oryon-sme|adreno|fastrpc`) and currently under-used or `0%` wired in standard LLM engines:

1. **`61 MiB` Combined On-Chip Fast SRAM (`8 MiB` VTCM @ `500 GB/s` + `21 MiB` Adreno GMEM @ `873.7 GB/s` + `32 MiB` Oryon FlexCache):**
   - Adreno's `21.00 MiB` GMEM (`4 × 5.25 MiB`, `6.17×` cold DDR, `65.5 °C` peak) is accessible via **`VK_KHR_dynamic_rendering_local_read`** (not compute `32 KiB` LDS) and is `0%` wired in LLMs today—ideal for on-chip KV attention slabs or hot draft/MoE tables while Hexagon keeps `8 MiB` VTCM 100% for weights/activations.
2. **Adreno `UBWC v6` Zero-Block Wire Compression (`365.8–710.1 GB/s`, `0` ALU cycles):**
   - Strictly for `75–100%` zero `8×8` sparse blocks (sparse KV / SwiGLU / MoE deltas); Blood's typed `TensorDensity` prevents ever putting dense weights on UBWC (`0.69×` slowdown trap).
3. **Adreno `TP-256` Texture VLUT (`texelFetch`: `206.4 GB/s` Q4-equivalent, `0` ALU muls):**
   - Ideal for non-uniform / `2D-VQ` codebook cold experts or LM-head rows without hitting ALU `systall` limits.
4. **Hexagon HMX Native `weight.f8` (`20.64 TFLOPS`, `0%` wired in LLM) & `weight.c` (Hardware BitNet Ternary `{0,+1,-2,-1}`, `256 B/tile`):**
   - `weight.f8` halves FP16 KV/outlier payload at identical `20.64 TFLOPS`; `weight.c` runs native 1.58-bit ternary models/drafters with zero unpack overhead.
5. **Hexagon `8× HVX` Parallel `0 µs` Epilogues + `vgather` (`89 GB/s` flat to `64 KiB`) + `vlut4` (`1.83 TB/s`):**
   - Co-schedule `8× HVX` (`1.83–2.16 TFLOPS` native v81 float) concurrently with `HMX` + `DMA64` inside `8 MiB` VTCM; use `vgather` for `<64 KiB` exact `SiLU`/`exp`/`RoPE`/outlier tables and `vlut4` for in-register codebook decoding.
6. **Oryon's 3rd Memory Port (`cpu0–5` = `70.6 GB/s` + `3.16 TOPS` SME; all `18C` = `155.8 GB/s` cold DDR, `8.98 TOPS` SME) + `rpres` (`0%` wired):**
   - Use 18C SME (with `WaitFlag`/futex sleep so `cpu0` IRQs never stall) for bursty cold-DDR matmuls (`LM-Head`, `M=16` verify), while Hexagon runs cool (`44–60 °C`) on the 36-layer body (**Thermal Surfing**).
7. **Unified `19.2 MHz` Hardware QTimer (`52.08 ns`/tick) Across All 3 Units:**
   - Oryon, Hexagon CDSP, and Adreno GPU all read the exact same hardware clock—enabling a single sub-microsecond SoC timeline profiler inside `pkg/hex-lab` + `pkg/tui` that catches DDR cold-ramp dips (`8.7×` if DCVS drops), `cpu0` IRQ stalls, and cross-engine bubbles (`~7–10 µs` via `dma-buf` + `VK_KHR_external_semaphore_fd`, cross `1–2×/tok` max, never per layer).
8. **Silicon Traps Enforced as Blood Types (Zero Repeat Regressions):**
   - Bake `dcvs_v3.latency >= 2` (avoid silent rejection), `DMA64_BYPASS_CACHES = 1` (avoid `3.7×` slowdown), `simple_ondemand` GPU governor (avoid `715 → 468` throttle), Turnip `dp4acc` override (ignore Mesa's false `Accelerated=false` report), `<= 8.00 MiB` VTCM bound, and `<75 °C` NPU / `<85 °C` CPU caps directly into `hex-abi` / `hex-plan` types and `requires` contracts.

---

## 5. Deep Oryon Gen-3 ARM64 ISA Units Missing from Standard `std.simd` (Live `/proc/cpuinfo` & `hwkb caps`)

Probed live across all **18 cores (`4.72 GHz`)** on `X2E-96-100`:
`asimddp`, `i8mm`, `bf16`, `atomics` (LSE), `lrcpc`/`lrcpc3`, `wfxt`, `rpres`, `asimdfhm`, `fcma`, `dcpop`/`dcpodp`, `sve`/`sve2`/`svei8mm`/`svebf16`, `sme`/`smei8i32`/`smef16f32`/`smeb16f32`/`smef32f32`.

Blood's `std.simd` currently exposes 128-bit NEON (`sdot`, `udot`, `swizzle`, `f16`, `fma`). Supporting the deeper Oryon Gen-3 hardware units from the root via a single narrow **`extern service ArmOryonIsa`** (~150 lines of isolated Clang 23 micro-leaves, each paired with a pure Blood `Reference` + `pkg/verify.compare` proof + `hwkb audit --strict`) unlocks 7 major capabilities:

1. **512-bit SME Outer-Product Matrix Engine (`smei8i32`, `smef16f32`, `smeb16f32`, `smef32f32`) on all 18 cores (`SVL = 64 B`, `16×16` ZA tiles):**
   - `8.98 TOPS` + `155.8 GB/s` cold DDR across all 3 memory ports (`cpu0–17`); `5.4×` faster than 12C NEON on `M=64` LM-head and **`4.3×` faster** on 4-ZA `FMOPA` causal FlashAttention (`PR #3A`). Keep strictly per-function (`__attribute__((target("+sme"), noinline)) __arm_locally_streaming __arm_new("za")`).
2. **`i8mm` Inline `2×2` Matrix Multiply (`SMMLA` / `USMMLA`, `3.04 TOPS`, Zero Streaming-Mode Overhead):**
   - Runs inline inside normal NEON without `smstart`/`smstop` transitions (`2.43×` on ARM MoE prefill in `llama.cpp#33872`). `USMMLA` handles unsigned×signed (`U4`/`U8` × `S8`) directly without bias-correction workarounds—ideal for `M=2..8` speculative decode & MoE micro-batches.
3. **Native `bf16` (`BFDOT`, `BFMMLA`, `BFMLAL`):**
   - Direct BF16 dot/matrix ops (`29.6×` on `ple_key`, `+55.3%` prefill in `llama.cpp#33837`) for modern BF16 norms, routers, embeddings, and Cohere/Qwen3/Gemma3 weights.
4. **`asimdfhm` (`FMLAL` / `FMLSL` — Fused FP16×FP16→FP32 Multiply-Accumulate):**
   - Eliminates separate `f16 → f32` widen instructions before FP32 accumulation (2× throughput, half register pressure) in FP16 KV attention, embeddings, and norms.
5. **`fcma` (`FCMLA` / `FCADD` — Hardware Complex Multiply-Accumulate for RoPE):**
   - RoPE is literally 2D complex multiplication `(x0 + i·x1)(cos θ + i·sin θ)`; `FCMLA` executes rotary position embeddings natively in hardware across all 18 cores.
6. **`rpres` (`12-bit` High-Precision `FRECPE` / `FRSQRTE`) — `0%` Wired Yet:**
   - Single Newton-Raphson step reaches full IEEE FP32 accuracy, cutting **RMSNorm (`rsqrt`)** and **Softmax (`1/sum`)** reciprocal latency in half.
7. **`wfxt` (`WFET` — Hardware Wait-For-Event with QTimer Timeout) + `lrcpc3` (ARMv8.9 Acquire/Release) + `LSE` (`1.38×` Faster Barriers):**
   - Replaces burning `yield` spin-loops AND slow Linux `futex` syscalls (`2.4 ms` cold-wake penalty) on the CDSP mailbox (`done_seq`) and `SoCWorkerPool`: a core sleeps in hardware watching a cache line and wakes in **nanoseconds** on write—or exits cleanly at a `19.2 MHz` QTimer deadline with zero kernel syscall and zero `cpu0` IRQ stalls.

> **Mandatory Oryon ISA Guardrails (enforced by `hwkb audit --strict`):** NEVER pass global `+sve` (`0.51×` prefill regression + breaks SME ABI), NEVER use Clang 23 `-march=native` (MIDR bug drops `dotprod`/`i8mm`/`lse`), and NEVER spin-pin workers on `cpu0` without IRQ guard (`WFET`/`WaitFlag` sleep solves this cleanly).

---

## 6. Execution Overhead, Power & Memory Envelope (Honest Targets vs C)

### A. Execution Speed & Overhead (C Parity or Better)
- **Native codegen:** Blood compiles via LLVM/Clang 23 (`--opt 3 --lto thin`) with zero GC and zero hidden refcounting (`24 B` owned buffers; `~618 KB` binary).
- **Verified host wall overhead:** Measured `+3–9 µs` over live Hexagon CDSP (`3.557 ms` DSP vs `3.566 ms` Blood host wall)—tighter than C `hex2_main` (`+10 µs`).
- **Loop proof:** `blood profile --prove` already verifies `100.0%` loop bounds elimination on `blood_dot_q4_0_q8_0` and `exact_row_logit_i8_bytes` (`234.9 tok/s` pure Blood before adding `ArmOryonIsa` SME/`i8mm`/`WFET` leaves).

### B. Power Consumption (Major Win on Snapdragon X2 Laptop)
- **Sustained bulk on cool NPU (`44–60 °C`):** Keeping 36 layers on Hexagon HMX/HVX avoids hammering the 18-core Oryon thermal island (`85–95 °C`), delivering `~219.5 tok/s` on Llama-1B in pure-NPU mode at a fraction of CPU power.
- **Zero burn-spin waste (`wfxt` `WFET` + `WaitFlag`):** Oryon cores enter hardware low-power cache-line wait while CDSP executes (`~75%` of each token) and wake in nanoseconds without kernel `futex` stalls or `yield` spin heat.
- **Dynamic `ThermalWrap` + Idle DCVS Release:** Plugged-in/cool (`<70 °C`) bursts across NPU+CPU+Adreno; battery/warm (`>74 °C`) smoothly ramps `cpu_frac → 0` without CDSP restart; 6-second idle releases CDSP/DCVS cleanly so idle laptop wattage drops to baseline.

### C. Memory Gains (Real Savings + One Honest Caveat)
- **Where Blood saves real RAM:**
  1. **Zero-copy `ReadMap` (`std.os.mmap_ro`):** Eliminates duplicate host copies of `B8` vocab (`256–608 MiB`), `S8` scales, and `FP16` embeddings.
  2. **Drop file page cache after `rpcmem` packing (`MADV_DONTNEED`):** After packing weight tiles from `mmap` into `256 MiB` `rpcmem` arenas, release the file-backed tile pages via `MADV_DONTNEED` so Linux doesn't hold duplicate weight pages alongside DMA arenas.
  3. **Unified-memory `SharedDmaTensor`:** Zero duplicate CPU/GPU/NPU staging buffers across `dma-buf` / `rpcmem` / Vulkan FDs.
  4. **Per-layer mixed-precision `HxmfV2` (`3.25 bpw`) + `Q4_0`/FP8 KV slabs:** Cuts Qwen3-8B weights (`~4.67 → ~2.63 GiB`) and halves `48K` KV RAM (`1.06 → 0.56 B/elem`).
  5. **Shared `pkg/trie` Prefix KV + `pkg/lz4` NVMe spill:** Deduplicates shared system/repo KV across multi-turn chats & parallel agents.
  6. **Zero Python RSS + leak-proof `linear struct` teardown:** Eliminates `150–400 MiB` of Python/FastAPI server overhead and prevents `rpcmem`/SMMU leaks over long daemon uptime.
- **Honest physics caveat:** Quantized active weights and active KV still occupy their real bytes in RAM/DMA (Blood doesn't compress resident bytes by magic—the savings come from eliminating duplicate copies, Python RSS, unused KV prefixes, and enabling safe mixed-precision `HxmfV2`/Q4 KV).

---

## 7. Deep Blood-Lang Superpowers Still Untapped (`blood-lang.org`)

Features verified on `blood-lang.org` that push HexEngine far beyond "safe C":

1. **Refinement Types (`type T = U where ...`) with Zero-Cost Niche Optimization & Exhaustive Narrowing:**
   - Encode Snapdragon X2 hardware invariants directly as types—checked once at the boundary (`.check(x)`), then proven everywhere with zero inner-loop runtime checks and automatic `Option<T>` niche packing:
     - `type VtcmBytes = u64 where self <= 8_388_608`
     - `type HvxAligned = u64 where self % 128 == 0 && self <= 8_388_608`
     - `type HmxTileOff = u64 where self % 2048 == 0`
     - `type DcvsLatencyUs = u32 where self >= 2` *(makes the `latency = 1` silent rejection bug unrepresentable)*
     - `type ArenaId = u8 where self < 24` *(`Option<ArenaId>` = 1 byte!)*
     - `type BatchM = u32 where self >= 1 && self <= 64` *(HMX flat wall; eliminates `m == 0` / `m > cap` checks)*
     - `type OryonPrimeCore = u8 where self >= 6 && self <= 17` *(makes accidental `cpu0` spin-pinning unrepresentable)*
2. **Compile-Time Metaprogramming (`@derive` runs Blood functions at compile time):**
   - **`@derive(Copy, std.SoA)`:** Auto-generates SIMD-friendly Structure-of-Arrays columns (`Candidate.SoA`, KV block summaries, MoE routing tuples) instead of hand-splitting parallel `Vec`s.
   - **`@derive(http.Api)`:** Declarative typed OpenAI/Anthropic/Audio REST endpoints right on a Blood `service`.
   - **`@derive(cli.Command)`:** Zero-boilerplate typed CLI flags.
   - **Custom Blood `@derive`s:** Generate aligned tile codecs, arch dispatchers, or ABI bindings directly at compile time.
3. **First-Class `all`, `race`, `race_ok`, and `scope(max_concurrency = N)`:**
   - `all { run_dsp()?, run_cpu_costream()? }` auto-cancels and joins siblings on any failure (no orphaned workers or CDSP wedging).
   - `race_ok { ... }` cleanly races fast speculative/cache paths against reliable fallbacks with guaranteed cleanup.
   - `scope(max_concurrency = N)` bounds multi-request serving without hand-rolled queues.
4. **Definition-Addressed Incremental Compilation (`.blood/store`):**
   - Edits to one kernel recheck and re-run **only** the definitions and tests that reach it in milliseconds—dramatically speeding up optimization/research loops (`hex-lab`).
5. **One Native UI Across Linux (Omarchy), macOS, and Browser Wasm (`pkg/ui`):**
   - Build `studio/` (live SoC VTCM/HMX/HVX/Oryon/Adreno inspector + chat/audio playground) once in Blood `pkg/ui`, shipping both as a native Omarchy desktop app and a tiny WebAssembly browser UI.
6. **Zero-`unsafe` Range-Proven SIMD & No Lifetime Annotations:**
   - Blood's loop-bound prover removes SIMD bounds checks automatically in safe code (proven faster than hand-tuned C/C++/Rust in `simdjson` `1.42×`, `libdeflate` `1.38×`, `libjpeg-turbo` `1.23×`, `ripgrep` `2.37×`), with lexical view checking and zero Rust `<'a>` lifetime ceremony.

---

## 8. Deep-Root "Bloody" Engine Patterns (Designing the Engine *Around* Blood)

Rather than bolting Blood features onto a C design, root every core subsystem in Blood's strongest primitives:

1. **Silicon Physics as Refinement Types (`pkg/hex-types`):**
   - Replace raw `u32`/`u64` across the engine with refined types (`VtcmOff`, `VtcmSize`, `HmxTileOff`, `ArenaId`, `BatchM`, `DcvsLatencyUs`, `PrimeCoreId`, `SafeNpuTempC`, `Q4GroupDim`) — zero-cost `Option<T>` niche packing, automatic inner-loop check elimination, and compile-time impossibility of violating `hwkb` hardware laws.
2. **Columnar `@derive(std.SoA)` Everywhere Hot Data Lives + Custom Compile-Time `@derive(HexFormat)`:**
   - Store `Candidate.SoA`, `KvBlockSummary.SoA`, and `MoeRoute.SoA` as compiler-generated SIMD columns (zero AoS gather overhead).
   - Use custom compile-time Blood `@derive`s to generate format byte-size proofs, `abi.C`/`abi.Wgsl` headers, scalar `Reference` codecs, and `pkg/verify.compare` harnesses from one 20-line declarative format struct (`Q4_0`, `Q4_K`, `HxmfV2`, `WeightF8`, `WeightC_BitNet`).
3. **Zero-Copy Linear Cache-Coherency Typestates (`linear struct DmaTensor`):**
   - Encode `CpuWritableDma → clean_for_device → DeviceReadableDma → submit_dsp/adreno → DeviceFinishedDma → inval_for_cpu → CpuReadableDma` as linear moves—making missed `dc cvac`/`dc civac` flushes, stale reads, or aliased DMA/Vulkan access compile errors with zero runtime overhead.
4. **Structured `all` / `race_ok` / `scope(max_concurrency = N)` Orchestration:**
   - `all { run_hmx()?, run_oryon_ffn()?, run_adreno_moe()? }` guarantees clean cancellation/join if any unit fails or throttles.
   - `race_ok` races fast speculative/cache/forced-grammar paths against `SafeOracle` fallbacks with automatic cleanup.
5. **Declarative Zero-Boilerplate Edge (`@derive(http.Api)`, `@derive(cli.Command)`, `@derive(std.Json)`, `@derive(bind.Pack)`):**
   - Generate OpenAI/Anthropic/Audio REST routes, typed CLI flags, `ChipProfile` configs, and canonical binary caches directly from Blood types.
6. **Sub-Second Live Silicon Dev Loop (`.blood/store` + `--emit dylib --state-type ResidentState` + `pkg/ui`):**
   - Keep an 8B/30B model + CDSP session resident in memory while Blood's definition-addressed compiler incrementally checks, proves (`pkg/verify`), and hot-reloads a modified kernel/recipe in `<1 s`, plotting the live `19.2 MHz` QTimer SoC timeline inside `studio/` (`pkg/ui` on Omarchy + Wasm).
7. **Capability-Sandboxed Community Recipes (`caps: []`):**
   - Model-specific recipes live as pure `caps: []` Blood packages (`ArchSpec → Vec<NpuOp>`), compiler-guaranteed never to touch disk, network, FFI, or raw CDSP handles.

---

## 9. Practical Modern-Workload Requirements (Grounded)

1. **Shared Prefix & Forkable KV (`pkg/trie` + `pkg/kv`):** Coding agents and parallel subagents reuse 90% of the same system prompt/files; share immutable KV prefix pages zero-copy across requests and rewind cleanly on retries or voice barge-in (`CancelToken` + `SpecKvTracker`).
2. **Polymorphic `LayerState` & `<think>` KV Management:** Support hybrid models (`Recurrent` in VTCM, `SlidingWindow` in GMEM, `GlobalPaged` in DDR/NVMe) and optional `<think>` span eviction/compression at `</think>` so long reasoning traces don't exhaust `48K` KV on turn 2.
3. **Standard Drop-In Compatibility:** Exact BPE tokenizer, chat templates, stop tokens, `pkg/grammar` JSON/tool calls, standard OpenAI/Anthropic HTTP/SSE, and `--emit cdylib` (`libhexengine.so`) so existing apps work without custom APIs.
4. **Laptop-Friendly Shared Daemon:** One daemon owns the single CDSP session (`ActiveCdspSlot`), yields Oryon cores cleanly under OS load/battery (`ThermalWrap`), and releases CDSP after 6s idle.

---

## 10. Built-In Diagnostics, Bottleneck Analysis & Fast Dev Loop (Why Blood Makes Engine Work 5× Easier)

Beyond raw `tok/s`, 80% of real inference engineering is answering three questions fast: **"Why is this model producing bad output?"**, **"Where is the real bottleneck?"**, and **"Did my optimization actually win?"** Blood answers all three natively inside the engine:

### A. "Why is this model outputting bad tokens / NaNs / wrong tool calls?"
- **One-Command Layer/Op Bisect (`hexnpu diagnose`):** Runs the same prompt through Blood's pure scalar `Reference` VM and live Hexagon CDSP (`HEX2_STEP_DUMP`), reporting per-layer cosine, max-abs error, NaN detection, and outlier spikes (`amax > 60000`) to pinpoint the **exact first divergent op**—no manual C `printf`s or throwaway Python diff scripts.
- **Automatic Shrinking & `bt1_` Replay (`pkg/verify.compare` + `Tasks.Deterministic`):** When a kernel, quant unpacker, or KV rollback fails, Blood shrinks the failing input/schedule and emits a deterministic `bt1_` replay token you can re-run offline in milliseconds without risking a CDSP hang.
- **Plain-English Pre-Flight Report (`preflight.blood`, `needs {}`):** Before loading weights, explains exact RAM/DMA/VTCM headroom, unsupported ops/quants, and why the planner chose `PureNpu`, `CoStream`, `HybridGpu`, or `Unsafe`.

### B. "Why is this model slow, and what should I optimize next?"
- **Compiler-Level Proof & Codegen Visibility (`blood profile`):**
  - `--static` & `--prove`: lists exact surviving bounds traps and register spills per function (`100.0%` vs `87.5%` proved).
  - `--fn SUBSTR --asm`: inspects exact generated ARM64 assembly in 1 second.
  - `--alloc`, `--heap-live`, and `@budget(max_heap_allocs: 0, max_buffer_copies: 0)`: catches accidental hot-path allocations or copies automatically.
- **Hardware-Level Bottleneck Breakdown (`TelemetryStatsWrap` + `19.2 MHz` Shared QTimer):**
  - `Hex2StepDesc` already exports `t_norm`, `t_quant`, `t_mat`, `t_mat_wait` (DMA stall), `t_mat_hvx`, `t_dma_idle`, `t_sync_wait`, `t_attn`, `t_swiglu`, `t_hmx`, `weight_bytes`, and `t_total` on the same `19.2 MHz` clock Oryon and Adreno read.
  - Turns raw ticks into an immediate bottleneck diagnosis after any run: **DRAM-bound vs DMA-stalled vs HVX/HMX-bound vs CPU sync-wait vs LM-head vs thermal throttle vs DCVS cold-ramp (`8.7×` dip)**—telling you the *actual* next highest-leverage knob.

### C. "Did my change actually help, and did it break anything else?"
- **Thermally Fair Interleaved Benchmarks (`blood profile --against OLD --runs 6` & `blood bench --compare REF`):** Runs old and new binaries interleaved in pairs so thermal drift never fakes a speedup, and exits non-zero on instruction, allocation, or copy regressions.
- **Millisecond Incremental Dev Loop (`.blood/store` + `--emit dylib --state-type ResidentState`):** Edits recheck and re-test only affected definitions in milliseconds; hot-reload swaps kernels/policies onto an already-loaded model & CDSP session without waiting to reload multi-GB weights.
- **Zero-Regression Guardrails (`blood lint` + `pkg/verify.breaks` + `hwkb audit --strict`):** Catches swallowed errors, integer underflows, missing `requires`, mutated-spec regressions, and Snapdragon silicon traps automatically before touching live hardware.

---

## 11. Zero-C Host Boundary & Direct NPU Improvement Levers

### A. Verified Zero-C Host Boundary & Blood-on-DSP Discovery (`nm -D libcdsprpc.so` + Live `hexagon-clang` IR Test)
- **Direct `/dev/fastrpc-cdsp` ioctls (or `libcdsprpc.so`) from Blood:** `/usr/include/misc/fastrpc.h` exposes the entire CDSP interface as 13 mainline Linux `ioctl`s (`ALLOC_DMA_BUFF`, `INIT_CREATE` unsigned PD, `MEM_MAP`/`UNMAP`, `INVOKE`, `SET_OPTION` `FASTRPC_POLL_MODE`, `GET_DSP_INFO`). Replacing `fastrpc_shim.c` + `hex2_stub.c` + `hex2_format.h` (and optionally `libcdsprpc.so` itself via `pkg/fastrpc-blood` + `apps_std` reverse-RPC) eliminates ~915 lines of C/headers and `LD_LIBRARY_PATH` fragility.
- **Cache maintenance:** Test Linux `DMA_BUF_IOCTL_SYNC` on `rpcmem_to_fd` directly from Blood (zero C); keep a minimal 6-line `.S` userspace `dc cvac`/`dc civac` leaf only if `ioctl` adds measurable latency on 16-layer co-streaming.
- **Direct `libvulkan.so` + `pkg/gpu` + `abi.Wgsl`:** Zero Vulkan C host wrapper; only GPU-side WGSL/SPIR-V shaders run on Adreno `ir3`.
- **Verified Live — Blood Compiles Directly to `elf32-hexagon` v81 VLIW via Podman `hexagon-clang`:**
  - `blood build --target wasm32-unknown-unknown --emit ir` outputs 32-bit little-endian LLVM IR (`p:32:32`) with `noalias`/`readonly`/`align` attributes and hoisted `requires` checks.
  - Rewriting the module triple/datalayout to `hexagon` and compiling with Podman `/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04/Tools/bin/hexagon-clang -mv81 -mhvx -mhvx-length=128B -O3 -c -x ir` emits real `elf32-hexagon` VLIW hardware loops (`loop0`/`:endloop0`) with zero inner-loop bounds checks!
  - **5 concrete gains of Blood on BOTH sides of FastRPC (`Host Blood ↔ DSP Blood`):**
    1. **One shared `vm_core.blood` (deletes `host/hex2_ref_vm.c`):** Same Blood VM compiles to host (`provide { ScalarHvx, ScalarHmx, SimDma64 }` for exact `pkg/verify` proofs) AND to Hexagon v81 (`provide { LiveHvx8, LiveHmxV81, LiveDma64 }`)—zero VM drift.
    2. **Linear `VtcmLease` & `DmaInFlight` double-buffering:** Compiler enforces `dmpoll` before compute, prevents VTCM double-buffer aliasing, and encodes `DMA64_BYPASS_CACHES = 1` as a type (making the `3.7×` `bypass=0` trap impossible).
    3. **Zero CDSP PD crashes on contract faults:** A 10-line QuRT `__blood_trap` stub returns `mb->status = err` cleanly instead of wedging `/dev/fastrpc-cdsp`.
    4. **Tighter VLIW packetization:** Blood's `noalias`/`readonly`/`align` IR + hoisted `requires` + `@inline(always)` monomorphization give `hexagon-clang -O3` stronger aliasing proofs and remove `switch` dispatch bubbles.
    5. **Whole-wire deterministic verification:** Host Blood + DSP Blood share the exact same Blood ABI structs directly and run together inside one `blood test --engine vm` process to prove the entire Host↔Mailbox↔DSP↔Co-Stream protocol deadlock-free before loading `.so` onto silicon.
- **Exact irreducible non-Blood leaves:** Hand-scheduled Qualcomm HVX/HMX/DMA64 intrinsic micro-kernels (`Q6_V...`, `Q6_acc_mx...`, `dmlink`/`dmpoll`, `HAP_power_set` in `dsp/`) and optional ARM `SME`/`i8mm`/`bf16`/`fcma` leaves *only* where pure Blood NEON leaves verified measured speed on the table.

### B. Concrete Ways to Make the Hexagon v81 NPU Faster & Better (Backed by `hwkb`)
1. **Long pre-chained `DMA64` `dmlink`/`dmpoll` rings (`DMA64_BYPASS_CACHES = 1`):** Eliminates short-chain scalar prep stalls (up to `96 µs` on `Op 27`) and avoids the `3.7×` `bypass=0` slowdown.
2. **True `0 µs` `8× HVX || HMX || DMA64` overlap inside `8 MiB` VTCM:** Run `8× HVX` (`1.83–2.16 TF` float, `vgather` `89 GB/s` flat to `64 KiB` for `SiLU`/`exp`/`RoPE`/outliers, `vlut4` `1.83 TB/s`) concurrently with `HMX` instead of serializing them.
3. **Exploit HMX's flat `M=4..64` wall (`weight.n:2x` `82.71 TOPS`, `36L = 27.68 ms` @ `M=64` vs `27.19 ms` @ `M=1`):** Feed speculative (`EAGLE-3`/`Suffix64`/forced-grammar) and multi-request batches into `StepBatch(M)` for `2×–3×` real decode gain.
4. **Wire HMX native `weight.f8` (`20.64 TFLOPS`, `0%` wired yet) & `weight.c` (BitNet ternary, `256 B/tile`):** Halves FP16 KV/outlier payload at identical compute rate and unlocks zero-unpack ternary drafters/models.
5. **Lock-free 64-slot SPSC ring (`0.156 µs` submit, `1.5–3.3 µs` RTT) + `PF03` overlapped host rotation:** Overlap `H_128·D` rotation + U8 packing on Oryon while CDSP runs the prior slab (`-46 ms` at `pp512` HXMF), keeping `dcvs_v3.latency >= 2` + `HAP_DCVS_VCORNER_MAX` pinned only during active bursts (avoiding the `8.7×` DDR cold-ramp dip) and releasing cleanly after 6s idle.

---

## 12. Pre-M4 Blood-Native Cleanup & Parallel Compute Upgrades (Audited Post-M3)

Before implementing `M4a` (`StepBatch(M)` continuous batching + speculative decode), eliminate the remaining C-era habits audited in the M3 codebase and adopt Blood's untapped parallel compute primitives.

### A. 5 Old-C Habits to Eliminate Before M4a
1. **Workspace Capability Firewall & Separate `hexnpu.cabi` (Blood's `bsqlite` / `bsqlite.cabi` Pattern):**
   - Split the single FFI-privileged `package.blood` into a Blood workspace:
     - `hexnpu-ir` (`caps: []`) — preflight, NPU IR verifier, `.hex2` codec, GGUF graph compiler
     - `hexnpu-tok` (`caps: []`) — BPE tokenizer, chat templates, JSON Schema automaton
     - `hexnpu-cdsp` (`ffi` only) — linear CDSP/DMA/Oryon hardware layer
     - `hexnpu-serve` (`.Net`, `.Clock`) — native Blood wire interop (`pkg/http` HTTP/2 + SSE + WebSockets, `pkg/grpc`, `pkg/jsonrpc`, `pkg/arrow` IPC)
     - `hexnpu-cabi` *(optional, separate)* — only if an external caller needs an in-process `.so` via `blood build hexnpu.cabi --emit cdylib --emit-header`; zero `@export` restrictions or C lock glue inside the core engine.
   - Custom model architecture recipes and sampling plugins load via Blood-native `blood build --emit dylib --export-rt` instead of a C-ABI plugin boundary.
2. **Typed Per-Domain Error Enums (Delete Negative `errno` Codes):**
   - Replace catch-all `NpuError.* { code: -37i32 | -61i32 | -70i32 }` with typed per-domain enums (`GgufError.UnsupportedArch { arch }`, `SchemaError.InvalidJson`, `SessionError.Busy`, `PrefillError.EmptyPrompt`) for exhaustive `catch` and direct HTTP status mapping.
3. **One Effect-Driven Core Loop (`EngineRunner` / `StepBatch(M)`):**
   - Collapse the 4 duplicated `prefill -> decode -> sample` loops (`pipeline.blood`, `diagnose.blood`, `server.blood`, `capi.blood`) into one core runner parameterized by `needs { Telemetry, Sampler, StopPolicy }`.
   - `hexnpu diagnose` becomes `provide { Telemetry = QTimerProfiler }` around the exact same engine loop—preventing drift bugs (like M3 `P0-8`) and letting SSE reuse the persistent worker pool (`WorkerLane`).
4. **Single-Owner CDSP Actor + Blood Task/`Waker` (Delete Global C Lock & `pthread_t`):**
   - Replace `g_cdsp_process_lock` and `fshim_serve_start`'s `pthread_t` + `usleep(50)` polling loop in `c_src/fastrpc_shim.c` with a single Blood channel/actor owning the `linear CdspSession` exclusively (clean queueing for HTTP/WebSockets/gRPC/`StepBatch(M)`).
5. **Use Blood Stdlib/Packages Instead of Hand-Rolled Plumbing:**
   - Replace manual JSON string building, manual CLI loops, and ad-hoc cache/logging code with `@derive(std.Json)` request/response structs, `pkg/cache` (bounded LRU/TinyLFU), `pkg/metrics` (Prometheus TTFT/TPOT/thermal histograms), `pkg/log`/`pkg/otel`, and `pkg/config`.

### B. 6 Untapped Blood Parallel & Compute Primitives for M4
1. **`std.tasks.par_map_dynamic` (Work-Stealing Across Heterogeneous Oryon Cores):**
   - Snapdragon X2 Elite pairs **12 Prime + 6 Performance** cores; replace static `par_for_chunks_mut` in GGUF packing, LM-head rows, and `StepBatch(M)` slots where P-core stragglers stall Prime cores.
2. **Structured Heterogeneous Orchestration (`all { ... }` / `race { ... }` / `with_timeout`):**
   - Express concurrent NPU + CPU co-stream + GPU offload branches and 30s hardware timeouts with structured cancellation and guaranteed sibling join instead of manual epoch/timeout state machines.
3. **`@derive(std.SoA)` + `std.simd.*`:**
   - Store `StepBatch(M)` sequence state, KV page tables, top-K candidates, and grammar mask tables as compiler-generated Struct-of-Arrays for L1/L2 cache-line density and direct SIMD loads.
4. **`std.tasks.Tasks.Deterministic` + `std.tasks.SimClock`:**
   - Test `server.blood` (6s idle CDSP release/resume, SSE cancellation, `429` busy bursts) and the M4 `StepBatch(M)` scheduler deterministically in `<1 ms` with virtual time and zero real-time sleeps.
5. **`pkg/gpu` (With Built-In CPU Simulator) + `abi.Wgsl`:**
   - Build and formally test the M4b Adreno X2-90 (`HybridGpu`) backend deterministically on CPU before running on live Turnip/Vulkan.
6. **`std.sys.Uring` (`io_uring`) + `blood profile --profdata` (PGO) + `--compare TAG`:**
   - Async non-blocking GGUF shard / KV disk streaming (`Poll` fallback built in), Profile-Guided Optimization on hot decode/tokenizer/LM-head paths, and automated exit-code-2 CI performance regression gates.

### C. `HxmfV2` — Automatic Blood-Native Compiled Shader-Cache Behind `.gguf` (M4c)
- **User input stays standard `.gguf` (`pkg/gguf`) — zero manual format conversion:** `HxmfV2` is an automatic on-device compiled cache keyed by source `.gguf` `mtime`/`ctime` + `ChipProfile` hash (`<80 ms` warm `mmap_ro`/`io_uring` load).
- **Separate container/cold compression from live NPU slabs:**
  - **Manifest & parity certificate (`@derive(bind.Pack)`):** Canonical binary header, per-layer `TileFmt` plan, FWHT seeds, and `SafeOracle` parity certificate — zero hand-written C container parser, round-trip proven via `pkg/verify`.
  - **Cold / disk-only compression (`pkg/lz4`, `pkg/snappy`, `std.compress` Zstd):** Compress sparse outlier indices, 2-bit FWHT LM-head sketches, tokenizer tables, and parked KV-cache snapshots on disk.
  - **Live NPU weight slabs (`@derive(abi.C, abi.Wgsl)`, NEVER LZ4/Zstd-compressed):** Pre-aligned (`128 B` / `4 KiB`) raw silicon-native tiles mapped zero-copy straight to `DMA64` (`DMA64_BYPASS_CACHES=1`), avoiding GGUF's `G=32/128` grouped-scale `9×–30×` HMX penalty.
- **Declarative `TileFmt` + `SafeOracle` Auto-Mixed-Precision:**
  - One Blood `@deriver` generates byte-size `requires` proofs, `abi.C`/`abi.Wgsl` layouts, scalar `Reference` dequantizers, and `pkg/verify.compare` proofs across `WeightN2x` (`82.71 TOPS`, `row-sc` + FWHT + `<0.1%` `SEG_SRAM` outliers), `WeightF8` (`20.64 TFLOPS` E4M3 FP8 for sensitive layers/KV), `WeightC` (`256 B` BitNet ternary), `WeightUbit` (`128 B`), `HvxW4G32`, and `AdrenoUbwc`.
  - First run packs each layer to the tightest HMX-native format, verifies activation/logit parity against `SafeOracle`, promotes only sensitive layers to `WeightF8`/`W8`, and caches the verified `HxmfV2` slabs on disk.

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

## 3. Disciplined 3-Stage Climb (Prove Each Layer on Silicon)

1. **Stage 1 — Verified Core & Direct GGUF (`experiments/blood-host/`, active now):**
   - Clean ABI (`generated/hex2_blood_abi.{h,wgsl}` actually `#include`d), `0` lint warnings, reusable `SoCWorkerPool`, pure `preflight` safety estimator, typed `NpuOp` IR + VTCM/sync/arena verifier, composable `service`/`layer` + `Channel<TokenEvent>` streaming core.
   - Direct `.gguf → NPU` (no Python `.hex2`) proven on **both `Llama-3.2-1B` (`>=250 tok/s`) and `Qwen3-8B`** (with `Q4_K`/`Q6_K` + optional on-device `HxmfV2` + `PF03` overlapped host rotation).
2. **Stage 2 — Compound Multi-Unit & Non-Traditional Speedups:**
   - Unified `StepBatch(M)` (`EAGLE-3` + `Suffix64` + forced-grammar skipping + continuous batching on HMX's flat wall).
   - `SharedDmaTensor` zero-copy `Adreno X2-90` (`dp4acc` + `abi.Wgsl`) offload for MoE/30B overflow + `ThermalWrap` live governor.
   - Hierarchical block-summary KV + activation-driven `DMA64` sparsity + `LWT-SE` wavefronts gated by `OracleGateLayer`.
3. **Stage 3 — Full Platform & Ecosystem:**
   - `pkg/trie` + `pkg/cache` + `pkg/kv` + `pkg/lz4` Radix Prefix KV (RAM + NVMe).
   - Native multimodal (`pkg/audio`, `pkg/flac`, `pkg/image`) + `pkg/grammar` on `cpu0–5` + `pkg/http` OpenAI/Anthropic SSE/WS + `pkg/tui` live SoC studio + `--emit cdylib` (`libhexengine.so`).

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

# AGENTS.md - Blood Thinking & Root Blood-Native Architecture (`experiments/blood-host/`)

This experiment explores replacing HexEngine's C host runtime (`host/`) with **pure, idiomatic Blood** while keeping `host/` untouched. Do not treat Blood as "C with nicer syntax." When working in this directory, **flip the arrow**: **Blood is the source of truth** for memory ownership, shared binary ABIs, hardware lifecycle states, IR verification, concurrency, and formal correctness; C, Hexagon C, GLSL/SPIR-V, and ARM SME are reduced strictly to minimal ISA/driver leaf shims.

---

## Keep Core lean and compatible

Resolve chip capabilities and model policy once during load. Keep hardware probes, file access and model selection out of token generation. Prefer a shared Blood implementation across model families. Add a specialized path only when a measured benefit or a hardware requirement justifies it.

Preserve GGUF inputs, the HEX2 binary layout and HXMF v2 cache compatibility. Test cold compilation and warm reuse when changing packing or device selection. Check the generated host and DSP layouts and exercise several model families before claiming a general improvement.

## 1. Why Blood Fits a Heterogeneous SoC Inference Engine Better Than C

Snapdragon X2 Elite inference is a **concurrent heterogeneous system** coordinating three asymmetric memory/compute domains simultaneously:
1. **Hexagon v81 CDSP** (8× HVX + HMX + 8 MiB VTCM + FastRPC SMMU DMA arenas)
2. **Oryon Gen-3 CPU** (12 Prime + 6 Perf ARM64 cores with NEON `sdot`/`f16` + 512-bit SME)
3. **Adreno X2-90 GPU** (Vulkan `dp4acc` / WGSL compute pipelines)

In C, coordinating these domains turns into global mutable state (`static bnpu_state_t G`), boolean flag soup (`opened`, `inited`, `mapped`, `serve_started`), manual `pthread`/`futex` barriers, duplicate struct definitions across `host/`, `dsp/`, and `gpu/`, and silent boundary bugs that pass 63-token smoke runs. Blood eliminates those failure classes at compile time and via built-in formal verification.

---

## 2. Root Blood-Native Architecture Roadmap

Everything in `experiments/blood-host/` moves toward these 7 root pillars (no old C inference-engine habits):

### Pillar 1: Direct `GGUF -> NPU` (Eliminating Python `.hex2` Offline Compilation)
- Today, `tools/hex2_compile.py` offline-compiles GGUF into `.hex2`.
- Long-term, Blood's built-in **`pkg/gguf`** (`std.os.mmap_ro` → `gguf.inspect` + `gguf.TensorIter`) + pure-Blood tile packers stream directly from `.gguf` into `rpcmem` CDSP arenas on load (zero Python compiler, zero duplicate multi-GB `.hex2` disk footprint).
- Until all tile packers (`Q4_K`/`Q6_K` HVX/HMX layouts) move into Blood, `.hex2` is mapped **zero-copy** via `std.os.mmap_ro` (`linear struct std.ReadMap`) and parsed/patched 100% in Blood - never in C.

### Pillar 2: Pure `needs {}` Pre-Flight Model Safety Estimator + `OracleGateLayer`
- **Before touching FastRPC, CDSP, or DMA**, a 100% pure function (`needs {}`, zero FFI/IO - testable in VM and `pkg/verify`) inspects model metadata + `HwCaps` (RAM, 8 MiB VTCM, 24×256 MiB arena limit, 3.8 GiB CDSP VA budget, KV cache size) and returns a typed **`ModelFit`**:
  - `ModelFit.PureNpu { dsp_bytes, arenas, kv_bytes, vtcm_peak }`
  - `ModelFit.CoStream { cpu_r, dsp_bytes, cpu_bytes, arenas, kv_bytes, vtcm_peak }`
  - `ModelFit.HybridGpu { gpu_layers, dsp_bytes, kv_bytes }`
  - `ModelFit.Unsafe { reason }` (refuses unsafe loads before a single DMA page is mapped!)
- **`OracleGateLayer`**: A composable wrapping layer over `LmHeadService` that transparently checks fast approximate heads (e.g., 2-bit FWHT sketch) against the exact INT8 oracle (`exact_argmax`) and records/gates divergences without modifying generation code.

### Pillar 3: Typed `enum NpuOp` IR + Pure `needs {}` VTCM / Arena / Sync Verifier
- Never mutate raw C bytecode arrays blindly. Represent every DSP layer-VM program as a typed **`Vec<NpuOp>`** (`RmsNorm`, `MatMul`, `Attention`, `SwiGlu`, `CpuExport`, `CpuAdd`, `Halt`).
- Run a **100% pure `needs {}` IR Verifier** (`verify_npu_ir`) before lowering to `Hex2VmInst`:
  1. **VTCM safety:** proves peak VTCM footprint (`sram_bytes` + activation slots + double-buffered weight tiles) `<= 8 MiB`.
  2. **Co-stream sync balance:** proves every `CpuExport` is paired 1:1 with a matching `CpuAdd` in the same layer (zero deadlocks, zero dangling exports).
  3. **DMA arena bounds:** proves every `MatMul`'s `arena < n_arenas` and `w_off + rows * tile_bytes <= arena_sizes[arena]` (zero OOB SMMU faults).
  4. **Tile alignment:** proves every `MatMul` / `SwiGlu` width aligns to `HEX2_TILE_ROWS = 32`.
- Lower verified `Vec<NpuOp>` → `Vec<Hex2VmInst>` bytes, backed by `pkg/verify` + `verify.breaks` mutation tests proving every verifier rule catches real injected bugs.

### Pillar 4: Real Composable `service` + Wrapping `layer` Stack
- Generation logic (`generate_stream`) never branches on `if cpu_r` or `if use_sketch`. It depends strictly on typed services:
  - **`ComputeBackend`** (`LivePureNpuBackend`, `LiveCoStreamBackend`, `AdrenoGpuBackend`, `MockComputeBackend`)
  - **`LmHeadService`** (`Sketch2BitLmHead`, `ExactInt8LmHead`, wrapped by `OracleGateLayer`)
  - **`SamplerService`** (`PureSamplerLayer`, optionally wrapped by grammar constraints)
  - **`TelemetrySink`** (`TelemetryWrap`, `NullTelemetry`)
- Stateful layers borrow `view std.sync.Mutex<T>` or `@interior_mut Atomic<T>` (never `mut` captures), preserving linear resource ownership in the caller.

### Pillar 5: Streaming Core (`Channel<TokenEvent>` + `CancelToken` + `ActiveCdspSlot` + `SoCWorkerPool`)
- Output tokens flow over a typed **`std.sync.Channel<TokenEvent>`** (`Sink<TokenEvent>` producer → streaming consumer) with structured cancellation via **`std.tasks.CancelSource` / `CancelToken`** (instant stop on client disconnect, EOS, or thermal trip).
- **`ActiveCdspSlot`** enforces the Snapdragon hardware law: strictly **one live `linear struct CdspSession`** at a time, with compiler-enforced `serve_stop` → `cdsp_release` → `munmap` → `cdsp_close` → `rpcmem_free` teardown.
- **`linear struct SoCWorkerPool`** replaces ad-hoc per-token `fork` lists and fixed `step_flags[n_decode]` arrays with a reusable, unbounded streaming pool using `std.sync.Semaphore` + `CachePadded<Atomic<u32>>` + `WaitFlag` + `CancelToken` (zero per-token spawns/mallocs, parked during LM-Head).

### Pillar 6: Shared C, DSP and GPU layouts
- Define shared layouts, including `Hex2SeqTable`, in `packages/hexnpu_ir/src/abi_types.blood`. After a change, rebuild `hexnpu` and run `.blood/hexnpu emit-abi` from `experiments/blood-host/`.
- This regenerates the repository's `include/hex2_blood_abi.h` and the workspace's `packages/hexnpu_cdsp/generated/hex2_blood_abi.wgsl`. The native CLI test compares the C header byte for byte.
- `include/hex2_format.h` includes the generated header for the host and DSP. C11 assertions check the size and every field offset of the volatile mailbox and the 128-byte-aligned MoE route.
- `@derive(bind.Pack)` handles Blood-native binary snapshots, sketch cache headers, and IPC framing.

### Pillar 7: `ResidentState` vs Hot-Reloadable `StepPolicy` + Async `cpu0–5` `pkg/grammar`
- Separate long-lived **`ResidentState`** (mapped `.hex2`/`.gguf` `ReadMap`s, `CdspSession`, `SoCWorkerPool`, 2-bit sketch tables) from hot-reloadable **`StepPolicy`** (sampling, speculative acceptance, co-stream split policy, telemetry formatting) so `blood build --emit dylib --state-type ResidentState` reloads policies in milliseconds without reloading multi-GB weights or restarting CDSP.
- Run structured output / JSON grammar state machines (`pkg/grammar`) asynchronously on Perf cores (`cpu0–5`) overlapped with Hexagon CDSP decode so constrained decoding adds zero critical-path latency, served via first-party `pkg/http` / `pkg/tui`.

---

## 3. The Minimal ISA Boundary (What Stays Outside Blood)

Blood targets ARM64 (`aarch64-linux-gnu`) with NEON (`sdot`, `udot`, `swizzle`/`tbl`, `widen`, hardware `f16`). Keep strictly these 4 narrow boundaries outside Blood:

| Domain | Language / Toolchain | Boundary |
|---|---|---|
| **Hexagon v81/v79/v73 CDSP kernels** (`dsp/`) | Hexagon C in Podman (`ghcr.io/snapdragon-toolchain/arm64-linux:v0.8`) | `#include`s generated ABI headers |
| **Adreno X2-90 GPU shaders** (`packages/hexnpu_gpu/`) | Vulkan `dp4acc` / SPIR-V (`adreno_vk_shim.c`) | Narrow `dlopen` Vulkan leaf |
| **ARM64 ISA micro-leaves** (`packages/hexnpu_cdsp/c_src/oryon_isa.c`) | Clang C (`__arm_locally_streaming` + `AT_HWCAP2` runtime dispatch) | Narrow SME/NEON/cache-maintenance leaves; FastRPC itself is 100% pure Blood (`fastrpc_dyn.blood`) |

---

## 4. Workflow, Verification & Hardware Safety (Blood `0.0.30`)

1. **No FastRPC staging needed:** `fastrpc_dyn.blood` loads `libcdsprpc.so` dynamically at runtime (no `LD_LIBRARY_PATH` or staged SDK headers required).
2. **Inner loop & proofs:**
   - Pure/VM proofs: `blood test --engine vm packages/hexnpu_ir packages/hexnpu_tok`
   - Use `BLOOD_TEST_VM=1 blood test` to run pure tests in the VM and host tests, including the ABI file comparison, natively.
   - Run `blood test` and `blood test --guard` for the full native suite. Guard pages and filesystem access require native execution.
   - Sanitizers on Linux ARM64: `blood test --ubsan packages/hexnpu_ir packages/hexnpu_cdsp packages/hexnpu_cabi packages/hexnpu_serve` and `blood test --asan packages/hexnpu_ir packages/hexnpu_cdsp packages/hexnpu_cabi packages/hexnpu_serve`
3. Run `blood check`, `blood lint packages/` and `blood lint --dead --entry hexnpu_serve.main packages/`. Expect zero findings and zero dead definitions. Build the CLI with `blood build packages/hexnpu_serve/src/hexnpu.blood --release --opt 3 --lto thin -o .blood/hexnpu` and smoke-test the `packages/hexnpu_cabi` cdylib.
4. **Hardware safety (Snapdragon X2 Elite):**
   - NEVER `kill -9` a live CDSP process; NEVER `rmmod fastrpc`; strictly ONE CDSP session at a time (`ActiveCdspSlot`).
   - Always restore `powerprofilesctl set power-saver` via shell `trap` after `performance` benchmarks.
   - See [MILESTONES.md](MILESTONES.md) for the single living Core roadmap and verified baselines.

---

## 5. Production Blood Author Idioms (From `anomalyco/blood/apps/{bgrep,bfd,bdu,bjq,bawk2}`)

1. **Subtraction-Form `requires` Bounds Proofs (`bgrep/prefilter.blood`):**
   - Always write `requires at <= d.len && d.len - at >= N` instead of `at + N <= d.len`. Addition can overflow `u64` and blocks Blood's prover from eliminating bounds checks; subtraction form lets `blood profile --prove` hit **`100%` trap-free** on `sketch_score_block32` and `fwht128_blocks`.
2. **Hygienic Compile-Time `@deriver` + `quote { ... }` (`bawk2/defs.blood`):**
   - Use `@deriver` over `std.meta.Schema` + `quote { ... }` to auto-generate bidirectional opcode/tag codecs (`NpuOp`, `TileFmt`, `GgmlType`) with compile-time variant caps - zero manual magic tag constants or encode/decode drift.
3. **`@cold` Slow-Path + `@inline(always)` Fast-Path Splitting (`bdu/sum_fast.blood`, `bgrep/prefilter.blood`):**
   - Mark error handling, fallback paths, and startup setup `@cold` while keeping hot decode/SIMD helpers `@inline(always)` + `@overflow(wrap)` so hot loops stay compact inside ARM64's `64 KiB` L1I cache.
4. **Compiled Fast-Path Plans With Explicit Deoptimization Points (`bjq/plan.blood`, `bawk2/ir.blood`):**
   - Compile a typed execution `Plan` upfront that takes the zero-alloc streaming fast path (`Sketch2Bit`, `CoStream`, `StepBatch`) and deoptimizes cleanly to `SafeOracle` only on rare triggers (e.g., outlier spikes `amax > 60000`, NaN logits, or unsupported ops).
5. **`mtime`/`ctime`-Validated On-Disk Artifact Cache (`bgrep/fragments.blood`):**
   - Cache packed `.gguf` tiles and 2-bit FWHT sketches keyed by source `mtime`/`ctime` + `ChipProfile` hash (`@derive(bind.Pack)`) so repeat runs drop `Qwen3-8B` cold start from `~1.36 s` to `<80 ms` automatically without manual offline `.hex2` scripts.
6. **Explicit `caps` / `test_caps` Sandboxing & Numbered Dependency Layers (`bawk2/package.blood`):**
   - Declare minimal `caps` / `test_caps` in `package.blood` and structure modules in acyclic layers (`Layer 0 std-only → Layer N host/edge`) so `preflight` and `npu_ir` stay strictly pure and zero-C.

<p align="center">
  <img src="assets/hexengine-banner.png" alt="HexEngine — On-device AI inference in Pure Blood for Snapdragon" width="820" />
</p>

# HexEngine `v0.4`

**Three silicon engines. One chip. Connected in Pure Blood.**

HexEngine is an open-source, on-device AI inference engine built directly for **Snapdragon** silicon — unifying the **Hexagon v81 NPU** (`HMX` + `8× HVX` + `8 MiB VTCM`), **18-Core Oryon CPU** (`512-bit ARMv9.2 SME`), and **Adreno X2-90 GPU** (`Vulkan dp4acc`) from first principles in **Pure Blood** — with **zero Python**, **zero C FastRPC wrapper** (`-4,060 LOC` C/SDK deleted), **zero `libcdsprpc.so` link dependency**, and **`0 W` idle** (6-second CDSP auto-release).

**Freshly hatched, rough edges.** This is an active research engine, not a finished `1.0` drop-in. Formats, flags, and kernels evolve as we measure more of the hardware.

**Not a race against [llama.cpp](https://github.com/ggml-org/llama.cpp).** `llama.cpp` is a battle-tested runtime built with years of engineering to run reliably everywhere. We respect it deeply, use its GGUF format and quantization specs, and include `llama.cpp` CPU (`-t 12`) on the exact same laptop and GGUF files as a familiar reference ruler showing what unlocking Hexagon NPU + Oryon SME buys over CPU-only execution.

> Earlier prototypes are preserved at tag [`v0.1-archive`](../../tags); the standalone C reference host remains in `host/`.

---

## Verified Silicon Results (`Snapdragon X2 Elite`)

Measured live on **Snapdragon X2 Elite Extreme (`X2E-96-100`)**, ASUS Zenbook A16, 48 GB LPDDR5X, Linux `7.3`, **zero environment variables required** on the Pure Blood runtime. Host RSS is always reported separately from NPU DMA-BUF.

### 1. Prefill Speed (`pp512` · Same Laptop & GGUFs vs `llama.cpp` CPU `-t 12`)

| Model (GGUF) | HexEngine (NPU + SME) | `llama.cpp` CPU (`-t 12`) | Gain vs CPU-Only |
| :--- | :---: | :---: | :---: |
| **Qwen3-8B** (`Q4_K_M`, uncapped) | **`708.7 tok/s`** | `165.6 tok/s` | **`4.28×`** |
| **Qwen3-8B** (`Q4_K_M`, default thermal cap) | **`516.5 tok/s`** | `165.6 tok/s` | **`3.12×`** |
| **Qwen2.5-1.5B** (`Q4_K_M`) | **`3,251 tok/s`** | `916 tok/s` | **`3.55×`** |
| **Llama-3.2-1B** (`Q4_0`) | **`5,155 tok/s`** | `1,635 tok/s` | **`3.15×`** |

*Note: On this Linux `7.3` machine, `llama.cpp`'s own Hexagon backend detects `HTP0` and hangs before loading any model, so CPU `-t 12` is our honest same-hardware baseline.*

### 2. Decode (`tg64`, `M=1`) & Native Hexagon v81 HMX `weight.c` 2-Bit

Native HMX 2-bit (`weight.c`, `{0, +1, -2, -1}`, `0 ULP` verified on `hexagon-sim --mv81`) compresses middle-layer projections right on the NPU weight stream while protecting sensitive layers:

| Model | HexEngine Decode | `llama.cpp` CPU (`-t 12`) | Footprint & Speculative Bonus |
| :--- | :---: | :---: | :--- |
| **Qwen3-8B** (`weight.c` 2-bit HMX) | **`~44.1 tok/s`** active (`21.28 ms` DSP, `69 °C`) | `26.1 tok/s` (`Q4_K_M`) | **`1.69×`** · **`-1.06 GiB`** DSP weights (`2.20 GiB` DSP) · **`50.6 tok/s`** Suffix64 code (`1.94×`) |
| **Qwen3-8B** (`Q4_K_M`, exact same quant) | **`35.1–36.1 tok/s`** | `26.1 tok/s` | **`1.38×`** · **`1.89–1.98 GiB`** warm host RSS (`4.6×` lower than C host) |
| **Qwen2.5-1.5B** (`Q4_K_M`) | **`179–181 tok/s`** | `119.6 tok/s` | **`1.51×`** |
| **Llama-3.2-1B** (`Q4_0`) | **`254.7 tok/s`** | `165.8 tok/s` | **`1.54×`** · **`282.3 tok/s`** EAGLE-3 prose · **`404.0 tok/s`** Suffix64 code (`2.44×`) |

### 3. On-Device Speech ASR (Cohere Transcribe · Live Hexagon v81 NPU)

Zero Python, zero external audio libraries — WAV→Mel→Conv2D subsampling runs in Pure Blood (`hexnpu_ops.blood`) feeding Hexagon v81 HMX + tiled bidirectional attention (`VTCM FP16`):

| Model | Arabic (`8.77 s` clip) | English (`3.11 s` clip) | Notes |
| :--- | :---: | :---: | :--- |
| **Cohere Transcribe Nano** (`456M`) | **`184.2× RT`** (`47.6 ms`, `54 °C` NPU) | **`157.1× RT`** (`19.8 ms`) | Live `POST /v1/audio/transcriptions` |
| **Cohere Transcribe v2** (`2B`) | **`79.4× RT`** (`110.5 ms`, `58 °C` NPU) | **`71.1× RT`** (`43.7 ms`) | **`3.44×`** over our v1 baseline (`23.1×`); `weight.c` 2-bit cuts **`-288 MiB`** (`1,024 → 736 MiB`, `5 → 3` arenas, exact Arabic parity) |
| **Cohere ASR v1** (full tashkeel) | **`38.2× RT`** (`229.7 ms`) | — | **`4.06×`** over `9.4×` `Q4_0` baseline |

### 4. Adreno X2-90 Vulkan GPU (`34.9 GiB` UMA) & Long Context (`48K`)

For checkpoints beyond Hexagon's `3.75 GiB` unsigned PD VA ceiling, `--backend gpu` executes the exact same tile format on Adreno X2-90 (`dp4acc`, `0` register spills, pure FP32 accumulation, `0` CDSP sessions):

| Model | Context / Weight Size | Sustained Decode | Host RSS / Notes |
| :--- | :--- | :---: | :--- |
| **Qwen3-8B** (`Q4_K_M`, GPU `Q4_0` KV) | **`48K` (`49,152`) ctx** | **`21.4 tok/s`** (`63 °C` GPU) | **`316 MiB`** host RSS · `2.11 GiB` KV across `3` SSBOs · bit-exact vs NPU |
| **Muse-Glimmer-1.5-30B** (`52L`, `V=202K`) | `13.18 GiB` (`14` SSBOs) | **`7.0–9.3 tok/s`** (`62–66 °C`) | **`66.1 MiB`** streaming Blood BF16 compile RSS · `0/16` Oracle mismatches |
| **Qwen3-8B** (Hexagon NPU `Q4_0` KV) | **`48K` (`49,152`) ctx** | **`29.3 tok/s`** (`perf`, `<= 72 °C`) | `1,944 MiB` KV across `9` slabs (`+0.84` PPL vs `Q8_0` KV) |

---

## Pure Blood Runtime & `HexEngine Studio`

- **Zero C FastRPC Wrapper:** `fastrpc_dyn.blood` loads `libcdsprpc.so` dynamically via `dlopen` with native Blood QAIC marshaling — **`-4,060 LOC`** C/SDK glue deleted, zero link-time dependency, zero `LD_LIBRARY_PATH`.
- **`0 W` Idle Power:** The local server automatically releases `/dev/fastrpc-cdsp` after 6 seconds of inactivity and resumes transparently on the next request.
- **Drop-In Local API (`$ hexnpu --serve --port 8080`):** OpenAI (`/v1/chat/completions`, `/v1/models`, `/v1/audio/transcriptions`, `/v1/embeddings`), Anthropic (`/v1/messages`), `<think>` & `<tool_call>` streaming, RFC 8259 JSON Schema constrained decoding, and `RadixMap` prefix KV reuse.
- **`HexEngine Studio` (`9.6 MB` Native Wayland App):** Built in Pure Blood (`experiments/blood-studio`, `38/38` tests) — live model switcher, streaming chat with `<think>` and tool blocks, Arabic RTL + LTR code fences, and real-time NPU/CPU/GPU temperature and clock telemetry.

---

## Offline-Verified `v0.4+` Foundations (Next Live Silicon Wiring)

Built and unit-tested in Pure Blood (`185/185` workspace tests passing, `0` lint, `0` dead definitions), **not yet wired into live NPU/GPU dispatch** (live runtime benchmarking pending next silicon session):

- **Bounded SLRU Expert Slab Pool** (`packages/hexnpu_ir/src/slru_moe.blood`): Fixed-budget probationary/protected SLRU slab pool + route-only prefill deduplication + offset-sorted NVMe prefetch waves for running `Qwen4-35B-A3B` and `Inkling-2-Mini` inside bounded Hexagon DMA-BUF arenas with `0 B` swap.
- **Direct SafeTensors `mmap` & Mixed-Precision Classifier** (`packages/hexnpu_ir/src/safetensors.blood`): Zero-copy header parser + frontier hybrid detector (`Qwen4MoE` GatedDeltaNet/PLE, `Inkling-2-Mini`, `Qwen3.5`) + sensitivity-aware HMX/Q4/Q8 planning. Verified read-only on all **`1,436` tensors across 12 real `Muse-Glimmer-1.5-30B` shards** (`59.55 GB` → `30.03 GB` calculated mixed-precision storage).
- **Full-Vocab KLD Quantization Audit** (`packages/hexnpu_ir/src/kld_audit.blood`): Numerically stable log-softmax KL divergence, cosine similarity, and Top-1/Top-5 agreement gate.
- **Deferred MTP/DFlash2 Rollback & Continuous Batching Scheduler** (`packages/hexnpu_ir/src/spec.blood`, `packages/hexnpu_serve/src/batch_scheduler.blood`): Adaptive draft depth (`1..8`), multi-request `--cc N` scheduling, and branching prefix KV rollback. *(Live server stays safely locked to `--cc 1` until per-sequence KV addressing lands in the DSP ABI.)*

---

## Supported Hardware & Safety Rules

| Target | DSP Arch | Status |
| :--- | :---: | :--- |
| **Snapdragon X2 Elite** (Linux `aarch64`) | `-mv81` | **Verified live** (Hexagon v81 + Oryon 18C SME + Adreno X2-90) |
| **OnePlus Pad 3** (`SM8750`, Android/Linux) | `-mv79` | DSP compiles clean (`-Wall -Werror`) & passes **`1166/1166`** `hexagon-sim --mv79`; on-device benchmark next |

### Hardware Safety Rules (Read Before Running)
- **Never `kill -9` (`SIGKILL`) a running CDSP process.** Force-killing an active FastRPC session crashes the unsigned CDSP protection domain and leaks SMMU mappings. Use `Ctrl+C` / `SIGTERM`.
- **Never run `rmmod fastrpc`.** Unloading `fastrpc` on Snapdragon X2 Elite Linux `7.3` bricks `remoteproc1` (ADSP/audio) until a full reboot.
- **Run one CDSP session at a time** and leave the GPU on `simple_ondemand`. Keep NPU `< 75 °C`, GPU `< 68 °C`, and CPU `< 85 °C`.

---

## Quick Start

### Pure Blood Runtime & Studio (`experiments/blood-host`, `experiments/blood-studio`)
```bash
# Check, lint, and run all 185 offline Blood proofs (no CDSP required)
cd experiments/blood-host
blood check && blood lint packages/ && blood test

# Build optimized host binary (zero libcdsprpc.so link dep, zero env vars)
blood build packages/hexnpu_serve/src/hexnpu.blood --release --opt 3 --lto thin -o .blood/hexnpu

# Serve local OpenAI + Anthropic + Audio + Embeddings API on :8080
./.blood/hexnpu --serve --port 8080

# Offline planners (no NPU needed)
./.blood/hexnpu plan-safetensors /path/to/safetensors-model-dir
./.blood/hexnpu plan-batch trace.json --cc 4

# Build native Wayland HexEngine Studio (9.6 MB)
cd ../blood-studio && blood build src/studio.blood --release -o hexengine_studio
```

### Build the Hexagon DSP Skeleton (`-mv81` / `-mv79`)
```bash
podman run --rm -v "$PWD:/work:Z" -w /work/dsp \
  ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 \
  bash -c '
    cmake -B build \
      -DCMAKE_TOOLCHAIN_FILE=/opt/hexagon/6.7.0.0/build/cmake/hexagon_toolchain.cmake \
      -DHEXAGON_SDK_ROOT=/opt/hexagon/6.7.0.0 \
      -DHEXAGON_TOOLS_ROOT=/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04 \
      -DDSP_VERSION=v81 \
      -DPREBUILT_LIB_DIR=toolv21_v81 \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/work/dsp/out \
      -DCMAKE_INSTALL_LIBDIR=/work/dsp/out &&
    cmake --build build -j &&
    cmake --install build
  '
```

*(For the legacy standalone C host & Python CLI workflow, see `host/build.sh` and `tools/hex2_cli.py`.)*

---

## Codebase Map

| Path | Role |
| :--- | :--- |
| `include/hex2_format.h` | `.hex2` v3 / `HEX3` format, VM opcodes (`0..11`), `Q8_0`/`Q4_0` KV, HMX `weight.n:2x`/`weight.sc`/`weight.c`, MoE & ASR ABI |
| `dsp/hex2_vm.c`, `dsp/hex2_hvx_pool.{h,c}`, `dsp/hex2_dma.h` | Hexagon v81/v79 VTCM VM, `DMA64` ring, HMX prefill & 2-bit kernels, `8× HVX` pool, `Q8_0`/`Q4_0` FlashDecoding, Conformer ASR |
| `experiments/blood-host/packages/hexnpu_ir/` | Pure `caps: []` IR, preflight, `HxmfV2` cache, `quant_policy`, `spec`, `thermal`, `slru_moe`, `safetensors`, `kld_audit` |
| `experiments/blood-host/packages/hexnpu_cdsp/` | Zero-C `fastrpc_dyn.blood`, direct GGUF/ASR/MoE compilers, Oryon `512-bit SME` leaves, `diagnose`, `ThermalWrap` |
| `experiments/blood-host/packages/hexnpu_gpu/` | Pure-Blood Adreno X2-90 Vulkan `dp4acc` runner, streaming BF16 safetensors compiler, Sparse MoE GGUF planner |
| `experiments/blood-host/packages/hexnpu_tok/` | GGUF BPE & HF `tokenizer.json` loaders, RFC 8259 JSON Schema grammar mask, `<think>`/`<tool_call>` parser, sampler |
| `experiments/blood-host/packages/hexnpu_serve/` | OpenAI/Anthropic/Audio/Embeddings HTTP server, Model Hub, `batch_scheduler` & rolling prefix KV rollback |
| `experiments/blood-dsp/` | Blood-on-DSP Slice 1 (`vm_core.blood` → `vm_core_v81.o` / `vm_core_v79.o`, `1166/1166` `hexagon-sim` parity) |
| `experiments/blood-studio/` | Native Wayland desktop studio (`9.6 MB`, `38/38` tests, live silicon telemetry) |
| `host/`, `gpu/`, `tools/` | Reference standalone C host, Adreno Vulkan shaders (`gpu/shaders/*.comp`), and CI tests |

---

## Acknowledgements & Prior Art

HexEngine stands on the shoulders of open-source systems work we study and credit directly:

- **[Blood](https://blood-lang.org/) (by Kit / Anomaly):** The language powering HexEngine's zero-C host, verified `caps: []` IR packages, native Wayland Studio, and Blood-on-DSP experiments.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp):** GGUF format, quantization specifications, perplexity protocol, and our same-laptop CPU reference ruler.
- **[Unsloth](https://unsloth.ai/):** Dynamic 2.0/3.0 per-layer quantization sensitivity insights guiding which projections stay 4-bit vs `weight.sc`/`weight.c` 2-bit.
- **[transcribe.cpp](https://github.com/ggerganov/whisper.cpp) & Cohere:** Open speech-model engineering and GGUF ASR conventions.
- **[erfanzar/inferrax](https://github.com/erfanzar/inferrax):** Inspiration for our Pure Blood bounded SLRU expert slab pool, route-only prefill, direct SafeTensors mixed-precision + full-vocab KLD audit, deferred MTP/DFlash2 rollback, and rolling prefix KV rollback modules.

If you are hacking on Snapdragon Linux, Hexagon DSP, Adreno Vulkan, ARM SME, or Blood and spot a bug or a cleaner idea, open an issue or PR.

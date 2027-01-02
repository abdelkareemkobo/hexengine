<p align="center">
  <img src="assets/hexengine-banner.png" alt="HexEngine: On-device AI inference in Pure Blood for Snapdragon" width="820" />
</p>

# HexEngine

**Snapdragon-native local AI inference in Pure Blood.**

Most AI runtimes were built for CPUs or discrete CUDA GPUs. HexEngine is built from scratch around how Snapdragon silicon actually works (Hexagon NPU, Oryon SME, and Adreno GPU sharing one tight LPDDR5X bus), so local LLMs and speech models run fast without cooking a thin laptop.

*Active research engine evolving in public.* Docs live in [`docs/`](docs/) · Standalone UI lives in `hexengine-studio` · Legacy C host remains in `host/`.

<p align="center">
  <img src="assets/snapdragon-architecture.svg" alt="HexEngine Snapdragon Architecture" width="900" />
</p>

## Why This Design?

- **Use every sub-unit and protect the battery:** Hexagon `HMX`, `HVX`, `DMA64`, Oryon `SME`, and Adreno GPU each have distinct strengths on a shared 152 GB/s bus. Avoid DDR bus fighting and auto-release `/dev/fastrpc-cdsp` to **`0 W` idle** after 6 seconds.
- **Tailor to real model architectures:** Sibling models like Cohere Transcribe v1 vs v2 execute differently under the hood and get dedicated, verified paths.
- **Lean Pure-Blood core, pluggable everything:** `linear` DMA/CDSP lifetimes, zero-capability (`caps: []`) IR and tokenizer packages, zero C FastRPC wrapper (`-4,060 LOC` C glue deleted), and decoupled UI/backends.
- **Honest benchmarks and credits:** We reuse [llama.cpp](https://github.com/ggml-org/llama.cpp)'s GGUF specs and measure against same-laptop `llama.cpp` CPU (`-t 12`) as a clear reference ruler.

---

## Live Silicon Breakthroughs

Measured live on **Snapdragon X2 Elite (`X2E-96-100`)**, Linux `7.3` (zero env vars), and **OnePlus Pad 3 (`SM8750P`)**, stock unrooted Android 17. Host RSS is always reported separately from NPU DMA-BUF.

| Breakthrough | Model / Hardware | Live Measured Result | Why It Matters |
| :--- | :--- | :---: | :--- |
| **1. HMX Continuous Batching (`--cc N`)** | Qwen3-8B (`Q4` KV, Hexagon v81) | **`140.59 tok/s`** (`--cc 8`) · **`87.38 tok/s`** (`--cc 4`) | **`4.53×`** / **`2.80×`** over `M=1` (`31.0 tok/s`) by reading DDR once and lighting up `82.7 TOPS` HMX (`0/100` mismatches, `3.83 rows/step` live SSE) |
| **2. HMX Prompt Prefill (`pp512`)** | Qwen3-8B / Qwen2.5-1.5B / Llama-1B | **`708.7`** / **`3,251`** / **`5,155 tok/s`** | **`4.28×`** / **`3.55×`** / **`3.15×`** faster than same-laptop `llama.cpp` CPU (`-t 12`) (`516.5 tok/s` thermally capped 8B) |
| **3. Native HMX 2-Bit (`weight.c`) & Spec Decode** | Qwen3-8B & Llama-3.2-1B (`M=1`) | **`~44.1 tok/s`** (8B 2-bit) · **`404.0 tok/s`** (1B Suffix64) | 2-bit cuts **`-1.06 GiB`** DSP weights (`1.69×` vs CPU, `50.6 tok/s` Suffix64); 1B hits `254.7` plain / `282.3` EAGLE-3 / **`2.44×`** Suffix64; 8B `Q4_K_M` hits `35.1–36.1 tok/s` |
| **4. Zero-Python Speech ASR on NPU** | Cohere Nano (`456M`) & v2 (`2B`, Arabic) | **`184.2× RT`** (`47.6 ms`) · **`79.4× RT`** (`110.5 ms`) | `8.77 s` Arabic clip transcribed in pure Blood + Hexagon HMX (`54–58 °C` NPU); v2 `weight.c` 2-bit cuts `-288 MiB` with exact parity |
| **5. Bounded SLRU MoE (DMA-BUF + NVMe)** | Hexagon v81 + `12 GiB` Inkling-2-Mini | **`min_cos = 0.999897`** (`19 µs` DSP / `2 µs` refill) | Cache-coherent `dc_inv_range` hot-patching streams `3,072` NVMe extents inside **`364 MiB`** (`17.4×` smaller, `0 B` swap) |
| **6. Long Context (`48K`) & `30B` Overflow** | Hexagon NPU & Adreno X2-90 GPU | **`29.3 tok/s`** (NPU `48K`) · **`21.4`** (GPU `48K`) · **`7.0–9.3`** (`30B`) | `316 MiB` host RSS at `48K` on Adreno (`0` CDSP sessions); `66.1 MiB` streaming BF16 compile RSS on `30B` Muse-Glimmer |
| **7. Multi-Snapdragon Mobile (`-mv79`)** | OnePlus Pad 3 (`SM8750P`, Android 17) | **`99.77 GB/s`** HVX · **`20.48 TFLOP/s`** HMX | Stock unrooted tablet: `100/100` pass, `6×` dynamic QuRT HVX workers, **`28.4 °C`** peak NPU, `0` errors in `6.72M` values |
| **8. Pure-Blood Core & `0 W` Idle** | Zero-C FastRPC (`fastrpc_dyn.blood`) | **`-4,060 LOC`** C glue deleted · **`0 W`** after `6 s` | Zero `libcdsprpc.so` link dep, zero env vars, `1.9 GiB` warm 8B host RSS (`4.6×` lower than C host), automatic CDSP release |

---

## Quick Start

On Snapdragon Linux (ARM64), the NPU needs FastRPC and `libcdsprpc`.
Use a local GGUF path or a model name from `hexnpu list`.

```sh
curl -fsSL https://raw.githubusercontent.com/abdelkareemkobo/hexengine/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
hexnpu doctor
hexnpu doctor Llama-3.2-1B --ctx 4096
hexnpu run Llama-3.2-1B "Hi" --n 16
hexnpu serve Qwen3-8B --port 8080 --cc 4
hexnpu transcribe cohere-nano audio.wav --lang en
```

For dense Qwen3.5 GGUFs (`qwen35`), use `--backend npu` with a matching, rebuilt
DSP library or `--backend gpu` on Adreno. Serve one sequence at a time (`--cc 1`).
The recurrent layers retain state between tokens, so speculative decoding is disabled.
This does not enable Qwen3.5 MoE or multimodal input.

Thanks to [@CyberZenSec](https://github.com/CyberZenSec) for the original
Qwen3.5 GGUF loader and Hexagon Gated DeltaNet implementation in
[#28](https://github.com/abdelkareemkobo/hexengine/pull/28).

Use `hexnpu status --json` to find a running server's URL, active model and endpoints.
`doctor`, `list`, `pull`, `plan-moe` and `embed` also accept `--json`.
The installer puts the [HexEngine agent skill](skills/hexengine/SKILL.md) in
`$PREFIX/share/hexengine/SKILL.md` (by default `~/.local/share/hexengine/SKILL.md`).

For C or JNI, include `hexengine.h` and link `libhexengine.so` with `-lhexengine`.
Pass the GGUF path and prompt as UTF-8 bytes with their lengths. Use `NULL` only with length zero.
With a `uint8_t out[4096]` buffer, `n` is the byte count without a trailing NUL or a negative error code.

```c
#include "hexengine.h"
int64_t h = hexengine_open(model, model_len, 1024, 0);
int32_t n = h > 0 ? hexengine_generate(h, prompt, prompt_len, 16, 0.0f, out, sizeof out) : (int32_t)h;
if (h > 0) hexengine_close(h);
```

Build from source with [Blood 0.0.30](https://github.com/anomalyco/blood/releases/tag/v0.0.30) and Clang 20 or newer.
Blood keeps its workspace store in the user cache. The commands below use `.blood/` for build outputs, so a warning about ignoring that directory as a workspace store is expected.

```sh
blood pkg fetch && blood check && blood lint packages/ && blood test
blood build packages/hexnpu_serve/src/hexnpu.blood --release --opt 3 --lto thin -o .blood/hexnpu
blood build packages/hexnpu_cabi --release --opt 3 --lto thin \
  --emit cdylib --rt-prefix hexengine --emit-header .blood/hexengine.h -o .blood/libhexengine.so
./.blood/hexnpu doctor
```

For Windows ARM64 cross-builds on Linux, install Zig and use `BLOOD_CC="$PWD/scripts/clang-windows-arm64"` with `--target windows-arm64` from the same directory. Blood requires the `clang` prefix for ThinLTO.

<details>
<summary><strong>Build a Hexagon DSP skeleton (v73, v79 or v81)</strong></summary>

The skeleton uses Blood for VM planning. Generate its header and scalar LLVM IR on the host with Blood, Clang, `wasm-ld` and Python 3.10+. Run both commands from the repository root.

```bash
bash experiments/blood-dsp/scripts/generate_vm_core.sh experiments/blood-dsp/build
podman run --rm -v "$PWD:/work:Z" -w /work/dsp \
  ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 \
  bash -c '
    cmake -B build \
      -DBLOOD_VM_CORE_DIR=/work/experiments/blood-dsp/build \
      -DCMAKE_TOOLCHAIN_FILE=/opt/hexagon/6.7.0.0/build/cmake/hexagon_toolchain.cmake \
      -DHEXAGON_SDK_ROOT=/opt/hexagon/6.7.0.0 \
      -DHEXAGON_TOOLS_ROOT=/opt/hexagon/6.7.0.0/tools/HEXAGON_Tools/21.0.04 \
      -DHEXAGON_ARCH=v81 \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/work/dsp/out \
      -DCMAKE_INSTALL_LIBDIR=/work/dsp/out &&
    cmake --build build -j && cmake --install build
  '
```
Pass `-DHEXAGON_ARCH=v79` for Snapdragon 8 Elite (`SM8750`), or `-DHEXAGON_ARCH=v73` for Snapdragon X Elite / X Plus (`X1E`/`X1P`).

For a multi-chip installation, keep the v81 build as `libhex2_skel.so` and add `libhex2_skel_v73.so` and `libhex2_skel_v79.so` alongside it. HexEngine checks the SoC and selects a matching library. A single-chip build can keep its generic filename in a dedicated `HEXENGINE_SKEL_DIR`. Set the directory before starting the process.
</details>

---

## Hardware Safety Rules

- **Never `kill -9` a CDSP process.** Always use `Ctrl+C` / `SIGTERM` to avoid crashing the unsigned PD and leaking SMMU mappings.
- **Never run `rmmod fastrpc`.** Unloading `fastrpc` on Snapdragon X2 Elite Linux `7.3` bricks `remoteproc1` (audio) until reboot.
- **One CDSP session at a time**, leave Adreno GPU on `simple_ondemand`, and keep thermals under **`< 75 °C` NPU**, **`< 68 °C` GPU**, and **`< 85 °C` CPU**.

---

## Credits

- **[Blood](https://blood-lang.org/) (Kit / Anomaly):** Language, `linear` ownership, capability isolation (`caps: []`), `@derive` system, and official `pkg/*` libraries.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp):** GGUF format, quantization specs, perplexity protocol, and our same-laptop CPU reference ruler.
- **[inferrax](https://github.com/erfanzar/inferrax):** Inspiration for our bounded SLRU expert slab pool, route-only prefill planning, and rolling prefix KV rollback patterns.

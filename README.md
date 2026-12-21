<p align="center">
  <img src="assets/hexengine-banner.png" alt="HexEngine — Snapdragon-native AI inference" width="820" />
</p>

# HexEngine `v0.2`

HexEngine is a research inference runtime for running standard GGUF language models directly on **Snapdragon X2 Elite** under Linux (`Hexagon v81` CDSP + `18-Core Oryon` ARMv9.2 SME), written in standalone C (~3,040 lines of DSP code, zero `libggml` or external JSON dependencies).

**Expect anything to change.** This is an early `v0.2` research project, not a stable `1.0` library. Formats, flags, and kernels will move or get replaced as I measure more of the silicon. I still have a lot of ideas to test and a lot to learn about maintaining and maturing an open-source project that could change how Linux AI inference works on Snapdragon — and eventually mobile.

**This is not a race against [llama.cpp](https://github.com/ggml-org/llama.cpp).** `llama.cpp` is a mature, battle-tested project built with years of real engineering to run everywhere reliably. I respect it deeply, learn from it constantly, and rely on its GGUF format, quantization specs, and perplexity protocol to check my own work. I have no interest in holding up an early hobby/research experiment and claiming it is "better" than something like `llama.cpp` — our goals are completely different. If you want dependable inference across devices today, use `llama.cpp`. HexEngine is simply walking a different road: a Snapdragon-only lab exploring what happens when you program Hexagon DSP, its on-chip VTCM, and Oryon SME directly from first principles.

> The earlier `v0.1` prototype (`src/`, `runtime/`, `server/`, `tests/`) is archived at tag [`v0.1-archive`](../../tags).

---

## Measured Results (`v0.2`, Same Binary, Default Flags)

Measured on the current `v0.2` build (`Q8_0` KV, `--ctx 4096`, `HEX2_CPU_FRAC=0.20`, 2-bit sketch LM-head) on **Snapdragon X2 Elite Extreme (`X2E-96-100`)**, ASUS Zenbook A16, 48 GB LPDDR5X, Linux `7.3.8-23-omarchy`.

<p align="center">
  <img src="assets/hexengine-demo.gif" alt="HexEngine v0.2 vs llama.cpp CPU (-t 12) — 1.0x real-time sequential capture" width="820" />
  <br />
  <sub><em>1.0× real-time replay of sequential runs on identical GGUFs &amp; prompts (<code>performance</code> profile, no contention): Act 1 Llama-3.2-1B (2,836 prompt tok → 180 gen) and Act 2 Qwen3-8B (2,261 prompt tok → 180 gen).</em></sub>
</p>

### Throughput (`--ctx 4096`, `performance` profile)

| Model (GGUF) | Prefill `pp512` (`v0.2`) | `llama.cpp` CPU `-t 12` | Decode `tg64` (`v0.2`, warm) | `llama.cpp` CPU `-t 12` |
| :--- | :---: | :---: | :---: | :---: |
| **Llama-3.2-1B** (`Q4_0`) | **`5,155 tok/s`** (`3.15×`) | `1,635 tok/s` | **`247–254 tok/s`** (`1.49–1.53×`) | `165.8 tok/s` |
| **Qwen2.5-1.5B** (`Q4_K_M`) | **`3,251 tok/s`** (`3.55×`)* | `916 tok/s` | **`179–181 tok/s`** (`1.50–1.51×`) | `119.6 tok/s` |
| **Qwen3-8B** (`Q4_K_M`, `4.68 GiB`) | **`516.5 tok/s`** (`3.12×`)¹ | `165.6 tok/s` | **`36.1 tok/s`** (`1.38×`) | `26.1 tok/s` |

- `*` Qwen2.5-1.5B `pp512` was measured on `power-saver` (`57/55 °C`).
- `¹` Default Qwen3-8B co-streamed prefill caps CPU GEMM at 7 cores to manage heat; `HEX2_CPU_GEMM_CORES=1-5,7-17` reaches **`708.7 tok/s`** (`4.28×`).
- **About the `llama.cpp` CPU column:** Included as a familiar CPU-only reference ruler on the same laptop and GGUF files. `llama.cpp` has its own Hexagon backend, but on this machine (build `8ebee8b`, Linux `7.3.8-23-omarchy`) it detects the v81 NPU as `HTP0` and then hangs before loading any model, even Llama-3.2-1B, so I couldn't measure it here. The `×` ratios show what adding the NPU + SME buys over CPU-only execution on this SoC — not a competition against `llama.cpp`.
- **On `power-saver`:** Llama-1B `pp512` `5,111` / `tg64` `107–211 tok/s`; Qwen2.5-1.5B `tg64` `135–146 tok/s`; Qwen3-8B `pp512` `373.4` / `tg64` `31.8–34.8 tok/s`.
- **LM-head & cold run 1:** Warm 2-bit sketch LM-head runs in `0.58–0.66 ms` (1B), `0.54–0.56 ms` (1.5B), and `1.30 ms` (8B); on a fresh process when Perf cores wake from `902 MHz` idle, run 1 can take `1.9–3.7 ms`.
- **End-to-end sampled chat** (`hex2_cli.py run --chat`, `temp=0.7`, `top_p=0.9`, `min_p=0.05`, `repeat_penalty=1.1`): Llama-3.2-1B **`231.5 tok/s`** (`60` tok, `46`-tok prompt in `11.3 ms`); Qwen3-8B **`34.4 tok/s`** (Arabic UTF-8 + `<think>`).

### Quality & Parity (`Q8_0` KV + 2-bit Sketch)

| Model | Prefill vs Decode (`PF_CHECK`) | Perplexity (`Q8_0` vs `FP16` KV) | 2-bit Sketch vs Full INT8 |
| :--- | :--- | :--- | :---: |
| **Llama-3.2-1B** | `529 / 535` agree · cos `0.9987` | `43.29` vs `43.14` (4 chunks) | **`1020 / 1020`** (`100%`) |
| **Qwen2.5-1.5B** | `63 / 64` agree *(row-0 BOS outlier cos `0.8814`)* | `24.67` (4 chunks) | **`1020 / 1020`** (`100%`) |
| **Qwen3-8B** | `59 / 64` agree · cos `0.9806` | `23.82` vs `23.78` (2 chunks) | **`510 / 510`** (`100%`) |

### Long Context (`4K → 48K`)

Needle retrieval and repeated-corpus execution tests are listed separately:

| Model | `--ctx` | Workload | Result | KV (Slabs) | NPU / CPU °C |
| :--- | ---: | :--- | :--- | ---: | :---: |
| **Llama-3.2-1B** | `4,096` | **Needle** (`3,133` prompt tok, `--chat`) | Exact (`COBALT-7391-ZEBRA`) · **`108.1 tok/s`** | `68 MiB` (`1`) | `71 / 89 °C` |
| **Qwen3-8B** | `4,096` | **Needle** (`3,108` prompt tok, `CPU_FRAC=0.20`) | Exact (`COBALT-7391-ZEBRA` in `<think>`) · **`19.9 tok/s`** | `306 MiB` (`2`) | `72 / 91 °C`² |
| **Llama-3.2-1B** | `4,096` | Repeated-corpus `pp4096` | **`2,549.0 tok/s`** (`1.61 s`) | `68 MiB` (`1`) | `63 / 58 °C` |
| **Llama-3.2-1B** | `49,152` | Repeated-corpus `pp16384` | **`966.7 tok/s`** (`16.95 s`) | `816 MiB` (`4`) | `63 / 58 °C` |
| **Llama-3.2-1B** | `49,152` | Repeated-corpus **`48K`** (`pp49135 + tg16`) | **`364.7`** prefill · **`13.7 tok/s`** decode | `816 MiB` (`4`) | `60 / 59 °C` |
| **Qwen2.5-1.5B** | `49,152` | Repeated-corpus `pp535 + tg4` | **`3,132.6`** prefill · **`130.6 tok/s`** decode | `714 MiB` (`3`) | `59 / 56 °C` |
| **Qwen3-8B** | `4,096` | Repeated-corpus `pp2048` (`CPU_FRAC=0.20`) | **`326.6 tok/s`** (`6.27 s`) | `306 MiB` (`2`) | `61 / 59 °C` |

- ² Thermal guard paused briefly between prefill steps when CPU co-streaming warmed above `83 °C` during back-to-back runs; NPU stayed `<= 72 °C`.
- **Qwen3-8B VA limits:** Default `HEX2_CPU_FRAC=0.20` fits up to `--ctx 5824` (`3,710 MiB` mapped). `16K` (`1,224 MiB` KV) runs with `HEX2_CPU_FRAC=0.45`; `32K` (`2,448 MiB` KV) runs with `HEX2_CPU_FRAC=1.0`; `48K` (`3,672 MiB` KV) exceeds the `3.75 GiB` unsigned PD VA budget and is rejected upfront with an exact MiB breakdown.
- **Repeated-corpus caveat:** The `16K` and `48K` runs repeated a 13,374-token corpus to verify multi-arena KV allocation, `DMA64` tiling, and online FlashDecoding/FlashAttention execution; needle retrieval has only been verified at `~3.1K` so far.

---

## Why It Is Structured This Way

Four hardware measurements on Snapdragon X2 Elite (`X2E-96-100`, Linux `7.3`, ASUS Zenbook A16) shaped `v0.2`:

1. **All transformer layers stay in VTCM (`1` host sync per step).** Dispatching ops individually over FastRPC spends milliseconds bouncing between CPU and DSP. `dsp/hex2_vm.c` runs the entire layer stack inside Hexagon v81's `8 MiB` on-chip VTCM: `DMA64` streams exact GGUF weight tiles (`Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, `Q8_0`) through a 4-slot ring while `8× HVX128` runs decode GEMV, RMSNorm, RoPE, Softmax, and SwiGLU, and `HMX` runs chunked FP16 prefill. While the NPU computes most of each FFN, host NEON/`i8mm` threads co-stream the remaining fraction (`HEX2_CPU_FRAC`, default `0.20`) directly from the original GGUF blocks.
2. **The LM-Head stays on all 18 Oryon cores (`512-bit SME`).** Projecting a `128K–152K` vocabulary at `M=1` is cold-DDR bound. On this chip, all 18 Oryon cores (`cpu0–17`, including the 6 Perf cores) sustain `155.8 GB/s` on a cold `594 MiB` LM-Head — faster than solo NPU (`132 GB/s`) or solo GPU (`142 GB/s`). To cut per-token latency further without dropping accuracy, a 2-bit FWHT sketch scans the vocab and rescores the exact Top-256 candidates in two-row INT8 (`~0.55–0.66 ms` warm on Llama-1B, `100%` greedy argmax match against full INT8 across `2,550` PPL steps, and exact Top-256 sampling for `temp`/`top_k`/`top_p`/`min_p`/`repeat_penalty`).
3. **`Q8_0` KV + online tiled attention fit `4K–48K` inside Hexagon's `3.75 GiB` PD limit.** An unsigned CDSP protection domain maps at most `~3.75 GiB` of 32-bit virtual address space. On Qwen3-8B (`3,395 MiB` DSP weights at default `CPU_FRAC=0.20`), FP16 `4K` KV (`576 MiB`) overflows the PD. Splitting symmetric `Q8_0` KV (`int8` + per-32 `fp16` scales, `1.88×` smaller) into `<= 256 MiB` multi-arena slabs drops Qwen3-8B `4K` KV to `306 MiB` (fits at default settings) and fits `48K` on 1B/1.5B, at the cost of `+0.04` PPL on Qwen3-8B (`23.78 → 23.82`) and `+0.15` on Llama-1B (`43.14 → 43.29`). Decode and HMX prefill both run online tiled FlashDecoding/FlashAttention in constant VTCM with runtime `--ctx` and zero `.hex2` recompilation.
4. **Silicon traps the runtime works around directly:**
   - `HAP_power_set_DCVS_v3` silently ignores `latency = 1` (`HAP_power.h` requires `> 1`), leaving the DSP at half clock; `dsp/hex2_dma.h` votes `latency = 2` with protected bus corners.
   - Turning off `DMA64` cache bypass drops warm `1 MiB` transfers `3.7×` (`133 → 35.8 GB/s`), and unordered 4-plane KV copies race unless the trailing plane sets `HEX2_DMA_ORDER` (bit 30 in `udma.h`).
   - Passing `+sve` globally (or `-march=native` on Clang 23, which drops `dotprod`/`i8mm`/`lse` on Oryon Gen-3) halves prefill and breaks SME streaming ABI; `host/build.sh` compiles globally with `-march=armv8.6-a+dotprod+i8mm+lse+rcpc+bf16` and isolates SME per function.
   - Pinning spinning worker threads onto `cpu0` catches Linux IRQ preemptions (`0.55 → 1.9 ms` tail stalls); worker pools stay off `cpu0`.

---

## Hardware Safety Rules (Read Before Running)

- **Never `kill -9` (`SIGKILL`) a running `hex2_main` process.** Force-killing an active FastRPC session crashes the unsigned CDSP protection domain and leaks SMMU mappings. Use `Ctrl+C` / `SIGTERM` (the CLI sends `{"cmd":"quit"}` cleanly).
- **Never run `rmmod fastrpc`.** On Snapdragon X2 Elite Linux `7.3`, unloading `fastrpc` bricks `remoteproc1` (ADSP/audio) until a full reboot.
- **Run one CDSP session at a time.** Do not start two `hex2_main` instances concurrently.
- **Watch thermals:** Keep NPU `< 75 °C` and CPU `< 85 °C`.

---

## Build (Fresh Clone)

### Prerequisites
- Snapdragon Linux `aarch64` host with `/dev/fastrpc-cdsp` and `libcdsprpc.so` (`FASTRPC_DIR` containing `include/fastrpc/remote.h` and `lib/libcdsprpc.so`)
- Host `clang` (tested with `clang 23.1.7`)
- `podman` (or Docker) with `ghcr.io/snapdragon-toolchain/arm64-linux:v0.8` for the Hexagon v81 DSP skeleton
- `uv` (or Python 3.10+ with `numpy`, `tokenizers`, `jinja2`) for `.hex2` compilation and the CLI/server

### 1. Configure and build the Hexagon v81 DSP skeleton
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
Expected outputs: `dsp/out/libhex2_skel.so`, `dsp/out/hex2.h`, and `dsp/out/hex2_stub.c`.

### 2. Build the standalone host binary
```bash
# Auto-detects /usr/local, /usr, or ~/hexagon/fastrpc; set FASTRPC_DIR if installed elsewhere
FASTRPC_DIR=/path/to/fastrpc ./host/build.sh
```
Verify there are no `libggml` or external JSON dependencies:
```bash
ldd host/hex2_main
```
You should only see `libcdsprpc.so`, `libm.so`, `libc.so`, and FastRPC's own runtime deps (`libyaml`/`libbsd`/`libmd`).

### 3. Pure-CPU self-tests (no CDSP required)
```bash
# Sampler + 2-bit sketch exact Top-256 fidelity
clang -O3 -Wall -Werror -march=armv8.6-a+dotprod+i8mm+lse+rcpc+bf16 \
  host/test_sampler.c host/hex2_sampler.c host/hex2_sme_lmhead.c \
  -pthread -lm -o host/test_sampler && ./host/test_sampler

# Edge tokenizer (token-ID parity against llama.cpp) + CLI + OpenAI SSE server (mock engine)
uv run --with tokenizers --with jinja2 --with numpy python tools/test_edge_cli.py
```

---

## Run

### One-command GGUF CLI, Chat & OpenAI Server
`tools/hex2_cli.py` extracts the tokenizer from GGUF metadata (or uses an adjacent `tokenizer.json`), auto-compiles and caches `.hex2` under `~/.cache/hexengine/v2_models/` on first run, and talks to `hex2_main --stdio-server`:

```bash
# Single prompt (dense Llama, Qwen2/2.5, or Qwen3 GGUF)
uv run --with tokenizers --with jinja2 --with numpy python tools/hex2_cli.py \
  run /path/to/Llama-3.2-1B-Instruct-Q4_0.gguf --ctx 4096 --chat \
  -p "Explain in two short sentences what a DSP is." \
  --temp 0.7 --top-p 0.9 --min-p 0.05 --repeat-penalty 1.1 --stats

# Interactive chat (keeps the CDSP session warm between turns)
uv run --with tokenizers --with jinja2 --with numpy python tools/hex2_cli.py \
  chat /path/to/model.gguf --ctx 4096

# OpenAI-compatible local server (/v1/chat/completions, /v1/completions, /v1/models, /health)
uv run --with tokenizers --with jinja2 --with numpy python tools/hex2_cli.py \
  serve /path/to/model.gguf --ctx 4096 --host 127.0.0.1 --port 8080
```
On success, `--stats` prints a JSON summary line on `stderr` (`finish_reason`, `prompt_tokens`, `generated_tokens`, `prefill_ms`, `decode_ms`, `tok_s`).

### Direct Engine Benchmarks & Parity
To compile a `.hex2` manually and run raw token-ID benchmarks (`ids.txt` is plain whitespace-separated integer token IDs, e.g. from `tools/gguf_to_tokenizer.py` or `llama-tokenize --ids`):

```bash
# Compile GGUF -> .hex2 (keeps exact GGUF quantization grids)
uv run --with numpy python tools/hex2_compile.py --in model.gguf --out model.hex2

# pp512 benchmark
ADSP_LIBRARY_PATH=$PWD/dsp/out \
HEX2_PROMPT_IDS=ids.txt HEX2_BENCH_PP=512 HEX2_BENCH_REPS=3 \
  ./host/hex2_main model.hex2 model.gguf --ctx 4096

# Prefill vs M=1 hidden-state parity check
ADSP_LIBRARY_PATH=$PWD/dsp/out \
HEX2_PROMPT_IDS=ids.txt HEX2_PF_CHECK=64 \
  ./host/hex2_main model.hex2 model.gguf --ctx 4096

# Perplexity (llama-perplexity chunked protocol; HEX2_PPL_PREFILL=1 uses HMX on unscored halves)
ADSP_LIBRARY_PATH=$PWD/dsp/out \
HEX2_PPL=ids.txt HEX2_PPL_CHUNKS=4 HEX2_PPL_PREFILL=1 \
  ./host/hex2_main model.hex2 model.gguf --ctx 4096
```

Useful knobs: `--ctx` / `HEX2_CTX` (`128..49152`), `HEX2_CPU_FRAC` (`0.20`), `HEX2_LM_MODE=sketch|int8`, `HEX2_SAMPLER_FULL=1`, `HEX2_PF_FULL=0|1`, `HEX2_PREFILL=0|1`, `HEX2_PF_DETAIL=1` (per-row `PF_CHECK` cosine & first-diff), `HEX2_CPU_GEMM_CORES`, `HEX2_CPU_GEMM`.

---

## Codebase Map

| Path | Role |
| :--- | :--- |
| `include/hex2_format.h` | `.hex2` v3 format, VM bytecode ISA, `Q8_0` KV layout, mailbox & multi-arena descriptors |
| `dsp/hex2_vm.c` | VTCM layer VM, `DMA64` streaming ring, HMX prefill scheduler (`-fno-vectorize -mhmx`, zero HVX) |
| `dsp/hex2_hvx_pool.c` | `8× HVX` pool: exact GGUF GEMV, FP16 HMX tile dequant, online tiled FlashDecoding / FlashAttention |
| `dsp/hex2_dma.h` | `DMA64` `dmlink`/`dmpoll` queue (`BYPASS=1`, `ORDER`) & `DCVS_v3` max-clock voting |
| `host/hex2_main.c` | Host driver, multi-arena weight & KV slab builder, benchmark/PPL harness, pure-C `--stdio-server` |
| `host/hex2_sme_lmhead.c` | All-18-core `512-bit SME` LM-Head (exact INT8 + 2-bit FWHT sketch + exact Top-256 rescoring) |
| `host/hex2_sampler.c` | Standalone `xoshiro256**` sampler (`temp`, `top_k`, `top_p`, `min_p`, `repeat_penalty`) |
| `host/hex2_quant.c`, `hex2_gguf.c`, `hex2_costream.c` | Standalone ARMv8.6-A (`dotprod`+`i8mm`) GGUF kernels, reader, and NPU+CPU FFN co-streaming |
| `tools/hex2_compile.py`, `gguf_to_tokenizer.py`, `hex2_cli.py` | GGUF→`.hex2` compiler, edge tokenizer, and CLI / Chat / OpenAI SSE server |
| `DESIGN.md` | Architecture notes, anti-bloat rules, and parked pass-plugin design |

---

## Current Limits & What's Next

- **Supported architectures right now:** Dense `Llama`, `Qwen2/2.5`, and `Qwen3` GGUFs (`Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, `Q8_0`). MoE (VTCM router), Encoder–Decoder ASR (Cohere Transcribe 2.0), and hybrid SWA/SSM are next.
- **Snapdragon portability:** Currently tuned and tested on `Hexagon v81` + `Oryon Gen-3` Linux. Runtime capability detection (`hex2_hw_caps_t`) to cover `v73–v81` laptops and Android/Linux mobile devices without `#ifdef` branches is planned.
- **8B+ beyond `16K`:** Tiering KV across VTCM, LPDDR5X, and Adreno's `21 MiB` on-chip GMEM (or `4-bit` KV) to break the `3.75 GiB` unsigned PD VA ceiling on `8B` models at `48K`.
- **Cold Perf-core LM-Head jitter:** Adding `MADV_HUGEPAGE` on the sketch buffer and tightening Perf-core chunk sizing to eliminate the cold run-1 dip.

If you are hacking on Snapdragon Linux, Hexagon DSP, ARM SME, or mobile inference and spot a bug, a bad assumption, or a cleaner way to structure this, open an issue or PR.

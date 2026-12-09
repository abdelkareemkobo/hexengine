# HexEngine

An experimental, minimal C99 + Python stdlib inference lab for **Snapdragon X2 Elite** (Linux ARM64 Oryon CPU + Hexagon v81 HTP NPU) — built to explore hardware ceilings, learn low-level inference from scratch, and feed proven ideas upstream to `llama.cpp` and `transcribe.cpp`.

> **Scope & Honesty Note:** This is a personal systems lab, not a drop-in `llama.cpp` replacement. For broad hardware and model support, use [llama.cpp](https://github.com/ggml-org/llama.cpp) or [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp).

## What's Inside

- **C99 LLM Runtime (`src/hexengine.c`, `src/hex_llama_cli.c`):**
  - Direct GGUF loading (`Llama`, `Qwen2`, `Qwen3`, `OLMoE`, `Mixtral` MoE, K-quants, FlashAttention, BPE tokenizer, up to `65,536` context, `min_p` + `repeat_penalty` + `presence_penalty`).
  - Hybrid Oryon CPU + Hexagon v81 HMX prefill/decode with continuous batching and RAM + SSD block prefix KV cache.
  - Automatic **portable CPU NEON fallback** (`--cpu` or CPU-only build without FastRPC) so `hex_llama_cli` runs LLMs out of the box on ARMv8.6-A Linux.
- **Lossless Cohere Transcribe 2.0 ASR (`runtime/cohere2.c` → `cohere2_cli`):**
  - Direct `safetensors` `mmap` for `CohereLabs/cohere-transcribe-2.0-nano` (450M) and `CohereLabs/cohere-transcribe-2.0` (2B).
  - Built-in 16-bit PCM WAV loader with automatic multi-channel downmix & `8–192 kHz → 16 kHz` resampling (bit-exact fast path on native 16 kHz mono).
  - Runs on **ARMv8.6-A CPU (`--cpu`)** without an NPU, or with **Hexagon v81 FP16 HMX** (`65.7× RT` Arabic / `89.3× RT` English on Nano, `100%` exact greedy token parity), plus `--low-mem` (1-layer streaming HMX), `--dec-q4`, and `--align` word timestamps.
- **Zero-Dependency Local HTTP Server (`server/serve.py`):**
  - Binds `127.0.0.1` by default (stdlib only).
  - OpenAI `POST /v1/chat/completions` & `POST /v1/audio/transcriptions` (WAV upload; JSON `{"path"}` disabled unless `--allow-local-paths` is passed).
  - Anthropic `POST /v1/messages`, `GET /v1/models`, `GET /status`, `GET /health`, and a built-in dashboard at `/`.

## Prerequisites

- **Platform:** Linux `aarch64` with ARMv8.6-A (`dotprod`, `i8mm`, `bf16`) — tested on Snapdragon X2 Elite (ASUS Zenbook A16, Omarchy Linux).
- **Build tools:** `clang`, `libicu` headers (`icu` / `libicu-dev`), `pkg-config` (optional), Python 3.10+.
- **Optional (for Hexagon v81 NPU acceleration):** Qualcomm FastRPC headers/library (`libcdsprpc.so`) + Hexagon SDK container for `runtime/build_dsp.sh`.

## Build

```bash
chmod +x build.sh

# CPU-only build (cohere2_cli --cpu works out of the box)
./build.sh

# Full Hexagon v81 NPU build (after building runtime/dsp_out via runtime/build_dsp.sh)
FASTRPC_INC=/path/to/fastrpc/include FASTRPC_LIB=/path/to/fastrpc/lib ./build.sh
```

## Quick Start

```bash
# Download Cohere Transcribe 2.0 Nano (see Hugging Face for Cohere model license terms)
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir ./models/cohere-transcribe-2.0-nano

# Transcribe a 16 kHz mono 16-bit WAV (CPU-only or NPU if built with FastRPC)
./build/cohere2_cli --model ./models/cohere-transcribe-2.0-nano --wav sample.wav --lang en --cpu

# Start local OpenAI/Anthropic + ASR server (pass --cores 6-17 on Snapdragon X2 Elite)
python3 server/serve.py --models-dir ./models --port 8080
```

## Testing (3-Layer Differential Replay)

Zero-dependency replay verification across engine invariants, `serve.py` protocol/chaos traces, and headless Chrome UI flows:

```bash
# Fast portable check (~4.5s, no NPU or large models needed)
python3 tests/replay.py

# Base-vs-head differential replay against HEAD (auto-selects blast-radius layers)
python3 tests/replay.py --diff-git HEAD --auto-layers

# Full real-silicon run on Snapdragon X2 Elite (with 6s HMX idle watchdog check)
HEXENGINE_MODELS=/path/to/models python3 tests/replay.py --silicon --idle-test
```

## Security Notes

- Designed for **local trusted models** (`127.0.0.1` only). Do not load untrusted GGUF files from unknown sources.
- `POST /v1/audio/transcriptions` rejects local filesystem paths by default; pass `--allow-local-paths` only if you explicitly want JSON `{"path": "..."}` support.

## Environment Variables

- `HEXENGINE_MODELS` — model directory (default: `./models`)
- `HEXENGINE_BUILD` — built binaries directory (default: `./build`)
- `HEXENGINE_RUNTIME` — runtime directory (default: `./runtime`)
- `ADSP_LIBRARY_PATH` — Hexagon DSP skeleton directory (`libhexrt_dsp_skel.so`)
- `HEXRT_CDSPRPC_PATH` — optional explicit path to `libcdsprpc.so`
- `HEXRT_LIB_PATH` — optional explicit path to `libhexrt.so` for `cohere2_cli`

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

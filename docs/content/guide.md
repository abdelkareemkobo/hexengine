# Quick start & API

Build the Blood host and try the scheduler offline. Then wake Hexagon to serve a local GGUF. Start at the repository root on Linux arm64 with [Blood 0.0.30](https://github.com/anomalyco/blood/releases/tag/v0.0.30), Clang 20 or newer and Podman.

## Five steps to a local server

### 1. Check the host

The host tests run offline after fetching packages. You can stop after step 3 without opening a CDSP session.

```sh
blood pkg fetch
blood check && blood lint packages/ && blood test
```

### 2. Build the CLI

```sh
blood build packages/hexnpu_serve/src/hexnpu.blood \
  --release --opt 3 --lto thin -o .blood/hexnpu
```

### 3. Try a batch

Give the planner two prompts with a shared prefix. The trace contains token IDs, so it needs no weights or tokenizer.

```sh
cat > .blood/trace.json <<'JSON'
{
  "block_tokens": 2,
  "max_blocks": 8,
  "requests": [
    {"prompt": [17, 42, 90], "decode": [8, 9]},
    {"prompt": [17, 42, 55], "decode": [6]}
  ]
}
JSON
./.blood/hexnpu plan-batch .blood/trace.json --cc 4
```

Look for `peak_batch` of 2. Three decode rows fit into two steps because both requests can contribute a row to the first step.

### 4. Build the DSP skeleton

Generate the Blood VM planner on the host with Clang, `wasm-ld` and Python 3.10+. The SDK then compiles it into the shared library that runs on Hexagon. Choose `v81` for the X2 Elite, `v79` for Snapdragon 8 Elite, or `v73` for Snapdragon X Elite and X Plus. Separate build directories keep their compiler settings apart.

```sh
bash experiments/blood-dsp/scripts/generate_vm_core.sh experiments/blood-dsp/build
ARCH=v81
podman run --rm -v "$PWD:/work:Z" -w /work/dsp -e ARCH="$ARCH" \
  ghcr.io/snapdragon-toolchain/arm64-linux:v0.8 \
  bash -ec '
    SDK=/opt/hexagon/6.7.0.0
    cmake -B "build_$ARCH" \
      -DBLOOD_VM_CORE_DIR=/work/experiments/blood-dsp/build \
      -DCMAKE_TOOLCHAIN_FILE="$SDK/build/cmake/hexagon_toolchain.cmake" \
      -DHEXAGON_SDK_ROOT="$SDK" \
      -DHEXAGON_TOOLS_ROOT="$SDK/tools/HEXAGON_Tools/21.0.04" \
      -DHEXAGON_ARCH="$ARCH" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/work/dsp/out \
      -DCMAKE_INSTALL_LIBDIR=/work/dsp/out
    cmake --build "build_$ARCH" -j
    cmake --install "build_$ARCH"
  '
```

Each build installs to `dsp/out/libhex2_skel.so`. To package all three, rename the v73 and v79 outputs to `libhex2_skel_v73.so` and `libhex2_skel_v79.so` immediately after each build. Build v81 last and keep its generic name.

HexEngine reads the chip from sysfs and falls back to the device tree. For a dedicated build, set `HEXENGINE_SKEL_DIR` before starting the process. A matching filename in that directory wins, followed by its generic build. Run `hexnpu doctor --json` to see the selected directory and filename. On X1, GGUF compilation uses portable weights and retains FP16 HMX prefill. Recompile incompatible packed weights from the original GGUF.

### 5. Start the server

<div class="warning"><strong class="ward">Dragon ward · Hardware safety</strong><p>Read the <a href="safety-and-credits.html#golden-hardware-safety-rules">hardware safety rules</a>. Run one CDSP process and stop it with <kbd>Ctrl+C</kbd> or <code>SIGTERM</code>. Never force-kill it or unload FastRPC.</p></div>

Use an X2 Elite with the FastRPC driver and runtime library available. Put a supported chat GGUF in `~/models/`. The example uses `Qwen3-8B-Q4_K_M.gguf`. Change the path and API model name together if yours differs.

```sh
./.blood/hexnpu "$HOME/models/Qwen3-8B-Q4_K_M.gguf" \
  --serve --port 8080 --cc 4 --hxmf-hmx --kv q4
```

Leave this terminal open. In a second terminal, [list the models](#local-api) and send a request. No environment overrides are needed for this layout.

## Offline planning

Run the commands below from the repository root. Replace the SafeTensors example path with a model directory, a single shard or an index file.

```sh
./.blood/hexnpu plan-safetensors "$HOME/models/my-model"
./.blood/hexnpu plan-batch .blood/trace.json --cc 1
./.blood/hexnpu plan-batch .blood/trace.json --cc 4
```

`plan-safetensors` inspects tensor metadata and precision. `plan-batch` replays admission and prefix reuse. Compare `decode_rows` with `decode_steps` to see the batching opportunity. The planner reports work counts, so you still need a device to measure tokens per second.

## Compare two runs

Stop the server and run the same GGUF, prompt, context and token limit on each backend:

```bash
./.blood/hexnpu bench model.gguf "The capital of France is" --backend npu --ctx 2048 --n 24 --repeat 3 --json
```

Use `--backend gpu` for the comparison. The report separates startup from prompt processing and decoding. A cold launch is not averaged into a warm startup figure. The first token comes from prefill, so a one-token reply has no decode throughput. Peak host RSS is the process high-water mark across repetitions, not device memory.

By default, repeated greedy generations must produce the same token IDs. This checks repeatability, not agreement with another engine. Pass the reference IDs as `--expect-ids 123,456,789` to check every token and the output length. `--verify-sketch` additionally compares the shortlist with the exact INT8 head. A mismatch exits nonzero.

To compare a compatible NPU draft against serial generation, repeat the command with `--spec eagle3 --eagle3 draft.gguf` and the serial `--expect-ids` list. Check `drafted_tokens` and `accepted_tokens`. If a recurrent model cannot roll back a rejected batch, `bench` rejects the speculative request rather than timing a serial fallback.

## CLI reference

| Command | What it does |
| --- | --- |
| `list` | Discover local models, including GGUFs in `~/models/`. |
| `pull OWNER/REPO FILE.gguf` | Download a specific model file. Use `--dir PATH` to choose a destination. |
| `plan-moe MODEL.gguf` | Inspect a sparse model without starting inference. |
| `plan-safetensors PATH` | Inspect a SafeTensors file, index or directory. |
| `plan-batch TRACE.json --cc N` | Replay token IDs through the offline scheduler. |
| `embed MODEL.gguf TEXT` | Pool token embeddings with `--pooling mean` or `last`. |
| `asr CLIP.wav --lang ar` | Transcribe a local WAV or native FLAC file with a compatible speech model. |
| `bench MODEL.gguf [prompt] --repeat 3` | Measure GGUF load, prefill, decode and memory, and compare token IDs. |
| `bench-cc MODEL.gguf --cc 4` | Run a device batch benchmark. Stop the server first. |

| Option | Meaning |
| --- | --- |
| `--serve` | Start the HTTP and SSE server. |
| `--port 8080` | Match Studio’s loopback port. The CLI default is 8089. |
| `--cc N` | Set the concurrent stream limit. Serving defaults to one. Slots share the context budget. |
| `--ctx 4096` | Set the total context size in tokens. |
| `--kv q4` or `--kv q8` | Store keys and values in Q4_0 or Q8_0. |
| `--hxmf-hmx` | Select HMX weight packing for supported models. |
| `--backend npu` or `--backend gpu` | Choose Hexagon or the Adreno Vulkan runner for CLI inference. |
| `--asr-model PATH` | Select a local transcription GGUF. |
| `--idle-ms 6000` | Release the idle device after six seconds by default. |

## Local API

Use a second shell. Each example addresses the same loopback server and bypasses proxy settings. Use the model ID from your catalog if you chose different weights.

### List models

```sh
curl --noproxy '*' -sS http://127.0.0.1:8080/v1/models
```

### Stream a chat completion

`-N` tells curl to print each SSE chunk as it arrives. Look for `data: [DONE]` at the end.

```sh
curl --noproxy '*' -sSN http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3-8B-Q4_K_M",
    "messages": [{"role": "user", "content": "Why is the sky blue?"}],
    "max_tokens": 96,
    "stream": true
  }'
```

### Send an Anthropic message

```sh
curl --noproxy '*' -sS http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{
    "model": "Qwen3-8B-Q4_K_M",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "Name two desert plants."}]
  }'
```

### Ask follow-up questions about the same state

On a recurrent NPU model with full KV history, `/v1/decisions` and `/v1/systemone` can reuse the last matching state prefix. The server still evaluates the questions and scores the answers. Watch `shared_prefix_tokens` and `total_prefill_tokens` in the response to see how much work was reused.

Pass the same `X-HexEngine-Session` header for related requests. Give separate conversations different values; requests without the header share the default session. A chat, model change or idle release discards the saved state. Start the server with `--no-prefix-cache` to disable reuse between requests.

### Get embeddings

The host pools token embedding rows directly. This path can read a GGUF without waking an idle CDSP.

```sh
curl --noproxy '*' -sS http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-8B-Q4_K_M","input":["sky","ocean"]}'
```

### Transcribe audio

Wait for active chats to finish. For `cohere-nano`, install `cohere-transcribe-2.0-nano-Q8_0.gguf` under `~/.local/share/hex/models/`. The server switches the active engine to speech.

Replace `speech.wav` with your Arabic recording. Blood decodes WAV with `pkg/audio` and native FLAC with `pkg/flac`. To upload FLAC, change the file field to `-F 'file=@speech.flac'`. The decoder checks the file header, so no conversion is needed.

```sh
curl --noproxy '*' -sS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F 'file=@speech.wav' -F 'model=cohere-nano' -F 'language=ar'
```

If you receive HTTP 429, wait for a free slot before retrying. For a missing model, check `GET /v1/models` for chat IDs and verify the speech file separately.

## Connect Studio

Build `hexengine-studio` in its own checkout using its Linux setup instructions. Start Core separately, then run the client from the Studio directory. Local mode uses `http://127.0.0.1:8080`.

```sh
./hexengine_studio
```

For a remote Core, use a trusted tunnel. This example assumes local port 9090 already forwards to the remote server. Remote mode takes its catalog from Core and skips local sensor reads.

```sh
HEXENGINE_REMOTE=1 HEXENGINE_URL=http://127.0.0.1:9090 ./hexengine_studio
```

Open **Telemetry → Server** to change the address, then choose **Reconnect** and pick a chat model. Studio consumes HTTP and SSE. It never opens a CDSP session.

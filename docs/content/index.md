<img class="banner" src="assets/hexengine-banner.png" width="1920" height="640" alt="HexEngine. Snapdragon silicon, Pure Blood.">

<div class="mission">
<div>
<h1>Snapdragon-native local AI in <em>Pure Blood</em></h1>
<p>Built around every sub-unit of the silicon, not retrofitted from CUDA.</p>
</div>
<a class="start" href="guide.html">Quick start <span aria-hidden="true">→</span></a>
</div>

## Measured on silicon

<div class="strip">
<a href="safety-and-credits.html#continuous-batching"><b>140.6 <small>tok/s</small></b><strong>Qwen3-8B</strong><span>HMX · --cc 8</span></a>
<a href="safety-and-credits.html#decode"><b>404 <small>tok/s</small></b><strong>Llama-3.2-1B</strong><span>Suffix64</span></a>
<a href="safety-and-credits.html#speech"><b>184.2× <small>RT</small></b><strong>Cohere Nano</strong><span>Arabic ASR</span></a>
<a href="safety-and-credits.html#oneplus-pad-3"><b>20.48 <small>TFLOP/s</small></b><strong>OnePlus Pad 3</strong><span>v79 · HMX</span></a>
<a href="token-journey.html#idle-release"><b>0 <small>W</small></b><strong>Idle NPU</strong><span>6s CDSP release</span></a>
</div>

## Explore the docs

<!-- directory -->

## Core principles

1. **Give each unit the right job.** The CPU, GPU and NPU all drink from one memory bus. Run the matrix work on Hexagon, keep its vector workers busy and give the battery a break when the last request ends.
2. **Read the model before writing the kernel.** Two versions of Cohere Transcribe put position information in different places. That changes what runs on the DSP, right down to which tensors we pack.
3. **Keep the core small and the boundaries clear.** Blood makes each device handle somebody’s responsibility. Apps such as HexEngine Studio only need an HTTP connection to use the engine.
4. **Give credit and measure fairly.** We use the same laptop and GGUF files for our llama.cpp CPU reference. When we change the precision, we say so. [See the measurements and credits](safety-and-credits.html#benchmarks).

HexEngine is evolving in public. Start with the [offline planner](guide.html#offline-planning) if you want to try the scheduler without Snapdragon hardware.

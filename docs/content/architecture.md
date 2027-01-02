# Pure-Blood architecture

Which parts of the Blood host can wake the dragon? Start with the tokenizer. Its manifest lets you check that it can turn “hello” into IDs without opening a file or a DSP session.

## Five packages

<figure class="figure-card">
<div class="fighead"><b>Fig. 04</b> Capability boundaries <span>Blood host</span></div>
<svg class="diagram packages" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 435" preserveAspectRatio="xMinYMin meet" role="img" aria-labelledby="pkg-title pkg-desc">
<title id="pkg-title">The five host packages and the separate Studio client</title>
<desc id="pkg-desc">IR and tokenizer need no host capabilities. CDSP and GPU provide different backends. The server exposes them to applications across an HTTP and SSE boundary.</desc>
<g class="canvas">
<g class="wide">
<path class="wire red" pathLength="100" d="M112 90v26m-6-8 6 8 6-8M220 50h22v108h28M242 50h28M220 158h22M462 50h21v108h-21M483 104h23"/>
<path class="red" d="M261 45l10 5-10 5zm0 108 10 5-10 5zm236-54 10 5-10 5z"/>
<path class="wire gold" pathLength="100" d="M610 161v194m-6-184 6-10 6 10m-12 174 6 10 6-10"/>
<path class="gridline" d="M8 263h700"/>
<path class="spark" pathLength="100" d="M219 158h23V50h28"/>
<path class="spark" pathLength="100" d="M461 50h22v54h23"/>
<path class="spark ember" pathLength="100" d="M610 161v194"/>
<text class="tag" x="10" y="240">ENGINE</text><text class="tag" x="10" y="294">CLIENT</text>
<text class="strong gold end" x="585" y="243">HTTP / SSE</text>
<text x="10" y="350" class="strong">A separate process</text>
<text x="10" y="376">Studio can change its UI without</text>
<text x="10" y="398">rebuilding the engine or linking a driver.</text>
</g>
<g class="compact">
<path class="wire red" pathLength="100" d="M180 80v19m-6-8 6 8 6-8M180 181v16m-6-8 6 8 6-8M15 141H5v197h10m-7-6 7 6-7 6M342 238h10v207h-10m7-6-7 6 7 6M180 379v24m-6-8 6 8 6-8"/>
<path class="wire gold" pathLength="100" d="M180 491v72m-6-62 6-10 6 10m-12 52 6 10 6-10"/>
<path class="spark" pathLength="100" d="M15 141H5v197h10"/>
<path class="spark" pathLength="100" d="M342 238h10v207h-10"/>
<path class="spark ember" pathLength="100" d="M180 491v72"/>
<text class="tag gold" x="202" y="532">HTTP / SSE</text>
</g>
<g class="ir">
<rect class="box ash" x="1" y="1" width="216" height="80" rx="8"/><text class="mono" x="17" y="34">hexnpu_ir</text><text x="17" y="60">Wire format · caps: []</text>
</g>
<g class="tok">
<rect class="box ash" x="1" y="1" width="216" height="80" rx="8"/><text class="mono" x="17" y="34">hexnpu_tok</text><text x="17" y="60">BPE · caps: []</text>
</g>
<g class="cdsp">
<rect class="box red" x="1" y="1" width="190" height="80" rx="8"/><text class="mono red" x="14" y="26">hexnpu_cdsp</text><text x="14" y="49">fastrpc_dyn</text><text x="14" y="69">oryon_isa</text>
</g>
<g class="vk">
<rect class="box lilac" x="1" y="1" width="190" height="80" rx="8"/><text class="mono lilac" x="14" y="34">hexnpu_gpu</text><text x="14" y="60">adreno_vk</text>
</g>
<g class="serve">
<rect class="box gold" x="1" y="1" width="210" height="86" rx="8"/><text class="mono gold" x="17" y="34">hexnpu_serve</text><text x="17" y="62">CLI · HTTP · SSE</text>
</g>
<g class="studio">
<rect class="box ash" x="1" y="1" width="210" height="73" rx="8"/><text class="mono" x="15" y="31">hexengine-studio</text><text x="15" y="55">Optional UI</text>
</g>
</g>
</svg>
<figcaption>Crimson traces the path from pure Blood packages through a device backend to the server. The gold line crosses a process boundary. Studio talks to the engine over HTTP and server-sent events.</figcaption>
</figure>

- **`hexnpu_ir`** describes operations and checks arena bounds, tile layout and cache policy. **`hexnpu_tok`** uses that foundation for BPE, sampling and grammar masks. Both declare `caps: []`. Their callers supply the input bytes.
- **`hexnpu_cdsp`** owns device sessions, GGUF compilation and the Oryon instruction helpers. **`hexnpu_gpu`** uses the same IR and owns the Adreno Vulkan path.
- **`hexnpu_serve`** connects the backends to the CLI, HTTP routes and scheduler. The [Studio client](guide.html#connect-studio) can run in another process or on another machine.

## Think in Blood

### Give each resource an owner

An unmapped DMA buffer has one owner. Blood’s `linear struct` makes the owner consume it exactly once, either by freeing it or by mapping it to the DSP. Only `hexnpu_cdsp` can set the address, file descriptor and size, both before mapping (`RpcmemBuf`) and after (`MappedArena`). Other packages can pass the owner along without being able to substitute a different allocation.

```blood
pub linear struct RpcmemBuf {
    priv addr: u64,
    priv fd: i32,
    priv bytes: u64,
}
```

When opening an ASR engine, the host takes a process guard, then a slot. Each successful acquisition gets a cleanup action before the next operation can fail.

```blood
let proc_guard = process_cdsp_acquire()?
errdefer process_cdsp_release(move proc_guard)
let permit = cdsp_slot_acquire(slot)?
errdefer cdsp_slot_release(slot, move permit)
```

If the slot is busy, the first `errdefer` releases the guard. On success the new owner keeps the resources. The linear `CdspSession` stops serving and releases the session before unmapping its arenas.

> **Blood idiom.** Use `defer` for a resource that stays local. Use `errdefer` when success transfers ownership. Applying that distinction to read-only model mappings removed a net **108 manual cleanup calls**.

### Call FastRPC directly

The host used to carry C stubs and SDK glue. In `fastrpc_dyn.blood`, `dlopen` locates the vendor library at runtime. Blood then builds the QAIC argument layout. Here are the last steps of the initialization call, with buffers already prepared.

```blood
let pra: Vec<u64> = [buf, 16u64, buf + 16u64, 12u64]
let sc = remote_scalars_makex(0, 2, 1, 1, 0, 0)
let rc = ArmOryonIsa.call_i_u64_u32_p(fp, handle, sc, mut pra)
```

Method 2 takes one 16-byte input and returns one 12-byte output. This change removed **4,060 lines** of C and SDK code and the host’s link-time dependency on `libcdsprpc.so`. The runtime still needs the device library. The DSP kernels, Oryon instruction helpers and narrow Vulkan shim remain native.

## One wire format

A field offset matters more than a struct name when two processors share bytes. `hex2_wire.blood` owns the fixed-width little-endian codecs. Its header writer starts with the magic number, version and layer count. Native padding never enters the file.

```blood
let w = std.bytes.Writer.with_capacity(168)
w.push_u32_le(h.magic)
w.push_u32_le(h.version)
w.push_u32_le(h.n_layers)
```

`ArenaPacker` answers a different question. Where does each tile live? This example reserves space for a weight after metadata and returns an arena index and byte offset.

```blood
let p = hexnpu_ir.ArenaPacker.new(0, prefix)?
let (arena, offset) = p.reserve(weight_bytes, 1024)?
let (sizes, tile_bytes) = hexnpu_ir.ArenaPacker.finish(move p)
```

A weight stays within one arena. The packer aligns each placement to 128 or 1,024 bytes and rounds the final allocations to 64 KiB. It accounts separately for physical space and decode tiles so that padding and prefill-only data don’t inflate the decode count.

### Keep only the attention history a layer can use

For a single NPU sequence, `--ctx` still limits the length of the conversation. A sliding-window layer needs less storage. With a 256-token window, the first query in a 64-token batch needs the preceding 255 rows. Reserving 319 rows keeps those rows intact even when the DSP writes the whole batch before reading them. Only the storage addresses wrap. Positions used for rotation and masking keep increasing.

Global layers still keep the full context. So do separate sequences served with `--cc` greater than one. A rejected speculative batch can reuse the retained history, but switching to an older prompt branch requires replay. Install the CLI and DSP library together: older DSP libraries do not recognize compact slots.

## Derive the interfaces

The batch planner’s positional path and concurrency option fit in one declaration. The same idea gives the chat server a JSON representation for a function call.

```blood
@derive(cli.Command)
priv struct BatchArgs {
    @cli.Command(positional: true) path: str,
    @cli.Command(default: "1") cc: str,
}

@derive(std.Json)
priv struct FunctionCall {
    name: str,
    arguments: str,
}
```

Moving argument parsing into derived commands and dispatch helpers cut the cyclomatic complexity of `main()` from **272 to 9**. Each command can now validate its own inputs. For example, `plan-batch` never needs to open a device.

## Forward only what changes

A wrapping layer can intercept one service operation and pass the rest through with `..`. This excerpt shows how `ComputeBackend.ProfilePure` adds the profile flag on decode. The full layer also overrides prefill.

```blood
priv layer ComputeBackend.ProfilePure(
    session: view Mutex<CdspSession>
): ComputeBackend needs { ComputeBackend, FastrpcShim, ArmOryonIsa } {
    fn decode_step(in_h: [f32], pos: u32, mut out_h: [f32])
        -> StepMetrics fails { NpuError } {
        pure_decode(session, in_h, pos, mut out_h,
            hexnpu_ir.HEX2_STEP_PROFILE)?
    }
    ..
}
```

**`ThermalWrap`** checks temperature and paces work before forwarding a step. **`OracleGateLayer`** checks a fast token choice against an exact INT8 head and can substitute the exact result. The generation loop calls the same service in each case.

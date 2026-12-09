#!/usr/bin/env python3
"""Layer 1 — Engine & Silicon Differential Replay (Minimal Cut + OS Telemetry).

Replays engine workloads across variation axes (CPU BF16 vs HMX FP16 vs
--low-mem vs --dec-q4; LLM greedy vs prefix-cache vs post-idle-watchdog) and
captures behavioral + OS-state telemetry (exact text SHA256, nan_events,
latency, peak RSS via wait4 rusage, major page faults, dma-buf MiB, SoC temp).
"""
import glob
import hashlib
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUILD_DIR = os.environ.get("HEXENGINE_BUILD", os.path.join(ROOT, "build"))


def soc_temp():
    best, zone = 0.0, ""
    for p in sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp")):
        try:
            v = int(open(p).read().strip()) / 1000.0
            if v > best:
                best = v
                tp = os.path.join(os.path.dirname(p), "type")
                zone = open(tp).read().strip() if os.path.isfile(tp) else ""
        except OSError:
            pass
    return round(best, 1), zone


def _run_with_rusage(cmd, env=None, timeout=180.0):
    """Run subprocess and capture exact child peak RSS + page faults via wait4()."""
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout_chunks, stderr_chunks = [], []
    # Communicate without wait() so we can read exact rusage via os.wait4
    import selectors

    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ, stdout_chunks)
    sel.register(p.stderr, selectors.EVENT_READ, stderr_chunks)
    deadline = time.time() + timeout
    timed_out = False
    while sel.get_map():
        rem = deadline - time.time()
        if rem <= 0:
            timed_out = True
            p.terminate()
            break
        for key, _ in sel.select(timeout=min(rem, 0.25)):
            data = os.read(key.fd, 65536)
            if not data:
                sel.unregister(key.fileobj)
                key.fileobj.close()
            else:
                key.data.append(data)
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.waitstatus_to_exitcode(status)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    out = b"".join(stdout_chunks).decode("utf-8", "replace")
    err = b"".join(stderr_chunks).decode("utf-8", "replace")
    return {
        "rc": -124 if timed_out else p.returncode,
        "wall_ms": wall_ms,
        "peak_rss_mb": round(ru.ru_maxrss / 1024.0, 2),
        "majflt": ru.ru_majflt,
        "minflt": ru.ru_minflt,
        "stdout": out,
        "stderr": err,
    }


def _npu_lock_busy(lock_path="/tmp/hexrt_npu.lock"):
    if not shutil.which("flock") or not os.path.exists(lock_path):
        return False
    r = subprocess.run(["flock", "-n", lock_path, "true"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode != 0


def _parse_cohere2(stdout, stderr):
    blob = stdout + "\n" + stderr
    text = ""
    for ln in stdout.splitlines():
        if ln.startswith("TEXT: "):
            text = ln[6:].strip()
            break
    def grab(pat):
        m = re.search(pat, blob)
        return float(m.group(1)) if m else None

    return {
        "text": text,
        "text_sha256_16": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        "load_ms": grab(r"load[=:]\s*([0-9.]+)\s*ms") or grab(r"LOAD_MS:\s*([0-9.]+)"),
        "enc_ms": grab(r"enc[=:]\s*([0-9.]+)\s*ms") or grab(r"ENC_MS:\s*([0-9.]+)"),
        "dsp_ms": grab(r"dsp[=:]\s*([0-9.]+)\s*ms"),
        "dec_ms": grab(r"dec[=:]\s*([0-9.]+)\s*ms") or grab(r"DEC_MS:\s*([0-9.]+)"),
        "tok_s": grab(r"([0-9.]+)\s*tok/s"),
        "total_ms": grab(r"TOTAL_MS:\s*([0-9.]+)") or grab(r"total[=:]\s*([0-9.]+)\s*ms"),
        "dma_buf_mb": grab(r"dma[_-]buf[=:]\s*([0-9.]+)\s*M"),
    }


def _find_binary(name, fallbacks):
    cand = os.path.join(BUILD_DIR, name)
    if os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    for p in fallbacks:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def _has_fastrpc_linked(bin_path):
    r = subprocess.run(["ldd", bin_path], capture_output=True, text=True)
    return "libcdsprpc" in r.stdout or "libhexrt" in r.stdout


def _run_bench_ideas():
    bench = _find_binary("bench_hexengine", [])
    if not bench:
        return {"id": "bench_hexengine_5_ideas", "ok": False, "msg": "build/bench_hexengine not found"}
    res = _run_with_rusage([bench, "--test-ideas"], timeout=30.0)
    ok = res["rc"] == 0 and "[PASS 5/5]" in (res["stdout"] + res["stderr"])
    return {
        "id": "bench_hexengine_5_ideas",
        "ok": ok,
        "rc": res["rc"],
        "wall_ms": res["wall_ms"],
        "peak_rss_mb": res["peak_rss_mb"],
        "majflt": res["majflt"],
        "msg": "5/5 PASS" if ok else (res["stdout"] + res["stderr"])[-300:],
    }


def _run_cohere2_matrix(silicon=False):
    models_root = os.environ.get("HEXENGINE_MODELS", os.path.join(ROOT, "models"))
    cohere_bin = _find_binary("cohere2_cli", [os.environ.get("HEXENGINE_COHERE2_BIN")])
    if silicon and os.environ.get("HEXENGINE_COHERE2_BIN"):
        cand = os.environ["HEXENGINE_COHERE2_BIN"]
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            cohere_bin = cand

    model_dir = os.environ.get("HEXENGINE_COHERE2_NANO", os.path.join(models_root, "cohere-transcribe-2.0-nano"))
    ar_wav = os.path.join(model_dir, "tests", "audio", "ar_eg-1672__row_000408.wav")
    en_wav = os.path.join(model_dir, "tests", "audio", "en_us-1671__row_000110.wav")
    if not cohere_bin or not os.path.isdir(model_dir) or not os.path.isfile(ar_wav):
        return []

    env = dict(os.environ)
    rt = os.path.dirname(cohere_bin)
    dsp = env.get("ADSP_LIBRARY_PATH") or os.path.join(rt, "dsp_out")
    if os.path.isdir(dsp):
        env["ADSP_LIBRARY_PATH"] = dsp
        env["LD_LIBRARY_PATH"] = f"{rt}:{dsp}:" + env.get("LD_LIBRARY_PATH", "")
    npu_busy = _npu_lock_busy() if silicon else False
    modes = [("cpu_bf16", ["--cpu"])]
    if silicon and not npu_busy:
        modes += [
            ("hmx_fp16", []),
            ("hmx_low_mem", ["--low-mem"]),
            ("hmx_dec_q4", ["--dec-q4"]),
        ]

    out = []
    for lang, wav in (("ar", ar_wav), ("en", en_wav)):
        if not os.path.isfile(wav):
            continue
        ref_hash = None
        ref_text = None
        for mname, extra in modes:
            cmd = []
            if silicon and shutil.which("taskset") and os.cpu_count() and os.cpu_count() >= 18:
                cmd += ["taskset", "-c", "6-17"]
            cmd += [cohere_bin, "--model", model_dir, "--wav", wav, "--lang", lang] + extra
            t_before, _ = soc_temp()
            res = _run_with_rusage(cmd, env=env, timeout=120.0)
            t_after, zone = soc_temp()
            parsed = _parse_cohere2(res["stdout"], res["stderr"])
            if ref_hash is None and res["rc"] == 0 and parsed["text"]:
                ref_hash = parsed["text_sha256_16"]
                ref_text = parsed["text"]
            parity_ok = (res["rc"] == 0) and bool(parsed["text"]) and (parsed["text_sha256_16"] == ref_hash)
            thermal_ok = t_after < 88.0
            out.append({
                "id": f"cohere2_nano_{lang}_{mname}",
                "ok": parity_ok and thermal_ok,
                "rc": res["rc"],
                "parity_vs_cpu_bf16": parity_ok,
                "text_sha256_16": parsed["text_sha256_16"],
                "text_preview": parsed["text"][:80],
                "wall_ms": res["wall_ms"],
                "load_ms": parsed["load_ms"],
                "enc_ms": parsed["enc_ms"],
                "dsp_ms": parsed["dsp_ms"],
                "dec_ms": parsed["dec_ms"],
                "tok_s": parsed["tok_s"],
                "total_ms": parsed["total_ms"],
                "peak_rss_mb": res["peak_rss_mb"],
                "majflt": res["majflt"],
                "soc_temp_c": t_after,
                "thermal_zone": zone,
                "msg": "ok" if (parity_ok and thermal_ok) else f"rc={res['rc']} parity={parity_ok} temp={t_after}C ref={ref_text!r} got={parsed['text']!r}",
            })
    if silicon and npu_busy:
        out.append({
            "id": "cohere2_hmx_silicon",
            "ok": True,
            "skipped": True,
            "msg": "skipped: /tmp/hexrt_npu.lock held by live server (stop live server to run exclusive NPU silicon matrix)",
        })
    return out


def _run_llm_silicon(idle_test=False):
    if _npu_lock_busy():
        return [{
            "id": "llm_silicon_sessions",
            "ok": True,
            "skipped": True,
            "msg": "skipped: /tmp/hexrt_npu.lock held by live server (stop live server to run exclusive NPU LLM sessions)",
        }]
    models_root = os.environ.get("HEXENGINE_MODELS", os.path.join(ROOT, "models"))
    llama_bin = _find_binary("hex_llama_cli", [os.environ.get("HEXENGINE_LLAMA_BIN")])
    if os.environ.get("HEXENGINE_LLAMA_BIN"):
        cand = os.environ["HEXENGINE_LLAMA_BIN"]
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            llama_bin = cand
    model = os.environ.get("HEXENGINE_LLM_MODEL", os.path.join(models_root, "Llama-3.2-1B-Instruct-Q4_0.gguf"))
    if not llama_bin or not os.path.isfile(model):
        return []
    env = dict(os.environ)
    hd = os.path.dirname(os.path.abspath(llama_bin))
    rt = os.path.abspath(os.path.join(hd, "..", "runtime"))
    dsp = next((d for d in (env.get("ADSP_LIBRARY_PATH"), os.path.join(rt, "dsp_out"), os.path.join(ROOT, "runtime", "dsp_out")) if d and os.path.isdir(d)), None)
    if dsp:
        env["ADSP_LIBRARY_PATH"] = dsp
        env["LD_LIBRARY_PATH"] = f"{hd}:{rt}:{dsp}:" + env.get("LD_LIBRARY_PATH", "")
    cmd = []
    if shutil.which("taskset") and os.cpu_count() and os.cpu_count() >= 18:
        cmd += ["taskset", "-c", "6-17"]
    cmd += [llama_bin, model, "--stdio-server", "--ctx", "2048", "--max-batch", "4", "--no-kv-ssd"]

    p = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    out = []
    try:
        # Wait for ready
        ready = None
        t0 = time.perf_counter()
        while True:
            raw = p.stdout.readline()
            if not raw:
                break
            try:
                ev = json.loads(raw)
                if ev.get("ready"):
                    ready = ev
                    break
            except ValueError:
                pass
        if not ready:
            err = p.stderr.read().decode("utf-8", "replace")
            return [{"id": "llm_silicon_boot", "ok": False, "msg": f"worker failed to boot: {err[-300:]}"}]

        def ask(rid, prompt, max_tok=24):
            p.stdin.write((json.dumps({"id": rid, "prompt": prompt, "chat": True, "max_tokens": max_tok, "temperature": 0.0}) + "\n").encode())
            p.stdin.flush()
            chunks = []
            while True:
                line = p.stdout.readline()
                if not line:
                    return {"error": "EOF"}
                ev = json.loads(line)
                if ev.get("id") != rid:
                    continue
                if ev.get("type") == "delta":
                    chunks.append(ev.get("text", ""))
                elif ev.get("type") == "done":
                    ev["text"] = "".join(chunks)
                    return ev
                elif ev.get("type") == "error":
                    return ev

        prefix = (
            "System: You are a terse systems engineer specializing in ARM64 Oryon microarchitecture, "
            "Qualcomm Hexagon v81 HMX matrix units, VTCM scratchpad memory, FastRPC DMA-BUF arenas, "
            "zero-copy unified memory paging, and deterministic prefix KV-cache block hashing across "
            "continuous batching slots on Snapdragon X2 Elite Linux laptops. "
            "Always answer with exact hardware facts, zero filler, and one crisp sentence.\n"
        )
        r1 = ask("s1", prefix + "Question: Define cache line in one sentence.", 24)
        h1 = hashlib.sha256(r1.get("text", "").encode("utf-8")).hexdigest()[:16]
        t_c, _ = soc_temp()
        out.append({
            "id": "llm_llama1b_greedy_baseline",
            "ok": ("error" not in r1) and r1.get("nan_events", 0) == 0 and bool(r1.get("text")),
            "text_sha256_16": h1,
            "text_preview": r1.get("text", "")[:80],
            "ttft_ms": r1.get("ttft_ms"),
            "decode_tok_s": r1.get("decode_tok_s"),
            "nan_events": r1.get("nan_events", -1),
            "load_ms": ready.get("load_ms"),
            "soc_temp_c": t_c,
            "msg": r1.get("error", "ok"),
        })

        # Prefix cache hit check (same long prefix)
        r2 = ask("s2", prefix + "Question: Define cache line in one sentence.", 24)
        h2 = hashlib.sha256(r2.get("text", "").encode("utf-8")).hexdigest()[:16]
        out.append({
            "id": "llm_llama1b_prefix_cache_exact",
            "ok": ("error" not in r2) and r2.get("nan_events", 0) == 0 and h2 == h1 and r2.get("prefix_cached_tokens", 0) > 0,
            "text_sha256_16": h2,
            "parity_vs_baseline": h2 == h1,
            "prefix_cached_tokens": r2.get("prefix_cached_tokens", 0),
            "ttft_ms": r2.get("ttft_ms"),
            "decode_tok_s": r2.get("decode_tok_s"),
            "nan_events": r2.get("nan_events", -1),
            "msg": r2.get("error", "ok") if h2 == h1 else f"prefix cache drift: {h2} != {h1}",
        })

        if idle_test:
            # Regression test for the 5-second Hexagon HMX idle watchdog (rc=-32)
            time.sleep(5.8)
            r3 = ask("s3", prefix + "Question: Define cache line in one sentence.", 24)
            h3 = hashlib.sha256(r3.get("text", "").encode("utf-8")).hexdigest()[:16]
            out.append({
                "id": "llm_llama1b_post_idle_6s_watchdog",
                "ok": ("error" not in r3) and r3.get("nan_events", 0) == 0 and h3 == h1,
                "text_sha256_16": h3,
                "parity_vs_baseline": h3 == h1,
                "ttft_ms": r3.get("ttft_ms"),
                "decode_tok_s": r3.get("decode_tok_s"),
                "msg": r3.get("error", "ok"),
            })
    finally:
        try:
            if p.poll() is None:
                p.stdin.write(b'{"quit":true}\n')
                p.stdin.flush()
        except Exception:
            pass
        for strm in (p.stdin, p.stdout, p.stderr):
            try:
                if strm:
                    strm.close()
            except Exception:
                pass
        try:
            _, status, ru = os.wait4(p.pid, 0)
            rss_mb = round(ru.ru_maxrss / 1024.0, 2)
            for item in out:
                item["worker_peak_rss_mb"] = rss_mb
                item["worker_majflt"] = ru.ru_majflt
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=5)
            except Exception:
                pass
    return out


def run_layer1(silicon=False, idle_test=False):
    results = [_run_bench_ideas()]
    results.extend(_run_cohere2_matrix(silicon=silicon))
    if silicon:
        results.extend(_run_llm_silicon(idle_test=idle_test))
    all_ok = all(r["ok"] for r in results)
    return {
        "layer": 1,
        "name": "Engine & Silicon Differential Replay",
        "silicon_mode": silicon,
        "ok": all_ok,
        "passed": sum(1 for r in results if r["ok"]),
        "total": len(results),
        "results": results,
    }


if __name__ == "__main__":
    sil = "--silicon" in sys.argv
    idle = "--idle-test" in sys.argv
    rep = run_layer1(silicon=sil, idle_test=idle)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(0 if rep["ok"] else 1)

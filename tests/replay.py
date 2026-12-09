#!/usr/bin/env python3
"""HexEngine 3-Layer Differential Replay Harness.

Meticulous-inspired verification at HexEngine's 3 minimal cuts:
  Layer 1 — Engine & Silicon Trace Replay (token parity, NaNs, RSS/majflt, thermals)
  Layer 2 — serve.py Protocol & Chaos Trace Replay (minimal-cut mock NDJSON worker)
  Layer 3 — server/ui.html Mini-Meticulous Chrome CDP Replay (DOM, console, PNG hashes)

Usage:
  python3 tests/replay.py                                    # Fast portable run (L1+L2+L3)
  python3 tests/replay.py --silicon --idle-test              # Include real Hexagon NPU + 6s watchdog
  python3 tests/replay.py --record-baseline tests/base.json  # Save verified snapshot
  python3 tests/replay.py --diff tests/base.json             # Before vs. After impact diff
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import layer1_engine
import layer2_server
import layer3_ui

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _git_rev():
    try:
        r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except OSError:
        return "unknown"


def diff_reports(base, head):
    """Compare a recorded baseline snapshot against the current run."""
    diffs = []
    hard_fail = False

    def by_id(rep, layer_num):
        sec = rep.get("layers", {}).get(str(layer_num), {})
        return {r["id"]: r for r in sec.get("results", [])}

    for lnum in ("1", "2", "3"):
        bmap = by_id(base, lnum)
        hmap = by_id(head, lnum)
        for rid, hr in hmap.items():
            br = bmap.get(rid)
            if not br:
                diffs.append({"layer": int(lnum), "id": rid, "severity": "INFO", "note": "new session added"})
                continue
            # Pass -> Fail regression
            if br.get("ok") and not hr.get("ok"):
                hard_fail = True
                diffs.append({"layer": int(lnum), "id": rid, "severity": "FAIL", "note": f"regressed PASS -> FAIL ({hr.get('msg')})"})
            # Exact token/transcript hash drift
            if br.get("text_sha256_16") and hr.get("text_sha256_16") and br["text_sha256_16"] != hr["text_sha256_16"]:
                hard_fail = True
                diffs.append({
                    "layer": int(lnum), "id": rid, "severity": "FAIL",
                    "note": f"output token/text drift: {br['text_sha256_16']} -> {hr['text_sha256_16']}",
                })
            # Peak RSS anomaly (> +20% AND > +32 MB)
            brss, hrss = br.get("peak_rss_mb"), hr.get("peak_rss_mb")
            if brss and hrss and hrss > brss * 1.20 and (hrss - brss) > 32.0:
                diffs.append({
                    "layer": int(lnum), "id": rid, "severity": "WARN",
                    "note": f"peak RSS grew +{hrss - brss:.1f} MB ({brss:.1f} -> {hrss:.1f} MB)",
                })
            # Major page fault anomaly (swap/double-buffering detector)
            bmaj, hmaj = br.get("majflt", 0), hr.get("majflt", 0)
            if hmaj > max(50, bmaj * 3 + 20):
                diffs.append({
                    "layer": int(lnum), "id": rid, "severity": "WARN",
                    "note": f"major page faults spiked ({bmaj} -> {hmaj}): check mmap/swap pressure",
                })
            # Latency regression (> +20% and > +15 ms)
            bms, hms = br.get("wall_ms"), hr.get("wall_ms")
            if bms and hms and hms > bms * 1.20 and (hms - bms) > 15.0:
                diffs.append({
                    "layer": int(lnum), "id": rid, "severity": "WARN",
                    "note": f"latency slower +{hms - bms:.1f} ms ({bms:.1f} -> {hms:.1f} ms)",
                })
            elif bms and hms and hms < bms * 0.85 and (bms - hms) > 15.0:
                diffs.append({
                    "layer": int(lnum), "id": rid, "severity": "WIN",
                    "note": f"latency faster -{bms - hms:.1f} ms ({bms:.1f} -> {hms:.1f} ms)",
                })

    # Layer 3 visual keyframe hash diff
    bshots = base.get("layers", {}).get("3", {}).get("screenshots", {})
    hshots = head.get("layers", {}).get("3", {}).get("screenshots", {})
    for name, hs in hshots.items():
        bs = bshots.get(name)
        if not bs:
            diffs.append({"layer": 3, "id": f"shot:{name}", "severity": "INFO", "note": f"new screenshot ({hs['sha256_16']})"})
        elif bs["sha256_16"] != hs["sha256_16"]:
            diffs.append({
                "layer": 3, "id": f"shot:{name}", "severity": "VISUAL_DIFF",
                "note": f"visual change {bs['sha256_16']} ({bs['bytes']}B) -> {hs['sha256_16']} ({hs['bytes']}B)",
            })
    return hard_fail, diffs
def _blast_radius_layers(rev):
    """Map changed files against git rev to the minimal set of replay layers."""
    r = subprocess.run(["git", "-C", ROOT, "diff", "--name-only", rev], capture_output=True, text=True)
    u = subprocess.run(["git", "-C", ROOT, "ls-files", "--others", "--exclude-standard"], capture_output=True, text=True)
    files = [f.strip() for f in (r.stdout + "\n" + u.stdout).splitlines() if f.strip()]
    if not files:
        return {"1", "2", "3"}
    layers = set()
    for f in files:
        if f.startswith(("src/", "runtime/")) or f == "build.sh" or f == "tests/layer1_engine.py":
            layers.add("1")
        if f == "server/serve.py" or f.startswith(("tests/layer2_", "tests/mock_workers/", "tests/traces/server_")):
            layers.add("2")
        if f == "server/ui.html" or f.startswith(("tests/layer3_", "tests/traces/ui_")):
            layers.add("3")
        if f == "tests/replay.py":
            layers.update({"1", "2", "3"})
    return layers or {"1", "2", "3"}


def _run_base_in_checkout(rev, wanted, silicon, idle_test):
    """Run the current replay harness against the repo checked out at `rev` (base vs head)."""
    import shutil, tempfile
    name = f"replaybase-{os.getpid()}"
    use_ovnfs = bool(shutil.which("ovnfs"))
    base_dir = None
    try:
        if use_ovnfs:
            p = subprocess.run(["ovnfs", "new", "--name", name, "--rev", rev], cwd=ROOT, capture_output=True, text=True)
            if p.returncode == 0 and p.stdout.strip():
                base_dir = p.stdout.strip().splitlines()[-1].strip()
            else:
                use_ovnfs = False
        if not use_ovnfs:
            base_dir = tempfile.mkdtemp(prefix="hexengine_replay_base_")
            subprocess.run(["git", "-C", ROOT, "worktree", "add", "--detach", base_dir, rev], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base_tests = os.path.join(base_dir, "tests")
        if not os.path.isfile(os.path.join(base_tests, "replay.py")):
            shutil.copytree(os.path.join(ROOT, "tests"), base_tests, dirs_exist_ok=True)
        cmd = [sys.executable, os.path.join(base_tests, "replay.py"), "--layers", ",".join(sorted(wanted)), "--json"]
        if silicon:
            cmd.append("--silicon")
        if idle_test:
            cmd.append("--idle-test")
        res = subprocess.run(cmd, cwd=base_dir, capture_output=True, text=True)
        if not res.stdout.strip():
            raise RuntimeError(f"base replay at {rev} produced no output: {res.stderr[-300:]}")
        return json.loads(res.stdout)
    finally:
        if use_ovnfs:
            subprocess.run(["ovnfs", "rm", name], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif base_dir:
            subprocess.run(["git", "-C", ROOT, "worktree", "remove", "--force", base_dir], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            shutil.rmtree(base_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description="HexEngine 3-Layer Differential Replay Harness")
    ap.add_argument("--layers", default="1,2,3", help="Comma-separated layers to run (default: 1,2,3)")
    ap.add_argument("--auto-layers", action="store_true", help="Select only layers in git diff blast radius")
    ap.add_argument("--silicon", action="store_true", help="Enable real Hexagon v81 NPU + model sessions in Layer 1")
    ap.add_argument("--idle-test", action="store_true", help="Include 6s HMX idle watchdog test in Layer 1")
    ap.add_argument("--record-baseline", metavar="PATH", help="Save full JSON report as baseline snapshot")
    ap.add_argument("--diff", metavar="PATH", help="Diff current run against a recorded baseline JSON")
    ap.add_argument("--diff-git", metavar="REV", help="Checkout REV via ovnfs/worktree and diff base vs working tree")
    ap.add_argument("--save-shots", metavar="DIR", help="Save Layer 3 PNG keyframe screenshots to DIR")
    ap.add_argument("--json", action="store_true", help="Print full JSON report to stdout")
    args = ap.parse_args()

    wanted = _blast_radius_layers(args.diff_git or "HEAD") if args.auto_layers else {x.strip() for x in args.layers.split(",") if x.strip()}
    t0 = time.perf_counter()
    report = {
        "rev": _git_rev(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "silicon": args.silicon,
        "layers": {},
    }

    if "1" in wanted:
        report["layers"]["1"] = layer1_engine.run_layer1(silicon=args.silicon, idle_test=args.idle_test)
    if "2" in wanted:
        report["layers"]["2"] = layer2_server.run_layer2()
    if "3" in wanted:
        report["layers"]["3"] = layer3_ui.run_layer3(save_shots_dir=args.save_shots)

    report["total_s"] = round(time.perf_counter() - t0, 2)
    report["ok"] = all(v.get("ok", False) for v in report["layers"].values())

    if args.record_baseline:
        os.makedirs(os.path.dirname(os.path.abspath(args.record_baseline)), exist_ok=True)
        with open(args.record_baseline, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

    diff_fail = False
    diffs = []
    diff_label = None
    if args.diff:
        diff_label = args.diff
        base = json.load(open(args.diff, encoding="utf-8"))
        diff_fail, diffs = diff_reports(base, report)
        report["diff"] = {"baseline": args.diff, "hard_fail": diff_fail, "items": diffs}
    elif args.diff_git:
        diff_label = f"git:{args.diff_git}"
        base = _run_base_in_checkout(args.diff_git, wanted, args.silicon, args.idle_test)
        diff_fail, diffs = diff_reports(base, report)
        report["diff"] = {"baseline": diff_label, "base_rev": base.get("rev"), "hard_fail": diff_fail, "items": diffs}
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"=== HexEngine 3-Layer Replay ({report['rev']}, {report['total_s']}s) ===")
        for lnum in ("1", "2", "3"):
            if lnum not in report["layers"]:
                continue
            sec = report["layers"][lnum]
            status = "PASS" if sec["ok"] else "FAIL"
            print(f"\n[Layer {lnum}] {sec.get('name')} — {status} ({sec.get('passed', 0)}/{sec.get('total', 0)})")
            if sec.get("error"):
                print(f"  ERROR: {sec['error']}")
            for r in sec.get("results", []):
                mark = "SKIP" if r.get("skipped") else ("PASS" if r["ok"] else "FAIL")
                extras = []
                if r.get("wall_ms") is not None:
                    extras.append(f"{r['wall_ms']}ms")
                elif isinstance(r.get("detail"), dict) and r["detail"].get("ms") is not None:
                    extras.append(f"{r['detail']['ms']}ms")
                if r.get("peak_rss_mb") is not None:
                    extras.append(f"rss={r['peak_rss_mb']}MB")
                if r.get("majflt"):
                    extras.append(f"majflt={r['majflt']}")
                if r.get("text_sha256_16"):
                    extras.append(f"sha={r['text_sha256_16'][:8]}")
                if r.get("soc_temp_c") is not None:
                    extras.append(f"{r['soc_temp_c']}C")
                tail = f" ({', '.join(extras)})" if extras else ""
                print(f"  [{mark}] {r['id']}{tail}")
                if not r["ok"]:
                    print(f"         -> {r.get('msg') or r.get('detail')}")
            if lnum == "2" and sec.get("leaks"):
                lk = sec["leaks"]
                print(f"  [LEAKS] fd_delta={lk.get('fd_delta')} orphans={lk.get('orphans_after_exit')}")
            if lnum == "3":
                print(f"  [BROWSER] console_errors={len(sec.get('console_errors', []))} js_exceptions={len(sec.get('js_exceptions', []))} shots={list(sec.get('screenshots', {}).keys())}")
                for ce in sec.get("console_errors", []) + sec.get("js_exceptions", []):
                    print(f"         -> {ce}")

        if diff_label:
            print(f"\n=== Differential Impact vs {diff_label} ===")
            if not diffs:
                print("  ZERO DIFFS — exact behavioral, visual, and performance parity.")
            for d in diffs:
                print(f"  [{d['severity']}] L{d['layer']} {d['id']}: {d['note']}")

    sys.exit(0 if (report["ok"] and not diff_fail) else 1)


if __name__ == "__main__":
    main()

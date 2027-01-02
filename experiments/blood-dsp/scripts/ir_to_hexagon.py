#!/usr/bin/env python3
"""Normalize Blood-emitted wasm32 LLVM IR shard into standalone Hexagon ELF32 LLVM IR.

Preserves all Blood-generated safety checks (null, 32-bit wrap, disjoint mutable
aliasing, bounds, overflow), lowering traps to target-native @llvm.trap() and
removing the desktop cdylib TLS/arena firewall (not used in bare-metal pure caps:[] DSP code).
"""

from __future__ import annotations

import glob
import os
import re
import sys


_EXPORTS = {
    "hex2_blood_build_chunks",
    "hex2_blood_layout_bytes",
    "hex2_blood_pf_plan",
    "hex2_blood_pf_roles",
    "hex2_blood_pick_chunk_tiles",
    "hex2_blood_pick_ksplit",
}
_EXPORT_RE = re.compile(r"^define\s+[^@\n]*@(hex2_blood_\w+)\(", re.MULTILINE)


def find_export_shard(raw_dir: str) -> str:
    # Declarations and references may occur in other shards. `ccc` is optional.
    matches = {}
    for path in glob.glob(os.path.join(glob.escape(raw_dir), "*.ll")):
        with open(path, "r", encoding="utf-8") as f:
            exports = set(_EXPORT_RE.findall(f.read()))
        if exports:
            matches[path] = exports
    if len(matches) != 1 or next(iter(matches.values())) != _EXPORTS:
        raise RuntimeError(f"Expected one complete VM export shard {_EXPORTS}, found {matches}")
    return next(iter(matches))


_SSA_RE = re.compile(r"%[A-Za-z0-9_.]+")
_TLS_CALL_RE = re.compile(
    r"^(\s*)(%[A-Za-z0-9_.]+)\s*=\s*call ptr @llvm\.threadlocal\.address\.p0\(ptr (@__blood_[A-Za-z0-9_]+)\)\s*$"
)
_PTR_ALIAS_RE = re.compile(
    r"^\s*(%[A-Za-z0-9_.]+)\s*=\s*(?:getelementptr|bitcast|addrspacecast|select|phi)\b(.*)$"
)
_LOAD_RE = re.compile(r"^(\s*)(%[A-Za-z0-9_.]+)\s*=\s*load\s+(.*)$")
_STORE_RE = re.compile(r"^\s*store\s+(.*)$")


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "{[(<":
            depth += 1
        elif ch in "}])>":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def _parse_load(line: str) -> tuple[str, str, str, str] | None:
    """Return (indent, lhs_ssa, value_type, ptr_operand) for an LLVM load, else None."""
    m = _LOAD_RE.match(line)
    if not m:
        return None
    indent, lhs, rest = m.group(1), m.group(2), m.group(3)
    parts = _split_top_level_commas(rest)
    if len(parts) < 2:
        return None
    ty_tokens = [tok for tok in parts[0].strip().split() if tok not in ("atomic", "volatile")]
    val_ty = " ".join(ty_tokens)
    ptr_part = parts[1].strip()
    if not ptr_part.startswith("ptr "):
        return None
    ptr_op = ptr_part[4:].strip().split()[0]
    return indent, lhs, val_ty, ptr_op


def _parse_store(line: str) -> tuple[str, str] | None:
    """Return (val_part, ptr_operand) for an LLVM store, else None."""
    m = _STORE_RE.match(line)
    if not m:
        return None
    parts = _split_top_level_commas(m.group(1))
    if len(parts) < 2:
        return None
    ptr_part = parts[1].strip()
    if not ptr_part.startswith("ptr "):
        return None
    ptr_op = ptr_part[4:].strip().split()[0]
    return parts[0].strip(), ptr_op


_FN_NAME_RE = re.compile(r"@[^\s(]+")


def _fn_key(define_line: str) -> str:
    m = _FN_NAME_RE.search(define_line)
    return m.group(0) if m else define_line.split("{")[0].strip()


def normalize_ir(src: str) -> str:
    if not re.search(r'^target triple = "wasm32-unknown-unknown"$', src, re.MULTILINE):
        raise RuntimeError("Expected Blood wasm32-unknown-unknown IR (32-bit pointer ABI)")
    lines = src.splitlines()
    out = []
    has_trap_decl = False
    cur_fn: str | None = None
    block = ""
    # Per-function TLS-stubbed SSA roots and derived pointer aliases -> original @__blood_* symbol.
    fn_tls_roots: dict[str, set[str]] = {}
    cur_tls_sym: dict[str, str] = {}

    for line in lines:
        if line.startswith("target datalayout = "):
            continue
        if line.startswith("target triple = "):
            out.append('target triple = "hexagon"')
            continue

        # Blood supplies inlineable std helpers (e.g. u32.checked_mul) as
        # available_externally. There is no second shard at DSP link time:
        # keep and audit their bodies even if clang chooses not to inline.
        if line.startswith("define available_externally "):
            line = line.replace("available_externally", "internal", 1)

        if line.startswith("define "):
            cur_fn = _fn_key(line)
            block = ""
            fn_tls_roots.setdefault(cur_fn, set())
            cur_tls_sym = {}
        elif line.strip() == "}" and cur_fn is not None:
            cur_fn = None
            cur_tls_sym = {}
        elif cur_fn and line.endswith(":"):
            block = line[:-1]

        # Drop unused runtime globals / declarations / llvm.used.
        if line.startswith(("@.fn_", "@__blood_", "@llvm.used", "@llvm.compiler.used")):
            continue
        if line.startswith("declare "):
            if "@llvm." in line:
                if "@llvm.threadlocal." in line:
                    continue
                if "@llvm.trap" in line:
                    has_trap_decl = True
                out.append(line)
            continue

        # Lower Blood runtime trap calls to target-native @llvm.trap() (zero external deps).
        if "@__blood_trap_" in line:
            line = re.sub(r"call void @__blood_trap_[A-Za-z0-9_]+\([^)]*\)[^\n]*", "call void @llvm.trap()", line)

        # Strip desktop cdylib export firewall (no TLS / arena on bare-metal caps:[] DSP).
        if re.search(r"call void @__blood_(export_enter|export_leave|arena_restore|arena_foreign_exit)\(", line):
            continue
        m_tls = _TLS_CALL_RE.match(line)
        if m_tls:
            indent, ssa, sym = m_tls.group(1), m_tls.group(2), m_tls.group(3)
            # Blood 0.0.30 probes the drop-list head only on the export's
            # arena-exit path. Planner bodies must remain entirely TLS-free.
            drops_probe = sym == "@__blood_arena_drops" and block == "arena_exit"
            if not cur_fn or cur_fn[1:] not in _EXPORTS or not (
                drops_probe or sym in ("@__blood_arena_base", "@__blood_arena_wm", "@__blood_rt_tls")
            ):
                raise RuntimeError(f"Unexpected Blood TLS dependency {sym} in {cur_fn}")
            fn_tls_roots[cur_fn].add(ssa)
            cur_tls_sym[ssa] = sym
            out.append(f"{indent}{ssa} = select i1 true, ptr null, ptr null")
            continue

        # Track pointer aliases derived from TLS-stubbed SSA pointers (e.g. GEP into @__blood_rt_tls).
        if cur_tls_sym:
            m_alias = _PTR_ALIAS_RE.match(line)
            if m_alias:
                lhs, rhs = m_alias.group(1), m_alias.group(2)
                for ref in _SSA_RE.findall(rhs):
                    if ref in cur_tls_sym:
                        cur_tls_sym[lhs] = cur_tls_sym[ref]
                        break

            # Constant-fold loads and drop dead-branch stores on known bare-metal-stripped firewall TLS pointers.
            # Any unknown TLS global or unexpected load/store type is intentionally left untouched so the
            # post-normalization audit below fails loudly instead of silently emitting a null dereference.
            parsed_load = _parse_load(line)
            if parsed_load is not None:
                indent, lhs, val_ty, ptr_op = parsed_load
                sym = cur_tls_sym.get(ptr_op)
                # No arena, hence no pending drops. Only fold the direct
                # pointer load; writes or other uses must still fail audit.
                if sym == "@__blood_arena_drops" and block == "arena_exit" and line.strip() == (
                    "%drops_head = load ptr, ptr %drops_ptr, align 4"
                ):
                    out.append(f"{indent}{lhs} = select i1 true, ptr null, ptr null")
                    continue
                if sym == "@__blood_arena_base" and val_ty == "ptr":
                    out.append(f"{indent}{lhs} = select i1 true, ptr null, ptr null")
                    continue
                if sym in ("@__blood_arena_wm", "@__blood_rt_tls") and val_ty == "i64":
                    out.append(f"{indent}{lhs} = add i64 0, 0")
                    continue

            parsed_store = _parse_store(line)
            if parsed_store is not None:
                _, ptr_op = parsed_store
                if cur_tls_sym.get(ptr_op) == "@__blood_rt_tls":
                    continue
                # In 0.0.30 only the no-drops fast path restores the saved
                # watermark inline. Do not discard allocator updates.
                if block == "arena_fast" and cur_tls_sym.get(ptr_op) == "@__blood_arena_wm" and (
                    line.strip() == "store i64 %wm_in, ptr %wm_ptr, align 8"
                ):
                    continue

        # Strip wasm32-specific attributes and CPU features.
        line = re.sub(r'\s*"wasm-export-name"="[^"]*"', "", line)
        line = re.sub(r'\s*"target-cpu"="[^"]*"', "", line)
        line = re.sub(r'\s*"target-features"="[^"]*"', "", line)
        out.append(line)

    if not has_trap_decl:
        inserted = False
        final = []
        for l in out:
            if not inserted and l.startswith("attributes #0"):
                final.append("declare void @llvm.trap() cold noreturn nounwind")
                inserted = True
            final.append(l)
        if not inserted:
            final.append("declare void @llvm.trap() cold noreturn nounwind")
        out = final

    # Hard audit: verify zero loads or stores remain on any TLS-stubbed SSA pointer,
    # any pointer alias derived from one (GEP/bitcast/addrspacecast/select/phi), or literal `ptr null`.
    fn_lines: dict[str, list[str]] = {}
    audit_fn: str | None = None
    for l in out:
        if l.startswith("define "):
            audit_fn = _fn_key(l)
            fn_lines[audit_fn] = []
        elif l.strip() == "}" and audit_fn is not None:
            audit_fn = None
        elif audit_fn is not None:
            fn_lines[audit_fn].append(l)

    for fn_sig, body in fn_lines.items():
        tainted = set(fn_tls_roots.get(fn_sig, set()))
        # Fixed-point alias closure across the whole function body (handles out-of-order basic blocks / phis).
        changed = True
        while changed:
            changed = False
            for l in body:
                m_alias = _PTR_ALIAS_RE.match(l)
                if not m_alias:
                    continue
                lhs, rhs = m_alias.group(1), m_alias.group(2)
                if lhs not in tainted and any(ref in tainted for ref in _SSA_RE.findall(rhs)):
                    tainted.add(lhs)
                    changed = True

        for l in body:
            parsed_load = _parse_load(l)
            if parsed_load is not None:
                ptr_op = parsed_load[3]
                if ptr_op == "null" or ptr_op in tainted:
                    raise RuntimeError(
                        f"Unfolded load from TLS-stubbed/null pointer {ptr_op!r} in {fn_sig}: {l.strip()}"
                    )
            parsed_store = _parse_store(l)
            if parsed_store is not None:
                ptr_op = parsed_store[1]
                if ptr_op == "null" or ptr_op in tainted:
                    raise RuntimeError(
                        f"Unfolded store to TLS-stubbed/null pointer {ptr_op!r} in {fn_sig}: {l.strip()}"
                    )

    result = "\n".join(out) + "\n"

    # Hard audit: zero wasm32, zero Blood runtime calls, zero malloc/free/libc.
    for forbidden in (
        "wasm",
        "thread_local",
        "__blood_",
        "@malloc",
        "@free",
        "@blood_alloc",
        "@blood_free",
        "@printf",
        "threadlocal",
    ):
        if forbidden in result:
            raise RuntimeError(f"Forbidden token {forbidden!r} remained in normalized Hexagon IR")

    # This single-shard target must never silently import helpers from another
    # Blood module, the host runtime or libc. Only LLVM intrinsics are external.
    calls = set(re.findall(r"@([^\s(]+)\(", result))
    unresolved = {name for name in calls if not name.startswith("llvm.") and "@" + name not in fn_lines}
    if unresolved:
        raise RuntimeError(f"External functions in normalized Hexagon IR: {sorted(unresolved)}")

    return result


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <raw_ll_dir> <out_hexagon_ll>", file=sys.stderr)
        return 2
    raw_dir, out_path = sys.argv[1], sys.argv[2]
    shard = find_export_shard(raw_dir)
    with open(shard, "r", encoding="utf-8") as f:
        src = f.read()
    norm = normalize_ir(src)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(norm)
    print(f"normalized {os.path.basename(shard)} -> {out_path} ({len(norm)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

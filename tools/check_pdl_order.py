#!/usr/bin/env python3
"""The loads a programmatic dependent issues before its grid dependency wait, checked in the built SASS.

Ported from jesdga95/basalt `tools/check_pdl_order.py` (commits 0d4196ac + b0cec338) and extended with
importable helpers (`scan_sass_text`, `audit_sass_text`) and `--self-test` for `chaOS-sn-mc-blackwell`.

A kernel launched with Programmatic Dependent Launch (PDL) may start while the kernel before it is
still running: before `griddepcontrol.wait` (SASS `ACQBULK`) it may read only data no kernel in flight
writes (weights, tables, static buffers). Source order is not enough: `nvcc` may hoist a load through
a `const T* __restrict__` pointer (`ld.global.nc`, SASS `LDG.E*.CONSTANT`) above `ACQBULK`, so the
kernel reads its producer's buffer before the producer finishes.

For every function containing an `ACQBULK`, this builds the intra-function CFG, finds every
`LDG*.CONSTANT` reachable from function entry without passing an `ACQBULK`, traces each address
register back to kernel parameter offsets (`p+N` relative to `PARAM_BASE = 0x380` on sm_120/sm_121)
or non-zero constant bank symbols (`sym`), and checks them against an optional allowlist.

Usage:
    python3 tools/check_pdl_order.py [--allow tools/pdl_order.allow] [--cuobjdump PATH] [--jobs N] [--list] PATH...
    python3 tools/check_pdl_order.py --self-test
"""

from __future__ import annotations

import argparse
import bisect
import functools
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
CBANK = re.compile(r"c\[(0x[0-9a-f]+)\]\[(0x[0-9a-f]+)\]")
REG = re.compile(r"\b(U?R)(\d+)\b")
PARAM_BASE = 0x380  # first kernel parameter offset in constant bank 0 (sm_120, sm_121)
NO_DEST = (
    "ST",
    "RED",
    "BRA",
    "EXIT",
    "BAR",
    "CCTL",
    "ISETP",
    "FSETP",
    "DSETP",
    "HSETP",
    "BSSY",
    "BSYNC",
    "DEPBAR",
    "WARPSYNC",
    "RET",
    "CALL",
    "NOP",
    "PLOP3",
    "UISETP",
    "ACQBULK",
    "MEMBAR",
    "ERRBAR",
    "SYNCS",
    "BREAK",
    "YIELD",
)


def family(demangled: str) -> str:
    """The kernel's qualified name without template arguments, parameters, or anonymous namespaces."""
    s = demangled.replace("(anonymous namespace)::", "")
    out, depth = [], 0
    for c in s:
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif depth == 0:
            out.append(c)
    s = "".join(out)
    s = s.split("(")[0]
    return s.replace("void ", "").strip()


def strip_pred(ins_text: str) -> str:
    return re.sub(r"^@!?U?P\w+\s+", "", ins_text)


def split_ins(ins_text: str) -> tuple[str, str | None, list[str]]:
    body = strip_pred(ins_text)
    op, _, args = body.partition(" ")
    parts = [p.strip() for p in args.split(",")] if args else []
    if op.startswith(NO_DEST) or op.startswith("LDGSTS"):
        return op, None, parts
    return op, (parts[0] if parts else None), parts[1:]


def width(op: str) -> int:
    if ".128" in op:
        return 4
    if ".64" in op or "WIDE" in op:
        return 2
    return 1


class Tracer:
    """The parameter offsets and tables a register's value is computed from, per function."""

    def __init__(self, ins: list[tuple[int, str]]) -> None:
        self.ops: list[str] = []
        self.srcs: list[str] = []
        self.defs: dict[tuple[str, int], list[int]] = {}
        self.memo: dict[tuple[int, str], frozenset[str]] = {}
        for j, (_, text) in enumerate(ins):
            op, dest, srcs = split_ins(text)
            self.ops.append(op)
            self.srcs.append(", ".join(srcs))
            dm = REG.match(dest.lstrip("-|")) if dest else None
            if dm:
                for r in range(int(dm.group(2)), int(dm.group(2)) + width(op)):
                    self.defs.setdefault((dm.group(1), r), []).append(j)

    def before(self, k: int, reg: str, depth: int = 0) -> frozenset[str]:
        """`reg`'s roots as instruction `k` reads it."""
        m = REG.fullmatch(reg)
        if not m or depth > 64:
            return frozenset()
        d = self.defs.get((m.group(1), int(m.group(2))), [])
        x = bisect.bisect_left(d, k) - 1
        if x < 0:
            return frozenset()
        j = d[x]
        key = (j, reg)
        if key not in self.memo:
            self.memo[key] = frozenset()  # cycle breaker
            self.memo[key] = self.at(j, depth)
        return self.memo[key]

    def at(self, j: int, depth: int) -> frozenset[str]:
        op, src = self.ops[j], self.srcs[j]
        out: set[str] = set()
        for bank, off in CBANK.findall(src):
            o = int(off, 16)
            if bank != "0x0":
                out.add("sym")
            elif o >= PARAM_BASE:
                out.add(f"p+{o - PARAM_BASE}")
        if op.startswith(("LDG", "LD.", "LDS", "LDL")):
            am = re.search(r"\]\[(U?R\d+)", src) or re.search(r"\[(U?R\d+)", src)
            if am and not op.startswith(("LDS", "LDL")):
                out |= self.before(j, am.group(1), depth + 1)  # pointer loaded from memory
            return frozenset(out)
        for rk, rnum in REG.findall(src):
            out |= self.before(j, rk + rnum, depth + 1)
            if width(op) == 2:
                out |= self.before(j, f"{rk}{int(rnum) + 1}", depth + 1)
        return frozenset(out)


def pre_wait_loads(ins: list[tuple[int, str]]) -> list[int]:
    """Indices of the LDG*.CONSTANT instructions reachable from entry without passing an ACQBULK."""
    n = len(ins)
    if n == 0:
        return []
    at = {a: k for k, (a, _) in enumerate(ins)}
    succ: list[list[int]] = [[] for _ in range(n)]
    for k, (_, text) in enumerate(ins):
        body = strip_pred(text)
        op, _, rest = body.partition(" ")
        args = [a.strip() for a in rest.split(",")] if rest else []
        tm = re.search(r"\b(0x[0-9a-f]+)\s*$", body)
        if op.startswith(("BRA", "CALL", "BREAK", "WARPSYNC")) and tm and int(tm.group(1), 16) in at:
            succ[k].append(at[int(tm.group(1), 16)])
        is_cond_bra = op.startswith("BRA") and bool(args and re.match(r"!?U?P\d", args[0]))
        if not (op.startswith(("BRA", "EXIT", "RET", "BRX", "JMX", "KILL")) and not text.startswith("@") and not is_cond_bra) and k + 1 < n:
            succ[k].append(k + 1)
    reach = [False] * n
    stack = [0]
    while stack:
        k = stack.pop()
        if reach[k]:
            continue
        reach[k] = True
        if "ACQBULK" not in ins[k][1]:
            stack.extend(succ[k])
    return [k for k in range(n) if reach[k] and "LDG" in ins[k][1] and ".CONSTANT" in ins[k][1]]


def scan_function(name: str, lines: list[str]) -> list[tuple[int, frozenset[str]]] | None:
    if not any("ACQBULK" in line for line in lines):
        return None
    ins: list[tuple[int, str]] = []
    for line in lines:
        m = INS.search(line)
        if m:
            ins.append((int(m.group(1), 16), m.group(2)))
    tr = Tracer(ins)
    found: list[tuple[int, frozenset[str]]] = []
    for k in pre_wait_loads(ins):
        am = re.search(r"\]\[(U?R\d+)", ins[k][1]) or re.search(r"\[(U?R\d+)", ins[k][1])
        roots = tr.before(k, am.group(1)) if am else frozenset()
        found.append((ins[k][0], frozenset(roots) if roots else frozenset({"?"})))
    return found


def _scan_sass_lines(lines_iter) -> tuple[dict[str, list[tuple[int, frozenset[str]]]], int, int]:
    """Internal scanner returning (findings, total_functions, pdl_functions)."""
    findings: dict[str, list[tuple[int, frozenset[str]]]] = {}
    total_funcs = 0
    pdl_funcs = 0
    name: str | None = None
    lines: list[str] = []

    def flush() -> None:
        nonlocal total_funcs, pdl_funcs
        if name is not None:
            total_funcs += 1
            res = scan_function(name, lines)
            if res is not None:
                pdl_funcs += 1
                if res:
                    findings[name] = res

    for line in lines_iter:
        if "Function : " in line:
            flush()
            name = line.split("Function : ", 1)[1].strip()
            lines = []
        elif name is not None:
            lines.append(line)
    flush()
    return findings, total_funcs, pdl_funcs


def scan_sass_text(sass_text: str) -> dict[str, list[tuple[int, frozenset[str]]]]:
    """Scan `cuobjdump -sass` text and return `{func_name: [(addr, roots), ...]}` for pre-wait loads."""
    findings, _, _ = _scan_sass_lines(sass_text.splitlines())
    return findings


def scan_file(path: str, cuobjdump: str) -> tuple[dict[str, list[tuple[int, frozenset[str]]]], int, int]:
    """Run `cuobjdump -sass` on `path` and return `(findings, total_functions, pdl_functions)`."""
    proc = subprocess.Popen(
        [cuobjdump, "-sass", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )
    assert proc.stdout is not None
    findings, total_funcs, pdl_funcs = _scan_sass_lines(proc.stdout)
    proc.wait()
    return findings, total_funcs, pdl_funcs


def load_allow(path: str) -> list[tuple[re.Pattern[str], set[str]]]:
    rules: list[tuple[re.Pattern[str], set[str]]] = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            fam, _, allowed = line.partition(" ")
            rules.append((re.compile(fam + r"\Z"), {a.strip() for a in allowed.split(",") if a.strip()}))
    return rules


def demangle(names: list[str]) -> list[str]:
    if not names:
        return []
    try:
        out = subprocess.run(
            ["c++filt"],
            input="\n".join(names),
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        lines = out.splitlines()
        return lines if len(lines) == len(names) else list(names)
    except (OSError, subprocess.CalledProcessError):
        return list(names)


def audit_sass_text(
    sass_text: str,
    allow_path: str | None = None,
    *,
    findings: dict[str, list[tuple[int, frozenset[str]]]] | None = None,
) -> tuple[bool, list[str]]:
    """Audit SASS text against an optional allowlist.

    Returns `(passed, violation_lines)`. When `allow_path` is `None`, any pre-wait `LDG*.CONSTANT`
    load before `ACQBULK` is reported as a violation.
    """
    funcs = scan_sass_text(sass_text) if findings is None else findings
    if not funcs:
        return True, []
    rules = load_allow(allow_path) if allow_path is not None else []
    names = sorted(funcs)
    fams = dict(zip(names, (family(d) for d in demangle(names))))
    violations: list[str] = []
    for n in names:
        allowed: set[str] = set()
        for rx, al in rules:
            if rx.match(fams[n]):
                allowed |= al
        for addr, roots in funcs[n]:
            if not roots <= allowed:
                roots_s = ",".join(sorted(roots))
                allowed_s = ",".join(sorted(allowed)) or "nothing"
                msg = f"{fams[n]}: load at /*{addr:04x}*/ before ACQBULK reads {roots_s} (allowed: {allowed_s})"
                if fams[n] != n:
                    msg += f" [{n}]"
                violations.append(msg)
    return len(violations) == 0, violations


def run_self_test() -> int:
    """Run built-in unit checks on synthetic Blackwell SASS snippets."""
    synthetic_sass = """
	Function : k_bad_hoist
	/*0000*/                   IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x388] ;
	/*0010*/                   IMAD.MOV.U32 R3, RZ, RZ, c[0x0][0x38c] ;
	/*0020*/                   LDG.E.CONSTANT R4, desc[UR4][R2.64] ;
	/*0030*/                   ACQBULK ;
	/*0040*/                   EXIT ;

	Function : k_clean_after_wait
	/*0000*/                   IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x388] ;
	/*0010*/                   ACQBULK ;
	/*0020*/                   LDG.E.CONSTANT R4, desc[UR4][R2.64] ;
	/*0030*/                   EXIT ;

	Function : k_branch_bypass
	/*0000*/                   LDC.64 R6, c[0x0][0x390] ;
	/*0010*/               @P0 BRA 0x0030 ;
	/*0020*/                   ACQBULK ;
	/*0030*/                   LDG.E.64.CONSTANT R8, [R6.64+0x10] ;
	/*0040*/                   EXIT ;

	Function : k_const_sym
	/*0000*/                   MOV R2, c[0x2][0x10] ;
	/*0010*/                   LDG.E.CONSTANT R4, [R2.64] ;
	/*0020*/                   ACQBULK ;
	/*0030*/                   EXIT ;

	Function : k_no_pdl
	/*0000*/                   MOV R2, c[0x0][0x380] ;
	/*0010*/                   LDG.E.CONSTANT R4, [R2.64] ;
	/*0020*/                   EXIT ;

	Function : k_desc_ptr_chase
	/*0000*/                   ULDC.64 UR4, c[0x0][0x380] ;
	/*0010*/                   LDC.64 R2, c[0x0][0x390] ;
	/*0020*/                   LDG.E.64 R6, desc[UR4][R2.64] ;
	/*0030*/                   LDG.E.CONSTANT R8, desc[UR4][R6.64] ;
	/*0040*/                   ACQBULK ;
	/*0050*/                   EXIT ;

	Function : k_bra_pred_arg
	/*0000*/                   LDC.64 R2, c[0x0][0x388] ;
	/*0010*/                   BRA P0, 0x0040 ;
	/*0020*/                   LDG.E.CONSTANT R4, desc[UR4][R2.64] ;
	/*0030*/                   ACQBULK ;
	/*0040*/                   EXIT ;
"""

    findings = scan_sass_text(synthetic_sass)
    assert set(findings.keys()) == {
        "k_bad_hoist",
        "k_branch_bypass",
        "k_const_sym",
        "k_desc_ptr_chase",
        "k_bra_pred_arg",
    }, f"unexpected flagged functions: {sorted(findings.keys())}"
    assert findings["k_bad_hoist"] == [(0x0020, frozenset({"p+8"}))], f"bad hoist mismatch: {findings['k_bad_hoist']}"
    assert findings["k_branch_bypass"] == [(0x0030, frozenset({"p+16"}))], (
        f"branch bypass mismatch: {findings['k_branch_bypass']}"
    )
    assert findings["k_const_sym"] == [(0x0010, frozenset({"sym"}))], f"const sym mismatch: {findings['k_const_sym']}"
    assert findings["k_desc_ptr_chase"] == [(0x0030, frozenset({"p+16"}))], (
        f"desc ptr chase mismatch: {findings['k_desc_ptr_chase']}"
    )
    assert findings["k_bra_pred_arg"] == [(0x0020, frozenset({"p+8"}))], (
        f"bra pred-arg fallthrough mismatch: {findings['k_bra_pred_arg']}"
    )
    assert "k_clean_after_wait" not in findings
    assert "k_no_pdl" not in findings

    ok_none, viol_none = audit_sass_text(synthetic_sass, None)
    assert not ok_none and len(viol_none) == 5, f"expected 5 violations, got ok={ok_none} viol={viol_none}"

    clean_only = """
	Function : k_clean_only
	/*0000*/                   MOV R2, c[0x0][0x380] ;
	/*0010*/                   ACQBULK ;
	/*0020*/                   LDG.E.CONSTANT R4, [R2.64] ;
	/*0030*/                   EXIT ;
"""
    ok_clean, viol_clean = audit_sass_text(clean_only, None)
    assert ok_clean and not viol_clean, f"expected clean pass, got ok={ok_clean} viol={viol_clean}"

    with tempfile.NamedTemporaryFile("w", suffix=".allow", delete=False, encoding="utf-8") as tf:
        tf.write("# allow audited pre-wait weight reads\n")
        tf.write("k_bad_hoist p+8\n")
        tf.write("k_branch_bypass p+16\n")
        tf.write("k_const_sym sym\n")
        tf.write("k_desc_ptr_chase p+16\n")
        tf.write("k_bra_pred_arg p+8\n")
        allow_ok_path = tf.name
    with tempfile.NamedTemporaryFile("w", suffix=".allow", delete=False, encoding="utf-8") as tf:
        tf.write("k_bad_hoist p+0\n")
        allow_bad_path = tf.name
    try:
        ok_allow, viol_allow = audit_sass_text(synthetic_sass, allow_ok_path)
        assert ok_allow and not viol_allow, f"expected allowlist pass, got viol={viol_allow}"
        ok_partial, viol_partial = audit_sass_text(synthetic_sass, allow_bad_path)
        assert not ok_partial and len(viol_partial) == 5, f"expected allowlist fail, got viol={viol_partial}"
    finally:
        os.unlink(allow_ok_path)
        os.unlink(allow_bad_path)

    print(
        "[pdl-audit] self-test PASS: caught hoisted p+8, branch-bypass p+16, and const-bank sym; "
        "post-ACQBULK and allowlisted loads passed"
    )
    return 0


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default_allow = os.path.join(here, "pdl_order.allow")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", help="Build directories (*.cu.o) or cubin/object/executable files")
    ap.add_argument("--allow", default=None, help=f"Allowlist file (default: {default_allow} if present)")
    ap.add_argument("--cuobjdump", default="cuobjdump")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--list", action="store_true", help="Print every family with its pre-wait load roots")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic SASS self-tests and exit")
    a = ap.parse_args()

    if a.self_test:
        return run_self_test()

    if not a.paths:
        ap.error("the following arguments are required: paths (or pass --self-test)")

    files: list[str] = []
    for p in a.paths:
        if os.path.isdir(p):
            for d, _, fs in os.walk(p):
                files += [os.path.join(d, f) for f in fs if f.endswith((".cu.o", ".cubin"))]
        else:
            files.append(p)
    if not files:
        print(f"check_pdl_order: no objects with device code under {' '.join(a.paths)}", file=sys.stderr)
        return 1

    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        per_file = list(ex.map(functools.partial(scan_file, cuobjdump=a.cuobjdump), sorted(files)))

    funcs: dict[str, list[tuple[int, frozenset[str]]]] = {}
    total_funcs = 0
    pdl_funcs = 0
    for res, n_tot, n_pdl in per_file:
        total_funcs += n_tot
        pdl_funcs += n_pdl
        funcs.update(res)

    if total_funcs == 0:
        print(
            f"check_pdl_order: no SASS functions decoded in {len(files)} file(s): is {a.cuobjdump} working?",
            file=sys.stderr,
        )
        return 1

    names = sorted(funcs)
    fams = dict(zip(names, (family(d) for d in demangle(names))))
    if a.list:
        seen: dict[str, set[str]] = {}
        for n in names:
            seen.setdefault(fams[n], set()).update(*(r for _, r in funcs[n]))
        for fam in sorted(seen):
            print(fam, ",".join(sorted(seen[fam])))
        return 0

    allow_path = a.allow
    if allow_path is None and os.path.isfile(default_allow):
        allow_path = default_allow
    if allow_path is not None and not os.path.isfile(allow_path):
        print(f"check_pdl_order: allowlist not found: {allow_path}", file=sys.stderr)
        return 1

    ok, violations = audit_sass_text("", allow_path, findings=funcs)
    if not ok:
        for line in violations:
            print(line, file=sys.stderr)
        print(
            f"check_pdl_order: {len(violations)} load(s) before ACQBULK not in {allow_path or 'allowlist'}: "
            "read producer data after pdl_wait() without __restrict__, or list the audited weights",
            file=sys.stderr,
        )
        return 1

    print(
        f"check_pdl_order: OK ({total_funcs} function(s), {pdl_funcs} with ACQBULK, "
        f"{len(names)} with audited pre-wait load(s))"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

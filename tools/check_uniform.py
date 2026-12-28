#!/usr/bin/env python3
"""Scan CUDA SASS for divergent-branch uniform-register (UR*) clobbers.

Adapted from metamorphysics/mmp_sgs_uwlab `tools/check_uniform.py` (BSD-3-Clause)
and extended with Ampere/Blackwell (`sm_86`/`sm_120`) opcode handling, importable
helpers (`scan_sass_text`, `audit_sass_text`), allowlist support, and `--self-test`
for `chaOS-sn-mc-ampere`.

ptxas 12.8-13.4 on Turing/Ampere/Blackwell uniform datapaths can store a
warp-shared base pointer or value in a uniform register (`UR*`), overwrite that
`UR*` on one side of a divergent `@P* BRA`, and still read the old `UR*` on the
other side before reconvergence. Because a warp shares one `UR*` register file,
the second side reads the clobbered value silently (illegal memory access or
wrong bits, no warning).

Note: branches that use a non-uniform predicate (`@P0 BRA`) even though all
lanes agree at runtime (e.g. `warp_id == 0`) can produce harmless findings.
Audit findings or list verified warp-uniform cases in an allowlist file.

Usage:
    python3 tools/check_uniform.py [--allow tools/uniform_clobber.allow] [--cuobjdump PATH] [--jobs N] [--list] PATH...
    python3 tools/check_uniform.py --self-test
"""

from __future__ import annotations

import argparse
import functools
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

INS = re.compile(r"/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
GUARD = re.compile(r"^@(!?)(U?P\w+)\s+")
# Instructions that never write to a UR* register, even when starting with `U`.
# Includes uniform predicate compares (UISETP/UFSETP/UPLOP3), uniform stores
# (UST*), TMA ops (UTMA*), and tcgen05 ops (UTC*).
NODST = re.compile(
    r"^(ST|BRA|BRX|JMP|JMX|RET|CALL|EXIT|BSYNC|BSSY|NOP|WARPSYNC|BREAK|BMOV|"
    r"UST|USTORE|KILL|BPT|UISETP|UFSETP|UDSETP|UHSETP|UPLOP3|UTMA|UTC|"
    r"UBRA|UBRX|UJMP|URET|UCALL|UEXIT|UWARPSYNC|UBAR|UMEMBAR|UERRBAR|"
    r"UDEPBAR|USYNCS|UACQBULK|UCCTL|URED)"
)
UR_WRITE_PREFIXES = ("U", "R2UR", "S2UR", "CS2UR", "LDCU", "VOTEU")
CALL_TARGET = re.compile(r"CALL\.REL\S*\s+(0x[0-9a-f]+)")
HEX_ADDR = re.compile(r"\b0x[0-9a-f]+\b")


def family(demangled: str) -> str:
    """Qualified function name without template arguments, parameters, or anonymous namespaces."""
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


def _regs(tok: str, wide: int) -> set[int]:
    m = re.search(r"\bUR(\d+)\b", tok)
    return {int(m.group(1)) + k for k in range(wide)} if m else set()


def parse_ins(text: str) -> tuple[str | None, str, set[int], set[int], list[str]]:
    """Return `(guard_pred, op, ur_written, ur_read, args)` for one SASS instruction."""
    g = GUARD.match(text)
    body = text[g.end() :] if g else text
    op, _, rest = body.partition(" ")
    args = [a.strip() for a in rest.split(",")] if rest else []
    wide = (
        4
        if ".128" in op
        else 2
        if (".64" in op or "WIDE" in op or op.startswith(("UIMAD.WIDE", "UMOV.64")))
        else 1
    )
    w: set[int] = set()
    r: set[int] = set()
    first: int | None = None
    if op.startswith(UR_WRITE_PREFIXES) and not NODST.match(op):
        for i, a in enumerate(args):
            if re.match(r"^!?UP\w+$|^!?UPT$", a):
                continue
            if re.match(r"^UR\d+", a):
                first = i
            break
        if first is not None:
            w = _regs(args[first], wide)
    for i, a in enumerate(args):
        if i == first:
            continue
        read_wide = 2 if (".64" in a or ".64" in op or "WIDE" in op or "c[" in a or "desc[" in a) else 1
        for m in re.finditer(r"\bUR(\d+)\b", a):
            r |= {int(m.group(1)) + k for k in range(read_wide)}
    return (g.group(2) if g else None), op, w, r, args


def _functions(ins: list[tuple[int, str]]) -> tuple[dict[int, int], list[tuple[int, int]]]:
    at = {a: i for i, (a, _) in enumerate(ins)}
    entry = {0}
    for _, t in ins:
        m = CALL_TARGET.search(t)
        if m and int(m.group(1), 16) in at:
            entry.add(at[int(m.group(1), 16)])
    e = sorted(entry)
    return at, list(zip(e, e[1:] + [len(ins)]))


def scan_function(ins: list[tuple[int, str]]) -> list[tuple[int, int, int, str, int]]:
    """Return deduplicated `(ur, branch_addr, write_addr, write_text, other_addr)` findings."""
    if not ins:
        return []
    parsed = [parse_ins(t) for _, t in ins]
    at, funcs = _functions(ins)
    start = {f[0]: k for k, f in enumerate(funcs)}

    writes: list[set[int]] = [set() for _ in funcs]
    callees: list[set[int]] = [set() for _ in funcs]
    for k, (a, b) in enumerate(funcs):
        for i in range(a, b):
            writes[k] |= parsed[i][2]
            if parsed[i][1].startswith("CALL.REL"):
                m = HEX_ADDR.search(ins[i][1])
                if m and int(m.group(0), 16) in at:
                    callees[k].add(start[at[int(m.group(0), 16)]])
    for _ in funcs:
        for k in range(len(funcs)):
            for c in callees[k]:
                writes[k] |= writes[c]

    found: list[tuple[int, int, int, str, int]] = []
    for _k, (a, b) in enumerate(funcs):
        lead = {a}
        succ: dict[int, list[int]] = {}
        for i in range(a, b):
            g, op, _, _, args = parsed[i]
            if op.startswith("BRA"):
                m = HEX_ADDR.search(ins[i][1])
                t = at.get(int(m.group(0), 16)) if m else None
                always = g in (None, "PT") and not (args and re.match(r"!?U?P\d", args[0]))
                s = [] if always else [i + 1]
                if t is not None and a <= t < b:
                    s.append(t)
                    lead.add(t)
                succ[i] = s
                lead.add(i + 1)
            elif op.startswith(("EXIT", "RET")):
                succ[i] = [] if g in (None, "PT") else [i + 1]
                lead.add(i + 1)

        blocks = sorted(x for x in lead if x < b)
        idx = {x: n for n, x in enumerate(blocks)}
        n = len(blocks)
        ends = blocks[1:] + [b]
        edges = [[idx[x] for x in succ.get(e - 1, [e] if e < b else []) if x in idx] for e in ends]

        use: list[set[int]] = []
        defs: list[set[int]] = []
        wr: list[dict[int, int]] = []
        for x, e in zip(blocks, ends):
            u: set[int] = set()
            d: set[int] = set()
            w: dict[int, int] = {}
            for i in range(x, e):
                g, op, W, R, _ = parsed[i]
                u |= R - d
                if op.startswith("CALL.REL"):
                    m = HEX_ADDR.search(ins[i][1])
                    c = start.get(at.get(int(m.group(0), 16))) if m else None
                    for q in writes[c] if c is not None else ():
                        w.setdefault(q, i)
                for q in W:
                    w.setdefault(q, i)
                if g is None:
                    d |= W
            use.append(u)
            defs.append(d)
            wr.append(w)

        live: list[set[int]] = [set() for _ in blocks]
        changed = True
        while changed:
            changed = False
            for v in range(n - 1, -1, -1):
                out = set().union(*(live[s] for s in edges[v])) if edges[v] else set()
                x = use[v] | (out - defs[v])
                if x != live[v]:
                    live[v] = x
                    changed = True

        # Immediate postdominators via bitsets (node n is synthetic exit).
        full = (1 << (n + 1)) - 1
        pd = [full] * n + [1 << n]
        changed = True
        while changed:
            changed = False
            for v in range(n - 1, -1, -1):
                x = full
                for s in edges[v] or [n]:
                    x &= pd[s]
                x |= 1 << v
                if x != pd[v]:
                    pd[v] = x
                    changed = True

        def reach(v: int, stop: int) -> set[int]:
            seen: set[int] = set()
            todo = [v]
            while todo:
                q = todo.pop()
                if q in seen or q == stop:
                    continue
                seen.add(q)
                todo.extend(edges[q])
            return seen

        for v in range(n):
            i = ends[v] - 1
            g, op, _, _, args = parsed[i]
            if len(edges[v]) < 2 or edges[v][0] == edges[v][1] or not op.startswith("BRA") or ".U" in op:
                continue
            if (g or "").startswith("UP") or (args and re.match(r"!?UP\d", args[0])):
                continue
            cand = pd[v] & ~(1 << v)
            if not cand:
                continue
            stop = max(
                (q for q in range(n + 1) if (cand >> q) & 1),
                key=lambda q: pd[q].bit_count(),
            )
            sides = [reach(s, stop) for s in edges[v]]
            for p in (0, 1):
                here = sides[p] - sides[1 - p]
                there = edges[v][1 - p]
                if there == stop:
                    continue
                for q in here:
                    for ur, j in wr[q].items():
                        if ur in live[there]:
                            found.append((ur, ins[i][0], ins[j][0], ins[j][1].strip(), ins[blocks[there]][0]))

    seen: dict[tuple[int, int], tuple[int, int, int, str, int]] = {}
    for f in found:
        seen.setdefault((f[0], f[2]), f)
    return sorted(seen.values(), key=lambda f: (f[2], f[0]))


def _scan_sass_lines(
    lines_iter,
) -> tuple[dict[str, list[tuple[int, int, int, str, int]]], int]:
    """Internal scanner returning `(findings, total_functions)`."""
    findings: dict[str, list[tuple[int, int, int, str, int]]] = {}
    total_funcs = 0
    name: str | None = None
    ins: list[tuple[int, str]] = []

    def flush() -> None:
        nonlocal total_funcs
        if name is not None:
            total_funcs += 1
            res = scan_function(ins)
            if res:
                findings[name] = res

    for line in lines_iter:
        if "Function : " in line:
            flush()
            name = line.split("Function : ", 1)[1].strip()
            ins = []
        elif name is not None:
            m = INS.search(line)
            if m:
                ins.append((int(m.group(1), 16), m.group(2)))
    flush()
    return findings, total_funcs


def scan_sass_text(sass_text: str) -> dict[str, list[tuple[int, int, int, str, int]]]:
    """Scan `cuobjdump -sass` text and return `{func_name: [(ur, br, wr, text, other), ...]}`."""
    findings, _ = _scan_sass_lines(sass_text.splitlines())
    return findings


def scan_file(path: str, cuobjdump: str) -> tuple[dict[str, list[tuple[int, int, int, str, int]]], int]:
    """Run `cuobjdump -sass` (or read `.sass`/`.txt`) and return `(findings, total_functions)`."""
    if path.endswith((".txt", ".sass")):
        with open(path, encoding="utf-8", errors="replace") as f:
            return _scan_sass_lines(f)
    proc = subprocess.Popen(
        [cuobjdump, "-sass", path],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        errors="replace",
    )
    assert proc.stdout is not None
    findings, total_funcs = _scan_sass_lines(proc.stdout)
    proc.wait()
    return findings, total_funcs


def load_allow(path: str) -> list[tuple[re.Pattern[str], set[str]]]:
    """Load allowlist lines of `<kernel_name_regex> <comma-separated URn or *>`."""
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
    findings: dict[str, list[tuple[int, int, int, str, int]]] | None = None,
) -> tuple[bool, list[str]]:
    """Audit SASS text for divergent UR* clobbers against an optional allowlist.

    Returns `(passed, violation_lines)`. When `allow_path` is `None`, any finding
    is reported as a violation.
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
        if "*" in allowed:
            continue
        for ur, br, wr, wr_text, other in funcs[n]:
            reg_name = f"UR{ur}"
            if reg_name not in allowed:
                msg = (
                    f"{fams[n]}: {reg_name} written at /*{wr:04x}*/ ({wr_text}) while "
                    f"threads going to /*{other:04x}*/ at /*{br:04x}*/ still read it"
                )
                if fams[n] != n:
                    msg += f" [{n}]"
                violations.append(msg)
    return len(violations) == 0, violations


def run_self_test() -> int:
    """Run built-in unit checks on synthetic Ampere/Blackwell SASS snippets."""
    synthetic_sass = """
	Function : k_bad_ur_clobber
	/*0000*/                   UIADD3 UR7, UPT, UPT, UR6, -UR7, URZ ;
	/*0010*/               @P0 BRA 0x0040 ;
	/*0020*/                   UMOV UR7, 0x44778010 ;
	/*0030*/                   BRA 0x0050 ;
	/*0040*/                   IMAD R26, R31, R26, UR7 ;
	/*0050*/                   EXIT ;

	Function : k_bad_desc64_hi
	/*0000*/                   ULDC.64 UR4, c[0x0][0x160] ;
	/*0010*/               @P0 BRA 0x0040 ;
	/*0020*/                   UMOV UR5, 0x1234 ;
	/*0030*/                   BRA 0x0050 ;
	/*0040*/                   LDG.E.CONSTANT R4, desc[UR4][R2.64] ;
	/*0050*/                   EXIT ;

	Function : k_safe_uniform_branch
	/*0000*/                   UIADD3 UR7, UPT, UPT, UR6, -UR7, URZ ;
	/*0010*/              @UP0 BRA 0x0040 ;
	/*0020*/                   UMOV UR7, 0x44778010 ;
	/*0030*/                   BRA 0x0050 ;
	/*0040*/                   IMAD R26, R31, R26, UR7 ;
	/*0050*/                   EXIT ;

	Function : k_safe_disjoint_ur
	/*0000*/                   UIADD3 UR7, UPT, UPT, UR6, -UR7, URZ ;
	/*0010*/               @P0 BRA 0x0040 ;
	/*0020*/                   UMOV UR9, 0x44778010 ;
	/*0030*/                   BRA 0x0050 ;
	/*0040*/                   IMAD R26, R31, R26, UR7 ;
	/*0050*/                   EXIT ;

	Function : k_safe_nodst_ops
	/*0000*/                   ULDC.64 UR6, c[0x0][0x160] ;
	/*0010*/               @P0 BRA 0x0050 ;
	/*0020*/                   UISETP.NE.AND UP0, UPT, UR6, URZ, UPT ;
	/*0030*/                   USTG.E [UR6], R4 ;
	/*0040*/                   BRA 0x0060 ;
	/*0050*/                   IMAD R26, R31, R26, UR6 ;
	/*0060*/                   EXIT ;
"""

    findings = scan_sass_text(synthetic_sass)
    assert set(findings.keys()) == {"k_bad_ur_clobber", "k_bad_desc64_hi"}, (
        f"unexpected flagged functions: {sorted(findings.keys())}"
    )
    assert len(findings["k_bad_ur_clobber"]) == 1 and findings["k_bad_ur_clobber"][0][0] == 7, (
        f"expected UR7 clobber, got {findings['k_bad_ur_clobber']}"
    )
    assert len(findings["k_bad_desc64_hi"]) == 1 and findings["k_bad_desc64_hi"][0][0] == 5, (
        f"expected UR5 desc64 clobber, got {findings['k_bad_desc64_hi']}"
    )

    ok_none, viol_none = audit_sass_text(synthetic_sass, None)
    assert not ok_none and len(viol_none) == 2, f"expected 2 violations, got ok={ok_none} viol={viol_none}"

    with tempfile.NamedTemporaryFile("w", suffix=".allow", delete=False, encoding="utf-8") as tf:
        tf.write("# audited warp-uniform branches\n")
        tf.write("k_bad_ur_clobber UR7\n")
        tf.write("k_bad_desc64_hi UR5\n")
        allow_ok_path = tf.name
    with tempfile.NamedTemporaryFile("w", suffix=".allow", delete=False, encoding="utf-8") as tf:
        tf.write("k_bad_ur_clobber UR8\n")
        allow_bad_path = tf.name
    try:
        ok_allow, viol_allow = audit_sass_text(synthetic_sass, allow_ok_path)
        assert ok_allow and not viol_allow, f"expected allowlist pass, got viol={viol_allow}"
        ok_partial, viol_partial = audit_sass_text(synthetic_sass, allow_bad_path)
        assert not ok_partial and len(viol_partial) == 2, f"expected allowlist fail, got viol={viol_partial}"
    finally:
        os.unlink(allow_ok_path)
        os.unlink(allow_bad_path)

    print(
        "[uniform-audit] self-test PASS: caught divergent UR7 clobber and desc[UR4] hi-reg UR5 clobber; "
        "uniform @UP0 branch, disjoint UR, UISETP/USTG, and allowlisted entries passed"
    )
    return 0


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default_allow = os.path.join(here, "uniform_clobber.allow")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", help="Build directories (*.cu.o/*.cubin) or cubin/object/sass files")
    ap.add_argument("--allow", default=None, help=f"Allowlist file (default: {default_allow} if present)")
    ap.add_argument("--cuobjdump", default="cuobjdump")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--list", action="store_true", help="Print every function family with its flagged UR* registers")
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
        print(f"check_uniform: no objects with device code under {' '.join(a.paths)}", file=sys.stderr)
        return 1

    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        per_file = list(ex.map(functools.partial(scan_file, cuobjdump=a.cuobjdump), sorted(files)))

    funcs: dict[str, list[tuple[int, int, int, str, int]]] = {}
    total_funcs = 0
    for res, n_tot in per_file:
        total_funcs += n_tot
        funcs.update(res)

    if total_funcs == 0:
        print(
            f"check_uniform: no SASS functions decoded in {len(files)} file(s): is {a.cuobjdump} working?",
            file=sys.stderr,
        )
        return 1

    names = sorted(funcs)
    fams = dict(zip(names, (family(d) for d in demangle(names))))
    if a.list:
        seen: dict[str, set[str]] = {}
        for n in names:
            seen.setdefault(fams[n], set()).update(f"UR{f[0]}" for f in funcs[n])
        for fam in sorted(seen):
            print(fam, ",".join(sorted(seen[fam])))
        return 0

    allow_path = a.allow
    if allow_path is None and os.path.isfile(default_allow):
        allow_path = default_allow
    if allow_path is not None and not os.path.isfile(allow_path):
        print(f"check_uniform: allowlist not found: {allow_path}", file=sys.stderr)
        return 1

    ok, violations = audit_sass_text("", allow_path, findings=funcs)
    if not ok:
        for line in violations:
            print(line, file=sys.stderr)
        print(
            f"check_uniform: {len(violations)} suspicious UR* write(s) across divergent branches "
            f"(allowlist={allow_path or 'none'})",
            file=sys.stderr,
        )
        return 1

    print(
        f"check_uniform: OK ({total_funcs} function(s), {len(names)} with allowlisted UR* findings)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

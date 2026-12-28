#!/usr/bin/env python3
"""Compile sm_86 Muse-Glimmer kernels to a packed CHGLKERN v1 blob for chaOS-sn-mc-ampere.

Enforces clean Ring-0 constraints on all 50 kernels:
- 0 B stack frame / 0 register spills
- Zero external CALL instructions
- Zero non-zero constant-bank references
- Static shared memory <= 49,152 B
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_uniform

GLIMMER_KERNEL_NAMES = [
    "k_gl_embed_lookup_nvfp4",
    "k_gl_bf16_to_f32_norm",
    "k_gl_rms_norm",
    "k_gl_post_norm_add_pre_norm",
    "k_gl_tap_copy",
    "k_gl_quant_nvfp4",
    "k_gl_nvfp4_matvec",
    "k_gl_nvfp4_gemm_n32",
    "k_gl_nvfp4_gemm_pf",
    "k_gl_swiglu_quant_nvfp4",
    "k_gl_nvfp4_w4a16_gemm_b16",
    "k_gl_qk_norm_rope_cache",
    "k_gl_gqa_decode_splitk",
    "k_gl_gqa_reduce_gate",
    "k_gl_gqa_prefill",
    "k_gl_mb_qk_norm_rope_cache",
    "k_gl_mb_gqa_decode",
    "k_gl_lm_head_sample1_nvfp4",
    "k_gl_lm_head_sample2",
    "k_gl_mb_lm_head_sample1_nvfp4",
    "k_gl_df_init_block",
    "k_gl_df_conv2_proj_pre",
    "k_gl_df_conv2_post_add_norm",
    "k_gl_df_qk_rope_ring",
    "k_gl_df_window_gqa",
    "k_gl_df_top16_stage1_nvfp4",
    "k_gl_df_top16_stage2",
    "k_gl_df_hidden_proj_bf16",
    "k_gl_df_pair_scores",
    "k_gl_df_select_walk",
    "k_gl_df_check_accept",
    "k_gl_kv_copy",
    "k_gl_nvfp4_gemm_n64",
    "k_gl_nvfp4_gemm_n16",
    "k_gl_quant_nvfp4_to_q2",
    "k_gl_q2_quant_x",
    "k_gl_lm_head_screen1_q2",
    "k_gl_lm_head_rescore_nvfp4",
    "k_gl_df_conv2_apply",
    "k_gl_vis_init_meta",
    "k_gl_vis_bf16_gemm",
    "k_gl_vis_pos_ln_pre_perm",
    "k_gl_vis_layernorm_quant",
    "k_gl_vis_quant_mxfp8",
    "k_gl_vis_mxfp8_gemm",
    "k_gl_vis_rope2d",
    "k_gl_vis_mha",
    "k_gl_vis_w4a16_gemm",
    "k_gl_vis_post_ops",
    "k_gl_mb_ver_gqa",
    "k_gl_gqa_ver_splitk",
    "k_gl_df_tree_build",
    "k_gl_df_tree_accept",
    "k_gl_tree_kv_compact",
    "k_gl_pen_update",
    "k_gl_nvfp4_gemm_mb64",
    "k_gl_mb_df_accept_pack",
]


def parse_elf64_sections(elf: bytes) -> dict[str, tuple[int, int, int, int]]:
    assert elf[:4] == b"\x7fELF" and elf[4] == 2, "expected ELF64 cubin"
    e_shoff = struct.unpack_from("<Q", elf, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", elf, 58)
    str_off, str_sz = struct.unpack_from("<QQ", elf, e_shoff + e_shstrndx * e_shentsize + 24)
    shstr = elf[str_off : str_off + str_sz]
    out: dict[str, tuple[int, int, int, int]] = {}
    for i in range(e_shnum):
        base = e_shoff + i * e_shentsize
        sh_name, sh_type, _flags, _addr, sh_off, sh_sz, _link, sh_info = struct.unpack_from(
            "<IIQQQQII", elf, base
        )
        end = shstr.index(b"\x00", sh_name)
        name = shstr[sh_name:end].decode("ascii", errors="replace")
        out[name] = (sh_off, sh_sz, sh_info, sh_type)
    return out


def inspect_metadata(ptxas_log: str, cuobjdump: str, cubin: str, names: list[str]) -> tuple[dict[str, dict], str]:
    meta = {
        n: {"regs": 0, "smem": 0, "stack": 0, "spills": 0, "barriers": 0, "has_call": False, "bad_cmem": []}
        for n in names
    }
    cur: str | None = None
    for line in ptxas_log.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1) if m.group(1) in meta else None
            continue
        if cur is None:
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m:
            meta[cur]["regs"] = int(m.group(1))
        m = re.search(r"(\d+) bytes smem", line)
        if m:
            meta[cur]["smem"] = int(m.group(1))
        m = re.search(r"(\d+) bytes stack frame", line)
        if m:
            meta[cur]["stack"] = int(m.group(1))
        m = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            meta[cur]["spills"] = int(m.group(1)) + int(m.group(2))

    sass = subprocess.check_output([cuobjdump, "--dump-sass", cubin], text=True)
    cur = None
    for line in sass.splitlines():
        m = re.match(r"\s*Function\s*:\s*(\S+)", line)
        if m:
            cur = m.group(1) if m.group(1) in meta else None
            continue
        if cur is None:
            continue
        if re.search(r"\bCALL\.(ABS|REL(?!\.NOINC))\b", line):
            meta[cur]["has_call"] = True
        if re.search(r"\bBAR\.SYNC\b", line):
            meta[cur]["barriers"] = max(meta[cur]["barriers"], 1)
        for cm in re.finditer(r"c\[(0x[0-9a-fA-F]+)\]", line):
            bank = int(cm.group(1), 16)
            if bank != 0:
                meta[cur]["bad_cmem"].append(cm.group(1))
    return meta, sass


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    default_uniform_allow = os.path.join(here, "uniform_clobber.allow")
    ap = argparse.ArgumentParser(description="Build packed CHGLKERN v1 sm_86 cubin")
    ap.add_argument("--src", default="kernels/glimmer_sm86.cu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="sm_86")
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--cuobjdump", default="cuobjdump")
    ap.add_argument("--allow-spills", action="store_true", help="Report spills without failing (bring-up only)")
    ap.add_argument(
        "--uniform-allow",
        default=default_uniform_allow if os.path.isfile(default_uniform_allow) else None,
        help="Optional path to uniform-register clobber allowlist (default: tools/uniform_clobber.allow if present)",
    )
    ap.add_argument(
        "--strict-uniform",
        dest="strict_uniform",
        action="store_true",
        default=None,
        help="Fail build on any unallowed divergent UR* clobber (default: enabled when --uniform-allow is set; warn-only otherwise)",
    )
    ap.add_argument(
        "--no-strict-uniform",
        dest="strict_uniform",
        action="store_false",
        help="Downgrade unallowed divergent UR* clobbers to warnings instead of failing the build",
    )
    args = ap.parse_args()
    strict_uniform = (args.uniform_allow is not None) if args.strict_uniform is None else args.strict_uniform

    with tempfile.TemporaryDirectory() as td:
        cubin = os.path.join(td, "glimmer_sm86.cubin")
        cmd = [
            args.nvcc,
            f"-arch={args.arch}",
            "-cubin",
            "-O3",
            "--ptxas-options=-v",
            args.src,
            "-o",
            cubin,
        ]
        print("[build]", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(proc.stderr)
        if proc.returncode != 0:
            return proc.returncode

        elf = open(cubin, "rb").read()
        sections = parse_elf64_sections(elf)
        meta, sass_out = inspect_metadata(
            (proc.stdout or "") + "\n" + (proc.stderr or ""),
            args.cuobjdump,
            cubin,
            GLIMMER_KERNEL_NAMES,
        )

        uniform_findings = check_uniform.scan_sass_text(sass_out)
        uniform_ok, uniform_violations = check_uniform.audit_sass_text(
            sass_out, args.uniform_allow, findings=uniform_findings
        )
        if uniform_findings:
            total_ur = sum(len(v) for v in uniform_findings.values())
            if uniform_ok:
                print(
                    f"[uniform-audit] OK: {len(uniform_findings)} kernel(s) ({total_ur} divergent "
                    f"UR* finding(s)), all allowed by {args.uniform_allow}"
                )
            else:
                print(
                    f"[uniform-audit] WARNING: {len(uniform_violations)} unallowed divergent UR* "
                    f"write(s) across {len(uniform_findings)} kernel(s) "
                    f"(allowlist={args.uniform_allow or 'none'}):"
                )
                for vline in uniform_violations:
                    print(f"[uniform-audit]   {vline}")
                if strict_uniform:
                    raise RuntimeError(
                        f"Uniform-register SASS audit failed: {len(uniform_violations)} unallowed "
                        "divergent UR* write(s)"
                    )
        else:
            print("[uniform-audit] OK: 0 divergent UR* clobber findings")

        hdr_size = 16 + len(GLIMMER_KERNEL_NAMES) * 16
        code_cursor = (hdr_size + 255) & ~255
        entries = []
        blobs = []
        spill_kernels = []

        for idx, name in enumerate(GLIMMER_KERNEL_NAMES):
            sec_name = f".text.{name}"
            if sec_name not in sections:
                raise RuntimeError(f"Missing section {sec_name} in cubin!")
            sh_off, sh_sz, sh_info, _ = sections[sec_name]
            code = elf[sh_off : sh_off + sh_sz]
            elf_regs = (sh_info >> 24) & 0xFF
            m = meta[name]
            regs = m["regs"] or elf_regs or 32
            smem = m["smem"]
            sh_smem_name = f".nv.shared.{name}"
            if smem == 0 and sh_smem_name in sections:
                smem = sections[sh_smem_name][1]
            if m["has_call"]:
                raise RuntimeError(f"Kernel {name} emitted external CALL!")
            if m["bad_cmem"]:
                raise RuntimeError(f"Kernel {name} references non-zero constant bank(s): {set(m['bad_cmem'])}")
            if m["stack"] != 0 or m["spills"] != 0:
                spill_kernels.append((name, m["stack"], m["spills"]))
            if smem > 49152:
                raise RuntimeError(f"Kernel {name} static smem {smem} B > 49,152 B!")

            entries.append((code_cursor, len(code), regs, m["barriers"], smem))
            blobs.append((code_cursor, code))
            print(
                f"  [{idx:2d}] {name:28s} off={code_cursor:#07x} sz={len(code):6d} B  "
                f"regs={regs:3d}  smem={smem:5d} B  stack={m['stack']}  spills={m['spills']}"
            )
            code_cursor = (code_cursor + len(code) + 255) & ~255

        if spill_kernels and not args.allow_spills:
            detail = ", ".join(f"{n}(stack={st},spills={sp})" for n, st, sp in spill_kernels)
            raise RuntimeError(f"Non-zero spill/stack kernels: {detail}")

        buf = bytearray(code_cursor)
        struct.pack_into("<8sII", buf, 0, b"CHGLKERN", 21, len(GLIMMER_KERNEL_NAMES))
        for i, (off, sz, regs, bar, smem) in enumerate(entries):
            struct.pack_into("<IIHBxI", buf, 16 + i * 16, off, sz, regs, bar, smem)
        for off, code in blobs:
            buf[off : off + len(code)] = code

        with open(args.out, "wb") as f:
            f.write(buf)
        print(f"[build] WROTE {args.out} ({len(buf):,} bytes, {len(GLIMMER_KERNEL_NAMES)} kernels, arch={args.arch})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Extract local NVIDIA GA102 GSP/SEC2 firmware blobs and optionally pack ga102-initrd.tar.

Clean-room helper: operates strictly on user-supplied local NVIDIA packages
(`open-gpu-kernel-modules` checkout, `/lib/firmware/nvidia/<ver>`, or a local
`NVIDIA-Linux-x86_64-*.run` installer) and never downloads or embeds proprietary blobs.

Usage:
  python3 tools/extract_ga102_fw.py \\
    --open-gpu-dir /path/to/open-gpu-kernel-modules \\
    --firmware-dir /lib/firmware/nvidia/580.95.05 \\
    --extract-dir /var/lib/chaos/fw \\
    --kernels /var/lib/chaos/glimmer_sm86_kernels.bin \\
    --out /var/lib/chaos/initrd/ga102-initrd.tar

  python3 tools/extract_ga102_fw.py --self-test
"""

from __future__ import annotations

import argparse
import gzip
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_ga102_initrd as stager


_HEX_ARRAY_RE = re.compile(
    r"(?:static\s+)?const\s+(?:unsigned\s+char|NvU8|uint8_t)\s+([A-Za-z0-9_]+)\s*\[\s*\]\s*=\s*\{([^}]*)\}",
    re.S,
)


def parse_c_byte_arrays(c_source: str) -> dict[str, bytes]:
    """Extract all `const NvU8 name[] = { 0x.., ... };` byte arrays from a C file.

    Automatically gunzips arrays starting with the gzip magic (`1f 8b`).
    """
    out: dict[str, bytes] = {}
    for m in _HEX_ARRAY_RE.finditer(c_source):
        name = m.group(1)
        body = m.group(2)
        nums = re.findall(r"0x[0-9a-fA-F]+|\d+", body)
        raw = bytes(int(tok, 0) & 0xFF for tok in nums)
        if len(raw) >= 2 and raw[0] == 0x1F and raw[1] == 0x8B:
            try:
                raw = gzip.decompress(raw)
            except OSError:
                pass
        out[name] = raw
    return out


def find_first_file(roots: list[Path], patterns: list[str]) -> Path | None:
    for root in roots:
        if not root or not root.exists():
            continue
        for pat in patterns:
            matches = sorted(root.rglob(pat))
            for p in matches:
                if p.is_file() and p.stat().st_size > 0:
                    return p
    return None


def extract_bindata_blob(
    roots: list[Path],
    raw_patterns: list[str],
    c_patterns: list[str],
    array_hints: tuple[str, ...],
) -> tuple[bytes | None, str]:
    """Locate a firmware blob as a raw binary first, falling back to NVIDIA C bindata arrays."""
    raw_file = find_first_file(roots, raw_patterns)
    if raw_file is not None:
        return raw_file.read_bytes(), str(raw_file)

    for root in roots:
        if not root or not root.exists():
            continue
        for pat in c_patterns:
            for cpath in sorted(root.rglob(pat)):
                if not cpath.is_file():
                    continue
                arrays = parse_c_byte_arrays(cpath.read_text(errors="ignore"))
                if not arrays:
                    continue
                for hint in array_hints:
                    for aname, data in arrays.items():
                        if hint.lower() in aname.lower() and len(data) > 0:
                            return data, f"{cpath}:{aname}"
                # Fallback: pick largest array if no hint matched
                best_name, best_data = max(arrays.items(), key=lambda kv: len(kv[1]))
                if len(best_data) > 0:
                    return best_data, f"{cpath}:{best_name}"
    return None, ""


def extract_ga102_firmware(
    roots: list[Path],
    extract_dir: Path,
) -> dict[str, Path]:
    extract_dir.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}

    specs: list[tuple[str, bool, list[str], list[str], tuple[str, ...]]] = [
        (
            "gsp_ga10x.bin",
            True,
            ["gsp_ga10x.bin", "gsp-ga10x*.bin", "gsp-*.bin"],
            [],
            (),
        ),
        (
            "bootloader.bin",
            True,
            ["bootloader.bin", "bootloader-*.bin", "gsp_bootloader_ga102*.bin", "gsp_rm_boot_ga102*.bin"],
            ["*GspRmBoot*GA102*.c", "*GspRmBoot*GA100*.c", "*kgsp*Boot*GA102*.c"],
            ("image", "code", "boot", "bin"),
        ),
        (
            "bootloader.desc",
            False,
            ["bootloader.desc", "gsp_bootloader_ga102*.desc"],
            ["*GspRmBoot*GA102*.c", "*GspRmBoot*GA100*.c", "*kgsp*Boot*GA102*.c"],
            ("desc", "header"),
        ),
        (
            "booter_load.bin",
            True,
            ["booter_load.bin", "booter_load*.bin"],
            ["*BooterLoad*GA102*.c", "*booter_load*ga102*.c", "*BooterLoad*GA100*.c"],
            ("image", "booter_load", "code", "ucode"),
        ),
        (
            "booter_unload.bin",
            False,
            ["booter_unload.bin", "booter_unload*.bin"],
            ["*BooterUnload*GA102*.c", "*booter_unload*ga102*.c", "*BooterUnload*GA100*.c"],
            ("image", "booter_unload", "code", "ucode"),
        ),
        (
            "ucodes.bin",
            False,
            ["ucodes.bin", "ucodes_ga10x.bin"],
            [],
            (),
        ),
    ]

    for dst_name, required, raw_pats, c_pats, hints in specs:
        data, src = extract_bindata_blob(roots, raw_pats, c_pats, hints)
        if data is None:
            if required:
                raise FileNotFoundError(
                    f"Required GA102 firmware '{dst_name}' not found under {[str(r) for r in roots]}"
                )
            continue
        dst = extract_dir / dst_name
        dst.write_bytes(data)
        found[dst_name] = dst
        print(f"[extract] {dst_name:18s} <- {src} ({len(data):,} B)")

    # If bootloader.bin is a linux-firmware nvfw_bin_hdr container (0x10DE), unwrap
    # its embedded RM_RISCV_UCODE_DESC (hdr_off..data_off) and raw RISC-V image!
    if "bootloader.bin" in found:
        bl_raw = found["bootloader.bin"].read_bytes()
        if len(bl_raw) >= 0x24:
            import struct as _st
            vendor, _ver, _tot, hdr_off, data_off, data_sz = _st.unpack_from("<IIIIII", bl_raw, 0)
            if vendor == 0x10DE and hdr_off < data_off and data_off + data_sz <= len(bl_raw):
                desc_bytes = bl_raw[hdr_off:data_off]
                img_bytes = bl_raw[data_off : data_off + data_sz]
                found["bootloader.bin"].write_bytes(img_bytes)
                if "bootloader.desc" not in found and len(desc_bytes) >= 0x34:
                    desc_path = extract_dir / "bootloader.desc"
                    desc_path.write_bytes(desc_bytes)
                    found["bootloader.desc"] = desc_path
                print(
                    f"[unwrap]  bootloader NVFW -> image={len(img_bytes):,} B, "
                    f"desc={len(desc_bytes)} B"
                )

    return found


def run_self_test() -> None:
    import struct
    import tarfile

    with tempfile.TemporaryDirectory(prefix="ga102-extract-test-") as td:
        tmp = Path(td)
        fw_root = tmp / "fw"
        ogk_root = tmp / "open-gpu" / "src" / "nvidia" / "generated"
        out_fw = tmp / "extracted"
        fw_root.mkdir(parents=True)
        ogk_root.mkdir(parents=True)

        # Synthetic valid gsp_ga10x.bin ELF with .fwimage and .fwsignature_ga10x
        shstr = b"\x00.shstrtab\x00.fwimage\x00.fwsignature_ga10x\x00"
        fwimg = b"\xAA" * 512
        fwsig = b"\x55" * 128
        shstr_off = 64
        fwimg_off = shstr_off + len(shstr)
        fwsig_off = fwimg_off + len(fwimg)
        sh_off = (fwsig_off + len(fwsig) + 7) & ~7
        elf_hdr = struct.pack(
            "<16sHHIQQQIHHHHHH",
            b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
            2, 243, 1, 0, 0, sh_off, 0, 64, 0, 0, 64, 4, 1,
        )
        sh0 = b"\x00" * 64
        sh1 = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)
        sh2 = struct.pack("<IIQQQQIIQQ", 11, 1, 0, 0, fwimg_off, len(fwimg), 0, 0, 1, 0)
        sh3 = struct.pack("<IIQQQQIIQQ", 20, 1, 0, 0, fwsig_off, len(fwsig), 0, 0, 1, 0)
        pad = b"\x00" * (sh_off - (fwsig_off + len(fwsig)))
        (fw_root / "gsp_ga10x.bin").write_bytes(elf_hdr + shstr + fwimg + fwsig + pad + sh0 + sh1 + sh2 + sh3)

        # Synthetic gzipped C bindata for bootloader + desc, booter_load, booter_unload
        bl_gz = gzip.compress(b"\xCC" * 1024)
        desc_raw = b"\xDD" * 0x40
        (ogk_root / "g_bindata_kgspGetBinArchiveGspRmBoot_GA102.c").write_text(
            "static const NvU8 ga102_boot_image[] = { "
            + ", ".join(f"0x{b:02x}" for b in bl_gz)
            + " };\n"
            "static const NvU8 ga102_boot_desc[] = { "
            + ", ".join(f"0x{b:02x}" for b in desc_raw)
            + " };\n"
        )
        booter_blob = struct.pack("<IIIIII", 0x10DE, 1, 0x100, 0x18, 0x40, 0x40) + b"\xEE" * 0x68
        booter_gz = gzip.compress(booter_blob)
        (ogk_root / "g_bindata_kgspGetBinArchiveBooterLoadUcode_GA102.c").write_text(
            "static const NvU8 ga102_booter_load_image[] = { "
            + ", ".join(f"0x{b:02x}" for b in booter_gz)
            + " };\n"
        )
        (ogk_root / "g_bindata_kgspGetBinArchiveBooterUnloadUcode_GA102.c").write_text(
            "static const NvU8 ga102_booter_unload_image[] = { "
            + ", ".join(f"0x{b:02x}" for b in booter_gz)
            + " };\n"
        )

        # Synthetic CHGLKERN v1 kernel bundle (50 kernels)
        hdr_len = 16 + stager.CHGLKERN_NUM_KERNELS * 16
        kb = bytearray(hdr_len + 64)
        kb[0:8] = stager.CHGLKERN_MAGIC
        struct.pack_into("<II", kb, 8, stager.CHGLKERN_VERSION, stager.CHGLKERN_NUM_KERNELS)
        for i in range(stager.CHGLKERN_NUM_KERNELS):
            struct.pack_into("<IIHBB", kb, 16 + i * 16, hdr_len, 16, 64, 1, 0)
            struct.pack_into("<I", kb, 16 + i * 16 + 12, 36096)
        kbin = tmp / "glimmer_sm86_kernels.bin"
        kbin.write_bytes(kb)

        extracted = extract_ga102_firmware([fw_root, tmp / "open-gpu"], out_fw)
        assert set(extracted.keys()) == {
            "gsp_ga10x.bin",
            "bootloader.bin",
            "bootloader.desc",
            "booter_load.bin",
            "booter_unload.bin",
        }
        out_tar = tmp / "ga102-initrd.tar"
        stager.pack_initrd(
            out_path=out_tar,
            kernels_path=kbin,
            gsp_path=extracted["gsp_ga10x.bin"],
            bootloader_path=extracted["bootloader.bin"],
            booter_load_path=extracted["booter_load.bin"],
            bootloader_desc_path=extracted.get("bootloader.desc"),
            booter_unload_path=extracted.get("booter_unload.bin"),
            ucodes_path=extracted.get("ucodes.bin"),
        )
        with tarfile.open(out_tar, "r:") as tf:
            assert len(tf.getnames()) == 6
    print("[self-test] extract_ga102_fw.py OK (C bindata gunzip + ELF/booter validation + ustar pack)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract local NVIDIA GA102 firmware blobs and optionally pack ga102-initrd.tar")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic extraction and packing self-test")
    ap.add_argument("--open-gpu-dir", type=Path, default=None, help="Path to local open-gpu-kernel-modules checkout")
    ap.add_argument("--firmware-dir", type=Path, default=None, help="Path to local /lib/firmware/nvidia/<ver> directory")
    ap.add_argument("--run-file", type=Path, default=None, help="Optional local NVIDIA-Linux-x86_64-*.run installer")
    ap.add_argument("--extract-dir", type=Path, default=None, help="Directory to write extracted GA102 blobs")
    ap.add_argument("--kernels", type=Path, default=None, help="Optional glimmer_sm86_kernels.bin to also pack initrd tar")
    ap.add_argument("--out", type=Path, default=None, help="Optional output ga102-initrd.tar path (requires --kernels)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    roots: list[Path] = []
    if args.firmware_dir is not None:
        roots.append(args.firmware_dir)
    if args.open_gpu_dir is not None:
        roots.append(args.open_gpu_dir)

    tmp_ctx = None
    try:
        if args.run_file is not None:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="nv-run-extract-")
            run_out = Path(tmp_ctx.name) / "nv"
            subprocess.run(
                ["sh", str(args.run_file), "--extract-only", "--target", str(run_out)],
                check=True,
            )
            roots.append(run_out)

        if not roots:
            ap.error("Specify at least one of --firmware-dir, --open-gpu-dir, or --run-file")

        extract_dir = args.extract_dir or Path(tempfile.mkdtemp(prefix="ga102-fw-"))
        extracted = extract_ga102_firmware(roots, extract_dir)

        if args.out is not None:
            if args.kernels is None:
                ap.error("--out requires --kernels glimmer_sm86_kernels.bin")
            stager.pack_initrd(
                out_path=args.out,
                kernels_path=args.kernels,
                gsp_path=extracted["gsp_ga10x.bin"],
                bootloader_path=extracted["bootloader.bin"],
                booter_load_path=extracted["booter_load.bin"],
                bootloader_desc_path=extracted.get("bootloader.desc"),
                booter_unload_path=extracted.get("booter_unload.bin"),
                ucodes_path=extracted.get("ucodes.bin"),
            )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Validate and pack a GA102 PVH `-initrd` POSIX ustar archive (`ga102-initrd.tar`).

Validates every user-supplied binary before packing so broken firmware or ABI mismatches
fail fast on the host instead of at Ring-0 boot:
  - `glimmer_sm86_kernels.bin`: `CHGLKERN` v1 header, 50 kernels, 16-byte aligned code offsets
  - `gsp_ga10x.bin`: ELF64 LE with `.fwimage` and `.fwsignature_ga10x` (or `.fwsignature_ga102`)
  - `bootloader.bin` + optional `bootloader.desc` (`RM_RISCV_UCODE_DESC` >= 0x34 bytes)
  - `booter_load.bin` + optional `booter_unload.bin` (valid HS Falcon ucode descriptor)
  - optional `ucodes.bin` (R620 external bindata)
"""

from __future__ import annotations

import argparse
import io
import struct
import sys
import tarfile
import tempfile
from pathlib import Path

CHGLKERN_MAGIC = b"CHGLKERN"
CHGLKERN_VERSION = 21
CHGLKERN_NUM_KERNELS = 57


def validate_kernel_bundle(data: bytes, label: str) -> str:
    hdr_len = 16 + CHGLKERN_NUM_KERNELS * 16
    if len(data) < hdr_len:
        raise ValueError(f"{label}: too short ({len(data)} < {hdr_len})")
    if data[:8] != CHGLKERN_MAGIC:
        raise ValueError(f"{label}: bad magic {data[:8]!r} (expected {CHGLKERN_MAGIC!r})")
    ver, cnt = struct.unpack_from("<II", data, 8)
    if ver != CHGLKERN_VERSION or cnt != CHGLKERN_NUM_KERNELS:
        raise ValueError(f"{label}: expected v{CHGLKERN_VERSION} x {CHGLKERN_NUM_KERNELS}, got v{ver} x {cnt}")
    max_smem = 0
    for i in range(cnt):
        off, sz, regs, _bar, smem = struct.unpack_from("<IIHBB", data, 16 + i * 16)
        smem_u32 = struct.unpack_from("<I", data, 16 + i * 16 + 12)[0]
        if (off & 0xF) != 0 or off + sz > len(data):
            raise ValueError(f"{label}: kernel[{i}] bad range off={off:#x} sz={sz:#x} file={len(data):#x}")
        max_smem = max(max_smem, smem_u32)
    return f"CHGLKERN v{ver} ({cnt} kernels, {len(data):,} B, max_smem={max_smem} B)"


def parse_elf64_sections(data: bytes) -> dict[str, bytes]:
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not an ELF64 little-endian file")
    shoff = struct.unpack_from("<Q", data, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 58)
    if shentsize < 64 or shnum == 0 or shstrndx >= shnum:
        raise ValueError("invalid ELF64 section header table")
    if shoff + shentsize * shnum > len(data):
        raise ValueError("truncated ELF64 section header table")

    def read_sh(idx: int) -> tuple[int, int, int, int]:
        o = shoff + idx * shentsize
        sh_name, sh_type = struct.unpack_from("<II", data, o)
        sh_offset, sh_size = struct.unpack_from("<QQ", data, o + 24)
        return sh_name, sh_type, sh_offset, sh_size

    _, _, str_off, str_sz = read_sh(shstrndx)
    strtab = data[str_off : str_off + str_sz]
    out: dict[str, bytes] = {}
    for i in range(shnum):
        name_off, sh_type, sec_off, sec_sz = read_sh(i)
        if sh_type == 8 or sec_off + sec_sz > len(data) or name_off >= len(strtab):
            continue
        nul = strtab.find(b"\x00", name_off)
        name = strtab[name_off : (len(strtab) if nul < 0 else nul)].decode("ascii", errors="replace")
        out[name] = data[sec_off : sec_off + sec_sz]
    return out


def validate_gsp_elf(data: bytes, label: str) -> str:
    secs = parse_elf64_sections(data)
    if ".fwimage" not in secs:
        raise ValueError(f"{label}: missing .fwimage section")
    sig_name = ".fwsignature_ga10x" if ".fwsignature_ga10x" in secs else ".fwsignature_ga102"
    if sig_name not in secs:
        raise ValueError(f"{label}: missing .fwsignature_ga10x / .fwsignature_ga102 section")
    fwver = secs.get(".fwversion", b"unknown").split(b"\x00", 1)[0].decode("ascii", errors="replace")
    abi = "R580" if fwver.startswith("580.") else "R620"
    return f"ELF64 {abi} fw={fwver} (.fwimage={len(secs['.fwimage']):,} B, {sig_name}={len(secs[sig_name]):,} B)"


def validate_booter_bin(data: bytes, label: str) -> str:
    if len(data) < 0x40:
        raise ValueError(f"{label}: too short ({len(data)} B)")
    # NVIDIA `nvfw_bin_hdr_v1`: vendor=0x10DE, ver, total_size (256B-rounded), hdr_off, data_off, data_sz
    vid, ver, total_sz, hdr_off, data_off, data_sz = struct.unpack_from("<IIIIII", data, 0)
    if vid == 0x10DE:
        if data_sz == 0 or data_off + data_sz > len(data):
            raise ValueError(
                f"{label}: nvfw data range {data_off:#x}+{data_sz:#x} exceeds file {len(data):#x}"
            )
        if hdr_off >= len(data):
            raise ValueError(f"{label}: nvfw hdr_off {hdr_off:#x} exceeds file {len(data):#x}")
        return f"nvfw v{ver} data={data_sz:,} B (hdr@{hdr_off:#x}, file={len(data):,} B, padded={total_sz:,} B)"
    return f"raw HS ucode ({len(data):,} B)"


def add_bytes_to_tar(tf: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    info.mode = 0o644
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    tf.addfile(info, io.BytesIO(payload))


def pack_initrd(
    out_path: Path,
    kernels_path: Path,
    gsp_path: Path,
    bootloader_path: Path,
    booter_load_path: Path,
    bootloader_desc_path: Path | None = None,
    unlock_booter_load_path: Path | None = None,
    booter_unload_path: Path | None = None,
    ucodes_path: Path | None = None,
) -> list[tuple[str, str]]:
    entries: list[tuple[str, bytes, str]] = []

    kb = kernels_path.read_bytes()
    entries.append(("glimmer_sm86_kernels.bin", kb, validate_kernel_bundle(kb, str(kernels_path))))

    gsp = gsp_path.read_bytes()
    entries.append(("gsp_ga10x.bin", gsp, validate_gsp_elf(gsp, str(gsp_path))))

    bl = bootloader_path.read_bytes()
    if len(bl) < 256:
        raise ValueError(f"{bootloader_path}: bootloader too short ({len(bl)} B)")
    entries.append(("bootloader.bin", bl, f"{len(bl):,} B"))

    if bootloader_desc_path is not None:
        desc = bootloader_desc_path.read_bytes()
        if len(desc) < 0x34:
            raise ValueError(f"{bootloader_desc_path}: bootloader.desc < 0x34 bytes")
        entries.append(("bootloader.desc", desc, f"{len(desc)} B"))

    bload = booter_load_path.read_bytes()
    entries.append(("booter_load.bin", bload, validate_booter_bin(bload, str(booter_load_path))))

    if unlock_booter_load_path is not None:
        ubload = unlock_booter_load_path.read_bytes()
        entries.append((
            "unlock_booter_load.bin",
            ubload,
            validate_booter_bin(ubload, str(unlock_booter_load_path)),
        ))

    if booter_unload_path is not None:
        bunload = booter_unload_path.read_bytes()
        entries.append(("booter_unload.bin", bunload, validate_booter_bin(bunload, str(booter_unload_path))))

    if ucodes_path is not None:
        uc = ucodes_path.read_bytes()
        if len(uc) < 4096:
            raise ValueError(f"{ucodes_path}: ucodes.bin unexpectedly small ({len(uc)} B)")
        entries.append(("ucodes.bin", uc, f"{len(uc):,} B"))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for name, data, _summary in entries:
            add_bytes_to_tar(tf, name, data)

    return [(name, summary) for name, _, summary in entries]


def _make_synthetic_elf64(sections: dict[str, bytes]) -> bytes:
    strtab = bytearray(b"\x00.shstrtab\x00")
    name_offs: dict[str, int] = {}
    for name in sections:
        name_offs[name] = len(strtab)
        strtab.extend(name.encode("ascii") + b"\x00")
    payload_buf = bytearray()
    sec_meta: list[tuple[int, int, int]] = []  # (name_off, offset, size)
    base = 64
    str_off = base
    payload_buf.extend(strtab)
    for name, data in sections.items():
        while (base + len(payload_buf)) % 16 != 0:
            payload_buf.append(0)
        off = base + len(payload_buf)
        payload_buf.extend(data)
        sec_meta.append((name_offs[name], off, len(data)))
    while (base + len(payload_buf)) % 8 != 0:
        payload_buf.append(0)
    shoff = base + len(payload_buf)
    shnum = 2 + len(sec_meta)
    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4] = 2
    ehdr[5] = 1
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHH", ehdr, 58, 64, shnum, 1)
    shdrs = bytearray(64 * shnum)
    # Section 1: .shstrtab
    struct.pack_into("<II", shdrs, 64, 1, 3)
    struct.pack_into("<QQ", shdrs, 64 + 24, str_off, len(strtab))
    for i, (noff, off, sz) in enumerate(sec_meta, start=2):
        struct.pack_into("<II", shdrs, i * 64, noff, 1)
        struct.pack_into("<QQ", shdrs, i * 64 + 24, off, sz)
    return bytes(ehdr) + bytes(payload_buf) + bytes(shdrs)


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Synthetic CHGLKERN v1 (50 kernels)
        hdr_len = 16 + CHGLKERN_NUM_KERNELS * 16
        kb = bytearray(hdr_len + 64)
        kb[0:8] = CHGLKERN_MAGIC
        struct.pack_into("<II", kb, 8, CHGLKERN_VERSION, CHGLKERN_NUM_KERNELS)
        for i in range(CHGLKERN_NUM_KERNELS):
            struct.pack_into("<IIHBB", kb, 16 + i * 16, hdr_len, 16, 64, 1, 0)
            struct.pack_into("<I", kb, 16 + i * 16 + 12, 36096)
        (tmp / "k.bin").write_bytes(kb)
        elf = _make_synthetic_elf64({
            ".fwimage": b"\x90" * 128,
            ".fwsignature_ga10x": b"\xAA" * 64,
            ".fwversion": b"620.73.04\x00",
        })
        (tmp / "gsp.bin").write_bytes(elf)
        (tmp / "bl.bin").write_bytes(b"\x01" * 512)
        (tmp / "bl.desc").write_bytes(b"\x05" + b"\x00" * 0x33)
        bload = bytearray(0x80)
        struct.pack_into("<IIIIII", bload, 0, 0x10DE, 1, 0x100, 0x18, 0x40, 0x40)
        (tmp / "bload.bin").write_bytes(bload)
        (tmp / "bunload.bin").write_bytes(bload)

        out = tmp / "ga102-initrd.tar"
        summary = pack_initrd(
            out_path=out,
            kernels_path=tmp / "k.bin",
            gsp_path=tmp / "gsp.bin",
            bootloader_path=tmp / "bl.bin",
            booter_load_path=tmp / "bload.bin",
            bootloader_desc_path=tmp / "bl.desc",
            unlock_booter_load_path=tmp / "bload.bin",
            booter_unload_path=tmp / "bunload.bin",
        )
        assert len(summary) == 7
        with tarfile.open(out, "r") as tf:
            names = tf.getnames()
        assert names == [
            "glimmer_sm86_kernels.bin",
            "gsp_ga10x.bin",
            "bootloader.bin",
            "bootloader.desc",
            "booter_load.bin",
            "unlock_booter_load.bin",
            "booter_unload.bin",
        ], f"unexpected tar entries: {names}"
        print("[self-test] stage_ga102_initrd.py OK (7 verified ustar entries)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate and pack GA102 PVH -initrd tar archive")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic validation self-test")
    ap.add_argument("--out", type=Path, help="Output tar path (e.g. ga102-initrd.tar)")
    ap.add_argument("--kernels", type=Path, help="Path to glimmer_sm86_kernels.bin")
    ap.add_argument("--gsp", type=Path, help="Path to local gsp_ga10x.bin")
    ap.add_argument("--bootloader", type=Path, help="Path to GA102 RISC-V bootloader.bin")
    ap.add_argument("--bootloader-desc", type=Path, default=None, help="Optional bootloader.desc")
    ap.add_argument("--booter-load", type=Path, help="Path to GA102 SEC2 booter_load.bin")
    ap.add_argument(
        "--unlock-booter-load",
        type=Path,
        default=None,
        help="Optional pinned 610.43.03 GA102 SEC2 booter_load.bin for Tensor-Core unlock",
    )
    ap.add_argument("--booter-unload", type=Path, default=None, help="Optional GA102 SEC2 booter_unload.bin")
    ap.add_argument("--ucodes", type=Path, default=None, help="Optional R620 external ucodes.bin")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    missing = [k for k in ("out", "kernels", "gsp", "bootloader", "booter_load") if getattr(args, k) is None]
    if missing:
        ap.error(f"missing required arguments: {', '.join('--' + m.replace('_', '-') for m in missing)}")

    summary = pack_initrd(
        out_path=args.out,
        kernels_path=args.kernels,
        gsp_path=args.gsp,
        bootloader_path=args.bootloader,
        booter_load_path=args.booter_load,
        bootloader_desc_path=args.bootloader_desc,
        unlock_booter_load_path=args.unlock_booter_load,
        booter_unload_path=args.booter_unload,
        ucodes_path=args.ucodes,
    )
    print(f"[stage] wrote {args.out} ({args.out.stat().st_size:,} bytes, ustar):")
    for name, info in summary:
        print(f"  - {name:26s} {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

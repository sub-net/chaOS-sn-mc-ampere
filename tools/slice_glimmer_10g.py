#!/usr/bin/env python3
"""Slice a 52-layer CHGL4NV4 v1 model file to N layers (default 16, ~5.5 GiB) for 10 GiB RTX 3080 bring-up.

Reads a full `muse-glimmer-1.5-30b-nvfp4-df2.chaosbin` (`~16.34 GiB` Region A), copies global
`embed_tokens`, `final_norm`, `lm_head`, and layers `0..N-1` densely into a new 4096-byte-aligned
`CHGL4NV4` v1 file, clears `FLAG_HAS_DFLASH2` and `FLAG_HAS_VISION`, and updates all Region A
offsets and `num_layers` in the binary header.

Usage:
  python3 tools/slice_glimmer_10g.py \\
    --in /path/to/muse-glimmer-1.5-30b-nvfp4-df2.chaosbin \\
    --out /var/lib/chaos/models/muse-glimmer-16l-3080.chaosbin \\
    --layers 16

  python3 tools/slice_glimmer_10g.py --self-test
"""

from __future__ import annotations

import argparse
import os
import struct
import tempfile
from pathlib import Path

MODEL_MAGIC = b"CHGL4NV4"
MODEL_VERSION = 1
FLAG_HAS_DFLASH2 = 1 << 0
FLAG_HAS_VISION = 1 << 1

NUM_LAYERS_MAX = 52
DF_OFFSET = 224
DF_SIZE = 824
LAYERS_OFFSET = DF_OFFSET + DF_SIZE  # 1048
LAYER_STRIDE = 120
HEADER_SIZE = LAYERS_OFFSET + NUM_LAYERS_MAX * LAYER_STRIDE  # 7288

PREFIX_FMT = "<8s14I8f16Q"
LAYER_FMT = "<2I4f12Q"

assert struct.calcsize(PREFIX_FMT) == DF_OFFSET
assert struct.calcsize(LAYER_FMT) == LAYER_STRIDE

ALIGN = 4096
COPY_CHUNK = 4 * 1024 * 1024


def align_up(v: int, a: int = ALIGN) -> int:
    return (v + a - 1) & ~(a - 1)


def copy_range(src_f, src_off: int, dst_f, dst_off: int, nbytes: int) -> None:
    src_f.seek(src_off)
    dst_f.seek(dst_off)
    rem = nbytes
    while rem > 0:
        chunk = src_f.read(min(rem, COPY_CHUNK))
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {nbytes} B from offset {src_off}")
        dst_f.write(chunk)
        rem -= len(chunk)


def compute_tensor_sizes(hidden: int, inter: int, vocab: int, n_q: int, n_kv: int, hd: int) -> tuple[dict[str, int], dict[str, int]]:
    q_dim = n_q * hd
    kv_dim = n_kv * hd
    qkvg_dim = q_dim + 2 * kv_dim + q_dim
    gate_up_dim = 2 * inter
    global_sizes = {
        "embed_data": vocab * (hidden // 2),
        "embed_scale": vocab * (hidden // 16),
        "final_norm": hidden * 4,
        "lm_head_data": vocab * (hidden // 2),
        "lm_head_scale": vocab * (hidden // 16),
    }
    layer_sizes = {
        "in_norm": hidden * 4,
        "post_attn_norm": hidden * 4,
        "pre_ffn_norm": hidden * 4,
        "post_ffn_norm": hidden * 4,
        "w_qkvg_data": qkvg_dim * (hidden // 2),
        "w_qkvg_scale": qkvg_dim * (hidden // 16),
        "w_o_data": hidden * (q_dim // 2),
        "w_o_scale": hidden * (q_dim // 16),
        "w_gu_data": gate_up_dim * (hidden // 2),
        "w_gu_scale": gate_up_dim * (hidden // 16),
        "w_down_data": hidden * (inter // 2),
        "w_down_scale": hidden * (inter // 16),
    }
    return global_sizes, layer_sizes


def slice_chgl4nv4(src_path: Path, dst_path: Path, keep_layers: int) -> dict[str, int]:
    if not (1 <= keep_layers <= NUM_LAYERS_MAX):
        raise ValueError(f"--layers must be in 1..{NUM_LAYERS_MAX}, got {keep_layers}")

    with src_path.open("rb") as sf:
        hdr_bytes = bytearray(sf.read(HEADER_SIZE))
        if len(hdr_bytes) < HEADER_SIZE:
            raise ValueError(f"{src_path}: file shorter than CHGL4NV4 header ({HEADER_SIZE} B)")

        prefix = list(struct.unpack_from(PREFIX_FMT, hdr_bytes, 0))
        magic, ver, flags = prefix[0], prefix[1], prefix[2]
        hidden, inter, vocab, num_layers, n_q, n_kv, hd = prefix[3:10]
        if magic != MODEL_MAGIC or ver != MODEL_VERSION:
            raise ValueError(f"{src_path}: invalid CHGL4NV4 v1 header (magic={magic!r}, ver={ver})")
        if keep_layers > num_layers:
            raise ValueError(f"Requested {keep_layers} layers, but source only has {num_layers}")

        vram_file_off = prefix[23]
        embed_file_off = prefix[25]
        embed_total_bytes = prefix[26]
        global_offs = prefix[27:32]  # embed_data, embed_scale, final_norm, lm_head_data, lm_head_scale

        global_sizes, layer_sizes = compute_tensor_sizes(hidden, inter, vocab, n_q, n_kv, hd)
        global_keys = ["embed_data", "embed_scale", "final_norm", "lm_head_data", "lm_head_scale"]
        layer_keys = [
            "in_norm", "post_attn_norm", "pre_ffn_norm", "post_ffn_norm",
            "w_qkvg_data", "w_qkvg_scale", "w_o_data", "w_o_scale",
            "w_gu_data", "w_gu_scale", "w_down_data", "w_down_scale",
        ]

        new_vram_file_off = align_up(HEADER_SIZE)
        cursor = 0
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with dst_path.open("wb") as df:
            df.write(b"\x00" * new_vram_file_off)

            # 1. Copy global Region A tensors
            new_global_offs: list[int] = []
            for key, old_off in zip(global_keys, global_offs):
                sz = global_sizes[key]
                dst_rel = align_up(cursor)
                copy_range(sf, vram_file_off + old_off, df, new_vram_file_off + dst_rel, sz)
                new_global_offs.append(dst_rel)
                cursor = dst_rel + sz

            # 2. Copy first `keep_layers` layers densely and zero remaining layer slots
            for li in range(NUM_LAYERS_MAX):
                l_pos = LAYERS_OFFSET + li * LAYER_STRIDE
                if li < keep_layers:
                    lf = list(struct.unpack_from(LAYER_FMT, hdr_bytes, l_pos))
                    old_offs = lf[6:18]
                    new_offs: list[int] = []
                    for key, old_off in zip(layer_keys, old_offs):
                        sz = layer_sizes[key]
                        dst_rel = align_up(cursor)
                        copy_range(sf, vram_file_off + old_off, df, new_vram_file_off + dst_rel, sz)
                        new_offs.append(dst_rel)
                        cursor = dst_rel + sz
                    lf[6:18] = new_offs
                    struct.pack_into(LAYER_FMT, hdr_bytes, l_pos, *lf)
                else:
                    hdr_bytes[l_pos : l_pos + LAYER_STRIDE] = b"\x00" * LAYER_STRIDE

            new_vram_total = align_up(cursor)

            # 3. Preserve optional host Region B BF16 embed table if present
            new_embed_file_off = 0
            if embed_file_off != 0 and embed_total_bytes != 0:
                new_embed_file_off = new_vram_file_off + new_vram_total
                copy_range(sf, embed_file_off, df, new_embed_file_off, embed_total_bytes)

            # 4. Patch header: clear DFlash-2 and Vision flags/section, update num_layers & offsets
            prefix[2] = flags & ~(FLAG_HAS_DFLASH2 | FLAG_HAS_VISION)
            prefix[6] = keep_layers
            prefix[23] = new_vram_file_off
            prefix[24] = new_vram_total
            prefix[25] = new_embed_file_off
            prefix[26] = embed_total_bytes if new_embed_file_off != 0 else 0
            prefix[27:32] = new_global_offs
            struct.pack_into(PREFIX_FMT, hdr_bytes, 0, *prefix)
            hdr_bytes[DF_OFFSET : DF_OFFSET + DF_SIZE] = b"\x00" * DF_SIZE

            df.seek(0)
            df.write(hdr_bytes)
            df.truncate(new_vram_file_off + new_vram_total + (embed_total_bytes if new_embed_file_off else 0))

    return {
        "layers": keep_layers,
        "vram_bytes": new_vram_total,
        "file_bytes": dst_path.stat().st_size,
    }


def run_self_test() -> None:
    """Synthetic tiny-dimension CHGL4NV4 v1 round-trip slice test (52 -> 16 layers)."""
    hidden, inter, vocab, n_q, n_kv, hd = 64, 128, 32, 2, 1, 16
    global_sizes, layer_sizes = compute_tensor_sizes(hidden, inter, vocab, n_q, n_kv, hd)
    global_keys = ["embed_data", "embed_scale", "final_norm", "lm_head_data", "lm_head_scale"]
    layer_keys = [
        "in_norm", "post_attn_norm", "pre_ffn_norm", "post_ffn_norm",
        "w_qkvg_data", "w_qkvg_scale", "w_o_data", "w_o_scale",
        "w_gu_data", "w_gu_scale", "w_down_data", "w_down_scale",
    ]
    with tempfile.TemporaryDirectory(prefix="chgl-slice-test-") as td:
        tmp = Path(td)
        src = tmp / "full.chaosbin"
        dst = tmp / "slice16.chaosbin"

        hdr = bytearray(HEADER_SIZE)
        vram_off = align_up(HEADER_SIZE)
        cur = 0
        payload = bytearray()

        def append_blob(tag: int, sz: int) -> int:
            nonlocal cur
            off = align_up(cur)
            if off > cur:
                payload.extend(b"\x00" * (off - cur))
            payload.extend(bytes([(tag + i) & 0xFF for i in range(sz)]))
            cur = off + sz
            return off

        g_offs = [append_blob(10 + idx, global_sizes[k]) for idx, k in enumerate(global_keys)]
        layer_tags: list[bytes] = []
        for li in range(NUM_LAYERS_MAX):
            l_offs = [append_blob(50 + li + idx, layer_sizes[k]) for idx, k in enumerate(layer_keys)]
            kind = 1 if (li % 4 == 3) else 0
            kv_idx = li // 4 if kind == 1 else (li - li // 4)
            struct.pack_into(
                LAYER_FMT, hdr, LAYERS_OFFSET + li * LAYER_STRIDE,
                kind, kv_idx, 0.25, 0.25, 0.25, 0.25, *l_offs,
            )
            if li == 15:
                layer_tags.append(bytes([(50 + li + 4 + i) & 0xFF for i in range(layer_sizes["w_qkvg_data"])]))

        vram_total = align_up(cur)
        if vram_total > len(payload):
            payload.extend(b"\x00" * (vram_total - len(payload)))

        prefix = [
            MODEL_MAGIC, MODEL_VERSION, FLAG_HAS_DFLASH2 | FLAG_HAS_VISION,
            hidden, inter, vocab, NUM_LAYERS_MAX, n_q, n_kv, hd, 2048,
            200000, 200001, 200007, 200008,
            500000.0, 3.87, 0.196, 20.0, 1e-5, 1e-8, 0.25, 0.25,
            vram_off, vram_total, 0, 0,
            *g_offs,
            0, 0, 0, 0, 0, 0, 0,
        ]
        struct.pack_into(PREFIX_FMT, hdr, 0, *prefix)
        src.write_bytes(bytes(hdr) + b"\x00" * (vram_off - HEADER_SIZE) + bytes(payload))

        info = slice_chgl4nv4(src, dst, keep_layers=16)
        assert info["layers"] == 16
        assert info["vram_bytes"] < vram_total

        out = dst.read_bytes()
        out_p = struct.unpack_from(PREFIX_FMT, out, 0)
        assert out_p[0] == MODEL_MAGIC and out_p[1] == MODEL_VERSION
        assert out_p[2] == 0  # DFlash2 & Vision flags cleared
        assert out_p[6] == 16
        l15 = struct.unpack_from(LAYER_FMT, out, LAYERS_OFFSET + 15 * LAYER_STRIDE)
        l16 = struct.unpack_from(LAYER_FMT, out, LAYERS_OFFSET + 16 * LAYER_STRIDE)
        assert all(x == 0 for x in l16)
        got_w = out[out_p[23] + l15[10] : out_p[23] + l15[10] + layer_sizes["w_qkvg_data"]]
        assert got_w == layer_tags[0]
    print("[self-test] slice_glimmer_10g.py OK (52L -> 16L header + dense Region A verified)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Slice a 52-layer CHGL4NV4 v1 model to N layers for 10 GiB RTX 3080 bring-up")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic round-trip slicer self-test")
    ap.add_argument("--in", dest="src", type=Path, help="Input 52-layer CHGL4NV4 .chaosbin path")
    ap.add_argument("--out", dest="dst", type=Path, help="Output sliced CHGL4NV4 .chaosbin path")
    ap.add_argument("--layers", type=int, default=16, help="Number of decoder layers to keep (default: 16)")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if args.src is None or args.dst is None:
        ap.error("--in and --out are required unless --self-test is set")

    info = slice_chgl4nv4(args.src, args.dst, keep_layers=args.layers)
    print(
        f"[slice] WROTE {args.dst} (layers={info['layers']}, "
        f"vram={info['vram_bytes'] / (1024**3):.2f} GiB, file={info['file_bytes'] / (1024**3):.2f} GiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

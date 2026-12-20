# chaOS-sn-mc-ampere

Bare-metal Ring-0 Rust inference module for **Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (`block_size=16`)** on **NVIDIA Ampere (`GA102`: RTX 3090 24 GiB target, RTX 3080 10 GiB bring-up)** via [chaOS](https://github.com/sub-net/chaOS).

No Linux guest OS. No NVIDIA kernel module inside the VM. No CUDA runtime. No Python at serving time.

## RTX 3090 (24 GiB) Memory Budget (`CHGL4NV4` v1)

| Component | VRAM | Notes |
| --- | ---: | --- |
| Text + DFlash-2 NVFP4 weights | `16.34 GiB` | Same `CHGL4NV4` v1 file as `chaOS-sn-mc-blackwell` |
| 50-layer ViT (optional) | `1.62 GiB` | `0 GiB` for text-only |
| Basalt Q2 LM head + scratch | `0.77 GiB` | `401 MiB` Q2 proxy + `384 MiB` shared scratch |
| KV cache (`128K` ctx, 1 slot) | `~1.71 GiB` | `78 MiB` SWA + `1.59 GiB` Global + `40 MiB` BF16 DF2 ring |
| GSP-RM + QMD + MMU overhead | `~0.80 GiB` | R620 GMCAPI / SEC2 WPR2 |
| **Total (full stack)** | **`~21.2 GiB`** | Fits in `24 GiB` RTX 3090 (`~2.8 GiB` free) |

On a 10 GiB RTX 3080 (`GA102` bring-up card), validate `chaos-drv-ga102` and `sm_86` kernels with a truncated 16-layer `CHGL4NV4` slice (`~6 GiB`).

## Build

```bash
# Run host unit tests (VRAM budget and ABI checks)
cargo test

# Build direct-boot PVH unikernel (requires chaOS pvh.ld linker script)
RUSTFLAGS="-C link-arg=-T../chaOS/crates/chaos/pvh.ld -C relocation-model=static" \
  cargo build --release -p chaos-sn-mc-ampere \
    --target x86_64-unknown-none --no-default-features --features pvh
```

## Live Silicon Kernel Proof (`sm_86`, RTX 3080 GA102)

All **50 / 50** `kernels/glimmer_sm86.cu` kernels compile cleanly with CUDA 13.5 (`-arch=sm_86`, `CHGLKERN` v1, `1,365,760 B`, **0 B stack frame, 0 spills, 0 `CALL.ABS`**, `<= 49,152 B` static smem) and pass live RTX 3080 parity (`tools/verify_sm86_parity.py`):

- **W4A4 NVFP4 GEMMs (`_n32`, `_n64`, `_n16`, `_pf`):** `rel_l2 = 3.92e-08` to `4.24e-08` vs FP64 CPU reference.
- **W4A16 NVFP4 GEMM (`k_gl_nvfp4_w4a16_gemm_b16`):** `rel_l2 = 2.03e-04` vs FP64 CPU reference.
- **ViT MXFP8 GEMM (`k_gl_vis_mxfp8_gemm`):** `rel_l2 = 7.07e-08` vs FP64 CPU reference.
- **Muse-Glimmer `B=16` DFlash-2 verify shapes on RTX 3080 (`W4A16` beats emulated `W4A4` by `1.94×`):**
  - `w_qkvg` (`8704x6656`): `113.1 us` (`288.1 GB/s`)
  - `w_o` (`6656x4096`): `70.1 us` (`218.6 GB/s`)
  - `w_gu` (`39936x6656`): `459.7 us` (`325.3 GB/s`)
  - `w_down` (`6656x19968`): `280.4 us` (`266.6 GB/s`)

## Bring-Up Milestones

1. **Stage 0 (done):** `chaos-drv-ga102` silicon probe, BAR0 PRAMIN VRAM, 5-level MMU V2, `NVC7C0_QMDV03_00` encoder, and SM Speed-Select FP32-acc probe.
2. **Stage 1 (done):** All 50 `kernels/glimmer_sm86.cu` kernels compiled zero-spill and parity-verified live on RTX 3080 (`GA102`), plus `tools/build_kernels.py` and `tools/verify_sm86_parity.py`.
3. **Stage 2:** SEC2 `booter_load` / `FWSEC-FRTS` / `gsp_ga10x.bin` bring-up, `0xC7B5` CE, and `0xC7C0` SKED QMD v3.0 compute dispatch.
4. **Stage 3:** Full 52-layer `Muse-Glimmer-1.5-30B-NVFP4` + DFlash-2 serving on RTX 3090 (24 GiB).

## License

Clean-room MIT source code only. Do not commit NVIDIA firmware (`gsp_ga10x.bin`, `booter_*.bin`), compiled `.cubin` blobs, or model weights.

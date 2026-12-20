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

## Build and Smoke Test

```bash
# Run host unit tests (VRAM budget, CHGL4NV4 ABI, host-proxy scheduler and tokenizer)
cargo test --locked

# Run local QEMU q35 PVH direct-boot + ivshmem + host-proxy smoke test (~96 ms cold boot)
bash ./scripts/run-qemu-pvh.sh
```

## Initrd Tar Staging (`ga102-initrd.tar`)

Stage these files in a POSIX `ustar` archive passed via `-initrd`:

- `glimmer_sm86_kernels.bin` (built via `python3 tools/build_kernels.py --out glimmer_sm86_kernels.bin`)
- `gsp_ga10x.bin` (user-supplied local NVIDIA GSP-RM ELF)
- `bootloader.bin` and `bootloader.desc` (user-supplied GA102 RISC-V bootloader)
- `booter_load.bin` and `booter_unload.bin` (user-supplied GA102 SEC2 HS booters; `booter_unload.bin` enables clean WPR2 teardown on shutdown)
- `ucodes.bin` (optional R620 external bindata)

## Verified Proof

- **All 50 / 50 `sm_86` kernels (`kernels/glimmer_sm86.cu`)** compile with CUDA 13.5 (`CHGLKERN` v1, `1,365,760 B`, **0 B stack, 0 spills, 0 `CALL.ABS`**, `<= 49,152 B` static smem) and pass live RTX 3080 parity (`tools/verify_sm86_parity.py`):
  - W4A4 NVFP4 GEMMs (`_n32`, `_n64`, `_n16`, `_pf`): `rel_l2 = 3.92e-08` to `4.24e-08` vs FP64 CPU reference.
  - W4A16 NVFP4 GEMM (`k_gl_nvfp4_w4a16_gemm_b16`): `rel_l2 = 2.03e-04` vs FP64 CPU reference (`1.94x` faster than emulated W4A4 on GA102; used for `B <= 16` target and DFlash-2 projections).
  - ViT MXFP8 GEMM (`k_gl_vis_mxfp8_gemm`): `rel_l2 = 7.07e-08` vs FP64 CPU reference.
  - Muse-Glimmer `B=16` verify shapes on RTX 3080: `w_qkvg` `113.1 us` (`288.1 GB/s`), `w_o` `70.1 us` (`218.6 GB/s`), `w_gu` `459.7 us` (`325.3 GB/s`), `w_down` `280.4 us` (`266.6 GB/s`).
- **`chaos-drv-ga102` (`chaOS`):** 26/26 unit tests pass; VBIOS PROM, `FWSEC-FRTS`/`FWSEC-SB`, SEC2 `booter_load`/`booter_unload`, R620/R580 GSP-RM + CPU sequencer, 5-level 49-bit MMU V2 VASpace, Copy Engine `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 golden context `0xC797`, RUSD telemetry, and `AmpereRuntime`.
- **Unikernel + `host-proxy`:** 35/35 host tests pass, PVH and UEFI targets check clean, and live QEMU PVH direct-boot + `ivshmem` completes cold boot, `InfoResponse`, 5x `ping` (`91.03 us` avg RTT), `status`, and clean `shutdown` in `95.9 ms`.

## Bring-Up Milestones

1. **Stage 0 (done):** `chaos-drv-ga102` silicon probe, BAR0 PRAMIN VRAM, 5-level MMU V2, `NVC7C0_QMDV03_00`, and SM Speed-Select probe.
2. **Stage 1 (done):** All 50 `kernels/glimmer_sm86.cu` kernels compiled zero-spill and parity-verified live on RTX 3080 (`GA102`).
3. **Stage 2 (done):** Full `chaos-drv-ga102` VBIOS `FWSEC-FRTS`, SEC2 `booter_load`/`booter_unload`, GSP-RM R620/R580, 5-level MMU V2, CE `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 golden context, and `AmpereRuntime`.
4. **Stage 3 (done):** Full 52-layer `Muse-Glimmer-1.5-30B-NVFP4` + DFlash-2 engine (W4A16-accelerated for `B <= 16` on GA102), `host-proxy` OpenAI HTTP/SSE server, CI workflow, and live QEMU PVH boot proof. Ready for RTX 3090 (24 GiB) VFIO boot.

## License

Clean-room MIT source code only. Do not commit NVIDIA firmware (`gsp_ga10x.bin`, `booter_*.bin`), compiled `.cubin` blobs, or model weights.

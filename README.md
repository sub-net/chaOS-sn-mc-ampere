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

Extract local NVIDIA GA102 firmware blobs and pack `ga102-initrd.tar` in one command with `tools/extract_ga102_fw.py` (which delegates validation and packing to `tools/stage_ga102_initrd.py`):

```bash
python3 tools/extract_ga102_fw.py \
  --open-gpu-dir /path/to/open-gpu-kernel-modules \
  --firmware-dir /lib/firmware/nvidia/580.95.05 \
  --extract-dir /var/lib/chaos/fw \
  --kernels glimmer_sm86_kernels.bin \
  --out /var/lib/chaos/ga102-initrd.tar
```

For 10 GiB RTX 3080 bring-up, slice a 52-layer `CHGL4NV4` v1 file to 16 layers (`~5.5 GiB`) with `tools/slice_glimmer_10g.py`:

```bash
python3 tools/slice_glimmer_10g.py \
  --in /var/lib/chaos/models/muse-glimmer-1.5-30b-nvfp4-df2.chaosbin \
  --out /var/lib/chaos/models/muse-glimmer-16l-3080.chaosbin \
  --layers 16
```

The initrd POSIX `ustar` archive contains:

- `glimmer_sm86_kernels.bin` (built via `python3 tools/build_kernels.py --out glimmer_sm86_kernels.bin`)
- `gsp_ga10x.bin` (user-supplied local NVIDIA GSP-RM ELF)
- `bootloader.bin` and `bootloader.desc` (user-supplied GA102 RISC-V bootloader)
- `booter_load.bin` and `booter_unload.bin` (user-supplied GA102 SEC2 HS booters; `booter_unload.bin` enables clean WPR2 teardown on shutdown)
- `ucodes.bin` (optional R620 external bindata)

## Verified Proof

- **All 50 / 50 `sm_86` kernels (`kernels/glimmer_sm86.cu`)** compile with CUDA 13.5 (`CHGLKERN` v1, `1,182,208 B`, **0 B stack, 0 spills, 0 `CALL.ABS`**, `<= 49,152 B` static smem) and pass live RTX 3080 parity (`tools/verify_sm86_parity.py`):
  - W4A4 NVFP4 GEMMs (`_n32`, `_n64`, `_n16`, `_pf`): `rel_l2 = 3.92e-08` to `4.24e-08` vs FP64 CPU reference.
  - W4A16 NVFP4 GEMM (`k_gl_nvfp4_w4a16_gemm_b16`): `rel_l2 = 6.47e-04` vs FP64 CPU reference (`BN=64, BK=256`, 2-stage `cp.async.cg.16` + fused pre-scaled FP16 `cp.async.ca.16` activations across all 52 target layers and all 5 DFlash-2 drafter layers + `Split-K=2` on `w_o`, `w_down`, `df_o`, and `df_down` + branchless `UE4M3` + full-rate FP16-acc MMA).
  - Single-pass + `x_f16` decode matvec (`k_gl_nvfp4_matvec`): `rel_l2 = 4.76e-04`, fused residual RMSNorm (`k_gl_post_norm_add_pre_norm`): `rel_l2 = 7.36e-08`, ViT MXFP8 GEMM (`k_gl_vis_mxfp8_gemm`, hoisted A unpacks, `79 KiB` SASS): `rel_l2 = 7.07e-08`, QK-Norm + NeoX RoPE + GQA (`k_gl_gqa_decode_splitk` + `k_gl_gqa_reduce_gate`: `rel_l2 = 2.79e-03`, `k_gl_gqa_prefill` BF16 TC: `rel_l2 = 3.52e-03`, `SplitKV=4` wired on all 13 Global NoPE layers: `rel_l2 = 3.52e-03`), DFlash-2 drafter (`k_gl_df_pair_scores` + `k_gl_df_select_walk`: `16/16` exact, `k_gl_df_window_gqa` FP32 / fused `x_f16`: `rel_l2 = 2.14e-03` / `2.12e-04`, `k_gl_df_conv2_apply` fused `x_f16`: `rel_l2 = 2.08e-04`, `k_gl_df_conv2_post_add_norm` `Split-K=2`: `rel_l2 = 0.00e+00`), and Basalt Q2 `INT8 IMMA.16832` LM-head screening (`k_gl_lm_head_screen1_q2`): planted token ranked `#1`.
  - Live RTX 3080 (`GA102`, `100 KiB` SMEM carveout) Muse-Glimmer timings:
    - `B=1` fused `x_f16` matvec: `w_qkvg` `60.8 us` (`536.0 GB/s`), `w_o` `27.8 us` (`551.1 GB/s`), `w_gu` `215.9 us` (`692.7 GB/s`, `91.1%` of peak), `w_down` `114.6 us` (`652.1 GB/s`).
    - `B=16` fused `x_f16` W4A16 verify (`+47%` faster than baseline): `w_qkvg` `76.4 us` (`426.3 GB/s`), `w_o` `48.0 us` (`319.7 GB/s`), `w_gu` `331.0 us` (`451.7 GB/s`), `w_down` `212.9 us` (`351.1 GB/s`).
    - `B=128` prefill (hoisted E2M1 + branchless `UE4M3` + full-rate FP16-acc MMA, `~6x` faster than unhoisted): `w_qkvg` `571.5 us` (`26.0 TFLOPS`), `w_o` `320.6 us` (`21.8 TFLOPS`), `w_gu` `2505.7 us` (`27.2 TFLOPS`), `w_down` `1483.0 us` (`22.9 TFLOPS`).
    - GQA attention: `ctx=4096` `B=1` `65.1 / 63.0 us`, `B=16` `57.8 / 104.6 us`; `ctx=32768` Global `B=16` `SplitKV=1 -> SplitKV=4` `757.7 -> 385.3 us` (`1.97x` faster); ViT MXFP8 QKV (`1024` patches): `1340.1 us` (`10.8 TFLOPS`); full-vocab Basalt Q2 LM head (`202048x6656`, `B=16`): `654.5 us` (`642.1 GB/s`).
    - Projected full 52L throughput at `ctx=4096` including real attention + norms + SwiGLU + Basalt Q2 LM head (RTX 3080 measured -> RTX 3090 scaled): `B=1` greedy `37.4 -> ~46.0 tok/s`, `B=16` DFlash-2 (`acc=6`) `128.0 -> ~157.7 tok/s`, `B=128` prefill `451.3 -> ~544.2 tok/s`.
- **`chaos-drv-ga102` (`chaOS`):** 26/26 unit tests pass; VBIOS PROM, `FWSEC-FRTS`/`FWSEC-SB`, SEC2 `booter_load`/`booter_unload`, R620/R580 GSP-RM + CPU sequencer, 5-level 49-bit MMU V2 VASpace, Copy Engine `0xC7B5`, Compute `0xC7C0` QMD v3.0 (uniform `100 KiB` SMEM carveout), GR0 golden context `0xC797`, SM Speed-Select auto-unlock, RUSD telemetry, and `AmpereRuntime`.
- **Unikernel + `host-proxy`:** 35/35 host tests pass, all three Python tool self-tests (`stage_ga102_initrd.py`, `extract_ga102_fw.py`, `slice_glimmer_10g.py`) pass, PVH and UEFI targets check clean, and live QEMU PVH direct-boot + `ivshmem` completes cold boot, `InfoResponse`, 5x `ping` (`93.37 us` avg RTT), `status`, and clean `shutdown` in `85.6 ms`.

## Bring-Up Milestones

1. **Stage 0 (done):** `chaos-drv-ga102` silicon probe, BAR0 PRAMIN VRAM, 5-level MMU V2, `NVC7C0_QMDV03_00`, and SM Speed-Select probe.
2. **Stage 1 (done):** All 50 `kernels/glimmer_sm86.cu` kernels compiled zero-spill and parity-verified live on RTX 3080 (`GA102`).
3. **Stage 2 (done):** Full `chaos-drv-ga102` VBIOS `FWSEC-FRTS`, SEC2 `booter_load`/`booter_unload`, GSP-RM R620/R580, 5-level MMU V2, CE `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 golden context, and `AmpereRuntime`.
4. **Stage 3 (done):** Full 52-layer `Muse-Glimmer-1.5-30B-NVFP4` + DFlash-2 engine (W4A16-accelerated for `B <= 16` on GA102), `host-proxy` OpenAI HTTP/SSE server, CI workflow, and live QEMU PVH boot proof. Ready for RTX 3090 (24 GiB) VFIO boot.

## License

Clean-room MIT source code only. Do not commit NVIDIA firmware (`gsp_ga10x.bin`, `booter_*.bin`), compiled `.cubin` blobs, or model weights.

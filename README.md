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

- **All 50 / 50 `sm_86` kernels (`kernels/glimmer_sm86.cu`)** compile with CUDA 13.5 (`CHGLKERN` v1, `1,155,584 B`, **0 B stack, 0 spills, 0 `CALL.ABS`**, `<= 49,152 B` static smem) and pass live RTX 3080 parity (`tools/verify_sm86_parity.py`):
  - W4A4 NVFP4 GEMMs (`_n32`, `_n64`, `_n16`, `_pf` with async `cp.async.ca.8` scales and zero-`PRMT` Marlin `raw14` B unpack): `rel_l2 = 3.92e-08` to `4.24e-08` vs FP64 CPU reference.
  - W4A16 NVFP4 GEMM (`k_gl_nvfp4_w4a16_gemm_b16`): `rel_l2 = 6.47e-04` vs FP64 CPU reference (`BN=64, BK=256`, 2-stage `cp.async.cg.16` for weights and scales + XOR-swizzled `ldmatrix.x4` + zero-`PRMT` Marlin `E2M1 * 2^-14` with `UE4M3 * 2^7` scales + fused pre-scaled FP16 `cp.async.ca.16` activations across `Verify16`, `MultiBatch`, and all 5 DFlash-2 drafter layers + `Split-K=3` on `w_o`/`df_o` and `Split-K=4` on `w_down`/`df_down` + full-rate FP16-acc MMA).
  - Persistent `2 * SM` single-pass + `x_f16` decode matvec (`k_gl_nvfp4_matvec`): `rel_l2 = 4.76e-04`, register-resident fused residual RMSNorm (`k_gl_post_norm_add_pre_norm`): `rel_l2 = 7.36e-08`, ViT MXFP8 GEMM (`k_gl_vis_mxfp8_gemm`, branchless `E4M3FN * 2^-4` + full-rate FP16-acc MMA + async scales, `62 KiB` SASS): `rel_l2 = 3.23e-04`, QK-Norm + NeoX RoPE + GQA (`k_gl_gqa_decode_splitk` + `k_gl_gqa_reduce_gate`: `rel_l2 = 2.79e-03`, coalesced 256B K/V + `ldmatrix.x4` + `ldmatrix.x4.trans` + `2 CTAs/SM` `k_gl_gqa_prefill` & `k_gl_mb_ver_gqa` with power-of-2 SWA bitmask: `rel_l2 = 3.52e-03`), DFlash-2 drafter (`k_gl_df_pair_scores` + `k_gl_df_select_walk`: `16/16` exact, coalesced branchless FP8 + `ldmatrix.x4.trans` `k_gl_df_window_gqa`: `rel_l2 = 2.14e-03` / `2.12e-04`, `k_gl_df_conv2_apply` fused `x_f16`: `rel_l2 = 2.08e-04`, `k_gl_df_conv2_post_add_norm` `Split-K`: `rel_l2 = 0.00e+00`), and Basalt Q2 `INT8 IMMA.16832` LM-head screening (`k_gl_lm_head_screen1_q2`): planted token ranked `#1`.
  - Live RTX 3080 (`GA102`, `100 KiB` SMEM carveout) Muse-Glimmer timings:
    - `B=1` persistent fused `x_f16` matvec: `w_qkvg` `48.8 us` (`667.2 GB/s`), `w_o` `26.9 us` (`569.8 GB/s`), `w_gu` `217.2 us` (`688.3 GB/s`), `w_down` `113.6 us` (`658.3 GB/s`).
    - `B=16` Marlin `raw14` + async-scale + `ldmatrix.x4` + `Split-K=3/4` W4A16 verify (`85-100%` of `cp.async` memory roof): `w_qkvg` `59.3 us` (`549.6 GB/s`), `w_o` `35.8 us` (`428.9 GB/s`), `w_gu` `265.6 us` (`563.0 GB/s`), `w_down` `143.0 us` (`522.7 GB/s`).
    - `B=128` prefill (hoisted E2M1 + Marlin `raw14` B + async scales + full-rate FP16-acc MMA): `w_qkvg` `579.0 us` (`25.6 TFLOPS`), `w_o` `361.1 us` (`19.3 TFLOPS`), `w_gu` `2559.1 us` (`26.6 TFLOPS`), `w_down` `1509.9 us` (`22.5 TFLOPS`).
    - Coalesced `ldmatrix.x4` + `ldmatrix.x4.trans` GQA attention: `ctx=4096` `B=16` SWA `46.8 us`, Global `64.2 us`; `ctx=32768` Global `B=16` `260.9 us` (`3.07x` faster than uncoalesced `SplitKV=1`); `ctx=32768` Global `B=1` `63.5 us` (`5.6x` faster than scalar decode); 5L DFlash-2 `df_window_gqa` (`ctx=2048`): `144.3 -> 79.5 us` (`1.82x` faster); ViT MXFP8 QKV (`1024` patches): `1021.4 us` (`14.2 TFLOPS`, `+32%` faster); full-vocab Basalt Q2 LM head (`202048x6656`, `B=16`): `656.0 us` (`640.6 GB/s`).
    - Projected full 52L throughput at `ctx=4096` including real attention + norms + SwiGLU + 5L DFlash-2 + Basalt Q2 LM head (RTX 3080 measured -> RTX 3090 scaled): `B=1` greedy `37.8 -> ~46.5 tok/s`, `B=16` DFlash-2 (`acc=6`) `164.1 -> ~202.1 tok/s`, `B=128` prefill `424.8 -> ~512.3 tok/s`.
- **`chaos-drv-ga102` (`chaOS`):** 26/26 unit tests pass; VBIOS PROM, `FWSEC-FRTS`/`FWSEC-SB`, SEC2 `booter_load`/`booter_unload`, R620/R580 GSP-RM + CPU sequencer, 5-level 49-bit MMU V2 VASpace, Copy Engine `0xC7B5`, Compute `0xC7C0` QMD v3.0 (uniform `100 KiB` SMEM carveout), GR0 golden context `0xC797`, SM Speed-Select auto-unlock, RUSD telemetry, and `AmpereRuntime`.
- **Unikernel + `host-proxy`:** 35/35 host tests pass, all three Python tool self-tests (`stage_ga102_initrd.py`, `extract_ga102_fw.py`, `slice_glimmer_10g.py`) pass, PVH and UEFI targets check clean, and live QEMU PVH direct-boot + `ivshmem` completes cold boot, `InfoResponse`, 5x `ping` (`93.37 us` avg RTT), `status`, and clean `shutdown` in `85.6 ms`.

## Bring-Up Milestones

1. **Stage 0 (done):** `chaos-drv-ga102` silicon probe, BAR0 PRAMIN VRAM, 5-level MMU V2, `NVC7C0_QMDV03_00`, and SM Speed-Select probe.
2. **Stage 1 (done):** All 50 `kernels/glimmer_sm86.cu` kernels compiled zero-spill and parity-verified live on RTX 3080 (`GA102`).
3. **Stage 2 (done):** Full `chaos-drv-ga102` VBIOS `FWSEC-FRTS`, SEC2 `booter_load`/`booter_unload`, GSP-RM R620/R580, 5-level MMU V2, CE `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 golden context, and `AmpereRuntime`.
4. **Stage 3 (done):** Full 52-layer `Muse-Glimmer-1.5-30B-NVFP4` + DFlash-2 engine (W4A16-accelerated for `B <= 16` on GA102), `host-proxy` OpenAI HTTP/SSE server, CI workflow, and live QEMU PVH boot proof. Ready for RTX 3090 (24 GiB) VFIO boot.

## License

Clean-room MIT source code only. Do not commit NVIDIA firmware (`gsp_ga10x.bin`, `booter_*.bin`), compiled `.cubin` blobs, or model weights.

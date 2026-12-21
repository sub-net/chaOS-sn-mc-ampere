# chaOS-sn-mc-ampere

Bare-metal Ring-0 Rust inference module for **Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (`block_size=16`)** on **NVIDIA Ampere (`GA102`: RTX 3090 24 GiB target, RTX 3080 10 GiB bring-up)** via [chaOS](https://git.exil.es/chaos/chaOS).

No Linux guest OS. No NVIDIA kernel module inside the VM. No CUDA runtime. No Python at serving time.

## RTX 3090 (24 GiB) Memory Budget (`CHGL4NV4` v1)

| Component | VRAM | Notes |
| --- | ---: | --- |
| Text + DFlash-2 NVFP4 weights | `16.34 GiB` | Same `CHGL4NV4` v1 file as `chaOS-sn-mc-blackwell` |
| 50-layer ViT (optional) | `1.62 GiB` | `0 GiB` for text-only |
| Basalt Q2 LM head + scratch + Tree KV | `0.77 GiB` | `401 MiB` Q2 proxy + `384 MiB` scratch + `1.4 MiB` B=32 tree KV |
| KV cache (`128K` ctx, 1 slot, MpFA QK4V8) | `~0.83 GiB` | `78 MiB` SWA + `711 MiB` Global QK4V8 (`448 B/row`) + `40 MiB` DF2 ring |
| GSP-RM + QMD + MMU overhead | `~0.80 GiB` | R620 GMCAPI / SEC2 WPR2 |
| **Total (full stack)** | **`~20.4 GiB`** | Fits up to `4` concurrent active slots + Host DDR5 prefix spill on `24 GiB` RTX 3090 |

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
- `booter_load.bin` and `booter_unload.bin` (GA102 SEC2 HS booters for load and clean WPR2 teardown on shutdown)
- `ucodes.bin` (optional R620 external bindata)

## Live RTX 3090 (`GA102`) Results (`v0.5.7`–`v0.8.0`)

Verified end-to-end on an ASUS RTX 3090 (24 GiB, Proxmox VE VM `9101`, GSP `620.85.02`, Switchyard `[::1]:4400`):

| Metric | Measured value |
| --- | ---: |
| Cold boot and cold model load | `6.83 s` to `ShmLayout READY`, `16.34 GiB` in `17.59 s` (`0.93 GiB/s`, Gen3 x8) |
| Resident VRAM and multi-slot (`v0.8.0`) | `23,362 / 24,576 MiB` (`1,214 MiB` free), **`4` active batch slots + `3` prefix slots** + Host DDR5 spill |
| Prefill (`v0.8.0`, 4K / 16K / 42K prompt) | **`1,245` / `1,227` / `1,145 tok/s`** (~93% of 350 W GA102 physical peak; `+16%` vs llama.cpp `1,074 tok/s`) |
| Prefix cache hit (repeat 159-tok prompt) | `158 / 161` cached tokens, `21.7 ms` prefill, **`25.7 ms` TTFT** |
| Decode (`v0.5.7` `B=16` baseline) | `222.8 tok/s` GPU (`df2_acc=7.18/16`, `31.2 steps/s`) / `267.0` wall (`235.6` GPU, `df2_acc=8.00/16`) |
| R620 clocks and controls | `m+1600 / g+180` (`10,551 MHz`, `350 W` TGP, `100%` SHA-256 parity), P0, `0x2080_E0AF`, RUSD |

## Live Clock and Power Control (`host-proxy`)

`host-proxy` exposes live zero-reboot clock tuning on `GET /v1/admin/clocks` and `POST /v1/admin/clocks`, and live TGP power-limit control on `GET /v1/admin/power` and `POST /v1/admin/power` (`{"power_limit_w": 375}`, clamped to `150..=600` W and VBIOS limits).
Startup environment variables (`CHAOS_GPCCLK_OFFSET_MHZ`, `CHAOS_MCLK_OFFSET_MHZ`, `CHAOS_GPCCLK_MAX_MHZ`, `CHAOS_POWER_LIMIT_W`) also apply settings automatically on boot and reattach.

## Kernel and Driver Verification (`v0.9.0`)

- **54 / 54 `sm_86` kernels (`kernels/glimmer_sm86.cu`):** compiled with CUDA (`CHGLKERN` v7, `1,466,624 B`, zero stack, zero spills, zero `CALL.ABS`, zero `cmem[2]`, static smem `<= 49,152 B`).
- **NVFP4 GEMM parity (vs FP64 CPU):** W4A16 prefill (`BM=128, BN=128, BK=32`, 3-stage `cp.async`, `gridDim.z` `Split-K=3` on `B<=128` / `Split-K=2` on `B<=256` for `w_o` and `w_down`) `rel_l2 = 5.99e-04` to `6.47e-04`, W4A16 `B=16` (`2`-stage `49,152 B` smem, coalesced 128-byte epilogue, `Split-K=3` on `w_o`/`w_down`) `rel_l2 = 6.33e-04` to `6.47e-04`, `blockIdx.z`-tiled `Nvfp4GemmN64` FP32-acc on un-normed layer-49 `DF_TAPS` (`|x|~200+`) `rel_l2 < 1e-4`.
- **Attention, GA102 `B=16` adaptive tree drafter, and LM head parity:** `Q_TILE=8` shared-KV FlashAttention-2 (`rel_l2 = 3.40e-03`), `Q_TILE=8` FlashDecoding Split-K (`8`-split SWA `3.40e-03`, `32`-split Global MpFA QK4V8 WHT-16 `4.15e-08` cross-kernel parity), **GA102-native `B=16` Bayes-Optimal Adaptive Tree** (best-first by cumulative `log P(path)` + Host Suffix/Numeric/Grammar Grafting + Zero Entropy Spec + `TreeKvCompact`) exact match, Basalt Q2 `B=16` LM head ranked `#1`.
- **`chaos-drv-ga102` (`chaOS`):** `28/28` unit tests pass. Covers VBIOS PROM, `FWSEC-FRTS`, SEC2 `booter_load` and `booter_unload`, R620 and R580 GSP-RM, 5-level 49-bit MMU V2, CE `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 `0xC797`, R620 clock offsets, `CONTINUATION_RECORD` (`0x47`), Speed-Select, and RUSD telemetry.
- **Unikernel and `host-proxy`:** `35/35` host tests (`inference` + `host-proxy`) and all Python tool self-tests pass. QEMU PVH direct-boot completes cold boot, `InfoResponse`, 5x `ping`, `status`, and clean `shutdown` in `<100 ms`.

## Bring-Up Milestones

1. **Stage 0 (done):** `chaos-drv-ga102` silicon probe, BAR0 PRAMIN VRAM, 5-level MMU V2, `NVC7C0_QMDV03_00`, and Speed-Select probe.
2. **Stage 1 (done):** `kernels/glimmer_sm86.cu` kernels compiled zero-spill and parity-tested on live silicon.
3. **Stage 2 (done):** `chaos-drv-ga102` `FWSEC-FRTS`, SEC2 booters, GSP-RM R620 and R580, MMU V2, CE `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 golden context, and `AmpereRuntime`.
4. **Stage 3 (done):** 52-layer `Muse-Glimmer-1.5-30B-NVFP4` + DFlash-2 engine, `host-proxy` OpenAI HTTP/SSE server, CI release builds, and QEMU PVH smoke test.
5. **Stage 4 (done, `v0.5.7`–`v0.5.8`):** Live RTX 3090 (`24 GiB`) cold boot, Switchyard inference, 3-stage W4A16 `HMMA` prefill (`3x` faster at `B=512`), R620 live clock control, and `host-proxy` auto-reattach.
6. **Stage 5 (done, `v0.6.0`–`v0.8.0`):** MpFA QK4V8 WHT-16 Global KV (`4` active slots + `3` prefix slots + DDR5 spill on 24 GiB), `Q_TILE=8` Shared-KV FA2 + FlashDecoding Split-K, `gridDim.z` Split-K prefill (`1,245 tok/s` live on RTX 3090), coalesced 128-byte W4A16 epilogue, and Zero Entropy Spec (`ZE`).
7. **Stage 6 (done, `v0.9.0`):** GA102-native **`B=16` Bayes-Optimal Adaptive Tree** + Host Suffix Grafting (tuned to RTX 3090's `B=16` W4A16 compute ridge point), `blockIdx.z`-tiled FP32-acc `Nvfp4GemmN64` fixing FP16-accum overflow on un-normed layer-49 `DF_TAPS`, and `8`-split SWA `GqaVerSplitk`.
8. **Stage 7 (done, `v0.10.0`–`v0.10.1`):** Multi-stream RTX 3090 tuning from live agentic captures — chunked non-blocking text admission (no 90 s solo prefill blackouts), DDR5 prefix ancestor superseding + warm buffer pooling + 2-slot `7 MiB` ping-pong `ivshmem` park/reload + `1024`-token promotion threshold, batched multi-slot DFlash-2 DMA + slot `1..3` host suffix grafting, globally unique `tool_call_id` generation, `par4` + Ring-0 ViT on 24 GiB cards, and live GA102 TGP power-limit IPC (`CHAOS_POWER_LIMIT_W` and `/v1/admin/power`).

## License

Clean-room MIT source code only. Do not commit NVIDIA firmware (`gsp_ga10x.bin`, `booter_*.bin`), compiled `.cubin` blobs, or model weights.

> **Contributing:** Development happens on [git.exil.es](https://git.exil.es) (GitHub is a mirror). If you want to contribute to this project, email **florian.berthold@sub-net.at** to request a `git.exil.es` account.

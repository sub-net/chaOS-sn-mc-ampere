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
| **Total (full stack)** | **`~20.4 GiB`** | Fits up to `4` concurrent active slots + `4` VRAM prefix slots + Host DDR5 spill on `24 GiB` RTX 3090 |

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
- `unlock_booter_load.bin` (optional pinned `610.43.03` GA102 SEC2 `booter_load` for pre-GSP Tensor-Core unlock alongside a `615`/`620` `booter_load.bin`)
- `ucodes.bin` (optional R620 external bindata)

## Live RTX 3090 (`GA102`) Results (`v0.16.1`–`v0.20.0`)

Verified end-to-end on an ASUS RTX 3090 (24 GiB, Proxmox VE VM `9101`, GSP `620.85.02`, Switchyard `[::1]:4400`, `375 W` TGP, `mclk+1800` / `gpc+195`):

| Metric | Measured value |
| --- | ---: |
| Cold boot, QMDs, and hot reattach | `7.20 s` to `ShmLayout READY`, `6,938` `sm_86` QMDs, `0.06 s` proxy hot reattach |
| Resident VRAM and multi-slot (`v0.16.0`) | `23,862 / 24,576 MiB` (`714 MiB` free), **`4` active batch slots + `4` VRAM prefix slots** + `32 GiB` Host DDR5 spill |
| Prefill (`v0.19.0`–`v0.20.0`, 4K / 16K idle) | **`1,250.1`–`1,252.3`** / **`1,262.9`–`1,269.0 tok/s`** GPU idle (`4,014` / `15,587` tok), **`1,272.5 tok/s` p50** (`B=384` interleaved) |
| Single-stream decode and quality (`v0.19.0`–`v0.20.0`) | **`175.8` / `191.6 tok/s`** GPU thinking (`80` / `200` tok, `temp=0`, `df2=6.53`), **`101.1 tok/s`** nothink, **`20/20`** text quality |
| Pure `L=4` decode (`v0.19.0`–`v0.20.0`, `temp=0`) | `concurrent4` **`187.0 tok/s`** GPU p50 (`1.98 s` wall), `4way` **`266.6 tok/s`** (`3.24 s`) |
| 8-stream multi-turn sim (`v0.19.0`–`v0.20.0`, 10 min) | `80/80` ok, `0` errors, **`190.1 tok/s`** GPU p50 (`40.2 tok/s` wall, `df2=7.07`), **`167.8 ms`** delta park p50 (`84` parks), `81.4 s` TTFT p90 |
| Prefix cache hit (`v0.14.2`) | `6,191 / 6,192` repeat (**`24.9 ms` TTFT**), `5,034 / 5,050` (`99.7%`) thinking-stripped follow-up (**`108.9 ms` TTFT**) |
| Live multi-stream (`v0.14.1`, `n=641`) | `335`–`423 tok/s` GPU decode (light, `96.6%` cached), `179`–`226 tok/s` GPU (6–7 streams), `7.8`–`10.5%` proxy CPU |
| R620 clocks and controls | `mclk+1800 / gpc+195` (`375 W` VBIOS TGP cap, P0, `0x2080_E0AF`, RUSD telemetry) |

## Live Clock, Power, and Runtime Control (`host-proxy`)

`host-proxy` exposes live zero-reboot clock tuning on `GET /v1/admin/clocks` and `POST /v1/admin/clocks`.
It also exposes live TGP power-limit control on `GET /v1/admin/power` and `POST /v1/admin/power` (`{"power_limit_w": 375}`, clamped to `150..=600` W and VBIOS limits).

Set `HOST_PROXY_ADMIN_TOKEN` to require `Authorization: Bearer <token>` on every `/v1/admin/*` request.
The server trims surrounding whitespace from the configured token. Missing or incorrect bearer tokens receive HTTP `401`.

If the variable is unset, empty, or whitespace-only, only loopback socket peers can use admin routes.
Other peers receive HTTP `403`. Proxy headers do not change this check. The server logs this loopback-only mode once at startup.

For `POST /v1/admin/clocks`, an omitted `probe_only` field defaults to `true`.
Set `"probe_only": false` explicitly to apply clock offsets after authentication.

Startup environment variables apply automatically on boot and reattach:

- Clocks and power: `CHAOS_GPCCLK_OFFSET_MHZ`, `CHAOS_MCLK_OFFSET_MHZ`, `CHAOS_GPCCLK_MAX_MHZ`, `CHAOS_POWER_LIMIT_W`.
- Host prefix cache: `CHAOS_HOST_CACHE_MIB`, `CHAOS_PREFIX_PARK_IDLE_SECS`, `CHAOS_PREFIX_PARK_KEEP_VRAM`.
- Generation limits and loop guard: `CHAOS_MAX_GEN_TOKENS` (default `65536`), `CHAOS_DEFAULT_MAX_TOKENS` (default `16384`), `CHAOS_MAX_THINKING_TOKENS` (default `16384`), `CHAOS_LOOP_GUARD`.

## Kernel and Driver Verification (`v0.23.1`)

- **`57 / 57` `sm_86` kernels (`kernels/glimmer_sm86.cu`):** compiled with CUDA (`CHGLKERN` v21, `1,762,816 B`, `0` stack, `0` spills, `0` `CALL.ABS`, `0` `cmem[2]`, smem `<= 49,152 B`). Uses per-tap-layer `amax` W4A16 `Split-K=5` `dfh.fc`, truncated-nucleus coupled ZE Gumbel top-16 draft selection (`mode=2`), top-`k`/min-`p`/top-`p` `sample1`/`sample2`, and multi-batch Session PMI + host suffix grafting.
- **NVFP4 GEMM parity (vs FP64 CPU):** W4A16 prefill (`BM=128, BN=128, BK=32`, 3-stage `cp.async`, `Split-K=3`/`2` on `w_o` and `w_down`) hits `rel_l2 = 5.99e-04` to `6.47e-04`. W4A16 `B=16` (`2`-stage `49,152 B` smem, 128-byte epilogue) hits `rel_l2 = 6.33e-04` to `6.47e-04`. `blockIdx.z`-tiled `Nvfp4GemmN64` FP32-acc on un-normed layer-49 `DF_TAPS` hits `rel_l2 < 1e-4`.
- **Attention, tree drafter, and LM head parity:** `Q_TILE=8` shared-KV FA2 (`rel_l2 = 3.40e-03`) and Split-K FlashDecoding (`8`-split SWA `3.40e-03`, `32`-split Global MpFA QK4V8 WHT-16 `4.15e-08`). GA102 `B=16` Bayes-Optimal Adaptive Tree (with Host Suffix Grafting, Zero Entropy Spec, and `TreeKvCompact`) matches exactly. Basalt Q2 `B=16` LM head ranks `#1`.
- **`chaos-drv-ga102` (`chaOS`):** `28/28` unit tests pass. They cover VBIOS PROM, `FWSEC-FRTS`, SEC2 booters, and R620/R580 GSP-RM. They also cover 5-level MMU V2, CE `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 `0xC797`, R620 clocks, `CONTINUATION_RECORD` (`0x47`), Speed-Select, and RUSD telemetry.
- **Unikernel and `host-proxy`:** `53` host unit tests (`40` `host-proxy` + `13` `inference`) and all Python tool self-tests pass. QEMU PVH direct-boot finishes cold boot, `InfoResponse`, 5x `ping`, `status`, and clean `shutdown` in `<100 ms`.

## Bring-Up Milestones

1. **Stage 0 (done):** `chaos-drv-ga102` silicon probe, BAR0 PRAMIN VRAM, 5-level MMU V2, `NVC7C0_QMDV03_00`, and Speed-Select probe.
2. **Stage 1 (done):** `kernels/glimmer_sm86.cu` kernels compiled zero-spill and parity-tested on live silicon.
3. **Stage 2 (done):** `chaos-drv-ga102` `FWSEC-FRTS`, SEC2 booters, R620/R580 GSP-RM, MMU V2, CE `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 context, and `AmpereRuntime`.
4. **Stage 3 (done):** 52-layer `Muse-Glimmer-1.5-30B-NVFP4` + DFlash-2 engine, `host-proxy` OpenAI HTTP/SSE server, CI release builds, and QEMU PVH smoke test.
5. **Stage 4 (done, `v0.5.7`–`v0.5.8`):** Live RTX 3090 (`24 GiB`) cold boot, Switchyard inference, and `host-proxy` auto-reattach. Added 3-stage W4A16 `HMMA` prefill (`3x` faster at `B=512`) and R620 live clock control.
6. **Stage 5 (done, `v0.6.0`–`v0.8.0`):** MpFA QK4V8 WHT-16 Global KV (`4` active + `3` prefix slots + DDR5 spill) and Zero Entropy Spec (`ZE`). Added `Q_TILE=8` Shared-KV FA2, FlashDecoding Split-K, `gridDim.z` Split-K prefill (`1,245 tok/s`), and coalesced 128-byte W4A16 epilogue.
7. **Stage 6 (done, `v0.9.0`):** GA102-native **`B=16` Bayes-Optimal Adaptive Tree** and Host Suffix Grafting. Added `blockIdx.z`-tiled FP32-acc `Nvfp4GemmN64` for un-normed layer-49 `DF_TAPS` and `8`-split SWA `GqaVerSplitk`.
8. **Stage 7 (done, `v0.10.0`–`v0.10.1`):** Multi-stream RTX 3090 tuning with chunked non-blocking text admission, `par4` + Ring-0 ViT, and GA102 TGP power-limit IPC. Added DDR5 prefix ancestor superseding, warm buffer pooling, 2-slot `7 MiB` ping-pong `ivshmem` park/reload, batched DFlash-2 DMA, slot `1..3` suffix grafting, and unique `tool_call_id` generation.
9. **Stage 8 (done, `v0.10.2`–`v0.11.0`):** Split-K multi-batch attention, GA102 `B0` prefill pacing, SRPT `<8K` scheduling, and `16K` default `max_tokens`. Added Ring-0 `top_k`/`top_p`/`min_p`, GPU penalty table (`k_gl_pen_update`), Muse 1.5 template parity, and `ThinkLoopGuard` + content/quasi-periodic loop guard.
10. **Stage 9 (done, `v0.12.0`–`v0.13.0`):** Paired-32/paired-30 single-submit MB-DF16 LM-head and draft phases, plus zero-copy multi-lane DFlash-2 commit. Added 4th VRAM prefix slot on 24 GiB cards, clean DDR5 prefix mirrors, non-blocking THP-gated pre-faulted park pool, and Tier-2 shared system-prefix pinning.
11. **Stage 10 (done, `v0.14.0`–`v0.14.2`):** `k_gl_nvfp4_gemm_mb64` (`CHGLKERN` v11) for `L=3..4` verify, `B=32` W4A16 verify for `L=2`, and 2-submit chained `step_gl_mb_df16`. Added low-CPU `wait_reply` backoff, pre-decode prefix checkpoint protection, `[prefix-miss]` diagnostics, and `B=384` interleaved prefill chunk cap.
12. **Stage 11 (done, `v0.14.3`–`v0.16.0`):** Small and large pre-faulted park pool (`v0.14.3`), batched 5L draft body, fused attention, and 64-row Q2 LM-head (`v0.15.0`, `CHGLKERN` v12). Added single-submit batched commit and single-pass `conv2_proj_pre` (`v0.16.0`, `CHGLKERN` v13, `+8.0%`–`+9.3%` pure `L=4` decode).
13. **Stage 12 (done, `v0.16.1`–`v0.17.0`):** ORAS VRAM-resident admission bypass and SLOWeave monotone `B0` prefill chunking (`v0.16.1`, `host-proxy` only). Added RheoSampling coupled Gumbel-Max tree scoring and DScale + CoRe-Draft `B=32` DVL verify packing for `L=3..4` (`v0.17.0`, `CHGLKERN` v14).
14. **Stage 13 (done, `v0.18.0`–`v0.18.1`):** Fixed `SCALAR_MB_DF_BODY_B` for `L=3..4` DVL-32 drafting (`+29%` `concurrent4`, `+11%` `4way`). Added queue-aware Tier-3 VRAM prefix pinning and short post-decode eviction guard (`v0.18.1`, `-50%` `sim8` parks).
15. **Stage 14 (done, `v0.19.0`):** Removed `HybridPfDec` after RTX 3090 measurement, cut `B0_MAX_FAST_PREEMPTS` (`16 -> 3`), and tuned ORAS (`3` bypasses, `60 s` wait). Added DForkTree off-spine tree calibration and `float2` prefill GEMM epilogue (`CHGLKERN` v16).
16. **Stage 15 (done, `v0.20.0`):** Added delta-only DDR5 prefix parking (`-69%` DMA bytes), LightSpec `B=32/48/64` DVL (`266.6 tok/s` `4way`), and DForkTree session PMI (`191.6 tok/s` `think-200`).
17. **Stage 16 (done, `v0.21.0`):** Added zero-copy shared-base delta DDR5 storage (`Arc<Vec<u8>>`), restored FP32 `GATE_UP_OUT`, and tuned `ORAS_MAX_BYPASS=1`. Refined DForkTree session PMI (`cnt>=2`, `0.20`/`0.40`, no `-0.48` penalty, `CHGLKERN` v18).
18. **Stage 17 (done, `v0.22.0`):** Shipped 2-stage `BK=64` 100% `cp.async` GEMMs and `Split-K=3` `w_o`/`w_down` into `GATE_UP_OUT` (`CHGLKERN` v19). Added W4A16 `dfh.fc` with row-`amax` scaling, 2-stage `49,152 B` GQA KV pipelines, 2-CTA/SM FP16 `df_window_gqa`, and top-32 greedy rescore. Added truncated-geometric `LightSpec`, trimmed DVL draft Q2/selector, and multi-segment zero-copy delta DDR5 with a 3-class park pool. Added fused Glimmer final-chunk prefill+sample, an ORAS pinned-system fix, and off-thread drafter/PMI prep.
19. **Stage 18 (done, `v0.23.0`–`v0.23.1`):** Fixed 8-stream `df2_acc` regression (`#35`) and Glimmer 1.5 sampling truncation (`#34`). Removed the `L=1` solo cooldown cap, wired Session PMI + per-lane host suffix grafting into `step_gl_mb_df16` (`k_gl_df_select_walk`), implemented `top_k`/`min_p`/`top_p` truncation in `sample1`/`sample2`, and lowered default `CHAOS_MAX_THINKING_TOKENS` to `8192`. Upgraded `dfh.fc` to per-tap-layer `amax` W4A16 `Split-K=5` (full 10-bit FP16 precision per tap layer without layer-49 underflow at full W4A16 speed) and added truncated-nucleus coupled ZE Gumbel top-16 draft selection (`mode=2`) in `k_gl_lm_head_rescore_nvfp4` (`CHGLKERN` v21).

## License

Clean-room MITNC-1.1 source code only. Do not commit NVIDIA firmware (`gsp_ga10x.bin`, `booter_*.bin`), compiled `.cubin` blobs, or model weights.

> **Contributing:** Development happens on [git.exil.es](https://git.exil.es) (GitHub is a mirror). If you want to contribute to this project, email **florian.berthold@sub-net.at** to request a `git.exil.es` account.

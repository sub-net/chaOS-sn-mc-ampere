---
title: "chaOS-sn-mc-ampere (GA102)"
summary: "Bare-metal Ring-0 Rust inference module for Meta Muse-Glimmer-1.5-30B-NVFP4 on NVIDIA Ampere GA102 (RTX 3090 / RTX 3080)."
nav_group: "GPU Inference"
nav_order: 20
tags: ["chaos", "ampere", "ga102", "rtx-3090", "rtx-3080", "llm", "nvfp4"]
slug: "ampere"
---

# chaOS-sn-mc-ampere (GA102)

Bare-metal Ring-0 Rust inference engine for **Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (`block_size=16`)** on **NVIDIA Ampere (`GA102`: RTX 3090 `24 GiB` target, RTX 3080 `10 GiB` bring-up)** via [chaOS](/chaos/overview). No Linux guest OS, no NVIDIA kernel module inside the VM, no CUDA runtime, and no Python at serving time.

Source repository: [git.exil.es/chaos/chaOS-sn-mc-ampere](https://git.exil.es/chaos/chaOS-sn-mc-ampere) (MITNC-1.1 clean-room source; no firmware, cubins, or model weights committed).

## RTX 3090 (`24 GiB`) Memory Budget (`CHGL4NV4` v1)

| Component | VRAM | Notes |
| :--- | ---: | :--- |
| Text + DFlash-2 NVFP4 weights | `16.34 GiB` | Shared `CHGL4NV4` v1 format with Blackwell |
| 50-layer ViT (optional) | `1.62 GiB` | `0 GiB` for text-only |
| Basalt Q2 LM head + scratch + Tree KV | `0.77 GiB` | `401 MiB` Q2 proxy + `384 MiB` scratch + `1.4 MiB` tree KV |
| KV cache (`128K`, 1 slot, MpFA QK4V8) | `~0.83 GiB` | `78 MiB` SWA + `711 MiB` Global QK4V8 + `40 MiB` DF2 ring |
| GSP-RM + QMD + MMU overhead | `~0.80 GiB` | R620 GMCAPI / SEC2 WPR2 |
| **Total (full stack)** | **`~20.4 GiB`** | Fits `4` active slots + `4` VRAM prefix slots + DDR5 spill |

For `10 GiB` RTX 3080 bring-up, slice a 52-layer `CHGL4NV4` file to 16 layers (`~5.5 GiB`) with `tools/slice_glimmer_10g.py`.

## Driver and Kernel Architecture (`v0.23.1`)

- **`chaos-drv-ga102`:** BAR0 PRAMIN VRAM window, `FWSEC-FRTS`, SEC2 booters, R620/R580 GSP-RM, 5-level MMU V2, CE `0xC7B5`, Compute `0xC7C0` QMD v3.0, GR0 `0xC797`, Speed-Select probe, and RUSD telemetry (`28/28` unit tests passing).
- **`kernels/glimmer_sm86.cu`:** `57/57` zero-spill `sm_86` kernels (`CHGLKERN` v21, `1,762,816 B`, `0` stack, `0` spills, `0` `CALL.ABS`, smem `<= 49,152 B`). Includes W4A16 `Split-K=5` `dfh.fc`, coupled ZE Gumbel top-16 selection, and `B=16` Bayes-Optimal Adaptive Tree with Session PMI and host suffix grafting.

## Measured RTX 3090 Silicon Results (`v0.16.1`-`v0.20.0`)

Measured on an ASUS RTX 3090 (`24 GiB`, GSP `620.85.02`, `375 W` TGP, `mclk+1800` / `gpc+195`):

| Metric | Measured Value |
| :--- | ---: |
| Cold boot to `ShmLayout READY` | `7.20 s` (`6,938` `sm_86` QMDs, `0.06 s` hot reattach) |
| Resident VRAM (`v0.16.0`) | `23,862 / 24,576 MiB` (`714 MiB` free), `4` active + `4` prefix slots |
| Prefill (`4K` / `16K` idle) | `1,250.1-1,252.3` / `1,262.9-1,269.0 tok/s` |
| Single-stream decode (`80` / `200` tok think) | `175.8` / `191.6 tok/s` (`temp=0`, `df2=6.53`) |
| Pure `L=4` decode (`concurrent4` / `4way`) | `187.0` / `266.6 tok/s` |
| Prefix cache hit (`6,191/6,192` tok) | `24.9 ms` TTFT (`108.9 ms` on `99.7%` thinking-stripped follow-up) |
| 8-stream multi-turn (10 min) | `80/80` ok, `0` errors, `190.1 tok/s` GPU p50 |

## Runtime Control & Smoke Test

`host-proxy` exposes `GET/POST /v1/admin/clocks` and `GET/POST /v1/admin/power` (accepts `150..=600 W` and rejects out-of-range values with HTTP 400). Set `HOST_PROXY_ADMIN_TOKEN` to require constant-time bearer auth. Without a token, admin routes accept loopback peers only. `POST /v1/admin/clocks` defaults `probe_only` to `true`.

See [Ampere Operations, Security, and Tuning](/chaos/ampere-operations) for `ga102-initrd.tar` staging, RTX 3080 `10 GiB` slicing, and runtime environment variables.

```bash
cargo test --locked
bash ./scripts/run-qemu-pvh.sh
```

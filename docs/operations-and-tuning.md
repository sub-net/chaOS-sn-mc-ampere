---
title: "Ampere Operations, Security, and Tuning"
summary: "Firmware initrd staging, RTX 3080 10 GiB slicing, hardened admin hardware routes, and runtime environment variables for chaOS-sn-mc-ampere."
nav_group: "GPU Inference"
nav_order: 25
tags: ["chaos", "ampere", "ga102", "security", "admin-routes", "tuning"]
slug: "ampere-operations"
---

# Ampere Operations, Security, and Tuning

This guide covers firmware staging, model slicing, hardened admin HTTP routes, and runtime environment variables in `chaOS-sn-mc-ampere`.

## Firmware Initrd Staging (`ga102-initrd.tar`)

Extract local NVIDIA GA102 firmware blobs and pack `ga102-initrd.tar` with `tools/extract_ga102_fw.py`. It delegates archive checks and packing to `tools/stage_ga102_initrd.py`.

```bash
python3 tools/extract_ga102_fw.py \
  --open-gpu-dir /path/to/open-gpu-kernel-modules \
  --firmware-dir /lib/firmware/nvidia/580.95.05 \
  --extract-dir /var/lib/chaos/fw \
  --kernels glimmer_sm86_kernels.bin \
  --out /var/lib/chaos/ga102-initrd.tar
```

Both tools support `--self-test` for synthetic checks without proprietary files. `stage_ga102_initrd.py` accepts `--gsp`, `--bootloader`, `--bootloader-desc`, `--booter-load`, `--booter-unload`, `--ucodes`, `--kernels`, and `--out`.

## RTX 3080 (`10 GiB`) Slicing

Full 52-layer `CHGL4NV4` images target `24 GiB` RTX 3090 cards. For `10 GiB` RTX 3080 bring-up, slice the file down to `16` decoder layers (`~5.5 GiB`):

```bash
python3 tools/slice_glimmer_10g.py \
  --in /var/lib/chaos/models/muse-glimmer-1.5-30b-nvfp4-df2.chaosbin \
  --out /var/lib/chaos/models/muse-glimmer-16l-10g.chaosbin \
  --layers 16
```

Run `python3 tools/slice_glimmer_10g.py --self-test` to check round-trip slicing without model weights.

## Hardened Admin Hardware Routes

Commit `398e43e` hardens the live hardware control routes inside `crates/host-proxy/src/server.rs`:

- **Authentication:** Set `HOST_PROXY_ADMIN_TOKEN` to require `Authorization: Bearer <token>` on every `/v1/admin/*` route. Token checks use `constant_time_eq`.
- **Loopback fallback:** When `HOST_PROXY_ADMIN_TOKEN` is unset, `host-proxy` rejects non-loopback peers and logs that admin endpoints are loopback-only.
- **Probe-only clock default:** `POST /v1/admin/clocks` reads `gpc_offset_mhz`, `mclk_offset_mhz`, and `probe_only`. `probe_only` defaults to `true`, so callers must pass `"probe_only": false` explicitly to apply offsets.
- **Power limit bounds:** `POST /v1/admin/power` requires integer `power_limit_w` in the inclusive range `150..=600`. Values outside that range fail validation.

```bash
# Probe a clock offset without applying it (requires loopback or bearer token)
curl -sS -X POST http://127.0.0.1:8010/v1/admin/clocks \
  -H 'Content-Type: application/json' \
  -d '{"gpc_offset_mhz": 25}'
```

Do not put `HOST_PROXY_ADMIN_TOKEN` on process argv. Supply it through a systemd `EnvironmentFile` or secret manager.

## Runtime Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HOST_PROXY_ADMIN_TOKEN` | unset | Bearer token protecting `/v1/admin/*` routes |
| `CHAOS_DEFAULT_TEMP` | model default | Default sampling temperature (`0.0..=10.0`) |
| `CHAOS_DEFAULT_TOP_P` | model default | Default nucleus threshold (`1e-4..=1.0`) |
| `CHAOS_DEFAULT_TOP_K` | model default | Default top-k cutoff |
| `CHAOS_DEFAULT_MIN_P` | `0.0` | Default min-p cutoff (`0.0..=1.0`) |
| `CHAOS_PRESENCE_PENALTY` | `0.0` | Presence penalty (`-2.0..=2.0`) |
| `CHAOS_FREQUENCY_PENALTY` | `0.0` | Frequency penalty (`-2.0..=2.0`) |
| `CHAOS_MAX_GEN_TOKENS` | `65536` | Hard cap on generated tokens (clamped `1..=131072`) |
| `CHAOS_DEFAULT_MAX_TOKENS` | `16384` | Default request token cap |
| `CHAOS_MAX_THINKING_TOKENS` | `8192` | Thinking token budget cap |
| `CHAOS_HOST_DRAFT` | `true` | Host suffix drafting (set `0` or `false` to disable) |
| `CHAOS_LOOP_GUARD` | `true` | Repetition-loop guard (set `0`, `false`, or `off` to disable) |

## Related Pages

- [chaOS-sn-mc-ampere (GA102)](/chaos/ampere)
- [PCIe, DMA, and GPU Driver Stack](/chaos/gpu-driver-stack)
- [chaos-llm-bench](/chaos/llm-bench)

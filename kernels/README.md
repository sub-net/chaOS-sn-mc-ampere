# Ampere `sm_86` Kernels

Clean-room MITNC-1.1 CUDA C++ / inline PTX kernels targeting **NVIDIA Ampere (`GA102`, `sm_86`)** for Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (`block_size=16`).

## Porting Rules from `glimmer_sm120a.cu`

1. Replace Blackwell-only FP4/FP8 conversion helpers (`cvt.rn.f16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2`) with `sm_86` bit-ALU unpack to `half2`.
2. Replace `OMMA.SF.16864` (W4A4) GEMMs with W4A16 `HMMA.16816` (`mma.sync.aligned.m16n8k16`) using in-register NVFP4 dequantization.
3. Drop activation-quantization kernels (`k_gl_quant_nvfp4`, `k_gl_swiglu_quant_nvfp4`) and strip `griddepcontrol.wait` (QMD v3.0 uses dependent chaining and `MEMBAR`).
4. Keep the 5-layer DFlash-2 KV ring in BF16 (`40 MiB/slot`) to eliminate software FP8 packing on `sm_86`.
5. Keep `CHGL4NV4` v1 weights unchanged so RTX 3090 runs the exact same packed `.chaosbin` as Blackwell.

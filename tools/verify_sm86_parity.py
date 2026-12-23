#!/usr/bin/env python3
"""Live GA102 (RTX 3080 / RTX 3090) numerical parity & micro-benchmark harness for glimmer_sm86.cubin.

Uses only stdlib ctypes + libcuda.so.1 + numpy (zero PyTorch/CuPy dependency).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import time
import numpy as np

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)


def e4m3_byte_to_f64(b: int) -> float:
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0xF
    mant = b & 0x7
    if exp == 0xF and mant == 0x7:
        return math.nan
    if exp == 0:
        return sign * (mant / 512.0)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


E4M3_LUT = np.array([e4m3_byte_to_f64(i) for i in range(256)], dtype=np.float64)


def dequant_nvfp4(data_u8: np.ndarray, scales_u8: np.ndarray, s2: np.ndarray | float) -> np.ndarray:
    rows, k_half = data_u8.shape
    lo = E2M1_LUT[data_u8 & 0xF]
    hi = E2M1_LUT[(data_u8 >> 4) & 0xF]
    vals = np.stack([lo, hi], axis=-1).reshape(rows, k_half * 2 // 16, 16)
    sc = E4M3_LUT[scales_u8 & 0x7F]
    if np.ndim(s2) == 1:
        sc = sc * s2[:, None]
    else:
        sc = sc * float(s2)
    return (vals * sc[:, :, None]).reshape(rows, k_half * 2)


def dequant_mxfp8(data_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    rows, k = data_u8.shape
    vals = E4M3_LUT[data_u8].reshape(rows, k // 32, 32)
    sc = np.where(scales_u8 == 0, 0.0, np.ldexp(1.0, scales_u8.astype(np.int32) - 127))
    return (vals * sc[:, :, None]).reshape(rows, k)


class CudaDriver:
    def __init__(self, device_index: int = 0):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self._chk(self.lib.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._chk(self.lib.cuDeviceGet(ctypes.byref(dev), device_index), "cuDeviceGet")
        name = ctypes.create_string_buffer(256)
        self._chk(self.lib.cuDeviceGetName(name, 256, dev), "cuDeviceGetName")
        self.device_name = name.value.decode()
        self.ctx = ctypes.c_void_p()
        self._chk(self.lib.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate")
        self.mod = ctypes.c_void_p()

    def _chk(self, rc: int, op: str):
        if rc != 0:
            raise RuntimeError(f"{op} failed with CUDA error {rc}")

    def load_cubin(self, path: str):
        self._chk(self.lib.cuModuleLoad(ctypes.byref(self.mod), path.encode()), "cuModuleLoad")

    def func(self, name: str) -> ctypes.c_void_p:
        f = ctypes.c_void_p()
        self._chk(self.lib.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()), f"cuModuleGetFunction({name})")
        # Match Ring-0 GA102 QmdV3 uniform 100 KiB SMEM carveout (CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9)
        self.lib.cuFuncSetAttribute(f, ctypes.c_int(9), ctypes.c_int(100))
        return f

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        p = ctypes.c_uint64()
        self._chk(self.lib.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(max(nbytes, 16))), "cuMemAlloc")
        return p

    def free(self, ptr: ctypes.c_uint64):
        self._chk(self.lib.cuMemFree_v2(ptr), "cuMemFree")

    def htod(self, dst: ctypes.c_uint64, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        self._chk(
            self.lib.cuMemcpyHtoD_v2(dst, ctypes.c_void_p(arr.ctypes.data), ctypes.c_size_t(arr.nbytes)),
            "cuMemcpyHtoD",
        )

    def dtoh(self, dst: np.ndarray, src: ctypes.c_uint64):
        self._chk(
            self.lib.cuMemcpyDtoH_v2(ctypes.c_void_p(dst.ctypes.data), src, ctypes.c_size_t(dst.nbytes)),
            "cuMemcpyDtoH",
        )

    def launch(self, fn, grid, block, args, smem: int = 0):
        c_args = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._chk(
            self.lib.cuLaunchKernel(
                fn,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                smem, None, c_args, None,
            ),
            "cuLaunchKernel",
        )

    def sync(self):
        self._chk(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubin", required=True)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    cu = CudaDriver(args.device)
    cu.load_cubin(args.cubin)
    print(f"[parity] GPU: {cu.device_name}")

    rng = np.random.default_rng(42)

    # 1. Test k_gl_quant_nvfp4 + all 4 W4A4 NVFP4 GEMMs + W4A16 GEMM
    M, N, K = 16, 256, 512
    x_f32 = rng.standard_normal((M, K)).astype(np.float32) * 1.5
    w_data = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    w_scales = rng.integers(8, 0x58, size=(N, K // 16), dtype=np.uint8)
    w_s2 = np.float32(0.125)
    batch_arr = np.array([M], dtype=np.uint32)

    d_xf = cu.alloc(x_f32.nbytes)
    d_xd = cu.alloc(M * (K // 2))
    d_xs = cu.alloc(M * (K // 16))
    d_xs2 = cu.alloc(M * 4)
    d_wd = cu.alloc(w_data.nbytes)
    d_ws = cu.alloc(w_scales.nbytes)
    d_b = cu.alloc(4)
    d_out = cu.alloc(M * N * 4)

    cu.htod(d_xf, x_f32)
    cu.htod(d_wd, w_data)
    cu.htod(d_ws, w_scales)
    cu.htod(d_b, batch_arr)

    # Quantize x_f32 on GPU
    cu.launch(
        cu.func("k_gl_quant_nvfp4"),
        (M, 1, 1), (256, 1, 1),
        [d_xd, d_xs, d_xs2, d_xf, d_b, ctypes.c_uint32(K), ctypes.c_uint32(K)],
    )
    cu.sync()

    xd_h = np.empty((M, K // 2), dtype=np.uint8)
    xs_h = np.empty((M, K // 16), dtype=np.uint8)
    xs2_h = np.empty((M,), dtype=np.float32)
    cu.dtoh(xd_h, d_xd)
    cu.dtoh(xs_h, d_xs)
    cu.dtoh(xs2_h, d_xs2)

    xq_f64 = dequant_nvfp4(xd_h, xs_h, xs2_h)
    wq_f64 = dequant_nvfp4(w_data, w_scales, float(w_s2))
    q_rel = np.linalg.norm(xq_f64 - x_f32) / np.linalg.norm(x_f32)
    print(f"[parity] k_gl_quant_nvfp4 rel_l2={q_rel:.5f} (expect ~0.12 for E2M1)")
    assert q_rel < 0.20

    ref_w4a4 = xq_f64 @ wq_f64.T
    ref_w4a16 = x_f32.astype(np.float64) @ wq_f64.T

    for kname, grid, block in [
        ("k_gl_nvfp4_gemm_n32", (N // 32, 1, 1), (128, 1, 1)),
        ("k_gl_nvfp4_gemm_n64", (N // 64, 1, 1), (256, 1, 1)),
        ("k_gl_nvfp4_gemm_n16", (N // 16, 1, 1), (128, 1, 1)),
    ]:
        cu.launch(
            cu.func(kname), grid, block,
            [d_out, d_xd, d_xs, d_xs2, d_wd, d_ws, d_b, ctypes.c_uint32(N), ctypes.c_uint32(K), ctypes.c_float(float(w_s2)), ctypes.c_uint32(N)],
        )
        cu.sync()
        got = np.empty((M, N), dtype=np.float32)
        cu.dtoh(got, d_out)
        max_err = float(np.max(np.abs(got - ref_w4a4)))
        rel_err = float(np.linalg.norm(got - ref_w4a4) / np.linalg.norm(ref_w4a4))
        print(f"[parity] {kname:26s} max_abs={max_err:.2e} rel_l2={rel_err:.2e}")
        assert max_err < 1e-3, f"{kname} mismatch: max_err={max_err}"

    # W4A16 prefill GEMM (k_gl_nvfp4_gemm_pf: both x_f32 and pre-scaled x_f16 via bit 31!)
    xf16_pf = (x_f32 * 0.25).astype(np.float16)
    d_xf16_pf = cu.alloc(xf16_pf.nbytes)
    cu.htod(d_xf16_pf, xf16_pf)
    for label, x_ptr, stride_arg in [
        ("k_gl_nvfp4_gemm_pf (f32)", d_xf, N),
        ("k_gl_nvfp4_gemm_pf (f16)", d_xf16_pf, N | 0x80000000),
    ]:
        cu.launch(
            cu.func("k_gl_nvfp4_gemm_pf"), ((N + 127) // 128, (M + 127) // 128, 1), (256, 1, 1),
            [d_out, x_ptr, ctypes.c_uint64(0), ctypes.c_uint64(0), d_wd, d_ws, d_b,
             ctypes.c_uint32(N), ctypes.c_uint32(K), ctypes.c_float(float(w_s2)), ctypes.c_uint32(stride_arg)],
        )
        cu.sync()
        got = np.empty((M, N), dtype=np.float32)
        cu.dtoh(got, d_out)
        max_err = float(np.max(np.abs(got - ref_w4a16)))
        rel_err = float(np.linalg.norm(got - ref_w4a16) / np.linalg.norm(ref_w4a16))
        print(f"[parity] {label:26s} max_abs={max_err:.2e} rel_l2={rel_err:.2e}")
        assert rel_err < 5e-3, f"{label} mismatch: rel_err={rel_err}"
    cu.free(d_xf16_pf)

    # W4A16 B=16 (x_f32, pre-scaled x_f16 via bit 31, and Split-K=2 via gridDim.y=2)
    cu.launch(
        cu.func("k_gl_nvfp4_w4a16_gemm_b16"), ((N + 63) // 64, 1, 1), (256, 1, 1),
        [d_out, d_xf, d_wd, d_ws, d_b, ctypes.c_uint32(N), ctypes.c_uint32(K), ctypes.c_float(float(w_s2)), ctypes.c_uint32(N)],
    )
    cu.sync()
    got = np.empty((M, N), dtype=np.float32)
    cu.dtoh(got, d_out)
    max_err = float(np.max(np.abs(got - ref_w4a16)))
    rel_err = float(np.linalg.norm(got - ref_w4a16) / np.linalg.norm(ref_w4a16))
    print(f"[parity] {'k_gl_nvfp4_w4a16_gemm_b16':26s} max_abs={max_err:.2e} rel_l2={rel_err:.2e}")
    assert rel_err < 5e-3

    # W4A16 B=16 x_f16 + Split-K=2 parity
    xf16_h = (x_f32 * 0.25).astype(np.float16)
    d_xf16 = cu.alloc(xf16_h.nbytes)
    d_out_sk2 = cu.alloc(2 * 16 * N * 4)
    cu.htod(d_xf16, xf16_h)
    cu.launch(
        cu.func("k_gl_nvfp4_w4a16_gemm_b16"), ((N + 63) // 64, 2, 1), (256, 1, 1),
        [d_out_sk2, d_xf16, d_wd, d_ws, d_b, ctypes.c_uint32(N), ctypes.c_uint32(K),
         ctypes.c_float(float(w_s2)), ctypes.c_uint32(N | 0x80000000)],
    )
    cu.sync()
    got_sk2 = np.empty((2, 16, N), dtype=np.float32)
    cu.dtoh(got_sk2, d_out_sk2)
    got_sum = got_sk2[0, :M, :] + got_sk2[1, :M, :]
    rel_f16_sk2 = float(np.linalg.norm(got_sum - ref_w4a16) / np.linalg.norm(ref_w4a16))
    print(f"[parity] {'w4a16_b16 (x_f16+SplitK2)':26s} rel_l2={rel_f16_sk2:.2e}")
    assert rel_f16_sk2 < 5e-3, f"w4a16 x_f16+SplitK2 mismatch: {rel_f16_sk2}"
    cu.free(d_xf16); cu.free(d_out_sk2)

    # W4A16 B=32 (Verify32 Bilinear Lattice Draft Tree: x_f32 + x_f16 + Split-K=2)
    M32 = 32
    x32_f32 = rng.standard_normal((M32, K)).astype(np.float32) * 1.5
    x32_f16 = (x32_f32 * 0.25).astype(np.float16)
    ref_w4a16_32 = x32_f32.astype(np.float64) @ wq_f64.T
    d_x32 = cu.alloc(x32_f32.nbytes); cu.htod(d_x32, x32_f32)
    d_x32_16 = cu.alloc(x32_f16.nbytes); cu.htod(d_x32_16, x32_f16)
    d_b32 = cu.alloc(4); cu.htod(d_b32, np.array([M32], dtype=np.uint32))
    d_o32 = cu.alloc(2 * M32 * N * 4)
    cu.launch(
        cu.func("k_gl_nvfp4_w4a16_gemm_b16"), ((N + 63) // 64, 1, 1), (256, 1, 1),
        [d_o32, d_x32, d_wd, d_ws, d_b32, ctypes.c_uint32(N), ctypes.c_uint32(K),
         ctypes.c_float(float(w_s2)), ctypes.c_uint32(N)],
    )
    cu.sync()
    got32 = np.empty((M32, N), dtype=np.float32); cu.dtoh(got32, d_o32)
    rel32_f32 = float(np.linalg.norm(got32 - ref_w4a16_32) / np.linalg.norm(ref_w4a16_32))
    cu.launch(
        cu.func("k_gl_nvfp4_w4a16_gemm_b16"), ((N + 63) // 64, 2, 1), (256, 1, 1),
        [d_o32, d_x32_16, d_wd, d_ws, d_b32, ctypes.c_uint32(N), ctypes.c_uint32(K),
         ctypes.c_float(float(w_s2)), ctypes.c_uint32(N | 0x80000000)],
    )
    cu.sync()
    got32_sk2 = np.empty((2, M32, N), dtype=np.float32); cu.dtoh(got32_sk2, d_o32)
    rel32_f16 = float(np.linalg.norm((got32_sk2[0] + got32_sk2[1]) - ref_w4a16_32) / np.linalg.norm(ref_w4a16_32))
    print(f"[parity] {'w4a16_b32 (f32 / f16+sk2)':26s} rel_l2={rel32_f32:.2e} / {rel32_f16:.2e} (B=32 tree GEMM OK)")
    assert rel32_f32 < 5e-3 and rel32_f16 < 5e-3, f"w4a16_b32 mismatch: f32={rel32_f32}, f16={rel32_f16}"
    for p in (d_x32, d_x32_16, d_b32, d_o32):
        cu.free(p)

    # 2. Test ViT MXFP8 quant + GEMM (k_gl_vis_quant_mxfp8 + k_gl_vis_mxfp8_gemm)
    VM, VN, VK = 64, 128, 256
    vx = rng.standard_normal((VM, VK)).astype(np.float32) * 1.2
    vw_d = rng.integers(0, 0x7E, size=(VN, VK), dtype=np.uint8)
    # Random valid E4M3FN bytes (avoid 0x7F/0xFF)
    vw_d = np.where((vw_d & 0x7F) == 0x7F, 0x7E, vw_d).astype(np.uint8)
    vw_s = rng.integers(123, 131, size=(VN, VK // 32), dtype=np.uint8)
    vbias = rng.standard_normal((VN,)).astype(np.float32) * 0.1
    vb = np.array([VM], dtype=np.uint32)

    d_vxf = cu.alloc(vx.nbytes)
    d_vxd = cu.alloc(VM * VK)
    d_vxs = cu.alloc(VM * (VK // 32))
    d_vwd = cu.alloc(vw_d.nbytes)
    d_vws = cu.alloc(vw_s.nbytes)
    d_vbias = cu.alloc(vbias.nbytes)
    d_vb = cu.alloc(4)
    d_vout = cu.alloc(VM * VN * 4)
    cu.htod(d_vxf, vx)
    cu.htod(d_vwd, vw_d)
    cu.htod(d_vws, vw_s)
    cu.htod(d_vbias, vbias)
    cu.htod(d_vb, vb)

    cu.launch(
        cu.func("k_gl_vis_quant_mxfp8"),
        ((VK + 127) // 128, VM, 1), (128, 1, 1),
        [d_vxd, d_vxs, d_vxf, d_vb, ctypes.c_uint32(VK), ctypes.c_uint32(0)],
    )
    cu.sync()
    vxd_h = np.empty((VM, VK), dtype=np.uint8)
    vxs_h = np.empty((VM, VK // 32), dtype=np.uint8)
    cu.dtoh(vxd_h, d_vxd)
    cu.dtoh(vxs_h, d_vxs)
    ref_vis = dequant_mxfp8(vxd_h, vxs_h) @ dequant_mxfp8(vw_d, vw_s).T + vbias[None, :]

    cu.launch(
        cu.func("k_gl_vis_mxfp8_gemm"),
        ((VN + 63) // 64, (VM + 63) // 64, 1), (256, 1, 1),
        [d_vout, d_vxd, d_vxs, d_vwd, d_vws, d_vbias, d_vb, ctypes.c_uint32(VN), ctypes.c_uint32(VK)],
    )
    cu.sync()
    vgot = np.empty((VM, VN), dtype=np.float32)
    cu.dtoh(vgot, d_vout)
    vmax = float(np.max(np.abs(vgot - ref_vis)))
    vrel = float(np.linalg.norm(vgot - ref_vis) / np.linalg.norm(ref_vis))
    print(f"[parity] {'k_gl_vis_mxfp8_gemm':26s} max_abs={vmax:.2e} rel_l2={vrel:.2e}")
    assert vrel < 1e-3, f"k_gl_vis_mxfp8_gemm mismatch: vrel={vrel}"

    # Free small test buffers
    for p in (d_xf, d_xd, d_xs, d_xs2, d_wd, d_ws, d_b, d_out, d_vxf, d_vxd, d_vxs, d_vwd, d_vws, d_vbias, d_vb, d_vout):
        cu.free(p)

    # 2b. Verify k_gl_nvfp4_matvec (B=1 decode) parity
    MN, MK = 512, 1024
    mx_f = rng.standard_normal((1, MK)).astype(np.float32) * 0.5
    mw_d = rng.integers(0, 256, size=(MN, MK // 2), dtype=np.uint8)
    mw_s = rng.integers(0x28, 0x48, size=(MN, MK // 16), dtype=np.uint8)
    mw_s2 = np.float32(0.125)
    mb1 = np.array([1], dtype=np.uint32)
    dm_xf, dm_wd, dm_ws, dm_b1, dm_out = (
        cu.alloc(mx_f.nbytes), cu.alloc(mw_d.nbytes), cu.alloc(mw_s.nbytes), cu.alloc(4), cu.alloc(MN * 4)
    )
    cu.htod(dm_xf, mx_f); cu.htod(dm_wd, mw_d); cu.htod(dm_ws, mw_s); cu.htod(dm_b1, mb1)
    cu.launch(
        cu.func("k_gl_nvfp4_matvec"), (MN // 8, 1, 1), (256, 1, 1),
        [dm_out, dm_xf, dm_wd, dm_ws, dm_b1, ctypes.c_uint32(MN), ctypes.c_uint32(MK), ctypes.c_float(float(mw_s2)), ctypes.c_uint32(MN)],
    )
    cu.sync()
    mgot = np.empty((1, MN), dtype=np.float32)
    cu.dtoh(mgot, dm_out)
    mref = mx_f.astype(np.float64) @ dequant_nvfp4(mw_d, mw_s, float(mw_s2)).T
    mmax = float(np.max(np.abs(mgot - mref)))
    mrel = float(np.linalg.norm(mgot - mref) / np.linalg.norm(mref))
    print(f"[parity] {'k_gl_nvfp4_matvec':26s} max_abs={mmax:.2e} rel_l2={mrel:.2e}")
    assert mrel < 1e-3, f"k_gl_nvfp4_matvec mismatch: rel={mrel}"
    for p in (dm_xf, dm_wd, dm_ws, dm_b1, dm_out):
        cu.free(p)

    # 2c. Verify k_gl_post_norm_add_pre_norm (write_h_out=1, H=6656)
    PH = 6656
    res_in = rng.standard_normal((2, PH)).astype(np.float32) * 0.5
    delta_in = rng.standard_normal((2, PH)).astype(np.float32) * 0.3
    w_post = rng.uniform(0.5, 1.5, size=(PH,)).astype(np.float32)
    w_pre = rng.uniform(0.5, 1.5, size=(PH,)).astype(np.float32)
    pb2 = np.array([2], dtype=np.uint32)
    dp_res, dp_h, dp_del, dp_wp, dp_wr, dp_b, dp_d0 = (
        cu.alloc(res_in.nbytes), cu.alloc(res_in.nbytes), cu.alloc(delta_in.nbytes),
        cu.alloc(w_post.nbytes), cu.alloc(w_pre.nbytes), cu.alloc(4), cu.alloc(64)
    )
    cu.htod(dp_res, res_in); cu.htod(dp_del, delta_in); cu.htod(dp_wp, w_post); cu.htod(dp_wr, w_pre); cu.htod(dp_b, pb2)
    cu.launch(
        cu.func("k_gl_post_norm_add_pre_norm"), (2, 1, 1), (1024, 1, 1),
        [dp_res, dp_h, dp_del, dp_wp, dp_wr, dp_b, dp_d0, dp_d0, dp_d0,
         ctypes.c_uint32(PH), ctypes.c_float(1e-8), ctypes.c_float(1e-5),
         ctypes.c_uint32(1), ctypes.c_uint32(1), ctypes.c_uint32(0), ctypes.c_uint32(0)],
    )
    cu.sync()
    got_res = np.empty_like(res_in); got_h = np.empty_like(res_in)
    cu.dtoh(got_res, dp_res); cu.dtoh(got_h, dp_h)
    d64 = delta_in.astype(np.float64)
    r_ref = res_in.astype(np.float64) + d64 / np.sqrt(np.mean(d64 * d64, axis=-1, keepdims=True) + 1e-8) * w_post[None, :]
    h_ref = r_ref / np.sqrt(np.mean(r_ref * r_ref, axis=-1, keepdims=True) + 1e-5) * w_pre[None, :]
    prel = float(np.linalg.norm(got_h - h_ref) / np.linalg.norm(h_ref))
    print(f"[parity] {'k_gl_post_norm_add_pre_norm':26s} rel_l2={prel:.2e}")
    assert prel < 1e-5, f"k_gl_post_norm_add_pre_norm mismatch: rel={prel}"
    for p in (dp_res, dp_h, dp_del, dp_wp, dp_wr, dp_b, dp_d0):
        cu.free(p)

    # 2d. Verify Basalt Q2 INT8 IMMA.16832 LM-head screening (k_gl_quant_nvfp4_to_q2 + k_gl_q2_quant_x + k_gl_lm_head_screen1_q2)
    QV, QH = 1024, 6656
    q_tiles = QV // 32
    q_wd = rng.integers(0, 256, size=(QV, QH // 2), dtype=np.uint8)
    q_ws = rng.integers(0x30, 0x40, size=(QV, QH // 16), dtype=np.uint8)
    q_w_f64 = dequant_nvfp4(q_wd, q_ws, 0.25)
    # Plant a strong matching vector for token 317 so Q2 proxy MUST rank token 317 #1!
    q_x = (q_w_f64[317] + rng.standard_normal(QH) * 0.05).astype(np.float32).reshape(1, QH)
    dq_wd = cu.alloc(q_wd.nbytes); dq_ws = cu.alloc(q_ws.nbytes)
    dq_wq = cu.alloc(q_tiles * (QH // 32) * 32 * 8)  # generous 2b packed
    dq_sc = cu.alloc(q_tiles * (QH // 32) * 32 * 4)
    dq_x = cu.alloc(q_x.nbytes)
    dq_xi = cu.alloc((QH // 32) * 16 * 8 * 4)
    dq_xd = cu.alloc((QH // 32) * 16 * 4)
    dq_xs = cu.alloc((QH // 32) * 16 * 4)
    dq_bad = cu.alloc(16 * 4)
    dq_b1 = cu.alloc(4); dq_invt = cu.alloc(4); dq_seed = cu.alloc(8)
    q_gx = 32
    dq_cval = cu.alloc(16 * q_gx * 2 * 4); dq_cid = cu.alloc(16 * q_gx * 2 * 4)
    cu.htod(dq_wd, q_wd); cu.htod(dq_ws, q_ws); cu.htod(dq_x, q_x)
    cu.htod(dq_b1, np.array([1], dtype=np.uint32))
    cu.htod(dq_invt, np.array([0.0], dtype=np.float32))
    cu.htod(dq_seed, np.array([42], dtype=np.uint64))
    cu.launch(
        cu.func("k_gl_quant_nvfp4_to_q2"), (q_tiles, 1, 1), (256, 1, 1),
        [dq_wq, dq_sc, dq_wd, dq_ws, ctypes.c_float(0.25), ctypes.c_uint32(QV), ctypes.c_uint32(QH), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_q2_quant_x"), (16, 1, 1), (256, 1, 1),
        [dq_xi, dq_xd, dq_xs, dq_bad, dq_x, dq_b1, dq_b1, ctypes.c_uint32(1), ctypes.c_uint32(0), ctypes.c_uint32(QH), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_lm_head_screen1_q2"), (q_gx, 1, 1), (128, 1, 1),
        [dq_cval, dq_cid, dq_xi, dq_xd, dq_xs, dq_wq, dq_sc, dq_b1, dq_invt, dq_seed,
         ctypes.c_float(1.0), ctypes.c_float(0.0), ctypes.c_uint32(1), ctypes.c_uint32(0),
         ctypes.c_uint32(q_tiles), ctypes.c_uint32(q_gx), ctypes.c_uint64(0)],
    )
    cu.sync()
    cval_h = np.empty((q_gx * 2,), dtype=np.float32)
    cid_h = np.empty((q_gx * 2,), dtype=np.uint32)
    cu.dtoh(cval_h, dq_cval); cu.dtoh(cid_h, dq_cid)
    top_idx = int(np.argmax(cval_h))
    top_id = int(cid_h[top_idx])
    print(f"[parity] {'k_gl_lm_head_screen1_q2':26s} planted_id=317 top1_id={top_id} logit={cval_h[top_idx]:.2f} (IMMA.16832 OK)")
    assert top_id == 317, f"Basalt Q2 IMMA screen missed planted token 317: got {top_id}"
    for p in (dq_wd, dq_ws, dq_wq, dq_sc, dq_x, dq_xi, dq_xd, dq_xs, dq_bad, dq_b1, dq_invt, dq_seed, dq_cval, dq_cid):
        cu.free(p)

    # 2e. Verify QK-Norm + NeoX RoPE + BF16 SWA KV & MpFA QK4V8 WHT-16 Global KV
    #     + GQA Decode SplitK + [50] GQA Ver SplitK (Q_TILE=8) + [14] GQA Prefill (Q_TILE=8)
    AB = 16
    qkvg_h = (rng.standard_normal((AB, 8704)) * 0.5).astype(np.float32)
    da_qkvg = cu.alloc(qkvg_h.nbytes)
    da_qrot = cu.alloc(AB * 4096 * 4)
    da_kv = cu.alloc(2048 * 512 * 2)      # SWA: 2048 rows x 1024 B BF16
    da_kv_glb = cu.alloc(2048 * 448)      # Global: 2048 rows x 448 B MpFA QK4V8 + WHT-16
    da_part = cu.alloc(AB * 32 * 32 * 130 * 4)
    da_out_sk = cu.alloc(AB * 4096 * 4)
    da_out_pf = cu.alloc(AB * 4096 * 4)
    da_out_f16 = cu.alloc(AB * 4096 * 2)
    da_out_vsk = cu.alloc(AB * 4096 * 4)
    da_out_vsk16 = cu.alloc(AB * 4096 * 2)
    da_pos = cu.alloc(4); da_b = cu.alloc(4); da_slot = cu.alloc(4)
    cu.htod(da_qkvg, qkvg_h)
    cu.htod(da_pos, np.array([0], dtype=np.uint32))
    cu.htod(da_b, np.array([AB], dtype=np.uint32))
    cu.htod(da_slot, np.array([0], dtype=np.uint32))
    rope_inv_step = float(np.log(500000.0) / 128.0)
    qk_scale = float(3.87 / np.sqrt(128.0))
    # --- SWA (BF16 KV + NeoX RoPE) ---
    cu.launch(
        cu.func("k_gl_qk_norm_rope_cache"), (34, AB, 1), (128, 1, 1),
        [da_qrot, da_kv, da_qkvg, da_pos, da_b, da_slot, ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(1), ctypes.c_uint32(2048), ctypes.c_float(rope_inv_step), ctypes.c_float(1e-5)],
    )
    cu.launch(
        cu.func("k_gl_gqa_decode_splitk"), (32, 4, AB), (128, 1, 1),
        [da_part, da_qrot, da_kv, da_pos, da_b, da_slot, ctypes.c_uint64(0),
         ctypes.c_uint32(1), ctypes.c_uint32(2048), ctypes.c_uint32(4), ctypes.c_float(qk_scale)],
    )
    cu.launch(
        cu.func("k_gl_gqa_reduce_gate"), (32, AB, 1), (128, 1, 1),
        [da_out_sk, da_part, da_qkvg, da_b, ctypes.c_uint32(4), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_gqa_prefill"), (2, (AB + 7) // 8, 1), (256, 1, 1),
        [da_out_pf, da_qrot, da_kv, da_qkvg, da_pos, da_b, da_slot, ctypes.c_uint64(0),
         ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(1), ctypes.c_uint32(2048), ctypes.c_float(qk_scale), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_gqa_prefill"), (2, (AB + 7) // 8, 1), (256, 1, 1),
        [da_out_pf, da_qrot, da_kv, da_qkvg, da_pos, da_b, da_slot, ctypes.c_uint64(0),
         da_out_f16, ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(1), ctypes.c_uint32(2048), ctypes.c_float(qk_scale), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_gqa_ver_splitk"), (2, (AB + 7) // 8, 16), (256, 1, 1),
        [da_part, da_qrot, da_kv, da_pos, da_b, da_slot, ctypes.c_uint64(0),
         ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(16), ctypes.c_uint32(1), ctypes.c_uint32(2048), ctypes.c_float(qk_scale)],
    )
    cu.launch(
        cu.func("k_gl_gqa_reduce_gate"), (32, AB, 1), (128, 1, 1),
        [da_out_vsk, da_part, da_qkvg, da_b, ctypes.c_uint32(16), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_gqa_reduce_gate"), (32, AB, 1), (128, 1, 1),
        [da_out_vsk16, da_part, da_qkvg, da_b, ctypes.c_uint32(16), ctypes.c_uint32(1)],
    )
    cu.sync()
    out_sk = np.empty((AB, 4096), dtype=np.float32)
    out_pf = np.empty((AB, 4096), dtype=np.float32)
    out_f16 = np.empty((AB, 4096), dtype=np.float16)
    out_vsk = np.empty((AB, 4096), dtype=np.float32)
    out_vsk16 = np.empty((AB, 4096), dtype=np.float16)
    cu.dtoh(out_sk, da_out_sk); cu.dtoh(out_pf, da_out_pf); cu.dtoh(out_f16, da_out_f16)
    cu.dtoh(out_vsk, da_out_vsk); cu.dtoh(out_vsk16, da_out_vsk16)
    # Exact FP64 CPU reference for QK-RMSNorm + NeoX RoPE (SWA) & NoPE (Global) + causal GQA (32Q/2KV) + sigmoid gate
    q_raw = qkvg_h[:, :4096].reshape(AB, 32, 128).astype(np.float64)
    k_raw = qkvg_h[:, 4096:4352].reshape(AB, 2, 128).astype(np.float64)
    v_raw = qkvg_h[:, 4352:4608].reshape(AB, 2, 128).astype(np.float64)
    g_raw = qkvg_h[:, 4608:8704].astype(np.float64)
    q_n = q_raw / np.sqrt(np.mean(q_raw * q_raw, axis=-1, keepdims=True) + 1e-5)
    k_n = k_raw / np.sqrt(np.mean(k_raw * k_raw, axis=-1, keepdims=True) + 1e-5)
    freqs = np.power(500000.0, -np.arange(64, dtype=np.float64) / 64.0)
    pos_arr = np.arange(AB, dtype=np.float64)[:, None]
    ang = pos_arr * freqs[None, :]
    cs, sn = np.cos(ang), np.sin(ang)
    def apply_neox(x):
        x0, x1 = x[..., :64], x[..., 64:]
        return np.concatenate([x0 * cs[:, None, :] - x1 * sn[:, None, :], x1 * cs[:, None, :] + x0 * sn[:, None, :]], axis=-1)
    q_r = apply_neox(q_n)
    k_r = apply_neox(k_n)
    def cpu_gqa_ref(qq, kk, vv):
        ref_attn = np.zeros((AB, 32, 128), dtype=np.float64)
        for kv_h in range(2):
            for g_i in range(16):
                qh = kv_h * 16 + g_i
                scores = (qq[:, qh, :] @ kk[:, kv_h, :].T) * qk_scale
                mask = np.triu(np.full((AB, AB), -1e30), k=1)
                probs = np.exp(scores + mask - np.max(scores + mask, axis=-1, keepdims=True))
                probs /= np.sum(probs, axis=-1, keepdims=True)
                ref_attn[:, qh, :] = probs @ vv[:, kv_h, :]
        return ref_attn.reshape(AB, 4096) * (1.0 / (1.0 + np.exp(-g_raw)))
    ref_gated = cpu_gqa_ref(q_r, k_r, v_raw)
    rel_sk = float(np.linalg.norm(out_sk - ref_gated) / np.linalg.norm(ref_gated))
    rel_pf = float(np.linalg.norm(out_pf - ref_gated) / np.linalg.norm(ref_gated))
    rel_pf16 = float(np.linalg.norm(out_f16.astype(np.float32) * 4.0 - ref_gated) / np.linalg.norm(ref_gated))
    rel_vsk = float(np.linalg.norm(out_vsk - ref_gated) / np.linalg.norm(ref_gated))
    rel_vsk16 = float(np.linalg.norm(out_vsk16.astype(np.float32) * 4.0 - ref_gated) / np.linalg.norm(ref_gated))
    print(f"[parity] {'k_gl_gqa_decode_splitk SWA':26s} rel_l2={rel_sk:.2e} (vs FP64 ref)")
    print(f"[parity] {'k_gl_gqa_prefill QT8 SWA':26s} rel_l2={rel_pf:.2e} f16={rel_pf16:.2e} (vs FP64 ref)")
    print(f"[parity] {'k_gl_gqa_ver_splitk SWA16':26s} rel_l2={rel_vsk:.2e} f16={rel_vsk16:.2e} (vs FP64 ref)")
    assert rel_sk < 5e-3 and rel_pf < 5e-3 and rel_pf16 < 5e-3 and rel_vsk < 5e-3 and rel_vsk16 < 5e-3

    # --- Global-NoPE (MpFA QK4V8 + WHT-16, 448 B/row!) ---
    cu.launch(
        cu.func("k_gl_qk_norm_rope_cache"), (34, AB, 1), (128, 1, 1),
        [da_qrot, da_kv_glb, da_qkvg, da_pos, da_b, da_slot, ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(0), ctypes.c_uint32(2048), ctypes.c_float(rope_inv_step), ctypes.c_float(1e-5)],
    )
    cu.launch(
        cu.func("k_gl_gqa_decode_splitk"), (32, 4, AB), (128, 1, 1),
        [da_part, da_qrot, da_kv_glb, da_pos, da_b, da_slot, ctypes.c_uint64(0),
         ctypes.c_uint32(0), ctypes.c_uint32(2048), ctypes.c_uint32(4), ctypes.c_float(qk_scale)],
    )
    cu.launch(
        cu.func("k_gl_gqa_reduce_gate"), (32, AB, 1), (128, 1, 1),
        [da_out_sk, da_part, da_qkvg, da_b, ctypes.c_uint32(4), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_gqa_prefill"), (2, (AB + 7) // 8, 1), (256, 1, 1),
        [da_out_pf, da_qrot, da_kv_glb, da_qkvg, da_pos, da_b, da_slot, ctypes.c_uint64(0),
         ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(0), ctypes.c_uint32(2048), ctypes.c_float(qk_scale), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_gqa_ver_splitk"), (2, (AB + 7) // 8, 32), (256, 1, 1),
        [da_part, da_qrot, da_kv_glb, da_pos, da_b, da_slot, ctypes.c_uint64(0),
         ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(32), ctypes.c_uint32(0), ctypes.c_uint32(2048), ctypes.c_float(qk_scale)],
    )
    cu.launch(
        cu.func("k_gl_gqa_reduce_gate"), (32, AB, 1), (128, 1, 1),
        [da_out_vsk, da_part, da_qkvg, da_b, ctypes.c_uint32(32), ctypes.c_uint32(0)],
    )
    cu.sync()
    cu.dtoh(out_sk, da_out_sk); cu.dtoh(out_pf, da_out_pf); cu.dtoh(out_vsk, da_out_vsk)
    ref_glb = cpu_gqa_ref(q_n, k_n, v_raw)
    rel_g_sk = float(np.linalg.norm(out_sk - ref_glb) / np.linalg.norm(ref_glb))
    rel_g_pf = float(np.linalg.norm(out_pf - ref_glb) / np.linalg.norm(ref_glb))
    rel_g_vsk = float(np.linalg.norm(out_vsk - ref_glb) / np.linalg.norm(ref_glb))
    rel_g_cross = float(np.linalg.norm(out_pf - out_vsk) / np.linalg.norm(out_pf))
    rel_g_sk_vsk = float(np.linalg.norm(out_sk - out_vsk) / np.linalg.norm(out_sk))
    print(f"[parity] {'Global MpFA QK4V8 dec_sk':26s} rel_l2={rel_g_sk:.2e} (vs FP64 unquant ref)")
    print(f"[parity] {'Global MpFA QK4V8 pf_qt8':26s} rel_l2={rel_g_pf:.2e} (pf vs ver_sk={rel_g_cross:.2e})")
    print(f"[parity] {'Global MpFA QK4V8 ver_sk32':26s} rel_l2={rel_g_vsk:.2e} (dec vs ver_sk={rel_g_sk_vsk:.2e})")
    # QK4V8 (E2M1 K + FP8 V at softmax scale 3.87/sqrt(128)) has ~13% L2 quant delta vs unquantized FP64,
    # while pf_qt8 vs ver_sk32 must agree to <1e-5 and dec_sk vs ver_sk32 to <5e-3!
    assert rel_g_pf < 0.18 and rel_g_vsk < 0.18 and rel_g_sk < 0.18
    assert rel_g_cross < 1e-5 and rel_g_sk_vsk < 5e-3, f"Global MpFA kernel disagreement: pf/vsk={rel_g_cross}, sk/vsk={rel_g_sk_vsk}"

    # --- B=32 Bilinear Lattice Tree Attention (prefix pos0=16 + 32-node branching tree SWA) ---
    # Reuse da_kv (prefix 0..15 already populated above!) + dedicated 32-row tree KV
    TB = 32
    t_qkvg = (rng.standard_normal((TB, 8704)) * 0.5).astype(np.float32)
    # Build a valid 32-node tree: nodes 0..15 spine (parent i-1), nodes 16..31 fork off spine nodes 0..15
    t_parent = np.zeros(TB, dtype=np.uint32)
    t_depth = np.zeros(TB, dtype=np.uint32)
    t_anc = np.zeros(TB, dtype=np.uint32)
    t_anc[0] = 1
    for i in range(1, 16):
        t_parent[i] = i - 1
        t_depth[i] = i
        t_anc[i] = t_anc[i - 1] | (1 << i)
    for i in range(16, 32):
        p = i - 16
        t_parent[i] = p
        t_depth[i] = t_depth[p] + 1
        t_anc[i] = t_anc[p] | (1 << i)
    dt_qkvg = cu.alloc(t_qkvg.nbytes); cu.htod(dt_qkvg, t_qkvg)
    dt_qrot = cu.alloc(TB * 4096 * 4)
    dt_tkv = cu.alloc(TB * 1024)
    dt_part = cu.alloc(TB * 32 * 16 * 130 * 4)
    dt_out = cu.alloc(TB * 4096 * 4)
    dt_depth = cu.alloc(t_depth.nbytes); cu.htod(dt_depth, t_depth)
    dt_anc = cu.alloc(t_anc.nbytes); cu.htod(dt_anc, t_anc)
    dt_pos = cu.alloc(4); cu.htod(dt_pos, np.array([AB], dtype=np.uint32))
    dt_b32 = cu.alloc(4); cu.htod(dt_b32, np.array([TB], dtype=np.uint32))
    cu.launch(
        cu.func("k_gl_qk_norm_rope_cache"), (34, TB, 1), (128, 1, 1),
        [dt_qrot, dt_tkv, dt_qkvg, dt_pos, dt_b32, da_slot, ctypes.c_uint64(0), dt_depth,
         ctypes.c_uint32(1), ctypes.c_uint32(2048), ctypes.c_float(rope_inv_step), ctypes.c_float(1e-5)],
    )
    cu.launch(
        cu.func("k_gl_gqa_ver_splitk"), (2, 4, 16), (256, 1, 1),
        [dt_part, dt_qrot, da_kv, dt_pos, dt_b32, da_slot, ctypes.c_uint64(0), dt_tkv, dt_anc,
         ctypes.c_uint32(16), ctypes.c_uint32(1), ctypes.c_uint32(2048), ctypes.c_float(qk_scale)],
    )
    cu.launch(
        cu.func("k_gl_gqa_reduce_gate"), (32, TB, 1), (128, 1, 1),
        [dt_out, dt_part, dt_qkvg, dt_b32, ctypes.c_uint32(16), ctypes.c_uint32(0)],
    )
    cu.sync()
    got_t32 = np.empty((TB, 4096), dtype=np.float32); cu.dtoh(got_t32, dt_out)
    # Exact FP64 tree reference (prefix 0..AB-1 + tree ancestors in t_anc[r] with RoPE at AB + t_depth[r])
    tq_raw = t_qkvg[:, :4096].reshape(TB, 32, 128).astype(np.float64)
    tk_raw = t_qkvg[:, 4096:4352].reshape(TB, 2, 128).astype(np.float64)
    tv_raw = t_qkvg[:, 4352:4608].reshape(TB, 2, 128).astype(np.float64)
    tg_raw = t_qkvg[:, 4608:8704].astype(np.float64)
    tq_n = tq_raw / np.sqrt(np.mean(tq_raw * tq_raw, axis=-1, keepdims=True) + 1e-5)
    tk_n = tk_raw / np.sqrt(np.mean(tk_raw * tk_raw, axis=-1, keepdims=True) + 1e-5)
    t_pos_arr = (AB + t_depth.astype(np.float64))[:, None]
    t_ang = t_pos_arr * freqs[None, :]
    t_cs, t_sn = np.cos(t_ang), np.sin(t_ang)
    def apply_neox_t(x):
        x0, x1 = x[..., :64], x[..., 64:]
        return np.concatenate([x0 * t_cs[:, None, :] - x1 * t_sn[:, None, :], x1 * t_cs[:, None, :] + x0 * t_sn[:, None, :]], axis=-1)
    tq_r = apply_neox_t(tq_n)
    tk_r = apply_neox_t(tk_n)
    k_all = np.concatenate([k_r, tk_r], axis=0)   # [AB+TB, 2, 128]
    v_all = np.concatenate([v_raw, tv_raw], axis=0)
    ref_t32 = np.zeros((TB, 32, 128), dtype=np.float64)
    for r in range(TB):
        valid_cols = list(range(AB)) + [AB + c for c in range(TB) if (int(t_anc[r]) >> c) & 1]
        for kv_h in range(2):
            kk = k_all[valid_cols, kv_h, :]
            vv = v_all[valid_cols, kv_h, :]
            for g_i in range(16):
                qh = kv_h * 16 + g_i
                sc = (tq_r[r, qh, :] @ kk.T) * qk_scale
                pr = np.exp(sc - np.max(sc))
                pr /= np.sum(pr)
                ref_t32[r, qh, :] = pr @ vv
    ref_t32_gated = ref_t32.reshape(TB, 4096) * (1.0 / (1.0 + np.exp(-tg_raw)))
    rel_t32 = float(np.linalg.norm(got_t32 - ref_t32_gated) / np.linalg.norm(ref_t32_gated))
    print(f"[parity] {'k_gl_gqa_ver_splitk TREE32':26s} rel_l2={rel_t32:.2e} (B=32 tree mask vs FP64 ref)")
    assert rel_t32 < 5e-3, f"TREE32 GQA mismatch: {rel_t32}"
    for p in (dt_qkvg, dt_qrot, dt_tkv, dt_part, dt_out, dt_depth, dt_anc, dt_pos, dt_b32):
        cu.free(p)

    for p in (da_qkvg, da_qrot, da_kv, da_kv_glb, da_part, da_out_sk, da_out_pf, da_out_f16, da_out_vsk, da_out_vsk16, da_pos, da_b, da_slot):
        cu.free(p)

    # 2f. Verify DFlash-2 drafter kernels live on GA102 (pair_scores + select_walk + window_gqa)
    df_slots, df_rank = 15, 256
    cand_vals_h = rng.standard_normal((df_slots, 16)).astype(np.float32)
    cand_ids_h = rng.integers(10, 500, size=(df_slots, 16), dtype=np.uint32)
    sel_h = (rng.standard_normal((df_slots, df_rank)) * 0.2).astype(np.float32)
    cb_V = 512
    pred_cb_f32 = (rng.standard_normal((cb_V, df_rank)) * 0.2).astype(np.float32)
    succ_cb_f32 = (rng.standard_normal((cb_V, df_rank)) * 0.2).astype(np.float32)
    # Encode float32 -> BF16 uint16 (trunc/round top 16 bits)
    pred_cb_bf16 = (pred_cb_f32.view(np.uint32) >> 16).astype(np.uint16)
    succ_cb_bf16 = (succ_cb_f32.view(np.uint32) >> 16).astype(np.uint16)
    pred_cb_f64 = (pred_cb_bf16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    succ_cb_f64 = (succ_cb_bf16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    anchor_id = 42
    ddf_sc = cu.alloc(df_slots * 16 * 16 * 4)
    ddf_cv = cu.alloc(cand_vals_h.nbytes); ddf_ci = cu.alloc(cand_ids_h.nbytes)
    ddf_sh = cu.alloc(sel_h.nbytes)
    ddf_pc = cu.alloc(pred_cb_bf16.nbytes); ddf_scb = cu.alloc(succ_cb_bf16.nbytes)
    ddf_anc = cu.alloc(4); ddf_out = cu.alloc(16 * 4)
    cu.htod(ddf_cv, cand_vals_h); cu.htod(ddf_ci, cand_ids_h); cu.htod(ddf_sh, sel_h)
    cu.htod(ddf_pc, pred_cb_bf16); cu.htod(ddf_scb, succ_cb_bf16)
    cu.htod(ddf_anc, np.array([anchor_id], dtype=np.uint32))
    cu.launch(
        cu.func("k_gl_df_pair_scores"), (df_slots, 16, 1), (256, 1, 1),
        [ddf_sc, ddf_cv, ddf_ci, ddf_sh, ddf_pc, ddf_scb, ddf_anc, ctypes.c_uint32(df_slots), ctypes.c_uint32(df_rank)],
    )
    cu.launch(
        cu.func("k_gl_df_select_walk"), (1, 1, 1), (32, 1, 1),
        [ddf_out, ddf_sc, ddf_ci, ddf_anc,
         ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_float(1.0), ctypes.c_float(0.0),
         ctypes.c_uint32(df_slots), ctypes.c_uint32(0), ctypes.c_uint64(0)],
    )
    cu.sync()
    got_draft = np.empty((16,), dtype=np.uint32)
    cu.dtoh(got_draft, ddf_out)
    # Exact CPU reference walk
    ref_draft = [anchor_id]
    cur_tok = anchor_id
    for e in range(df_slots):
        prev_vec = pred_cb_f64[cur_tok] * sel_h[e].astype(np.float64)
        cids = cand_ids_h[e]
        sc = cand_vals_h[e].astype(np.float64) + (succ_cb_f64[cids] @ prev_vec)
        best_j = int(np.argmax(sc))
        cur_tok = int(cids[best_j])
        ref_draft.append(cur_tok)
    matches = sum(1 for a, b in zip(got_draft.tolist(), ref_draft) if a == b)
    print(f"[parity] {'k_gl_df_pair_scores+walk':26s} matched={matches}/16 tokens (DFlash-2 selector OK)")
    assert matches == 16, f"DFlash-2 selector walk mismatch: got={got_draft.tolist()} ref={ref_draft}"
    # Verify Zero Entropy Spec (inv_temp > 0, deterministic Gumbel-Max walk)
    ddf_invt = cu.alloc(4); ddf_seed = cu.alloc(8)
    cu.htod(ddf_invt, np.array([1.25], dtype=np.float32))
    cu.htod(ddf_seed, np.array([0xDEADBEEFCAFE1234], dtype=np.uint64))
    cu.launch(
        cu.func("k_gl_df_select_walk"), (1, 1, 1), (32, 1, 1),
        [ddf_out, ddf_sc, ddf_ci, ddf_anc,
         ddf_invt, ddf_seed, ctypes.c_float(1.0), ctypes.c_float(0.0),
         ctypes.c_uint32(df_slots), ctypes.c_uint32(0), ctypes.c_uint64(0)],
    )
    cu.sync()
    got_ze1 = np.empty((16,), dtype=np.uint32)
    cu.dtoh(got_ze1, ddf_out)
    cu.launch(
        cu.func("k_gl_df_select_walk"), (1, 1, 1), (32, 1, 1),
        [ddf_out, ddf_sc, ddf_ci, ddf_anc,
         ddf_invt, ddf_seed, ctypes.c_float(1.0), ctypes.c_float(0.0),
         ctypes.c_uint32(df_slots), ctypes.c_uint32(0), ctypes.c_uint64(0)],
    )
    cu.sync()
    got_ze2 = np.empty((16,), dtype=np.uint32)
    cu.dtoh(got_ze2, ddf_out)
    assert np.array_equal(got_ze1, got_ze2), "ZE select_walk non-deterministic!"
    assert int(got_ze1[0]) == anchor_id
    for e in range(df_slots):
        assert int(got_ze1[e + 1]) in cand_ids_h[e].tolist(), f"ZE picked invalid cand at {e}"
    ze_diff = sum(1 for a, b in zip(got_ze1.tolist(), ref_draft) if a != b)
    print(f"[parity] {'k_gl_df_select_walk (ZE)':26s} deterministic=True diff_vs_greedy={ze_diff}/15 (ZE Gumbel OK)")

    # Verify [51] k_gl_df_tree_build + [52] k_gl_df_tree_accept + [53] k_gl_tree_kv_compact (v6: ReAnchor + Host Suffix + >16 depth!)
    d_ttok = cu.alloc(32 * 4); d_tpar = cu.alloc(32 * 4); d_tdep = cu.alloc(32 * 4)
    d_tanc = cu.alloc(32 * 4); d_tsd = cu.alloc(32 * 8); d_tit = cu.alloc(32 * 4)
    # 1) Baseline DForkTree (no ReAnchor, no Suffix): exact spine + off-spine fork + ra_meta_out population!
    cu.launch(
        cu.func("k_gl_df_tree_build"), (1, 1, 1), (32, 1, 1),
        [d_ttok, d_tpar, d_tdep, d_tanc, d_tsd, d_tit, ddf_sc, ddf_ci, ddf_anc,
         ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_float(1.0), ctypes.c_float(0.0),
         ctypes.c_uint32(df_slots), ctypes.c_uint32(0), ctypes.c_uint64(0)],
    )
    cu.sync()
    ttok_h = np.empty(32, dtype=np.uint32); tpar_h = np.empty(32, dtype=np.uint32)
    tdep_h = np.empty(32, dtype=np.uint32); tanc_h = np.empty(32, dtype=np.uint32)
    cu.dtoh(ttok_h, d_ttok); cu.dtoh(tpar_h, d_tpar); cu.dtoh(tdep_h, d_tdep); cu.dtoh(tanc_h, d_tanc)
    # Spine nodes 0..15 MUST match exact linear ref_draft, and all nodes 16..31 must satisfy parent[i] < i + valid anc_mask!
    assert ttok_h[:16].tolist() == ref_draft, f"Tree spine != linear walk: {ttok_h[:16].tolist()} vs {ref_draft}"
    for i in range(1, 32):
        p = int(tpar_h[i])
        assert p < i and int(tdep_h[i]) == int(tdep_h[p]) + 1
        assert int(tanc_h[i]) == (int(tanc_h[p]) | (1 << i))
    # Plant a target sequence that takes an off-spine fork node (node 16!) to prove fork acceptance + ra_meta_out!
    fork_path = []
    c = 16
    while c != 0:
        fork_path.append(c)
        c = int(tpar_h[c])
    fork_path.append(0)
    fork_path.reverse()
    tgt_tok = np.full(32, 88888, dtype=np.uint32)
    for k_i in range(len(fork_path) - 1):
        tgt_tok[fork_path[k_i]] = ttok_h[fork_path[k_i + 1]]
    tgt_tok[16] = 77777  # bonus token after fork node 16
    if len(fork_path) < 16:
        rem_sp = 16 - len(fork_path)
        exp_dshift = min(6, rem_sp)
        tgt_tok[len(fork_path) + exp_dshift - 1] = 12345  # ReAnchor target token!
    else:
        exp_dshift = 0
    d_tgt = cu.alloc(32 * 4); cu.htod(d_tgt, tgt_tok)
    d_emit = cu.alloc(32 * 4); d_apath = cu.alloc(32 * 4); d_ra_meta = cu.alloc(16)
    d_tpos = cu.alloc(4); cu.htod(d_tpos, np.array([100], dtype=np.uint32))
    d_tacc = cu.alloc(4); d_tanchor = cu.alloc(4); d_tcb = cu.alloc(4); d_tcpos = cu.alloc(4); d_tctx = cu.alloc(4)
    cu.launch(
        cu.func("k_gl_df_tree_accept"), (1, 1, 1), (32, 1, 1),
        [d_ttok, d_tpar, d_tgt, d_emit, d_apath, d_tpos, d_tacc, d_tanchor, d_tcb, d_tcpos, d_tctx,
         d_ra_meta, ctypes.c_uint32(32), ctypes.c_uint32(0)],
    )
    cu.sync()
    acc_h = np.empty(1, dtype=np.uint32); anc_h = np.empty(1, dtype=np.uint32)
    apath_h = np.empty(32, dtype=np.uint32); emit_h = np.empty(32, dtype=np.uint32)
    ra_meta_h = np.empty(4, dtype=np.uint32)
    cu.dtoh(acc_h, d_tacc); cu.dtoh(anc_h, d_tanchor); cu.dtoh(apath_h, d_apath); cu.dtoh(emit_h, d_emit)
    cu.dtoh(ra_meta_h, d_ra_meta)
    assert int(acc_h[0]) == len(fork_path) and int(anc_h[0]) == 77777
    assert apath_h[:len(fork_path)].tolist() == fork_path
    assert int(ra_meta_h[0]) == exp_dshift
    if exp_dshift > 0:
        assert int(ra_meta_h[1]) == 12345 and int(ra_meta_h[2]) == 100 + len(fork_path) and int(ra_meta_h[3]) == len(fork_path)
    # Verify [53] k_gl_tree_kv_compact (grid=(62, 32, 1)) copies accepted SWA, Global, DF_TAPS, AND DF_RA_TAPS!
    d_swa_sl = cu.alloc(39 * 2048 * 1024); d_swa_tk = cu.alloc(39 * 32 * 1024)
    d_glb_sl = cu.alloc(13 * 256 * 448);   d_glb_tk = cu.alloc(13 * 32 * 448)
    d_taps_d = cu.alloc(32 * 5 * 6656 * 4); d_taps_s = cu.alloc(32 * 5 * 6656 * 4)
    d_ra_taps = cu.alloc(6 * 5 * 6656 * 4)
    d_sl0 = cu.alloc(4); cu.htod(d_sl0, np.array([0], dtype=np.uint32))
    swa_mark = np.full(1024, 0x5A, dtype=np.uint8)
    glb_mark = np.full(448, 0xA5, dtype=np.uint8)
    ra_tap_mark = np.full(6656, 3.25, dtype=np.float32)
    cu.htod(ctypes.c_uint64(d_swa_tk.value + (7 * 32 + 16) * 1024), swa_mark)
    cu.htod(ctypes.c_uint64(d_glb_tk.value + (3 * 32 + 16) * 448), glb_mark)
    if exp_dshift > 0:
        src_ra_node = len(fork_path)
        cu.htod(ctypes.c_uint64(d_taps_s.value + (src_ra_node * 5 + 2) * 6656 * 4), ra_tap_mark)
    cu.launch(
        cu.func("k_gl_tree_kv_compact"), (62, 32, 1), (256, 1, 1),
        [d_swa_sl, d_swa_tk, d_glb_sl, d_glb_tk, d_taps_d, d_taps_s,
         d_ra_taps, d_ra_meta,
         d_apath, d_tacc, d_tcpos, d_sl0,
         ctypes.c_uint64(13 * 256 * 448), ctypes.c_uint64(256 * 448)],
    )
    cu.sync()
    k_last = len(fork_path) - 1
    got_swa_m = np.empty(1024, dtype=np.uint8)
    got_glb_m = np.empty(448, dtype=np.uint8)
    cu.dtoh(got_swa_m, ctypes.c_uint64(d_swa_sl.value + (7 * 2048 + 100 + k_last) * 1024))
    cu.dtoh(got_glb_m, ctypes.c_uint64(d_glb_sl.value + (3 * 256 + 100 + k_last) * 448))
    assert np.all(got_swa_m == 0x5A) and np.all(got_glb_m == 0xA5), "TreeKvCompact mismatch!"
    if exp_dshift > 0:
        got_ra_tap = np.empty(6656, dtype=np.float32)
        cu.dtoh(got_ra_tap, ctypes.c_uint64(d_ra_taps.value + (0 * 5 + 2) * 6656 * 4))
        assert np.all(got_ra_tap == 3.25), "TreeKvCompact DF_RA_TAPS mismatch!"
    print(f"[parity] {'DForkTree B=32+Accept+KV':26s} spine=16/16 fork_acc={int(acc_h[0])} ra_len={exp_dshift} compact=OK")

    # 2) Unified v6 ReAnchor + Host Suffix Grafting -> prove acceptance > 16 tokens in ONE step!
    #    ReAnchor matches spine node 10 and grafts 10 new tokens (depths 11..20 -> nodes 16..25)!
    #    Host Suffix matches spine prefix 0..3 and grafts 4 new tokens (nodes 26..29)!
    #    DForkTree fills nodes 30..31!
    sc_32 = np.zeros((32, 16, 16), dtype=np.float32)
    ci_32 = np.zeros((32, 16), dtype=np.uint32)
    sc_base = np.empty((15, 16, 16), dtype=np.float32); cu.dtoh(sc_base, ddf_sc)
    sc_32[:15] = sc_base
    ci_32[:15] = cand_ids_h
    # Construct ReAnchor slots 16..30 where argmax chain is 5000..5014 (all unique!)
    for e in range(15):
        ci_32[16 + e, :] = np.arange(5000 + e * 16, 5000 + (e + 1) * 16, dtype=np.uint32)
        sc_32[16 + e, :, 0] = 100.0
    d_sc32 = cu.alloc(sc_32.nbytes); cu.htod(d_sc32, sc_32)
    d_ci32 = cu.alloc(ci_32.nbytes); cu.htod(d_ci32, ci_32)
    ra_anchor_tok = int(ref_draft[10])  # matches spine node 10!
    ra_in_meta = np.array([4, ra_anchor_tok, 100, 10], dtype=np.uint32)
    d_ra_in = cu.alloc(16); cu.htod(d_ra_in, ra_in_meta)
    suf_toks = [int(ref_draft[1]), int(ref_draft[2]), 60001, 60002, 60003, 60004]
    suf_meta = np.array([len(suf_toks)] + suf_toks + [0] * (24 - len(suf_toks)), dtype=np.uint32)
    d_suf_in = cu.alloc(suf_meta.nbytes); cu.htod(d_suf_in, suf_meta)
    cu.launch(
        cu.func("k_gl_df_tree_build"), (1, 1, 1), (32, 1, 1),
        [d_ttok, d_tpar, d_tdep, d_tanc, d_tsd, d_tit, d_sc32, d_ci32, ddf_anc,
         ctypes.c_uint64(0), ctypes.c_uint64(0), d_ra_in, d_suf_in,
         ctypes.c_float(1.0), ctypes.c_float(0.0),
         ctypes.c_uint32(df_slots), ctypes.c_uint32(0), ctypes.c_uint64(0)],
    )
    cu.sync()
    cu.dtoh(ttok_h, d_ttok); cu.dtoh(tpar_h, d_tpar); cu.dtoh(tdep_h, d_tdep); cu.dtoh(tanc_h, d_tanc)
    # Verify topological invariants on all 32 nodes AND prove max depth == 20 (> 16!) via ReAnchor graft!
    for i in range(1, 32):
        p = int(tpar_h[i])
        assert p < i and int(tdep_h[i]) == int(tdep_h[p]) + 1
        assert int(tanc_h[i]) == (int(tanc_h[p]) | (1 << i))
    max_depth = int(np.max(tdep_h))
    deepest = int(np.argmax(tdep_h))
    assert max_depth >= 20, f"ReAnchor graft failed to extend depth > 16: max_depth={max_depth}"
    assert 60004 in ttok_h.tolist(), "Host Suffix graft tokens missing from tree!"
    # Accept the entire 21-token ReAnchor-extended path in ONE step!
    deep_path = []
    c = deepest
    while c != 0:
        deep_path.append(c)
        c = int(tpar_h[c])
    deep_path.append(0)
    deep_path.reverse()
    tgt_deep = np.full(32, 99999, dtype=np.uint32)
    for k_i in range(len(deep_path) - 1):
        tgt_deep[deep_path[k_i]] = ttok_h[deep_path[k_i + 1]]
    tgt_deep[deepest] = 55555
    cu.htod(d_tgt, tgt_deep)
    cu.htod(d_tpos, np.array([200], dtype=np.uint32))
    cu.launch(
        cu.func("k_gl_df_tree_accept"), (1, 1, 1), (32, 1, 1),
        [d_ttok, d_tpar, d_tgt, d_emit, d_apath, d_tpos, d_tacc, d_tanchor, d_tcb, d_tcpos, d_tctx,
         d_ra_meta, ctypes.c_uint32(32), ctypes.c_uint32(0)],
    )
    cu.sync()
    cu.dtoh(acc_h, d_tacc); cu.dtoh(anc_h, d_tanchor); cu.dtoh(apath_h, d_apath); cu.dtoh(ra_meta_h, d_ra_meta)
    assert int(acc_h[0]) == len(deep_path) and int(acc_h[0]) >= 21 and int(anc_h[0]) == 55555
    assert int(ra_meta_h[0]) == 0  # acc >= 16 -> no rejected suffix
    print(f"[parity] {'ReAnchor+Suffix Graft >16':26s} max_depth={max_depth} acc={int(acc_h[0])}/32 suffix_graft=OK")

    # 3) GA102-Native B=16 Bayes-Optimal Adaptive Tree (tree_cap=16):
    #    (a) High-confidence logits -> automatically forms full 16-node linear spine (max_depth == 15)!
    sc_hi = np.full((15, 16, 16), -10.0, dtype=np.float32)
    sc_hi[:, :, 0] = 20.0
    d_schi = cu.alloc(sc_hi.nbytes); cu.htod(d_schi, sc_hi)
    cu.launch(
        cu.func("k_gl_df_tree_build"), (1, 1, 1), (32, 1, 1),
        [d_ttok, d_tpar, d_tdep, d_tanc, d_tsd, d_tit, d_schi, ddf_ci, ddf_anc,
         ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_float(1.0), ctypes.c_float(0.0),
         ctypes.c_uint32(df_slots), ctypes.c_uint32(16), ctypes.c_uint64(0)],
    )
    cu.sync()
    cu.dtoh(ttok_h, d_ttok); cu.dtoh(tpar_h, d_tpar); cu.dtoh(tdep_h, d_tdep); cu.dtoh(tanc_h, d_tanc)
    for i in range(1, 16):
        p = int(tpar_h[i])
        assert p < i and int(tdep_h[i]) == int(tdep_h[p]) + 1
        assert int(tanc_h[i]) == (int(tanc_h[p]) | (1 << i))
    assert int(np.max(tdep_h[:16])) == 15, f"B=16 high-conf should form full spine: max_d={int(np.max(tdep_h[:16]))}"
    #    (b) Ambiguous logits + Host Suffix (>=4) -> allocates off-spine forks + grafts host suffix in 16 nodes!
    sc_amb = np.full((15, 16, 16), -5.0, dtype=np.float32)
    sc_amb[0, 0, 0] = 2.0; sc_amb[0, 0, 1] = 1.9; sc_amb[0, 0, 2] = 1.8
    sc_amb[1:, :, 0] = 1.0; sc_amb[1:, :, 1] = 0.9
    d_scamb = cu.alloc(sc_amb.nbytes); cu.htod(d_scamb, sc_amb)
    suf16 = [int(cand_ids_h[0, 0]), 61001, 61002, 61003, 61004]
    suf16_meta = np.array([len(suf16)] + suf16 + [0] * (24 - len(suf16)), dtype=np.uint32)
    d_suf16 = cu.alloc(suf16_meta.nbytes); cu.htod(d_suf16, suf16_meta)
    cu.launch(
        cu.func("k_gl_df_tree_build"), (1, 1, 1), (32, 1, 1),
        [d_ttok, d_tpar, d_tdep, d_tanc, d_tsd, d_tit, d_scamb, ddf_ci, ddf_anc,
         ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), d_suf16,
         ctypes.c_float(1.0), ctypes.c_float(0.0),
         ctypes.c_uint32(df_slots), ctypes.c_uint32(16), ctypes.c_uint64(0)],
    )
    cu.sync()
    cu.dtoh(ttok_h, d_ttok); cu.dtoh(tpar_h, d_tpar); cu.dtoh(tdep_h, d_tdep); cu.dtoh(tanc_h, d_tanc)
    for i in range(1, 16):
        p = int(tpar_h[i])
        assert p < i and int(tdep_h[i]) == int(tdep_h[p]) + 1
        assert int(tanc_h[i]) == (int(tanc_h[p]) | (1 << i))
    d1_children = sum(1 for i in range(1, 16) if int(tpar_h[i]) == 0)
    assert d1_children >= 2, f"B=16 ambiguous tree failed to fork at root: d1_children={d1_children}"
    assert 61004 in ttok_h[:16].tolist(), "B=16 host suffix graft missing!"
    print(f"[parity] {'GA102 B=16 Adaptive Tree':26s} hi_conf_depth=15 amb_root_forks={d1_children} suf_graft=OK")
    for p in (d_schi, d_scamb, d_suf16):
        cu.free(p)

    # 4) Verify blockIdx.z-tiled k_gl_nvfp4_gemm_n64 on large-outlier DF_TAPS (B=40, |x| ~ 200+, FP32-acc!)
    FC_B, FC_N, FC_K = 40, 256, 2048
    fc_x = (rng.standard_normal((FC_B, FC_K)) * 200.0).astype(np.float32)  # layer-49 un-normed outlier scale!
    fc_wd = rng.integers(0, 256, size=(FC_N, FC_K // 2), dtype=np.uint8)
    fc_ws = rng.integers(0x30, 0x58, size=(FC_N, FC_K // 16), dtype=np.uint8)
    fc_s2 = 0.05
    d_fcx = cu.alloc(fc_x.nbytes); cu.htod(d_fcx, fc_x)
    d_fcxd = cu.alloc(FC_B * (FC_K // 2)); d_fcxs = cu.alloc(FC_B * (FC_K // 16)); d_fcxs2 = cu.alloc(FC_B * 4)
    d_fcwd = cu.alloc(fc_wd.nbytes); cu.htod(d_fcwd, fc_wd)
    d_fcws = cu.alloc(fc_ws.nbytes); cu.htod(d_fcws, fc_ws)
    d_fcb = cu.alloc(4); cu.htod(d_fcb, np.array([FC_B], dtype=np.uint32))
    d_fco = cu.alloc(FC_B * FC_N * 4)
    cu.launch(
        cu.func("k_gl_quant_nvfp4"), (FC_B, 1, 1), (256, 1, 1),
        [d_fcxd, d_fcxs, d_fcxs2, d_fcx, d_fcb, ctypes.c_uint32(FC_K), ctypes.c_uint32(FC_K)],
    )
    cu.launch(
        cu.func("k_gl_nvfp4_gemm_n64"), (FC_N // 64, 1, (FC_B + 15) // 16), (256, 1, 1),
        [d_fco, d_fcxd, d_fcxs, d_fcxs2, d_fcwd, d_fcws, d_fcb,
         ctypes.c_uint32(FC_N), ctypes.c_uint32(FC_K), ctypes.c_float(fc_s2), ctypes.c_uint32(FC_N)],
    )
    cu.sync()
    got_fco = np.empty((FC_B, FC_N), dtype=np.float32); cu.dtoh(got_fco, d_fco)
    fc_xd_h = np.empty((FC_B, FC_K // 2), dtype=np.uint8); cu.dtoh(fc_xd_h, d_fcxd)
    fc_xs_h = np.empty((FC_B, FC_K // 16), dtype=np.uint8); cu.dtoh(fc_xs_h, d_fcxs)
    fc_xs2_h = np.empty((FC_B,), dtype=np.float32); cu.dtoh(fc_xs2_h, d_fcxs2)
    ref_fco = dequant_nvfp4(fc_xd_h, fc_xs_h, fc_xs2_h) @ dequant_nvfp4(fc_wd, fc_ws, fc_s2).T
    assert np.all(np.isfinite(got_fco)), "DF_TAPS outlier fc produced non-finite!"
    rel_fco = float(np.linalg.norm(got_fco - ref_fco) / np.linalg.norm(ref_fco))
    print(f"[parity] {'k_gl_nvfp4_gemm_n64 B=40':26s} rel_l2={rel_fco:.2e} (layer-49 outlier |x|~200 FP32-acc OK)")
    assert rel_fco < 1e-4, f"gemm_n64 B=40 mismatch: {rel_fco}"
    for p in (d_fcx, d_fcxd, d_fcxs, d_fcxs2, d_fcwd, d_fcws, d_fcb, d_fco):
        cu.free(p)
    for p in (d_sc32, d_ci32, d_ra_in, d_suf_in, d_ra_meta, d_ra_taps):
        cu.free(p)
    for p in (d_ttok, d_tpar, d_tdep, d_tanc, d_tsd, d_tit, d_tgt, d_emit, d_apath, d_tpos, d_tacc,
              d_tanchor, d_tcb, d_tcpos, d_tctx, d_swa_sl, d_swa_tk, d_glb_sl, d_glb_tk, d_taps_d, d_taps_s, d_sl0):
        cu.free(p)
    cu.free(ddf_invt); cu.free(ddf_seed)
    for p in (ddf_sc, ddf_cv, ddf_ci, ddf_sh, ddf_pc, ddf_scb, ddf_anc, ddf_out):
        cu.free(p)

    # Verify k_gl_df_window_gqa (B=32 dual-block: blk=0 baseline + blk=1 ReAnchor with DF_RA_KV!)
    df_q = (rng.standard_normal((32, 4096)) * 0.4).astype(np.float32)
    df_k = (rng.standard_normal((32, 1024)) * 0.4).astype(np.float32)
    df_v = (rng.standard_normal((32, 1024)) * 0.4).astype(np.float32)
    ddw_q = cu.alloc(df_q.nbytes); ddw_k = cu.alloc(df_k.nbytes); ddw_v = cu.alloc(df_v.nbytes)
    ddw_o = cu.alloc(df_q.nbytes); ddw_ring = cu.alloc(16 * 2112)
    ddw_ra_kv = cu.alloc(6 * 2112)
    ddw_ctx = cu.alloc(4); ddw_sl = cu.alloc(4); ddw_ralen = cu.alloc(4)
    cu.htod(ddw_q, df_q); cu.htod(ddw_k, df_k); cu.htod(ddw_v, df_v)
    cu.htod(ddw_ctx, np.array([0], dtype=np.uint32)); cu.htod(ddw_sl, np.array([0], dtype=np.uint32))
    # Populate 4 ReAnchor FP8 KV rows via commit_only=2 in k_gl_df_qk_rope_ring!
    ra_qkv = (rng.standard_normal((4, 2048)) * 0.5).astype(np.float32)
    ra_knw = np.ones(128, dtype=np.float32)
    d_ra_qkv = cu.alloc(ra_qkv.nbytes); cu.htod(d_ra_qkv, ra_qkv)
    d_ra_knw = cu.alloc(ra_knw.nbytes); cu.htod(d_ra_knw, ra_knw)
    d_ra_pos = cu.alloc(4); cu.htod(d_ra_pos, np.array([0], dtype=np.uint32))
    cu.htod(ddw_ralen, np.array([4], dtype=np.uint32))
    cu.launch(
        cu.func("k_gl_df_qk_rope_ring"), (40, 6, 1), (128, 1, 1),
        [ddw_q, ddw_k, ddw_v, ddw_ra_kv, d_ra_qkv, d_ra_knw, d_ra_knw,
         d_ra_pos, ddw_ralen, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(2), ctypes.c_uint32(2048), ctypes.c_float(rope_inv_step), ctypes.c_float(1e-5)],
    )
    cu.launch(
        cu.func("k_gl_df_window_gqa"), (32, 2, 1), (256, 1, 1),
        [ddw_o, ddw_q, ddw_k, ddw_v, ddw_ring, ddw_ctx, ddw_sl, ctypes.c_uint64(0),
         ddw_ra_kv, ddw_ralen, ctypes.c_uint32(16), ctypes.c_uint32(0)],
    )
    cu.sync()
    got_dw = np.empty((32, 4096), dtype=np.float32)
    cu.dtoh(got_dw, ddw_o)
    q_d = df_q[:16].reshape(16, 32, 128).astype(np.float64)
    k_d = df_k[:16].reshape(16, 8, 128).astype(np.float64)
    v_d = df_v[:16].reshape(16, 8, 128).astype(np.float64)
    ref_dw = np.zeros_like(q_d)
    df_scale = 1.0 / np.sqrt(128.0)
    for kvh in range(8):
        for g_i in range(4):
            qh = kvh * 4 + g_i
            sc = (q_d[:, qh, :] @ k_d[:, kvh, :].T) * df_scale
            pr = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
            pr /= np.sum(pr, axis=-1, keepdims=True)
            ref_dw[:, qh, :] = pr @ v_d[:, kvh, :]
    rel_dw = float(np.linalg.norm(got_dw[:16] - ref_dw.reshape(16, 4096)) / np.linalg.norm(ref_dw))
    # Exact FP64 reference for blk=1 (ReAnchor block attending to 4 rotated ra_kv + 16 block KV!)
    ra_k_raw = ra_qkv[:, :1024].reshape(4, 8, 128).astype(np.float64)
    ra_v_raw = ra_qkv[:, 1024:2048].reshape(4, 8, 128).astype(np.float64)
    ra_k_n = ra_k_raw / np.sqrt(np.mean(ra_k_raw * ra_k_raw, axis=-1, keepdims=True) + 1e-5)
    ra_pos_arr = np.arange(4, dtype=np.float64)[:, None]
    ra_ang = ra_pos_arr * freqs[None, :]
    ra_cs, ra_sn = np.cos(ra_ang), np.sin(ra_ang)
    ra_k_r = np.concatenate([
        ra_k_n[..., :64] * ra_cs[:, None, :] - ra_k_n[..., 64:] * ra_sn[:, None, :],
        ra_k_n[..., 64:] * ra_cs[:, None, :] + ra_k_n[..., :64] * ra_sn[:, None, :],
    ], axis=-1)
    q_d1 = df_q[16:].reshape(16, 32, 128).astype(np.float64)
    k_d1 = np.concatenate([ra_k_r, df_k[16:].reshape(16, 8, 128).astype(np.float64)], axis=0)
    v_d1 = np.concatenate([ra_v_raw, df_v[16:].reshape(16, 8, 128).astype(np.float64)], axis=0)
    ref_dw1 = np.zeros_like(q_d1)
    for kvh in range(8):
        for g_i in range(4):
            qh = kvh * 4 + g_i
            sc = (q_d1[:, qh, :] @ k_d1[:, kvh, :].T) * df_scale
            pr = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
            pr /= np.sum(pr, axis=-1, keepdims=True)
            ref_dw1[:, qh, :] = pr @ v_d1[:, kvh, :]
    rel_dw1 = float(np.linalg.norm(got_dw[16:] - ref_dw1.reshape(16, 4096)) / np.linalg.norm(ref_dw1))
    print(f"[parity] {'k_gl_df_window_gqa (B=32)':26s} blk0={rel_dw:.2e} blk1_ra={rel_dw1:.2e} (ReAnchor FP8 KV OK)")
    assert rel_dw < 5e-3 and rel_dw1 < 3e-2, f"k_gl_df_window_gqa mismatch: blk0={rel_dw}, blk1={rel_dw1}"
    # Verify k_gl_df_window_gqa _pad=1 fused pre-scaled FP16 (v_out * 0.25) on both blocks!
    ddw_o16 = cu.alloc(32 * 4096 * 2)
    cu.launch(
        cu.func("k_gl_df_window_gqa"), (32, 2, 1), (256, 1, 1),
        [ddw_o16, ddw_q, ddw_k, ddw_v, ddw_ring, ddw_ctx, ddw_sl, ctypes.c_uint64(0),
         ddw_ra_kv, ddw_ralen, ctypes.c_uint32(16), ctypes.c_uint32(1)],
    )
    cu.sync()
    got_dw16 = np.empty((32, 4096), dtype=np.float16)
    cu.dtoh(got_dw16, ddw_o16)
    rel_dw16 = float(np.linalg.norm(got_dw16.astype(np.float32) * 4.0 - got_dw) / np.linalg.norm(got_dw))
    print(f"[parity] {'k_gl_df_window_gqa (f16)':26s} rel_l2={rel_dw16:.2e} (dual-block x_f16*0.25 OK)")
    assert rel_dw16 < 2e-3, f"k_gl_df_window_gqa f16 mismatch: {rel_dw16}"
    cu.free(ddw_o16)
    for p in (d_ra_qkv, d_ra_knw, d_ra_pos, ddw_ra_kv, ddw_ralen, ddw_q, ddw_k, ddw_v, ddw_o, ddw_ring, ddw_ctx, ddw_sl):
        cu.free(p)

    # Verify [8] k_gl_nvfp4_gemm_pf Split-K (B=128, sk=3, x_f16) vs exact FP64 reference!
    PF_B, PF_N, PF_K, PF_SK = 128, 6656, 4096, 3
    pf_x_f32 = (rng.standard_normal((PF_B, PF_K)) * 0.5).astype(np.float32)
    pf_x_f16 = (pf_x_f32 * 0.25).astype(np.float16)
    pf_wd = rng.integers(0, 256, size=(PF_N, PF_K // 2), dtype=np.uint8)
    pf_ws = rng.integers(0x28, 0x48, size=(PF_N, PF_K // 16), dtype=np.uint8)
    pf_s2 = 0.05
    pf_w_ref = dequant_nvfp4(pf_wd, pf_ws, pf_s2)
    d_pf_x = cu.alloc(pf_x_f16.nbytes); cu.htod(d_pf_x, pf_x_f16)
    d_pf_wd = cu.alloc(pf_wd.nbytes); cu.htod(d_pf_wd, pf_wd)
    d_pf_ws = cu.alloc(pf_ws.nbytes); cu.htod(d_pf_ws, pf_ws)
    d_pf_b = cu.alloc(4); cu.htod(d_pf_b, np.array([PF_B], dtype=np.uint32))
    d_pf_out = cu.alloc(PF_SK * PF_B * PF_N * 4)
    cu.launch(
        cu.func("k_gl_nvfp4_gemm_pf"), (PF_N // 128, 1, PF_SK), (256, 1, 1),
        [d_pf_out, d_pf_x, ctypes.c_uint64(0), ctypes.c_uint64(0), d_pf_wd, d_pf_ws, d_pf_b,
         ctypes.c_uint32(PF_N), ctypes.c_uint32(PF_K), ctypes.c_float(pf_s2),
         ctypes.c_uint32(PF_N | 0x80000000)],
    )
    cu.sync()
    got_pf_sk = np.empty((PF_SK, PF_B, PF_N), dtype=np.float32)
    cu.dtoh(got_pf_sk, d_pf_out)
    got_pf_sum = got_pf_sk.sum(axis=0)
    ref_pf_sum = (pf_x_f16.astype(np.float64) * 4.0) @ pf_w_ref.astype(np.float64).T
    rel_pf_sk = float(np.linalg.norm(got_pf_sum - ref_pf_sum) / np.linalg.norm(ref_pf_sum))
    print(f"[parity] {'k_gl_nvfp4_gemm_pf SK=3':26s} rel_l2={rel_pf_sk:.2e} (B=128 Split-K=3 vs FP64 ref)")
    assert rel_pf_sk < 5e-3, f"k_gl_nvfp4_gemm_pf Split-K=3 mismatch: {rel_pf_sk}"
    for p in (d_pf_x, d_pf_wd, d_pf_ws, d_pf_b, d_pf_out):
        cu.free(p)

    # Verify k_gl_df_conv2_apply write_nvfp4=2 (fused pre-scaled FP16) + k_gl_df_conv2_post_add_norm split_k_cnt=2
    dc_h = 6656
    dc_x = (rng.standard_normal((16, dc_h)) * 0.5).astype(np.float32)
    dc_part = (rng.standard_normal((2, 16, 1664)) * 0.1).astype(np.float32)
    dc_base_f32 = (rng.standard_normal((4, dc_h)) * 0.2).astype(np.float32)
    dc_base_bf16 = (dc_base_f32.view(np.uint32) >> 16).astype(np.uint16)
    d_dc_x = cu.alloc(dc_x.nbytes); cu.htod(d_dc_x, dc_x)
    d_dc_part = cu.alloc(dc_part.nbytes); cu.htod(d_dc_part, dc_part)
    d_dc_base = cu.alloc(dc_base_bf16.nbytes); cu.htod(d_dc_base, dc_base_bf16)
    d_dc_f32 = cu.alloc(16 * dc_h * 4); d_dc_f16 = cu.alloc(16 * dc_h * 2)
    d_dc_coeff = cu.alloc(16 * 1664 * 4)
    cu.launch(
        cu.func("k_gl_df_conv2_apply"), (16, 1, 1), (512, 1, 1),
        [d_dc_f32, d_dc_coeff, d_dc_part, d_dc_x, d_dc_base, ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(dc_h), ctypes.c_uint32(16), ctypes.c_uint32(2), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_df_conv2_apply"), (16, 1, 1), (512, 1, 1),
        [d_dc_f32, d_dc_coeff, d_dc_part, d_dc_x, d_dc_base, d_dc_f16, ctypes.c_uint64(0), ctypes.c_uint64(0),
         ctypes.c_uint32(dc_h), ctypes.c_uint32(16), ctypes.c_uint32(2), ctypes.c_uint32(2)],
    )
    cu.sync()
    got_dc32 = np.empty((16, dc_h), dtype=np.float32); cu.dtoh(got_dc32, d_dc_f32)
    got_dc16 = np.empty((16, dc_h), dtype=np.float16); cu.dtoh(got_dc16, d_dc_f16)
    rel_dc16 = float(np.linalg.norm(got_dc16.astype(np.float32) * 4.0 - got_dc32) / np.linalg.norm(got_dc32))
    print(f"[parity] {'k_gl_df_conv2_apply (f16)':26s} rel_l2={rel_dc16:.2e} (fused x_f16*0.25 OK)")
    assert rel_dc16 < 2e-3, f"k_gl_df_conv2_apply f16 mismatch: {rel_dc16}"

    dc_sub0 = (rng.standard_normal((16, dc_h)) * 0.3).astype(np.float32)
    dc_sub1 = (rng.standard_normal((16, dc_h)) * 0.3).astype(np.float32)
    dc_sub_sum = dc_sub0 + dc_sub1
    dc_sub_sk2 = np.concatenate([dc_sub0, dc_sub1], axis=0)
    dc_nw = (np.ones(dc_h, dtype=np.float32) + rng.standard_normal(dc_h).astype(np.float32) * 0.05)
    d_res1 = cu.alloc(dc_x.nbytes); cu.htod(d_res1, dc_x)
    d_res2 = cu.alloc(dc_x.nbytes); cu.htod(d_res2, dc_x)
    d_ho1 = cu.alloc(dc_x.nbytes); d_ho2 = cu.alloc(dc_x.nbytes)
    d_sub1 = cu.alloc(dc_sub_sum.nbytes); cu.htod(d_sub1, dc_sub_sum)
    d_sub2 = cu.alloc(dc_sub_sk2.nbytes); cu.htod(d_sub2, dc_sub_sk2)
    d_nw = cu.alloc(dc_nw.nbytes); cu.htod(d_nw, dc_nw)
    cu.launch(
        cu.func("k_gl_df_conv2_post_add_norm"), (16, 1, 1), (512, 1, 1),
        [d_res1, d_ho1, d_sub1, d_dc_coeff, d_dc_base, d_nw, ctypes.c_uint32(dc_h), ctypes.c_uint32(16),
         ctypes.c_float(1e-5), ctypes.c_uint32(1), ctypes.c_uint32(1), ctypes.c_uint32(0)],
    )
    cu.launch(
        cu.func("k_gl_df_conv2_post_add_norm"), (16, 1, 1), (512, 1, 1),
        [d_res2, d_ho2, d_sub2, d_dc_coeff, d_dc_base, d_nw, ctypes.c_uint32(dc_h), ctypes.c_uint32(16),
         ctypes.c_float(1e-5), ctypes.c_uint32(1), ctypes.c_uint32(2), ctypes.c_uint32(16 * dc_h)],
    )
    cu.sync()
    got_ho1 = np.empty((16, dc_h), dtype=np.float32); cu.dtoh(got_ho1, d_ho1)
    got_ho2 = np.empty((16, dc_h), dtype=np.float32); cu.dtoh(got_ho2, d_ho2)
    rel_dsk = float(np.linalg.norm(got_ho2 - got_ho1) / np.linalg.norm(got_ho1))
    print(f"[parity] {'k_gl_df_conv2_post (sk2)':26s} rel_l2={rel_dsk:.2e} (Split-K=2 drafter reduce OK)")
    assert rel_dsk < 1e-6, f"k_gl_df_conv2_post_add_norm sk2 mismatch: {rel_dsk}"
    for p in (d_dc_x, d_dc_part, d_dc_base, d_dc_f32, d_dc_f16, d_dc_coeff, d_res1, d_res2, d_ho1, d_ho2, d_sub1, d_sub2, d_nw):
        cu.free(p)

    # 3. Live micro-benchmarks on exact Muse-Glimmer-1.5-30B projection shapes (B=16 vs B=32 Tree!)
    print("\n[bench] Muse-Glimmer-1.5-30B B=16 vs B=32 Tree verify shapes (W4A16 HMMA on live GA102):")
    shapes = [
        ("w_qkvg", 8704, 6656),
        ("w_o",    6656, 4096),
        ("w_gu",  39936, 6656),
        ("w_down", 6656, 19968),
    ]
    BM = 32
    d_b16 = cu.alloc(4); cu.htod(d_b16, np.array([16], dtype=np.uint32))
    d_b32 = cu.alloc(4); cu.htod(d_b32, np.array([32], dtype=np.uint32))

    b16_layer_us = 0.0
    b32_layer_us = 0.0
    for label, sn, sk in shapes:
        w_bytes = sn * (sk // 2) + sn * (sk // 16)
        d_wd = cu.alloc(sn * (sk // 2))
        d_ws = cu.alloc(sn * (sk // 16))
        d_xf16 = cu.alloc(BM * sk * 2)
        d_out = cu.alloc(4 * BM * sn * 4)

        sk_y = 3 if label in ("w_o", "w_down") else 1
        fn = cu.func("k_gl_nvfp4_w4a16_gemm_b16")
        grid = ((sn + 63) // 64, sk_y, 1)
        sflag = sn | 0x80000000
        times = {}
        for btag, dbp in (("B=16", d_b16), ("B=32", d_b32)):
            kargs = [d_out, d_xf16, d_wd, d_ws, dbp, ctypes.c_uint32(sn), ctypes.c_uint32(sk), ctypes.c_float(1.0), ctypes.c_uint32(sflag)]
            for _ in range(5): cu.launch(fn, grid, (256, 1, 1), kargs)
            cu.sync()
            iters = 40
            t0 = time.perf_counter()
            for _ in range(iters): cu.launch(fn, grid, (256, 1, 1), kargs)
            cu.sync()
            times[btag] = (time.perf_counter() - t0) * 1e6 / iters
        b16_layer_us += times["B=16"]
        b32_layer_us += times["B=32"]
        print(f"  {label:6s} [{sn:5d}x{sk:5d}] sk={sk_y} B=16: {times['B=16']:6.1f} us ({(w_bytes/1e9)/(times['B=16']/1e6):5.1f} GB/s) | B=32: {times['B=32']:6.1f} us ({(times['B=32']/times['B=16']):.2f}x)")
        for p in (d_wd, d_ws, d_xf16, d_out):
            cu.free(p)

    cu.free(d_b16); cu.free(d_b32)

    # 4. B=1 decode matvec + B=128 prefill benchmark on live GA102
    print("\n[bench] Muse-Glimmer-1.5-30B B=1 matvec & B=128 prefill (hoisted E2M1 + full-rate FP16-acc MMA):")
    d_b1 = cu.alloc(4); cu.htod(d_b1, np.array([1], dtype=np.uint32))
    d_b128 = cu.alloc(4); cu.htod(d_b128, np.array([128], dtype=np.uint32))
    b1_layer_us = 0.0
    pf128_layer_us = 0.0
    for label, sn, sk in shapes:
        w_bytes = sn * (sk // 2) + sn * (sk // 16)
        d_wd = cu.alloc(sn * (sk // 2)); d_ws = cu.alloc(sn * (sk // 16))
        d_xf = cu.alloc(sk * 4); d_out1 = cu.alloc(sn * 4)
        d_xd = cu.alloc(128 * (sk // 2)); d_xs = cu.alloc(128 * (sk // 16)); d_xs2 = cu.alloc(128 * 4)
        pf_sk = 3 if label in ("w_o", "w_down") else 1
        d_out128 = cu.alloc(pf_sk * 128 * sn * 4)

        fn_mv = cu.func("k_gl_nvfp4_matvec")
        mv_grid = (min((sn + 7) // 8, 136), 1, 1)  # 2 persistent CTAs/SM on RTX 3080 (68 SMs -> 4x fewer s_xh2 loads!)
        mv_args = [d_out1, d_xf, d_wd, d_ws, d_b1, ctypes.c_uint32(sn), ctypes.c_uint32(sk), ctypes.c_float(1.0), ctypes.c_uint32(sn | 0x80000000)]
        for _ in range(5): cu.launch(fn_mv, mv_grid, (256, 1, 1), mv_args)
        cu.sync()
        t0 = time.perf_counter()
        for _ in range(40): cu.launch(fn_mv, mv_grid, (256, 1, 1), mv_args)
        cu.sync()
        mv_us = (time.perf_counter() - t0) * 1e6 / 40
        mv_gbps = (w_bytes / 1e9) / (mv_us / 1e6)
        b1_layer_us += mv_us

        fn_pf = cu.func("k_gl_nvfp4_gemm_pf")
        pf_grid = ((sn + 127) // 128, (128 + 127) // 128, pf_sk)
        d_xf16_128 = cu.alloc(128 * sk * 2)
        pf_args = [d_out128, d_xf16_128, ctypes.c_uint64(0), ctypes.c_uint64(0), d_wd, d_ws, d_b128, ctypes.c_uint32(sn), ctypes.c_uint32(sk), ctypes.c_float(1.0), ctypes.c_uint32(sn | 0x80000000)]
        for _ in range(5): cu.launch(fn_pf, pf_grid, (256, 1, 1), pf_args)
        cu.sync()
        t0 = time.perf_counter()
        for _ in range(20): cu.launch(fn_pf, pf_grid, (256, 1, 1), pf_args)
        cu.sync()
        pf_us = (time.perf_counter() - t0) * 1e6 / 20
        pf_tflops = (2.0 * 128 * sn * sk / 1e12) / (pf_us / 1e6)
        pf128_layer_us += pf_us
        print(f"  {label:6s} [{sn:5d}x{sk:5d}] B=1 matvec: {mv_us:6.1f} us ({mv_gbps:5.1f} GB/s) | B=128 pf: {pf_us:7.1f} us ({pf_tflops:5.1f} TFLOPS)")
        cu.free(d_xf16_128)
        for p in (d_wd, d_ws, d_xf, d_out1, d_xd, d_xs, d_xs2, d_out128):
            cu.free(p)
    cu.free(d_b1); cu.free(d_b128)

    # 5. ViT MXFP8 (B=1024 patches, QKV [4608 x 1536]) & Full Basalt Q2 LM-Head (202,048 x 6,656) live timings
    print("\n[bench] ViT 50L MXFP8 QKV (1024 patches) + Full Basalt Q2 LM-Head (202,048 vocab) + 52L tok/s projection:")
    vbm, vbn, vbk = 1024, 4608, 1536
    dv_xd = cu.alloc(vbm * vbk); dv_xs = cu.alloc(vbm * (vbk // 32))
    dv_wd = cu.alloc(vbn * vbk); dv_ws = cu.alloc(vbn * (vbk // 32))
    dv_bias = cu.alloc(vbn * 4); dv_out = cu.alloc(vbm * vbn * 4)
    dv_b = cu.alloc(4); cu.htod(dv_b, np.array([vbm], dtype=np.uint32))
    fn_vis = cu.func("k_gl_vis_mxfp8_gemm")
    vis_args = [dv_out, dv_xd, dv_xs, dv_wd, dv_ws, dv_bias, dv_b, ctypes.c_uint32(vbn), ctypes.c_uint32(vbk)]
    vis_grid = ((vbn + 63) // 64, (vbm + 63) // 64, 1)
    for _ in range(5): cu.launch(fn_vis, vis_grid, (256, 1, 1), vis_args)
    cu.sync()
    t0 = time.perf_counter()
    for _ in range(20): cu.launch(fn_vis, vis_grid, (256, 1, 1), vis_args)
    cu.sync()
    vis_us = (time.perf_counter() - t0) * 1e6 / 20
    vis_tflops = (2.0 * vbm * vbn * vbk / 1e12) / (vis_us / 1e6)
    print(f"  vit_qkv [ 4608x 1536] B=1024 MXFP8: {vis_us:7.1f} us ({vis_tflops:5.1f} TFLOPS)")
    for p in (dv_xd, dv_xs, dv_wd, dv_ws, dv_bias, dv_out, dv_b): cu.free(p)

    # Full-vocab Basalt Q2 screen1 (202,048 x 6,656 -> 6,314 tiles, 400.8 MiB Q2 proxy: B=16 vs B=32!)
    q_full_tiles = 202048 // 32
    q_full_gx = 680
    dq_wq = cu.alloc(q_full_tiles * (6656 // 64) * 32 * 16)
    dq_sc = cu.alloc(q_full_tiles * (6656 // 64) * 32 * 4)
    dq_xi = cu.alloc((6656 // 32) * 32 * 8 * 4)
    dq_xd = cu.alloc((6656 // 32) * 32 * 4)
    dq_xs = cu.alloc((6656 // 32) * 32 * 4)
    dq_cval = cu.alloc(32 * q_full_gx * 2 * 4)
    dq_cid = cu.alloc(32 * q_full_gx * 2 * 4)
    dq_scnt = cu.alloc(4); dq_invt = cu.alloc(32 * 4); dq_seed = cu.alloc(32 * 8)
    cu.htod(dq_scnt, np.array([16], dtype=np.uint32))
    cu.htod(dq_invt, np.zeros(32, dtype=np.float32))
    cu.htod(dq_seed, np.full(32, 42, dtype=np.uint64))
    fn_q2 = cu.func("k_gl_lm_head_screen1_q2")
    q2_args = [dq_cval, dq_cid, dq_xi, dq_xd, dq_xs, dq_wq, dq_sc, dq_scnt, dq_invt, dq_seed,
               ctypes.c_float(1.0), ctypes.c_float(0.0), ctypes.c_uint32(16), ctypes.c_uint32(0),
               ctypes.c_uint32(q_full_tiles), ctypes.c_uint32(q_full_gx), ctypes.c_uint64(0)]
    for _ in range(5): cu.launch(fn_q2, (q_full_gx, 1, 1), (128, 1, 1), q2_args)
    cu.sync()
    t0 = time.perf_counter()
    for _ in range(20): cu.launch(fn_q2, (q_full_gx, 1, 1), (128, 1, 1), q2_args)
    cu.sync()
    q2_us = (time.perf_counter() - t0) * 1e6 / 20
    q2_args32 = [dq_cval, dq_cid, dq_xi, dq_xd, dq_xs, dq_wq, dq_sc, dq_scnt, dq_invt, dq_seed,
                 ctypes.c_float(1.0), ctypes.c_float(0.0), ctypes.c_uint32(32), ctypes.c_uint32(1),
                 ctypes.c_uint32(q_full_tiles), ctypes.c_uint32(q_full_gx), ctypes.c_uint64(0)]
    for _ in range(5): cu.launch(fn_q2, (q_full_gx, 1, 1), (128, 1, 1), q2_args32)
    cu.sync()
    t0 = time.perf_counter()
    for _ in range(20): cu.launch(fn_q2, (q_full_gx, 1, 1), (128, 1, 1), q2_args32)
    cu.sync()
    q2_us32 = (time.perf_counter() - t0) * 1e6 / 20
    q2_bytes = q_full_tiles * (6656 // 64) * 32 * 20
    print(f"  lm_head [202048x6656] Basalt Q2 B=16/32: {q2_us:6.1f} / {q2_us32:6.1f} us ({(q2_bytes/1e9)/(q2_us32/1e6):5.1f} GB/s)")
    for p in (dq_wq, dq_sc, dq_xi, dq_xd, dq_xs, dq_cval, dq_cid, dq_scnt, dq_invt, dq_seed): cu.free(p)

    # Full-layer auxiliary ops (2x post_norm_add_pre_norm write_h_out=3 sk=3/4 + SwiGLU write_nvfp4=2 at B=16)
    d_h = cu.alloc(16 * 6656 * 4); cu.htod(d_h, np.zeros((16, 6656), dtype=np.float32))
    d_d = cu.alloc(4 * 16 * 6656 * 4); cu.htod(d_d, np.zeros((64, 6656), dtype=np.float32))
    d_n = cu.alloc(16 * 6656 * 4)
    d_w1 = cu.alloc(6656 * 4); cu.htod(d_w1, np.ones(6656, dtype=np.float32))
    d_w2 = cu.alloc(6656 * 4); cu.htod(d_w2, np.ones(6656, dtype=np.float32))
    d_dum = cu.alloc(16 * 19968 * 2)
    d_gu = cu.alloc(16 * 39936 * 4); cu.htod(d_gu, np.zeros((16, 39936), dtype=np.float32))
    d_ffn = cu.alloc(16 * 19968 * 4)
    d_b16_p = cu.alloc(4); cu.htod(d_b16_p, np.array([16], dtype=np.uint32))
    fn_rn = cu.func("k_gl_post_norm_add_pre_norm")
    fn_sw = cu.func("k_gl_swiglu_quant_nvfp4")
    rn_o_args = [d_h, d_n, d_d, d_w1, d_w2, d_b16_p, d_dum, d_dum, d_dum,
                 ctypes.c_uint32(6656), ctypes.c_float(1e-8), ctypes.c_float(1e-5),
                 ctypes.c_uint32(3), ctypes.c_uint32(3), ctypes.c_uint32(16 * 6656), ctypes.c_uint32(0)]
    rn_d_args = [d_h, d_n, d_d, d_w1, d_w2, d_b16_p, d_dum, d_dum, d_dum,
                 ctypes.c_uint32(6656), ctypes.c_float(1e-8), ctypes.c_float(1e-5),
                 ctypes.c_uint32(3), ctypes.c_uint32(4), ctypes.c_uint32(16 * 6656), ctypes.c_uint32(0)]
    sw_args = [d_ffn, d_dum, d_dum, d_dum, d_gu, d_b16_p, ctypes.c_uint32(19968), ctypes.c_uint32(2)]
    for _ in range(5):
        cu.launch(fn_rn, (16, 1, 1), (1024, 1, 1), rn_o_args)
        cu.launch(fn_rn, (16, 1, 1), (1024, 1, 1), rn_d_args)
        cu.launch(fn_sw, (16, 4, 1), (256, 1, 1), sw_args)
    cu.sync()
    t0 = time.perf_counter()
    for _ in range(40):
        cu.launch(fn_rn, (16, 1, 1), (1024, 1, 1), rn_o_args)
        cu.launch(fn_rn, (16, 1, 1), (1024, 1, 1), rn_d_args)
        cu.launch(fn_sw, (16, 4, 1), (256, 1, 1), sw_args)
    cu.sync()
    aux16_us = (time.perf_counter() - t0) * 1e6 / 40
    for p in (d_h, d_d, d_n, d_w1, d_w2, d_dum, d_gu, d_ffn, d_b16_p): cu.free(p)

    # Measure real GQA attention at ctx=4096 & ctx=32768 (v0.6.0 Q_TILE=8 Shared-KV FA2 + FlashDecoding Split-K!)
    da_qkvg = cu.alloc(128 * 8704 * 4); da_qrot = cu.alloc(128 * 4096 * 4)
    da_kv = cu.alloc(4096 * 512 * 2); da_part = cu.alloc(16 * 32 * 32 * 130 * 4); da_out = cu.alloc(128 * 4096 * 4)
    da_pos = cu.alloc(4); da_b1 = cu.alloc(4); da_b16 = cu.alloc(4); da_b128 = cu.alloc(4); da_slot = cu.alloc(4)
    cu.htod(da_pos, np.array([4080], dtype=np.uint32))
    cu.htod(da_b1, np.array([1], dtype=np.uint32))
    cu.htod(da_b16, np.array([16], dtype=np.uint32))
    cu.htod(da_b128, np.array([128], dtype=np.uint32))
    cu.htod(da_slot, np.array([0], dtype=np.uint32))
    fn_qk = cu.func("k_gl_qk_norm_rope_cache")
    fn_sk = cu.func("k_gl_gqa_decode_splitk")
    fn_vsk = cu.func("k_gl_gqa_ver_splitk")
    fn_rg = cu.func("k_gl_gqa_reduce_gate")
    fn_gp = cu.func("k_gl_gqa_prefill")
    def time_attn_vsk(is_swa: int, batch: int, num_splits: int) -> float:
        db = da_b16 if batch == 16 else da_b1
        qk_a = [da_qrot, da_kv, da_qkvg, da_pos, db, da_slot, ctypes.c_uint64(0), ctypes.c_uint64(0),
                ctypes.c_uint32(is_swa), ctypes.c_uint32(2048), ctypes.c_float(rope_inv_step), ctypes.c_float(1e-5)]
        vsk_a = [da_part, da_qrot, da_kv, da_pos, db, da_slot, ctypes.c_uint64(0),
                 ctypes.c_uint64(0), ctypes.c_uint64(0),
                 ctypes.c_uint32(num_splits), ctypes.c_uint32(is_swa), ctypes.c_uint32(2048), ctypes.c_float(qk_scale)]
        rg_a = [da_out, da_part, da_qkvg, db, ctypes.c_uint32(num_splits), ctypes.c_uint32(1)]
        gy = (batch + 7) // 8
        for _ in range(5):
            cu.launch(fn_qk, (34, batch, 1), (128, 1, 1), qk_a)
            cu.launch(fn_vsk, (2, gy, num_splits), (256, 1, 1), vsk_a)
            cu.launch(fn_rg, (32, batch, 1), (128, 1, 1), rg_a)
        cu.sync()
        t0 = time.perf_counter()
        for _ in range(40):
            cu.launch(fn_qk, (34, batch, 1), (128, 1, 1), qk_a)
            cu.launch(fn_vsk, (2, gy, num_splits), (256, 1, 1), vsk_a)
            cu.launch(fn_rg, (32, batch, 1), (128, 1, 1), rg_a)
        cu.sync()
        return (time.perf_counter() - t0) * 1e6 / 40
    attn_b1_swa = time_attn_vsk(1, 1, 16)
    attn_b1_glb = time_attn_vsk(0, 1, 32)
    attn_b16_swa = time_attn_vsk(1, 16, 16)
    attn_b16_glb = time_attn_vsk(0, 16, 32)
    print(f"  attn ctx=4096 B=16 vsk (SWA16/Glb32): {attn_b16_swa:6.1f} / {attn_b16_glb:6.1f} us")

    # Measure 32K long-context Global MpFA QK4V8: B=16 ver_splitk (32 splits) & B=128 prefill QT8!
    da_kv32 = cu.alloc(32768 * 448)
    cu.htod(da_pos, np.array([32640], dtype=np.uint32))
    vsk32_a = [da_part, da_qrot, da_kv32, da_pos, da_b16, da_slot, ctypes.c_uint64(0),
               ctypes.c_uint64(0), ctypes.c_uint64(0),
               ctypes.c_uint32(32), ctypes.c_uint32(0), ctypes.c_uint32(2048), ctypes.c_float(qk_scale)]
    rg32_a = [da_out, da_part, da_qkvg, da_b16, ctypes.c_uint32(32), ctypes.c_uint32(1)]
    for _ in range(3):
        cu.launch(fn_vsk, (2, 2, 32), (256, 1, 1), vsk32_a)
        cu.launch(fn_rg, (32, 16, 1), (128, 1, 1), rg32_a)
    cu.sync()
    t0 = time.perf_counter()
    for _ in range(20):
        cu.launch(fn_vsk, (2, 2, 32), (256, 1, 1), vsk32_a)
        cu.launch(fn_rg, (32, 16, 1), (128, 1, 1), rg32_a)
    cu.sync()
    attn_32k_vsk32 = (time.perf_counter() - t0) * 1e6 / 20
    gp32_a = [da_out, da_qrot, da_kv32, da_qkvg, da_pos, da_b128, da_slot, ctypes.c_uint64(0),
              da_out, ctypes.c_uint64(0), ctypes.c_uint64(0),
              ctypes.c_uint32(0), ctypes.c_uint32(2048), ctypes.c_float(qk_scale), ctypes.c_uint32(0)]
    for _ in range(3): cu.launch(fn_gp, (2, 16, 1), (256, 1, 1), gp32_a)
    cu.sync()
    t0 = time.perf_counter()
    for _ in range(20): cu.launch(fn_gp, (2, 16, 1), (256, 1, 1), gp32_a)
    cu.sync()
    attn_32k_pf128 = (time.perf_counter() - t0) * 1e6 / 20
    cu.free(da_kv32)
    print(f"  attn ctx=32768 Global QK4V8 B=16 vsk32: {attn_32k_vsk32:6.1f} us | B=128 pf_qt8: {attn_32k_pf128:6.1f} us")
    # Measure real DFlash-2 bidirectional window GQA (ctx=2048, B=16)
    ddf_q = cu.alloc(16 * 4096 * 4); ddf_k = cu.alloc(16 * 1024 * 4); ddf_v = cu.alloc(16 * 1024 * 4)
    ddf_o = cu.alloc(16 * 4096 * 2); ddf_ring = cu.alloc(2048 * 2112); ddf_ctx = cu.alloc(4)
    cu.htod(ddf_ctx, np.array([2048], dtype=np.uint32))
    fn_dfw = cu.func("k_gl_df_window_gqa")
    dfw_args = [ddf_o, ddf_q, ddf_k, ddf_v, ddf_ring, ddf_ctx, da_slot, ctypes.c_uint64(0),
                ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint32(16), ctypes.c_uint32(1)]
    for _ in range(5): cu.launch(fn_dfw, (32, 1, 1), (256, 1, 1), dfw_args)
    cu.sync()
    t0 = time.perf_counter()
    for _ in range(40): cu.launch(fn_dfw, (32, 1, 1), (256, 1, 1), dfw_args)
    cu.sync()
    df_attn_us = (time.perf_counter() - t0) * 1e6 / 40
    print(f"  df_window_gqa ctx=2048 B=16 (5L DF2): {df_attn_us:6.1f} us")
    for p in (ddf_q, ddf_k, ddf_v, ddf_o, ddf_ring, ddf_ctx): cu.free(p)
    for p in (da_qkvg, da_qrot, da_kv, da_part, da_out, da_pos, da_b1, da_b16, da_b128, da_slot): cu.free(p)

    attn_b1_52l_us = 39.0 * attn_b1_swa + 13.0 * attn_b1_glb
    attn_b16_52l_us = 39.0 * attn_b16_swa + 13.0 * attn_b16_glb
    b1_52l_ms = (52.0 * (b1_layer_us + aux16_us * 0.25) + attn_b1_52l_us + q2_us) / 1000.0
    b16_52l_ms = (52.0 * (b16_layer_us + aux16_us) + attn_b16_52l_us + 5.0 * (b16_layer_us + aux16_us + df_attn_us) + q2_us) / 1000.0
    b32_52l_ms = (52.0 * (b32_layer_us + aux16_us * 1.4) + attn_b16_52l_us * 1.5 + 5.0 * (b16_layer_us + aux16_us + df_attn_us) + q2_us32) / 1000.0
    pf128_52l_ms = (52.0 * (pf128_layer_us + aux16_us * 4.0) + attn_b16_52l_us * 4.0) / 1000.0
    bw_scale_3090 = 936.0 / 760.0  # GDDR6X 3090 vs 3080
    sm_scale_3090 = 82.0 / 68.0    # GA102 SMs 3090 vs 3080
    print(f"  layer_aux (2x norm + SwiGLU, B=16):   {aux16_us:6.1f} us/layer")
    print(f"  attn ctx=4096 B=1  (SWA / Global):    {attn_b1_swa:6.1f} / {attn_b1_glb:6.1f} us")
    print(f"  attn ctx=4096 B=16 (SWA / Global):    {attn_b16_swa:6.1f} / {attn_b16_glb:6.1f} us")
    print(f"  [proj] 52L B=1 greedy (ctx=4096):     {b1_52l_ms:5.1f} ms ({1000.0/b1_52l_ms:5.1f} tok/s on 3080 -> ~{1000.0/b1_52l_ms*bw_scale_3090:5.1f} tok/s on RTX 3090)")
    print(f"  [proj] 52L+5L DF2 B=16 (acc=6, 4K):   {b16_52l_ms:5.1f} ms ({6000.0/b16_52l_ms:5.1f} tok/s on 3080 -> ~{6000.0/b16_52l_ms*bw_scale_3090:5.1f} tok/s on RTX 3090)")
    print(f"  [proj] 52L+5L Tree B=32 (acc=8.5,4K): {b32_52l_ms:5.1f} ms ({8500.0/b32_52l_ms:5.1f} tok/s on 3080 -> ~{8500.0/b32_52l_ms*bw_scale_3090:5.1f} tok/s on RTX 3090)")
    print(f"  [proj] 52L B=128 prefill (ctx=4096):  {pf128_52l_ms:5.1f} ms ({128000.0/pf128_52l_ms:5.1f} tok/s on 3080 -> ~{128000.0/pf128_52l_ms*sm_scale_3090:5.1f} tok/s on RTX 3090)")

    print("\n[parity] ALL CHECKS PASSED ON LIVE GA102 SILICON!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

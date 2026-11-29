# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fused weight-only linear kernels for discrete AMD MPS GPUs.

Native torch-mps-amd GEMM takes dense inputs. Fusing GGUF and INT4/INT8 dequantization
keeps weights packed in VRAM. The kernels decode tiles into threadgroup memory and
scale activations per row for the fp16 inner loop before producing fp32 outputs.

UNSLOTH_DIFFUSION_METAL_RDNA=0 disables the custom kernels (1 forces them on MPS).
"""

from __future__ import annotations

import functools
import os
import threading
from string import Template
from typing import Any, Optional

METAL_RDNA_ENV = "UNSLOTH_DIFFUSION_METAL_RDNA"
METAL_RDNA_SPLITK_SB_ENV = "UNSLOTH_DIFFUSION_METAL_RDNA_SPLITK_SB"
MPS_GGUF_TORCH_LINEAR_ENV = "UNSLOTH_MPS_GGUF_TORCH_LINEAR"
_GGUF_ROW_CHUNK = 2048
_GGUF_TORCH_WEIGHT_LIMIT = 192 << 20
# 128x128 K-quant GEMMs accumulate in packed half2 within one K-slice; each slice is promoted into the
# fp32 output. Measured on Radeon Pro 5300M (FLUX shapes, 4096 tokens), relative error vs fp64 /
# throughput: 16 SB 0.7-1.0% / 2.5 TF, 4 SB 0.3-0.5% / 2.3 TF, 2 SB ~0.33% / 2.15 TF, 1 SB 0.2-0.27% / 1.9 TF.
# bf16 matmul (Apple Silicon path) is ~0.29%. A fp32 accumulator inside the kernel matched 1 SB accuracy but
# cost ~35% throughput (register pressure), so promotion stays on the host side.
_DEFAULT_SPLITK_SB = 4
_SUPPORTED_FUSED_GGUF = frozenset({"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q8_0"})

_LOCK = threading.Lock()
_LIB: Any = None
_LIB_ERROR: Optional[str] = None
_GGUF_PATCHED = False
_ORIG_GGUF_FORWARD: Any = None


def _splitk_superblocks() -> int:
    raw = (os.environ.get(METAL_RDNA_SPLITK_SB_ENV) or "").strip()
    if raw:
        try:
            val = int(raw)
            if 1 <= val <= 64:
                return val
        except ValueError:
            pass
    return _DEFAULT_SPLITK_SB


def metal_rdna_enabled() -> bool:
    raw = (os.environ.get(METAL_RDNA_ENV) or "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on", "force"):
        return True
    from .diffusion_device import mps_is_discrete

    return mps_is_discrete()


# Share the Metal tile load, accumulation and writeout. The per-format
# fragments decode packed weights directly into threadgroup memory.
_K64_EPILOGUE = r"""

    const uint nc = col0 + lid.x * 8;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint mr = row0 + lid.y * 4 + i;
        if (mr < M) {
            float asc = A_scale[mr] * INV_W_GAIN;
            #pragma unroll
            for (uint j2 = 0; j2 < 4; ++j2) {
                uint c0 = nc + j2 * 2;
                float2 v = acc[i][j2] * asc;
                if (c0 < N) C[ulong(mr) * N + c0] = v.x + (has_bias ? bias[c0] : 0.0f);
                if (c0 + 1 < N) C[ulong(mr) * N + c0 + 1] = v.y + (has_bias ? bias[c0 + 1] : 0.0f);
            }
        }
    }
}
""".strip("\n")

_K64_LOW = Template(r"""
kernel void gemm_${format}_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_${format} [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], // M, N, K, has_bias
    device const float *bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_blocks_k = K >> 8;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[16][68];
    threadgroup half2 Bs[16][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;
    const uint ac = (tid & 3) << 2;
    const uint bp = tid >> 2;
    const uint bl = (tid & 3) << 2;
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    constexpr float W_GAIN = 16.0f;
    constexpr float INV_W_GAIN = 1.0f / 16.0f;

    for (uint sb = 0; sb < n_blocks_k; ++sb) {
$block
                        {
                            half4 av = valid_a ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar) * K + k0 + ac) : half4(0.0h);
                            As[ac + 0][ar] = av.x; As[ac + 1][ar] = av.y; As[ac + 2][ar] = av.z; As[ac + 3][ar] = av.w;
                        }
$decode
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        #pragma unroll
                        for (uint k = 0; k < 16; ++k) {
                            half4 av = *reinterpret_cast<threadgroup const half4 *>(&As[k][lid.y * 4]);
                            half2 a0 = half2(av.x), a1 = half2(av.y), a2 = half2(av.z), a3 = half2(av.w);
                            half2 b0 = Bs[k][lid.x * 4 + 0];
                            half2 b1 = Bs[k][lid.x * 4 + 1];
                            half2 b2 = Bs[k][lid.x * 4 + 2];
                            half2 b3 = Bs[k][lid.x * 4 + 3];
                            hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
                            hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
                            hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
                            hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i)
                        #pragma unroll
                        for (uint j2 = 0; j2 < 4; ++j2) acc[i][j2] += float2(hacc[i][j2]);
                }
            }
        }
    }
$epilogue
""".strip("\n"))

_K64_HIGH = Template(r"""
kernel void gemm_${format}_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_${format} [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], // M, N, K, has_bias
    device const float *bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_blocks_k = K >> 8;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[32][68];
    threadgroup half2 Bs[32][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;
    const uint ac = (tid & 3) << 3;
    const uint bp = tid >> 2;
    const uint bl = (tid & 3) << 3;
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    constexpr float W_GAIN = 16.0f;
    constexpr float INV_W_GAIN = 1.0f / 16.0f;

    for (uint sb = 0; sb < n_blocks_k; ++sb) {
$block
                {
                    ulong aoff = ulong(row0 + ar) * K + k0 + ac;
                    half4 a0 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff) : half4(0.0h);
                    half4 a1 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff + 4) : half4(0.0h);
                    As[ac + 0][ar] = a0.x; As[ac + 1][ar] = a0.y; As[ac + 2][ar] = a0.z; As[ac + 3][ar] = a0.w;
                    As[ac + 4][ar] = a1.x; As[ac + 5][ar] = a1.y; As[ac + 6][ar] = a1.z; As[ac + 7][ar] = a1.w;
                }
$decode
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                half2 hacc[4][4] = {{half2(0.0h)}};
                #pragma unroll
                for (uint k = 0; k < 32; ++k) {
                    half4 av = *reinterpret_cast<threadgroup const half4 *>(&As[k][lid.y * 4]);
                    half2 a0 = half2(av.x), a1 = half2(av.y), a2 = half2(av.z), a3 = half2(av.w);
                    half2 b0 = Bs[k][lid.x * 4 + 0];
                    half2 b1 = Bs[k][lid.x * 4 + 1];
                    half2 b2 = Bs[k][lid.x * 4 + 2];
                    half2 b3 = Bs[k][lid.x * 4 + 3];
                    hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
                    hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
                    hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
                    hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
                }
                #pragma unroll
                for (uint i = 0; i < 4; ++i)
                    #pragma unroll
                    for (uint j2 = 0; j2 < 4; ++j2) acc[i][j2] += float2(hacc[i][j2]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
$epilogue
""".strip("\n"))

_K64_HIGH_Q4K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 144;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 144;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 0)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 2)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 0)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 2)) * W_GAIN : 0.0f;

        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            // Load 8 bytes of qs once, used for both low nibble (h=0) and high nibble (h=1)!
            uchar4 q00 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + c * 32 + bl);
            uchar4 q01 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + c * 32 + bl + 4);
            uchar4 q10 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + c * 32 + bl);
            uchar4 q11 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + c * 32 + bl + 4);

            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const uint g = c * 2 + h;
                const uint k0 = sb * 256 + g * 32;
""".strip("\n"),
    r"""
                {
                    uchar s0, mn0, s1, mn1;
                    get_scale_min_k4(blk0 + 4, g, s0, mn0);
                    get_scale_min_k4(blk1 + 4, g, s1, mn1);
                    const half2 dl = half2(half(d0 * float(s0)), half(d1 * float(s1)));
                    const half2 ml = half2(half(-m0 * float(mn0)), half(-m1 * float(mn1)));
                    const uint sh = h * 4;
                    Bs[bl + 0][bp] = fma(dl, half2(half((q00.x >> sh) & 0xF), half((q10.x >> sh) & 0xF)), ml);
                    Bs[bl + 1][bp] = fma(dl, half2(half((q00.y >> sh) & 0xF), half((q10.y >> sh) & 0xF)), ml);
                    Bs[bl + 2][bp] = fma(dl, half2(half((q00.z >> sh) & 0xF), half((q10.z >> sh) & 0xF)), ml);
                    Bs[bl + 3][bp] = fma(dl, half2(half((q00.w >> sh) & 0xF), half((q10.w >> sh) & 0xF)), ml);
                    Bs[bl + 4][bp] = fma(dl, half2(half((q01.x >> sh) & 0xF), half((q11.x >> sh) & 0xF)), ml);
                    Bs[bl + 5][bp] = fma(dl, half2(half((q01.y >> sh) & 0xF), half((q11.y >> sh) & 0xF)), ml);
                    Bs[bl + 6][bp] = fma(dl, half2(half((q01.z >> sh) & 0xF), half((q11.z >> sh) & 0xF)), ml);
                    Bs[bl + 7][bp] = fma(dl, half2(half((q01.w >> sh) & 0xF), half((q11.w >> sh) & 0xF)), ml);
""".strip("\n"),
)

_K64_HIGH_Q5K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 176;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 176;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 0)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 2)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 0)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 2)) * W_GAIN : 0.0f;
        // Load high bits once per superblock (reused across all 8 groups c=0..3, h=0..1)
        const uchar4 qh00 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + bl);
        const uchar4 qh01 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + bl + 4);
        const uchar4 qh10 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + bl);
        const uchar4 qh11 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + bl + 4);

        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uchar4 q00 = *reinterpret_cast<device const uchar4 *>(blk0 + 48 + c * 32 + bl);
            uchar4 q01 = *reinterpret_cast<device const uchar4 *>(blk0 + 48 + c * 32 + bl + 4);
            uchar4 q10 = *reinterpret_cast<device const uchar4 *>(blk1 + 48 + c * 32 + bl);
            uchar4 q11 = *reinterpret_cast<device const uchar4 *>(blk1 + 48 + c * 32 + bl + 4);

            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                const uint g = c * 2 + h;
                const uint k0 = sb * 256 + g * 32;
""".strip("\n"),
    r"""
                {
                    uchar s0, mn0, s1, mn1;
                    get_scale_min_k4(blk0 + 4, g, s0, mn0);
                    get_scale_min_k4(blk1 + 4, g, s1, mn1);
                    const half2 dl = half2(half(d0 * float(s0)), half(d1 * float(s1)));
                    const half2 ml = half2(half(-m0 * float(mn0)), half(-m1 * float(mn1)));
                    const uint sh = h * 4;
                    Bs[bl + 0][bp] = fma(dl, half2(half(((q00.x >> sh) & 0xF) | (((qh00.x >> g) & 1) << 4)), half(((q10.x >> sh) & 0xF) | (((qh10.x >> g) & 1) << 4))), ml);
                    Bs[bl + 1][bp] = fma(dl, half2(half(((q00.y >> sh) & 0xF) | (((qh00.y >> g) & 1) << 4)), half(((q10.y >> sh) & 0xF) | (((qh10.y >> g) & 1) << 4))), ml);
                    Bs[bl + 2][bp] = fma(dl, half2(half(((q00.z >> sh) & 0xF) | (((qh00.z >> g) & 1) << 4)), half(((q10.z >> sh) & 0xF) | (((qh10.z >> g) & 1) << 4))), ml);
                    Bs[bl + 3][bp] = fma(dl, half2(half(((q00.w >> sh) & 0xF) | (((qh00.w >> g) & 1) << 4)), half(((q10.w >> sh) & 0xF) | (((qh10.w >> g) & 1) << 4))), ml);
                    Bs[bl + 4][bp] = fma(dl, half2(half(((q01.x >> sh) & 0xF) | (((qh01.x >> g) & 1) << 4)), half(((q11.x >> sh) & 0xF) | (((qh11.x >> g) & 1) << 4))), ml);
                    Bs[bl + 5][bp] = fma(dl, half2(half(((q01.y >> sh) & 0xF) | (((qh01.y >> g) & 1) << 4)), half(((q11.y >> sh) & 0xF) | (((qh11.y >> g) & 1) << 4))), ml);
                    Bs[bl + 6][bp] = fma(dl, half2(half(((q01.z >> sh) & 0xF) | (((qh01.z >> g) & 1) << 4)), half(((q11.z >> sh) & 0xF) | (((qh11.z >> g) & 1) << 4))), ml);
                    Bs[bl + 7][bp] = fma(dl, half2(half(((q01.w >> sh) & 0xF) | (((qh01.w >> g) & 1) << 4)), half(((q11.w >> sh) & 0xF) | (((qh11.w >> g) & 1) << 4))), ml);
""".strip("\n"),
)

_K128 = Template(r"""
kernel void gemm_${format}_128x128_db_splitk(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_${format} [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], // M, N, K, has_bias
    device const float *bias [[buffer(5)]],
    constant uint4 &kslice [[buffer(6)]], // sb_start, sb_end, is_first, is_last
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_blocks_k = K >> 8;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 128;
    const uint col0 = tgid.x * 128;

    threadgroup half As[2][16][136];
    threadgroup half2 Bs[2][16][68];

    half2 hacc[8][4];
    #pragma unroll
    for (uint i = 0; i < 8; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j) hacc[i][j] = half2(0.0h);

    const uint ar0 = (tid >> 2);
    const uint ar1 = ar0 + 64;
    const uint ac = (tid & 3) << 2;
    const bool va0 = (row0 + ar0) < M;
    const bool va1 = (row0 + ar1) < M;

    const uint bp = tid >> 2;
    const uint bl = (tid & 3) << 2;
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    constexpr float W_GAIN = 8.0f;
    constexpr float INV_W_GAIN = 1.0f / 8.0f;

    const uint a_off0 = lid.y * 4;
    const uint a_off1 = a_off0 + 64;
    const uint b_off0 = lid.x * 2;
    const uint b_off1 = b_off0 + 32;

    uint buf = 0;
    for (uint sb = kslice.x; sb < kslice.y; ++sb) {
$block
                    {
                        half4 av0 = va0 ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar0) * K + k0 + ac) : half4(0.0h);
                        half4 av1 = va1 ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar1) * K + k0 + ac) : half4(0.0h);
                        As[buf][ac + 0][ar0] = av0.x; As[buf][ac + 1][ar0] = av0.y; As[buf][ac + 2][ar0] = av0.z; As[buf][ac + 3][ar0] = av0.w;
                        As[buf][ac + 0][ar1] = av1.x; As[buf][ac + 1][ar1] = av1.y; As[buf][ac + 2][ar1] = av1.z; As[buf][ac + 3][ar1] = av1.w;
                    }
$decode
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint k = 0; k < 16; ++k) {
                        half4 av0 = *reinterpret_cast<threadgroup const half4 *>(&As[buf][k][a_off0]);
                        half4 av1 = *reinterpret_cast<threadgroup const half4 *>(&As[buf][k][a_off1]);
                        half4 bv0 = *reinterpret_cast<threadgroup const half4 *>(&Bs[buf][k][b_off0]);
                        half4 bv1 = *reinterpret_cast<threadgroup const half4 *>(&Bs[buf][k][b_off1]);
                        half2 b0 = bv0.xy, b1 = bv0.zw, b2 = bv1.xy, b3 = bv1.zw;

                        half2 a0 = half2(av0.x), a1 = half2(av0.y), a2 = half2(av0.z), a3 = half2(av0.w);
                        half2 a4 = half2(av1.x), a5 = half2(av1.y), a6 = half2(av1.z), a7 = half2(av1.w);

                        hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
                        hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
                        hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
                        hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
                        hacc[4][0] = fma(a4, b0, hacc[4][0]); hacc[4][1] = fma(a4, b1, hacc[4][1]); hacc[4][2] = fma(a4, b2, hacc[4][2]); hacc[4][3] = fma(a4, b3, hacc[4][3]);
                        hacc[5][0] = fma(a5, b0, hacc[5][0]); hacc[5][1] = fma(a5, b1, hacc[5][1]); hacc[5][2] = fma(a5, b2, hacc[5][2]); hacc[5][3] = fma(a5, b3, hacc[5][3]);
                        hacc[6][0] = fma(a6, b0, hacc[6][0]); hacc[6][1] = fma(a6, b1, hacc[6][1]); hacc[6][2] = fma(a6, b2, hacc[6][2]); hacc[6][3] = fma(a6, b3, hacc[6][3]);
                        hacc[7][0] = fma(a7, b0, hacc[7][0]); hacc[7][1] = fma(a7, b1, hacc[7][1]); hacc[7][2] = fma(a7, b2, hacc[7][2]); hacc[7][3] = fma(a7, b3, hacc[7][3]);
                    }
                    buf ^= 1;
                }
            }
        }
    }

    const uint nc0 = col0 + lid.x * 4;
    const uint nc1 = nc0 + 64;
    const bool is_first = (kslice.z != 0);
    const bool add_bias = (kslice.w != 0) && (has_bias != 0);
    #pragma unroll
    for (uint bi = 0; bi < 2; ++bi) {
        #pragma unroll
        for (uint ii = 0; ii < 4; ++ii) {
            uint i = bi * 4 + ii;
            uint mr = row0 + bi * 64 + lid.y * 4 + ii;
            if (mr < M) {
                float asc = A_scale[mr] * INV_W_GAIN;
                float2 v0 = float2(hacc[i][0]) * asc;
                float2 v1 = float2(hacc[i][1]) * asc;
                float2 v2 = float2(hacc[i][2]) * asc;
                float2 v3 = float2(hacc[i][3]) * asc;
                device float *crow = C + ulong(mr) * N;
                if (is_first) {
                    if (nc0 + 0 < N) crow[nc0 + 0] = v0.x + (add_bias ? bias[nc0 + 0] : 0.0f);
                    if (nc0 + 1 < N) crow[nc0 + 1] = v0.y + (add_bias ? bias[nc0 + 1] : 0.0f);
                    if (nc0 + 2 < N) crow[nc0 + 2] = v1.x + (add_bias ? bias[nc0 + 2] : 0.0f);
                    if (nc0 + 3 < N) crow[nc0 + 3] = v1.y + (add_bias ? bias[nc0 + 3] : 0.0f);
                    if (nc1 + 0 < N) crow[nc1 + 0] = v2.x + (add_bias ? bias[nc1 + 0] : 0.0f);
                    if (nc1 + 1 < N) crow[nc1 + 1] = v2.y + (add_bias ? bias[nc1 + 1] : 0.0f);
                    if (nc1 + 2 < N) crow[nc1 + 2] = v3.x + (add_bias ? bias[nc1 + 2] : 0.0f);
                    if (nc1 + 3 < N) crow[nc1 + 3] = v3.y + (add_bias ? bias[nc1 + 3] : 0.0f);
                } else {
                    if (nc0 + 0 < N) crow[nc0 + 0] += v0.x + (add_bias ? bias[nc0 + 0] : 0.0f);
                    if (nc0 + 1 < N) crow[nc0 + 1] += v0.y + (add_bias ? bias[nc0 + 1] : 0.0f);
                    if (nc0 + 2 < N) crow[nc0 + 2] += v1.x + (add_bias ? bias[nc0 + 2] : 0.0f);
                    if (nc0 + 3 < N) crow[nc0 + 3] += v1.y + (add_bias ? bias[nc0 + 3] : 0.0f);
                    if (nc1 + 0 < N) crow[nc1 + 0] += v2.x + (add_bias ? bias[nc1 + 0] : 0.0f);
                    if (nc1 + 1 < N) crow[nc1 + 1] += v2.y + (add_bias ? bias[nc1 + 1] : 0.0f);
                    if (nc1 + 2 < N) crow[nc1 + 2] += v3.x + (add_bias ? bias[nc1 + 2] : 0.0f);
                    if (nc1 + 3 < N) crow[nc1 + 3] += v3.y + (add_bias ? bias[nc1 + 3] : 0.0f);
                }
            }
        }
    }
}
""".strip("\n"))

_K128_Q4K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 144;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 144;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 0)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 2)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 0)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 2)) * W_GAIN : 0.0f;

        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uchar s0_lo, mn0_lo, s1_lo, mn1_lo;
            uchar s0_hi, mn0_hi, s1_hi, mn1_hi;
            get_scale_min_k4(blk0 + 4, c * 2 + 0, s0_lo, mn0_lo);
            get_scale_min_k4(blk1 + 4, c * 2 + 0, s1_lo, mn1_lo);
            get_scale_min_k4(blk0 + 4, c * 2 + 1, s0_hi, mn0_hi);
            get_scale_min_k4(blk1 + 4, c * 2 + 1, s1_hi, mn1_hi);
            const half2 dl_lo = half2(half(d0 * float(s0_lo)), half(d1 * float(s1_lo)));
            const half2 ml_lo = half2(half(-m0 * float(mn0_lo)), half(-m1 * float(mn1_lo)));
            const half2 dl_hi = half2(half(d0 * float(s0_hi)), half(d1 * float(s1_hi)));
            const half2 ml_hi = half2(half(-m0 * float(mn0_hi)), half(-m1 * float(mn1_hi)));

            #pragma unroll
            for (uint sub = 0; sub < 2; ++sub) {
                uchar4 q0 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + c * 32 + sub * 16 + bl);
                uchar4 q1 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + c * 32 + sub * 16 + bl);

                #pragma unroll
                for (uint h = 0; h < 2; ++h) {
                    const uint g = c * 2 + h;
                    const uint k0 = sb * 256 + g * 32 + sub * 16;
""".strip("\n"),
    r"""
                    {
                        const half2 dl = (h == 0) ? dl_lo : dl_hi;
                        const half2 ml = (h == 0) ? ml_lo : ml_hi;
                        const uint sh = h * 4;
                        Bs[buf][bl + 0][bp] = fma(dl, half2(half((q0.x >> sh) & 0xF), half((q1.x >> sh) & 0xF)), ml);
                        Bs[buf][bl + 1][bp] = fma(dl, half2(half((q0.y >> sh) & 0xF), half((q1.y >> sh) & 0xF)), ml);
                        Bs[buf][bl + 2][bp] = fma(dl, half2(half((q0.z >> sh) & 0xF), half((q1.z >> sh) & 0xF)), ml);
                        Bs[buf][bl + 3][bp] = fma(dl, half2(half((q0.w >> sh) & 0xF), half((q1.w >> sh) & 0xF)), ml);
""".strip("\n"),
)

_K128_Q5K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 176;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 176;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 0)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 2)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 0)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 2)) * W_GAIN : 0.0f;
        const uchar4 qh0_lo = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + bl);
        const uchar4 qh0_hi = *reinterpret_cast<device const uchar4 *>(blk0 + 32 + bl);
        const uchar4 qh1_lo = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + bl);
        const uchar4 qh1_hi = *reinterpret_cast<device const uchar4 *>(blk1 + 32 + bl);

        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uchar s0_lo, mn0_lo, s1_lo, mn1_lo;
            uchar s0_hi, mn0_hi, s1_hi, mn1_hi;
            get_scale_min_k4(blk0 + 4, c * 2 + 0, s0_lo, mn0_lo);
            get_scale_min_k4(blk1 + 4, c * 2 + 0, s1_lo, mn1_lo);
            get_scale_min_k4(blk0 + 4, c * 2 + 1, s0_hi, mn0_hi);
            get_scale_min_k4(blk1 + 4, c * 2 + 1, s1_hi, mn1_hi);
            const half2 dl_lo = half2(half(d0 * float(s0_lo)), half(d1 * float(s1_lo)));
            const half2 ml_lo = half2(half(-m0 * float(mn0_lo)), half(-m1 * float(mn1_lo)));
            const half2 dl_hi = half2(half(d0 * float(s0_hi)), half(d1 * float(s1_hi)));
            const half2 ml_hi = half2(half(-m0 * float(mn0_hi)), half(-m1 * float(mn1_hi)));

            #pragma unroll
            for (uint sub = 0; sub < 2; ++sub) {
                uchar4 q0 = *reinterpret_cast<device const uchar4 *>(blk0 + 48 + c * 32 + sub * 16 + bl);
                uchar4 q1 = *reinterpret_cast<device const uchar4 *>(blk1 + 48 + c * 32 + sub * 16 + bl);
                const uchar4 qh0 = (sub == 0) ? qh0_lo : qh0_hi;
                const uchar4 qh1 = (sub == 0) ? qh1_lo : qh1_hi;

                #pragma unroll
                for (uint h = 0; h < 2; ++h) {
                    const uint g = c * 2 + h;
                    const uint k0 = sb * 256 + g * 32 + sub * 16;
""".strip("\n"),
    r"""
                    {
                        const half2 dl = (h == 0) ? dl_lo : dl_hi;
                        const half2 ml = (h == 0) ? ml_lo : ml_hi;
                        const uint sh = h * 4;
                        Bs[buf][bl + 0][bp] = fma(dl, half2(half(((q0.x >> sh) & 0xF) | (((qh0.x >> g) & 1) << 4)), half(((q1.x >> sh) & 0xF) | (((qh1.x >> g) & 1) << 4))), ml);
                        Bs[buf][bl + 1][bp] = fma(dl, half2(half(((q0.y >> sh) & 0xF) | (((qh0.y >> g) & 1) << 4)), half(((q1.y >> sh) & 0xF) | (((qh1.y >> g) & 1) << 4))), ml);
                        Bs[buf][bl + 2][bp] = fma(dl, half2(half(((q0.z >> sh) & 0xF) | (((qh0.z >> g) & 1) << 4)), half(((q1.z >> sh) & 0xF) | (((qh1.z >> g) & 1) << 4))), ml);
                        Bs[buf][bl + 3][bp] = fma(dl, half2(half(((q0.w >> sh) & 0xF) | (((qh0.w >> g) & 1) << 4)), half(((q1.w >> sh) & 0xF) | (((qh1.w >> g) & 1) << 4))), ml);
""".strip("\n"),
)

_K64_LOW_SUBTILES = r"""
                #pragma unroll
                for (uint jpair = 0; jpair < 2; ++jpair) {
                    half2 hacc[4][4] = {{half2(0.0h)}};
                    #pragma unroll
                    for (uint jsub = 0; jsub < 2; ++jsub) {
                        const uint j = jpair * 2 + jsub;
                        const uint k0 = sb * 256 + c * 128 + j * 32 + h * 16;
""".strip("\n")

_K128_SUBTILES = r"""
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint k0 = sb * 256 + c * 128 + j * 32 + h * 16;
""".strip("\n")

_K_LOW_Q2K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 84;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 84;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 80)) * W_GAIN : 0.0f;
        const float m0 = v0 ? float(load_unaligned_half(blk0 + 82)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 80)) * W_GAIN : 0.0f;
        const float m1 = v1 ? float(load_unaligned_half(blk1 + 82)) * W_GAIN : 0.0f;

        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                uchar4 q0 = *reinterpret_cast<device const uchar4 *>(blk0 + 16 + c * 32 + h * 16 + bl);
                uchar4 q1 = *reinterpret_cast<device const uchar4 *>(blk1 + 16 + c * 32 + h * 16 + bl);
""".strip("\n"),
    r"""
                    {
                        const uint g = c * 8 + j * 2 + h;
                        const uchar sc0 = blk0[g];
                        const uchar sc1 = blk1[g];
                        const half2 dl = half2(half(d0 * float(sc0 & 0x0F)), half(d1 * float(sc1 & 0x0F)));
                        const half2 ml = half2(half(-m0 * float(sc0 >> 4)), half(-m1 * float(sc1 >> 4)));
                        const uint sh = j * 2;
                        Bs$buffer[bl + 0][bp] = fma(dl, half2(half((q0.x >> sh) & 3), half((q1.x >> sh) & 3)), ml);
                        Bs$buffer[bl + 1][bp] = fma(dl, half2(half((q0.y >> sh) & 3), half((q1.y >> sh) & 3)), ml);
                        Bs$buffer[bl + 2][bp] = fma(dl, half2(half((q0.z >> sh) & 3), half((q1.z >> sh) & 3)), ml);
                        Bs$buffer[bl + 3][bp] = fma(dl, half2(half((q0.w >> sh) & 3), half((q1.w >> sh) & 3)), ml);
""".strip("\n"),
)

_K_LOW_Q3K = (
    r"""
        device const uchar *blk0 = B_${format} + (ulong(min(n0, N - 1)) * n_blocks_k + sb) * 110;
        device const uchar *blk1 = B_${format} + (ulong(min(n1, N - 1)) * n_blocks_k + sb) * 110;
        const float d0 = v0 ? float(load_unaligned_half(blk0 + 108)) * W_GAIN : 0.0f;
        const float d1 = v1 ? float(load_unaligned_half(blk1 + 108)) * W_GAIN : 0.0f;

        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                uchar4 hm0 = load_unaligned_uchar4(blk0 + h * 16 + bl);
                uchar4 hm1 = load_unaligned_uchar4(blk1 + h * 16 + bl);
                uchar4 q0 = load_unaligned_uchar4(blk0 + 32 + c * 32 + h * 16 + bl);
                uchar4 q1 = load_unaligned_uchar4(blk1 + 32 + c * 32 + h * 16 + bl);
""".strip("\n"),
    r"""
                    {
                        const uint g = c * 8 + j * 2 + h;
                        const int s0 = get_${format}_scale(blk0 + 96, g);
                        const int s1 = get_${format}_scale(blk1 + 96, g);
                        const half2 dl = half2(half(d0 * float(s0)), half(d1 * float(s1)));
                        const uint sh = j * 2;
                        const uint hsh = c * 4 + j;
                        int w00 = int((q0.x >> sh) & 3) - (int(((hm0.x >> hsh) & 1) ^ 1) << 2);
                        int w10 = int((q1.x >> sh) & 3) - (int(((hm1.x >> hsh) & 1) ^ 1) << 2);
                        int w01 = int((q0.y >> sh) & 3) - (int(((hm0.y >> hsh) & 1) ^ 1) << 2);
                        int w11 = int((q1.y >> sh) & 3) - (int(((hm1.y >> hsh) & 1) ^ 1) << 2);
                        int w02 = int((q0.z >> sh) & 3) - (int(((hm0.z >> hsh) & 1) ^ 1) << 2);
                        int w12 = int((q1.z >> sh) & 3) - (int(((hm1.z >> hsh) & 1) ^ 1) << 2);
                        int w03 = int((q0.w >> sh) & 3) - (int(((hm0.w >> hsh) & 1) ^ 1) << 2);
                        int w13 = int((q1.w >> sh) & 3) - (int(((hm1.w >> hsh) & 1) ^ 1) << 2);
                        Bs$buffer[bl + 0][bp] = dl * half2(half(w00), half(w10));
                        Bs$buffer[bl + 1][bp] = dl * half2(half(w01), half(w11));
                        Bs$buffer[bl + 2][bp] = dl * half2(half(w02), half(w12));
                        Bs$buffer[bl + 3][bp] = dl * half2(half(w03), half(w13));
""".strip("\n"),
)


def _k_low_fragments(fragments: tuple[str, str], *, split: bool) -> tuple[str, str]:
    block, decode = fragments
    if split:
        return f"{block}\n\n{_K128_SUBTILES}", decode.replace("$buffer", "[buf]")
    decode = "\n".join("    " + line for line in decode.splitlines())
    return f"{block}\n\n{_K64_LOW_SUBTILES}", decode.replace("$buffer", "")


def _k_quant_kernel(template: Template, quant: str, fragments: tuple[str, str]) -> str:
    block, decode = (Template(fragment).substitute(format = quant) for fragment in fragments)
    return template.substitute(
        format = quant, block = block, decode = decode, epilogue = _K64_EPILOGUE
    )


_K_QUANT_KERNELS = "\n\n".join(
    _k_quant_kernel(template, quant, fragments)
    for template, quant, fragments in (
        (_K64_LOW, "q2k", _k_low_fragments(_K_LOW_Q2K, split = False)),
        (_K64_LOW, "q3k", _k_low_fragments(_K_LOW_Q3K, split = False)),
        (_K64_HIGH, "q4k", _K64_HIGH_Q4K),
        (_K64_HIGH, "q5k", _K64_HIGH_Q5K),
        (_K128, "q2k", _k_low_fragments(_K_LOW_Q2K, split = True)),
        (_K128, "q3k", _k_low_fragments(_K_LOW_Q3K, split = True)),
        (_K128, "q4k", _K128_Q4K),
        (_K128, "q5k", _K128_Q5K),
    )
)


_METAL_SRC = Template(r"""
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// 1. Single-pass per-row dynamic activation scaler: fp32 [M, K] -> half [M, K] + fp32 scale [M]
//    Guarantees |X_h[m, k]| <= target_max for any finite input magnitude (no fp16 overflow).
// ---------------------------------------------------------------------------
kernel void scale_rows_to_half_f32(
    device const float *X [[buffer(0)]],
    device half *X_h [[buffer(1)]],
    device float *scales [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], // M, K, 0, 0
    constant float &inv_target [[buffer(4)]],
    uint bid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint M = dims.x;
    const uint K = dims.y;
    if (bid >= M) return;
    device const float *row = X + ulong(bid) * K;
    float local_max = 0.0f;
    for (uint k = tid; k < K; k += 256) {
        local_max = fmax(local_max, fabs(row[k]));
    }
    threadgroup float smax[8];
    float sg_max = simd_max(local_max);
    if ((tid & 31) == 0) smax[tid >> 5] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = (tid < 8) ? smax[tid] : 0.0f;
    rmax = simd_max(rmax);
    if (tid == 0) smax[0] = fmax(rmax, 1e-12f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = smax[0] * inv_target;
    if (tid == 0) scales[bid] = sc;
    const float inv_sc = 1.0f / sc;
    device half *dst = X_h + ulong(bid) * K;
    for (uint k = tid; k < K; k += 256) {
        dst[k] = half(row[k] * inv_sc);
    }
}

// Helper: safe unaligned little-endian half load from byte pointer
inline half load_unaligned_half(device const uchar *p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return as_type<half>(bits);
}

// ---------------------------------------------------------------------------
// 2. Fused INT8 weight-only GEMM: C[M, N] = (A_h * A_scale) @ (B_i8 * B_scale)^T + bias
//    High-occupancy 64x128 tile (16x16 threads, 4x4 half2 per thread, fp32 accum every 32 K).
//    A_h scaled to [-1.0, 1.0], B_i8 in [-127, 127] => max sum over 32 K <= 4064 << 65504.
//    Requires K % 32 == 0; arbitrary M >= 1, N >= 1.
// ---------------------------------------------------------------------------
kernel void gemm_int8_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const char *B_i8 [[buffer(2)]],
    device const float *B_scale [[buffer(3)]],
    device float *C [[buffer(4)]],
    constant uint4 &dims [[buffer(5)]], // M, N, K, has_bias
    device const float *bias [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[32][68];
    threadgroup half2 Bs[32][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;         // 0..63
    const uint ac = (tid & 3) << 3;   // 0, 8, 16, 24
    const uint bp = tid >> 2;         // 0..63
    const uint bc = (tid & 3) << 3;   // 0, 8, 16, 24
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    for (uint k0 = 0; k0 < K; k0 += 32) {
        {
            ulong aoff = ulong(row0 + ar) * K + k0 + ac;
            half4 a0 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff) : half4(0.0h);
            half4 a1 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff + 4) : half4(0.0h);
            As[ac + 0][ar] = a0.x; As[ac + 1][ar] = a0.y; As[ac + 2][ar] = a0.z; As[ac + 3][ar] = a0.w;
            As[ac + 4][ar] = a1.x; As[ac + 5][ar] = a1.y; As[ac + 6][ar] = a1.z; As[ac + 7][ar] = a1.w;
        }
        {
            char4 b00 = v0 ? *reinterpret_cast<device const char4 *>(B_i8 + ulong(n0) * K + k0 + bc) : char4(0);
            char4 b01 = v0 ? *reinterpret_cast<device const char4 *>(B_i8 + ulong(n0) * K + k0 + bc + 4) : char4(0);
            char4 b10 = v1 ? *reinterpret_cast<device const char4 *>(B_i8 + ulong(n1) * K + k0 + bc) : char4(0);
            char4 b11 = v1 ? *reinterpret_cast<device const char4 *>(B_i8 + ulong(n1) * K + k0 + bc + 4) : char4(0);
            Bs[bc + 0][bp] = half2(half(b00.x), half(b10.x));
            Bs[bc + 1][bp] = half2(half(b00.y), half(b10.y));
            Bs[bc + 2][bp] = half2(half(b00.z), half(b10.z));
            Bs[bc + 3][bp] = half2(half(b00.w), half(b10.w));
            Bs[bc + 4][bp] = half2(half(b01.x), half(b11.x));
            Bs[bc + 5][bp] = half2(half(b01.y), half(b11.y));
            Bs[bc + 6][bp] = half2(half(b01.z), half(b11.z));
            Bs[bc + 7][bp] = half2(half(b01.w), half(b11.w));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half2 hacc[4][4] = {{half2(0.0h)}};
        #pragma unroll
        for (uint k = 0; k < 32; ++k) {
            half4 av = *reinterpret_cast<threadgroup const half4 *>(&As[k][lid.y * 4]);
            half2 a0 = half2(av.x), a1 = half2(av.y), a2 = half2(av.z), a3 = half2(av.w);
            half2 b0 = Bs[k][lid.x * 4 + 0];
            half2 b1 = Bs[k][lid.x * 4 + 1];
            half2 b2 = Bs[k][lid.x * 4 + 2];
            half2 b3 = Bs[k][lid.x * 4 + 3];
            hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
            hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
            hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
            hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            #pragma unroll
            for (uint j = 0; j < 4; ++j) acc[i][j] += float2(hacc[i][j]);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint nc = col0 + lid.x * 8;
    float2 ws[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint c0 = nc + j * 2;
        ws[j] = float2(c0 < N ? B_scale[c0] : 0.0f, (c0 + 1) < N ? B_scale[c0 + 1] : 0.0f);
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uint mr = row0 + lid.y * 4 + i;
        if (mr < M) {
            float asc = A_scale[mr];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint c0 = nc + j * 2;
                float2 v = acc[i][j] * (asc * ws[j]);
                if (c0 < N) C[ulong(mr) * N + c0] = v.x + (has_bias ? bias[c0] : 0.0f);
                if (c0 + 1 < N) C[ulong(mr) * N + c0 + 1] = v.y + (has_bias ? bias[c0 + 1] : 0.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. Fused Group-64 Symmetric INT4 GEMM (0 MB weight buffer, 4.5 bits/weight!)
//     B_q4: uint8[N, K/2], low nibble = even k + 8, high nibble = odd k + 8 (q in [-7, +7]).
//     B_scale: float32[N, K/64], per-group-of-64 scale.
//     W_GAIN=16.0 keeps tiny weights above fp16 subnormals; fp32 promotion every 32 K.
//     Requires K % 64 == 0; arbitrary M >= 1, N >= 1.
// ---------------------------------------------------------------------------
kernel void gemm_int4_g64_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_q4 [[buffer(2)]],
    device const float *B_scale [[buffer(3)]],
    device float *C [[buffer(4)]],
    constant uint4 &dims [[buffer(5)]], // M, N, K, has_bias
    device const float *bias [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_groups = K >> 6;
    const uint half_k = K >> 1;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[32][68];
    threadgroup half2 Bs[32][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;          // 0..63
    const uint ac = (tid & 3) << 3;    // 0, 8, 16, 24
    const uint bp = tid >> 2;          // 0..63 (col pair)
    const uint bl = (tid & 3) << 2;    // 0, 4, 8, 12 packed bytes = 8 K-elems
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;
    const ulong b_row0 = ulong(min(n0, N - 1)) * half_k;
    const ulong b_row1 = ulong(min(n1, N - 1)) * half_k;
    const ulong s_row0 = ulong(min(n0, N - 1)) * n_groups;
    const ulong s_row1 = ulong(min(n1, N - 1)) * n_groups;

    constexpr float W_GAIN = 16.0f;
    constexpr float INV_W_GAIN = 1.0f / 16.0f;

    for (uint g = 0; g < n_groups; ++g) {
        const half2 ds = half2(
            half(v0 ? B_scale[s_row0 + g] * W_GAIN : 0.0f),
            half(v1 ? B_scale[s_row1 + g] * W_GAIN : 0.0f)
        );

        #pragma unroll
        for (uint sub = 0; sub < 2; ++sub) {
            const uint k0 = (g << 6) + (sub << 5);
            {
                half4 a0 = valid_a ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar) * K + k0 + ac) : half4(0.0h);
                half4 a1 = valid_a ? *reinterpret_cast<device const half4 *>(A + ulong(row0 + ar) * K + k0 + ac + 4) : half4(0.0h);
                As[ac + 0][ar] = a0.x; As[ac + 1][ar] = a0.y; As[ac + 2][ar] = a0.z; As[ac + 3][ar] = a0.w;
                As[ac + 4][ar] = a1.x; As[ac + 5][ar] = a1.y; As[ac + 6][ar] = a1.z; As[ac + 7][ar] = a1.w;
            }
            {
                const ulong off = ulong(g * 32 + sub * 16 + bl);
                uchar4 p0 = *reinterpret_cast<device const uchar4 *>(B_q4 + b_row0 + off);
                uchar4 p1 = *reinterpret_cast<device const uchar4 *>(B_q4 + b_row1 + off);
                const uint kdst = bl << 1;
                Bs[kdst + 0][bp] = ds * half2(half(int(p0.x & 0x0F) - 8), half(int(p1.x & 0x0F) - 8));
                Bs[kdst + 1][bp] = ds * half2(half(int(p0.x >> 4)   - 8), half(int(p1.x >> 4)   - 8));
                Bs[kdst + 2][bp] = ds * half2(half(int(p0.y & 0x0F) - 8), half(int(p1.y & 0x0F) - 8));
                Bs[kdst + 3][bp] = ds * half2(half(int(p0.y >> 4)   - 8), half(int(p1.y >> 4)   - 8));
                Bs[kdst + 4][bp] = ds * half2(half(int(p0.z & 0x0F) - 8), half(int(p1.z & 0x0F) - 8));
                Bs[kdst + 5][bp] = ds * half2(half(int(p0.z >> 4)   - 8), half(int(p1.z >> 4)   - 8));
                Bs[kdst + 6][bp] = ds * half2(half(int(p0.w & 0x0F) - 8), half(int(p1.w & 0x0F) - 8));
                Bs[kdst + 7][bp] = ds * half2(half(int(p0.w >> 4)   - 8), half(int(p1.w >> 4)   - 8));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            half2 hacc[4][4] = {{half2(0.0h)}};
            #pragma unroll
            for (uint k = 0; k < 32; ++k) {
                half4 av = *reinterpret_cast<threadgroup const half4 *>(&As[k][lid.y * 4]);
                half2 a0 = half2(av.x), a1 = half2(av.y), a2 = half2(av.z), a3 = half2(av.w);
                half2 b0 = Bs[k][lid.x * 4 + 0];
                half2 b1 = Bs[k][lid.x * 4 + 1];
                half2 b2 = Bs[k][lid.x * 4 + 2];
                half2 b3 = Bs[k][lid.x * 4 + 3];
                hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
                hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
                hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
                hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
            }
            #pragma unroll
            for (uint i = 0; i < 4; ++i)
                #pragma unroll
                for (uint j = 0; j < 4; ++j) acc[i][j] += float2(hacc[i][j]);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
$int4_epilogue

inline uchar4 load_unaligned_uchar4(device const uchar *p) {
    return uchar4(p[0], p[1], p[2], p[3]);
}

inline int get_q3k_scale(device const uchar *sc, uint g) {
    uchar lo = (g < 8) ? (sc[g] & 0x0F) : (sc[g - 8] >> 4);
    uchar hi = (sc[8 + (g & 3)] >> (2 * (g >> 2))) & 0x03;
    return int(lo | (hi << 4)) - 32;
}

inline void get_scale_min_k4(device const uchar *sc, uint j, thread uchar &s_out, thread uchar &m_out) {
    if (j < 4) {
        s_out = sc[j] & 63;
        m_out = sc[j + 4] & 63;
    } else {
        s_out = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
        m_out = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

// One workgroup per output channel. Normalize using a bound from the
// packed block headers, then write fp16 directly to the scratch matrix.
// For any input with |a| <= 2, the scaled dot product is bounded by 32768.
kernel void dequant_gguf_rows_half(
    device const uchar *packed [[buffer(0)]],
    device half *weight [[buffer(1)]],
    device float *scales [[buffer(2)]],
    constant uint4 &dims [[buffer(3)]], // K, blocks/row, is_q2, unused
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint K = dims.x, blocks = dims.y;
    const bool q2 = dims.z != 0;
    const uint bytes = q2 ? 84 : 34;
    device const uchar *src = packed + ulong(row) * blocks * bytes;
    device half *dst = weight + ulong(row) * K;

    float upper = 0.0f;
    for (uint b = tid; b < blocks; b += 64) {
        device const uchar *p = src + b * bytes;
        const float d = fabs(float(load_unaligned_half(p + (q2 ? 80 : 0))));
        const float bound = q2 ? (45.0f * d + 15.0f * fabs(float(load_unaligned_half(p + 82))))
                               : (128.0f * d);
        upper = fmax(upper, bound);
    }
    threadgroup float maxima[2];
    const float simd_upper = simd_max(upper);
    if ((tid & 31) == 0) maxima[tid >> 5] = simd_upper;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = fmax(fmax(maxima[0], maxima[1]), 1e-12f)
                      * fmax(1.0f, float(K) / 16384.0f);
    if (tid == 0) scales[row] = scale;
    const float inv_scale = 1.0f / scale;

    if (q2) {
        const uint c = tid >> 5, h = (tid >> 4) & 1, l = tid & 15;
        for (uint b = 0; b < blocks; ++b) {
            device const uchar *p = src + b * 84;
            const float d = float(load_unaligned_half(p + 80));
            const float dmin = float(load_unaligned_half(p + 82));
            const uchar q = p[16 + c * 32 + h * 16 + l];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const uchar sc = p[c * 8 + j * 2 + h];
                const float w = fma(d * float(sc & 15), float((q >> (j * 2)) & 3),
                                    -dmin * float(sc >> 4));
                dst[b * 256 + c * 128 + j * 32 + h * 16 + l] = half(w * inv_scale);
            }
        }
    } else {
        const uint lane = tid & 31;
        for (uint b = tid >> 5; b < blocks; b += 2) {
            device const uchar *p = src + b * 34;
            const float d = float(load_unaligned_half(p));
            const float q = float(reinterpret_cast<device const char *>(p + 2)[lane]);
            dst[b * 32 + lane] = half(d * q * inv_scale);
        }
    }
}

$k_quants

// ---------------------------------------------------------------------------
// 5. Fused Q8_0 GGUF GEMM (0 MB weight buffer!)
//    block_q8_0 (34 bytes / 32 elems): half d [0..1], int8 qs[32] [2..33].
//    Requires K % 32 == 0; arbitrary M >= 1, N >= 1.
// ---------------------------------------------------------------------------
kernel void gemm_q80_64x128_h2(
    device const half *A [[buffer(0)]],
    device const float *A_scale [[buffer(1)]],
    device const uchar *B_q80 [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant uint4 &dims [[buffer(4)]], // M, N, K, has_bias
    device const float *bias [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    const uint M = dims.x, N = dims.y, K = dims.z, has_bias = dims.w;
    const uint n_blocks_k = K >> 5;
    const uint tid = lid.y * 16 + lid.x;
    const uint row0 = tgid.y * 64;
    const uint col0 = tgid.x * 128;

    threadgroup half As[32][68];
    threadgroup half2 Bs[32][66];

    float2 acc[4][4] = {{float2(0.0f)}};

    const uint ar = tid >> 2;
    const uint ac = (tid & 3) << 3;
    const uint bp = tid >> 2;
    const uint bl = (tid & 3) << 3;
    const uint n0 = col0 + bp * 2;
    const uint n1 = n0 + 1;
    const bool valid_a = (row0 + ar) < M;
    const bool v0 = n0 < N;
    const bool v1 = n1 < N;

    constexpr float W_GAIN = 16.0f;
    constexpr float INV_W_GAIN = 1.0f / 16.0f;

    for (uint blk = 0; blk < n_blocks_k; ++blk) {
        const uint k0 = blk * 32;
        {
            ulong aoff = ulong(row0 + ar) * K + k0 + ac;
            half4 a0 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff) : half4(0.0h);
            half4 a1 = valid_a ? *reinterpret_cast<device const half4 *>(A + aoff + 4) : half4(0.0h);
            As[ac + 0][ar] = a0.x; As[ac + 1][ar] = a0.y; As[ac + 2][ar] = a0.z; As[ac + 3][ar] = a0.w;
            As[ac + 4][ar] = a1.x; As[ac + 5][ar] = a1.y; As[ac + 6][ar] = a1.z; As[ac + 7][ar] = a1.w;
        }
        {
            device const uchar *p0 = B_q80 + (ulong(min(n0, N - 1)) * n_blocks_k + blk) * 34;
            device const uchar *p1 = B_q80 + (ulong(min(n1, N - 1)) * n_blocks_k + blk) * 34;
            const half2 d = half2(
                v0 ? half(float(load_unaligned_half(p0)) * W_GAIN) : 0.0h,
                v1 ? half(float(load_unaligned_half(p1)) * W_GAIN) : 0.0h
            );
            device const char *q0 = reinterpret_cast<device const char *>(p0 + 2 + bl);
            device const char *q1 = reinterpret_cast<device const char *>(p1 + 2 + bl);
            #pragma unroll
            for (uint e = 0; e < 8; ++e) {
                Bs[bl + e][bp] = d * half2(half(q0[e]), half(q1[e]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        half2 hacc[4][4] = {{half2(0.0h)}};
        #pragma unroll
        for (uint k = 0; k < 32; ++k) {
            half4 av = *reinterpret_cast<threadgroup const half4 *>(&As[k][lid.y * 4]);
            half2 a0 = half2(av.x), a1 = half2(av.y), a2 = half2(av.z), a3 = half2(av.w);
            half2 b0 = Bs[k][lid.x * 4 + 0];
            half2 b1 = Bs[k][lid.x * 4 + 1];
            half2 b2 = Bs[k][lid.x * 4 + 2];
            half2 b3 = Bs[k][lid.x * 4 + 3];
            hacc[0][0] = fma(a0, b0, hacc[0][0]); hacc[0][1] = fma(a0, b1, hacc[0][1]); hacc[0][2] = fma(a0, b2, hacc[0][2]); hacc[0][3] = fma(a0, b3, hacc[0][3]);
            hacc[1][0] = fma(a1, b0, hacc[1][0]); hacc[1][1] = fma(a1, b1, hacc[1][1]); hacc[1][2] = fma(a1, b2, hacc[1][2]); hacc[1][3] = fma(a1, b3, hacc[1][3]);
            hacc[2][0] = fma(a2, b0, hacc[2][0]); hacc[2][1] = fma(a2, b1, hacc[2][1]); hacc[2][2] = fma(a2, b2, hacc[2][2]); hacc[2][3] = fma(a2, b3, hacc[2][3]);
            hacc[3][0] = fma(a3, b0, hacc[3][0]); hacc[3][1] = fma(a3, b1, hacc[3][1]); hacc[3][2] = fma(a3, b2, hacc[3][2]); hacc[3][3] = fma(a3, b3, hacc[3][3]);
        }
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            #pragma unroll
            for (uint j2 = 0; j2 < 4; ++j2) acc[i][j2] += float2(hacc[i][j2]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
$epilogue

""").substitute(
    epilogue = _K64_EPILOGUE,
    int4_epilogue = _K64_EPILOGUE.replace("j2", "j"),
    k_quants = _K_QUANT_KERNELS,
)


def _get_lib() -> Any:
    global _LIB, _LIB_ERROR
    if _LIB is not None:
        return _LIB
    if _LIB_ERROR is not None:
        return None
    with _LOCK:
        if _LIB is not None:
            return _LIB
        if _LIB_ERROR is not None:
            return None
        try:
            import torch

            if not hasattr(torch.mps, "compile_shader"):
                _LIB_ERROR = "torch.mps.compile_shader unavailable"
                return None
            _LIB = torch.mps.compile_shader(_METAL_SRC)
            return _LIB
        except Exception as exc:  # noqa: BLE001
            _LIB_ERROR = str(exc)
            return None


@functools.lru_cache(maxsize = 1)
def _dummy_bias_mps() -> Any:
    import torch

    return torch.zeros(1, dtype = torch.float32, device = "mps")


@functools.lru_cache(maxsize = 64)
def _kslice_tensor(s0: int, s1: int, is_first: bool, is_last: bool) -> Any:
    import torch

    return torch.tensor(
        [s0, s1, 1 if is_first else 0, 1 if is_last else 0],
        dtype = torch.uint32,
        device = "mps",
    )


def _scale_activations_to_half(x2: Any, target_max: float) -> tuple[Any, Any]:
    import torch

    lib = _get_lib()
    M, K = int(x2.shape[0]), int(x2.shape[1])
    x32 = x2.contiguous() if x2.dtype == torch.float32 else x2.to(torch.float32).contiguous()
    x_h = torch.empty((M, K), dtype = torch.float16, device = x32.device)
    a_sc = torch.empty((M,), dtype = torch.float32, device = x32.device)
    dims = torch.tensor([M, K, 0, 0], dtype = torch.uint32, device = x32.device)
    lib.scale_rows_to_half_f32(
        x32, x_h, a_sc, dims, float(1.0 / target_max), threads = M * 256, group_size = 256
    )
    return x_h, a_sc


def int8_linear_mps(
    x: Any,
    weight_i8: Any,
    weight_scale: Any,
    bias: Any = None,
) -> Optional[Any]:
    """Fused INT8 weight-only linear on MPS with 0 MB weight buffer. Returns None if ineligible."""
    if not metal_rdna_enabled():
        return None
    lib = _get_lib()
    if lib is None:
        return None
    import torch

    if x.device.type != "mps" or weight_i8.device.type != "mps" or x.numel() == 0:
        return None
    N, K = int(weight_i8.shape[0]), int(weight_i8.shape[1])
    if K % 32 != 0:
        return None
    orig_dtype = x.dtype
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    M = int(x2.shape[0])
    w_q = weight_i8.contiguous()
    w_sc = (
        weight_scale.view(torch.float32).reshape(-1).to(device = x.device, dtype = torch.float32).contiguous()
    )
    has_bias = 1 if bias is not None else 0
    b_f32 = (
        bias.to(device = x.device, dtype = torch.float32).reshape(-1).contiguous()
        if bias is not None
        else _dummy_bias_mps()
    )

    x_h, a_sc = _scale_activations_to_half(x2, target_max = 1.0)
    out = torch.empty((M, N), dtype = torch.float32, device = x.device)
    dims = torch.tensor([M, N, K, has_bias], dtype = torch.uint32, device = x.device)
    grid = (((N + 127) // 128) * 16, ((M + 63) // 64) * 16, 1)
    lib.gemm_int8_64x128_h2(
        x_h, a_sc, w_q, w_sc, out, dims, b_f32, threads = grid, group_size = (16, 16, 1)
    )
    if orig_dtype != torch.float32:
        out = out.to(orig_dtype)
    return out.reshape(*orig_shape[:-1], N)


def discrete_mps_te_bits() -> int:
    """Default text-encoder quantization bit width on discrete MPS: 4 (ConvRot INT4 + mmap cache)
    or 8 (INT8). Override with UNSLOTH_MPS_DISCRETE_TE_BITS=4|8."""
    raw = (os.environ.get("UNSLOTH_MPS_DISCRETE_TE_BITS") or "4").strip().lower()
    if raw in ("8", "int8"):
        return 8
    return 4


def int4_g64_linear_mps(
    x: Any,
    weight_q4: Any,
    weight_scale: Any,
    bias: Any = None,
) -> Optional[Any]:
    """Fused Group-64 Symmetric INT4 weight-only linear on MPS with 0 MB weight buffer."""
    if not metal_rdna_enabled():
        return None
    lib = _get_lib()
    if lib is None:
        return None
    import torch

    if x.device.type != "mps" or weight_q4.device.type != "mps" or x.numel() == 0:
        return None
    N, half_k = int(weight_q4.shape[0]), int(weight_q4.shape[1])
    K = half_k * 2
    if K % 64 != 0:
        return None
    orig_dtype = x.dtype
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    M = int(x2.shape[0])
    w_q = weight_q4.contiguous().view(torch.uint8)
    w_sc = weight_scale.to(device = x.device, dtype = torch.float32).contiguous()
    has_bias = 1 if bias is not None else 0
    b_f32 = (
        bias.to(device = x.device, dtype = torch.float32).reshape(-1).contiguous()
        if bias is not None
        else _dummy_bias_mps()
    )

    x_h, a_sc = _scale_activations_to_half(x2, target_max = 2.0)
    out = torch.empty((M, N), dtype = torch.float32, device = x.device)
    dims = torch.tensor([M, N, K, has_bias], dtype = torch.uint32, device = x.device)
    grid = (((N + 127) // 128) * 16, ((M + 63) // 64) * 16, 1)
    lib.gemm_int4_g64_64x128_h2(
        x_h, a_sc, w_q, w_sc, out, dims, b_f32, threads = grid, group_size = (16, 16, 1)
    )
    if orig_dtype != torch.float32:
        out = out.to(orig_dtype)
    return out.reshape(*orig_shape[:-1], N)


def pack_int4_g64_cpu(w_f32: Any) -> tuple[Any, Any]:
    """Pack float32 [N, K] (K % 64 == 0) into group-64 symmetric uint8 [N, K/2] + float32 [N, K/64]."""
    import torch

    N, K = int(w_f32.shape[0]), int(w_f32.shape[1])
    wg = w_f32.reshape(N, K // 64, 64)
    scales = wg.abs().amax(dim = -1).clamp(min = 1e-8) / 7.0
    q = torch.round(wg / scales.unsqueeze(-1)).clamp(-7.0, 7.0).to(torch.int16) + 8
    q2 = q.reshape(N, K // 2, 2)
    packed = (q2[..., 0] | (q2[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scales.to(torch.float32).contiguous()


def unpack_int4_g64_f32(q_weight: Any, weight_scale: Any) -> Any:
    """Reference CPU/GPU unpack of group-64 INT4 -> float32 [N, K]."""
    import torch

    N, half_k = int(q_weight.shape[0]), int(q_weight.shape[1])
    K = half_k * 2
    lo = (q_weight & 0x0F).to(torch.int16) - 8
    hi = (q_weight >> 4).to(torch.int16) - 8
    q = torch.stack((lo, hi), dim = -1).reshape(N, K // 64, 64).to(torch.float32)
    return (q * weight_scale.to(torch.float32).unsqueeze(-1)).reshape(N, K)


def _gguf_torch_linear_eligible(torch: Any, qname: str, m: int, n: int, k: int) -> bool:
    from .diffusion_device import mps_amd_gemm_enabled

    # Decode-sized projections favor the fused kernels. Large Q2_K needs
    # fast accumulation to make up for staging, while Q8_0 wins with FP32
    # accumulation too. The scratch limit applies to both formats.
    return (
        qname in ("Q2_K", "Q8_0")
        and m >= (128 if qname == "Q2_K" else 256)
        and n * k * 2 <= _GGUF_TORCH_WEIGHT_LIMIT
        and os.environ.get(MPS_GGUF_TORCH_LINEAR_ENV, "1") != "0"
        and mps_amd_gemm_enabled(torch)
        and (qname == "Q8_0" or torch.backends.mps.matmul.allow_fp16_accumulation)
    )


def _gguf_torch_linear(
    lib: Any, x: Any, raw: Any, bias: Any, qname: str, n: int, k: int
) -> Any:
    """Dequantize once for all activation chunks, with FP32 row/column rescaling."""
    import torch
    from torch.nn.functional import linear

    m = x.shape[0]
    q2 = qname == "Q2_K"
    scratch = torch.empty((n, k), device = x.device, dtype = torch.float16)
    weight_scales = torch.empty(n, device = x.device, dtype = torch.float32)
    dims = torch.tensor(
        [k, k // (256 if q2 else 32), int(q2), 0], dtype = torch.uint32, device = x.device
    )
    lib.dequant_gguf_rows_half(
        raw, scratch, weight_scales, dims, threads = n * 64, group_size = 64
    )

    def run_chunk(rows: Any) -> Any:
        x_half, activation_scales = _scale_activations_to_half(rows, target_max = 2.0)
        part = linear(x_half, scratch).float()
        part.mul_(activation_scales[:, None]).mul_(weight_scales)
        return part if bias is None else part.add_(bias)

    if m <= _GGUF_ROW_CHUNK:
        return run_chunk(x)
    out = torch.empty((m, n), device = x.device, dtype = torch.float32)
    for start in range(0, m, _GGUF_ROW_CHUNK):
        end = min(m, start + _GGUF_ROW_CHUNK)
        out[start:end].copy_(run_chunk(x[start:end]))
    return out


def gguf_linear_mps(
    x: Any,
    weight_param: Any,
    bias: Any = None,
    compute_dtype: Any = None,
    *,
    use_torch: bool = True,
) -> Optional[Any]:
    """Dispatch to bounded torch staging or fused weight-only Metal GEMM."""
    if not metal_rdna_enabled():
        return None
    lib = _get_lib()
    if lib is None:
        return None
    import torch

    qtype = getattr(weight_param, "quant_type", None)
    qname = getattr(qtype, "name", None)
    if qname not in _SUPPORTED_FUSED_GGUF:
        return None
    if x.device.type != "mps" or weight_param.device.type != "mps" or x.numel() == 0:
        return None
    qshape = getattr(weight_param, "quant_shape", None)
    if qshape is None or len(qshape) != 2:
        return None
    N, K = int(qshape[0]), int(qshape[1])
    if N == 0 or K == 0:
        return None
    if qname in ("Q2_K", "Q3_K", "Q4_K", "Q5_K") and K % 256 != 0:
        return None
    if qname == "Q8_0" and K % 32 != 0:
        return None

    out_dtype = compute_dtype if compute_dtype is not None else x.dtype
    orig_shape = x.shape
    x2 = x.reshape(-1, K)
    M = int(x2.shape[0])
    raw = weight_param.as_tensor() if hasattr(weight_param, "as_tensor") else weight_param.data
    raw = raw.contiguous().view(torch.uint8)
    has_bias = 1 if bias is not None else 0
    b_f32 = (
        bias.to(device = x.device, dtype = torch.float32).reshape(-1).contiguous()
        if bias is not None
        else _dummy_bias_mps()
    )

    if use_torch and _gguf_torch_linear_eligible(torch, qname, M, N, K):
        # Count the dense scratch, full output, and one chunk of activation /
        # output temporaries. Leave room below the allocator high watermark.
        staged_bytes = N * K * 2 + M * N * 4 + min(M, _GGUF_ROW_CHUNK) * (6 * N + 6 * K)
        budget = 0.8 * torch.mps.recommended_max_memory()
        if torch.mps.current_allocated_memory() + staged_bytes <= budget:
            from .diffusion_batched import is_oom_error

            try:
                out = _gguf_torch_linear(lib, x2, raw, b_f32 if has_bias else None, qname, N, K)
            except RuntimeError as error:
                if not is_oom_error(error):
                    raise
            else:
                return out.to(out_dtype).reshape(*orig_shape[:-1], N)
            torch.mps.empty_cache()

    def _run_slice(x_slice: Any, out_buf: Any) -> None:
        cm = int(x_slice.shape[0])
        dims = torch.tensor([cm, N, K, has_bias], dtype = torch.uint32, device = x.device)
        if qname in ("Q2_K", "Q3_K", "Q4_K", "Q5_K") and cm > 64:
            # 128x128 double-buffered half2 kernel (~2.3-2.5 TFLOPS on RDNA1), split across K in
            # chunks of _splitk_superblocks() (default 4 = 1024 elems) for FP32 promotion without
            # register spilling; see METAL_RDNA_SPLITK_SB_ENV for the accuracy/speed trade-off.
            t_max = 8.0 if qname in ("Q2_K", "Q3_K") else 4.0
            x_h, a_sc = _scale_activations_to_half(x_slice, target_max = t_max)
            grid = (((N + 127) // 128) * 16, ((cm + 127) // 128) * 16, 1)
            sb_total = K >> 8
            chunk_sb = _splitk_superblocks()
            if qname == "Q2_K":
                fn = lib.gemm_q2k_128x128_db_splitk
            elif qname == "Q3_K":
                fn = lib.gemm_q3k_128x128_db_splitk
            elif qname == "Q4_K":
                fn = lib.gemm_q4k_128x128_db_splitk
            else:
                fn = lib.gemm_q5k_128x128_db_splitk
            for s0 in range(0, sb_total, chunk_sb):
                s1 = min(s0 + chunk_sb, sb_total)
                kslice = _kslice_tensor(s0, s1, s0 == 0, s1 == sb_total)
                fn(x_h, a_sc, raw, out_buf, dims, b_f32, kslice, threads = grid, group_size = (16, 16, 1))
        else:
            x_h, a_sc = _scale_activations_to_half(x_slice, target_max = 2.0)
            grid = (((N + 127) // 128) * 16, ((cm + 63) // 64) * 16, 1)
            if qname == "Q2_K":
                lib.gemm_q2k_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )
            elif qname == "Q3_K":
                lib.gemm_q3k_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )
            elif qname == "Q4_K":
                lib.gemm_q4k_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )
            elif qname == "Q5_K":
                lib.gemm_q5k_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )
            else:
                lib.gemm_q80_64x128_h2(
                    x_h, a_sc, raw, out_buf, dims, b_f32, threads = grid, group_size = (16, 16, 1)
                )

    out = torch.empty((M, N), dtype = torch.float32, device = x.device)
    _row_chunk = _GGUF_ROW_CHUNK
    if M > _row_chunk:
        # Cap _scale_activations_to_half fp16/fp32 scratch to <= ~30 MiB on 2K sequences.
        sync = getattr(getattr(torch, "mps", None), "synchronize", None)
        for idx, m0 in enumerate(range(0, M, _row_chunk)):
            m1 = min(m0 + _row_chunk, M)
            part = torch.empty((m1 - m0, N), dtype = torch.float32, device = x.device)
            _run_slice(x2[m0:m1], part)
            out[m0:m1] = part
            del part
            if callable(sync) and (idx & 3) == 3:
                sync()
    else:
        _run_slice(x2, out)
    if out_dtype != torch.float32:
        out = out.to(out_dtype)
    return out.reshape(*orig_shape[:-1], N)


def install_metal_rdna_gguf(logger: Any = None) -> bool:
    """Patch diffusers' GGUFLinear.forward idempotently to use fused Metal GEMMs on discrete MPS."""
    global _GGUF_PATCHED, _ORIG_GGUF_FORWARD
    if not metal_rdna_enabled():
        return False
    if _get_lib() is None:
        if logger is not None and _LIB_ERROR:
            logger.warning("diffusion.metal_rdna: Metal shaders failed to compile (%s)", _LIB_ERROR)
        return False
    if _GGUF_PATCHED:
        return True
    try:
        from diffusers.quantizers.gguf import utils as gguf_utils
    except Exception:  # noqa: BLE001
        return False
    cls = getattr(gguf_utils, "GGUFLinear", None)
    if cls is None:
        return False
    _ORIG_GGUF_FORWARD = cls.forward

    def _metal_rdna_forward(self: Any, inputs: Any) -> Any:
        if inputs.device.type == "mps" and self.weight.device.type == "mps":
            out = gguf_linear_mps(inputs, self.weight, self.bias, self.compute_dtype)
            if out is not None:
                return out
        return _ORIG_GGUF_FORWARD(self, inputs)

    cls.forward = _metal_rdna_forward
    _GGUF_PATCHED = True
    if logger is not None:
        logger.info(
            "diffusion.metal_rdna: discrete MPS GGUF (%s) uses fused GEMM or bounded native torch staging",
            ", ".join(sorted(_SUPPORTED_FUSED_GGUF)),
        )
    return True


_CHUNKABLE_MLP_ATTRS = frozenset({"img_mlp", "txt_mlp", "feed_forward", "ff", "ff_context"})
_CHUNKABLE_NORM_ATTRS = frozenset(
    {"attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2", "img_norm1", "img_norm2", "norm"}
)


def install_discrete_mps_chunked_mlp(
    transformer: Any, logger: Any = None, chunk_tokens: int = 1024
) -> int:
    """Chunk token-wise FFN / MLP and plain 1-arg block norms along the token dimension when
    M > 2*chunk_tokens on discrete MPS across all DiT architectures (Qwen-Image-2.1 img_mlp,
    Z-Image feed_forward + RMSNorms, FLUX ff/ff_context, etc.), writing chunks into a single
    pre-allocated output buffer to avoid torch.cat doubling and extra 1 GiB MPS heap slabs."""
    if not metal_rdna_enabled() or transformer is None:
        return 0
    import torch

    wrapped = 0
    wrapped_norms = 0
    covered: list[str] = []
    for name, mod in transformer.named_modules():
        if not name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        is_mlp = leaf in _CHUNKABLE_MLP_ATTRS
        is_norm = leaf in _CHUNKABLE_NORM_ATTRS and type(mod).__name__ in ("RMSNorm", "LayerNorm")
        if not is_mlp and not is_norm:
            continue
        if any(name.startswith(prefix + ".") for prefix in covered):
            continue
        if getattr(mod, "_unsloth_mps_chunked_mlp", False):
            covered.append(name)
            continue
        orig_forward = mod.forward

        def _make_chunked(fn: Any):
            def _chunked_forward(x: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    not args
                    and not kwargs
                    and isinstance(x, torch.Tensor)
                    and x.device.type == "mps"
                    and x.ndim == 3
                    and x.shape[1] > chunk_tokens * 2
                ):
                    sync = getattr(getattr(torch, "mps", None), "synchronize", None)
                    out = None
                    seq_len = int(x.shape[1])
                    for idx, start in enumerate(range(0, seq_len, chunk_tokens)):
                        end = min(start + chunk_tokens, seq_len)
                        part = fn(x[:, start:end])
                        if out is None:
                            out = torch.empty(
                                (x.shape[0], seq_len, *part.shape[2:]),
                                dtype = part.dtype,
                                device = part.device,
                            )
                        out[:, start:end] = part
                        del part
                        if callable(sync) and (idx & 3) == 3:
                            sync()
                    return out
                return fn(x, *args, **kwargs)

            return _chunked_forward

        mod.forward = _make_chunked(orig_forward)
        mod._unsloth_mps_chunked_mlp = True
        covered.append(name)
        if is_mlp:
            wrapped += 1
        else:
            wrapped_norms += 1
    if (wrapped or wrapped_norms) and logger is not None:
        logger.info(
            "diffusion.metal_rdna: chunked FFN/MLP on %d block(s) and %d norm(s) of %s (chunk=%d tokens)",
            wrapped,
            wrapped_norms,
            type(transformer).__name__,
            chunk_tokens,
        )
    return wrapped


def _apply_zimage_rope_chunk(x_in: Any, freqs_chunk: Any) -> Any:
    import torch

    x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
    fc = freqs_chunk.unsqueeze(2) if freqs_chunk.ndim == 3 else freqs_chunk.unsqueeze(0).unsqueeze(2)
    x_out = torch.view_as_real(x * fc).flatten(3)
    return x_out.type_as(x_in)


def _apply_qwen_rope_chunk(x_in: Any, freqs_chunk: Any) -> Any:
    import torch

    x = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
    fc = freqs_chunk.unsqueeze(1) if freqs_chunk.ndim == 2 else freqs_chunk.unsqueeze(2)
    x_out = torch.view_as_real(x * fc).flatten(3)
    return x_out.type_as(x_in)


def _make_chunked_zimage_attn_processor(orig_proc: Any, chunk_tokens: int) -> Any:
    import torch
    import torch.nn.functional as F

    base_cls = type(orig_proc)

    class DiscreteMpsChunkedZImageAttnProcessor(base_cls):
        _unsloth_mps_chunked_attn = True

        def __call__(
            self,
            attn: Any,
            hidden_states: Any,
            encoder_hidden_states: Any = None,
            attention_mask: Any = None,
            freqs_cis: Any = None,
        ) -> Any:
            if (
                not isinstance(hidden_states, torch.Tensor)
                or hidden_states.device.type != "mps"
                or hidden_states.ndim != 3
                or hidden_states.shape[1] <= chunk_tokens * 2
                or getattr(self, "_parallel_config", None) is not None
                or torch.is_grad_enabled()
                or encoder_hidden_states is not None
            ):
                return super().__call__(
                    attn,
                    hidden_states,
                    encoder_hidden_states = encoder_hidden_states,
                    attention_mask = attention_mask,
                    freqs_cis = freqs_cis,
                )

            B, M, dim = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
            heads = int(attn.heads)
            head_dim = dim // heads
            in_dtype = hidden_states.dtype
            dev = hidden_states.device
            sync = getattr(getattr(torch, "mps", None), "synchronize", None)

            mask = attention_mask
            if mask is not None and mask.ndim == 2:
                mask = mask[:, None, None, :]
            sliced_mask = mask is not None and mask.ndim >= 2 and mask.shape[-2] != 1

            def _freqs_slice(s0: int, s1: int) -> Any:
                if freqs_cis is None:
                    return None
                return freqs_cis[:, s0:s1] if freqs_cis.ndim >= 3 else freqs_cis[s0:s1]

            # Build contiguous [B, H, M, D] K and V in small token slices to avoid multi-heap spikes.
            K = torch.empty((B, heads, M, head_dim), dtype = in_dtype, device = dev)
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                kc = attn.to_k(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                if attn.norm_k is not None:
                    kc = attn.norm_k(kc)
                if freqs_cis is not None:
                    kc = _apply_zimage_rope_chunk(kc, _freqs_slice(s0, s1))
                K[:, :, s0:s1, :] = kc.to(in_dtype).permute(0, 2, 1, 3)
                del kc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            V = torch.empty((B, heads, M, head_dim), dtype = in_dtype, device = dev)
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                vc = attn.to_v(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                V[:, :, s0:s1, :] = vc.to(in_dtype).permute(0, 2, 1, 3)
                del vc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            out_layer = attn.to_out[0]
            out_dim = int(getattr(out_layer, "out_features", dim))
            output = torch.empty((B, M, out_dim), dtype = in_dtype, device = dev)
            has_drop = len(attn.to_out) > 1
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                qc = attn.to_q(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                if attn.norm_q is not None:
                    qc = attn.norm_q(qc)
                if freqs_cis is not None:
                    qc = _apply_zimage_rope_chunk(qc, _freqs_slice(s0, s1))
                qc = qc.to(in_dtype).permute(0, 2, 1, 3)
                mask_c = mask[..., s0:s1, :] if sliced_mask else mask
                ac = F.scaled_dot_product_attention(
                    qc, K, V, attn_mask = mask_c, dropout_p = 0.0, is_causal = False
                )
                del qc
                ac = ac.permute(0, 2, 1, 3).flatten(2, 3).to(in_dtype)
                oc = out_layer(ac)
                del ac
                if has_drop:
                    oc = attn.to_out[1](oc)
                output[:, s0:s1, :] = oc
                del oc
                if callable(sync) and (idx & 1) == 1:
                    sync()
            del K, V
            return output

    inst = DiscreteMpsChunkedZImageAttnProcessor()
    inst.__dict__.update(orig_proc.__dict__)
    return inst


def _make_chunked_qwen_double_attn_processor(orig_proc: Any, chunk_tokens: int) -> Any:
    import torch
    import torch.nn.functional as F

    base_cls = type(orig_proc)

    class DiscreteMpsChunkedQwenDoubleAttnProcessor(base_cls):
        _unsloth_mps_chunked_attn = True

        def __call__(
            self,
            attn: Any,
            hidden_states: Any,
            encoder_hidden_states: Any = None,
            encoder_hidden_states_mask: Any = None,
            attention_mask: Any = None,
            image_rotary_emb: Any = None,
        ) -> Any:
            if (
                encoder_hidden_states is None
                or attention_mask is not None
                or not isinstance(hidden_states, torch.Tensor)
                or hidden_states.device.type != "mps"
                or hidden_states.ndim != 3
                or hidden_states.shape[1] <= chunk_tokens * 2
                or getattr(self, "_parallel_config", None) is not None
                or torch.is_grad_enabled()
            ):
                return super().__call__(
                    attn,
                    hidden_states,
                    encoder_hidden_states = encoder_hidden_states,
                    encoder_hidden_states_mask = encoder_hidden_states_mask,
                    attention_mask = attention_mask,
                    image_rotary_emb = image_rotary_emb,
                )

            B, seq_img, dim = (
                int(hidden_states.shape[0]),
                int(hidden_states.shape[1]),
                int(hidden_states.shape[2]),
            )
            seq_txt = int(encoder_hidden_states.shape[1])
            total_seq = seq_txt + seq_img
            head_dim = int(attn.inner_dim) // int(attn.heads)
            heads = int(attn.heads)
            in_dtype = hidden_states.dtype
            dev = hidden_states.device
            sync = getattr(getattr(torch, "mps", None), "synchronize", None)

            joint_mask = None
            if encoder_hidden_states_mask is not None:
                image_mask = torch.ones((B, seq_img), dtype = torch.bool, device = dev)
                joint_mask = torch.cat([encoder_hidden_states_mask, image_mask], dim = 1)[:, None, None, :]

            img_freqs = txt_freqs = None
            if image_rotary_emb is not None:
                img_freqs, txt_freqs = image_rotary_emb

            # Build joint [text, image] K and V directly into [B, H, total_seq, D] with no duplicate cat.
            K = torch.empty((B, heads, total_seq, head_dim), dtype = in_dtype, device = dev)
            V = torch.empty((B, heads, total_seq, head_dim), dtype = in_dtype, device = dev)

            tk = attn.add_k_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))
            if attn.norm_added_k is not None:
                tk = attn.norm_added_k(tk)
            if txt_freqs is not None:
                tk = _apply_qwen_rope_chunk(tk, txt_freqs)
            K[:, :, :seq_txt, :] = tk.to(in_dtype).permute(0, 2, 1, 3)
            del tk

            tv = attn.add_v_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))
            V[:, :, :seq_txt, :] = tv.to(in_dtype).permute(0, 2, 1, 3)
            del tv

            for idx, s0 in enumerate(range(0, seq_img, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, seq_img)
                kc = attn.to_k(hidden_states[:, s0:s1]).unflatten(-1, (-1, head_dim))
                if attn.norm_k is not None:
                    kc = attn.norm_k(kc)
                if img_freqs is not None:
                    f_c = img_freqs[s0:s1] if img_freqs.ndim == 2 else img_freqs[:, s0:s1]
                    kc = _apply_qwen_rope_chunk(kc, f_c)
                K[:, :, seq_txt + s0 : seq_txt + s1, :] = kc.to(in_dtype).permute(0, 2, 1, 3)
                del kc
                vc = attn.to_v(hidden_states[:, s0:s1]).unflatten(-1, (-1, head_dim))
                V[:, :, seq_txt + s0 : seq_txt + s1, :] = vc.to(in_dtype).permute(0, 2, 1, 3)
                del vc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            # Text queries (small sequence)
            tq = attn.add_q_proj(encoder_hidden_states).unflatten(-1, (-1, head_dim))
            if attn.norm_added_q is not None:
                tq = attn.norm_added_q(tq)
            if txt_freqs is not None:
                tq = _apply_qwen_rope_chunk(tq, txt_freqs)
            tq = tq.to(in_dtype).permute(0, 2, 1, 3)
            ta = F.scaled_dot_product_attention(
                tq, K, V, attn_mask = joint_mask, dropout_p = 0.0, is_causal = False
            )
            del tq
            txt_attn_output = attn.to_add_out(ta.permute(0, 2, 1, 3).flatten(2, 3).to(in_dtype).contiguous())
            del ta

            # Image queries streamed in chunks directly into img_attn_output
            out_layer = attn.to_out[0]
            out_dim = int(getattr(out_layer, "out_features", dim))
            img_attn_output = torch.empty((B, seq_img, out_dim), dtype = in_dtype, device = dev)
            has_drop = len(attn.to_out) > 1
            for idx, s0 in enumerate(range(0, seq_img, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, seq_img)
                qc = attn.to_q(hidden_states[:, s0:s1]).unflatten(-1, (-1, head_dim))
                if attn.norm_q is not None:
                    qc = attn.norm_q(qc)
                if img_freqs is not None:
                    f_c = img_freqs[s0:s1] if img_freqs.ndim == 2 else img_freqs[:, s0:s1]
                    qc = _apply_qwen_rope_chunk(qc, f_c)
                qc = qc.to(in_dtype).permute(0, 2, 1, 3)
                ac = F.scaled_dot_product_attention(
                    qc, K, V, attn_mask = joint_mask, dropout_p = 0.0, is_causal = False
                )
                del qc
                ac = ac.permute(0, 2, 1, 3).flatten(2, 3).to(in_dtype).contiguous()
                oc = out_layer(ac)
                del ac
                if has_drop:
                    oc = attn.to_out[1](oc)
                img_attn_output[:, s0:s1, :] = oc
                del oc
                if callable(sync) and (idx & 1) == 1:
                    sync()
            del K, V
            return img_attn_output, txt_attn_output

    inst = DiscreteMpsChunkedQwenDoubleAttnProcessor()
    inst.__dict__.update(orig_proc.__dict__)
    return inst


def _make_chunked_flux3_attn_processor(orig_proc: Any, chunk_tokens: int) -> Any:
    import torch
    import torch.nn.functional as F
    from diffusers.models.embeddings import apply_rotary_emb

    base_cls = type(orig_proc)

    class DiscreteMpsChunkedFlux3AttnProcessor(base_cls):
        _unsloth_mps_chunked_attn = True

        def __call__(
            self,
            attn: Any,
            hidden_states: Any,
            attention_mask: Any = None,
            image_rotary_emb: Any = None,
        ) -> Any:
            if (
                not isinstance(hidden_states, torch.Tensor)
                or hidden_states.device.type != "mps"
                or hidden_states.ndim != 3
                or hidden_states.shape[1] <= chunk_tokens * 2
                or getattr(attn, "fused_projections", False)
                or getattr(self, "_parallel_config", None) is not None
                or torch.is_grad_enabled()
            ):
                return super().__call__(
                    attn,
                    hidden_states,
                    attention_mask = attention_mask,
                    image_rotary_emb = image_rotary_emb,
                )

            B, M, dim = (
                int(hidden_states.shape[0]),
                int(hidden_states.shape[1]),
                int(hidden_states.shape[2]),
            )
            heads = int(attn.heads)
            head_dim = int(getattr(attn, "head_dim", dim // heads))
            in_dtype = hidden_states.dtype
            dev = hidden_states.device
            sync = getattr(getattr(torch, "mps", None), "synchronize", None)

            mask = attention_mask
            if mask is not None and mask.ndim == 2:
                mask = mask[:, None, None, :]
            sliced_mask = mask is not None and mask.ndim >= 2 and mask.shape[-2] != 1

            def _rot_slice(s0: int, s1: int) -> Any:
                if image_rotary_emb is None:
                    return None
                cos_f, sin_f = image_rotary_emb
                if cos_f.ndim == 2:
                    return (cos_f[s0:s1], sin_f[s0:s1])
                return (cos_f[:, s0:s1], sin_f[:, s0:s1])

            # Build contiguous [B, H, M, D] K and V in small token slices.
            K = torch.empty((B, heads, M, head_dim), dtype = in_dtype, device = dev)
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                kc = attn.to_k(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                kc = attn.norm_k(kc.float())
                if image_rotary_emb is not None:
                    kc = apply_rotary_emb(kc, _rot_slice(s0, s1), sequence_dim = 1)
                K[:, :, s0:s1, :] = kc.to(in_dtype).permute(0, 2, 1, 3)
                del kc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            V = torch.empty((B, heads, M, head_dim), dtype = in_dtype, device = dev)
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                vc = attn.to_v(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                V[:, :, s0:s1, :] = vc.to(in_dtype).permute(0, 2, 1, 3)
                del vc
                if callable(sync) and (idx & 3) == 3:
                    sync()

            out_layer = attn.to_out[0]
            out_dim = int(getattr(out_layer, "out_features", dim))
            output = torch.empty((B, M, out_dim), dtype = in_dtype, device = dev)
            has_drop = len(attn.to_out) > 1
            for idx, s0 in enumerate(range(0, M, chunk_tokens)):
                s1 = min(s0 + chunk_tokens, M)
                qc = attn.to_q(hidden_states[:, s0:s1]).unflatten(-1, (heads, head_dim))
                qc = attn.norm_q(qc.float())
                if image_rotary_emb is not None:
                    qc = apply_rotary_emb(qc, _rot_slice(s0, s1), sequence_dim = 1)
                qc = qc.to(in_dtype).permute(0, 2, 1, 3)
                mask_c = mask[..., s0:s1, :] if sliced_mask else mask
                ac = F.scaled_dot_product_attention(
                    qc, K, V, attn_mask = mask_c, dropout_p = 0.0, is_causal = False
                )
                del qc
                ac = ac.permute(0, 2, 1, 3).flatten(2, 3).to(in_dtype)
                oc = out_layer(ac)
                del ac
                if has_drop:
                    oc = attn.to_out[1](oc)
                output[:, s0:s1, :] = oc
                del oc
                if callable(sync) and (idx & 1) == 1:
                    sync()
            del K, V
            return output

    inst = DiscreteMpsChunkedFlux3AttnProcessor()
    inst.__dict__.update(orig_proc.__dict__)
    return inst


def install_discrete_mps_chunked_attention(
    transformer: Any, logger: Any = None, chunk_tokens: int = 1024
) -> int:
    """Wrap supported DiT attention processors (ZSingleStreamAttnProcessor,
    QwenDoubleStreamAttnProcessor2_0, Flux3AttnProcessor) on discrete MPS so 2K sequences stream
    Q/norm/RoPE/SDPA/out in ``chunk_tokens`` slices instead of holding 8-10 full-sequence tensors
    across 1 GiB MPS heaps."""
    if not metal_rdna_enabled() or transformer is None:
        return 0
    wrapped = 0
    for mod in transformer.modules():
        proc = getattr(mod, "processor", None)
        if proc is None or getattr(proc, "_unsloth_mps_chunked_attn", False):
            continue
        pname = type(proc).__name__
        if pname == "ZSingleStreamAttnProcessor":
            repl = _make_chunked_zimage_attn_processor(proc, chunk_tokens)
        elif pname == "QwenDoubleStreamAttnProcessor2_0":
            repl = _make_chunked_qwen_double_attn_processor(proc, chunk_tokens)
        elif pname in ("Flux3AttnProcessor", "UnslothFlux3StridedAttnProcessor"):
            repl = _make_chunked_flux3_attn_processor(proc, chunk_tokens)
        else:
            continue
        if callable(getattr(mod, "set_processor", None)):
            mod.set_processor(repl)
        else:
            mod.processor = repl
        wrapped += 1
    if wrapped and logger is not None:
        logger.info(
            "diffusion.metal_rdna: chunked streaming attention on %d %s layer(s) (chunk=%d tokens)",
            wrapped,
            type(transformer).__name__,
            chunk_tokens,
        )
    return wrapped


def install_discrete_mps_flux3_const_mod(transformer: Any, logger: Any = None) -> int:
    """Deduplicate broadcast-constant per-token timestep embeddings on FLUX.3 modulation heads
    (Flux3Modulation / Flux3AdaLayerNorm) on discrete MPS.

    Flux3Transformer2DModel expands a single [B, 1, 3072] timestep vector to [B, S, 3072] and runs
    6x 54 MiB BF16 Linear(3072, 9216) heads across all S tokens — wasting ~200 GFLOPs of emulated
    BF16 matmul and holding up to 800 MiB of identical repeated fp32 rows in VRAM at 2K. Collapsing
    constant-along-S inputs to [B, 1, 3072] -> Linear -> expand(B, S, -1) is bit-identical and
    cuts both compute and VRAM by Sx."""
    if not metal_rdna_enabled() or transformer is None:
        return 0
    import torch

    wrapped = 0
    for mod in transformer.modules():
        cname = type(mod).__name__
        if cname not in ("Flux3Modulation", "Flux3AdaLayerNorm"):
            continue
        if getattr(mod, "_unsloth_mps_const_mod", False):
            continue
        orig_forward = mod.forward

        def _is_const_seq(t: Any) -> bool:
            if not isinstance(t, torch.Tensor) or t.ndim != 3 or t.shape[1] <= 1:
                return False
            if t.stride(1) == 0:
                return True
            return bool(torch.equal(t[:, :1].expand_as(t), t))

        if cname == "Flux3Modulation":

            def _make_mod_fwd(m: Any, fn: Any):
                def _const_mod_forward(temb: Any) -> Any:
                    if isinstance(temb, torch.Tensor) and temb.device.type == "mps" and _is_const_seq(temb):
                        out1 = m.linear(temb[:, :1])
                        return out1.expand(temb.shape[0], temb.shape[1], out1.shape[-1])
                    return fn(temb)

                return _const_mod_forward

            mod.forward = _make_mod_fwd(mod, orig_forward)
        else:

            def _make_ada_fwd(m: Any, fn: Any):
                def _const_ada_forward(hidden_states: Any, temb: Any) -> Any:
                    if (
                        isinstance(temb, torch.Tensor)
                        and temb.device.type == "mps"
                        and _is_const_seq(temb)
                    ):
                        emb = m.linear(m.act_fn(temb[:, :1]))
                        scale, shift = torch.chunk(emb, 2, dim = -1)
                        return m.norm(hidden_states) * (1 + scale) + shift
                    return fn(hidden_states, temb)

                return _const_ada_forward

            mod.forward = _make_ada_fwd(mod, orig_forward)
        mod._unsloth_mps_const_mod = True
        wrapped += 1
    if wrapped and logger is not None:
        logger.info(
            "diffusion.metal_rdna: deduplicated constant-timestep modulation on %d %s head(s)",
            wrapped,
            type(transformer).__name__,
        )
    return wrapped


@functools.lru_cache(maxsize = 1)
def _discrete_mps_int8_linear_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DiscreteMpsInt8Linear(nn.Module):
        """Weight-only per-row symmetric INT8 Linear backed by fused Metal RDNA1 GEMM.

        Stores plain Parameter tensors (int8 weight, float32 scale, optional float32 bias) so
        diffusers' group offloading and discrete MPS zero-copy CPU-shadow offload work natively.
        """

        def __init__(
            self,
            q_weight: torch.Tensor,
            weight_scale: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> None:
            super().__init__()
            self.out_features, self.in_features = int(q_weight.shape[0]), int(q_weight.shape[1])
            self.weight = nn.Parameter(q_weight.contiguous(), requires_grad = False)
            self.weight_scale = nn.Parameter(weight_scale.contiguous(), requires_grad = False)
            if bias is not None:
                self.bias = nn.Parameter(bias.contiguous(), requires_grad = False)
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if x.device.type == "mps" and self.weight.device.type == "mps":
                out = int8_linear_mps(x, self.weight, self.weight_scale, self.bias)
                if out is not None:
                    return out
            w = self.weight.to(torch.float32) * self.weight_scale.to(torch.float32).unsqueeze(1)
            b = self.bias.to(torch.float32) if self.bias is not None else None
            out = F.linear(x.to(torch.float32), w, b)
            return out.to(x.dtype) if out.dtype != x.dtype else out

    return DiscreteMpsInt8Linear


def quantize_dense_text_encoder_int8_mps(
    encoder: Any,
    *,
    compute_dtype: Any = None,
    logger: Any = None,
    min_linear_mib: int = 256,
) -> int:
    """Quantize large dense text encoders (e.g. Z-Image Qwen3-4B when no hosted INT8-ConvRot file
    is available) layer-by-layer on CPU to weight-only INT8 for fused Metal RDNA1 execution.

    Shrinks a 16 GB FP32 / 8 GB BF16 Qwen3-4B encoder to ~3.4 GB INT8 with zero host RAM spike,
    keeps huge token embeddings (>= 16M elems) and vision towers in BF16, and casts tiny remaining
    norms (or small sub-256 MiB encoders like CLIP-L) to ``compute_dtype`` (FP32).
    """
    if not metal_rdna_enabled() or encoder is None:
        return 0
    if getattr(encoder, "_unsloth_mps_int8_te", False):
        return 0
    import torch
    import torch.nn as nn

    target_dt = compute_dtype if compute_dtype is not None else torch.float32
    # Skip encoders already loaded via hosted INT8-ConvRot / FP8 prequant
    if getattr(encoder, "_unsloth_te_prequant_scheme", None) == "int8":
        return 0

    def _is_visual(name: str) -> bool:
        return name == "visual" or name.startswith("visual.") or ".visual." in name

    def _is_huge_embed(mod: Any) -> bool:
        return (
            isinstance(mod, nn.Embedding)
            and getattr(mod, "weight", None) is not None
            and int(mod.weight.numel()) >= 16_000_000
        )

    candidates: list[tuple[str, Any]] = []
    dense_bytes = 0
    for name, mod in encoder.named_modules():
        if type(mod) is not nn.Linear:
            continue
        if name.endswith("lm_head") or _is_visual(name):
            continue
        w = getattr(mod, "weight", None)
        if w is None or not w.is_floating_point() or w.ndim != 2:
            continue
        out_f, in_f = int(w.shape[0]), int(w.shape[1])
        if in_f % 32 != 0 or out_f < 64:
            continue
        candidates.append((name, mod))
        dense_bytes += int(w.numel()) * int(w.element_size())

    if dense_bytes < (min_linear_mib << 20) or not candidates:
        # Small dense encoder (e.g. CLIP-L loaded in BF16 via per-component map): promote to compute_dtype.
        for name, mod in encoder.named_modules():
            if _is_huge_embed(mod) or _is_visual(name):
                continue
            for p in mod.parameters(recurse = False):
                if p.is_floating_point() and p.dtype != target_dt:
                    p.data = p.data.to(target_dt)
            for b in mod.buffers(recurse = False):
                if b.is_floating_point() and b.dtype != target_dt:
                    b.data = b.data.to(target_dt)
        return 0

    linear_cls = _discrete_mps_int8_linear_class()
    converted = 0
    orig_bytes = 0
    new_bytes = 0
    for name, mod in candidates:
        w_cpu = mod.weight.data.to(device = "cpu", dtype = torch.float32)
        orig_bytes += int(mod.weight.numel()) * int(mod.weight.element_size())
        scale = w_cpu.abs().amax(dim = 1).clamp(min = 1e-8) / 127.0
        q = torch.round(w_cpu / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        del w_cpu
        b_f32 = (
            mod.bias.data.to(device = "cpu", dtype = torch.float32).contiguous()
            if mod.bias is not None
            else None
        )
        new_mod = linear_cls(q, scale.to(torch.float32).contiguous(), b_f32)
        new_bytes += int(q.numel()) + int(scale.numel()) * 4
        parent_path, _, leaf = name.rpartition(".")
        parent = encoder.get_submodule(parent_path) if parent_path else encoder
        setattr(parent, leaf, new_mod)
        converted += 1

    # Cast tiny remaining non-linear weights (RMSNorm, LayerNorm, small projections) to compute_dtype,
    # keeping huge token embeddings and vision towers in BF16.
    for name, mod in encoder.named_modules():
        if isinstance(mod, linear_cls) or _is_huge_embed(mod) or _is_visual(name):
            continue
        for p in mod.parameters(recurse = False):
            if p.is_floating_point() and p.dtype != target_dt:
                p.data = p.data.to(target_dt)
        for b in mod.buffers(recurse = False):
            if b.is_floating_point() and b.dtype != target_dt:
                b.data = b.data.to(target_dt)

    encoder._unsloth_mps_int8_te = True
    encoder._unsloth_te_runtime_scheme = "int8"
    if logger is not None:
        logger.info(
            "diffusion.metal_rdna: quantized %d dense Linear(s) on %s to weight-only INT8 "
            "(%.2f GB -> %.2f GB) for fused Metal RDNA1 execution",
            converted,
            type(encoder).__name__,
            orig_bytes / (1024**3),
            new_bytes / (1024**3),
        )
    return converted


@functools.lru_cache(maxsize = 1)
def _discrete_mps_int4_linear_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DiscreteMpsInt4Linear(nn.Module):
        """Weight-only Group-64 Symmetric INT4 Linear (optionally ConvRot Hadamard-rotated)
        backed by fused Metal RDNA1 GEMM. Stores plain uint8/float32 Parameter tensors so
        diffusers group offload, zero-copy CPU shadows, and safetensors mmap all work natively."""

        def __init__(
            self,
            q_weight: torch.Tensor,
            weight_scale: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
            *,
            rot_group: int = 0,
        ) -> None:
            super().__init__()
            self.out_features = int(q_weight.shape[0])
            self.in_features = int(q_weight.shape[1]) * 2
            self.rot_group = int(rot_group)
            self.weight = nn.Parameter(q_weight, requires_grad = False)
            self.weight_scale = nn.Parameter(weight_scale, requires_grad = False)
            if bias is not None:
                self.bias = nn.Parameter(bias, requires_grad = False)
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.rot_group > 0:
                from .diffusion_convrot import build_convrot_hadamard, rotate_convrot_activation

                h = build_convrot_hadamard(self.rot_group, device = x.device, dtype = x.dtype)
                x = rotate_convrot_activation(x, h, self.rot_group)
            if x.device.type == "mps" and self.weight.device.type == "mps":
                out = int4_g64_linear_mps(x, self.weight, self.weight_scale, self.bias)
                if out is not None:
                    return out
            w = unpack_int4_g64_f32(self.weight, self.weight_scale).to(device = x.device)
            b = self.bias.to(device = x.device, dtype = torch.float32) if self.bias is not None else None
            out = F.linear(x.to(torch.float32), w, b)
            return out.to(x.dtype) if out.dtype != x.dtype else out

        def extra_repr(self) -> str:
            rot = f", convrot={self.rot_group}" if self.rot_group else ""
            return (
                f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, int4_g64{rot}"
            )

    return DiscreteMpsInt4Linear


def _te_int4_cache_dir() -> Optional[str]:
    raw = (os.environ.get("UNSLOTH_MPS_TE_CACHE_DIR") or "").strip()
    if raw.lower() in ("0", "off", "false", "no", "none"):
        return None
    if raw:
        return os.path.expanduser(raw)
    return os.path.expanduser("~/.unsloth/studio/cache/metal_rdna_te_int4")


def _collect_te_source_files(encoder: Any, attr: str, source_root: Optional[str]) -> list[str]:
    tagged = getattr(encoder, "_unsloth_weight_files", None)
    if tagged:
        files = [str(p) for p in tagged if p and os.path.isfile(str(p))]
        if files:
            return sorted(set(files))

    def _scan_dirs(roots: list[str]) -> list[str]:
        for root in roots:
            if not root:
                continue
            for d in (os.path.join(root, attr), root):
                if not os.path.isdir(d):
                    continue
                found = sorted(
                    os.path.join(d, fn)
                    for fn in os.listdir(d)
                    if fn.endswith(".safetensors") and os.path.isfile(os.path.join(d, fn))
                )
                if found:
                    return found
        return []

    local_roots: list[str] = []
    for name in (
        getattr(encoder, "name_or_path", None),
        getattr(getattr(encoder, "config", None), "_name_or_path", None),
        source_root,
    ):
        if name and os.path.isdir(str(name)):
            local_roots.append(str(name))
    found = _scan_dirs(local_roots)
    if found:
        return found

    # Resolve a HuggingFace Hub repo ID from the local cache only (never hits the network).
    if source_root and not os.path.isdir(str(source_root)):
        try:
            from huggingface_hub import snapshot_download

            cache_roots: list[Optional[str]] = [None]
            try:
                from utils.hf_cache_settings import active_hf_hub_cache

                active = active_hf_hub_cache()
                if active:
                    cache_roots.insert(0, active)
            except Exception:  # noqa: BLE001
                pass
            for cdir in cache_roots:
                try:
                    snap = snapshot_download(
                        str(source_root), local_files_only = True, cache_dir = cdir
                    )
                except Exception:  # noqa: BLE001
                    continue
                found = _scan_dirs([str(snap)])
                if found:
                    return found
        except Exception:  # noqa: BLE001
            pass
    return []


def _te_int4_cache_path(
    encoder: Any,
    attr: str,
    source_files: list[str],
    layer_specs: list[tuple[str, int, int, int]],
) -> Optional[str]:
    import hashlib

    cache_dir = _te_int4_cache_dir()
    if not cache_dir or not source_files:
        return None
    h = hashlib.sha256()
    h.update(b"metal_rdna_te_int4_g64_v1\n")
    h.update(type(encoder).__name__.encode("utf-8"))
    h.update(b"\n")
    h.update(attr.encode("utf-8"))
    h.update(b"\n")
    for p in source_files:
        try:
            st = os.stat(p)
            h.update(f"{os.path.basename(p)}:{st.st_size}:{int(st.st_mtime)}\n".encode("utf-8"))
        except OSError:
            return None
    for name, out_f, in_f, rot_g in layer_specs:
        h.update(f"{name}:{out_f}x{in_f}:r{rot_g}\n".encode("utf-8"))
    os.makedirs(cache_dir, exist_ok = True)
    return os.path.join(cache_dir, f"{type(encoder).__name__}_{h.hexdigest()[:20]}.safetensors")


def _open_mmap_safetensors(path: str) -> tuple[Any, dict[str, Any]]:
    from safetensors import safe_open

    handle = safe_open(path, framework = "pt", device = "cpu")
    tensors = {k: handle.get_tensor(k) for k in handle.keys()}
    return handle, tensors


def quantize_text_encoder_int4_mps(
    encoder: Any,
    *,
    attr: str = "text_encoder",
    source_root: Optional[str] = None,
    compute_dtype: Any = None,
    logger: Any = None,
    min_linear_mib: int = 256,
) -> int:
    """Quantize large text encoders (both hosted INT8-ConvRot like Qwen3-VL-8B and dense BF16
    like Z-Image Qwen3-4B) to group-64 ConvRot INT4 (4.5 bits/weight) with an atomic local
    safetensors mmap cache so subsequent loads take <0.2s and hold 0 MB dirty anonymous RAM."""
    if not metal_rdna_enabled() or encoder is None:
        return 0
    if getattr(encoder, "_unsloth_mps_int4_te", False):
        return 0
    import gc
    import torch
    import torch.nn as nn

    target_dt = compute_dtype if compute_dtype is not None else torch.float32
    int4_cls = _discrete_mps_int4_linear_class()

    def _is_visual(name: str) -> bool:
        return name == "visual" or name.startswith("visual.") or ".visual." in name

    def _is_huge_embed(mod: Any) -> bool:
        return (
            isinstance(mod, nn.Embedding)
            and getattr(mod, "weight", None) is not None
            and int(mod.weight.numel()) >= 16_000_000
        )

    def _is_int8_convrot(mod: Any) -> bool:
        return (
            type(mod).__name__ == "Int8ConvRotLinear"
            and hasattr(mod, "weight")
            and hasattr(mod, "weight_scale")
            and getattr(mod.weight, "dtype", None) == torch.int8
        )

    candidates: list[tuple[str, Any, str, int, int, int]] = []
    total_src_bytes = 0
    for name, mod in encoder.named_modules():
        if name.endswith("lm_head") or _is_visual(name):
            continue
        if _is_int8_convrot(mod):
            out_f, in_f = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            if in_f % 64 != 0 or out_f < 64:
                continue
            rot_g = int(getattr(mod, "group_size", 256))
            candidates.append((name, mod, "int8_convrot", out_f, in_f, rot_g))
            total_src_bytes += int(mod.weight.numel()) * int(mod.weight.element_size())
        elif type(mod) is nn.Linear:
            w = getattr(mod, "weight", None)
            if w is None or not w.is_floating_point() or w.ndim != 2:
                continue
            out_f, in_f = int(w.shape[0]), int(w.shape[1])
            if in_f % 64 != 0 or out_f < 64:
                continue
            rot_g = 256 if (in_f % 256 == 0) else 0
            candidates.append((name, mod, "dense", out_f, in_f, rot_g))
            total_src_bytes += int(w.numel()) * int(w.element_size())

    if total_src_bytes < (min_linear_mib << 20) or not candidates:
        # Small dense encoder (e.g. CLIP-L): promote to compute_dtype (FP32) without quantizing.
        for name, mod in encoder.named_modules():
            if _is_huge_embed(mod) or _is_visual(name):
                continue
            for p in mod.parameters(recurse = False):
                if p.is_floating_point() and p.dtype != target_dt:
                    p.data = p.data.to(target_dt)
            for b in mod.buffers(recurse = False):
                if b.is_floating_point() and b.dtype != target_dt:
                    b.data = b.data.to(target_dt)
        return 0

    source_files = _collect_te_source_files(encoder, attr, source_root)
    layer_specs = [(n, of, inf, rg) for (n, _m, _k, of, inf, rg) in candidates]
    cache_path = _te_int4_cache_path(encoder, attr, source_files, layer_specs)

    def _install_from_mmap(path: str) -> int:
        handle, tensors = _open_mmap_safetensors(path)
        new_bytes = 0
        for name, mod, _kind, out_f, in_f, rot_g in candidates:
            q = tensors.get(f"{name}.q")
            sc = tensors.get(f"{name}.s")
            if q is None or sc is None or tuple(q.shape) != (out_f, in_f // 2):
                raise ValueError(f"cache mismatch for {name}")
            b_t = tensors.get(f"{name}.b")
            if b_t is None and getattr(mod, "bias", None) is not None:
                b_t = mod.bias.data.to(device = "cpu", dtype = torch.float32).contiguous()
            new_mod = int4_cls(q, sc, b_t, rot_group = rot_g)
            new_bytes += int(q.numel()) + int(sc.numel()) * 4
            parent_path, _, leaf = name.rpartition(".")
            parent = encoder.get_submodule(parent_path) if parent_path else encoder
            setattr(parent, leaf, new_mod)
        handles = getattr(encoder, "_unsloth_int4_mmap_handles", None)
        if handles is None:
            handles = []
            encoder._unsloth_int4_mmap_handles = handles
        handles.append(handle)
        return new_bytes

    def _promote_remaining_norms() -> None:
        for name, mod in encoder.named_modules():
            if isinstance(mod, int4_cls) or _is_huge_embed(mod) or _is_visual(name):
                continue
            for p in mod.parameters(recurse = False):
                if p.is_floating_point() and p.dtype != target_dt:
                    p.data = p.data.to(target_dt)
            for b in mod.buffers(recurse = False):
                if b.is_floating_point() and b.dtype != target_dt:
                    b.data = b.data.to(target_dt)

    # 1. Fast path: local mmap safetensors cache hit (<0.2s, 0 dirty RAM!)
    if cache_path and os.path.isfile(cache_path):
        try:
            new_bytes = _install_from_mmap(cache_path)
            _promote_remaining_norms()
            encoder._unsloth_mps_int4_te = True
            encoder._unsloth_te_runtime_scheme = "int4"
            gc.collect()
            if logger is not None:
                logger.info(
                    "diffusion.metal_rdna: loaded %d INT4-ConvRot Linear(s) on %s from mmap cache "
                    "(%.2f GB -> %.2f GB; %s)",
                    len(candidates),
                    type(encoder).__name__,
                    total_src_bytes / (1024**3),
                    new_bytes / (1024**3),
                    os.path.basename(cache_path),
                )
            return len(candidates)
        except Exception as exc:  # noqa: BLE001 - rebuild corrupted/stale cache cleanly
            if logger is not None:
                logger.warning("diffusion.metal_rdna: rebuilding INT4 TE cache (%s)", exc)

    # 2. Cache miss: pack layer-by-layer on CPU (applying ConvRot WHT for dense weights)
    h_cache: dict[int, Any] = {}
    packed_tensors: dict[str, Any] = {}
    new_bytes = 0
    for name, mod, kind, out_f, in_f, rot_g in candidates:
        if kind == "int8_convrot":
            w_f32 = mod.weight.data.to(device = "cpu", dtype = torch.float32) * (
                mod.weight_scale.data.to(device = "cpu", dtype = torch.float32).reshape(-1, 1)
            )
        else:
            w_f32 = mod.weight.data.to(device = "cpu", dtype = torch.float32)
            if rot_g > 0:
                if rot_g not in h_cache:
                    from .diffusion_convrot import build_convrot_hadamard

                    h_cache[rot_g] = build_convrot_hadamard(
                        rot_g, device = torch.device("cpu"), dtype = torch.float32
                    )
                h_t = h_cache[rot_g].T
                w_f32 = (w_f32.reshape(out_f, in_f // rot_g, rot_g) @ h_t).reshape(out_f, in_f)

        q, sc = pack_int4_g64_cpu(w_f32)
        del w_f32
        b_f32 = (
            mod.bias.data.to(device = "cpu", dtype = torch.float32).contiguous()
            if getattr(mod, "bias", None) is not None
            else None
        )
        new_mod = int4_cls(q, sc, b_f32, rot_group = rot_g)
        new_bytes += int(q.numel()) + int(sc.numel()) * 4
        parent_path, _, leaf = name.rpartition(".")
        parent = encoder.get_submodule(parent_path) if parent_path else encoder
        setattr(parent, leaf, new_mod)
        if cache_path:
            packed_tensors[f"{name}.q"] = q
            packed_tensors[f"{name}.s"] = sc
            if b_f32 is not None:
                packed_tensors[f"{name}.b"] = b_f32

    # 3. Atomically persist cache to disk and immediately re-bind to mmap (0 dirty RAM!)
    cached_msg = ""
    if cache_path and packed_tensors:
        tmp_path = f"{cache_path}.tmp.{os.getpid()}"
        try:
            from safetensors.torch import save_file

            save_file(packed_tensors, tmp_path)
            os.replace(tmp_path, cache_path)
            packed_tensors.clear()
            # Re-bind live modules to the file-backed mmap tensors so anonymous heap is freed
            handle, mmap_tensors = _open_mmap_safetensors(cache_path)
            for name, _orig_mod, _kind, _of, _inf, _rg in candidates:
                parent_path, _, leaf = name.rpartition(".")
                parent = encoder.get_submodule(parent_path) if parent_path else encoder
                cur = getattr(parent, leaf)
                cur.weight.data = mmap_tensors[f"{name}.q"]
                cur.weight_scale.data = mmap_tensors[f"{name}.s"]
                if f"{name}.b" in mmap_tensors and cur.bias is not None:
                    cur.bias.data = mmap_tensors[f"{name}.b"]
            handles = getattr(encoder, "_unsloth_int4_mmap_handles", None)
            if handles is None:
                handles = []
                encoder._unsloth_int4_mmap_handles = handles
            handles.append(handle)
            cached_msg = f"; cached mmap at {os.path.basename(cache_path)}"
        except Exception as exc:  # noqa: BLE001 - keep in-memory INT4 if disk cache fails
            packed_tensors.clear()
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            if logger is not None:
                logger.warning("diffusion.metal_rdna: could not write INT4 TE cache (%s)", exc)

    _promote_remaining_norms()
    encoder._unsloth_mps_int4_te = True
    encoder._unsloth_te_runtime_scheme = "int4"
    gc.collect()
    if logger is not None:
        logger.info(
            "diffusion.metal_rdna: quantized %d Linear(s) on %s to group-64 ConvRot INT4 "
            "(%.2f GB -> %.2f GB%s)",
            len(candidates),
            type(encoder).__name__,
            total_src_bytes / (1024**3),
            new_bytes / (1024**3),
            cached_msg,
        )
    return len(candidates)

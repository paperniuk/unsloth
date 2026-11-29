# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unit and numerical verification tests for discrete AMD MPS + Metal RDNA1 fused kernels."""

from __future__ import annotations

import os
import sys
import types

import pytest
import torch

from core.inference import (
    diffusion_attention,
    diffusion_device,
    diffusion_memory,
    diffusion_precision,
    diffusion_qwenimage21_math,
    diffusion_vae_tiling,
    metal_rdna,
)


def test_mps_is_discrete_env_overrides(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    assert diffusion_device.mps_is_discrete() is True
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    assert diffusion_device.mps_is_discrete() is False


def test_mps_discrete_dtype_defaults_to_fp32(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MPS_DTYPE", raising=False)
    assert diffusion_device.mps_discrete_dtype(torch) == torch.float32
    monkeypatch.setenv("UNSLOTH_MPS_DTYPE", "fp16")
    assert diffusion_device.mps_discrete_dtype(torch) == torch.float16
    monkeypatch.setenv("UNSLOTH_MPS_DTYPE", "bf16")
    assert diffusion_device.mps_discrete_dtype(torch) == torch.bfloat16


@pytest.mark.skipif(not diffusion_device.has_mps_amd_gemm(torch), reason="Requires torch-mps-amd r1")
@pytest.mark.parametrize("gemm_enabled", [True, False])
def test_discrete_mps_dense_encoder_precision(monkeypatch, gemm_enabled):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "1" if gemm_enabled else "0")
    encoder = torch.nn.Sequential(
        torch.nn.Embedding(250_000, 64, dtype=torch.bfloat16),
        torch.nn.Linear(64, 32, dtype=torch.bfloat16),
    )
    target = types.SimpleNamespace(device="mps", backend="mps", dtype=torch.float32)
    outcome = diffusion_precision.quantize_text_encoders(
        types.SimpleNamespace(text_encoder=encoder), target, mode="off", family="z-image"
    )
    assert outcome.mode is None
    native = getattr(encoder, "_unsloth_mps_native_dense_te", False)
    assert native is gemm_enabled
    assert diffusion_memory._install_discrete_mps_cpu_embedding(
        encoder, compute_dtype=None if native else torch.float32
    ) == 1
    expected = torch.bfloat16 if gemm_enabled else torch.float32
    assert encoder(torch.tensor([0, 1])).dtype is expected


@pytest.mark.skipif(not diffusion_device.has_mps_amd_gemm(torch), reason="Requires torch-mps-amd r1")
def test_discrete_mps_fp16_accumulation_scope(monkeypatch):
    from core.inference.diffusion_mps_fp16 import discrete_mps_fp16_accumulation
    from core.inference.diffusion_speed import fp16_accumulation_scope

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "1")
    monkeypatch.setenv("UNSLOTH_MPS_FP16_ACCUMULATION", "0")
    flag = torch.backends.mps.matmul

    class Probe(torch.nn.Module):
        def forward(self):
            return flag.allow_fp16_accumulation

        encode = decode = forward

    pipe = types.SimpleNamespace(transformer=Probe(), vae=Probe(), text_encoder=Probe())
    with fp16_accumulation_scope(False):
        with discrete_mps_fp16_accumulation(pipe, "mps"):
            assert pipe.transformer() is False
        monkeypatch.setenv("UNSLOTH_MPS_FP16_ACCUMULATION", "1")
        with pytest.raises(RuntimeError, match="cancelled"):
            with discrete_mps_fp16_accumulation(pipe, "mps"):
                assert pipe.text_encoder() is False
                assert pipe.transformer() is True
                assert pipe.vae.encode() is True
                assert pipe.vae.decode() is True
                assert flag.allow_fp16_accumulation is False
                raise RuntimeError("cancelled")
        assert "forward" not in pipe.transformer.__dict__
        assert "decode" not in pipe.vae.__dict__
        assert pipe.transformer() is False

        monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
        with discrete_mps_fp16_accumulation(pipe, "mps"):
            assert pipe.transformer() is False
        monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
        monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "0")
        with discrete_mps_fp16_accumulation(pipe, "mps"):
            assert pipe.transformer() is False


def test_discrete_mps_plan_streams_both_dit_and_te(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    target = diffusion_device.DiffusionDeviceTarget(
        device="mps",
        dtype=torch.float32,
        backend="mps",
        vendor="amd",
        supports_model_cpu_offload=True,
        supports_default_torch_compile=False,
        supports_pinned_transfer=False,
        supports_float64=False,
    )
    mem = diffusion_memory.DeviceMemory(
        device="mps",
        backend="mps",
        memory_kind="discrete_vram",
        free_mib=3500,
        total_mib=4080,
    )
    plan = diffusion_memory.plan_diffusion_memory(
        target=target,
        device_memory=mem,
        model_dense_mib=12672,
        companion_dense_mib=10204,
        text_encoder_dense_mib=8916,
        runtime_headroom_mib=6963,
        base_overhead_mib=2048,
    )
    assert plan.offload_policy == diffusion_memory.OFFLOAD_GROUP
    assert plan.stream_text_encoders is True
    assert plan.stream_transformer is True


def test_discrete_mps_disables_apple_prefill_sdpa(monkeypatch):
    monkeypatch.delenv(diffusion_attention.MPS_PREFILL_ATTENTION_OFF_ENV, raising=False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    assert diffusion_attention.mps_prefill_supported() is False
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    # PyTorch >= 2.13 reports prefill supported on Apple Silicon
    expected = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 13)
    assert diffusion_attention.mps_prefill_supported() is expected


def test_discrete_mps_qwen21_score_budget_and_query_rows(monkeypatch):
    monkeypatch.delenv(diffusion_qwenimage21_math.SCORE_BUDGET_ENV, raising=False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    budget = diffusion_qwenimage21_math.mps_score_budget()
    assert budget == 64 * 2**20
    q = torch.empty((1, 4096, 32, 128), dtype=torch.float32)
    k = torch.empty((1, 4096, 32, 128), dtype=torch.float32)
    rows = diffusion_qwenimage21_math._query_rows(q, k, budget)
    assert rows == 128  # 64 MiB / (32 * 4096 * 4 bytes = 512 KiB) == 128 rows


def test_discrete_mps_disables_wide_vae_tiles_by_default(monkeypatch):
    monkeypatch.delenv(diffusion_vae_tiling.WIDE_TILES_ENV, raising=False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    assert diffusion_vae_tiling.wide_tiles_disabled() is True
    monkeypatch.setenv(diffusion_vae_tiling.WIDE_TILES_ENV, "1")
    assert diffusion_vae_tiling.wide_tiles_disabled() is False
    monkeypatch.delenv(diffusion_vae_tiling.WIDE_TILES_ENV, raising=False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    assert diffusion_vae_tiling.wide_tiles_disabled() is False


_HAS_MPS = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [
        (1, 64, 256, False),
        (17, 130, 512, True),
        (65, 256, 1024, True),
        (130, 512, 1024, False),
    ],
)
def test_metal_rdna_int8_linear_accuracy(monkeypatch, M, N, K, with_bias):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(0)
    x = torch.randn((M, K), device="mps", dtype=torch.float32) * 0.5
    x[:, 0] = 120.0  # outlier channel
    w_i8 = torch.randint(-127, 128, (N, K), device="mps", dtype=torch.int8)
    w_scale = (torch.rand((N,), device="mps", dtype=torch.float32) * 0.04 + 0.005)
    bias = torch.randn((N,), device="mps", dtype=torch.float32) * 0.2 if with_bias else None

    out = metal_rdna.int8_linear_mps(x, w_i8, w_scale, bias=bias)
    assert out is not None
    ref = torch.nn.functional.linear(x, w_i8.float() * w_scale[:, None], bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9999


def _synthetic_q2k_blocks(N: int, K: int, seed: int = 1):
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sb = (N * K) // 256
    buf = np.zeros((n_sb, 84), dtype=np.uint8)
    buf[:, :16] = rng.integers(0, 256, size=(n_sb, 16), dtype=np.uint8)
    buf[:, 16:80] = rng.integers(0, 256, size=(n_sb, 64), dtype=np.uint8)
    d = rng.uniform(0.005, 0.04, size=(n_sb, 1)).astype(np.float16)
    dmin = rng.uniform(0.005, 0.04, size=(n_sb, 1)).astype(np.float16)
    buf[:, 80:82] = d.view(np.uint8)
    buf[:, 82:84] = dmin.view(np.uint8)
    return buf.reshape(-1)


def _synthetic_q4k_blocks(N: int, K: int, seed: int = 2):
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sb = (N * K) // 256
    buf = np.zeros((n_sb, 144), dtype=np.uint8)
    d = rng.uniform(0.002, 0.02, size=(n_sb, 1)).astype(np.float16)
    dmin = rng.uniform(0.002, 0.02, size=(n_sb, 1)).astype(np.float16)
    buf[:, 0:2] = d.view(np.uint8)
    buf[:, 2:4] = dmin.view(np.uint8)
    buf[:, 4:16] = rng.integers(0, 256, size=(n_sb, 12), dtype=np.uint8)
    buf[:, 16:144] = rng.integers(0, 256, size=(n_sb, 128), dtype=np.uint8)
    return buf.reshape(-1)


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [
        (17, 130, 512, True),      # exercises 64x128 kernel (M <= 64)
        (130, 260, 1024, True),    # exercises 128x128 double-buffered split-K (single split)
        (129, 256, 4352, False),   # exercises 128x128 multi-split across K > 4096 (17 superblocks)
    ],
)
def test_metal_rdna_q2k_linear_accuracy(monkeypatch, M, N, K, with_bias):
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(1)
    q_np = _synthetic_q2k_blocks(N, K, seed=1)
    deq_np = gguf.quants.dequantize(q_np, gguf.GGMLQuantizationType.Q2_K).reshape(N, K)
    w_ref = torch.from_numpy(deq_np).to("mps", dtype=torch.float32)

    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = gguf.GGMLQuantizationType.Q2_K

    x = torch.randn((M, K), device="mps", dtype=torch.float32) * 0.5
    x[:, 7] = 100.0  # outlier channel
    bias = torch.randn((N,), device="mps", dtype=torch.float32) * 0.1 if with_bias else None

    out = metal_rdna.gguf_linear_mps(x, raw, bias=bias, compute_dtype=torch.float32, use_torch=False)
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9998


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
@pytest.mark.parametrize("qtype_name", ["Q4_K", "Q8_0"])
def test_metal_rdna_q4k_and_q80_accuracy(monkeypatch, qtype_name):
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    qtype = getattr(gguf.GGMLQuantizationType, qtype_name)
    M, N, K = 48, 130, 512
    torch.manual_seed(2)
    if qtype_name == "Q4_K":
        q_np = _synthetic_q4k_blocks(N, K, seed=2)
    else:
        w_f32 = torch.randn((N, K), dtype=torch.float32) * 0.05
        q_np = gguf.quants.quantize(w_f32.numpy(), qtype)
    w_ref = torch.from_numpy(gguf.quants.dequantize(q_np, qtype).reshape(N, K)).to(
        "mps", dtype=torch.float32
    )

    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = qtype

    x = torch.randn((M, K), device="mps", dtype=torch.float32)
    bias = torch.randn((N,), device="mps", dtype=torch.float32) * 0.1
    out = metal_rdna.gguf_linear_mps(x, raw, bias=bias, compute_dtype=torch.float32, use_torch=False)
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9999


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
def test_discrete_mps_vae_phase_offload_fp16(monkeypatch):
    # Explicit fp16 override (mirrors large >=512 MiB VAEs like AutoencoderKLQwenImage21)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE_VAE_DTYPE", "fp16")

    class ToyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(4, 3, kernel_size=1)

        def decode(self, z, return_dict=False):
            assert z.device.type == "mps"
            assert z.dtype == torch.float16
            assert self.conv.weight.device.type == "mps"
            assert self.conv.weight.dtype == torch.float16
            return (self.conv(z),)

    vae = ToyVAE()
    ok = diffusion_memory._install_discrete_mps_vae_phase_offload(vae, torch.device("mps"))
    assert ok is True
    assert vae.conv.weight.device.type == "cpu"
    assert vae.conv.weight.dtype == torch.float16

    z = torch.randn((1, 4, 8, 8), device="mps", dtype=torch.float32)
    (out,) = vae.decode(z, return_dict=False)
    assert out.dtype == torch.float32
    assert out.device.type == "mps"
    # Back on CPU shadow immediately after decode
    assert vae.conv.weight.device.type == "cpu"
    assert vae.conv.weight.dtype == torch.float16

    # Small VAEs (< 512 MiB fp32, e.g. Z-Image/FLUX AutoencoderKL) stay fp32 by default to avoid fp16 NaN
    # and cap 1024px/128-latent fp32 tiles to 256px/32-latent so 2K decodes stay within 1 MPS heap.
    monkeypatch.delenv("UNSLOTH_MPS_DISCRETE_VAE_DTYPE", raising=False)
    small_vae = ToyVAE()
    small_vae.tile_sample_min_size = 1024
    small_vae.tile_latent_min_size = 128
    ok2 = diffusion_memory._install_discrete_mps_vae_phase_offload(small_vae, torch.device("mps"))
    assert ok2 is True
    assert small_vae.conv.weight.dtype == torch.float32
    assert small_vae.tile_sample_min_size == 256
    assert small_vae.tile_latent_min_size == 32


def test_discrete_mps_resolve_te_quant_defaults(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_MPS_DISCRETE_TE_BITS", raising=False)
    mps = diffusion_device.diffusion_device_target_from_torch_device("mps", torch.float32)
    cpu = diffusion_device.diffusion_device_target_from_torch_device("cpu", torch.float32)
    assert diffusion_precision.resolve_te_quant_request(None, None, target=cpu) == (None, False)

    # Default on discrete MPS is group-64 ConvRot INT4
    mode_none, auto_none = diffusion_precision.resolve_te_quant_request(None, None, target=mps)
    assert mode_none == "int4" and auto_none is True
    mode_fp8, auto_fp8 = diffusion_precision.resolve_te_quant_request("auto", "fp8", target=mps)
    assert mode_fp8 == "int4" and auto_fp8 is True
    mode_int8_auto, auto_i8 = diffusion_precision.resolve_te_quant_request("auto", "int8", target=mps)
    assert mode_int8_auto == "int4" and auto_i8 is True
    # UNSLOTH_MPS_DISCRETE_TE_BITS=8 switches default back to INT8
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE_TE_BITS", "8")
    mode_8, auto_8 = diffusion_precision.resolve_te_quant_request(None, None, target=mps)
    assert mode_8 == "int8" and auto_8 is True
    # Explicit "int8", "int4", "none"/"off" are always honoured
    assert diffusion_precision.resolve_te_quant_request("int8", None) == ("int8", False)
    assert diffusion_precision.resolve_te_quant_request("int4", None) == ("int4", False)
    assert diffusion_precision.resolve_te_quant_request("none", None) == (None, False)
    # Apple Silicon (UNSLOTH_MPS_DISCRETE=0) stays untouched
    monkeypatch.delenv("UNSLOTH_MPS_DISCRETE_TE_BITS", raising=False)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    mode_m1, auto_m1 = diffusion_precision.resolve_te_quant_request(None, None, target=mps)
    assert mode_m1 is None and auto_m1 is False


def _synthetic_q3k_blocks(N: int, K: int, seed: int = 3):
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sb = (N * K) // 256
    buf = np.zeros((n_sb, 110), dtype=np.uint8)
    buf[:, 0:32] = rng.integers(0, 256, size=(n_sb, 32), dtype=np.uint8)   # hmask
    buf[:, 32:96] = rng.integers(0, 256, size=(n_sb, 64), dtype=np.uint8)  # qs
    buf[:, 96:108] = rng.integers(0, 256, size=(n_sb, 12), dtype=np.uint8) # scales
    d = rng.uniform(0.002, 0.02, size=(n_sb, 1)).astype(np.float16)
    buf[:, 108:110] = d.view(np.uint8)
    return buf.reshape(-1)


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [
        (17, 130, 512, True),      # 64x128 kernel (M <= 64)
        (130, 260, 1024, True),    # 128x128 double-buffered split-K (single split)
        (129, 256, 4352, False),   # 128x128 multi-split across K > 4096 (17 superblocks)
    ],
)
def test_metal_rdna_q3k_linear_accuracy(monkeypatch, M, N, K, with_bias):
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(3)
    q_np = _synthetic_q3k_blocks(N, K, seed=3)
    deq_np = gguf.quants.dequantize(q_np, gguf.GGMLQuantizationType.Q3_K).reshape(N, K)
    w_ref = torch.from_numpy(deq_np).to("mps", dtype=torch.float32)

    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = gguf.GGMLQuantizationType.Q3_K

    x = torch.randn((M, K), device="mps", dtype=torch.float32) * 0.5
    x[:, 11] = 100.0
    bias = torch.randn((N,), device="mps", dtype=torch.float32) * 0.1 if with_bias else None

    out = metal_rdna.gguf_linear_mps(x, raw, bias=bias, compute_dtype=torch.float32, use_torch=False)
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9998


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
def test_quantize_dense_text_encoder_int8_mps(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(4)

    class ToyEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(256, dtype=torch.bfloat16)
            self.fc1 = torch.nn.Linear(256, 512, bias=True, dtype=torch.bfloat16)
            self.fc2 = torch.nn.Linear(512, 256, bias=False, dtype=torch.bfloat16)

        def forward(self, x):
            return self.fc2(torch.nn.functional.silu(self.fc1(self.norm(x))))

    enc = ToyEncoder()
    x_cpu = torch.randn((19, 256), dtype=torch.float32)
    ref = enc.float()(x_cpu)

    # Reload fresh bfloat16 copy and quantize in-place with low threshold for unit test
    enc2 = ToyEncoder()
    enc2.load_state_dict({k: v.to(torch.bfloat16) for k, v in enc.state_dict().items()})
    n = metal_rdna.quantize_dense_text_encoder_int8_mps(
        enc2, compute_dtype=torch.float32, min_linear_mib=0
    )
    assert n == 2
    assert enc2.fc1.weight.dtype == torch.int8
    assert enc2.norm.weight.dtype == torch.float32
    assert getattr(enc2, "_unsloth_te_runtime_scheme", None) == "int8"

    enc2.to("mps")
    out = enc2(x_cpu.to("mps")).cpu()
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9995


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [
        (1, 64, 256, False),
        (17, 130, 512, True),
        (65, 256, 1024, True),
        (130, 512, 1024, False),
    ],
)
def test_metal_rdna_int4_g64_linear_accuracy(monkeypatch, M, N, K, with_bias):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(5)
    w_f32 = torch.randn((N, K), dtype=torch.float32) * 0.08
    q_w, w_sc = metal_rdna.pack_int4_g64_cpu(w_f32)
    w_ref = metal_rdna.unpack_int4_g64_f32(q_w, w_sc).to("mps")

    x = torch.randn((M, K), device="mps", dtype=torch.float32) * 0.5
    x[:, 0] = 120.0  # outlier channel
    bias = torch.randn((N,), device="mps", dtype=torch.float32) * 0.2 if with_bias else None

    out = metal_rdna.int4_g64_linear_mps(x, q_w.to("mps"), w_sc.to("mps"), bias=bias)
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9999


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
def test_quantize_text_encoder_int4_mps_dense_and_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    cache_dir = tmp_path / "te_cache"
    src_dir = tmp_path / "src_model" / "text_encoder"
    src_dir.mkdir(parents=True)
    # Create a real source file stub so the SHA256 cache key engages
    (src_dir / "model.safetensors").write_bytes(b"stub-source-weights-v1")
    monkeypatch.setenv("UNSLOTH_MPS_TE_CACHE_DIR", str(cache_dir))

    torch.manual_seed(6)

    class ToyDenseEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(512, dtype=torch.bfloat16)
            self.fc1 = torch.nn.Linear(512, 1024, bias=True, dtype=torch.bfloat16)
            self.fc2 = torch.nn.Linear(1024, 512, bias=False, dtype=torch.bfloat16)

        def forward(self, x):
            return self.fc2(torch.nn.functional.silu(self.fc1(self.norm(x))))

    enc_ref = ToyDenseEncoder()
    sd_bf16 = {k: v.clone() for k, v in enc_ref.state_dict().items()}
    x_cpu = torch.randn((19, 512), dtype=torch.float32)
    x_cpu[:, 3] = 25.0  # channel outlier to exercise ConvRot Hadamard rotation
    ref = enc_ref.float()(x_cpu)

    # First call: cache miss -> ConvRot WHT + INT4 pack + atomic safetensors write + mmap re-bind
    enc1 = ToyDenseEncoder()
    enc1.load_state_dict(sd_bf16)
    n1 = metal_rdna.quantize_text_encoder_int4_mps(
        enc1, source_root=str(tmp_path / "src_model"), compute_dtype=torch.float32, min_linear_mib=0
    )
    assert n1 == 2
    assert enc1.fc1.weight.dtype == torch.uint8
    assert enc1.fc1.rot_group == 256
    assert enc1.norm.weight.dtype == torch.float32
    assert getattr(enc1, "_unsloth_te_runtime_scheme", None) == "int4"
    cache_files = list(cache_dir.glob("*.safetensors"))
    assert len(cache_files) == 1

    enc1.to("mps")
    out1 = enc1(x_cpu.to("mps")).cpu()
    cos1 = torch.nn.functional.cosine_similarity(out1.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out1).all()
    # Two stacked 4-bit group-64 ConvRot layers: analytical SQNR is ~0.9877 (single layer ~0.9938)
    assert cos1 >= 0.985
    # Verify single-layer ConvRot accuracy explicitly
    x_norm = enc_ref.norm.float()(x_cpu)
    fc1_ref = enc_ref.fc1.float()(x_norm)
    fc1_out = enc1.fc1(x_norm.to("mps")).cpu()
    assert torch.nn.functional.cosine_similarity(fc1_out.flatten(), fc1_ref.flatten(), dim=0).item() >= 0.992

    # Second call: cache HIT -> loads straight from mmap without touching source weights
    enc2 = ToyDenseEncoder()
    enc2.load_state_dict({k: torch.zeros_like(v) for k, v in sd_bf16.items()})
    enc2.norm.load_state_dict(enc_ref.norm.to(torch.bfloat16).state_dict())
    n2 = metal_rdna.quantize_text_encoder_int4_mps(
        enc2, source_root=str(tmp_path / "src_model"), compute_dtype=torch.float32, min_linear_mib=0
    )
    assert n2 == 2
    enc2.to("mps")
    out2 = enc2(x_cpu.to("mps")).cpu()
    assert torch.allclose(out1, out2, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
def test_quantize_text_encoder_int4_mps_from_int8_convrot(monkeypatch, tmp_path):
    from core.inference.diffusion_convrot import build_convrot_hadamard
    from core.inference.video_minimax_h3_te import _int8_convrot_linear_class

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    cache_dir = tmp_path / "te_cache_i8"
    monkeypatch.setenv("UNSLOTH_MPS_TE_CACHE_DIR", str(cache_dir))
    src_file = tmp_path / "hosted_int8.safetensors"
    src_file.write_bytes(b"stub-hosted-int8")

    torch.manual_seed(7)
    int8_cls = _int8_convrot_linear_class()
    h = build_convrot_hadamard(256, device=torch.device("cpu"), dtype=torch.float32)

    class ToyInt8Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = int8_cls(512, 256, bias=True, group_size=256)

        def forward(self, x):
            return self.proj(x)

    w_dense = torch.randn((256, 512), dtype=torch.float32) * 0.08
    w_rot = (w_dense.reshape(256, 2, 256) @ h.T).reshape(256, 512)
    scale = w_rot.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q_i8 = torch.round(w_rot / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    bias = torch.randn((256,), dtype=torch.float32) * 0.1

    enc = ToyInt8Encoder()
    enc.proj.weight = q_i8.clone()
    enc.proj.weight_scale = scale.unsqueeze(1).clone()
    enc.proj.bias = bias.clone()
    enc._unsloth_weight_files = (str(src_file),)

    x_cpu = torch.randn((17, 512), dtype=torch.float32)
    ref = enc(x_cpu)

    # Repack Int8ConvRotLinear -> DiscreteMpsInt4Linear (MUST NOT double-rotate!)
    n = metal_rdna.quantize_text_encoder_int4_mps(enc, compute_dtype=torch.float32, min_linear_mib=0)
    assert n == 1
    assert enc.proj.weight.dtype == torch.uint8
    assert enc.proj.rot_group == 256
    assert len(list(cache_dir.glob("*.safetensors"))) == 1

    enc.to("mps")
    out = enc(x_cpu.to("mps")).cpu()
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.992


def test_discrete_mps_skips_vae_channels_last(monkeypatch):
    from core.inference import diffusion_speed

    class ToyConv2dVae(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(16, 32, kernel_size=3, padding=1)

    mps_target = types.SimpleNamespace(backend="mps", device="mps", dtype=torch.float32)
    cuda_target = types.SimpleNamespace(backend="cuda", device="cuda", dtype=torch.bfloat16)

    # Discrete AMD MPS must NOT relayout Conv2d VAE weights to channels_last (NHWC)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    vae_amd = ToyConv2dVae()
    pipe_amd = types.SimpleNamespace(vae=vae_amd)
    assert diffusion_speed._vae_channels_last(pipe_amd, None, target=mps_target) is False
    assert vae_amd.conv.weight.is_contiguous(memory_format=torch.contiguous_format)

    # CUDA stays unchanged even when UNSLOTH_MPS_DISCRETE=1
    vae_cuda = ToyConv2dVae()
    assert (
        diffusion_speed._vae_channels_last(
            types.SimpleNamespace(vae=vae_cuda), None, target=cuda_target
        )
        is True
    )
    assert vae_cuda.conv.weight.is_contiguous(memory_format=torch.channels_last)

    # Apple Silicon (UNSLOTH_MPS_DISCRETE=0) stays unchanged
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    vae_apple = ToyConv2dVae()
    assert (
        diffusion_speed._vae_channels_last(
            types.SimpleNamespace(vae=vae_apple), None, target=mps_target
        )
        is True
    )
    assert vae_apple.conv.weight.is_contiguous(memory_format=torch.channels_last)


def test_discrete_mps_int4_download_planner_uses_hosted_int8_source(monkeypatch):
    from core.inference import diffusion as dmod
    from core.inference.diffusion_families import detect_family
    from core.inference.diffusion_precision import AutoTeQuant

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    mps_target = types.SimpleNamespace(backend="mps", device="mps", dtype=torch.float32)
    monkeypatch.setattr(dmod, "resolve_diffusion_device_target", lambda **kw: mps_target)

    called = {}

    def fake_hub_files(sources, api, logger=None):
        called["sources"] = sources
        return {c: [(s.filename, 9_300_000_000)] for c, s in sources.items()}

    import core.inference.diffusion_te_prequant as tpq

    monkeypatch.setattr(tpq, "te_prequant_hub_files", fake_hub_files)

    fam = detect_family("unsloth/Qwen-Image-2.1-Turbo-GGUF", override="qwen-image-2.1")
    assert fam is not None
    planned = dmod.DiffusionBackend()._te_prequant_plan_files(
        fam,
        AutoTeQuant("int4"),
        hf_token=None,
        gpu_ordinal=None,
        local_files_only=False,
        base_repo="Qwen/Qwen-Image-2.1-Turbo",
    )
    assert "text_encoder" in planned
    repo_id, files = planned["text_encoder"]
    assert repo_id == "unsloth/Qwen-Image-2.1-FP8"
    assert files[0][0] == "Qwen-Image-2.1-text_encoder-INT8-ConvRot.safetensors"


def test_discrete_mps_sdpa_guard_caps_score_elements(monkeypatch):
    from core import _mps_sdpa_guard as G

    # Z-Image at 768x1152: 30 heads, ~3700 tokens -> 410M scores (> 2^28)
    q = torch.empty(1, 30, 3700, 128)
    k = torch.empty(1, 30, 3700, 128)
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    rows_amd = G.chunk_rows(q, k)
    assert rows_amd is not None
    # 64 MiB fp32 budget (2^24 elements) -> <= 151 query rows per chunk (was 2418!)
    assert rows_amd == G.DISCRETE_MPS_SCORE_ELEMENTS // (30 * 3700)
    assert 1 <= rows_amd <= 200

    # Apple Silicon (UNSLOTH_MPS_DISCRETE=0) keeps the original 2^28 cap
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    rows_apple = G.chunk_rows(q, k)
    assert rows_apple == G.MPS_SCORE_ELEMENTS // (30 * 3700)


def test_discrete_mps_chunked_mlp_wraps_zimage_and_flux(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    seen_chunks = []

    class ToyFFN(torch.nn.Module):
        def forward(self, x):
            seen_chunks.append(int(x.shape[1]))
            return x * 2.0

    class ToyBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.feed_forward = ToyFFN()
            self.ff = ToyFFN()

    class ToyDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([ToyBlock(), ToyBlock()])

    dit = ToyDiT()
    wrapped = metal_rdna.install_discrete_mps_chunked_mlp(dit, chunk_tokens=16)
    assert wrapped == 4  # 2 layers x (feed_forward + ff)
    # Idempotent on second call
    assert metal_rdna.install_discrete_mps_chunked_mlp(dit, chunk_tokens=16) == 0

    if _HAS_MPS:
        x = torch.randn((1, 50, 8), device="mps", dtype=torch.float32)
        out = dit.layers[0].feed_forward(x)
        assert seen_chunks == [16, 16, 16, 2]
        assert torch.allclose(out, x * 2.0)


def test_reclaim_discrete_mps_offloaded_drops_stranded_groups(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    dropped = {"group": 0, "vae": 0}

    class FakeGroup:
        _unsloth_mps_zero_copy = True

        def _offload_to_memory(self):
            dropped["group"] += 1

    class FakeVAE(torch.nn.Module):
        def _unsloth_mps_phase_drop(self):
            dropped["vae"] += 1

    class FakeTokenizer:
        """Non-nn.Module component (like Qwen2Tokenizer) that raises AttributeError on .modules."""

        def __getattr__(self, key):
            raise AttributeError(f"FakeTokenizer has no attribute {key}")

    dit = torch.nn.Linear(4, 4)
    vae = FakeVAE()
    tokenizer = FakeTokenizer()
    scheduler = object()
    pipe = types.SimpleNamespace(
        components={
            "transformer": dit,
            "vae": vae,
            "tokenizer": tokenizer,
            "scheduler": scheduler,
        },
        transformer=dit,
        vae=vae,
    )
    aux_pipe = types.SimpleNamespace(components={"tokenizer": tokenizer}, transformer=dit, vae=vae)

    orig_offload_groups = diffusion_memory._offload_groups

    def _checked_offload_groups(m):
        # Must never be called on non-nn.Module objects like Qwen2Tokenizer
        assert callable(getattr(m, "modules", None))
        return [FakeGroup()] if m is dit else orig_offload_groups(m)

    monkeypatch.setattr(diffusion_memory, "_offload_groups", _checked_offload_groups)
    reclaimed = diffusion_memory.reclaim_discrete_mps_offloaded(pipe, aux_pipe)
    assert reclaimed == 2
    assert dropped == {"group": 1, "vae": 1}

    # Apple Silicon (UNSLOTH_MPS_DISCRETE=0) is a no-op
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    assert diffusion_memory.reclaim_discrete_mps_offloaded(pipe) == 0


def test_clear_gpu_cache_drains_mps_on_intel_mac(monkeypatch):
    from utils.hardware import hardware as hw

    called = {"mps": 0}
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CPU)
    monkeypatch.setattr(hw, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(hw, "_clear_mps_cache", lambda: called.__setitem__("mps", called["mps"] + 1))
    hw.clear_gpu_cache()
    assert called["mps"] == 1


def test_align_vae_dtype_skips_phase_offloaded_discrete_mps_vae():
    from core.inference.diffusion import DiffusionBackend

    class TinyVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 1)
            self._unsloth_mps_phase_offload = True

        def encode(self, x):
            return x

    vae = TinyVAE().to(dtype=torch.float16)
    dit = torch.nn.Linear(4, 4, dtype=torch.float32)
    pipe = types.SimpleNamespace(vae=vae, transformer=dit)
    orig_encode = vae.encode

    DiffusionBackend._align_vae_dtype(pipe, "transformer")
    DiffusionBackend._make_vae_encode_dtype_safe(pipe)

    assert next(vae.parameters()).dtype == torch.float16
    assert vae.encode == orig_encode
    assert not getattr(vae, "_unsloth_dtype_safe_encode", False)


def test_chunked_zimage_attention_parity_and_idempotent(monkeypatch):
    from diffusers.models.attention_processor import Attention
    from diffusers.models.transformers.transformer_z_image import ZSingleStreamAttnProcessor

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_METAL_RDNA_GEMM", raising=False)

    dim, heads, head_dim = 128, 4, 32

    class TinyZImageDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = Attention(
                query_dim=dim,
                cross_attention_dim=None,
                dim_head=head_dim,
                heads=heads,
                qk_norm="rms_norm",
                eps=1e-5,
                bias=False,
                out_bias=False,
                processor=ZSingleStreamAttnProcessor(),
            )

    dit = TinyZImageDiT().eval()
    if _HAS_MPS:
        dit = dit.to("mps")
        x = torch.randn(1, 70, dim, device="mps", dtype=torch.float32) * 0.2
        ang = torch.randn(1, 70, head_dim // 2, device="mps")
        freqs = torch.polar(torch.ones_like(ang), ang)
        mask = torch.ones(1, 70, device="mps", dtype=torch.bool)
        mask[0, -6:] = False
        with torch.inference_mode():
            ref = dit.attention(x, attention_mask=mask, freqs_cis=freqs)

    wrapped = metal_rdna.install_discrete_mps_chunked_attention(dit, chunk_tokens=16)
    assert wrapped == 1
    assert metal_rdna.install_discrete_mps_chunked_attention(dit, chunk_tokens=16) == 0

    if _HAS_MPS:
        with torch.inference_mode():
            got = dit.attention(x, attention_mask=mask, freqs_cis=freqs)
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item()
        max_diff = (ref - got).abs().max().item()
        assert cos > 0.999999, f"cos={cos}"
        assert max_diff < 1e-5, f"max_diff={max_diff}"


def test_chunked_qwen_double_attention_parity(monkeypatch):
    from diffusers.models.attention_processor import Attention
    from diffusers.models.transformers.transformer_qwenimage import QwenDoubleStreamAttnProcessor2_0

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_METAL_RDNA_GEMM", raising=False)

    dim, heads, head_dim = 128, 4, 32

    class TinyQwenDiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attention(
                query_dim=dim,
                cross_attention_dim=None,
                added_kv_proj_dim=dim,
                dim_head=head_dim,
                heads=heads,
                out_dim=dim,
                context_pre_only=False,
                bias=True,
                processor=QwenDoubleStreamAttnProcessor2_0(),
                qk_norm="rms_norm",
                eps=1e-6,
            )

    dit = TinyQwenDiT().eval()
    if _HAS_MPS:
        dit = dit.to("mps")
        img = torch.randn(1, 68, dim, device="mps", dtype=torch.float32) * 0.2
        txt = torch.randn(1, 12, dim, device="mps", dtype=torch.float32) * 0.2
        txt_mask = torch.ones(1, 12, device="mps", dtype=torch.bool)
        txt_mask[0, -2:] = False
        ang_i = torch.randn(68, head_dim // 2, device="mps")
        ang_t = torch.randn(12, head_dim // 2, device="mps")
        rot = (torch.polar(torch.ones_like(ang_i), ang_i), torch.polar(torch.ones_like(ang_t), ang_t))
        with torch.inference_mode():
            ref_img, ref_txt = dit.attn(
                img, encoder_hidden_states=txt, encoder_hidden_states_mask=txt_mask, image_rotary_emb=rot
            )

    wrapped = metal_rdna.install_discrete_mps_chunked_attention(dit, chunk_tokens=16)
    assert wrapped == 1

    if _HAS_MPS:
        with torch.inference_mode():
            got_img, got_txt = dit.attn(
                img, encoder_hidden_states=txt, encoder_hidden_states_mask=txt_mask, image_rotary_emb=rot
            )
        assert torch.allclose(ref_img, got_img, atol=1e-5, rtol=1e-5)
        assert torch.allclose(ref_txt, got_txt, atol=1e-5, rtol=1e-5)


def test_mps_sdpa_guard_preallocated_discrete_parity(monkeypatch):
    from core import _mps_sdpa_guard as guard

    if not _HAS_MPS:
        pytest.skip("MPS not available")
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    with torch.inference_mode():
        q = torch.randn(1, 4, 65, 32, device="mps", dtype=torch.float32)
        k = torch.randn(1, 4, 65, 32, device="mps", dtype=torch.float32)
        v = torch.randn(1, 4, 65, 32, device="mps", dtype=torch.float32)
        raw_sdpa = getattr(torch.nn.functional.scaled_dot_product_attention, "__wrapped__", torch.nn.functional.scaled_dot_product_attention)
        ref = raw_sdpa(q, k, v)
        got = guard._split(raw_sdpa, q, k, v, 16, {})
        assert torch.allclose(ref, got, atol=1e-5, rtol=1e-5)

        ref_c = raw_sdpa(q, k, v, is_causal=True)
        got_c = guard._split(raw_sdpa, q, k, v, 16, {"is_causal": True})
        assert torch.allclose(ref_c, got_c, atol=1e-5, rtol=1e-5)


def test_zimage_cfg_split_enabled_under_group_offload_on_discrete_mps(monkeypatch):
    from core.inference import diffusion_zimage_cfg_split as zsplit

    class FakeZImage(torch.nn.Module):
        pass

    mod = FakeZImage().eval()
    mod.__dict__[zsplit._POLICY_ATTR] = zsplit._GROUP_POLICY
    mod.__dict__[zsplit._STREAM_STATE_ATTR] = {"streamed": 37}
    mod.__dict__[zsplit._COMPILED_ONLY_ATTR] = True

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    assert zsplit._declined_now(mod) is None
    assert zsplit._eager_now(None, mod, mod.__dict__) is False

    # Non-discrete MPS / Apple Silicon keeps original decline behavior
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    assert zsplit._declined_now(mod) == "denoiser blocks stream (group offload)"


def test_vae_attn_chunked_uses_64mb_on_discrete_mps(monkeypatch):
    from core.inference import diffusion_vae_attn_chunked as vac

    seen = {}
    monkeypatch.setattr(vac, "patch_attention_modules", lambda vae, mb: seen.setdefault("mb", mb) or 1)
    target = types.SimpleNamespace(backend="mps")
    vae = torch.nn.Module()

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    vac.install(vae, target)
    assert seen["mb"] == 64

    seen.clear()
    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "0")
    vac.install(vae, target)
    assert seen["mb"] == vac.MPS_SCORE_BUDGET_MB


def _synthetic_q5k_blocks(N: int, K: int, seed: int = 5):
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sb = (N * K) // 256
    buf = np.zeros((n_sb, 176), dtype=np.uint8)
    d = rng.uniform(0.001, 0.01, size=(n_sb, 1)).astype(np.float16)
    dmin = rng.uniform(0.001, 0.01, size=(n_sb, 1)).astype(np.float16)
    buf[:, 0:2] = d.view(np.uint8)
    buf[:, 2:4] = dmin.view(np.uint8)
    buf[:, 4:16] = rng.integers(0, 256, size=(n_sb, 12), dtype=np.uint8)
    buf[:, 16:48] = rng.integers(0, 256, size=(n_sb, 32), dtype=np.uint8)
    buf[:, 48:176] = rng.integers(0, 256, size=(n_sb, 128), dtype=np.uint8)
    return buf.reshape(-1)


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
@pytest.mark.parametrize(
    "qtype_name,M,N,K,with_bias",
    [
        ("Q4_K", 17, 130, 512, True),     # 64x128 kernel
        ("Q4_K", 130, 260, 1024, True),   # 128x128 db split-K (single split)
        ("Q4_K", 129, 256, 4352, False),  # 128x128 db split-K (multi-split > 4096 K)
        ("Q5_K", 17, 130, 512, True),     # 64x128 kernel
        ("Q5_K", 130, 260, 1024, True),   # 128x128 db split-K (single split)
        ("Q5_K", 129, 256, 4352, False),  # 128x128 db split-K (multi-split > 4096 K)
    ],
)
def test_metal_rdna_q4k_q5k_splitk_accuracy(monkeypatch, qtype_name, M, N, K, with_bias):
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    qtype = getattr(gguf.GGMLQuantizationType, qtype_name)
    torch.manual_seed(5)
    q_np = _synthetic_q4k_blocks(N, K, seed=4) if qtype_name == "Q4_K" else _synthetic_q5k_blocks(N, K, seed=5)
    deq_np = gguf.quants.dequantize(q_np, qtype).reshape(N, K)
    w_ref = torch.from_numpy(deq_np).to("mps", dtype=torch.float32)

    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = qtype

    x = torch.randn((M, K), device="mps", dtype=torch.float32) * 0.5
    x[:, 7] = 100.0  # outlier channel
    bias = torch.randn((N,), device="mps", dtype=torch.float32) * 0.1 if with_bias else None

    out = metal_rdna.gguf_linear_mps(x, raw, bias=bias, compute_dtype=torch.float32, use_torch=False)
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9999, f"{qtype_name} ({M},{N},{K}) cos={cos}"


def test_chunked_flux3_attention_and_norm_parity(monkeypatch):
    from diffusers.models.transformers.transformer_flux3 import (
        Flux3PosEmbed,
        Flux3SingleTransformerBlock,
    )

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_METAL_RDNA_GEMM", raising=False)

    dim, heads, head_dim = 128, 4, 32

    class TinyFlux3DiT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Flux3SingleTransformerBlock(
                dim=dim, num_attention_heads=heads, attention_head_dim=head_dim, mlp_ratio=2.0
            )

    dit = TinyFlux3DiT().eval()
    pos_embed = Flux3PosEmbed(theta=10000, axes_dim=[8, 8, 8, 8])

    if _HAS_MPS:
        dit = dit.to("mps")
        x = torch.randn(1, 70, dim, device="mps", dtype=torch.float32) * 0.2
        ids = torch.arange(70, device="mps").unsqueeze(-1).expand(70, 4).float()
        rot = pos_embed(ids)
        with torch.inference_mode():
            ref = dit.block.attn(x, image_rotary_emb=rot)

    wrapped_mlp = metal_rdna.install_discrete_mps_chunked_mlp(dit, chunk_tokens=16)
    wrapped_attn = metal_rdna.install_discrete_mps_chunked_attention(dit, chunk_tokens=16)
    assert wrapped_mlp == 1
    assert getattr(dit.block.norm, "_unsloth_mps_chunked_mlp", False) is True
    assert wrapped_attn == 1
    assert metal_rdna.install_discrete_mps_chunked_attention(dit, chunk_tokens=16) == 0

    if _HAS_MPS:
        with torch.inference_mode():
            got = dit.block.attn(x, image_rotary_emb=rot)
        cos = torch.nn.functional.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item()
        max_diff = (ref - got).abs().max().item()
        assert cos > 0.999999, f"cos={cos}"
        assert max_diff < 1e-5, f"max_diff={max_diff}"


def test_flux3_const_mod_dedup_parity(monkeypatch):
    from diffusers.models.transformers.transformer_flux3 import Flux3AdaLayerNorm, Flux3Modulation

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delenv("UNSLOTH_METAL_RDNA_GEMM", raising=False)

    dim = 64

    class TinyFlux3ModHost(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mod = Flux3Modulation(dim=dim, bias=False)
            self.norm_out = Flux3AdaLayerNorm(dim=dim)

    host = TinyFlux3ModHost().eval()
    if _HAS_MPS:
        host = host.to("mps")
        t1 = torch.randn(1, 1, dim, device="mps", dtype=torch.float32)
        t_exp = t1.expand(1, 64, dim)
        t_mat = torch.nn.functional.silu(t_exp)
        t_var = torch.randn(1, 64, dim, device="mps", dtype=torch.float32)
        hs = torch.randn(1, 64, dim, device="mps", dtype=torch.float32)
        with torch.inference_mode():
            ref_exp = host.mod(t_exp)
            ref_mat = host.mod(t_mat)
            ref_var = host.mod(t_var)
            ref_ada = host.norm_out(hs, t_exp)

    wrapped = metal_rdna.install_discrete_mps_flux3_const_mod(host)
    assert wrapped == 2
    assert metal_rdna.install_discrete_mps_flux3_const_mod(host) == 0

    if _HAS_MPS:
        with torch.inference_mode():
            got_exp = host.mod(t_exp)
            got_mat = host.mod(t_mat)
            got_var = host.mod(t_var)
            got_ada = host.norm_out(hs, t_exp)
        assert got_exp.stride(1) == 0
        assert got_mat.stride(1) == 0
        assert torch.allclose(ref_exp, got_exp, atol=1e-5, rtol=1e-5)
        assert torch.allclose(ref_mat, got_mat, atol=1e-5, rtol=1e-5)
        assert torch.allclose(ref_var, got_var, atol=1e-5, rtol=1e-5)
        assert torch.allclose(ref_ada, got_ada, atol=1e-5, rtol=1e-5)


def test_metal_rdna_splitk_superblocks_env(monkeypatch):
    monkeypatch.delenv(metal_rdna.METAL_RDNA_SPLITK_SB_ENV, raising=False)
    assert metal_rdna._splitk_superblocks() == 4
    monkeypatch.setenv(metal_rdna.METAL_RDNA_SPLITK_SB_ENV, "16")
    assert metal_rdna._splitk_superblocks() == 16
    for bad in ("0", "65", "abc"):
        monkeypatch.setenv(metal_rdna.METAL_RDNA_SPLITK_SB_ENV, bad)
        assert metal_rdna._splitk_superblocks() == 4


@pytest.mark.skipif(not _HAS_MPS, reason="Requires live MPS GPU")
@pytest.mark.parametrize("qtype_name", ["Q2_K", "Q4_K"])
def test_metal_rdna_128x128_relative_error_bounded(monkeypatch, qtype_name):
    """Cosine similarity hides fp16 accumulation drift; bound the relative Frobenius error instead.
    16-superblock slices measured ~0.93% here, 4-superblock slices ~0.47%."""
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    monkeypatch.delenv(metal_rdna.METAL_RDNA_SPLITK_SB_ENV, raising=False)
    N, K, M = 256, 4096, 256
    gen = _synthetic_q2k_blocks if qtype_name == "Q2_K" else _synthetic_q4k_blocks
    qtype = getattr(gguf.GGMLQuantizationType, qtype_name)
    q_np = gen(N, K, seed=7)
    w_ref = torch.from_numpy(gguf.quants.dequantize(q_np, qtype).reshape(N, K)).double()
    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = qtype
    torch.manual_seed(7)
    x = torch.randn((M, K), dtype=torch.float32)
    out = metal_rdna.gguf_linear_mps(x.to("mps"), raw, compute_dtype=torch.float32, use_torch=False)
    assert out is not None
    ref = x.double() @ w_ref.T
    rel = ((out.cpu().double() - ref).norm() / ref.norm()).item()
    assert rel < 7e-3


@pytest.mark.skipif(not diffusion_device.has_mps_amd_gemm(torch), reason="Requires torch-mps-amd r1")
def test_patched_mps_gguf_staging_policy(monkeypatch):
    from core.inference.diffusion_speed import fp16_accumulation_scope

    monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "1")
    monkeypatch.setenv("UNSLOTH_MPS_GGUF_TORCH_LINEAR", "1")
    with fp16_accumulation_scope(False):
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 1024, 24576, 4096)
        assert metal_rdna._gguf_torch_linear_eligible(torch, "Q8_0", 1024, 4096, 4096)
    with fp16_accumulation_scope(True):
        assert metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 1024, 24576, 4096)
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 64, 24576, 4096)
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 1024, 28672, 4096)
        monkeypatch.setenv("UNSLOTH_MPS_GGUF_TORCH_LINEAR", "0")
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 1024, 24576, 4096)
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q8_0", 1024, 4096, 4096)


@pytest.mark.skipif(
    not _HAS_MPS or not diffusion_device.has_mps_amd_gemm(torch), reason="Requires live AMD MPS r1"
)
@pytest.mark.parametrize("qname", ["Q2_K", "Q8_0"])
def test_patched_mps_staged_gguf_keeps_large_activations_finite(monkeypatch, qname):
    import gguf
    from diffusers.quantizers.gguf.utils import GGUFParameter

    from core.inference.diffusion_speed import fp16_accumulation_scope

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    monkeypatch.setenv("UNSLOTH_MPS_GGUF_TORCH_LINEAR", "1")
    monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "1")
    m, n, k = 257, 256, 1024
    qtype = getattr(gguf.GGMLQuantizationType, qname)
    rng = torch.Generator().manual_seed(58)
    if qname == "Q2_K":
        packed = _synthetic_q2k_blocks(n, k).reshape(n, -1)
    else:
        packed = gguf.quants.quantize((torch.randn(n, k, generator=rng) * 0.01).numpy(), qtype)
    weight = GGUFParameter(torch.from_numpy(packed).to("mps"), quant_type=qtype)
    reference = torch.from_numpy(gguf.quants.dequantize(packed, qtype).reshape(n, k))
    x = torch.randn(m, k, generator=rng) * 0.5
    x[::4, 7] = 9e5
    bias = torch.randn(n, generator=rng)
    expected = torch.nn.functional.linear(x, reference, bias)
    x = x.to("mps")
    bias = bias.to("mps")
    with fp16_accumulation_scope(qname == "Q2_K"):
        assert metal_rdna._gguf_torch_linear_eligible(torch, qname, m, n, k)
        actual = metal_rdna.gguf_linear_mps(x, weight, bias).cpu()
        staged = metal_rdna._gguf_torch_linear(
            metal_rdna._get_lib(), x, weight.as_tensor(), bias, qname, n, k
        ).cpu()
    torch.testing.assert_close(actual, staged, rtol=0, atol=0)
    assert torch.isfinite(actual).all()
    assert (actual - expected).norm() / expected.norm() < 0.0015

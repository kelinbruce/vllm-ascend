# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ascend 310P build-integration smoke tests for migrated NetOps operators."""

import importlib

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.utils import bootstrap_custom_op_env

_NETOPS_SYMBOLS = (
    "_C_ascend::npu_adn_expand",
    "_C_ascend::npu_adn_fused_infer_attention",
    "_C_ascend::npu_adn_quant_matmul_dequant",
    "_C_ascend::npu_adn_rejection_greedy_sampling",
    "_C_ascend::npu_adn_rejection_random_sampling",
    "_C_ascend::npu_adn_reshape_and_cache_nz",
    "_C_ascend::npu_adn_reshape_and_cache_nz_inplace",
    "_C_ascend::npu_adn_rms_norm",
    "_C_ascend::npu_adn_sample_recovered_token",
)


@pytest.fixture(scope="module", autouse=True)
def load_native_extension():
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    bootstrap_custom_op_env(include_vendor_lib=True)
    importlib.import_module("vllm_ascend.vllm_ascend_C")
    torch.npu.set_device(0)


def test_netops_dispatcher_registration():
    for symbol in _NETOPS_SYMBOLS:
        torch._C._dispatch_find_schema_or_throw(symbol, "")
        assert torch._C._dispatch_has_kernel_for_dispatch_key(symbol, "PrivateUse1")
        assert torch._C._dispatch_has_kernel_for_dispatch_key(symbol, "Meta")

    inplace_symbol = "_C_ascend::npu_adn_reshape_and_cache_nz_inplace"
    assert torch._C._dispatch_has_kernel_for_dispatch_key(inplace_symbol, "Functionalize")


def test_rms_norm_fp16_eager_smoke():
    epsilon = 1e-6
    x_cpu = torch.linspace(-2.0, 2.0, 4 * 128, dtype=torch.float32).reshape(4, 128)
    gamma_cpu = torch.linspace(0.5, 1.5, 128, dtype=torch.float32)
    x = x_cpu.to(device="npu", dtype=torch.float16)
    gamma = gamma_cpu.to(device="npu", dtype=torch.float16)

    y, rstd = torch.ops._C_ascend.npu_adn_rms_norm(x, gamma, epsilon)
    torch.npu.synchronize()

    x_reference = x_cpu.to(torch.float16).float()
    gamma_reference = gamma_cpu.to(torch.float16).float()
    variance = x_reference.square().mean(dim=-1, keepdim=True)
    expected_rstd = torch.rsqrt(variance + epsilon)
    expected_y = (x_reference * expected_rstd * gamma_reference).to(torch.float16)

    assert y.shape == x.shape
    assert rstd.shape == (4, 1)
    assert y.dtype == torch.float16
    assert rstd.dtype == torch.float32
    torch.testing.assert_close(y.cpu(), expected_y, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(rstd.cpu(), expected_rstd, rtol=2e-5, atol=2e-6)

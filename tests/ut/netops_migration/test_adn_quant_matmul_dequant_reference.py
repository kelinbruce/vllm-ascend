# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tests.netops_migration.adn_quant_matmul_dequant_reference import (
    adn_quant_matmul_dequant_reference,
)


def _case(m: int, k: int, n: int):
    x_values = np.linspace(-3.5, 4.0, num=m * k, dtype=np.float64).reshape(m, k).astype(np.float16)
    weight_values = ((np.arange(n * k, dtype=np.int64).reshape(n, k) * 17 + 11) % 255 - 127).astype(np.int8)
    weight_scale = np.linspace(0.001, 0.025, num=n, dtype=np.float32)
    return x_values, weight_values, weight_scale


@pytest.mark.parametrize(("m", "k", "n"), ((1, 16, 16), (2, 32, 48), (17, 64, 32)))
def test_dynamic_pertoken_boundaries_match_independent_formula(m, k, n):
    x, weight, weight_scale = _case(m, k, n)

    output = adn_quant_matmul_dequant_reference(x, weight, weight_scale)

    scales = np.max(np.abs(x.astype(np.float64)), axis=1) / 127.0
    quantized = np.clip(np.rint(x.astype(np.float64) / scales[:, None]), -128, 127).astype(np.int64)
    expected = (quantized @ weight.astype(np.int64).T).astype(np.float64)
    expected *= scales[:, None] * weight_scale.astype(np.float64)[None, :]
    np.testing.assert_array_equal(output, expected.astype(np.float16))
    assert output.shape == (m, n)
    assert output.dtype == np.dtype(np.float16)


def test_fixed_pertoken_scales_and_smooth_scale():
    x, weight, weight_scale = _case(3, 32, 16)
    x_scale = np.array([0.025, 0.05, 0.125], dtype=np.float32)
    smooth_scale = np.linspace(0.25, 1.75, num=32, dtype=np.float16)

    output = adn_quant_matmul_dequant_reference(
        x,
        weight,
        weight_scale,
        x_scale=x_scale,
        smooth_scale=smooth_scale,
    )

    effective = x.astype(np.float64) * smooth_scale.astype(np.float64)[None, :]
    quantized = np.clip(np.rint(effective / x_scale.astype(np.float64)[:, None]), -128, 127).astype(np.int64)
    expected = (quantized @ weight.astype(np.int64).T).astype(np.float64)
    expected *= x_scale.astype(np.float64)[:, None] * weight_scale.astype(np.float64)[None, :]
    np.testing.assert_array_equal(output, expected.astype(np.float16))


@pytest.mark.parametrize("scalar_shape", ("scalar", "vector"))
def test_fixed_pertensor_scale(scalar_shape):
    x, weight, weight_scale = _case(4, 16, 32)
    x_scale = np.array(0.0625, dtype=np.float32)
    if scalar_shape == "vector":
        x_scale = x_scale.reshape(1)

    output = adn_quant_matmul_dequant_reference(
        x,
        weight,
        weight_scale,
        x_scale=x_scale,
        quant_mode="pertensor",
    )

    quantized = np.clip(np.rint(x.astype(np.float64) / 0.0625), -128, 127).astype(np.int64)
    expected = (quantized @ weight.astype(np.int64).T).astype(np.float64)
    expected *= 0.0625 * weight_scale.astype(np.float64)[None, :]
    np.testing.assert_array_equal(output, expected.astype(np.float16))


def test_zero_dynamic_row_stays_zero():
    _, weight, weight_scale = _case(1, 16, 16)
    x = np.zeros((2, 16), dtype=np.float16)

    output = adn_quant_matmul_dequant_reference(x, weight, weight_scale)

    np.testing.assert_array_equal(output, np.zeros((2, 16), dtype=np.float16))


def test_weight_transpose_is_fixed_true():
    x, weight, weight_scale = _case(2, 16, 32)
    x_scale = np.array([0.1, 0.2], dtype=np.float32)

    output = adn_quant_matmul_dequant_reference(x, weight, weight_scale, x_scale=x_scale)

    assert output.shape == (2, 32)
    quantized = np.clip(np.rint(x.astype(np.float64) / x_scale[:, None]), -128, 127).astype(np.int64)
    expected_accumulator = quantized @ weight.astype(np.int64).T
    assert expected_accumulator.shape == output.shape


@pytest.mark.parametrize(
    ("mutator", "message"),
    (
        (lambda x, w, s: {"x": x.astype(np.float32)}, "float16"),
        (lambda x, w, s: {"quantized_weight": w.astype(np.int16)}, "int8"),
        (lambda x, w, s: {"weight_scale": s.astype(np.float16)}, "float32"),
        (lambda x, w, s: {"quantized_weight": w[:, :-1]}, "K dimensions"),
        (lambda x, w, s: {"quantized_weight": w[:15], "weight_scale": s[:15]}, "aligned"),
        (lambda x, w, s: {"weight_scale": s[:-1]}, "length"),
        (lambda x, w, s: {"quant_mode": "perchannel"}, "quant_mode"),
        (lambda x, w, s: {"quant_mode": "pertensor"}, "dynamic quantization"),
        (lambda x, w, s: {"x_scale": np.ones(3, dtype=np.float32)}, r"shape \[M\]"),
        (lambda x, w, s: {"bias": np.zeros(16, dtype=np.int32)}, "bias is not supported"),
        (lambda x, w, s: {"x_offset": np.zeros(1, dtype=np.float32)}, "x_offset is not supported"),
        (lambda x, w, s: {"smooth_scale": np.ones(15, dtype=np.float16)}, r"shape \[K\]"),
    ),
)
def test_invalid_contracts_are_rejected(mutator, message):
    x, weight, weight_scale = _case(2, 16, 16)
    arguments = {"x": x, "quantized_weight": weight, "weight_scale": weight_scale}
    arguments.update(mutator(x, weight, weight_scale))

    with pytest.raises((TypeError, ValueError), match=message):
        adn_quant_matmul_dequant_reference(**arguments)

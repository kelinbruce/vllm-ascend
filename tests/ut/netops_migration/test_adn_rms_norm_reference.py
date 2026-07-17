# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tests.netops_migration.adn_rms_norm_reference import (
    adn_rms_norm_reference,
    round_to_bfloat16,
)


@pytest.mark.parametrize(
    ("dtype", "shape", "gamma_shape", "epsilon", "atol", "rtol"),
    (
        (np.float16, (2, 8), (8,), 1e-6, 2e-3, 2e-3),
        (np.float32, (2, 3, 16), (16,), 1e-5, 2e-6, 2e-6),
        (np.float32, (2, 3, 4), (3, 4), 0.0, 2e-6, 2e-6),
        (np.float16, (1, 1), (1,), 1.0, 2e-3, 2e-3),
    ),
)
def test_rms_norm_matches_direct_high_precision_formula(dtype, shape, gamma_shape, epsilon, atol, rtol):
    values = np.linspace(-3.0, 4.0, num=np.prod(shape), dtype=np.float64).reshape(shape).astype(dtype)
    gamma = np.linspace(0.5, 1.5, num=np.prod(gamma_shape), dtype=np.float64).reshape(gamma_shape).astype(dtype)

    output, rstd = adn_rms_norm_reference(values, gamma, epsilon)

    axes = tuple(range(values.ndim - gamma.ndim, values.ndim))
    expected_rstd = 1.0 / np.sqrt(np.mean(values.astype(np.float64) ** 2, axis=axes, keepdims=True) + epsilon)
    expected = values.astype(np.float64) * expected_rstd * gamma.astype(np.float64)
    np.testing.assert_allclose(output, expected.astype(dtype), atol=atol, rtol=rtol)
    np.testing.assert_allclose(rstd, expected_rstd.astype(np.float32), atol=2e-6, rtol=2e-6)
    assert output.shape == values.shape
    assert output.dtype == values.dtype
    assert rstd.shape == values.shape[: values.ndim - gamma.ndim] + (1,) * gamma.ndim
    assert rstd.dtype == np.dtype(np.float32)


def test_bfloat16_emulation_rounds_inputs_weights_and_output():
    values = round_to_bfloat16(np.array([[0.1, -0.3, 1.7, 8.2]], dtype=np.float32))
    gamma = round_to_bfloat16(np.array([1.1, 0.7, -0.5, 2.0], dtype=np.float32))

    output, rstd = adn_rms_norm_reference(values, gamma, 1e-6, emulate_bfloat16=True)

    np.testing.assert_array_equal(output, round_to_bfloat16(output))
    assert output.dtype == np.dtype(np.float32)
    assert rstd.dtype == np.dtype(np.float32)
    assert rstd.shape == (1, 1)


@pytest.mark.parametrize("epsilon", (0.0, 1e-12, 1e-6, 1.0))
def test_epsilon_boundaries_are_finite_for_nonzero_inputs(epsilon):
    values = np.array([[1e-6, -1e-6, 1e6, -1e6]], dtype=np.float32)
    gamma = np.ones(4, dtype=np.float32)

    output, rstd = adn_rms_norm_reference(values, gamma, epsilon)

    assert np.all(np.isfinite(output))
    assert np.all(np.isfinite(rstd))


def test_extreme_fp32_inputs_use_float64_accumulation():
    values = np.array([[np.finfo(np.float32).max / 4, -np.finfo(np.float32).max / 4]], dtype=np.float32)
    gamma = np.array([1.0, 1.0], dtype=np.float32)

    output, rstd = adn_rms_norm_reference(values, gamma)

    assert np.all(np.isfinite(output))
    assert np.all(np.isfinite(rstd))
    np.testing.assert_allclose(np.abs(output), np.sqrt(1.0), rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize(
    ("x", "gamma", "epsilon", "message"),
    (
        (np.ones((2, 3), dtype=np.int32), np.ones(3, dtype=np.float32), 1e-6, "x must"),
        (np.ones((2, 3), dtype=np.float32), np.ones(2, dtype=np.float32), 1e-6, "trailing"),
        (np.ones((2, 0), dtype=np.float32), np.ones(0, dtype=np.float32), 1e-6, "zero-sized"),
        (np.ones((2, 3), dtype=np.float32), np.ones(3, dtype=np.float32), -1.0, "non-negative"),
        (np.ones((2, 3), dtype=np.float32), np.ones(3, dtype=np.float32), np.inf, "finite"),
    ),
)
def test_invalid_contracts_are_rejected(x, gamma, epsilon, message):
    with pytest.raises((TypeError, ValueError), match=message):
        adn_rms_norm_reference(x, gamma, epsilon)

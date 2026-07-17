# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""High-precision CPU reference for the migrated ``adn_rms_norm``."""

import numpy as np
import numpy.typing as npt


def round_to_bfloat16(values: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Round float32 values to bfloat16 precision while storing float32."""

    array = np.asarray(values, dtype=np.float32)
    bits = array.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    rounded_bits = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    return rounded_bits.view(np.float32)


def adn_rms_norm_reference(
    x: npt.NDArray[np.floating],
    gamma: npt.NDArray[np.floating],
    epsilon: float = 1e-6,
    *,
    emulate_bfloat16: bool = False,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.float32]]:
    """Return normalized output and float32 reciprocal RMS metadata.

    Accumulation is performed in float64 so this reference remains independent
    of the Device reduction order. ``gamma`` describes the trailing normalized
    dimensions. The returned ``rstd`` retains the rank of ``x`` and replaces
    those normalized dimensions with ones.
    """

    input_values = np.asarray(x)
    weights = np.asarray(gamma)
    if input_values.dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise TypeError("x must be float16 or float32 (bf16 is represented by rounded float32)")
    if weights.dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise TypeError("gamma must be float16 or float32")
    if input_values.ndim < 1 or weights.ndim < 1 or weights.ndim > input_values.ndim:
        raise ValueError("x and gamma ranks are invalid")
    if input_values.ndim > 8 or weights.ndim > 8:
        raise ValueError("x and gamma rank must not exceed 8")
    if input_values.shape[-weights.ndim :] != weights.shape:
        raise ValueError("gamma shape must equal the trailing x shape")
    if any(dimension == 0 for dimension in (*input_values.shape, *weights.shape)):
        raise ValueError("zero-sized dimensions are not supported")
    if isinstance(epsilon, (bool, np.bool_)) or not np.isscalar(epsilon):
        raise TypeError("epsilon must be a scalar")
    epsilon_value = float(epsilon)
    if not np.isfinite(epsilon_value) or epsilon_value < 0:
        raise ValueError("epsilon must be finite and non-negative")

    if emulate_bfloat16:
        if input_values.dtype != np.dtype(np.float32) or weights.dtype != np.dtype(np.float32):
            raise TypeError("bf16 emulation requires float32 storage")
        input_values = round_to_bfloat16(input_values)
        weights = round_to_bfloat16(weights)

    reduction_axes = tuple(range(input_values.ndim - weights.ndim, input_values.ndim))
    input_high_precision = input_values.astype(np.float64)
    mean_square = np.mean(input_high_precision * input_high_precision, axis=reduction_axes, keepdims=True)
    rstd = np.reciprocal(np.sqrt(mean_square + epsilon_value)).astype(np.float32)
    normalized = input_high_precision * rstd.astype(np.float64) * weights.astype(np.float64)

    if emulate_bfloat16:
        output = round_to_bfloat16(normalized.astype(np.float32))
    else:
        output = normalized.astype(np.asarray(x).dtype)
    return output, rstd

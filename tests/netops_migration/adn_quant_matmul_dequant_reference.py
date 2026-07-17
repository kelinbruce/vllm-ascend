# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""High-precision CPU reference for ``adn_quant_matmul_dequant``."""

from typing import Literal

import numpy as np
import numpy.typing as npt

QuantMode = Literal["pertoken", "pertensor"]


def _validate_inputs(
    x: npt.NDArray[np.float16],
    quantized_weight: npt.NDArray[np.int8],
    weight_scale: npt.NDArray[np.float32],
    *,
    bias: npt.NDArray | None,
    x_scale: npt.NDArray[np.float32] | None,
    x_offset: npt.NDArray | None,
    smooth_scale: npt.NDArray[np.float16] | None,
    quant_mode: str,
) -> tuple[int, int, int]:
    if x.dtype != np.dtype(np.float16) or x.ndim != 2:
        raise TypeError("x must be a rank-2 float16 array")
    if quantized_weight.dtype != np.dtype(np.int8) or quantized_weight.ndim != 2:
        raise TypeError("quantized_weight must be a rank-2 int8 logical [N, K] array")
    if weight_scale.dtype != np.dtype(np.float32) or weight_scale.ndim != 1:
        raise TypeError("weight_scale must be a rank-1 float32 array")
    if not x.size or not quantized_weight.size or not weight_scale.size:
        raise ValueError("empty inputs are not supported")

    m, k = x.shape
    n, weight_k = quantized_weight.shape
    if weight_k != k:
        raise ValueError("x and weight K dimensions must match")
    if n % 16 or k % 16:
        raise ValueError("logical weight N and K must be aligned to 16")
    if weight_scale.shape != (n,):
        raise ValueError("weight_scale length must equal N")
    if quant_mode not in ("pertoken", "pertensor"):
        raise ValueError("quant_mode must be 'pertoken' or 'pertensor'")
    if bias is not None:
        raise ValueError("bias is not supported by the migrated contract")
    if x_offset is not None:
        raise ValueError("x_offset is not supported by the migrated contract")

    if x_scale is None:
        if quant_mode != "pertoken":
            raise ValueError("dynamic quantization only supports per-token mode")
    else:
        if x_scale.dtype != np.dtype(np.float32):
            raise TypeError("x_scale must be float32")
        if quant_mode == "pertoken" and x_scale.shape != (m,):
            raise ValueError("per-token x_scale must have shape [M]")
        if quant_mode == "pertensor" and x_scale.shape not in ((), (1,)):
            raise ValueError("per-tensor x_scale must be scalar or shape [1]")
        if not np.all(np.isfinite(x_scale)) or np.any(x_scale <= 0):
            raise ValueError("x_scale values must be finite and positive")

    if smooth_scale is not None:
        if smooth_scale.dtype != np.dtype(np.float16) or smooth_scale.shape != (k,):
            raise TypeError("smooth_scale must be a float16 array with shape [K]")
        if not np.all(np.isfinite(smooth_scale)):
            raise ValueError("smooth_scale values must be finite")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(weight_scale)):
        raise ValueError("floating-point inputs must be finite")
    return m, k, n


def adn_quant_matmul_dequant_reference(
    x: npt.NDArray[np.float16],
    quantized_weight: npt.NDArray[np.int8],
    weight_scale: npt.NDArray[np.float32],
    *,
    bias: npt.NDArray | None = None,
    x_scale: npt.NDArray[np.float32] | None = None,
    x_offset: npt.NDArray | None = None,
    smooth_scale: npt.NDArray[np.float16] | None = None,
    quant_mode: QuantMode = "pertoken",
) -> npt.NDArray[np.float16]:
    """Quantize ``x``, multiply by logical ``[N, K]`` weight, and dequantize.

    The reference uses float64 for scale arithmetic and int64 for the exact
    integer accumulation. Weight transpose is deliberately fixed: the public
    logical weight is ``[N, K]`` and multiplication uses ``weight.T``.
    Dynamic per-token quantization derives ``max(abs(x)) / 127`` after the
    optional smooth-scale multiplication. A zero row stays exactly zero.
    """

    inputs = np.asarray(x)
    weight = np.asarray(quantized_weight)
    channel_scale = np.asarray(weight_scale)
    provided_x_scale = None if x_scale is None else np.asarray(x_scale)
    smoothing = None if smooth_scale is None else np.asarray(smooth_scale)
    _validate_inputs(
        inputs,
        weight,
        channel_scale,
        bias=bias,
        x_scale=provided_x_scale,
        x_offset=x_offset,
        smooth_scale=smoothing,
        quant_mode=quant_mode,
    )

    effective_x = inputs.astype(np.float64)
    if smoothing is not None:
        effective_x *= smoothing.astype(np.float64)[None, :]

    if provided_x_scale is None:
        dequant_scale = np.max(np.abs(effective_x), axis=1) / 127.0
    elif quant_mode == "pertoken":
        dequant_scale = provided_x_scale.astype(np.float64)
    else:
        dequant_scale = np.full(inputs.shape[0], float(provided_x_scale.reshape(-1)[0]), dtype=np.float64)

    scaled = np.zeros_like(effective_x)
    np.divide(effective_x, dequant_scale[:, None], out=scaled, where=dequant_scale[:, None] != 0)
    quantized_x = np.clip(np.rint(scaled), -128, 127).astype(np.int8)

    accumulator = quantized_x.astype(np.int64) @ weight.astype(np.int64).T
    result = accumulator.astype(np.float64)
    result *= dequant_scale[:, None]
    result *= channel_scale.astype(np.float64)[None, :]
    return result.astype(np.float16)

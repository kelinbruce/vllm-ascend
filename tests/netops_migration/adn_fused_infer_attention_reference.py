# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""High-precision paged-attention Golden for the migrated FIA subset."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt


def generate_adn_fia_compressed_mask_reference(head_dim: int) -> npt.NDArray[np.float16]:
    """Generate the source-defined 310P compressed causal mask."""

    if head_dim == 128:
        block_size, query_step = 128, 32
    elif head_dim == 256:
        block_size, query_step = 64, 16
    else:
        raise ValueError("compressed mask only supports head_dim 128 or 256")

    mask = np.full(
        (query_step + block_size - 1 + query_step, block_size),
        np.finfo(np.float16).min,
        dtype=np.float16,
    )
    staircase = np.tri(block_size - 1, block_size, dtype=bool)
    mask[query_step : query_step + block_size - 1][staircase] = np.float16(0)
    mask[query_step + block_size - 1 :] = np.float16(0)
    return mask


def _validate_quantization_subset(**optional_tensors: npt.NDArray | None) -> None:
    unsupported = [name for name, value in optional_tensors.items() if value is not None]
    if unsupported:
        raise ValueError(f"the migrated fp16 subset does not support {', '.join(unsupported)}")


def _softmax(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)


def adn_fused_infer_attention_reference(
    query: npt.NDArray[np.float16],
    key_cache: npt.NDArray[np.float16],
    value_cache: npt.NDArray[np.float16],
    *,
    actual_seq_lengths_q: Sequence[int],
    actual_seq_lengths_kv: Sequence[int],
    block_table: npt.NDArray[np.int32],
    num_heads: int,
    num_key_value_heads: int,
    block_size: int,
    scale_value: float,
    input_layout: str,
    attn_mask: npt.NDArray[np.floating] | None = None,
    inner_precise: int = 2,
    dequant_scale1: npt.NDArray | None = None,
    quant_scale1: npt.NDArray | None = None,
    dequant_scale2: npt.NDArray | None = None,
    quant_scale2: npt.NDArray | None = None,
    quant_offset2: npt.NDArray | None = None,
    antiquant_scale: npt.NDArray | None = None,
    antiquant_offset: npt.NDArray | None = None,
    kv_padding_size: npt.NDArray | None = None,
) -> npt.NDArray[np.float16]:
    """Compute grouped-query paged attention using float64 score arithmetic.

    ``key_cache`` and ``value_cache`` use the physical NZ view
    ``[blocks, kv_heads * head_dim / 16, block_size, 16]``. The query-length
    lists contain per-batch lengths for both TND and BSND layouts.
    """

    query_values = np.asarray(query)
    keys = np.asarray(key_cache)
    values = np.asarray(value_cache)
    table = np.asarray(block_table)
    if query_values.dtype != np.dtype(np.float16):
        raise TypeError("query must be float16")
    if keys.dtype != np.dtype(np.float16) or values.dtype != np.dtype(np.float16):
        raise TypeError("key and value caches must be float16")
    if keys.ndim != 4 or values.ndim != 4 or keys.shape != values.shape:
        raise ValueError("key and value caches must have matching rank-4 NZ shapes")
    if table.dtype != np.dtype(np.int32) or table.ndim != 2:
        raise TypeError("block_table must be a rank-2 int32 array")
    if input_layout not in ("TND", "BSND"):
        raise ValueError("input_layout must be TND or BSND")
    if inner_precise != 2:
        raise ValueError("the migrated subset requires inner_precise == 2")
    if num_heads <= 0 or num_key_value_heads <= 0 or num_heads % num_key_value_heads:
        raise ValueError("query heads must be divisible by positive key/value heads")
    if num_heads // num_key_value_heads > 64:
        raise ValueError("query-to-key/value head group must not exceed 64")
    if block_size <= 0 or block_size % 16 or keys.shape[2] != block_size:
        raise ValueError("block_size must match cache dimension and be divisible by 16")
    if keys.shape[3] != 16:
        raise ValueError("physical NZ cache innermost dimension must be 16")
    if not np.isfinite(scale_value):
        raise ValueError("scale_value must be finite")
    _validate_quantization_subset(
        dequant_scale1=dequant_scale1,
        quant_scale1=quant_scale1,
        dequant_scale2=dequant_scale2,
        quant_scale2=quant_scale2,
        quant_offset2=quant_offset2,
        antiquant_scale=antiquant_scale,
        antiquant_offset=antiquant_offset,
        kv_padding_size=kv_padding_size,
    )

    q_lengths = tuple(int(length) for length in actual_seq_lengths_q)
    kv_lengths = tuple(int(length) for length in actual_seq_lengths_kv)
    batch_size = len(q_lengths)
    if not batch_size or len(kv_lengths) != batch_size or table.shape[0] != batch_size:
        raise ValueError("sequence-length and block-table batch dimensions must match")
    if any(length <= 0 for length in (*q_lengths, *kv_lengths)):
        raise ValueError("sequence lengths must be positive")

    expected_rank = 3 if input_layout == "TND" else 4
    if query_values.ndim != expected_rank:
        raise ValueError(f"{input_layout} query rank is invalid")
    if input_layout == "TND":
        if query_values.shape[0] != sum(q_lengths):
            raise ValueError("TND query first dimension must equal the sum of query lengths")
        query_head_axis, head_dim = 1, query_values.shape[2]
    else:
        if query_values.shape[0] != batch_size or any(length > query_values.shape[1] for length in q_lengths):
            raise ValueError("BSND query shape does not cover the requested lengths")
        query_head_axis, head_dim = 2, query_values.shape[3]
    if query_values.shape[query_head_axis] != num_heads:
        raise ValueError("query head dimension does not match num_heads")
    if head_dim <= 0 or head_dim > 256 or head_dim * block_size > 16384:
        raise ValueError("head dimension or head-dimension/block-size product is unsupported")
    if keys.shape[1] * 16 != num_key_value_heads * head_dim:
        raise ValueError("physical NZ cache shape does not match key/value heads")

    mask = None if attn_mask is None else np.asarray(attn_mask)
    if mask is not None:
        if mask.dtype not in (np.dtype(np.float16), np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError("attn_mask must be floating point")
        if mask.ndim not in (2, 3):
            raise ValueError("semantic attention mask must be rank 2 or 3")
        if mask.ndim == 3 and mask.shape[0] != batch_size:
            raise ValueError("attention-mask batch dimension must match")

    logical_keys = keys.transpose(0, 2, 1, 3).reshape(keys.shape[0], block_size, num_key_value_heads, head_dim)
    logical_values = values.transpose(0, 2, 1, 3).reshape(values.shape[0], block_size, num_key_value_heads, head_dim)
    output = np.zeros_like(query_values)
    tnd_offset = 0
    group_size = num_heads // num_key_value_heads

    for batch_index, (q_length, kv_length) in enumerate(zip(q_lengths, kv_lengths, strict=True)):
        required_blocks = (kv_length + block_size - 1) // block_size
        if required_blocks > table.shape[1]:
            raise ValueError("block_table has too few entries for a key/value sequence")
        physical_blocks = table[batch_index, :required_blocks].astype(np.int64)
        if np.any(physical_blocks < 0) or np.any(physical_blocks >= keys.shape[0]):
            raise ValueError("block_table contains an invalid required physical block")
        sequence_keys = np.concatenate([logical_keys[index] for index in physical_blocks], axis=0)[:kv_length]
        sequence_values = np.concatenate([logical_values[index] for index in physical_blocks], axis=0)[:kv_length]
        sequence_keys = np.repeat(sequence_keys, group_size, axis=1)
        sequence_values = np.repeat(sequence_values, group_size, axis=1)

        if input_layout == "TND":
            batch_query = query_values[tnd_offset : tnd_offset + q_length]
        else:
            batch_query = query_values[batch_index, :q_length]
        scores = np.einsum(
            "qhd,khd->hqk",
            batch_query.astype(np.float64),
            sequence_keys.astype(np.float64),
        )
        scores *= float(scale_value)
        if mask is not None:
            batch_mask = mask if mask.ndim == 2 else mask[batch_index]
            if batch_mask.shape[0] < q_length or batch_mask.shape[1] < kv_length:
                raise ValueError("attention mask is smaller than a requested sequence")
            scores += batch_mask[:q_length, :kv_length].astype(np.float64)[None, :, :]
        probabilities = _softmax(scores)
        batch_output = np.einsum(
            "hqk,khd->qhd",
            probabilities,
            sequence_values.astype(np.float64),
        ).astype(np.float16)
        if input_layout == "TND":
            output[tnd_offset : tnd_offset + q_length] = batch_output
            tnd_offset += q_length
        else:
            output[batch_index, :q_length] = batch_output
    return output

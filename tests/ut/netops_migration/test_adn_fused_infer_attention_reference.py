# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tests.netops_migration.adn_fused_infer_attention_reference import (
    adn_fused_infer_attention_reference,
    generate_adn_fia_compressed_mask_reference,
)


def _to_nz(logical_cache, kv_heads, head_dim):
    blocks, block_size, _ = logical_cache.shape
    return logical_cache.reshape(blocks, block_size, kv_heads * head_dim // 16, 16).transpose(0, 2, 1, 3)


def _case(layout, head_dim=16, num_heads=4, kv_heads=2, block_size=16):
    q_lengths = (2, 1)
    kv_lengths = (5, 18)
    block_table = np.array([[2, 0], [1, 0]], dtype=np.int32)
    logical_key = np.linspace(
        -1.5,
        1.5,
        num=3 * block_size * kv_heads * head_dim,
        dtype=np.float64,
    ).reshape(3, block_size, kv_heads * head_dim)
    logical_value = np.linspace(
        2.0,
        -2.0,
        num=3 * block_size * kv_heads * head_dim,
        dtype=np.float64,
    ).reshape(3, block_size, kv_heads * head_dim)
    key_cache = _to_nz(logical_key.astype(np.float16), kv_heads, head_dim)
    value_cache = _to_nz(logical_value.astype(np.float16), kv_heads, head_dim)
    if layout == "TND":
        query = np.linspace(
            -0.75,
            0.5,
            num=sum(q_lengths) * num_heads * head_dim,
            dtype=np.float64,
        ).reshape(sum(q_lengths), num_heads, head_dim)
    else:
        query = np.zeros((2, max(q_lengths) + 1, num_heads, head_dim), dtype=np.float64)
        query[0, :2] = np.linspace(-0.75, 0.5, num=2 * num_heads * head_dim).reshape(2, num_heads, head_dim)
        query[1, :1] = np.linspace(0.25, 0.75, num=num_heads * head_dim).reshape(1, num_heads, head_dim)
    return {
        "query": query.astype(np.float16),
        "key_cache": key_cache,
        "value_cache": value_cache,
        "actual_seq_lengths_q": q_lengths,
        "actual_seq_lengths_kv": kv_lengths,
        "block_table": block_table,
        "num_heads": num_heads,
        "num_key_value_heads": kv_heads,
        "block_size": block_size,
        "scale_value": head_dim**-0.5,
        "input_layout": layout,
    }


@pytest.mark.parametrize("layout", ("TND", "BSND"))
def test_supported_layouts_preserve_query_shape_and_padding(layout):
    arguments = _case(layout)

    output = adn_fused_infer_attention_reference(**arguments)

    assert output.shape == arguments["query"].shape
    assert output.dtype == np.dtype(np.float16)
    assert np.all(np.isfinite(output))
    if layout == "BSND":
        np.testing.assert_array_equal(output[:, 2:], np.zeros_like(output[:, 2:]))


def test_zero_query_produces_exact_value_average_for_permuted_blocks():
    arguments = _case("TND")
    arguments["query"] = np.zeros_like(arguments["query"])

    output = adn_fused_infer_attention_reference(**arguments)

    logical_values = arguments["value_cache"].transpose(0, 2, 1, 3).reshape(3, 16, 2, 16)
    first_sequence = logical_values[2, :5]
    expected_kv = first_sequence.astype(np.float64).mean(axis=0)
    expected_heads = np.repeat(expected_kv, 2, axis=0).astype(np.float16)
    np.testing.assert_array_equal(output[0], expected_heads)
    np.testing.assert_array_equal(output[1], expected_heads)


def test_additive_mask_excludes_masked_values():
    arguments = _case("TND", num_heads=2, kv_heads=1)
    arguments["query"] = np.zeros_like(arguments["query"])
    mask = np.full((2, 2, 18), -10000.0, dtype=np.float32)
    mask[:, :, 0] = 0.0
    arguments["attn_mask"] = mask

    output = adn_fused_infer_attention_reference(**arguments)

    logical_values = arguments["value_cache"].transpose(0, 2, 1, 3).reshape(3, 16, 1, 16)
    np.testing.assert_array_equal(output[0], np.repeat(logical_values[2, 0], 2, axis=0))
    np.testing.assert_array_equal(output[2], np.repeat(logical_values[1, 0], 2, axis=0))


@pytest.mark.parametrize(
    ("head_dim", "expected_shape", "query_step"),
    ((128, (191, 128), 32), (256, (95, 64), 16)),
)
def test_source_defined_compressed_mask(head_dim, expected_shape, query_step):
    mask = generate_adn_fia_compressed_mask_reference(head_dim)

    assert mask.shape == expected_shape
    assert mask.dtype == np.dtype(np.float16)
    np.testing.assert_array_equal(mask[:query_step], np.full_like(mask[:query_step], np.finfo(np.float16).min))
    np.testing.assert_array_equal(mask[-query_step:], np.zeros_like(mask[-query_step:]))
    middle = mask[query_step:-query_step]
    np.testing.assert_array_equal(middle == 0, np.tri(middle.shape[0], middle.shape[1], dtype=bool))


def test_compressed_mask_rejects_unsupported_head_dimension():
    with pytest.raises(ValueError, match="128 or 256"):
        generate_adn_fia_compressed_mask_reference(64)


@pytest.mark.parametrize(
    ("head_dim", "block_size"),
    ((16, 16), (64, 32), (256, 64)),
)
def test_head_dimension_and_block_size_boundaries(head_dim, block_size):
    arguments = _case(
        "TND",
        head_dim=head_dim,
        num_heads=2,
        kv_heads=1,
        block_size=block_size,
    )

    output = adn_fused_infer_attention_reference(**arguments)

    assert output.shape == arguments["query"].shape
    assert np.all(np.isfinite(output))


@pytest.mark.parametrize(
    "optional_name",
    (
        "dequant_scale1",
        "quant_scale1",
        "dequant_scale2",
        "quant_scale2",
        "quant_offset2",
        "antiquant_scale",
        "antiquant_offset",
        "kv_padding_size",
    ),
)
def test_quantization_and_padding_tensors_are_rejected_by_fp16_subset(optional_name):
    arguments = _case("TND")
    arguments[optional_name] = np.ones(1, dtype=np.float16)

    with pytest.raises(ValueError, match=optional_name):
        adn_fused_infer_attention_reference(**arguments)


@pytest.mark.parametrize(
    ("mutator", "message"),
    (
        (lambda args: args.update(input_layout="BSH"), "input_layout"),
        (lambda args: args.update(inner_precise=1), "inner_precise"),
        (lambda args: args.update(actual_seq_lengths_q=(1, 1)), "sum of query lengths"),
        (lambda args: args.update(actual_seq_lengths_kv=(33, 18)), "too few entries"),
        (lambda args: args["block_table"].__setitem__((0, 0), -1), "invalid required"),
        (lambda args: args.update(num_heads=3), "divisible"),
        (lambda args: args.update(block_size=8), "block_size"),
    ),
)
def test_invalid_contracts_are_rejected(mutator, message):
    arguments = _case("TND")
    mutator(arguments)

    with pytest.raises((TypeError, ValueError), match=message):
        adn_fused_infer_attention_reference(**arguments)

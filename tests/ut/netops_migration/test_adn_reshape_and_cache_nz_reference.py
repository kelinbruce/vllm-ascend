# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from tests.netops_migration.adn_reshape_and_cache_nz_reference import (
    adn_reshape_and_cache_nz_inplace_reference,
    adn_reshape_and_cache_nz_reference,
)


def _inputs(
    slots,
    *,
    num_heads=2,
    key_head_size=32,
    value_head_size=16,
    num_blocks=2,
    block_size=4,
    canary=-7.0,
):
    num_tokens = len(slots)
    key = np.arange(num_tokens * num_heads * key_head_size, dtype=np.float32).reshape(
        num_tokens, num_heads, key_head_size
    )
    value = (1000 + np.arange(num_tokens * num_heads * value_head_size, dtype=np.float32)).reshape(
        num_tokens, num_heads, value_head_size
    )
    key_cache = np.full((num_blocks, num_heads * key_head_size // 16, block_size, 16), canary, dtype=np.float16)
    value_cache = np.full((num_blocks, num_heads * value_head_size // 16, block_size, 16), canary, dtype=np.float16)
    return key.astype(np.float16), value.astype(np.float16), key_cache, value_cache, np.asarray(slots, dtype=np.int32)


def test_block_boundaries_and_physical_nz_layout_are_exact():
    key, value, key_cache, value_cache, slots = _inputs([0, 3, 4, 7])

    key_out, value_out = adn_reshape_and_cache_nz_reference(key, value, key_cache, value_cache, slots)

    for token_index, slot in enumerate(slots):
        block_index, block_offset = divmod(int(slot), 4)
        np.testing.assert_array_equal(key_out[block_index, :, block_offset, :], key[token_index].reshape(-1, 16))
        np.testing.assert_array_equal(value_out[block_index, :, block_offset, :], value[token_index].reshape(-1, 16))


def test_negative_and_out_of_range_slots_preserve_canaries():
    key, value, key_cache, value_cache, slots = _inputs([-1, 8, 2])

    key_out, value_out = adn_reshape_and_cache_nz_reference(key, value, key_cache, value_cache, slots)

    key_expected = key_cache.copy()
    value_expected = value_cache.copy()
    key_expected[0, :, 2, :] = key[2].reshape(-1, 16)
    value_expected[0, :, 2, :] = value[2].reshape(-1, 16)
    np.testing.assert_array_equal(key_out, key_expected)
    np.testing.assert_array_equal(value_out, value_expected)


def test_repeated_slot_uses_last_token_in_reference_order():
    key, value, key_cache, value_cache, slots = _inputs([5, 5, 5])

    key_out, value_out = adn_reshape_and_cache_nz_reference(key, value, key_cache, value_cache, slots)

    np.testing.assert_array_equal(key_out[1, :, 1, :], key[-1].reshape(-1, 16))
    np.testing.assert_array_equal(value_out[1, :, 1, :], value[-1].reshape(-1, 16))


def test_functional_form_returns_independent_outputs_and_preserves_inputs():
    key, value, key_cache, value_cache, slots = _inputs([1, 6])
    key_before = key_cache.copy()
    value_before = value_cache.copy()

    key_out, value_out = adn_reshape_and_cache_nz_reference(key, value, key_cache, value_cache, slots)

    assert not np.shares_memory(key_out, key_cache)
    assert not np.shares_memory(value_out, value_cache)
    np.testing.assert_array_equal(key_cache, key_before)
    np.testing.assert_array_equal(value_cache, value_before)


def test_inplace_form_preserves_original_aliases_and_returns_none():
    key, value, key_cache, value_cache, slots = _inputs([1, 6])
    key_identity = id(key_cache)
    value_identity = id(value_cache)

    result = adn_reshape_and_cache_nz_inplace_reference(key, value, key_cache, value_cache, slots)

    assert result is None
    assert id(key_cache) == key_identity
    assert id(value_cache) == value_identity
    np.testing.assert_array_equal(key_cache[0, :, 1, :], key[0].reshape(-1, 16))
    np.testing.assert_array_equal(value_cache[1, :, 2, :], value[1].reshape(-1, 16))


@pytest.mark.parametrize(
    ("mutator", "error", "message"),
    (
        (lambda args: args.__setitem__(0, args[0].astype(np.float32)), TypeError, "float16"),
        (lambda args: args.__setitem__(0, args[0][..., :15]), ValueError, "multiples of 16"),
        (lambda args: args.__setitem__(1, args[1][:, :1]), ValueError, "head counts"),
        (lambda args: args.__setitem__(2, args[2][..., :8]), ValueError, "innermost"),
        (lambda args: args.__setitem__(3, args[3][:, :-1]), ValueError, "capacity"),
        (lambda args: args.__setitem__(4, args[4].astype(np.int64)), TypeError, "int32"),
        (lambda args: args.__setitem__(4, args[4][:-1]), ValueError, "token dimensions"),
    ),
)
def test_invalid_contracts_are_rejected(mutator, error, message):
    arguments = list(_inputs([0, 1]))
    mutator(arguments)

    with pytest.raises(error, match=message):
        adn_reshape_and_cache_nz_reference(*arguments)

# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent CPU reference for the NZ reshape-and-cache contract."""

import numpy as np
import numpy.typing as npt


def _validate_contract(
    key: npt.NDArray[np.float16],
    value: npt.NDArray[np.float16],
    key_cache: npt.NDArray[np.float16],
    value_cache: npt.NDArray[np.float16],
    slot_mapping: npt.NDArray[np.int32],
) -> tuple[int, int]:
    if key.dtype != np.dtype(np.float16) or value.dtype != np.dtype(np.float16):
        raise TypeError("key and value must be float16")
    if key.ndim != 3 or value.ndim != 3:
        raise ValueError("key and value must be rank 3")
    if key_cache.dtype != np.dtype(np.float16) or value_cache.dtype != np.dtype(np.float16):
        raise TypeError("key_cache and value_cache must be float16")
    if key_cache.ndim != 4 or value_cache.ndim != 4:
        raise ValueError("key_cache and value_cache must be rank 4")
    if slot_mapping.dtype != np.dtype(np.int32) or slot_mapping.ndim != 1:
        raise TypeError("slot_mapping must be a rank-1 int32 array")

    num_tokens = key.shape[0]
    if num_tokens == 0:
        raise ValueError("at least one token is required")
    if value.shape[0] != num_tokens or slot_mapping.shape != (num_tokens,):
        raise ValueError("token dimensions must match")
    if key.shape[1] != value.shape[1]:
        raise ValueError("key and value head counts must match")
    if key.shape[1] == 0 or key.shape[2] == 0 or value.shape[2] == 0:
        raise ValueError("head dimensions must be positive")
    if key.shape[2] % 16 or value.shape[2] % 16:
        raise ValueError("head sizes must be multiples of 16")

    if key_cache.shape[0] == 0 or key_cache.shape[2] == 0:
        raise ValueError("cache block dimensions must be positive")
    if key_cache.shape[0] != value_cache.shape[0] or key_cache.shape[2] != value_cache.shape[2]:
        raise ValueError("cache block counts and block sizes must match")
    if key_cache.shape[3] != 16 or value_cache.shape[3] != 16:
        raise ValueError("cache innermost dimensions must be 16")
    if key_cache.shape[1] * 16 != key.shape[1] * key.shape[2]:
        raise ValueError("key cache capacity does not match key heads")
    if value_cache.shape[1] * 16 != value.shape[1] * value.shape[2]:
        raise ValueError("value cache capacity does not match value heads")
    return key_cache.shape[0], key_cache.shape[2]


def _update_cache(
    key: npt.NDArray[np.float16],
    value: npt.NDArray[np.float16],
    key_cache: npt.NDArray[np.float16],
    value_cache: npt.NDArray[np.float16],
    slot_mapping: npt.NDArray[np.int32],
) -> None:
    num_blocks, block_size = _validate_contract(key, value, key_cache, value_cache, slot_mapping)
    total_slots = num_blocks * block_size
    for token_index, slot in enumerate(slot_mapping.astype(np.int64)):
        if slot < 0 or slot >= total_slots:
            continue
        block_index, block_offset = divmod(int(slot), block_size)
        key_chunks = key[token_index].reshape(-1, 16)
        value_chunks = value[token_index].reshape(-1, 16)
        key_cache[block_index, :, block_offset, :] = key_chunks
        value_cache[block_index, :, block_offset, :] = value_chunks


def adn_reshape_and_cache_nz_reference(
    key: npt.NDArray[np.float16],
    value: npt.NDArray[np.float16],
    key_cache: npt.NDArray[np.float16],
    value_cache: npt.NDArray[np.float16],
    slot_mapping: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.float16], npt.NDArray[np.float16]]:
    """Return independent cache copies with slot updates applied."""

    key_values = np.asarray(key)
    value_values = np.asarray(value)
    key_cache_out = np.array(key_cache, copy=True)
    value_cache_out = np.array(value_cache, copy=True)
    slots = np.asarray(slot_mapping)
    _update_cache(key_values, value_values, key_cache_out, value_cache_out, slots)
    return key_cache_out, value_cache_out


def adn_reshape_and_cache_nz_inplace_reference(
    key: npt.NDArray[np.float16],
    value: npt.NDArray[np.float16],
    key_cache: npt.NDArray[np.float16],
    value_cache: npt.NDArray[np.float16],
    slot_mapping: npt.NDArray[np.int32],
) -> None:
    """Mutate the two original cache aliases and return no value."""

    _update_cache(
        np.asarray(key),
        np.asarray(value),
        np.asarray(key_cache),
        np.asarray(value_cache),
        np.asarray(slot_mapping),
    )

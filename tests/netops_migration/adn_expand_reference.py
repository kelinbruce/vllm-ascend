# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

"""Independent CPU reference for the migrated ``adn_expand`` operator."""

import numpy as np
import numpy.typing as npt

_SUPPORTED_INPUT_DTYPES = frozenset((np.dtype(np.int32), np.dtype(np.float32)))
_INT32_BOUNDS = np.iinfo(np.int32)


def adn_expand_reference(
    input_values: npt.NDArray[np.int32] | npt.NDArray[np.float32],
    cu_num_tokens: npt.NDArray[np.int32],
    replace_from: int,
    replace_to: int,
) -> npt.NDArray[np.int32] | npt.NDArray[np.float32]:
    """Return the logical expand result after validating the public contract.

    ``cu_num_tokens`` contains inclusive cumulative segment ends. Repeated
    cumulative values therefore represent zero-length requests. The reference
    deliberately uses NumPy value selection and repetition rather than the
    Device Kernel's scalar segment-write structure.
    """

    values = np.asarray(input_values)
    cumulative_counts = np.asarray(cu_num_tokens)

    if values.ndim != 1:
        raise ValueError("input_values must be rank 1")
    if cumulative_counts.ndim != 1:
        raise ValueError("cu_num_tokens must be rank 1")
    if values.dtype not in _SUPPORTED_INPUT_DTYPES:
        raise TypeError("input_values dtype must be int32 or float32")
    if cumulative_counts.dtype != np.dtype(np.int32):
        raise TypeError("cu_num_tokens dtype must be int32")
    if values.shape != cumulative_counts.shape:
        raise ValueError("input_values and cu_num_tokens must have the same length")
    if values.size == 0:
        raise ValueError("input_values and cu_num_tokens must not be empty")
    if not (_INT32_BOUNDS.min <= replace_from <= _INT32_BOUNDS.max) or not (
        _INT32_BOUNDS.min <= replace_to <= _INT32_BOUNDS.max
    ):
        raise ValueError("replace_from and replace_to must fit in int32")

    counts_for_math = cumulative_counts.astype(np.int64, copy=False)
    if np.any(counts_for_math < 0):
        raise ValueError("cu_num_tokens must be nonnegative")
    if np.any(counts_for_math[1:] < counts_for_math[:-1]):
        raise ValueError("cu_num_tokens must be nondecreasing")

    segment_lengths = np.diff(np.concatenate((np.zeros(1, dtype=np.int64), counts_for_math)))
    replace_from_value = np.asarray(replace_from, dtype=values.dtype)
    replace_to_value = np.asarray(replace_to, dtype=values.dtype)
    selected_values = np.where(values == replace_from_value, replace_to_value, values)
    return np.repeat(selected_values, segment_lengths).astype(values.dtype, copy=False)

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

import numpy as np
import pytest

from tests.netops_migration.adn_expand_reference import adn_expand_reference


@pytest.mark.parametrize(
    ("input_dtype", "input_values", "cumulative_counts", "replace_from", "replace_to", "expected"),
    (
        (
            np.int32,
            (5, 8, -2),
            (2, 3, 6),
            5,
            99,
            (99, 99, 8, -2, -2, -2),
        ),
        (
            np.float32,
            (4.0, 5.0, 2.5, 5.5),
            (0, 2, 2, 5),
            5,
            -7,
            (-7.0, -7.0, 5.5, 5.5, 5.5),
        ),
        (
            np.int32,
            (5, 8),
            (0, 0),
            5,
            17,
            (),
        ),
        (
            np.int32,
            (1, 2, 3, 4),
            (1, 1, 3, 8),
            4,
            -4,
            (1, 3, 3, -4, -4, -4, -4, -4),
        ),
        (
            np.float32,
            (-1.25, 5.5, 3.0),
            (1, 4, 9),
            5,
            77,
            (-1.25, 5.5, 5.5, 5.5, 3.0, 3.0, 3.0, 3.0, 3.0),
        ),
    ),
    ids=(
        "int32-hit-and-miss",
        "float32-leading-and-middle-empty",
        "all-requests-empty",
        "alignment-boundary-and-empty-request",
        "float32-replacement-miss",
    ),
)
def test_adn_expand_reference(
    input_dtype,
    input_values,
    cumulative_counts,
    replace_from,
    replace_to,
    expected,
):
    values = np.asarray(input_values, dtype=input_dtype)
    counts = np.asarray(cumulative_counts, dtype=np.int32)
    values_before = values.copy()
    counts_before = counts.copy()

    actual = adn_expand_reference(values, counts, replace_from, replace_to)

    np.testing.assert_array_equal(actual, np.asarray(expected, dtype=input_dtype))
    np.testing.assert_array_equal(values, values_before)
    np.testing.assert_array_equal(counts, counts_before)
    assert actual.dtype == np.dtype(input_dtype)
    assert actual.flags.c_contiguous


@pytest.mark.parametrize(
    ("input_values", "cumulative_counts", "error_type", "message"),
    (
        (
            np.zeros((1, 2), dtype=np.int32),
            np.array([1, 2], dtype=np.int32),
            ValueError,
            "input_values must be rank 1",
        ),
        (
            np.array([1, 2], dtype=np.int32),
            np.zeros((1, 2), dtype=np.int32),
            ValueError,
            "cu_num_tokens must be rank 1",
        ),
        (
            np.array([1, 2], dtype=np.int64),
            np.array([1, 2], dtype=np.int32),
            TypeError,
            "input_values dtype must be int32 or float32",
        ),
        (
            np.array([1, 2], dtype=np.int32),
            np.array([1, 2], dtype=np.int64),
            TypeError,
            "cu_num_tokens dtype must be int32",
        ),
        (
            np.array([1, 2], dtype=np.int32),
            np.array([1], dtype=np.int32),
            ValueError,
            "input_values and cu_num_tokens must have the same length",
        ),
        (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            ValueError,
            "input_values and cu_num_tokens must not be empty",
        ),
        (
            np.array([1, 2], dtype=np.int32),
            np.array([-1, 2], dtype=np.int32),
            ValueError,
            "cu_num_tokens must be nonnegative",
        ),
        (
            np.array([1, 2, 3], dtype=np.int32),
            np.array([1, 3, 2], dtype=np.int32),
            ValueError,
            "cu_num_tokens must be nondecreasing",
        ),
    ),
    ids=(
        "input-rank",
        "counts-rank",
        "input-dtype",
        "counts-dtype",
        "batch-length",
        "empty-batch",
        "negative-count",
        "decreasing-count",
    ),
)
def test_adn_expand_reference_rejects_invalid_contract(
    input_values,
    cumulative_counts,
    error_type,
    message,
):
    with pytest.raises(error_type, match=message):
        adn_expand_reference(input_values, cumulative_counts, replace_from=5, replace_to=17)


@pytest.mark.parametrize(
    ("replace_from", "replace_to"),
    (
        (int(np.iinfo(np.int32).min) - 1, 0),
        (0, int(np.iinfo(np.int32).max) + 1),
    ),
    ids=("replace-from-underflow", "replace-to-overflow"),
)
def test_adn_expand_reference_rejects_out_of_range_attributes(replace_from, replace_to):
    with pytest.raises(ValueError, match="replace_from and replace_to must fit in int32"):
        adn_expand_reference(
            np.array([5], dtype=np.int32),
            np.array([1], dtype=np.int32),
            replace_from,
            replace_to,
        )

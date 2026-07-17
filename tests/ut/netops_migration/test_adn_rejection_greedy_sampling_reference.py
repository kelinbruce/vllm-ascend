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

from tests.netops_migration.adn_rejection_greedy_sampling_reference import (
    PLACEHOLDER_TOKEN_ID,
    adn_rejection_greedy_sampling_reference,
)


@pytest.mark.parametrize(
    (
        "cu_num_draft_tokens",
        "draft_token_ids",
        "target_argmax",
        "bonus_token_ids",
        "is_greedy",
        "max_spec_len",
        "expected",
    ),
    (
        (
            (3, 4),
            (10, 11, 12, 20),
            (10, 11, 12, 20),
            ((100,), (200,)),
            None,
            4,
            ((10, 11, 12, 100, -1), (20, 200, -1, -1, -1)),
        ),
        (
            (3,),
            (1, 2, 3),
            (91, 2, 3),
            (700,),
            (True,),
            3,
            ((91, -1, -1, -1),),
        ),
        (
            (4,),
            (1, 2, 3, 4),
            (1, 92, 3, 4),
            (700,),
            (True,),
            4,
            ((1, 92, -1, -1, -1),),
        ),
        (
            (3,),
            (1, 2, 3),
            (1, 2, 93),
            (700,),
            (True,),
            3,
            ((1, 2, 93, -1),),
        ),
        (
            (0, 2, 5, 6),
            (10, 11, 20, 21, 22, 30),
            (10, 11, 20, 91, 22, 30),
            (100, 200, 300, 400),
            (True, False, True, True),
            4,
            (
                (100, -1, -1, -1, -1),
                (-1, -1, -1, -1, -1),
                (20, 91, -1, -1, -1),
                (30, 400, -1, -1, -1),
            ),
        ),
    ),
    ids=(
        "all-accept-and-bonus-with-implicit-greedy",
        "first-token-rejection",
        "middle-token-rejection",
        "last-token-rejection-without-bonus",
        "mixed-greedy-variable-length-zero-draft-and-placeholder-fill",
    ),
)
def test_adn_rejection_greedy_sampling_exact_cases(
    cu_num_draft_tokens,
    draft_token_ids,
    target_argmax,
    bonus_token_ids,
    is_greedy,
    max_spec_len,
    expected,
):
    cumulative = np.asarray(cu_num_draft_tokens, dtype=np.int32)
    drafts = np.asarray(draft_token_ids, dtype=np.int32)
    targets = np.asarray(target_argmax, dtype=np.int64)
    bonuses = np.asarray(bonus_token_ids, dtype=np.int32)
    greedy = None if is_greedy is None else np.asarray(is_greedy, dtype=np.bool_)
    inputs_before = tuple(array.copy() for array in (cumulative, drafts, targets, bonuses))

    actual = adn_rejection_greedy_sampling_reference(
        cumulative,
        drafts,
        targets,
        bonuses,
        greedy,
        max_spec_len,
    )

    np.testing.assert_array_equal(actual, np.asarray(expected, dtype=np.int32))
    for actual_input, input_before in zip((cumulative, drafts, targets, bonuses), inputs_before):
        np.testing.assert_array_equal(actual_input, input_before)
    assert actual.dtype == np.dtype(np.int32)
    assert actual.flags.c_contiguous


@pytest.mark.parametrize("max_spec_len", (7, 8), ids=("already-eight-aligned", "requires-private-padding"))
def test_logical_width_out_alias_and_canaries(max_spec_len):
    """The CPU-visible contract never exposes the native aligned temporary."""

    logical_width = max_spec_len + 1
    batch_size = 2
    draft_counts = (max_spec_len, 1)
    cumulative = np.cumsum(np.asarray(draft_counts, dtype=np.int32), dtype=np.int32)
    drafts = np.arange(10, 10 + sum(draft_counts), dtype=np.int32)
    targets = drafts.astype(np.int64)
    bonuses = np.asarray((1001, 1002), dtype=np.int32)

    canary_elements = 11
    canary_value = np.int32(-2_000_000_000)
    guarded = np.full(batch_size * logical_width + 2 * canary_elements, canary_value, dtype=np.int32)
    output = guarded[canary_elements:-canary_elements].reshape(batch_size, logical_width)
    output.fill(123456)

    returned = adn_rejection_greedy_sampling_reference(
        cumulative,
        drafts,
        targets,
        bonuses,
        None,
        max_spec_len,
        output,
    )

    assert returned is output
    assert returned.shape == (batch_size, logical_width)
    np.testing.assert_array_equal(guarded[:canary_elements], canary_value)
    np.testing.assert_array_equal(guarded[-canary_elements:], canary_value)
    np.testing.assert_array_equal(output[0, :-1], drafts[:max_spec_len])
    assert output[0, -1] == bonuses[0]
    assert output[1, 0] == drafts[-1]
    assert output[1, 1] == bonuses[1]
    np.testing.assert_array_equal(output[1, 2:], PLACEHOLDER_TOKEN_ID)


@pytest.mark.parametrize(
    ("counts", "drafts", "targets", "max_spec_len", "message"),
    (
        ((2, 1), (1, 2), (1, 2), 2, "nondecreasing"),
        ((1,), (1, 2), (1, 2), 2, "final cumulative count"),
        ((3,), (1, 2, 3), (1, 2, 3), 2, "must not exceed max_spec_len"),
    ),
    ids=("decreasing-counts", "final-count-mismatch", "request-too-long"),
)
def test_invalid_cumulative_contract_does_not_mutate_output(counts, drafts, targets, max_spec_len, message):
    output = np.full((len(counts), max_spec_len + 1), 7654321, dtype=np.int32)
    output_before = output.copy()

    with pytest.raises(ValueError, match=message):
        adn_rejection_greedy_sampling_reference(
            np.asarray(counts, dtype=np.int32),
            np.asarray(drafts, dtype=np.int32),
            np.asarray(targets, dtype=np.int64),
            np.arange(100, 100 + len(counts), dtype=np.int32),
            None,
            max_spec_len,
            output,
        )

    np.testing.assert_array_equal(output, output_before)


def test_non_greedy_rows_are_reset_to_placeholders_not_preserved():
    output = np.full((2, 3), 777, dtype=np.int32)

    adn_rejection_greedy_sampling_reference(
        np.asarray((1, 2), dtype=np.int32),
        np.asarray((10, 20), dtype=np.int32),
        np.asarray((10, 20), dtype=np.int64),
        np.asarray((100, 200), dtype=np.int32),
        np.asarray((False, True), dtype=np.bool_),
        2,
        output,
    )

    np.testing.assert_array_equal(output[0], PLACEHOLDER_TOKEN_ID)
    np.testing.assert_array_equal(output[1], np.asarray((20, 200, -1), dtype=np.int32))

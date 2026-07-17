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

from tests.netops_migration.adn_sample_recovered_token_reference import (
    RECOVERED_TOKEN_OUTPUT_STRIDE,
    adn_sample_recovered_token_reference,
    write_recovered_tokens_to_physical_output_reference,
)


def test_normal_probability_mass_variable_lengths_and_vocab_boundaries():
    vocab_size = 8
    cumulative_counts = np.array([2, 2, 5], dtype=np.int32)
    draft_ids = np.array([3, 4, 2, 1, 6], dtype=np.int32)
    draft_probs = np.zeros((5, vocab_size), dtype=np.float32)
    target_probs = np.zeros((5, vocab_size), dtype=np.float32)
    q = np.ones((3, vocab_size), dtype=np.float32)

    # Request 0 uses q row 0. The second request is deliberately empty; the
    # remaining tokens must map to q row 2 rather than the unused q row 1.
    target_probs[0, [0, 1]] = [0.7, 0.6]
    draft_probs[0, [0, 1]] = [0.6, 0.1]
    q[0, 1] = 0.25
    target_probs[1, [2, 7]] = [0.9, 0.6]
    q[0, 7] = 0.1
    q[1] = 0.0001
    target_probs[2, [0, 3]] = [0.3, 0.9]
    q[2, 0] = 0.1
    target_probs[3, [4, 5]] = [0.8, 0.7]
    target_probs[4, [6, 7]] = [0.2, 0.2]

    inputs_before = tuple(value.copy() for value in (cumulative_counts, draft_ids, draft_probs, target_probs, q))
    actual = adn_sample_recovered_token_reference(
        cumulative_counts,
        draft_ids,
        draft_probs,
        target_probs,
        q,
        vocab_size,
        max_spec_len=3,
    )

    np.testing.assert_array_equal(actual, np.array([1, 7, 0, 4, 6], dtype=np.int32))
    for value, before in zip((cumulative_counts, draft_ids, draft_probs, target_probs, q), inputs_before):
        np.testing.assert_array_equal(value, before)
    assert actual.dtype == np.dtype(np.int32)
    assert actual.flags.c_contiguous


def test_ngram_mode_masks_draft_tokens_and_preserves_placeholder_distribution():
    vocab_size = 5
    cumulative_counts = np.array([0, 2, 3], dtype=np.int32)
    draft_ids = np.array([4, -1, 0], dtype=np.int32)
    target_probs = np.array(
        [
            [0.6, 0.1, 0.1, 0.1, 0.9],
            [0.1, 0.2, 0.3, 0.4, 0.8],
            [0.9, 0.7, 0.1, 0.1, 0.1],
        ],
        dtype=np.float32,
    )
    q = np.ones((3, vocab_size), dtype=np.float32)
    target_before = target_probs.copy()

    actual = adn_sample_recovered_token_reference(
        cumulative_counts,
        draft_ids,
        None,
        target_probs,
        q,
        vocab_size,
        max_spec_len=2,
    )

    np.testing.assert_array_equal(actual, np.array([0, 4, 1], dtype=np.int32))
    np.testing.assert_array_equal(target_probs, target_before)


@pytest.mark.parametrize("with_draft_probs", (True, False), ids=("residual", "ngram"))
def test_zero_probability_mass_uses_first_vocab_id(with_draft_probs):
    vocab_size = 4
    cumulative_counts = np.array([1, 3], dtype=np.int32)
    draft_ids = np.array([2, 1, 3], dtype=np.int32)
    target_probs = np.zeros((3, vocab_size), dtype=np.float32)
    q = np.array([[0.4, 0.3, 0.2, 0.1], [1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    if with_draft_probs:
        draft_probs = np.full((3, vocab_size), 0.5, dtype=np.float32)
    else:
        draft_probs = None

    actual = adn_sample_recovered_token_reference(
        cumulative_counts,
        draft_ids,
        draft_probs,
        target_probs,
        q,
        vocab_size,
        max_spec_len=2,
    )

    np.testing.assert_array_equal(actual, np.zeros(3, dtype=np.int32))


def test_empty_flattened_token_set_for_all_no_draft_requests():
    actual = adn_sample_recovered_token_reference(
        np.array([0, 0, 0], dtype=np.int32),
        np.empty((0,), dtype=np.int32),
        np.empty((0, 3), dtype=np.float32),
        np.empty((0, 3), dtype=np.float32),
        np.ones((3, 3), dtype=np.float32),
        vocab_size=3,
        max_spec_len=4,
    )

    assert actual.shape == (0,)
    assert actual.dtype == np.dtype(np.int32)


def test_physical_output_padding_preserves_canaries():
    recovered_ids = np.array([0, 64, 63], dtype=np.int32)
    canary = np.int32(-1515870811)
    physical_output = np.full(
        (recovered_ids.size, RECOVERED_TOKEN_OUTPUT_STRIDE),
        canary,
        dtype=np.int32,
    )
    physical_before = physical_output.copy()

    actual = write_recovered_tokens_to_physical_output_reference(recovered_ids, physical_output)

    np.testing.assert_array_equal(actual[:, 0], recovered_ids)
    np.testing.assert_array_equal(actual[:, 1:], physical_before[:, 1:])
    np.testing.assert_array_equal(physical_output, physical_before)
    assert actual.flags.c_contiguous


@pytest.mark.parametrize(
    ("cumulative_counts", "draft_ids", "target_probs", "q", "vocab_size", "max_spec_len", "message"),
    (
        (
            np.array([1, 0], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.empty((0, 2), dtype=np.float32),
            np.ones((2, 2), dtype=np.float32),
            2,
            1,
            "nonnegative and nondecreasing",
        ),
        (
            np.array([1], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            np.zeros((2, 2), dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
            2,
            2,
            "final cumulative count",
        ),
        (
            np.array([2], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            np.zeros((2, 2), dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
            2,
            1,
            "no greater than max_spec_len",
        ),
        (
            np.array([1], dtype=np.int32),
            np.array([2], dtype=np.int32),
            np.zeros((1, 2), dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
            2,
            1,
            "within the vocabulary",
        ),
        (
            np.array([1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.zeros((1, 2), dtype=np.float32),
            np.array([[1.0, 0.0]], dtype=np.float32),
            2,
            1,
            "finite positive values",
        ),
    ),
    ids=("decreasing-counts", "final-count", "request-too-long", "vocab-id", "degenerate-q"),
)
def test_reference_rejects_undefined_contracts(
    cumulative_counts,
    draft_ids,
    target_probs,
    q,
    vocab_size,
    max_spec_len,
    message,
):
    with pytest.raises(ValueError, match=message):
        adn_sample_recovered_token_reference(
            cumulative_counts,
            draft_ids,
            np.zeros_like(target_probs),
            target_probs,
            q,
            vocab_size,
            max_spec_len,
        )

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

"""Literal, deterministic fixtures for random rejection sampling.

Every probability and token used by the reference is materialized in the
returned fixture. The catalog uses no RNG and stores hard-coded expected
physical outputs, so the implementation under test never generates its own
oracle.
"""

from pathlib import Path

import numpy as np

from tests.netops_migration.fixture import NetOpsFixture, write_fixture

OPERATOR_NAME = "adn_rejection_random_sampling"


def build_adn_rejection_random_sampling_cases() -> tuple[NetOpsFixture, ...]:
    """Build fresh copies of all deterministic CPU-reference cases."""

    return (
        _acceptance_boundaries_case(),
        _all_accept_case(),
        _rejection_positions_case(),
        _mixed_greedy_alignment_case(),
        _ngram_without_draft_probabilities_case(),
    )


def write_adn_rejection_random_sampling_fixture(directory: str | Path, fixture: NetOpsFixture) -> Path:
    """Persist one catalog case in the common deterministic fixture format."""

    if fixture.operator != OPERATOR_NAME:
        raise ValueError(f"expected operator {OPERATOR_NAME!r}, got {fixture.operator!r}")
    return write_fixture(
        directory,
        operator=fixture.operator,
        case=fixture.case,
        inputs=fixture.inputs,
        outputs=fixture.outputs,
        metadata=fixture.metadata,
    )


def _acceptance_boundaries_case() -> NetOpsFixture:
    vocabulary_size = 5
    draft_ids = np.array([1, 2, 3], dtype=np.int32)
    return _fixture(
        case="acceptance_probability_boundaries",
        cu_num_draft_tokens=[1, 2, 3],
        draft_token_ids=draft_ids,
        draft_probs=_selected_probability_matrix(vocabulary_size, draft_ids, [0.5, 0.5, 0.000001]),
        target_probs=_selected_probability_matrix(vocabulary_size, draft_ids, [0.25, 0.24999997, 0.000001]),
        bonus_token_ids=[4, 4, 4],
        recovered_token_ids=[0, 1, 2],
        uniform_probs=[0.5, 0.5, 0.0],
        is_greedy=[False, False, False],
        initial_output=np.full((3, 8), 700, dtype=np.int32),
        expected_output=[
            [1, 4, -1, -1, -1, -1, -1, -1],
            [1, -1, -1, -1, -1, -1, -1, -1],
            [2, -1, -1, -1, -1, -1, -1, -1],
        ],
        aligned_len=8,
        logical_output_width=2,
        vocab_size=vocabulary_size,
        coverage=["accept-equality", "reject-below-boundary", "minimum-draft-probability"],
    )


def _all_accept_case() -> NetOpsFixture:
    vocabulary_size = 8
    draft_ids = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    return _fixture(
        case="all_accept_with_bonus",
        cu_num_draft_tokens=[3, 5],
        draft_token_ids=draft_ids,
        draft_probs=_selected_probability_matrix(vocabulary_size, draft_ids, [0.4, 0.25, 0.8, 0.5, 0.2]),
        target_probs=_selected_probability_matrix(vocabulary_size, draft_ids, [0.2, 0.25, 0.4, 0.5, 0.15]),
        bonus_token_ids=[6, 7],
        recovered_token_ids=[5, 5, 5, 5, 5],
        uniform_probs=[0.49, 1.0, 0.49, 0.99, 0.74],
        is_greedy=[False, False],
        initial_output=np.full((2, 8), 701, dtype=np.int32),
        expected_output=[
            [0, 1, 2, 6, -1, -1, -1, -1],
            [3, 4, 7, -1, -1, -1, -1, -1],
        ],
        aligned_len=8,
        logical_output_width=4,
        vocab_size=vocabulary_size,
        coverage=["all-accept", "bonus-token", "variable-draft-lengths"],
    )


def _rejection_positions_case() -> NetOpsFixture:
    vocabulary_size = 8
    draft_ids = np.array([0, 1, 2, 1, 2, 3, 2, 3, 4], dtype=np.int32)
    target_selected = [0.1, 0.5, 0.5, 0.5, 0.1, 0.5, 0.5, 0.5, 0.1]
    return _fixture(
        case="first_middle_last_rejection",
        cu_num_draft_tokens=[3, 6, 9],
        draft_token_ids=draft_ids,
        draft_probs=_selected_probability_matrix(vocabulary_size, draft_ids, [0.5] * 9),
        target_probs=_selected_probability_matrix(vocabulary_size, draft_ids, target_selected),
        bonus_token_ids=[5, 6, 7],
        recovered_token_ids=[6, 0, 0, 0, 7, 0, 0, 0, 5],
        uniform_probs=[0.5] * 9,
        is_greedy=[False, False, False],
        initial_output=np.full((3, 8), 702, dtype=np.int32),
        expected_output=[
            [6, -1, -1, -1, -1, -1, -1, -1],
            [1, 7, -1, -1, -1, -1, -1, -1],
            [2, 3, 5, -1, -1, -1, -1, -1],
        ],
        aligned_len=8,
        logical_output_width=4,
        vocab_size=vocabulary_size,
        coverage=["first-rejection", "middle-rejection", "last-rejection", "recovered-token"],
    )


def _mixed_greedy_alignment_case() -> NetOpsFixture:
    vocabulary_size = 8
    draft_ids = np.array([0, 1, 2, 3, 4, 4, 5, 6, 7], dtype=np.int32)
    initial_output = np.arange(901, 925, dtype=np.int32).reshape(3, 8)
    expected_output = np.array(initial_output, copy=True)
    expected_output[1] = np.array([2, 6, -1, -1, -1, -1, -1, -1], dtype=np.int32)
    return _fixture(
        case="mixed_greedy_random_alignment_canaries",
        cu_num_draft_tokens=[2, 5, 9],
        draft_token_ids=draft_ids,
        draft_probs=_selected_probability_matrix(vocabulary_size, draft_ids, [0.5] * 9),
        target_probs=_selected_probability_matrix(
            vocabulary_size,
            draft_ids,
            [0.5, 0.5, 0.5, 0.1, 0.5, 0.5, 0.5, 0.5, 0.5],
        ),
        bonus_token_ids=[6, 7, 0],
        recovered_token_ids=[0, 0, 0, 6, 0, 0, 0, 0, 0],
        uniform_probs=[0.5, 0.5, 0.5, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5],
        is_greedy=[True, False, True],
        initial_output=initial_output,
        expected_output=expected_output,
        aligned_len=8,
        logical_output_width=5,
        vocab_size=vocabulary_size,
        coverage=["mixed-greedy-random", "physical-alignment", "greedy-row-canaries"],
    )


def _ngram_without_draft_probabilities_case() -> NetOpsFixture:
    vocabulary_size = 6
    draft_ids = np.array([0, 1, 2, 3, 4], dtype=np.int32)
    return _fixture(
        case="ngram_without_draft_probabilities",
        cu_num_draft_tokens=[3, 5],
        draft_token_ids=draft_ids,
        draft_probs=None,
        target_probs=_selected_probability_matrix(vocabulary_size, draft_ids, [0.8, 0.6, 0.4, 0.7, 0.1]),
        bonus_token_ids=[5, 5],
        recovered_token_ids=[4, 4, 4, 4, 2],
        uniform_probs=[0.8, 0.59, 0.4, 0.69, 0.2],
        is_greedy=[False, False],
        initial_output=np.full((2, 8), 703, dtype=np.int32),
        expected_output=[
            [0, 1, 2, 5, -1, -1, -1, -1],
            [3, 2, -1, -1, -1, -1, -1, -1],
        ],
        aligned_len=8,
        logical_output_width=4,
        vocab_size=vocabulary_size,
        coverage=["ngram", "optional-draft-probabilities", "bonus-token", "recovered-token"],
        draft_source="ngram",
    )


def _fixture(
    *,
    case: str,
    cu_num_draft_tokens,
    draft_token_ids,
    draft_probs,
    target_probs,
    bonus_token_ids,
    recovered_token_ids,
    uniform_probs,
    is_greedy,
    initial_output,
    expected_output,
    aligned_len: int,
    logical_output_width: int,
    vocab_size: int,
    coverage: list[str],
    draft_source: str = "model",
) -> NetOpsFixture:
    inputs = {
        "cu_num_draft_tokens": np.asarray(cu_num_draft_tokens, dtype=np.int32),
        "draft_token_ids": np.asarray(draft_token_ids, dtype=np.int32),
        "target_probs": np.asarray(target_probs, dtype=np.float32),
        "bonus_token_ids": np.asarray(bonus_token_ids, dtype=np.int32),
        "recovered_token_ids": np.asarray(recovered_token_ids, dtype=np.int32),
        "uniform_probs": np.asarray(uniform_probs, dtype=np.float32),
        "is_greedy": np.asarray(is_greedy, dtype=np.bool_),
        "output_token_ids": np.asarray(initial_output, dtype=np.int32),
    }
    if draft_probs is not None:
        inputs["draft_probs"] = np.asarray(draft_probs, dtype=np.float32)
    return NetOpsFixture(
        operator=OPERATOR_NAME,
        case=case,
        inputs=inputs,
        outputs={"output_token_ids": np.asarray(expected_output, dtype=np.int32)},
        metadata={
            "aligned_len": aligned_len,
            "coverage": coverage,
            "draft_probs_present": draft_probs is not None,
            "draft_source": draft_source,
            "logical_output_width": logical_output_width,
            "placeholder_token_id": -1,
            "producer": "literal-cpu-golden",
            "rng_used": False,
            "vocab_size": vocab_size,
        },
    )


def _selected_probability_matrix(vocab_size: int, token_ids, selected_probabilities) -> np.ndarray:
    token_array = np.asarray(token_ids, dtype=np.int64)
    probability_array = np.asarray(selected_probabilities, dtype=np.float32)
    if token_array.shape != probability_array.shape:
        raise ValueError("token IDs and selected probabilities must have the same shape")
    matrix = np.zeros((token_array.size, vocab_size), dtype=np.float32)
    matrix[np.arange(token_array.size), token_array] = probability_array
    return matrix

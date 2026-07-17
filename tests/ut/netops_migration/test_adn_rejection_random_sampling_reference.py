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

from pathlib import Path

import numpy as np
import pytest

from tests.netops_migration.adn_rejection_random_sampling_fixtures import (
    build_adn_rejection_random_sampling_cases,
    write_adn_rejection_random_sampling_fixture,
)
from tests.netops_migration.adn_rejection_random_sampling_reference import (
    adn_rejection_random_sampling_reference,
)
from tests.netops_migration.fixture import MANIFEST_FILENAME, TENSORS_FILENAME, read_fixture

_CASES = build_adn_rejection_random_sampling_cases()
_REQUIRED_PERSISTED_INPUTS = {
    "cu_num_draft_tokens",
    "draft_token_ids",
    "target_probs",
    "bonus_token_ids",
    "recovered_token_ids",
    "uniform_probs",
    "is_greedy",
    "output_token_ids",
}


def _evaluate(fixture):
    return adn_rejection_random_sampling_reference(
        fixture.inputs["cu_num_draft_tokens"],
        fixture.inputs["draft_token_ids"],
        fixture.inputs.get("draft_probs"),
        fixture.inputs["target_probs"],
        fixture.inputs["bonus_token_ids"],
        fixture.inputs["recovered_token_ids"],
        fixture.inputs["uniform_probs"],
        fixture.inputs["is_greedy"],
        fixture.inputs["output_token_ids"],
        aligned_len=fixture.metadata["aligned_len"],
        vocab_size=fixture.metadata["vocab_size"],
    )


@pytest.mark.parametrize("fixture", _CASES, ids=lambda fixture: fixture.case)
def test_reference_matches_persisted_exact_output_without_mutating_inputs(fixture):
    inputs_before = {name: array.copy() for name, array in fixture.inputs.items()}

    actual = _evaluate(fixture)

    np.testing.assert_array_equal(actual, fixture.outputs["output_token_ids"])
    assert actual.dtype == np.dtype(np.int32)
    assert actual.flags.c_contiguous
    for name, before in inputs_before.items():
        np.testing.assert_array_equal(fixture.inputs[name], before)


@pytest.mark.parametrize("fixture", _CASES, ids=lambda fixture: fixture.case)
def test_fixture_round_trip_persists_exact_probabilities_tokens_masks_and_metadata(tmp_path: Path, fixture):
    first_directory = tmp_path / "first" / fixture.case
    second_directory = tmp_path / "second" / fixture.case
    write_adn_rejection_random_sampling_fixture(first_directory, fixture)
    write_adn_rejection_random_sampling_fixture(second_directory, fixture)

    assert (first_directory / MANIFEST_FILENAME).read_bytes() == (second_directory / MANIFEST_FILENAME).read_bytes()
    assert (first_directory / TENSORS_FILENAME).read_bytes() == (second_directory / TENSORS_FILENAME).read_bytes()

    loaded = read_fixture(first_directory)
    assert loaded.operator == fixture.operator
    assert loaded.case == fixture.case
    assert loaded.metadata == fixture.metadata
    assert set(loaded.inputs) >= _REQUIRED_PERSISTED_INPUTS
    assert ("draft_probs" in loaded.inputs) is fixture.metadata["draft_probs_present"]
    assert loaded.metadata["vocab_size"] == fixture.inputs["target_probs"].shape[1]
    assert loaded.metadata["rng_used"] is False
    for name, expected in fixture.inputs.items():
        np.testing.assert_array_equal(loaded.inputs[name], expected)
        assert loaded.inputs[name].dtype == expected.dtype
    np.testing.assert_array_equal(loaded.outputs["output_token_ids"], fixture.outputs["output_token_ids"])


def test_boundary_case_distinguishes_equality_below_boundary_and_probability_floor():
    fixture = next(case for case in _CASES if case.case == "acceptance_probability_boundaries")
    actual = _evaluate(fixture)

    assert actual[0, :2].tolist() == [1, 4]
    assert actual[1, :2].tolist() == [1, -1]
    assert actual[2, :2].tolist() == [2, -1]


def test_first_middle_and_last_rejections_stop_at_the_recovered_token():
    fixture = next(case for case in _CASES if case.case == "first_middle_last_rejection")
    actual = _evaluate(fixture)

    assert actual[:, :4].tolist() == [
        [6, -1, -1, -1],
        [1, 7, -1, -1],
        [2, 3, 5, -1],
    ]


def test_mixed_greedy_rows_and_aligned_canaries_are_preserved_exactly():
    fixture = next(case for case in _CASES if case.case == "mixed_greedy_random_alignment_canaries")
    actual = _evaluate(fixture)

    np.testing.assert_array_equal(actual[0], fixture.inputs["output_token_ids"][0])
    np.testing.assert_array_equal(actual[2], fixture.inputs["output_token_ids"][2])
    np.testing.assert_array_equal(actual[1], np.array([2, 6, -1, -1, -1, -1, -1, -1], dtype=np.int32))
    assert fixture.metadata["logical_output_width"] == 5
    assert actual.shape[1] == fixture.metadata["aligned_len"] == 8


def test_ngram_fixture_uses_the_supported_missing_draft_probability_convention():
    fixture = next(case for case in _CASES if case.case == "ngram_without_draft_probabilities")

    assert "draft_probs" not in fixture.inputs
    assert fixture.metadata["draft_source"] == "ngram"
    assert fixture.metadata["draft_probs_present"] is False
    np.testing.assert_array_equal(_evaluate(fixture), fixture.outputs["output_token_ids"])


@pytest.mark.parametrize(
    ("field", "replacement", "error_type", "message"),
    (
        ("uniform_probs", np.array([0.5], dtype=np.float64), TypeError, "uniform_probs dtype must be float32"),
        ("is_greedy", np.array([0, 0], dtype=np.int32), TypeError, "is_greedy dtype must be bool"),
        (
            "cu_num_draft_tokens",
            np.array([3, 4], dtype=np.int32),
            ValueError,
            "final cumulative count must equal",
        ),
    ),
    ids=("uniform-dtype", "greedy-mask-dtype", "cumulative-token-count"),
)
def test_reference_rejects_invalid_contract(field, replacement, error_type, message):
    fixture = next(case for case in _CASES if case.case == "all_accept_with_bonus")
    inputs = dict(fixture.inputs)
    inputs[field] = replacement

    with pytest.raises(error_type, match=message):
        adn_rejection_random_sampling_reference(
            inputs["cu_num_draft_tokens"],
            inputs["draft_token_ids"],
            inputs.get("draft_probs"),
            inputs["target_probs"],
            inputs["bonus_token_ids"],
            inputs["recovered_token_ids"],
            inputs["uniform_probs"],
            inputs["is_greedy"],
            inputs["output_token_ids"],
            aligned_len=fixture.metadata["aligned_len"],
            vocab_size=fixture.metadata["vocab_size"],
        )

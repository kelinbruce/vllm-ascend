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

import json
from pathlib import Path

import numpy as np
import pytest

from tests.netops_migration.comparison import (
    ComparisonConfigurationError,
    MigrationClassification,
    TensorComparisonRule,
    compare_migration_outputs,
    write_comparison_report,
)
from tests.netops_migration.fixture import NetOpsFixture


def _fixture(outputs: dict[str, np.ndarray], *, case: str = "classification") -> NetOpsFixture:
    return NetOpsFixture(
        operator="adn_rejection_greedy_sampling",
        case=case,
        inputs={},
        outputs=outputs,
        metadata={},
    )


@pytest.mark.parametrize(
    ("old_values", "new_values", "correction", "expected"),
    [
        ([1, 2], [1, 2], None, MigrationClassification.MIGRATION_COMPATIBLE),
        ([9, 9], [1, 2], None, MigrationClassification.OLD_REGRESSION),
        ([1, 2], [9, 9], None, MigrationClassification.NEW_REGRESSION),
        ([9, 9], [9, 9], None, MigrationClassification.SHARED_SEMANTIC_ERROR),
        ([9, 9], [1, 2], "NETOPS-CORRECTION-17 reviewed", MigrationClassification.INTENTIONAL_BEHAVIOR_CORRECTION),
        ([8, 8], [9, 9], None, MigrationClassification.DIVERGENT_REGRESSIONS),
    ],
)
def test_comparison_classifies_old_and_embedded_against_golden(old_values, new_values, correction, expected):
    golden = _fixture({"tokens": np.array([1, 2], dtype=np.int32)})
    old = _fixture({"tokens": np.array(old_values, dtype=np.int32)})
    new = _fixture({"tokens": np.array(new_values, dtype=np.int32)})

    report = compare_migration_outputs(
        golden,
        old,
        new,
        approved_behavior_correction=correction,
    )

    assert report.classification is expected
    assert report.implementations_agree is (old_values == new_values)


def test_behavior_correction_must_be_nonempty_and_match_observed_direction():
    golden = _fixture({"tokens": np.array([1], dtype=np.int32)})
    matching = _fixture({"tokens": np.array([1], dtype=np.int32)})
    differing = _fixture({"tokens": np.array([2], dtype=np.int32)})

    with pytest.raises(ComparisonConfigurationError, match="non-empty review note"):
        compare_migration_outputs(golden, differing, matching, approved_behavior_correction="  ")
    with pytest.raises(ComparisonConfigurationError, match="valid only when old NetOps fails"):
        compare_migration_outputs(golden, matching, differing, approved_behavior_correction="CORRECTION-1")


def test_float_outputs_require_explicit_rule_and_report_error_metrics():
    golden = _fixture({"hidden": np.array([1.0, 2.0], dtype=np.float32)})
    close = _fixture({"hidden": np.array([1.01, 1.9], dtype=np.float32)})

    with pytest.raises(ComparisonConfigurationError, match="requires an explicit"):
        compare_migration_outputs(golden, close, close)

    report = compare_migration_outputs(
        golden,
        close,
        close,
        rules={"hidden": TensorComparisonRule(atol=0.11, rtol=0.0)},
    )

    comparison = report.old_netops.outputs[0]
    assert report.classification is MigrationClassification.MIGRATION_COMPATIBLE
    assert comparison.mismatch_count == 0
    assert comparison.max_absolute_error == pytest.approx(0.1)
    assert comparison.max_relative_error == pytest.approx(0.05)


def test_discrete_outputs_reject_nonzero_tolerance():
    fixture = _fixture({"tokens": np.array([1], dtype=np.int32)})

    with pytest.raises(ComparisonConfigurationError, match="requires zero"):
        compare_migration_outputs(
            fixture,
            fixture,
            fixture,
            rules={"tokens": TensorComparisonRule(atol=1.0)},
        )


def test_large_integers_use_exact_comparison_without_float_rounding():
    golden = _fixture({"tokens": np.array([2**60], dtype=np.int64)})
    old = _fixture({"tokens": np.array([2**60 + 1], dtype=np.int64)})

    report = compare_migration_outputs(golden, old, golden)

    assert report.classification is MigrationClassification.OLD_REGRESSION
    assert report.old_netops.outputs[0].mismatch_count == 1


def test_structural_output_mismatches_are_reported():
    golden = _fixture(
        {
            "missing": np.array([1], dtype=np.int32),
            "shape": np.array([1, 2], dtype=np.int32),
            "type": np.array([1], dtype=np.int32),
        }
    )
    structurally_wrong = _fixture(
        {
            "extra": np.array([1], dtype=np.int32),
            "shape": np.array([[1, 2]], dtype=np.int32),
            "type": np.array([1], dtype=np.int64),
        }
    )
    report = compare_migration_outputs(golden, structurally_wrong, structurally_wrong)

    details = {comparison.output: comparison.detail for comparison in report.old_netops.outputs}
    assert report.classification is MigrationClassification.SHARED_SEMANTIC_ERROR
    assert details == {
        "extra": "unexpected output",
        "missing": "missing output",
        "shape": "shape mismatch: expected (2,), got (1, 2)",
        "type": "dtype mismatch: expected int32, got int64",
    }


def test_report_json_is_deterministic_and_nonfinite_safe(tmp_path: Path):
    values = np.array([np.nan, np.inf], dtype=np.float32)
    fixture = _fixture({"hidden": values})
    report = compare_migration_outputs(
        fixture,
        fixture,
        fixture,
        rules={"hidden": TensorComparisonRule(equal_nan=True)},
    )

    first_path = write_comparison_report(report, tmp_path / "first.json")
    second_path = write_comparison_report(report, tmp_path / "second.json")

    assert first_path.read_bytes() == second_path.read_bytes()
    document = json.loads(first_path.read_text(encoding="utf-8"))
    assert document["classification"] == "migration_compatible"
    assert document["old_netops"]["outputs"][0]["max_absolute_error"] is None
    assert document["old_netops"]["outputs"][0]["max_relative_error"] is None
    assert "NaN" not in first_path.read_text(encoding="utf-8")
    assert "Infinity" not in first_path.read_text(encoding="utf-8")

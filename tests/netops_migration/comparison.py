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

"""Compare isolated NetOps migration results with an independent Golden."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from tests.netops_migration.fixture import NetOpsFixture
from tests.netops_migration.runner import MigrationRunResults


class ComparisonConfigurationError(ValueError):
    """Raised when fixtures or comparison rules cannot form a valid report."""


class MigrationClassification(str, Enum):
    """Outcome of comparing old and embedded results with the Golden."""

    MIGRATION_COMPATIBLE = "migration_compatible"
    OLD_REGRESSION = "old_regression"
    NEW_REGRESSION = "new_regression"
    SHARED_SEMANTIC_ERROR = "shared_semantic_error"
    INTENTIONAL_BEHAVIOR_CORRECTION = "intentional_behavior_correction"
    DIVERGENT_REGRESSIONS = "divergent_regressions"


@dataclass(frozen=True)
class TensorComparisonRule:
    """Absolute/relative tolerance and NaN policy for one output tensor."""

    atol: float = 0.0
    rtol: float = 0.0
    equal_nan: bool = False

    def __post_init__(self) -> None:
        for name, value in (("atol", self.atol), ("rtol", self.rtol)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ComparisonConfigurationError(f"{name} must be a finite non-negative number")
            if not math.isfinite(value) or value < 0:
                raise ComparisonConfigurationError(f"{name} must be a finite non-negative number")
        if not isinstance(self.equal_nan, bool):
            raise ComparisonConfigurationError("equal_nan must be a bool")


@dataclass(frozen=True)
class TensorComparison:
    """Detailed comparison of one named output against the Golden."""

    output: str
    matches: bool
    detail: str
    expected_dtype: str | None
    actual_dtype: str | None
    expected_shape: tuple[int, ...] | None
    actual_shape: tuple[int, ...] | None
    max_absolute_error: float | None
    max_relative_error: float | None
    mismatch_count: int | None
    rule: TensorComparisonRule

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "matches": self.matches,
            "detail": self.detail,
            "expected_dtype": self.expected_dtype,
            "actual_dtype": self.actual_dtype,
            "expected_shape": list(self.expected_shape) if self.expected_shape is not None else None,
            "actual_shape": list(self.actual_shape) if self.actual_shape is not None else None,
            "max_absolute_error": self.max_absolute_error,
            "max_relative_error": self.max_relative_error,
            "mismatch_count": self.mismatch_count,
            "rule": {
                "atol": float(self.rule.atol),
                "rtol": float(self.rule.rtol),
                "equal_nan": self.rule.equal_nan,
            },
        }


@dataclass(frozen=True)
class ImplementationComparison:
    """All output comparisons for one implementation."""

    implementation: str
    matches_golden: bool
    outputs: tuple[TensorComparison, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "implementation": self.implementation,
            "matches_golden": self.matches_golden,
            "outputs": [output.to_dict() for output in self.outputs],
        }


@dataclass(frozen=True)
class MigrationComparisonReport:
    """Serializable old/new differential report for one fixture case."""

    operator: str
    case: str
    classification: MigrationClassification
    old_netops: ImplementationComparison
    new_embedded: ImplementationComparison
    implementations_agree: bool
    approved_behavior_correction: str | None = None

    @property
    def accepted(self) -> bool:
        return self.classification in {
            MigrationClassification.MIGRATION_COMPATIBLE,
            MigrationClassification.INTENTIONAL_BEHAVIOR_CORRECTION,
        }

    @property
    def requires_review(self) -> bool:
        return not self.accepted

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator": self.operator,
            "case": self.case,
            "classification": self.classification.value,
            "accepted": self.accepted,
            "requires_review": self.requires_review,
            "implementations_agree": self.implementations_agree,
            "approved_behavior_correction": self.approved_behavior_correction,
            "old_netops": self.old_netops.to_dict(),
            "new_embedded": self.new_embedded.to_dict(),
        }

    def to_json(self) -> str:
        """Return stable, strict JSON suitable for CI artifacts."""

        return json.dumps(self.to_dict(), allow_nan=False, indent=2, sort_keys=True) + "\n"


def compare_migration_outputs(
    golden: NetOpsFixture,
    old_netops: NetOpsFixture,
    new_embedded: NetOpsFixture,
    *,
    rules: Mapping[str, TensorComparisonRule] | None = None,
    approved_behavior_correction: str | None = None,
) -> MigrationComparisonReport:
    """Classify old and embedded outputs against independent Golden outputs.

    An old-only mismatch remains ``old_regression`` unless a reviewer supplies
    a non-empty ``approved_behavior_correction``. This prevents a legacy
    semantic error from being silently accepted as part of the migration.
    """

    _validate_fixture_identity(golden, old_netops, "old-netops")
    _validate_fixture_identity(golden, new_embedded, "new-embedded")
    if not golden.outputs:
        raise ComparisonConfigurationError("the independent Golden fixture has no outputs")

    normalized_rules = dict(rules or {})
    unknown_rules = set(normalized_rules) - set(golden.outputs)
    if unknown_rules:
        raise ComparisonConfigurationError(f"comparison rules name unknown outputs: {sorted(unknown_rules)}")
    if any(not isinstance(rule, TensorComparisonRule) for rule in normalized_rules.values()):
        raise ComparisonConfigurationError("every comparison rule must be a TensorComparisonRule")
    _validate_rules_for_outputs(golden.outputs, normalized_rules)

    correction = _normalize_correction(approved_behavior_correction)
    old_comparison = _compare_implementation("old-netops", golden.outputs, old_netops.outputs, normalized_rules)
    new_comparison = _compare_implementation("new-embedded", golden.outputs, new_embedded.outputs, normalized_rules)

    if old_comparison.matches_golden and new_comparison.matches_golden:
        classification = MigrationClassification.MIGRATION_COMPATIBLE
    elif old_comparison.matches_golden:
        classification = MigrationClassification.NEW_REGRESSION
    elif new_comparison.matches_golden:
        classification = (
            MigrationClassification.INTENTIONAL_BEHAVIOR_CORRECTION
            if correction is not None
            else MigrationClassification.OLD_REGRESSION
        )
    elif _output_maps_match(old_netops.outputs, new_embedded.outputs, normalized_rules):
        classification = MigrationClassification.SHARED_SEMANTIC_ERROR
    else:
        classification = MigrationClassification.DIVERGENT_REGRESSIONS

    if correction is not None and classification is not MigrationClassification.INTENTIONAL_BEHAVIOR_CORRECTION:
        raise ComparisonConfigurationError(
            "an approved behavior correction is valid only when old NetOps fails and the embedded result matches Golden"
        )

    return MigrationComparisonReport(
        operator=golden.operator,
        case=golden.case,
        classification=classification,
        old_netops=old_comparison,
        new_embedded=new_comparison,
        implementations_agree=_output_maps_match(old_netops.outputs, new_embedded.outputs, normalized_rules),
        approved_behavior_correction=correction,
    )


def compare_migration_run(
    golden: NetOpsFixture,
    results: MigrationRunResults,
    *,
    rules: Mapping[str, TensorComparisonRule] | None = None,
    approved_behavior_correction: str | None = None,
) -> MigrationComparisonReport:
    """Compare the result returned by the dedicated old/new isolated runner."""

    return compare_migration_outputs(
        golden,
        results.old_netops.fixture,
        results.new_embedded.fixture,
        rules=rules,
        approved_behavior_correction=approved_behavior_correction,
    )


def write_comparison_report(report: MigrationComparisonReport, path: str | Path) -> Path:
    """Write a deterministic JSON report and return its path."""

    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.to_json(), encoding="utf-8")
    return report_path


def _validate_fixture_identity(golden: NetOpsFixture, actual: NetOpsFixture, implementation: str) -> None:
    if actual.operator != golden.operator or actual.case != golden.case:
        raise ComparisonConfigurationError(
            f"{implementation} returned {actual.operator}/{actual.case}, expected {golden.operator}/{golden.case}"
        )


def _normalize_correction(correction: str | None) -> str | None:
    if correction is None:
        return None
    if not isinstance(correction, str) or not correction.strip():
        raise ComparisonConfigurationError("approved_behavior_correction must be a non-empty review note")
    return correction.strip()


def _validate_rules_for_outputs(
    expected_outputs: Mapping[str, npt.NDArray[Any]],
    rules: Mapping[str, TensorComparisonRule],
) -> None:
    for output_name, expected in expected_outputs.items():
        rule = rules.get(output_name)
        if expected.dtype.kind in "fc" and rule is None:
            raise ComparisonConfigurationError(
                f"floating-point output {output_name!r} requires an explicit TensorComparisonRule"
            )
        if expected.dtype.kind in "?biu" and rule is not None and (rule.atol != 0 or rule.rtol != 0):
            raise ComparisonConfigurationError(
                f"discrete output {output_name!r} requires zero absolute and relative tolerance"
            )


def _compare_implementation(
    implementation: str,
    expected_outputs: Mapping[str, npt.NDArray[Any]],
    actual_outputs: Mapping[str, npt.NDArray[Any]],
    rules: Mapping[str, TensorComparisonRule],
) -> ImplementationComparison:
    output_names = sorted(set(expected_outputs) | set(actual_outputs))
    comparisons = tuple(
        _compare_tensor(
            output_name,
            expected_outputs.get(output_name),
            actual_outputs.get(output_name),
            rules.get(output_name, TensorComparisonRule()),
        )
        for output_name in output_names
    )
    return ImplementationComparison(
        implementation=implementation,
        matches_golden=all(comparison.matches for comparison in comparisons),
        outputs=comparisons,
    )


def _compare_tensor(
    output_name: str,
    expected: npt.NDArray[Any] | None,
    actual: npt.NDArray[Any] | None,
    rule: TensorComparisonRule,
) -> TensorComparison:
    expected_dtype = expected.dtype.str if expected is not None else None
    actual_dtype = actual.dtype.str if actual is not None else None
    expected_shape = tuple(expected.shape) if expected is not None else None
    actual_shape = tuple(actual.shape) if actual is not None else None

    if expected is None:
        return TensorComparison(
            output_name,
            False,
            "unexpected output",
            None,
            actual_dtype,
            None,
            actual_shape,
            None,
            None,
            None,
            rule,
        )
    if actual is None:
        return TensorComparison(
            output_name,
            False,
            "missing output",
            expected_dtype,
            None,
            expected_shape,
            None,
            None,
            None,
            None,
            rule,
        )
    if actual.dtype != expected.dtype:
        detail = f"dtype mismatch: expected {expected.dtype}, got {actual.dtype}"
        return TensorComparison(
            output_name,
            False,
            detail,
            expected_dtype,
            actual_dtype,
            expected_shape,
            actual_shape,
            None,
            None,
            None,
            rule,
        )
    if actual.shape != expected.shape:
        detail = f"shape mismatch: expected {expected.shape}, got {actual.shape}"
        return TensorComparison(
            output_name,
            False,
            detail,
            expected_dtype,
            actual_dtype,
            expected_shape,
            actual_shape,
            None,
            None,
            None,
            rule,
        )

    if expected.dtype.kind in "?biu":
        close = actual == expected
    else:
        close = np.isclose(actual, expected, atol=rule.atol, rtol=rule.rtol, equal_nan=rule.equal_nan)
    matches = bool(np.all(close))
    max_absolute_error, max_relative_error = _error_metrics(expected, actual)
    detail = "matches Golden" if matches else "values differ from Golden"
    return TensorComparison(
        output_name,
        matches,
        detail,
        expected_dtype,
        actual_dtype,
        expected_shape,
        actual_shape,
        max_absolute_error,
        max_relative_error,
        int(np.count_nonzero(~close)),
        rule,
    )


def _error_metrics(
    expected: npt.NDArray[Any],
    actual: npt.NDArray[Any],
) -> tuple[float | None, float | None]:
    if expected.size == 0:
        return 0.0, 0.0
    if not np.all(np.isfinite(expected)) or not np.all(np.isfinite(actual)):
        return None, None

    expected_value = expected.astype(np.complex128 if np.iscomplexobj(expected) else np.float64, copy=False)
    actual_value = actual.astype(np.complex128 if np.iscomplexobj(actual) else np.float64, copy=False)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        absolute_error = np.abs(actual_value - expected_value)
    if not np.all(np.isfinite(absolute_error)):
        return None, None
    max_absolute_error = float(np.max(absolute_error))

    expected_magnitude = np.abs(expected_value)
    zero_expected_mismatch = (expected_magnitude == 0) & (absolute_error != 0)
    if np.any(zero_expected_mismatch):
        max_relative_error = None
    else:
        nonzero_expected = expected_magnitude != 0
        if np.any(nonzero_expected):
            max_relative_error = float(np.max(absolute_error[nonzero_expected] / expected_magnitude[nonzero_expected]))
        else:
            max_relative_error = 0.0
    return max_absolute_error, max_relative_error


def _output_maps_match(
    first: Mapping[str, npt.NDArray[Any]],
    second: Mapping[str, npt.NDArray[Any]],
    rules: Mapping[str, TensorComparisonRule],
) -> bool:
    if set(first) != set(second):
        return False
    return all(
        _compare_tensor(name, first[name], second[name], rules.get(name, TensorComparisonRule())).matches
        for name in first
    )

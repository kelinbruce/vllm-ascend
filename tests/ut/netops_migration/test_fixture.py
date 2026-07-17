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
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.netops_migration.fixture import (
    MANIFEST_FILENAME,
    TENSORS_FILENAME,
    FixtureFormatError,
    read_fixture,
    write_fixture,
)
from tests.netops_migration.runner import (
    ImplementationCommand,
    run_implementations_isolated,
    run_old_netops_and_new_embedded_isolated,
)

_ADAPTER_MODULE = "tests.ut.netops_migration._fixture_adapter"


def test_fixture_round_trip_is_byte_reproducible(tmp_path: Path):
    fixture_arguments = {
        "operator": "adn_expand",
        "case": "non_contiguous_input",
        "inputs": {
            "input": np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2],
            "indices": np.array([2, 0], dtype=np.int32),
        },
        "outputs": {"output": np.array([[8.0, 10.0], [0.0, 2.0]], dtype=np.float32)},
        "metadata": {"producer": "cpu-golden", "seed": 17},
    }
    first_directory = tmp_path / "first"
    second_directory = tmp_path / "second"

    write_fixture(first_directory, **fixture_arguments)
    write_fixture(second_directory, **fixture_arguments)

    assert (first_directory / MANIFEST_FILENAME).read_bytes() == (second_directory / MANIFEST_FILENAME).read_bytes()
    assert (first_directory / TENSORS_FILENAME).read_bytes() == (second_directory / TENSORS_FILENAME).read_bytes()
    loaded = read_fixture(first_directory)
    assert loaded.operator == "adn_expand"
    assert loaded.case == "non_contiguous_input"
    assert loaded.metadata == {"producer": "cpu-golden", "seed": 17}
    np.testing.assert_array_equal(loaded.inputs["input"], fixture_arguments["inputs"]["input"])
    np.testing.assert_array_equal(loaded.inputs["indices"], fixture_arguments["inputs"]["indices"])
    np.testing.assert_array_equal(loaded.outputs["output"], fixture_arguments["outputs"]["output"])
    assert loaded.inputs["input"].flags.c_contiguous


def test_fixture_rejects_pickle_dependent_arrays(tmp_path: Path):
    with pytest.raises(FixtureFormatError, match="unsupported dtype object"):
        write_fixture(
            tmp_path / "fixture",
            operator="adn_expand",
            case="object",
            inputs={"input": np.array([object()], dtype=object)},
            outputs={},
        )


def test_fixture_detects_manifest_tensor_mismatch(tmp_path: Path):
    fixture_directory = tmp_path / "fixture"
    write_fixture(
        fixture_directory,
        operator="adn_expand",
        case="corrupt",
        inputs={"input": np.arange(4, dtype=np.int32)},
        outputs={},
    )
    manifest_path = fixture_directory / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["inputs"]["input"]["shape"] = [5]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(FixtureFormatError, match="shape mismatch"):
        read_fixture(fixture_directory)


def test_runner_uses_one_subprocess_per_implementation(tmp_path: Path):
    fixture_directory = tmp_path / "fixture"
    write_fixture(
        fixture_directory,
        operator="adn_expand",
        case="isolated",
        inputs={"value": np.array([1, 2, 3], dtype=np.int32)},
        outputs={},
    )
    implementations = [
        ImplementationCommand(
            name,
            (sys.executable, "-m", _ADAPTER_MODULE, "--label", name, "--offset", str(offset)),
        )
        for offset, name in enumerate(("old-netops", "current-va", "embedded"), start=1)
    ]

    results = run_implementations_isolated(fixture_directory, tmp_path / "results", implementations)

    assert list(results) == ["old-netops", "current-va", "embedded"]
    for offset, name in enumerate(results, start=1):
        result = results[name]
        assert result.fixture.metadata["adapter"] == name
        assert result.fixture.metadata["pid"] != os.getpid()
        np.testing.assert_array_equal(result.fixture.outputs["actual"], np.array([1, 2, 3]) + offset)


def test_runner_rejects_duplicate_implementation_names(tmp_path: Path):
    fixture_directory = tmp_path / "fixture"
    write_fixture(
        fixture_directory,
        operator="adn_expand",
        case="duplicate",
        inputs={},
        outputs={},
    )
    command = ImplementationCommand("old-netops", (sys.executable, "-m", _ADAPTER_MODULE))

    with pytest.raises(ValueError, match="implementation names must be unique"):
        run_implementations_isolated(fixture_directory, tmp_path / "results", [command, command])


def test_old_and_embedded_runner_uses_role_specific_processes_and_environments(tmp_path: Path):
    fixture_directory = tmp_path / "fixture"
    write_fixture(
        fixture_directory,
        operator="adn_expand",
        case="old_and_embedded",
        inputs={"value": np.array([10], dtype=np.int32)},
        outputs={"actual": np.array([10], dtype=np.int32)},
    )
    environment_name = "VLLM_ASCEND_NETOPS_RUNNER_TEST_ROLE"

    results = run_old_netops_and_new_embedded_isolated(
        fixture_directory,
        tmp_path / "results",
        old_netops_command=(
            sys.executable,
            "-m",
            _ADAPTER_MODULE,
            "--label",
            "old",
            "--offset",
            "1",
            "--environment-name",
            environment_name,
        ),
        new_embedded_command=(
            sys.executable,
            "-m",
            _ADAPTER_MODULE,
            "--label",
            "new",
            "--offset",
            "2",
            "--environment-name",
            environment_name,
        ),
        old_netops_environment={environment_name: "old-opp-only"},
        new_embedded_environment={environment_name: "embedded-opp-only"},
    )

    assert results.old_netops.implementation == "old-netops"
    assert results.new_embedded.implementation == "new-embedded"
    assert results.old_netops.fixture.metadata["environment_value"] == "old-opp-only"
    assert results.new_embedded.fixture.metadata["environment_value"] == "embedded-opp-only"
    assert results.old_netops.fixture.metadata["pid"] != results.new_embedded.fixture.metadata["pid"]
    np.testing.assert_array_equal(results.old_netops.fixture.outputs["actual"], np.array([11]))
    np.testing.assert_array_equal(results.new_embedded.fixture.outputs["actual"], np.array([12]))

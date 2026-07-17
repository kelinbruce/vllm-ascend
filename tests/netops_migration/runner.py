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

"""Run NetOps fixture adapters in mutually isolated subprocesses."""

import argparse
import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from tests.netops_migration.fixture import NetOpsFixture, read_fixture

FIXTURE_DIRECTORY_ARGUMENT = "--fixture-dir"
RESULT_DIRECTORY_ARGUMENT = "--result-dir"
DEFAULT_SUBPROCESS_TIMEOUT_SECONDS = 300.0
OLD_NETOPS_IMPLEMENTATION = "old-netops"
NEW_EMBEDDED_IMPLEMENTATION = "new-embedded"

_IMPLEMENTATION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class IsolatedRunError(RuntimeError):
    """Raised when an isolated implementation violates the runner contract."""


@dataclass(frozen=True)
class ImplementationCommand:
    """A command that loads exactly one implementation and optional custom OPP."""

    name: str
    command: tuple[str, ...]
    environment: Mapping[str, str | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _IMPLEMENTATION_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(f"invalid implementation name: {self.name!r}")
        normalized_command = tuple(self.command)
        has_invalid_argument = any(not isinstance(argument, str) or not argument for argument in normalized_command)
        if not normalized_command or has_invalid_argument:
            raise ValueError("command must contain non-empty string arguments")
        if any(not isinstance(name, str) or not name for name in self.environment):
            raise ValueError("environment names must be non-empty strings")
        if any(value is not None and not isinstance(value, str) for value in self.environment.values()):
            raise ValueError("environment values must be strings or None")
        object.__setattr__(self, "command", normalized_command)
        object.__setattr__(self, "environment", dict(self.environment))


@dataclass(frozen=True)
class IsolatedRunResult:
    """Validated output and captured diagnostics from one child process."""

    implementation: str
    result_directory: Path
    fixture: NetOpsFixture
    stdout: str
    stderr: str


@dataclass(frozen=True)
class MigrationRunResults:
    """Old and embedded results produced by two distinct child processes."""

    old_netops: IsolatedRunResult
    new_embedded: IsolatedRunResult


def run_implementations_isolated(
    fixture_directory: str | Path,
    result_root: str | Path,
    implementations: Sequence[ImplementationCommand],
    *,
    timeout_seconds: float = DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
) -> dict[str, IsolatedRunResult]:
    """Run each implementation in a fresh process and validate its result.

    The coordinator never imports an operator implementation. Each adapter is
    responsible for loading exactly one old, baseline, or embedded operator
    stack and writing a fixture-format result into ``--result-dir``.
    """

    source_directory = Path(fixture_directory).resolve()
    source_fixture = read_fixture(source_directory)
    result_root_path = Path(result_root).resolve()
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    implementation_names = [implementation.name for implementation in implementations]
    if len(implementation_names) != len(set(implementation_names)):
        raise ValueError("implementation names must be unique")

    run_results: dict[str, IsolatedRunResult] = {}
    for implementation in implementations:
        result_directory = result_root_path / implementation.name
        result_directory.mkdir(parents=True, exist_ok=False)
        command = [
            *implementation.command,
            FIXTURE_DIRECTORY_ARGUMENT,
            str(source_directory),
            RESULT_DIRECTORY_ARGUMENT,
            str(result_directory),
        ]
        child_environment = _child_environment(implementation.environment)
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                env=child_environment,
                shell=False,
                text=True,
                timeout=timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise IsolatedRunError(f"implementation {implementation.name!r} did not complete: {error}") from error
        if completed.returncode != 0:
            raise IsolatedRunError(
                f"implementation {implementation.name!r} exited with {completed.returncode}; "
                f"stdout={completed.stdout!r}; stderr={completed.stderr!r}"
            )

        result_fixture = read_fixture(result_directory)
        if result_fixture.operator != source_fixture.operator or result_fixture.case != source_fixture.case:
            raise IsolatedRunError(
                f"implementation {implementation.name!r} returned {result_fixture.operator}/{result_fixture.case}, "
                f"expected {source_fixture.operator}/{source_fixture.case}"
            )
        run_results[implementation.name] = IsolatedRunResult(
            implementation=implementation.name,
            result_directory=result_directory,
            fixture=result_fixture,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    return run_results


def run_old_netops_and_new_embedded_isolated(
    fixture_directory: str | Path,
    result_root: str | Path,
    *,
    old_netops_command: Sequence[str],
    new_embedded_command: Sequence[str],
    old_netops_environment: Mapping[str, str | None] | None = None,
    new_embedded_environment: Mapping[str, str | None] | None = None,
    timeout_seconds: float = DEFAULT_SUBPROCESS_TIMEOUT_SECONDS,
) -> MigrationRunResults:
    """Replay one fixture through old NetOps and the embedded operator.

    Each command is launched by :func:`run_implementations_isolated` in a
    fresh child process. Consequently the old custom OPP and the embedded OPP
    are never imported or registered in the same Python process. Environment
    overrides are deliberately role-specific so callers can remove an
    incompatible OPP variable from either child.
    """

    implementations = (
        ImplementationCommand(
            OLD_NETOPS_IMPLEMENTATION,
            tuple(old_netops_command),
            old_netops_environment or {},
        ),
        ImplementationCommand(
            NEW_EMBEDDED_IMPLEMENTATION,
            tuple(new_embedded_command),
            new_embedded_environment or {},
        ),
    )
    results = run_implementations_isolated(
        fixture_directory,
        result_root,
        implementations,
        timeout_seconds=timeout_seconds,
    )
    return MigrationRunResults(
        old_netops=results[OLD_NETOPS_IMPLEMENTATION],
        new_embedded=results[NEW_EMBEDDED_IMPLEMENTATION],
    )


def _child_environment(overrides: Mapping[str, str | None]) -> dict[str, str]:
    environment = os.environ.copy()
    for name, value in overrides.items():
        if value is None:
            environment.pop(name, None)
        else:
            environment[name] = value
    return environment


def _parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--implementation", required=True)
    parser.add_argument("--timeout-seconds", type=float, default=DEFAULT_SUBPROCESS_TIMEOUT_SECONDS)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    parsed = parser.parse_args(arguments)
    if parsed.command and parsed.command[0] == "--":
        parsed.command = parsed.command[1:]
    if not parsed.command:
        parser.error("an adapter command is required after '--'")
    return parsed


def main(arguments: Sequence[str] | None = None) -> int:
    """Run one adapter from the command line."""

    parsed = _parse_arguments(arguments)
    implementation = ImplementationCommand(parsed.implementation, tuple(parsed.command))
    result = run_implementations_isolated(
        parsed.fixture_dir,
        parsed.result_root,
        [implementation],
        timeout_seconds=parsed.timeout_seconds,
    )[implementation.name]
    print(
        json.dumps(
            {
                "implementation": result.implementation,
                "operator": result.fixture.operator,
                "case": result.fixture.case,
                "result_directory": str(result.result_directory),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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

"""Deterministic, pickle-free fixtures for NetOps migration validation."""

import io
import json
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

FIXTURE_SCHEMA = "vllm_ascend.netops_migration.fixture"
FIXTURE_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
TENSORS_FILENAME = "tensors.npz"

_FIXED_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
_PORTABLE_FILE_MODE = 0o644
_SUPPORTED_DTYPE_KINDS = frozenset("?biufc")
_MANIFEST_FIELDS = frozenset({"schema", "version", "operator", "case", "inputs", "outputs", "metadata"})
_TENSOR_DESCRIPTOR_FIELDS = frozenset({"key", "dtype", "shape"})

JsonValue: TypeAlias = bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"] | None
ArrayMap: TypeAlias = Mapping[str, npt.ArrayLike]


class FixtureFormatError(ValueError):
    """Raised when a fixture does not satisfy the versioned format."""


@dataclass(frozen=True)
class NetOpsFixture:
    """One fully materialized operator case."""

    operator: str
    case: str
    inputs: dict[str, npt.NDArray[Any]]
    outputs: dict[str, npt.NDArray[Any]]
    metadata: dict[str, JsonValue]


def write_fixture(
    directory: str | Path,
    *,
    operator: str,
    case: str,
    inputs: ArrayMap,
    outputs: ArrayMap,
    metadata: Mapping[str, JsonValue] | None = None,
) -> Path:
    """Write a deterministic fixture and return its manifest path.

    Arrays are normalized to C-contiguous NumPy arrays. Object, structured,
    string, and void dtypes are rejected so loading never requires pickle.
    """

    fixture_directory = Path(directory)
    fixture_directory.mkdir(parents=True, exist_ok=True)
    operator_name = _require_nonempty_string(operator, "operator")
    case_name = _require_nonempty_string(case, "case")
    normalized_inputs = _normalize_arrays(inputs, "inputs")
    normalized_outputs = _normalize_arrays(outputs, "outputs")
    fixture_metadata = _normalize_metadata(metadata)

    arrays: dict[str, npt.NDArray[Any]] = {}
    input_descriptors = _build_descriptors("input", normalized_inputs, arrays)
    output_descriptors = _build_descriptors("output", normalized_outputs, arrays)
    manifest = {
        "schema": FIXTURE_SCHEMA,
        "version": FIXTURE_VERSION,
        "operator": operator_name,
        "case": case_name,
        "inputs": input_descriptors,
        "outputs": output_descriptors,
        "metadata": fixture_metadata,
    }

    tensor_path = fixture_directory / TENSORS_FILENAME
    manifest_path = fixture_directory / MANIFEST_FILENAME
    _write_deterministic_npz(tensor_path, arrays)
    manifest_path.write_text(
        json.dumps(manifest, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def read_fixture(directory: str | Path) -> NetOpsFixture:
    """Load and validate a fixture without enabling NumPy pickle support."""

    fixture_directory = Path(directory)
    manifest_path = fixture_directory / MANIFEST_FILENAME
    tensor_path = fixture_directory / TENSORS_FILENAME
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FixtureFormatError(f"cannot read fixture manifest {manifest_path}: {error}") from error

    _validate_manifest(manifest)
    try:
        with np.load(tensor_path, allow_pickle=False) as tensor_archive:
            input_keys = _descriptor_keys(manifest["inputs"])
            output_keys = _descriptor_keys(manifest["outputs"])
            if input_keys & output_keys:
                raise FixtureFormatError("input and output tensor storage keys must be distinct")
            expected_keys = input_keys | output_keys
            actual_keys = set(tensor_archive.files)
            if actual_keys != expected_keys:
                raise FixtureFormatError(
                    f"tensor keys do not match manifest: expected {sorted(expected_keys)}, got {sorted(actual_keys)}"
                )
            inputs = _load_tensor_group(tensor_archive, manifest["inputs"], "inputs")
            outputs = _load_tensor_group(tensor_archive, manifest["outputs"], "outputs")
    except FixtureFormatError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise FixtureFormatError(f"cannot read fixture tensors {tensor_path}: {error}") from error

    return NetOpsFixture(
        operator=manifest["operator"],
        case=manifest["case"],
        inputs=inputs,
        outputs=outputs,
        metadata=manifest["metadata"],
    )


def _normalize_arrays(arrays: ArrayMap, group_name: str) -> dict[str, npt.NDArray[Any]]:
    if not isinstance(arrays, Mapping):
        raise FixtureFormatError(f"{group_name} must be a mapping")

    normalized: dict[str, npt.NDArray[Any]] = {}
    for tensor_name in sorted(arrays):
        name = _require_nonempty_string(tensor_name, f"{group_name} tensor name")
        array = np.asarray(arrays[tensor_name])
        if array.dtype.kind not in _SUPPORTED_DTYPE_KINDS or array.dtype.fields is not None:
            raise FixtureFormatError(f"{group_name}.{name} has unsupported dtype {array.dtype}")
        normalized[name] = np.array(array, copy=True, order="C", subok=False)
    return normalized


def _normalize_metadata(metadata: Mapping[str, JsonValue] | None) -> dict[str, JsonValue]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise FixtureFormatError("metadata must be a mapping")
    normalized = dict(metadata)
    try:
        json.dumps(normalized, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise FixtureFormatError(f"metadata must contain only finite JSON values: {error}") from error
    return normalized


def _build_descriptors(
    key_prefix: str,
    tensors: Mapping[str, npt.NDArray[Any]],
    arrays: dict[str, npt.NDArray[Any]],
) -> dict[str, dict[str, str | list[int]]]:
    descriptors: dict[str, dict[str, str | list[int]]] = {}
    for index, (tensor_name, array) in enumerate(tensors.items()):
        storage_key = f"{key_prefix}_{index:04d}"
        arrays[storage_key] = array
        descriptors[tensor_name] = {
            "key": storage_key,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
        }
    return descriptors


def _write_deterministic_npz(path: Path, arrays: Mapping[str, npt.NDArray[Any]]) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for storage_key in sorted(arrays):
            array_buffer = io.BytesIO()
            np.lib.format.write_array(array_buffer, arrays[storage_key], allow_pickle=False)
            archive_entry = zipfile.ZipInfo(f"{storage_key}.npy", date_time=_FIXED_ZIP_TIMESTAMP)
            archive_entry.compress_type = zipfile.ZIP_STORED
            archive_entry.create_system = 3
            archive_entry.external_attr = _PORTABLE_FILE_MODE << 16
            archive.writestr(archive_entry, array_buffer.getvalue())


def _validate_manifest(manifest: Any) -> None:
    if not isinstance(manifest, dict):
        raise FixtureFormatError("manifest must be a JSON object")
    actual_fields = set(manifest)
    if actual_fields != _MANIFEST_FIELDS:
        raise FixtureFormatError(
            f"manifest fields do not match schema: expected {sorted(_MANIFEST_FIELDS)}, got {sorted(actual_fields)}"
        )
    if manifest["schema"] != FIXTURE_SCHEMA:
        raise FixtureFormatError(f"unsupported fixture schema: {manifest['schema']!r}")
    if manifest["version"] != FIXTURE_VERSION:
        raise FixtureFormatError(f"unsupported fixture version: {manifest['version']!r}")
    _require_nonempty_string(manifest["operator"], "operator")
    _require_nonempty_string(manifest["case"], "case")
    _validate_descriptors(manifest["inputs"], "inputs")
    _validate_descriptors(manifest["outputs"], "outputs")
    if not isinstance(manifest["metadata"], dict):
        raise FixtureFormatError("metadata must be a JSON object")
    try:
        json.dumps(manifest["metadata"], allow_nan=False)
    except (TypeError, ValueError) as error:
        raise FixtureFormatError(f"metadata must contain only finite JSON values: {error}") from error


def _validate_descriptors(descriptors: Any, group_name: str) -> None:
    if not isinstance(descriptors, dict):
        raise FixtureFormatError(f"{group_name} must be a JSON object")
    for tensor_name, descriptor in descriptors.items():
        _require_nonempty_string(tensor_name, f"{group_name} tensor name")
        if not isinstance(descriptor, dict) or set(descriptor) != _TENSOR_DESCRIPTOR_FIELDS:
            raise FixtureFormatError(f"{group_name}.{tensor_name} has an invalid descriptor")
        _require_nonempty_string(descriptor["key"], f"{group_name}.{tensor_name}.key")
        _require_nonempty_string(descriptor["dtype"], f"{group_name}.{tensor_name}.dtype")
        shape = descriptor["shape"]
        if not isinstance(shape, list) or any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise FixtureFormatError(f"{group_name}.{tensor_name}.shape must contain non-negative integers")


def _descriptor_keys(descriptors: Mapping[str, Mapping[str, Any]]) -> set[str]:
    keys = [descriptor["key"] for descriptor in descriptors.values()]
    if len(keys) != len(set(keys)):
        raise FixtureFormatError("a tensor storage key is referenced more than once")
    return set(keys)


def _load_tensor_group(
    tensor_archive: Any,
    descriptors: Mapping[str, Mapping[str, Any]],
    group_name: str,
) -> dict[str, npt.NDArray[Any]]:
    tensors: dict[str, npt.NDArray[Any]] = {}
    for tensor_name, descriptor in descriptors.items():
        array = np.array(tensor_archive[descriptor["key"]], copy=True, order="C", subok=False)
        if array.dtype.str != descriptor["dtype"]:
            raise FixtureFormatError(
                f"{group_name}.{tensor_name} dtype mismatch: expected {descriptor['dtype']}, got {array.dtype.str}"
            )
        if list(array.shape) != descriptor["shape"]:
            raise FixtureFormatError(
                f"{group_name}.{tensor_name} shape mismatch: expected {descriptor['shape']}, got {list(array.shape)}"
            )
        tensors[tensor_name] = array
    return tensors


def _require_nonempty_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FixtureFormatError(f"{field_name} must be a non-empty string")
    return value

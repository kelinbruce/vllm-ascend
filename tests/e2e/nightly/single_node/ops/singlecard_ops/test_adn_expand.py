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

"""NPU correctness and memory-safety tests for embedded ``adn_expand``."""

import ctypes
from pathlib import Path

import numpy as np
import pytest
import torch

import vllm_ascend
from tests.netops_migration.adn_expand_reference import adn_expand_reference
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

CANARY_ELEMENTS = 8
INT32_CANARY = -2_000_000_000
FLOAT32_CANARY = -123_456.25
INT32_MIN = int(np.iinfo(np.int32).min)
INT32_MAX = int(np.iinfo(np.int32).max)


def _embedded_adn_expand_is_available() -> bool:
    try:
        if not torch.npu.is_available() or not hasattr(torch.ops._C_ascend, "npu_adn_expand"):
            return False
    except (AttributeError, RuntimeError):
        return False

    package_dir = Path(vllm_ascend.__file__).resolve().parent
    op_api_library = (
        package_dir / "_cann_ops_custom" / "vendors" / "custom_transformer" / "op_api" / "lib" / "libcust_opapi.so"
    )
    try:
        library = ctypes.CDLL(str(op_api_library))
    except OSError:
        return False
    return hasattr(library, "aclnnAdnExpand") and hasattr(library, "aclnnAdnExpandGetWorkspaceSize")


pytestmark = pytest.mark.skipif(
    not _embedded_adn_expand_is_available(),
    reason="requires an NPU build containing the embedded npu_adn_expand operator",
)


@pytest.mark.parametrize(
    ("dtype_name", "input_values", "cumulative_counts", "replace_from", "replace_to"),
    (
        ("int32", (5,), (1,), 5, 99),
        ("int32", (4, 6), (2, 5), 5, 99),
        ("int32", (5, 7, 5, 8), (0, 0, 3, 3), 5, -9),
        ("int32", (5, 6, 7), (1, 32, 33), 5, 101),
        ("float32", (5.0, 5.5, -2.0), (1, 4, 8), 5, 77),
        ("float32", (5.0, 3.25, 9.0), (0, 0, 0), 5, -7),
    ),
    ids=(
        "int32-minimum-hit",
        "int32-replacement-miss",
        "int32-repeated-counts-and-hit",
        "int32-alignment-boundaries",
        "float32-hit-and-miss",
        "float32-all-requests-empty",
    ),
)
@torch.inference_mode()
def test_adn_expand_matches_reference_and_preserves_canaries(
    dtype_name,
    input_values,
    cumulative_counts,
    replace_from,
    replace_to,
):
    numpy_dtype = np.dtype(dtype_name)
    torch_dtype = torch.int32 if numpy_dtype == np.dtype(np.int32) else torch.float32
    canary_value = INT32_CANARY if torch_dtype == torch.int32 else FLOAT32_CANARY

    input_array = np.asarray(input_values, dtype=numpy_dtype)
    count_array = np.asarray(cumulative_counts, dtype=np.int32)
    expected = adn_expand_reference(input_array, count_array, replace_from, replace_to)
    logical_output_elements = int(count_array[-1])

    input_npu = torch.from_numpy(input_array.copy()).to("npu")
    counts_npu = torch.from_numpy(count_array.copy()).to("npu")
    guarded_output = torch.full(
        (logical_output_elements + 2 * CANARY_ELEMENTS,),
        canary_value,
        dtype=torch_dtype,
        device="npu",
    )
    output = guarded_output.narrow(0, CANARY_ELEMENTS, logical_output_elements)

    returned = torch.ops._C_ascend.npu_adn_expand(
        input_npu,
        counts_npu,
        replace_from,
        replace_to,
        output,
    )
    assert returned.data_ptr() == output.data_ptr()

    torch.npu.synchronize()
    guarded_output_cpu = guarded_output.cpu()
    expected_canary = torch.full((CANARY_ELEMENTS,), canary_value, dtype=torch_dtype)
    torch.testing.assert_close(
        guarded_output_cpu[:CANARY_ELEMENTS],
        expected_canary,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        guarded_output_cpu[CANARY_ELEMENTS + logical_output_elements :],
        expected_canary,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        guarded_output_cpu[CANARY_ELEMENTS : CANARY_ELEMENTS + logical_output_elements],
        torch.from_numpy(expected),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(input_npu.cpu(), torch.from_numpy(input_array), rtol=0, atol=0)
    torch.testing.assert_close(counts_npu.cpu(), torch.from_numpy(count_array), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dtype_name", "input_values", "cumulative_counts", "logical_output_elements"),
    (
        ("int32", (10, 20), (-1, 2), 2),
        ("int32", (10, 20, 30), (2, 1, 2), 2),
        ("float32", (10.0, 20.0), (1, 4), 3),
        ("float32", (10.0, 20.0), (1, 2), 3),
    ),
    ids=(
        "negative-count",
        "decreasing-count",
        "count-exceeds-output",
        "final-count-mismatch",
    ),
)
@torch.inference_mode()
def test_adn_expand_invalid_cumulative_counts_leave_output_untouched(
    dtype_name,
    input_values,
    cumulative_counts,
    logical_output_elements,
):
    numpy_dtype = np.dtype(dtype_name)
    torch_dtype = torch.int32 if numpy_dtype == np.dtype(np.int32) else torch.float32
    canary_value = INT32_CANARY if torch_dtype == torch.int32 else FLOAT32_CANARY
    input_array = np.asarray(input_values, dtype=numpy_dtype)
    count_array = np.asarray(cumulative_counts, dtype=np.int32)

    input_npu = torch.from_numpy(input_array).to("npu")
    counts_npu = torch.from_numpy(count_array).to("npu")
    guarded_output = torch.full(
        (logical_output_elements + 2 * CANARY_ELEMENTS,),
        canary_value,
        dtype=torch_dtype,
        device="npu",
    )
    output = guarded_output.narrow(0, CANARY_ELEMENTS, logical_output_elements)
    guarded_output_before = guarded_output.clone()

    returned = torch.ops._C_ascend.npu_adn_expand(
        input_npu,
        counts_npu,
        10,
        99,
        output,
    )
    assert returned.data_ptr() == output.data_ptr()

    torch.npu.synchronize()
    torch.testing.assert_close(guarded_output.cpu(), guarded_output_before.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("input_shape", "input_dtype", "counts_shape", "counts_dtype", "output_shape", "output_dtype"),
    (
        ((1, 2), torch.int32, (2,), torch.int32, (2,), torch.int32),
        ((2,), torch.int32, (1, 2), torch.int32, (2,), torch.int32),
        ((2,), torch.int32, (2,), torch.int64, (2,), torch.int32),
        ((2,), torch.int64, (2,), torch.int32, (2,), torch.int64),
        ((2,), torch.int32, (1,), torch.int32, (1,), torch.int32),
        ((2,), torch.int32, (2,), torch.int32, (1, 2), torch.int32),
        ((2,), torch.int32, (2,), torch.int32, (2,), torch.float32),
    ),
    ids=(
        "input-rank",
        "counts-rank",
        "counts-dtype",
        "input-dtype",
        "batch-length",
        "output-rank",
        "output-dtype",
    ),
)
@torch.inference_mode()
def test_adn_expand_rejects_invalid_metadata(
    input_shape,
    input_dtype,
    counts_shape,
    counts_dtype,
    output_shape,
    output_dtype,
):
    input_values = torch.arange(np.prod(input_shape), dtype=input_dtype).reshape(input_shape)
    cumulative_counts = torch.arange(1, np.prod(counts_shape) + 1, dtype=counts_dtype).reshape(counts_shape)
    output = torch.empty(output_shape, dtype=output_dtype)

    with pytest.raises(RuntimeError):
        torch.ops._C_ascend.npu_adn_expand(
            input_values.to("npu"),
            cumulative_counts.to("npu"),
            5,
            17,
            output.to("npu"),
        )


@pytest.mark.parametrize("output_alias", ("input_values", "cu_num_tokens"))
@torch.inference_mode()
def test_adn_expand_rejects_output_aliasing_an_input(output_alias):
    input_values = torch.tensor([5, 7], dtype=torch.int32, device="npu")
    cumulative_counts = torch.tensor([1, 2], dtype=torch.int32, device="npu")
    output = input_values if output_alias == "input_values" else cumulative_counts

    with pytest.raises(RuntimeError, match="out must not alias an input tensor"):
        torch.ops._C_ascend.npu_adn_expand(
            input_values,
            cumulative_counts,
            5,
            17,
            output,
        )


@pytest.mark.parametrize(
    ("replace_from", "replace_to"),
    (
        (INT32_MIN - 1, 0),
        (0, INT32_MAX + 1),
    ),
    ids=("replace-from-underflow", "replace-to-overflow"),
)
@torch.inference_mode()
def test_adn_expand_rejects_out_of_range_attributes(replace_from, replace_to):
    input_values = torch.tensor([5], dtype=torch.int32, device="npu")
    cumulative_counts = torch.tensor([1], dtype=torch.int32, device="npu")
    output = torch.empty((1,), dtype=torch.int32, device="npu")

    with pytest.raises(RuntimeError, match="must fit in int32"):
        torch.ops._C_ascend.npu_adn_expand(
            input_values,
            cumulative_counts,
            replace_from,
            replace_to,
            output,
        )

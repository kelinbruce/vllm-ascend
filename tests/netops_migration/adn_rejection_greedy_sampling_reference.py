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

"""Independent CPU reference for greedy speculative-token rejection."""

import numpy as np
import numpy.typing as npt

PLACEHOLDER_TOKEN_ID = -1
_INT32_MAX = int(np.iinfo(np.int32).max)
_TOKEN_ALIGNMENT = 8


def adn_rejection_greedy_sampling_reference(
    cu_num_draft_tokens: npt.NDArray[np.int32],
    draft_token_ids: npt.NDArray[np.int32],
    target_argmax: npt.NDArray[np.int64],
    bonus_token_ids: npt.NDArray[np.int32],
    is_greedy: npt.NDArray[np.bool_] | None,
    max_spec_len: int,
    output_token_ids: npt.NDArray[np.int32] | None = None,
) -> npt.NDArray[np.int32]:
    """Evaluate the logical greedy-rejection contract on CPU.

    Each greedy request emits target tokens up to and including its first
    draft mismatch. If every draft matches, the request's bonus token follows
    the accepted drafts. Non-greedy rows and all unused columns contain the
    placeholder token ID. A missing ``is_greedy`` means every row is greedy.

    The native adapter may use an eight-element-aligned temporary, but its
    public output has exactly ``max_spec_len + 1`` columns. Supplying
    ``output_token_ids`` models the public mutation alias: the same array is
    returned and only that logical view is written.
    """

    cumulative_counts = np.asarray(cu_num_draft_tokens)
    draft_ids = np.asarray(draft_token_ids)
    target_ids = np.asarray(target_argmax)
    bonus_ids = np.asarray(bonus_token_ids)

    _validate_max_spec_len(max_spec_len)
    if cumulative_counts.ndim != 1:
        raise ValueError("cu_num_draft_tokens must be rank 1")
    if draft_ids.ndim != 1:
        raise ValueError("draft_token_ids must be rank 1")
    if target_ids.ndim != 1:
        raise ValueError("target_argmax must be rank 1")
    if cumulative_counts.dtype != np.dtype(np.int32):
        raise TypeError("cu_num_draft_tokens dtype must be int32")
    if draft_ids.dtype != np.dtype(np.int32):
        raise TypeError("draft_token_ids dtype must be int32")
    if target_ids.dtype != np.dtype(np.int64):
        raise TypeError("target_argmax dtype must be int64")
    if bonus_ids.dtype != np.dtype(np.int32):
        raise TypeError("bonus_token_ids dtype must be int32")

    batch_size = cumulative_counts.size
    if batch_size == 0:
        raise ValueError("at least one request is required")
    if draft_ids.size != target_ids.size:
        raise ValueError("draft_token_ids and target_argmax must have the same length")
    if bonus_ids.shape not in ((batch_size,), (batch_size, 1)):
        raise ValueError("bonus_token_ids must have shape [batch] or [batch, 1]")
    bonus_ids = bonus_ids.reshape(batch_size)

    if is_greedy is None:
        greedy_rows = np.ones(batch_size, dtype=np.bool_)
    else:
        greedy_rows = np.asarray(is_greedy)
        if greedy_rows.ndim != 1 or greedy_rows.shape != (batch_size,):
            raise ValueError("is_greedy must have shape [batch]")
        if greedy_rows.dtype != np.dtype(np.bool_):
            raise TypeError("is_greedy dtype must be bool")

    counts_for_math = cumulative_counts.astype(np.int64, copy=False)
    if np.any(counts_for_math < 0):
        raise ValueError("cu_num_draft_tokens must be nonnegative")
    if np.any(counts_for_math[1:] < counts_for_math[:-1]):
        raise ValueError("cu_num_draft_tokens must be nondecreasing")
    if int(counts_for_math[-1]) != draft_ids.size:
        raise ValueError("the final cumulative count must equal the token count")

    request_starts = np.concatenate((np.zeros(1, dtype=np.int64), counts_for_math[:-1]))
    draft_counts = counts_for_math - request_starts
    if np.any(draft_counts > max_spec_len):
        raise ValueError("each request draft count must not exceed max_spec_len")

    logical_shape = (batch_size, max_spec_len + 1)
    if output_token_ids is None:
        output = np.empty(logical_shape, dtype=np.int32)
    else:
        output = np.asarray(output_token_ids)
        if output.dtype != np.dtype(np.int32):
            raise TypeError("output_token_ids dtype must be int32")
        if output.shape != logical_shape:
            raise ValueError("output_token_ids must have shape [batch, max_spec_len + 1]")
        if not output.flags.c_contiguous:
            raise ValueError("output_token_ids must be C-contiguous")
        if not output.flags.writeable:
            raise ValueError("output_token_ids must be writeable")
        if any(
            np.shares_memory(output, input_array)
            for input_array in (cumulative_counts, draft_ids, target_ids, bonus_ids, greedy_rows)
        ):
            raise ValueError("output_token_ids must not alias an input array")

    # Build the complete result before mutating the caller-owned output. This
    # also gives validation failures all-or-nothing behavior.
    result = np.full(logical_shape, PLACEHOLDER_TOKEN_ID, dtype=np.int32)
    for request_index in range(batch_size):
        if not bool(greedy_rows[request_index]):
            continue

        start = int(request_starts[request_index])
        draft_count = int(draft_counts[request_index])
        for position in range(draft_count):
            token_index = start + position
            target_token = target_ids[token_index : token_index + 1].astype(np.int32, casting="unsafe")[0]
            result[request_index, position] = target_token
            if int(draft_ids[token_index]) != int(target_ids[token_index]):
                break
        else:
            result[request_index, draft_count] = bonus_ids[request_index]

    output[...] = result
    return output


def _validate_max_spec_len(max_spec_len: int) -> None:
    if isinstance(max_spec_len, (bool, np.bool_)) or not isinstance(max_spec_len, (int, np.integer)):
        raise TypeError("max_spec_len must be an integer")
    if max_spec_len < 0 or max_spec_len > _INT32_MAX - _TOKEN_ALIGNMENT:
        raise ValueError("max_spec_len is out of range")

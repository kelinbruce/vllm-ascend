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

"""Independent NumPy reference for random rejection sampling.

The implementation mirrors the public full-vocabulary operator contract, not
the AscendC control flow. It intentionally consumes persisted uniform values;
no random number generator is used while evaluating a fixture.
"""

import numpy as np
import numpy.typing as npt

PLACEHOLDER_TOKEN_ID = -1
MIN_DRAFT_PROBABILITY = np.float32(1e-6)


def adn_rejection_random_sampling_reference(
    cu_num_draft_tokens: npt.NDArray[np.int32],
    draft_token_ids: npt.NDArray[np.int32],
    draft_probs: npt.NDArray[np.float32] | None,
    target_probs: npt.NDArray[np.float32],
    bonus_token_ids: npt.NDArray[np.int32],
    recovered_token_ids: npt.NDArray[np.int32],
    uniform_probs: npt.NDArray[np.float32],
    is_greedy: npt.NDArray[np.bool_],
    output_token_ids: npt.NDArray[np.int32],
    *,
    aligned_len: int,
    vocab_size: int,
) -> npt.NDArray[np.int32]:
    """Return the exact physical output for one persisted sampling case.

    A non-greedy request accepts draft token ``i`` when its draft probability
    is greater than ``1e-6`` and ``target / draft >= uniform``. Missing draft
    probabilities are the supported ngram convention and are treated as one.
    The first rejection emits the persisted recovered token and terminates the
    request. A bonus token is emitted only after all drafts are accepted.

    ``output_token_ids`` is copied before evaluation. This models the mutation
    alias while keeping the CPU reference side-effect free. Non-greedy rows are
    initialized to the placeholder across the complete aligned width; greedy
    rows are deliberately preserved byte-for-byte.
    """

    cumulative = _require_array(cu_num_draft_tokens, "cu_num_draft_tokens", np.int32, 1)
    draft_ids = _require_array(draft_token_ids, "draft_token_ids", np.int32, 1)
    target = _require_array(target_probs, "target_probs", np.float32, 2)
    bonus_ids = _require_array(bonus_token_ids, "bonus_token_ids", np.int32, 1)
    recovered_ids = _require_array(recovered_token_ids, "recovered_token_ids", np.int32, 1)
    uniforms = _require_array(uniform_probs, "uniform_probs", np.float32, 1)
    greedy_mask = _require_array(is_greedy, "is_greedy", np.bool_, 1)
    initial_output = _require_array(output_token_ids, "output_token_ids", np.int32, 2)

    aligned_width = _require_positive_int(aligned_len, "aligned_len")
    vocabulary_size = _require_positive_int(vocab_size, "vocab_size")
    if aligned_width % 8 != 0:
        raise ValueError("aligned_len must be a multiple of 8 for int32 output")

    batch_size = cumulative.size
    if batch_size == 0:
        raise ValueError("cu_num_draft_tokens must not be empty")
    if np.any(cumulative < 0):
        raise ValueError("cu_num_draft_tokens must be nonnegative")
    if np.any(cumulative[1:] < cumulative[:-1]):
        raise ValueError("cu_num_draft_tokens must be nondecreasing")

    num_tokens = draft_ids.size
    if int(cumulative[-1]) != num_tokens:
        raise ValueError("the final cumulative count must equal the number of draft tokens")
    if target.shape != (num_tokens, vocabulary_size):
        raise ValueError("target_probs must have shape [num_tokens, vocab_size]")
    if draft_probs is not None:
        draft = _require_array(draft_probs, "draft_probs", np.float32, 2)
        if draft.shape != (num_tokens, vocabulary_size):
            raise ValueError("draft_probs must have shape [num_tokens, vocab_size]")
    else:
        draft = None

    if recovered_ids.shape != (num_tokens,) or uniforms.shape != (num_tokens,):
        raise ValueError("recovered_token_ids and uniform_probs must match draft_token_ids")
    if bonus_ids.shape != (batch_size,) or greedy_mask.shape != (batch_size,):
        raise ValueError("bonus_token_ids and is_greedy must match the request batch")
    if initial_output.shape != (batch_size, aligned_width):
        raise ValueError("output_token_ids must have shape [batch_size, aligned_len]")

    request_starts = np.concatenate((np.zeros(1, dtype=np.int64), cumulative[:-1].astype(np.int64)))
    request_ends = cumulative.astype(np.int64, copy=False)
    request_lengths = request_ends - request_starts
    if np.any(request_lengths + 1 > aligned_width):
        raise ValueError("aligned_len must hold every request's draft tokens and bonus token")
    if np.any(draft_ids < 0) or np.any(draft_ids >= vocabulary_size):
        raise ValueError("draft_token_ids must be within the vocabulary")

    result = np.array(initial_output, dtype=np.int32, copy=True, order="C")
    for request_index, (start, end) in enumerate(zip(request_starts, request_ends, strict=True)):
        if greedy_mask[request_index]:
            continue

        result[request_index].fill(PLACEHOLDER_TOKEN_ID)
        rejected = False
        for position, flat_index in enumerate(range(int(start), int(end))):
            token_id = int(draft_ids[flat_index])
            draft_probability = np.float32(1.0) if draft is None else draft[flat_index, token_id]
            target_probability = target[flat_index, token_id]
            uniform_probability = uniforms[flat_index]
            accept = bool(
                draft_probability > MIN_DRAFT_PROBABILITY
                and np.float32(target_probability / draft_probability) >= uniform_probability
            )
            if accept:
                result[request_index, position] = token_id
                continue

            result[request_index, position] = recovered_ids[flat_index]
            rejected = True
            break

        if not rejected:
            result[request_index, int(end - start)] = bonus_ids[request_index]

    return result


def _require_array(value, name: str, dtype, rank: int):
    array = np.asarray(value)
    expected_dtype = np.dtype(dtype)
    if array.dtype != expected_dtype:
        raise TypeError(f"{name} dtype must be {expected_dtype.name}")
    if array.ndim != rank:
        raise ValueError(f"{name} must be rank {rank}")
    return array


def _require_positive_int(value: int, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)

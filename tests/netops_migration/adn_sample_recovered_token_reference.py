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

"""Independent CPU reference for ``adn_sample_recovered_token``."""

import numpy as np
import numpy.typing as npt

PLACEHOLDER_TOKEN_ID = -1
RECOVERED_TOKEN_OUTPUT_STRIDE = 16


def adn_sample_recovered_token_reference(
    cu_num_draft_tokens: npt.NDArray[np.int32],
    draft_token_ids: npt.NDArray[np.int32],
    draft_probs: npt.NDArray[np.float32] | None,
    target_probs: npt.NDArray[np.float32],
    q: npt.NDArray[np.float32],
    vocab_size: int,
    max_spec_len: int,
) -> npt.NDArray[np.int32]:
    """Calculate exact recovered-token IDs without Torch or device code.

    ``cu_num_draft_tokens`` stores the inclusive cumulative end for every
    request. Repeated values are valid and represent requests with no draft
    tokens. When ``draft_probs`` is absent, the current draft token is masked
    from the target distribution; a ``-1`` placeholder leaves it unchanged.

    The defined sampling domain uses finite probability values and finite,
    strictly positive exponential-noise values in ``q``. First-index tie
    breaking follows the operator's strict global-max update.
    """

    cumulative_counts = np.asarray(cu_num_draft_tokens)
    draft_ids = np.asarray(draft_token_ids)
    target = np.asarray(target_probs)
    noise = np.asarray(q)
    draft = None if draft_probs is None else np.asarray(draft_probs)

    _validate_contract(
        cumulative_counts,
        draft_ids,
        draft,
        target,
        noise,
        vocab_size,
        max_spec_len,
    )

    num_tokens = draft_ids.size
    if num_tokens == 0:
        return np.empty((0,), dtype=np.int32)

    request_ids = np.searchsorted(cumulative_counts, np.arange(num_tokens, dtype=np.int64), side="right")

    if draft is None:
        probability_mass = target.copy()
        valid_draft_ids = draft_ids != PLACEHOLDER_TOKEN_ID
        token_rows = np.arange(num_tokens, dtype=np.int64)[valid_draft_ids]
        probability_mass[token_rows, draft_ids[valid_draft_ids]] = np.float32(0.0)
    else:
        probability_mass = np.maximum(target - draft, np.float32(0.0))

    scores = probability_mass / noise[request_ids]
    return np.argmax(scores, axis=1).astype(np.int32, copy=False)


def write_recovered_tokens_to_physical_output_reference(
    recovered_token_ids: npt.NDArray[np.int32],
    physical_output: npt.NDArray[np.int32],
) -> npt.NDArray[np.int32]:
    """Return a padded Kernel output with only logical column zero updated.

    The AscendC Kernel writes one int32 per 64-byte row. This helper makes that
    memory contract testable on CPU and treats every other cell as a canary.
    The caller's buffer is never mutated.
    """

    recovered_ids = np.asarray(recovered_token_ids)
    padded_output = np.asarray(physical_output)
    if recovered_ids.ndim != 1 or recovered_ids.dtype != np.dtype(np.int32):
        raise TypeError("recovered_token_ids must be rank-1 int32")
    if padded_output.ndim != 2 or padded_output.dtype != np.dtype(np.int32):
        raise TypeError("physical_output must be rank-2 int32")
    expected_shape = (recovered_ids.size, RECOVERED_TOKEN_OUTPUT_STRIDE)
    if padded_output.shape != expected_shape:
        raise ValueError(f"physical_output must have shape {expected_shape}")

    result = np.array(padded_output, copy=True, order="C")
    result[:, 0] = recovered_ids
    return result


def _validate_contract(
    cumulative_counts: npt.NDArray[np.int32],
    draft_ids: npt.NDArray[np.int32],
    draft: npt.NDArray[np.float32] | None,
    target: npt.NDArray[np.float32],
    noise: npt.NDArray[np.float32],
    vocab_size: int,
    max_spec_len: int,
) -> None:
    if cumulative_counts.ndim != 1 or cumulative_counts.dtype != np.dtype(np.int32):
        raise TypeError("cu_num_draft_tokens must be rank-1 int32")
    if cumulative_counts.size == 0:
        raise ValueError("cu_num_draft_tokens must not be empty")
    if draft_ids.ndim != 1 or draft_ids.dtype != np.dtype(np.int32):
        raise TypeError("draft_token_ids must be rank-1 int32")
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError("vocab_size must be a positive int")
    if type(max_spec_len) is not int or max_spec_len <= 0:
        raise ValueError("max_spec_len must be a positive int")

    num_tokens = draft_ids.size
    batch_size = cumulative_counts.size
    expected_probability_shape = (num_tokens, vocab_size)
    if target.dtype != np.dtype(np.float32) or target.shape != expected_probability_shape:
        raise TypeError(f"target_probs must be float32 with shape {expected_probability_shape}")
    if draft is not None and (draft.dtype != np.dtype(np.float32) or draft.shape != expected_probability_shape):
        raise TypeError(f"draft_probs must be float32 with shape {expected_probability_shape}")
    if noise.dtype != np.dtype(np.float32) or noise.shape != (batch_size, vocab_size):
        raise TypeError(f"q must be float32 with shape {(batch_size, vocab_size)}")

    counts_for_math = cumulative_counts.astype(np.int64, copy=False)
    if np.any(counts_for_math < 0) or np.any(counts_for_math[1:] < counts_for_math[:-1]):
        raise ValueError("cu_num_draft_tokens must be nonnegative and nondecreasing")
    if counts_for_math[-1] != num_tokens:
        raise ValueError("the final cumulative count must equal the token count")
    request_lengths = np.diff(np.concatenate((np.zeros(1, dtype=np.int64), counts_for_math)))
    if np.any(request_lengths > max_spec_len):
        raise ValueError("each request length must be no greater than max_spec_len")

    valid_draft_ids = (draft_ids == PLACEHOLDER_TOKEN_ID) | ((draft_ids >= 0) & (draft_ids < vocab_size))
    if not np.all(valid_draft_ids):
        raise ValueError("draft_token_ids must be -1 or within the vocabulary")
    if not np.all(np.isfinite(target)) or np.any(target < 0):
        raise ValueError("target_probs must contain finite nonnegative values")
    if draft is not None and (not np.all(np.isfinite(draft)) or np.any(draft < 0)):
        raise ValueError("draft_probs must contain finite nonnegative values")
    if not np.all(np.isfinite(noise)) or np.any(noise <= 0):
        raise ValueError("q must contain finite positive values")

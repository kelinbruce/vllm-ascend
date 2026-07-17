/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef ADN_REJECTION_RANDOM_SAMPLING_TORCH_ADPT_H
#define ADN_REJECTION_RANDOM_SAMPLING_TORCH_ADPT_H

#include <cstdint>
#include <limits>

#include <torch/extension.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline at::Tensor& npu_adn_rejection_random_sampling(
    const at::Tensor& cu_num_draft_tokens,
    const at::Tensor& draft_token_ids,
    const c10::optional<at::Tensor>& draft_probs,
    const at::Tensor& target_probs,
    const at::Tensor& bonus_token_ids,
    const at::Tensor& recovered_token_ids,
    const at::Tensor& uniform_probs,
    const at::Tensor& is_greedy,
    int64_t aligned_len,
    int64_t vocab_size,
    at::Tensor& out)
{
    constexpr int64_t token_alignment = 8;
    constexpr int64_t int32_max = std::numeric_limits<int32_t>::max();

    TORCH_CHECK(cu_num_draft_tokens.dim() == 1 && draft_token_ids.dim() == 1 &&
                    recovered_token_ids.dim() == 1 && uniform_probs.dim() == 1,
                "npu_adn_rejection_random_sampling: cumulative counts and token vectors must be rank 1");
    TORCH_CHECK(target_probs.dim() == 2 && out.dim() == 2,
                "npu_adn_rejection_random_sampling: target_probs and out must be rank 2");
    TORCH_CHECK(bonus_token_ids.dim() == 1 ||
                    (bonus_token_ids.dim() == 2 && bonus_token_ids.size(1) == 1),
                "npu_adn_rejection_random_sampling: bonus_token_ids must have shape [batch] or [batch, 1]");
    TORCH_CHECK(is_greedy.dim() == 1,
                "npu_adn_rejection_random_sampling: is_greedy must be rank 1");
    TORCH_CHECK(cu_num_draft_tokens.scalar_type() == at::kInt &&
                    draft_token_ids.scalar_type() == at::kInt &&
                    bonus_token_ids.scalar_type() == at::kInt &&
                    recovered_token_ids.scalar_type() == at::kInt &&
                    out.scalar_type() == at::kInt,
                "npu_adn_rejection_random_sampling: counts, token ids, and output must be int32");
    TORCH_CHECK(target_probs.scalar_type() == at::kFloat &&
                    uniform_probs.scalar_type() == at::kFloat,
                "npu_adn_rejection_random_sampling: target and uniform probabilities must be float32");
    TORCH_CHECK(is_greedy.scalar_type() == at::kBool,
                "npu_adn_rejection_random_sampling: is_greedy must be bool");

    const int64_t batch_size = cu_num_draft_tokens.size(0);
    const int64_t num_tokens = draft_token_ids.size(0);
    TORCH_CHECK(batch_size > 0 && batch_size <= int32_max,
                "npu_adn_rejection_random_sampling: batch size is out of range");
    TORCH_CHECK(num_tokens == recovered_token_ids.size(0) &&
                    num_tokens == uniform_probs.size(0) &&
                    num_tokens == target_probs.size(0),
                "npu_adn_rejection_random_sampling: flattened token counts must match");
    TORCH_CHECK(bonus_token_ids.size(0) == batch_size &&
                    is_greedy.size(0) == batch_size && out.size(0) == batch_size,
                "npu_adn_rejection_random_sampling: batch dimensions must match");
    TORCH_CHECK(vocab_size > 0 && vocab_size <= int32_max &&
                    target_probs.size(1) == vocab_size,
                "npu_adn_rejection_random_sampling: vocab_size or target_probs shape is invalid");
    TORCH_CHECK(aligned_len >= out.size(1) && aligned_len <= int32_max &&
                    aligned_len % token_alignment == 0,
                "npu_adn_rejection_random_sampling: aligned_len must cover out and be a multiple of 8");

    const at::Device device = cu_num_draft_tokens.device();
    TORCH_CHECK(draft_token_ids.device() == device &&
                    target_probs.device() == device && bonus_token_ids.device() == device &&
                    recovered_token_ids.device() == device && uniform_probs.device() == device &&
                    is_greedy.device() == device && out.device() == device,
                "npu_adn_rejection_random_sampling: all tensors must be on the same device");
    TORCH_CHECK(cu_num_draft_tokens.is_contiguous() && draft_token_ids.is_contiguous() &&
                    target_probs.is_contiguous() && bonus_token_ids.is_contiguous() &&
                    recovered_token_ids.is_contiguous() && uniform_probs.is_contiguous() &&
                    is_greedy.is_contiguous() && out.is_contiguous(),
                "npu_adn_rejection_random_sampling: all tensors must be contiguous ND tensors");

    at::Tensor draft_probs_value;
    if (draft_probs.has_value()) {
        TORCH_CHECK(draft_probs->dim() == 2 &&
                        draft_probs->sizes() == target_probs.sizes(),
                    "npu_adn_rejection_random_sampling: draft_probs shape mismatch");
        TORCH_CHECK(draft_probs->scalar_type() == at::kFloat &&
                        draft_probs->device() == device && draft_probs->is_contiguous(),
                    "npu_adn_rejection_random_sampling: draft_probs must be contiguous float32 on the same device");
        draft_probs_value = *draft_probs;
    }

    const at::Tensor bonus_values =
        bonus_token_ids.dim() == 2 ? bonus_token_ids.view({batch_size}) : bonus_token_ids;
    if (out.size(1) == aligned_len) {
        EXEC_NPU_CMD(aclnnAdnRejectionRandomSampling, cu_num_draft_tokens,
                     draft_token_ids, draft_probs_value, target_probs,
                     bonus_values, recovered_token_ids, uniform_probs,
                     is_greedy, aligned_len, vocab_size, out);
        return out;
    }

    // Preserve rows written by the greedy pass. The random Kernel intentionally
    // skips greedy requests, so their logical values must be copied into the
    // private aligned buffer before launch.
    at::Tensor padded_output = at::full(
        {batch_size, aligned_len}, -1, out.options());
    padded_output.narrow(1, 0, out.size(1)).copy_(out);
    EXEC_NPU_CMD(aclnnAdnRejectionRandomSampling, cu_num_draft_tokens,
                 draft_token_ids, draft_probs_value, target_probs,
                 bonus_values, recovered_token_ids, uniform_probs, is_greedy,
                 aligned_len, vocab_size, padded_output);
    out.copy_(padded_output.narrow(1, 0, out.size(1)));
    return out;
}

}  // namespace vllm_ascend

#endif  // ADN_REJECTION_RANDOM_SAMPLING_TORCH_ADPT_H

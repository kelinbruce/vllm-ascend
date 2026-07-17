/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

#ifndef ADN_REJECTION_GREEDY_SAMPLING_TORCH_ADPT_H
#define ADN_REJECTION_GREEDY_SAMPLING_TORCH_ADPT_H

#include <cstdint>
#include <limits>

#include <torch/extension.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline at::Tensor& npu_adn_rejection_greedy_sampling(const at::Tensor& cu_num_draft_tokens,
    const at::Tensor& draft_token_ids, const at::Tensor& target_argmax, const at::Tensor& bonus_token_ids,
    const c10::optional<at::Tensor>& is_greedy, int64_t max_spec_len, at::Tensor& out)
{
    constexpr int64_t token_alignment = 8;
    constexpr int64_t int32_max = std::numeric_limits<int32_t>::max();

    TORCH_CHECK(cu_num_draft_tokens.dim() == 1,
        "npu_adn_rejection_greedy_sampling: cu_num_draft_tokens must be rank 1");
    TORCH_CHECK(draft_token_ids.dim() == 1,
        "npu_adn_rejection_greedy_sampling: draft_token_ids must be rank 1");
    TORCH_CHECK(target_argmax.dim() == 1,
        "npu_adn_rejection_greedy_sampling: target_argmax must be rank 1");
    TORCH_CHECK(bonus_token_ids.dim() == 1 ||
                    (bonus_token_ids.dim() == 2 && bonus_token_ids.size(1) == 1),
        "npu_adn_rejection_greedy_sampling: bonus_token_ids must have shape [batch] or [batch, 1]");
    TORCH_CHECK(out.dim() == 2,
        "npu_adn_rejection_greedy_sampling: out must be rank 2");

    TORCH_CHECK(cu_num_draft_tokens.scalar_type() == at::kInt,
        "npu_adn_rejection_greedy_sampling: cu_num_draft_tokens must be int32");
    TORCH_CHECK(draft_token_ids.scalar_type() == at::kInt,
        "npu_adn_rejection_greedy_sampling: draft_token_ids must be int32");
    TORCH_CHECK(target_argmax.scalar_type() == at::kLong,
        "npu_adn_rejection_greedy_sampling: target_argmax must be int64");
    TORCH_CHECK(bonus_token_ids.scalar_type() == at::kInt,
        "npu_adn_rejection_greedy_sampling: bonus_token_ids must be int32");
    TORCH_CHECK(out.scalar_type() == at::kInt,
        "npu_adn_rejection_greedy_sampling: out must be int32");

    const int64_t batch_size = cu_num_draft_tokens.size(0);
    TORCH_CHECK(batch_size > 0,
        "npu_adn_rejection_greedy_sampling: at least one request is required");
    TORCH_CHECK(batch_size <= int32_max,
        "npu_adn_rejection_greedy_sampling: batch size must fit in int32");
    TORCH_CHECK(draft_token_ids.numel() == target_argmax.numel(),
        "npu_adn_rejection_greedy_sampling: draft_token_ids and target_argmax must have the same length");
    TORCH_CHECK(draft_token_ids.numel() <= int32_max,
        "npu_adn_rejection_greedy_sampling: token count must fit in int32");
    TORCH_CHECK(bonus_token_ids.size(0) == batch_size,
        "npu_adn_rejection_greedy_sampling: bonus_token_ids batch mismatch");
    TORCH_CHECK(max_spec_len >= 0 && max_spec_len <= int32_max - token_alignment,
        "npu_adn_rejection_greedy_sampling: max_spec_len is out of range");

    const int64_t logical_len = max_spec_len + 1;
    const int64_t aligned_len = ((logical_len + token_alignment - 1) / token_alignment) * token_alignment;
    TORCH_CHECK(out.size(0) == batch_size && out.size(1) == logical_len,
        "npu_adn_rejection_greedy_sampling: out must have shape [batch, max_spec_len + 1]");

    at::Tensor greedy_values;
    if (is_greedy.has_value()) {
        TORCH_CHECK(is_greedy->dim() == 1 && is_greedy->size(0) == batch_size,
            "npu_adn_rejection_greedy_sampling: is_greedy must have shape [batch]");
        TORCH_CHECK(is_greedy->scalar_type() == at::kBool,
            "npu_adn_rejection_greedy_sampling: is_greedy must be bool");
        greedy_values = *is_greedy;
    } else {
        greedy_values = at::ones({batch_size}, cu_num_draft_tokens.options().dtype(at::kBool));
    }

    const at::Device device = cu_num_draft_tokens.device();
    TORCH_CHECK(draft_token_ids.device() == device && target_argmax.device() == device &&
                    bonus_token_ids.device() == device && greedy_values.device() == device && out.device() == device,
        "npu_adn_rejection_greedy_sampling: all tensors must be on the same device");
    TORCH_CHECK(cu_num_draft_tokens.is_contiguous() && draft_token_ids.is_contiguous() &&
                    target_argmax.is_contiguous() && bonus_token_ids.is_contiguous() &&
                    greedy_values.is_contiguous() && out.is_contiguous(),
        "npu_adn_rejection_greedy_sampling: all tensors must be contiguous ND tensors");
    TORCH_CHECK(!out.is_alias_of(cu_num_draft_tokens) && !out.is_alias_of(draft_token_ids) &&
                    !out.is_alias_of(target_argmax) && !out.is_alias_of(bonus_token_ids) &&
                    !out.is_alias_of(greedy_values),
        "npu_adn_rejection_greedy_sampling: out must not alias an input tensor");

    const at::Tensor bonus_values = bonus_token_ids.dim() == 2 ? bonus_token_ids.view({batch_size}) : bonus_token_ids;
    if (logical_len == aligned_len) {
        EXEC_NPU_CMD(aclnnAdnRejectionGreedySampling, cu_num_draft_tokens, draft_token_ids,
            target_argmax, bonus_values, greedy_values, max_spec_len, aligned_len, out);
        return out;
    }

    // Keep physical padding private to the adapter. Copying the logical alias
    // into the temporary buffer also preserves it when Device-side cumulative
    // validation rejects the launch before the first write.
    at::Tensor padded_output = at::empty({batch_size, aligned_len}, out.options());
    padded_output.narrow(1, 0, logical_len).copy_(out);
    EXEC_NPU_CMD(aclnnAdnRejectionGreedySampling, cu_num_draft_tokens, draft_token_ids,
        target_argmax, bonus_values, greedy_values, max_spec_len, aligned_len, padded_output);
    out.copy_(padded_output.narrow(1, 0, logical_len));
    return out;
}

}  // namespace vllm_ascend

#endif  // ADN_REJECTION_GREEDY_SAMPLING_TORCH_ADPT_H

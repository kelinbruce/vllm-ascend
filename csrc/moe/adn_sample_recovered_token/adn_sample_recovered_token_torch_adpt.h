/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 */

#ifndef ADN_SAMPLE_RECOVERED_TOKEN_TORCH_ADPT_H
#define ADN_SAMPLE_RECOVERED_TOKEN_TORCH_ADPT_H

#include <cstdint>
#include <limits>

#include <torch/extension.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline at::Tensor& npu_adn_sample_recovered_token(
    const at::Tensor& cu_num_draft_tokens,
    const at::Tensor& draft_token_ids,
    const c10::optional<at::Tensor>& draft_probs,
    const at::Tensor& target_probs,
    const at::Tensor& q,
    int64_t vocab_size,
    int64_t max_spec_len,
    at::Tensor& output_token_ids)
{
    constexpr int64_t output_alignment = 16;
    constexpr int64_t int32_max = std::numeric_limits<int32_t>::max();

    TORCH_CHECK(cu_num_draft_tokens.dim() == 1,
                "npu_adn_sample_recovered_token: cu_num_draft_tokens must be rank 1");
    TORCH_CHECK(draft_token_ids.dim() == 1,
                "npu_adn_sample_recovered_token: draft_token_ids must be rank 1");
    TORCH_CHECK(target_probs.dim() == 2 && q.dim() == 2,
                "npu_adn_sample_recovered_token: target_probs and q must be rank 2");
    TORCH_CHECK(output_token_ids.dim() == 1,
                "npu_adn_sample_recovered_token: output_token_ids must be rank 1");
    TORCH_CHECK(cu_num_draft_tokens.scalar_type() == at::kInt &&
                    draft_token_ids.scalar_type() == at::kInt &&
                    output_token_ids.scalar_type() == at::kInt,
                "npu_adn_sample_recovered_token: cumulative counts, token ids, and output must be int32");
    TORCH_CHECK(target_probs.scalar_type() == at::kFloat &&
                    q.scalar_type() == at::kFloat,
                "npu_adn_sample_recovered_token: target_probs and q must be float32");
    TORCH_CHECK(vocab_size > 0 && vocab_size <= int32_max,
                "npu_adn_sample_recovered_token: vocab_size is out of range");
    TORCH_CHECK(max_spec_len > 0 && max_spec_len <= int32_max,
                "npu_adn_sample_recovered_token: max_spec_len is out of range");
    TORCH_CHECK(target_probs.size(0) == draft_token_ids.size(0) &&
                    target_probs.size(1) == vocab_size,
                "npu_adn_sample_recovered_token: target_probs shape mismatch");
    TORCH_CHECK(q.size(0) == cu_num_draft_tokens.size(0) &&
                    q.size(1) == vocab_size,
                "npu_adn_sample_recovered_token: q shape mismatch");
    TORCH_CHECK(output_token_ids.size(0) == draft_token_ids.size(0),
                "npu_adn_sample_recovered_token: output length must match draft_token_ids");

    const at::Device device = cu_num_draft_tokens.device();
    TORCH_CHECK(draft_token_ids.device() == device &&
                    target_probs.device() == device && q.device() == device &&
                    output_token_ids.device() == device,
                "npu_adn_sample_recovered_token: all tensors must be on the same device");
    TORCH_CHECK(cu_num_draft_tokens.is_contiguous() &&
                    draft_token_ids.is_contiguous() &&
                    target_probs.is_contiguous() && q.is_contiguous() &&
                    output_token_ids.is_contiguous(),
                "npu_adn_sample_recovered_token: all tensors must be contiguous ND tensors");
    TORCH_CHECK(!output_token_ids.is_alias_of(cu_num_draft_tokens) &&
                    !output_token_ids.is_alias_of(draft_token_ids) &&
                    !output_token_ids.is_alias_of(target_probs) &&
                    !output_token_ids.is_alias_of(q),
                "npu_adn_sample_recovered_token: output must not alias an input tensor");

    at::Tensor draft_probs_value;
    if (draft_probs.has_value()) {
        TORCH_CHECK(draft_probs->dim() == 2 &&
                        draft_probs->sizes() == target_probs.sizes(),
                    "npu_adn_sample_recovered_token: draft_probs shape mismatch");
        TORCH_CHECK(draft_probs->scalar_type() == at::kFloat,
                    "npu_adn_sample_recovered_token: draft_probs must be float32");
        TORCH_CHECK(draft_probs->device() == device &&
                        draft_probs->is_contiguous(),
                    "npu_adn_sample_recovered_token: draft_probs must be contiguous and on the same device");
        TORCH_CHECK(!output_token_ids.is_alias_of(*draft_probs),
                    "npu_adn_sample_recovered_token: output must not alias draft_probs");
        draft_probs_value = *draft_probs;
    }

    at::Tensor padded_output = at::empty(
        {output_token_ids.size(0), output_alignment},
        output_token_ids.options());
    EXEC_NPU_CMD(aclnnAdnSampleRecoveredToken, cu_num_draft_tokens,
                 draft_token_ids, draft_probs_value, target_probs, q,
                 vocab_size, max_spec_len, padded_output);
    output_token_ids.copy_(padded_output.select(1, 0));
    return output_token_ids;
}

}  // namespace vllm_ascend

#endif  // ADN_SAMPLE_RECOVERED_TOKEN_TORCH_ADPT_H

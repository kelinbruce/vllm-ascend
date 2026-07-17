/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ADN_EXPAND_TORCH_ADPT_H
#define ADN_EXPAND_TORCH_ADPT_H

#include <cstdint>
#include <limits>

#include <torch/extension.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline at::Tensor& npu_adn_expand(
    const at::Tensor& input_values,
    const at::Tensor& cu_num_tokens,
    int64_t replace_from,
    int64_t replace_to,
    at::Tensor& out)
{
    TORCH_CHECK(input_values.dim() == 1,
                "npu_adn_expand: input_values must be rank 1");
    TORCH_CHECK(cu_num_tokens.dim() == 1,
                "npu_adn_expand: cu_num_tokens must be rank 1");
    TORCH_CHECK(out.dim() == 1,
                "npu_adn_expand: out must be rank 1");
    TORCH_CHECK(input_values.scalar_type() == at::kInt ||
                    input_values.scalar_type() == at::kFloat,
                "npu_adn_expand: input_values must be int32 or float32");
    TORCH_CHECK(cu_num_tokens.scalar_type() == at::kInt,
                "npu_adn_expand: cu_num_tokens must be int32");
    TORCH_CHECK(out.scalar_type() == input_values.scalar_type(),
                "npu_adn_expand: out dtype must match input_values dtype");
    TORCH_CHECK(input_values.size(0) == cu_num_tokens.size(0),
                "npu_adn_expand: input_values and cu_num_tokens must have "
                "the same length");
    TORCH_CHECK(input_values.numel() > 0,
                "npu_adn_expand: at least one request is required");
    TORCH_CHECK(input_values.device() == cu_num_tokens.device() &&
                    input_values.device() == out.device(),
                "npu_adn_expand: all tensors must be on the same device");
    TORCH_CHECK(!out.is_alias_of(input_values) &&
                    !out.is_alias_of(cu_num_tokens),
                "npu_adn_expand: out must not alias an input tensor");
    TORCH_CHECK(input_values.is_contiguous() &&
                    cu_num_tokens.is_contiguous() && out.is_contiguous(),
                "npu_adn_expand: all tensors must be contiguous ND tensors");

    constexpr int64_t int32_min = std::numeric_limits<int32_t>::min();
    constexpr int64_t int32_max = std::numeric_limits<int32_t>::max();
    TORCH_CHECK(input_values.numel() <= int32_max,
                "npu_adn_expand: request count must fit in int32");
    TORCH_CHECK(out.numel() <= int32_max,
                "npu_adn_expand: output length must fit in int32");
    TORCH_CHECK(replace_from >= int32_min && replace_from <= int32_max,
                "npu_adn_expand: replace_from must fit in int32");
    TORCH_CHECK(replace_to >= int32_min && replace_to <= int32_max,
                "npu_adn_expand: replace_to must fit in int32");

    // cu_num_tokens contains device data, so checking its values here would
    // introduce an NPU-to-CPU synchronization. The Device kernel validates
    // cumulative bounds against the logical output length before writing.
    EXEC_NPU_CMD(aclnnAdnExpand, input_values, cu_num_tokens, replace_from,
                 replace_to, out);
    return out;
}

}  // namespace vllm_ascend

#endif  // ADN_EXPAND_TORCH_ADPT_H

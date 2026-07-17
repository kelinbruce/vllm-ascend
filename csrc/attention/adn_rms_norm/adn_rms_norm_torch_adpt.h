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

#ifndef ADN_RMS_NORM_TORCH_ADPT_H
#define ADN_RMS_NORM_TORCH_ADPT_H

#include <cmath>
#include <tuple>

#include <torch/extension.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline std::tuple<at::Tensor, at::Tensor> npu_adn_rms_norm(
    const at::Tensor& x, const at::Tensor& gamma, double epsilon)
{
    TORCH_CHECK(x.dim() >= 1 && x.dim() <= 8,
                "npu_adn_rms_norm: x rank must be between 1 and 8");
    TORCH_CHECK(gamma.dim() >= 1 && gamma.dim() <= 8,
                "npu_adn_rms_norm: gamma rank must be between 1 and 8");
    TORCH_CHECK(gamma.dim() <= x.dim(),
                "npu_adn_rms_norm: gamma rank must not exceed x rank");
    TORCH_CHECK(x.numel() > 0 && gamma.numel() > 0,
                "npu_adn_rms_norm: zero-sized dimensions are not supported");
    TORCH_CHECK(std::isfinite(epsilon) && epsilon >= 0.0,
                "npu_adn_rms_norm: epsilon must be finite and non-negative");

    const int64_t normalized_start = x.dim() - gamma.dim();
    for (int64_t index = 0; index < gamma.dim(); ++index) {
        TORCH_CHECK(gamma.size(index) == x.size(normalized_start + index),
                    "npu_adn_rms_norm: gamma shape must equal the trailing x shape");
    }

    const at::ScalarType x_dtype = x.scalar_type();
    const at::ScalarType gamma_dtype = gamma.scalar_type();
#ifdef ASCEND_PLATFORM_310P
    const bool supported_dtype =
        (x_dtype == at::kHalf && gamma_dtype == at::kHalf) ||
        (x_dtype == at::kFloat && gamma_dtype == at::kFloat);
#else
    const bool supported_dtype =
        (x_dtype == at::kHalf &&
         (gamma_dtype == at::kHalf || gamma_dtype == at::kFloat)) ||
        (x_dtype == at::kBFloat16 &&
         (gamma_dtype == at::kBFloat16 || gamma_dtype == at::kFloat)) ||
        (x_dtype == at::kFloat && gamma_dtype == at::kFloat);
#endif
    TORCH_CHECK(supported_dtype,
                "npu_adn_rms_norm: unsupported x/gamma dtype combination");
    TORCH_CHECK(x.device() == gamma.device(),
                "npu_adn_rms_norm: x and gamma must be on the same device");
    TORCH_CHECK(x.is_contiguous() && gamma.is_contiguous(),
                "npu_adn_rms_norm: x and gamma must be contiguous ND tensors");

    at::SmallVector<c10::SymInt, 8> rstd_shape;
    rstd_shape.reserve(x.dim());
    for (int64_t index = 0; index < normalized_start; ++index) {
        rstd_shape.emplace_back(x.sym_size(index));
    }
    for (int64_t index = normalized_start; index < x.dim(); ++index) {
        rstd_shape.emplace_back(1);
    }

    at::Tensor y = at::empty_symint(x.sym_sizes(), x.options());
    at::Tensor rstd = at::empty_symint(
        c10::SymIntArrayRef(rstd_shape), x.options().dtype(at::kFloat));
    EXEC_NPU_CMD(aclnnAdnRmsNorm, x, gamma, epsilon, y, rstd);
    return std::make_tuple(y, rstd);
}

}  // namespace vllm_ascend

#endif  // ADN_RMS_NORM_TORCH_ADPT_H

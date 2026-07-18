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

#ifndef ADN_QUANT_MATMUL_DEQUANT_TORCH_ADPT_H
#define ADN_QUANT_MATMUL_DEQUANT_TORCH_ADPT_H

#include <string>

#include <torch/extension.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline int64_t adn_quant_matmul_dequant_output_size(
    const at::Tensor& quantized_weight)
{
    if (quantized_weight.dim() == 2) {
        return quantized_weight.size(0);
    }
    TORCH_CHECK(quantized_weight.dim() == 4,
                "npu_adn_quant_matmul_dequant: quantized_weight must be "
                "logical ND [N, K] or physical NZ [K1, N1, 16, 32]");
    TORCH_CHECK(quantized_weight.size(2) == 16 &&
                    quantized_weight.size(3) == 32,
                "npu_adn_quant_matmul_dequant: invalid physical NZ shape");
    return quantized_weight.size(1) * quantized_weight.size(2);
}

inline at::Tensor npu_adn_quant_matmul_dequant(
    const at::Tensor& x,
    const at::Tensor& quantized_weight,
    const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<at::Tensor>& x_scale,
    const c10::optional<at::Tensor>& x_offset,
    const c10::optional<at::Tensor>& smooth_scale,
    c10::string_view quant_mode)
{
    TORCH_CHECK(x.dim() == 2,
                "npu_adn_quant_matmul_dequant: x must have shape [M, K]");
    TORCH_CHECK(x.scalar_type() == at::kHalf,
                "npu_adn_quant_matmul_dequant: x must be float16");
    TORCH_CHECK(quantized_weight.scalar_type() == at::kChar,
                "npu_adn_quant_matmul_dequant: quantized_weight must be int8");
    TORCH_CHECK(weight_scale.dim() == 1 &&
                    weight_scale.scalar_type() == at::kFloat,
                "npu_adn_quant_matmul_dequant: weight_scale must be float32 [N]");
    TORCH_CHECK(x.numel() > 0 && quantized_weight.numel() > 0 &&
                    weight_scale.numel() > 0,
                "npu_adn_quant_matmul_dequant: empty inputs are not supported");

    const int64_t n = adn_quant_matmul_dequant_output_size(quantized_weight);
    const int64_t k = x.size(1);
    TORCH_CHECK(weight_scale.size(0) == n,
                "npu_adn_quant_matmul_dequant: weight_scale length must equal N");
    if (quantized_weight.dim() == 2) {
        TORCH_CHECK(quantized_weight.size(1) == k,
                    "npu_adn_quant_matmul_dequant: x and weight K dimensions must match");
        TORCH_CHECK(n % 16 == 0 && k % 16 == 0,
                    "npu_adn_quant_matmul_dequant: ND weight N and K must be aligned to 16");
    } else {
        const int64_t physical_k =
            quantized_weight.size(0) * quantized_weight.size(3);
        TORCH_CHECK(k <= physical_k && ((k + 31) / 32) * 32 == physical_k,
                    "npu_adn_quant_matmul_dequant: x K does not match the padded NZ weight");
    }

    const std::string quant_mode_string(quant_mode);
    TORCH_CHECK(quant_mode_string == "pertoken" ||
                    quant_mode_string == "pertensor",
                "npu_adn_quant_matmul_dequant: quant_mode must be "
                "'pertoken' or 'pertensor'");
    TORCH_CHECK(!bias.has_value(),
                "npu_adn_quant_matmul_dequant: bias is not supported");
    TORCH_CHECK(!x_offset.has_value(),
                "npu_adn_quant_matmul_dequant: x_offset is not supported");

    if (x_scale.has_value()) {
        TORCH_CHECK(x_scale->scalar_type() == at::kFloat,
                    "npu_adn_quant_matmul_dequant: x_scale must be float32");
        if (quant_mode_string == "pertoken") {
            TORCH_CHECK(x_scale->dim() == 1 && x_scale->size(0) == x.size(0),
                        "npu_adn_quant_matmul_dequant: per-token x_scale must have shape [M]");
        } else {
            TORCH_CHECK((x_scale->dim() == 0) ||
                            (x_scale->dim() == 1 && x_scale->size(0) == 1),
                        "npu_adn_quant_matmul_dequant: per-tensor x_scale must be scalar or [1]");
        }
    } else {
        TORCH_CHECK(quant_mode_string == "pertoken",
                    "npu_adn_quant_matmul_dequant: dynamic quantization only supports per-token mode");
    }

    if (smooth_scale.has_value()) {
        TORCH_CHECK(smooth_scale->scalar_type() == at::kHalf &&
                        smooth_scale->dim() == 1 &&
                        smooth_scale->size(0) == k,
                    "npu_adn_quant_matmul_dequant: smooth_scale must be float16 [K]");
    }

    const at::Device device = x.device();
    TORCH_CHECK(quantized_weight.device() == device &&
                    weight_scale.device() == device &&
                    (!x_scale.has_value() || x_scale->device() == device) &&
                    (!smooth_scale.has_value() ||
                     smooth_scale->device() == device),
                "npu_adn_quant_matmul_dequant: all tensors must be on the same device");
    TORCH_CHECK(quantized_weight.is_contiguous(),
                "npu_adn_quant_matmul_dequant: quantized_weight must be contiguous");

    at::Tensor result = at::empty_symint(
        {x.sym_size(0), c10::SymInt(n)}, x.options());
    char* quant_mode_ptr =
        const_cast<char*>(quant_mode_string.c_str());
    bool transpose_weight = true;
    EXEC_NPU_CMD(aclnnAdnQuantMatmulDequant, x, quantized_weight,
                 weight_scale, bias, x_scale, x_offset, smooth_scale,
                 quant_mode_ptr, transpose_weight, result);
    return result;
}

}  // namespace vllm_ascend

#endif  // ADN_QUANT_MATMUL_DEQUANT_TORCH_ADPT_H

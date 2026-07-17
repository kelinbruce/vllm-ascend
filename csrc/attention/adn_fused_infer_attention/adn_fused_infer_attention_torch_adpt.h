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

#ifndef ADN_FUSED_INFER_ATTENTION_TORCH_ADPT_H
#define ADN_FUSED_INFER_ATTENTION_TORCH_ADPT_H

#include <cmath>
#include <limits>
#include <string>

#include <torch/extension.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {

inline at::Tensor npu_adn_fused_infer_attention(
    const at::Tensor& query,
    at::TensorList key,
    at::TensorList value,
    const c10::optional<at::Tensor>& attn_mask,
    c10::OptionalArrayRef<c10::SymInt> actual_seq_lengths_q,
    c10::OptionalArrayRef<c10::SymInt> actual_seq_lengths_kv,
    const c10::optional<at::Tensor>& dequant_scale1,
    const c10::optional<at::Tensor>& quant_scale1,
    const c10::optional<at::Tensor>& dequant_scale2,
    const c10::optional<at::Tensor>& quant_scale2,
    const c10::optional<at::Tensor>& quant_offset2,
    const c10::optional<at::Tensor>& antiquant_scale,
    const c10::optional<at::Tensor>& antiquant_offset,
    const c10::optional<at::Tensor>& block_table,
    const c10::optional<at::Tensor>& kv_padding_size,
    int64_t num_heads,
    double scale_value,
    c10::string_view input_layout,
    int64_t num_key_value_heads,
    int64_t block_size,
    int64_t inner_precise)
{
    constexpr int64_t max_attr = std::numeric_limits<uint32_t>::max();
    TORCH_CHECK(key.size() == 1 && value.size() == 1,
                "npu_adn_fused_infer_attention: key and value lists must each contain exactly one tensor");
    const at::Tensor& key_cache = key[0];
    const at::Tensor& value_cache = value[0];

    const std::string layout(input_layout);
    TORCH_CHECK(layout == "BSND" || layout == "TND",
                "npu_adn_fused_infer_attention: input_layout must be BSND or TND");
    TORCH_CHECK(query.dim() == (layout == "BSND" ? 4 : 3),
                "npu_adn_fused_infer_attention: query rank does not match input_layout");
    TORCH_CHECK(query.scalar_type() == at::kHalf &&
                    key_cache.scalar_type() == at::kHalf &&
                    value_cache.scalar_type() == at::kHalf,
                "npu_adn_fused_infer_attention: query, key, and value must be float16");
    TORCH_CHECK(query.numel() > 0,
                "npu_adn_fused_infer_attention: empty query is not supported");
    TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
                "npu_adn_fused_infer_attention: key and value caches must be rank 4 NZ tensors");
    TORCH_CHECK(key_cache.sizes() == value_cache.sizes(),
                "npu_adn_fused_infer_attention: key and value cache shapes must match");

    TORCH_CHECK(num_heads > 0 && num_heads <= max_attr,
                "npu_adn_fused_infer_attention: num_heads must be a positive uint32 value");
    TORCH_CHECK(num_key_value_heads > 0 &&
                    num_key_value_heads <= num_heads &&
                    num_key_value_heads <= max_attr &&
                    num_heads % num_key_value_heads == 0,
                "npu_adn_fused_infer_attention: num_key_value_heads must positively divide num_heads");
    TORCH_CHECK(num_heads / num_key_value_heads <= 64,
                "npu_adn_fused_infer_attention: query heads per KV head must not exceed 64");
    TORCH_CHECK(block_size > 0 && block_size <= max_attr &&
                    block_size % 16 == 0,
                "npu_adn_fused_infer_attention: block_size must be positive and divisible by 16");
    TORCH_CHECK(inner_precise == 2,
                "npu_adn_fused_infer_attention: only inner_precise=2 is supported");
    TORCH_CHECK(std::isfinite(scale_value),
                "npu_adn_fused_infer_attention: scale_value must be finite");

    const int64_t head_dim = query.size(query.dim() - 1);
    const int64_t query_heads = query.size(query.dim() - 2);
    TORCH_CHECK(head_dim > 0 && head_dim <= 256,
                "npu_adn_fused_infer_attention: head dimension must be in [1, 256]");
    TORCH_CHECK(query_heads == num_heads,
                "npu_adn_fused_infer_attention: query head dimension must equal num_heads");
    TORCH_CHECK(head_dim <= 16384 / block_size,
                "npu_adn_fused_infer_attention: head_dim * block_size must not exceed 16384");

    TORCH_CHECK(key_cache.size(0) > 0 && key_cache.size(1) > 0 &&
                    key_cache.size(2) == block_size && key_cache.size(3) == 16,
                "npu_adn_fused_infer_attention: invalid physical NZ cache shape");
    TORCH_CHECK(key_cache.size(1) <= std::numeric_limits<int64_t>::max() / 16 &&
                    key_cache.size(1) * 16 == num_key_value_heads * head_dim,
                "npu_adn_fused_infer_attention: NZ cache capacity must equal KV heads times head_dim");

    TORCH_CHECK(actual_seq_lengths_q.has_value() &&
                    actual_seq_lengths_kv.has_value(),
                "npu_adn_fused_infer_attention: query and KV sequence lengths are required");
    const auto query_lengths = actual_seq_lengths_q.value();
    const auto kv_lengths = actual_seq_lengths_kv.value();
    const int64_t batch_size = layout == "BSND"
        ? query.size(0)
        : static_cast<int64_t>(query_lengths.size());
    TORCH_CHECK(batch_size > 0 &&
                    static_cast<int64_t>(query_lengths.size()) == batch_size &&
                    static_cast<int64_t>(kv_lengths.size()) == batch_size,
                "npu_adn_fused_infer_attention: sequence length lists must match the batch size");

    TORCH_CHECK(block_table.has_value(),
                "npu_adn_fused_infer_attention: block_table is required");
    TORCH_CHECK(block_table->dim() == 2 &&
                    block_table->scalar_type() == at::kInt &&
                    block_table->size(0) == batch_size &&
                    block_table->size(1) > 0,
                "npu_adn_fused_infer_attention: block_table must be int32 [batch, max_blocks]");

    TORCH_CHECK(!dequant_scale1.has_value() && !quant_scale1.has_value() &&
                    !dequant_scale2.has_value() && !quant_scale2.has_value() &&
                    !quant_offset2.has_value() && !antiquant_scale.has_value() &&
                    !antiquant_offset.has_value() && !kv_padding_size.has_value(),
                "npu_adn_fused_infer_attention: quantization, antiquantization, and KV padding are unsupported");

    const at::Device device = query.device();
    TORCH_CHECK(key_cache.device() == device && value_cache.device() == device &&
                    block_table->device() == device &&
                    (!attn_mask.has_value() || attn_mask->device() == device),
                "npu_adn_fused_infer_attention: all tensors must be on the same device");
    TORCH_CHECK(query.is_contiguous() && key_cache.is_contiguous() &&
                    value_cache.is_contiguous() && block_table->is_contiguous() &&
                    (!attn_mask.has_value() || attn_mask->is_contiguous()),
                "npu_adn_fused_infer_attention: all tensors must be contiguous");

    if (attn_mask.has_value()) {
        TORCH_CHECK(attn_mask->scalar_type() == at::kHalf && attn_mask->dim() == 2,
                    "npu_adn_fused_infer_attention: compressed attention mask must be rank-2 float16");
        const bool valid_mask =
            (head_dim == 128 && attn_mask->size(0) == 191 && attn_mask->size(1) == 128) ||
            (head_dim == 256 && attn_mask->size(0) == 95 && attn_mask->size(1) == 64);
        TORCH_CHECK(valid_mask,
                    "npu_adn_fused_infer_attention: compressed mask must be [191, 128] for D=128 or [95, 64] for D=256");
    }

    at::Tensor output = at::empty_symint(query.sym_sizes(), query.options());
    const auto query_lengths_i64 = c10::asIntArrayRefUnchecked(query_lengths);
    const auto kv_lengths_i64 = c10::asIntArrayRefUnchecked(kv_lengths);
    const char* layout_ptr = layout.c_str();
    EXEC_NPU_CMD(aclnnAdnFusedInferAttention, query, key, value, attn_mask,
                 query_lengths_i64, kv_lengths_i64, dequant_scale1,
                 quant_scale1, dequant_scale2, quant_scale2, quant_offset2,
                 antiquant_scale, antiquant_offset, block_table,
                 kv_padding_size, num_heads, scale_value, layout_ptr,
                 num_key_value_heads, block_size, inner_precise, output);
    return output;
}

}  // namespace vllm_ascend

#endif  // ADN_FUSED_INFER_ATTENTION_TORCH_ADPT_H

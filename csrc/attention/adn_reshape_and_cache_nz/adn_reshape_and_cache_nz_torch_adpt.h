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

#ifndef VLLM_ASCEND_ADN_RESHAPE_AND_CACHE_NZ_TORCH_ADPT_H
#define VLLM_ASCEND_ADN_RESHAPE_AND_CACHE_NZ_TORCH_ADPT_H

#include <ATen/FunctionalTensorWrapper.h>
#include <torch/extension.h>

#include "aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {
namespace detail {

inline void check_adn_reshape_and_cache_nz_args(
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& slot_mapping)
{
    TORCH_CHECK(key.dim() == 3 && value.dim() == 3,
                "npu_adn_reshape_and_cache_nz: key and value must be rank 3");
    TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
                "npu_adn_reshape_and_cache_nz: key_cache and value_cache must be rank 4");
    TORCH_CHECK(slot_mapping.dim() == 1,
                "npu_adn_reshape_and_cache_nz: slot_mapping must be rank 1");
    TORCH_CHECK(key.scalar_type() == at::kHalf && value.scalar_type() == at::kHalf &&
                    key_cache.scalar_type() == at::kHalf && value_cache.scalar_type() == at::kHalf,
                "npu_adn_reshape_and_cache_nz: key, value, and caches must be float16");
    TORCH_CHECK(slot_mapping.scalar_type() == at::kInt,
                "npu_adn_reshape_and_cache_nz: slot_mapping must be int32");

    const int64_t num_tokens = key.size(0);
    TORCH_CHECK(num_tokens > 0,
                "npu_adn_reshape_and_cache_nz: at least one token is required");
    TORCH_CHECK(value.size(0) == num_tokens && slot_mapping.size(0) == num_tokens,
                "npu_adn_reshape_and_cache_nz: token dimensions must match");
    TORCH_CHECK(key.size(1) == value.size(1),
                "npu_adn_reshape_and_cache_nz: key and value head counts must match");
    TORCH_CHECK(key.size(1) > 0 && key.size(2) > 0 && value.size(2) > 0,
                "npu_adn_reshape_and_cache_nz: head dimensions must be positive");
    TORCH_CHECK(key.size(2) % 16 == 0 && value.size(2) % 16 == 0,
                "npu_adn_reshape_and_cache_nz: key and value head sizes must be multiples of 16");

    TORCH_CHECK(key_cache.size(0) > 0 && value_cache.size(0) > 0 &&
                    key_cache.size(2) > 0 && value_cache.size(2) > 0,
                "npu_adn_reshape_and_cache_nz: cache block dimensions must be positive");
    TORCH_CHECK(key_cache.size(0) == value_cache.size(0) &&
                    key_cache.size(2) == value_cache.size(2),
                "npu_adn_reshape_and_cache_nz: cache block counts and block sizes must match");
    TORCH_CHECK(key_cache.size(3) == 16 && value_cache.size(3) == 16,
                "npu_adn_reshape_and_cache_nz: cache innermost dimensions must be 16");
    TORCH_CHECK(key_cache.size(1) * key_cache.size(3) == key.size(1) * key.size(2),
                "npu_adn_reshape_and_cache_nz: key cache capacity does not match key heads");
    TORCH_CHECK(value_cache.size(1) * value_cache.size(3) == value.size(1) * value.size(2),
                "npu_adn_reshape_and_cache_nz: value cache capacity does not match value heads");

    const at::Device device = key.device();
    TORCH_CHECK(value.device() == device && key_cache.device() == device &&
                    value_cache.device() == device && slot_mapping.device() == device,
                "npu_adn_reshape_and_cache_nz: all tensors must be on the same device");
    TORCH_CHECK(key.is_contiguous() && value.is_contiguous() &&
                    key_cache.is_contiguous() && value_cache.is_contiguous() &&
                    slot_mapping.is_contiguous(),
                "npu_adn_reshape_and_cache_nz: all tensors must be contiguous");
}

}  // namespace detail

inline std::tuple<at::Tensor, at::Tensor> npu_adn_reshape_and_cache_nz(
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& key_cache,
    const at::Tensor& value_cache,
    const at::Tensor& slot_mapping)
{
    detail::check_adn_reshape_and_cache_nz_args(
        key, value, key_cache, value_cache, slot_mapping);

    at::Tensor key_cache_out = key_cache.clone();
    at::Tensor value_cache_out = value_cache.clone();
    EXEC_NPU_CMD(aclnnAdnReshapeAndCacheNz, key, value, key_cache, value_cache,
                 slot_mapping, key_cache_out, value_cache_out);
    return std::make_tuple(key_cache_out, value_cache_out);
}

inline void npu_adn_reshape_and_cache_nz_inplace(
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const at::Tensor& slot_mapping)
{
    detail::check_adn_reshape_and_cache_nz_args(
        key, value, key_cache, value_cache, slot_mapping);

    EXEC_NPU_CMD(aclnnAdnReshapeAndCacheNz, key, value, key_cache, value_cache,
                 slot_mapping, key_cache, value_cache);
}

namespace functionalization {

inline at::Tensor unwrap_functional_tensor(const at::Tensor& tensor)
{
    if (!at::functionalization::impl::isFunctionalTensor(tensor)) {
        return tensor;
    }
    at::functionalization::impl::sync(tensor);
    return at::functionalization::impl::from_functional_tensor(tensor);
}

inline void npu_adn_reshape_and_cache_nz_inplace(
    c10::DispatchKeySet,
    const at::Tensor& key,
    const at::Tensor& value,
    at::Tensor& key_cache,
    at::Tensor& value_cache,
    const at::Tensor& slot_mapping)
{
    const bool key_cache_is_functional =
        at::functionalization::impl::isFunctionalTensor(key_cache);
    const bool value_cache_is_functional =
        at::functionalization::impl::isFunctionalTensor(value_cache);
    TORCH_CHECK(key_cache_is_functional == value_cache_is_functional,
                "npu_adn_reshape_and_cache_nz_inplace: both caches must have the same functionalization state");

    const at::Tensor key_unwrapped = unwrap_functional_tensor(key);
    const at::Tensor value_unwrapped = unwrap_functional_tensor(value);
    at::Tensor key_cache_unwrapped = unwrap_functional_tensor(key_cache);
    at::Tensor value_cache_unwrapped = unwrap_functional_tensor(value_cache);
    const at::Tensor slot_mapping_unwrapped = unwrap_functional_tensor(slot_mapping);

    if (!key_cache_is_functional) {
        TORCH_CHECK(!at::functionalization::impl::isFunctionalTensor(key) &&
                        !at::functionalization::impl::isFunctionalTensor(value) &&
                        !at::functionalization::impl::isFunctionalTensor(slot_mapping),
                    "npu_adn_reshape_and_cache_nz_inplace: cannot mutate non-functional caches with functional inputs");
        at::AutoDispatchSkipFunctionalize guard;
        vllm_ascend::npu_adn_reshape_and_cache_nz_inplace(
            key_unwrapped, value_unwrapped, key_cache_unwrapped,
            value_cache_unwrapped, slot_mapping_unwrapped);
        return;
    }

    at::Tensor key_cache_updated;
    at::Tensor value_cache_updated;
    {
        at::AutoDispatchSkipFunctionalize guard;
        std::tie(key_cache_updated, value_cache_updated) =
            vllm_ascend::npu_adn_reshape_and_cache_nz(
                key_unwrapped, value_unwrapped, key_cache_unwrapped,
                value_cache_unwrapped, slot_mapping_unwrapped);
    }
    at::functionalization::impl::replace_(key_cache, key_cache_updated);
    at::functionalization::impl::replace_(value_cache, value_cache_updated);
    at::functionalization::impl::commit_update(key_cache);
    at::functionalization::impl::commit_update(value_cache);
    at::functionalization::impl::sync(key_cache);
    at::functionalization::impl::sync(value_cache);
}

}  // namespace functionalization
}  // namespace vllm_ascend

#endif  // VLLM_ASCEND_ADN_RESHAPE_AND_CACHE_NZ_TORCH_ADPT_H

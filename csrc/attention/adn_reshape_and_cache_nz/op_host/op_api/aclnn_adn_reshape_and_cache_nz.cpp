/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

/*!
 * \file aclnn_adn_reshape_and_cache_nz.cpp
 * \brief
 */

#include "aclnn_adn_reshape_and_cache_nz.h"
#include "adn_reshape_and_cache_nz.h"

#include <cstdint>
#include <map>
#include <vector>

#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/transpose.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/make_op_executor.h"
#include "opdev/tensor_view_utils.h"
using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {
static constexpr uint64_t IDX_0 = 0;
static constexpr uint64_t IDX_1 = 1;
static constexpr uint64_t IDX_2 = 2;
static constexpr uint64_t IDX_3 = 3;
static constexpr uint64_t IDX_4 = 4;
static constexpr uint64_t CACHE_DIMNUM = 4;
static constexpr uint64_t KV_DIMNUM = 3;
static constexpr uint64_t SLOT_DIMNUM = 1;
static constexpr int64_t NZ_INNER_DIM = 16;

static const inline std::vector<DataType>& GetSupportDtypeList(SocVersion socVersion)
{
  static const std::vector<DataType> emptyDtypes = {};
  static const std::map<SocVersion, std::vector<DataType>> dataTypeSupportedMap = {
    { SocVersion::ASCEND310P, {
      DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_FLOAT16, DataType::DT_INT32}},
  };

    auto found = dataTypeSupportedMap.find(socVersion);
    if (found == dataTypeSupportedMap.end()) {
        return emptyDtypes;
    }

    return found->second;
}

static aclnnStatus CheckParamsNullOrNot(
    const aclTensor* keyIn, const aclTensor* valueIn, const aclTensor* keyCacheIn,
    const aclTensor* valueCacheIn, const aclTensor* slotMapping,
    const aclTensor* keyCacheOutOut, const aclTensor* valueCacheOutOut)
{
    OP_CHECK_NULL(keyIn, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(valueIn, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(keyCacheIn, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(valueCacheIn, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(slotMapping, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(keyCacheOutOut, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(valueCacheOutOut, return ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParamsDateType(
    const aclTensor* keyIn, const aclTensor* valueIn, const aclTensor* keyCacheIn,
    const aclTensor* valueCacheIn, const aclTensor* slotMapping,
    const aclTensor* keyCacheOutOut, const aclTensor* valueCacheOutOut)
{
    auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
    const auto& DTYPE_SUPPORT_LIST_CURRENT = GetSupportDtypeList(socVersion);
    if (DTYPE_SUPPORT_LIST_CURRENT.size() == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "support for %s is not implemented", op::ToString(socVersion).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 检查out的数据类型是否在支持列表内
    OP_CHECK_DTYPE_NOT_MATCH(keyIn, DTYPE_SUPPORT_LIST_CURRENT[IDX_0], return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(valueIn, DTYPE_SUPPORT_LIST_CURRENT[IDX_1], return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(keyCacheIn, DTYPE_SUPPORT_LIST_CURRENT[IDX_2], return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(valueCacheIn, DTYPE_SUPPORT_LIST_CURRENT[IDX_3], return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(slotMapping, DTYPE_SUPPORT_LIST_CURRENT[IDX_4], return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK_DTYPE_NOT_SAME(keyCacheOutOut, keyCacheIn, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SAME(valueCacheOutOut, valueCacheIn, return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

inline int64_t CeilDiv(int64_t x, int64_t y)
{
    if (y == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The y is zero");
        return INT64_MIN;
    }
    return (x + y - 1) / y;
}

static bool HaveSameShape(const aclTensor* lhs, const aclTensor* rhs)
{
    const auto& lhsShape = lhs->GetViewShape();
    const auto& rhsShape = rhs->GetViewShape();
    if (lhsShape.GetDimNum() != rhsShape.GetDimNum()) {
        return false;
    }
    for (uint64_t index = 0; index < lhsShape.GetDimNum(); ++index) {
        if (lhsShape.GetDim(index) != rhsShape.GetDim(index)) {
            return false;
        }
    }
    return true;
}

static aclnnStatus CheckParamsShape(const aclTensor* keyIn, const aclTensor* valueIn,
    const aclTensor* keyCacheIn, const aclTensor* valueCacheIn, const aclTensor* slotMapping,
    const aclTensor* keyCacheOut, const aclTensor* valueCacheOut)
{
    const auto& keyShape = keyIn->GetViewShape();
    const auto& valueShape = valueIn->GetViewShape();
    const auto& keyCacheShape = keyCacheIn->GetViewShape();
    const auto& valueCacheShape = valueCacheIn->GetViewShape();
    const auto& slotShape = slotMapping->GetViewShape();
    if (keyShape.GetDimNum() != KV_DIMNUM || valueShape.GetDimNum() != KV_DIMNUM ||
        keyCacheShape.GetDimNum() != CACHE_DIMNUM || valueCacheShape.GetDimNum() != CACHE_DIMNUM ||
        slotShape.GetDimNum() != SLOT_DIMNUM) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "key/value must be rank 3, caches rank 4, and slot_mapping rank 1");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (keyShape.GetDim(IDX_0) <= 0 || keyShape.GetDim(IDX_0) != valueShape.GetDim(IDX_0) ||
        keyShape.GetDim(IDX_0) != slotShape.GetDim(IDX_0) ||
        keyShape.GetDim(IDX_1) != valueShape.GetDim(IDX_1)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "token or head dimensions do not match");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (keyCacheShape.GetDim(IDX_0) <= 0 || keyCacheShape.GetDim(IDX_2) <= 0 ||
        keyCacheShape.GetDim(IDX_0) != valueCacheShape.GetDim(IDX_0) ||
        keyCacheShape.GetDim(IDX_2) != valueCacheShape.GetDim(IDX_2) ||
        keyCacheShape.GetDim(IDX_3) != NZ_INNER_DIM ||
        valueCacheShape.GetDim(IDX_3) != NZ_INNER_DIM) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cache block geometry is invalid");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (keyCacheShape.GetDim(IDX_1) * NZ_INNER_DIM !=
            keyShape.GetDim(IDX_1) * keyShape.GetDim(IDX_2) ||
        valueCacheShape.GetDim(IDX_1) * NZ_INNER_DIM !=
            valueShape.GetDim(IDX_1) * valueShape.GetDim(IDX_2) ||
        !HaveSameShape(keyCacheIn, keyCacheOut) || !HaveSameShape(valueCacheIn, valueCacheOut)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cache shape does not match key/value or output");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

}

aclnnStatus aclnnAdnReshapeAndCacheNzGetWorkspaceSize(const aclTensor *keyIn, const aclTensor *valueIn,
    aclTensor *keyCacheIn, aclTensor *valueCacheIn, const aclTensor *slotMapping, aclTensor *keyCacheOutOut,
    aclTensor *valueCacheOutOut, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnAdnReshapeAndCacheNz, DFX_IN(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping),
        DFX_OUT(keyCacheOutOut, valueCacheOutOut));
    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    auto ret = CheckParamsNullOrNot(keyIn, valueIn, keyCacheIn,
        valueCacheIn, slotMapping, keyCacheOutOut, valueCacheOutOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckParamsDateType(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping, keyCacheOutOut, valueCacheOutOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    ret = CheckParamsShape(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping,
        keyCacheOutOut, valueCacheOutOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // AdnQuantMatmulDequant算子的空tensor在kernel中支持，对标竞品根据算子实际情况补充
    if (keyIn->IsEmpty() || valueIn->IsEmpty() || keyCacheIn->IsEmpty() ||
        valueCacheIn->IsEmpty() || slotMapping->IsEmpty()) {
        // 根据实际支持情况补充
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 将输入转换成连续的tensor
    auto keyInContiguous = l0op::Contiguous(keyIn, uniqueExecutor.get());
    auto valueInContiguous = l0op::Contiguous(valueIn, uniqueExecutor.get());
    auto keyCacheInContiguous = l0op::Contiguous(keyCacheIn, uniqueExecutor.get());

    auto valueCacheInContiguous = l0op::Contiguous(valueCacheIn, uniqueExecutor.get());
    auto slotMappingContiguous = l0op::Contiguous(slotMapping, uniqueExecutor.get());
    if (!IsContiguous(keyCacheOutOut) || !IsContiguous(valueCacheOutOut)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "key and value cache outputs must be contiguous, please check");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto keyCacheOutOut_ = uniqueExecutor.get()->CreateView(keyCacheOutOut,
        keyCacheOutOut->GetViewShape(), keyCacheOutOut->GetViewOffset());
        keyCacheOutOut_->SetStorageShape(keyCacheOutOut->GetViewShape());
        keyCacheOutOut = keyCacheOutOut_;

    auto valueCacheOutOut_ = uniqueExecutor.get()->CreateView(valueCacheOutOut,
        valueCacheOutOut->GetViewShape(), valueCacheOutOut->GetViewOffset());
        valueCacheOutOut_->SetStorageShape(valueCacheOutOut->GetViewShape());
        valueCacheOutOut = valueCacheOutOut_;

    auto ReshapeAndCacheRet = l0op::AdnReshapeAndCacheNz(keyInContiguous, valueInContiguous,
        keyCacheInContiguous, valueCacheInContiguous, slotMappingContiguous,
        keyCacheOutOut, valueCacheOutOut, uniqueExecutor.get());
    CHECK_RET(std::get<0>(ReshapeAndCacheRet) != nullptr && std::get<1>(ReshapeAndCacheRet) != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAdnReshapeAndCacheNz(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAdnReshapeAndCacheNz);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}


#ifdef __cplusplus
}
#endif

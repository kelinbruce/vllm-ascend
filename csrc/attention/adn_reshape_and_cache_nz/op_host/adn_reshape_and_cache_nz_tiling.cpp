/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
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
 * \file adn_reshape_and_cache_nz_tiling.cc
 * \brief
 */
#include "reshape_and_cache_common.h"
#include "tiling/tiling_base.h"

namespace optiling {

ge::graphStatus AdnReshapeAndCacheNzTiling::DoOpTiling()
{
    const auto* valueShapeInfo = context_->GetInputShape(DIM_1);
    const auto* keyCacheShapeInfo = context_->GetInputShape(DIM_2);
    const auto* valueCacheShapeInfo = context_->GetInputShape(DIM_3);
    const auto* slotShapeInfo = context_->GetInputShape(DIM_4);
    OPS_ERR_IF(valueShapeInfo == nullptr || keyCacheShapeInfo == nullptr ||
                   valueCacheShapeInfo == nullptr || slotShapeInfo == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "Required input shape is null."),
        return ge::GRAPH_FAILED);

    const gert::Shape& valueShape = valueShapeInfo->GetOriginShape();
    const gert::Shape& keyCacheShape = keyCacheShapeInfo->GetOriginShape();
    const gert::Shape& valueCacheShape = valueCacheShapeInfo->GetOriginShape();
    const gert::Shape& slotShape = slotShapeInfo->GetOriginShape();
    OPS_ERR_IF(valueShape.GetDimNum() != 3 || keyCacheShape.GetDimNum() != 4 ||
                   valueCacheShape.GetDimNum() != 4 || slotShape.GetDimNum() != 1,
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
            "value must be rank 3, caches rank 4, and slot_mapping rank 1."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(valueShape.GetDim(DIM_0) != params.numTokens ||
                   slotShape.GetDim(DIM_0) != params.numTokens ||
                   valueShape.GetDim(DIM_1) != params.numHeads,
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "Token or head dimensions do not match."),
        return ge::GRAPH_FAILED);

    const int64_t headSizeV = valueShape.GetDim(DIM_2);
    const int64_t numBlocks = keyCacheShape.GetDim(DIM_0);
    const int64_t blockSize = keyCacheShape.GetDim(DIM_2);
    OPS_ERR_IF(headSizeV <= 0 || numBlocks <= 0 || blockSize <= 0 ||
                   headSizeV > std::numeric_limits<uint32_t>::max() ||
                   numBlocks > std::numeric_limits<uint32_t>::max() ||
                   blockSize > std::numeric_limits<uint32_t>::max(),
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "Cache and value dimensions are invalid."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(valueCacheShape.GetDim(DIM_0) != numBlocks ||
                   valueCacheShape.GetDim(DIM_2) != blockSize ||
                   keyCacheShape.GetDim(DIM_3) != 16 || valueCacheShape.GetDim(DIM_3) != 16,
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(),
            "Caches must share block geometry and have innermost dimension 16."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(keyCacheShape.GetDim(DIM_1) * keyCacheShape.GetDim(DIM_3) !=
                       static_cast<int64_t>(params.numHeads) * params.headSizeK ||
                   valueCacheShape.GetDim(DIM_1) * valueCacheShape.GetDim(DIM_3) !=
                       static_cast<int64_t>(params.numHeads) * headSizeV,
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "Cache capacity does not match key/value heads."),
        return ge::GRAPH_FAILED);

    const size_t keyStorageRank = keyCacheShapeInfo->GetStorageShape().GetDimNum();
    const size_t valueStorageRank = valueCacheShapeInfo->GetStorageShape().GetDimNum();
    OPS_ERR_IF((keyStorageRank != 4 && keyStorageRank != 6) ||
                   (valueStorageRank != 4 && valueStorageRank != 6),
        OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "Caches must use 4D ND or 6D FRACTAL_NZ storage."),
        return ge::GRAPH_FAILED);

    params.headSizeV = static_cast<uint32_t>(headSizeV);
    params.blockSize = static_cast<uint32_t>(blockSize);
    params.numBlocks = static_cast<uint32_t>(numBlocks);
    const uint32_t typeByteV = params.typeByte;
    const bool isAlign = ((params.headSizeK * params.typeByte) % ALIGN == 0 &&
                          (params.headSizeV * typeByteV) % ALIGN == 0);
    OPS_ERR_IF(
        (!isAlign), OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "headSize should be align to 32."),
        return ge::GRAPH_FAILED);
    uint64_t ubSize = params.ubSizes;
    if (socVersion_ != platform_ascendc::SocVersion::ASCEND910B) {
        OPS_ERR_IF(ubSize <= static_cast<uint64_t>(UB_SLOT_MAPPING_SIZE),
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "UB is too small for slot mapping."),
            return ge::GRAPH_FAILED);
        ubSize = ubSize - UB_SLOT_MAPPING_SIZE;
    }
    const uint64_t keyBytes = static_cast<uint64_t>(params.numHeads) * params.headSizeK * params.typeByte;
    const uint64_t valueBytes = static_cast<uint64_t>(params.numHeads) * params.headSizeV * typeByteV;
    const bool isSmall = keyBytes + valueBytes <= ubSize;
    uint32_t tilingKey = 0;
    if (params.numTokens < SMALL_SHAPE && isSmall) {
        tilingKey = TILING_ID_DTYPE * params.typeByte + TILING_ID_MODE * static_cast<uint32_t>(RESHAPE_AND_CACHE_NZ);
    } else {
        tilingKey = TILING_ID_DTYPE * params.typeByte
            + TILING_ID_MODE * static_cast<uint32_t>(RESHAPE_AND_CACHE_NZ) + TILING_ID_MLA_FULL;
    }
    params.coreNum = params.numTokens < params.coreNum ? params.numTokens : params.coreNum;
    params.tilingKey = tilingKey;
    return ge::GRAPH_SUCCESS;
}


ASCENDC_EXTERN_C ge::graphStatus Tiling4AdnReshapeAndCache(gert::TilingContext* context)
{
    AdnReshapeAndCacheNzTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepare4AdnReshapeAndCache(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<Tiling4AdnReshapeAndCacheCompileInfo>();
    OPS_ERR_IF(compileInfo == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "GetCompiledInfo is nullptr."), return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OPS_ERR_IF(platformInfo == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNum();
    OPS_ERR_IF(
        compileInfo->coreNum <= 0,
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "Failed to get core num."),
        return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = ubSizePlatForm;
    OPS_ERR_IF(
        compileInfo->ubSizePlatForm <= 0,
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "Failed to get ub size."),
        return ge::GRAPH_FAILED);
    compileInfo->sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    compileInfo->socVersion = ascendcPlatform.GetSocVersion();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AdnReshapeAndCacheNz).Tiling(
    Tiling4AdnReshapeAndCache).TilingParse<Tiling4AdnReshapeAndCacheCompileInfo>(TilingPrepare4AdnReshapeAndCache);

} // namespace optiling

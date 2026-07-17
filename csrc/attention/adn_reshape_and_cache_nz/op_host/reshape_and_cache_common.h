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
 * \file reshape_and_cache_common.h
 * \brief
 */
#ifndef ASCEND_OPS_RESHAPE_AND_CACHE_COMMON_H
#define ASCEND_OPS_RESHAPE_AND_CACHE_COMMON_H

#include <climits>
#include <cstdint>
#include <limits>
#include "register/tilingdata_base.h"

#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"

#ifdef ASCENDC_OP_TEST
#else
#include "platform/platform_infos_def.h"
#endif

#include "error/ops_error.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ReshapeAndCacheTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numTokens);
    TILING_DATA_FIELD_DEF(uint32_t, numHeads);
    TILING_DATA_FIELD_DEF(uint32_t, headSizeK);
    TILING_DATA_FIELD_DEF(uint32_t, headSizeV);
    TILING_DATA_FIELD_DEF(uint32_t, blockSize);
    TILING_DATA_FIELD_DEF(uint32_t, numBlocks);
    TILING_DATA_FIELD_DEF(uint32_t, typeByte);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdnReshapeAndCacheNz, ReshapeAndCacheTilingData)


struct Tiling4AdnReshapeAndCacheCompileInfo {
    uint32_t coreNum{0};
    uint64_t ubSizePlatForm{0};
    uint32_t sysWorkspaceSize{0};
    platform_ascendc::SocVersion socVersion{platform_ascendc::SocVersion::ASCEND310P};
};
template <typename T>
inline T* GetCompileInfoPtr(gert::TilingParseContext* context) {
    return context->GetCompiledInfo<T>();
}

constexpr uint32_t DIM_0 = 0;
constexpr uint32_t DIM_1 = 1;
constexpr uint32_t DIM_2 = 2;
constexpr uint32_t DIM_3 = 3;
constexpr uint32_t DIM_4 = 4;
constexpr uint32_t TILING_ID_DTYPE = 100000000;
constexpr uint32_t TILING_ID_MODE = 10000000;
constexpr uint32_t TILING_ID_MLA_FULL = 2000000;
constexpr uint32_t SMALL_SHAPE = 1000;
constexpr uint32_t ALIGN = 32;
constexpr int32_t UB_SLOT_MAPPING_SIZE = 128 * 1024;

constexpr uint32_t RESHAPE_AND_CACHE_NZ = 1;

struct ReshapeAndCacheParams {
    uint32_t numTokens{0};
    uint32_t numHeads{0};
    uint32_t headSizeK{0};
    uint32_t headSizeV{0};
    uint32_t blockSize{0};
    uint32_t numBlocks{0};
    uint32_t typeByte{0};
    uint32_t tilingKey{0};
    uint64_t workspaceSize{0};
    uint64_t sysWorkspaceSize{0};
    uint32_t coreNum{0};
    uint64_t ubSizes{0};
};

class ReshapeAndCacheCommonTiling {
public:
    explicit ReshapeAndCacheCommonTiling(gert::TilingContext* context) : context_(context) {};
    virtual ~ReshapeAndCacheCommonTiling() = default;

    ge::graphStatus GetPlatformInfo()
    {
        auto compileInfoPtr = reinterpret_cast<
            const Tiling4AdnReshapeAndCacheCompileInfo*>(context_->GetCompileInfo());
        OPS_ERR_IF(compileInfoPtr == nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "GetCompiledInfo is nullptr."),
            return ge::GRAPH_FAILED);
        params.coreNum = compileInfoPtr->coreNum;
        params.sysWorkspaceSize = compileInfoPtr->sysWorkspaceSize;
        params.ubSizes= compileInfoPtr->ubSizePlatForm;
        socVersion_ = compileInfoPtr->socVersion;

        OPS_ERR_IF(params.coreNum == 0 || params.ubSizes == 0,
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "Invalid platform core or UB size."),
            return ge::GRAPH_FAILED);

        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoCommonTiling()
    {
        const auto* kShape = context_->GetInputShape(DIM_0);
        if (kShape == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const gert::Shape& keyShape = kShape->GetOriginShape();
        OPS_ERR_IF(keyShape.GetDimNum() != 3,
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "key must be rank 3."),
            return ge::GRAPH_FAILED);

        const int64_t numTokens = keyShape.GetDim(DIM_0);
        const int64_t numHeads = keyShape.GetDim(DIM_1);
        const int64_t headSizeK = keyShape.GetDim(DIM_2);
        constexpr int64_t uint32Max = std::numeric_limits<uint32_t>::max();
        OPS_ERR_IF(numTokens <= 0 || numTokens > uint32Max ||
                       numHeads <= 0 || numHeads > uint32Max ||
                       headSizeK <= 0 || headSizeK > uint32Max,
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "key dimensions must be resolved positive uint32 values."),
            return ge::GRAPH_FAILED);

        params.numTokens = static_cast<uint32_t>(numTokens);
        params.numHeads = static_cast<uint32_t>(numHeads);
        params.headSizeK = static_cast<uint32_t>(headSizeK);

        const auto* keyDesc = context_->GetInputDesc(DIM_0);
        OPS_ERR_IF(keyDesc == nullptr || keyDesc->GetDataType() != ge::DataType::DT_FLOAT16,
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "key must be float16."),
            return ge::GRAPH_FAILED);
        params.typeByte = sizeof(uint16_t);

        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoTiling()
    {
        auto ret = GetPlatformInfo();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = DoCommonTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = DoOpTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        ret = SetTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus SetTiling()
    {
        tilingData_.set_numTokens(params.numTokens);
        tilingData_.set_numHeads(params.numHeads);
        tilingData_.set_headSizeK(params.headSizeK);
        tilingData_.set_headSizeV(params.headSizeV);
        tilingData_.set_blockSize(params.blockSize);
        tilingData_.set_numBlocks(params.numBlocks);
        tilingData_.set_typeByte(params.typeByte);
        size_t* workspaceSize = context_->GetWorkspaceSizes(1);
        OPS_ERR_IF(
            workspaceSize == nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "workSpaceSize is nullptr."),
            return ge::GRAPH_FAILED);
        *workspaceSize = params.workspaceSize + params.sysWorkspaceSize;
        context_->SetTilingKey(params.tilingKey);
        context_->SetBlockDim(params.coreNum);
        auto* rawTilingData = context_->GetRawTilingData();
        OPS_ERR_IF(rawTilingData == nullptr || rawTilingData->GetCapacity() < tilingData_.GetDataSize(),
            OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "Tiling buffer is null or too small."),
            return ge::GRAPH_FAILED);
        tilingData_.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
        rawTilingData->SetDataSize(tilingData_.GetDataSize());
        return ge::GRAPH_SUCCESS;
    }

    virtual ge::graphStatus DoOpTiling() {return ge::GRAPH_SUCCESS;};
protected:
    gert::TilingContext *context_ = nullptr;
    ReshapeAndCacheParams params;
    ReshapeAndCacheTilingData tilingData_;
    platform_ascendc::SocVersion socVersion_ = platform_ascendc::SocVersion::ASCEND310P;
};

class AdnReshapeAndCacheNzTiling : public ReshapeAndCacheCommonTiling {
public:
    explicit AdnReshapeAndCacheNzTiling(gert::TilingContext* context) : ReshapeAndCacheCommonTiling(context) {};
    ~AdnReshapeAndCacheNzTiling() override {};

private:
    ge::graphStatus DoOpTiling() override;
};

}
#endif // ASCEND_OPS_RESHAPE_AND_CACHE_COMMON_H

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
 * \file rms_norm_tiling.cpp
 * \brief RmsNorm tiling file
 */
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>
#include "error/ops_error.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/tiling_base.h"
#include "tiling_base/error_log.h"
#include "adn_rms_norm_tiling.h"

namespace optiling {
namespace {
constexpr uint32_t DTYPE_KEY_FP16 = 1;
constexpr uint32_t DTYPE_KEY_FP32 = 2;
constexpr uint32_t DTYPE_KEY_BF16 = 3;
constexpr uint32_t UB_FACTOR_B16 = 12288;
constexpr uint32_t UB_FACTOR_B32 = 10240;
constexpr uint32_t BLOCK_ALIGN_NUM = 16;
constexpr uint32_t FLOAT_BLOCK_ALIGN_NUM = 8;
constexpr uint32_t FLOAT_PER_REAPEAT = 64;
constexpr uint32_t BYTE_SIZE_2_BLOCK_ALIGN_NUM = 16;
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t GAMMA_INDEX = 1;
constexpr uint32_t FLOAT_BYTE_SIZE = 4;
constexpr uint32_t B16_BYTE_SIZE = 2;
constexpr uint32_t UB_USED = 1024;
constexpr uint32_t DTYPE_WEIGHT = 10;
constexpr uint32_t SMALL_REDUCE_NUM = 2000;
constexpr uint32_t MODE_NORMAL = 0;
constexpr uint32_t MODE_SPLIT_D = 1;
constexpr uint32_t MODE_MERGE_N = 2;
constexpr uint32_t MODE_SINGLE_ROW = 3;
constexpr size_t MAX_DIM_NUM = 8;
constexpr size_t MIN_DIM_X = 1;
constexpr size_t MIN_DIM_GAMMA = 1;

template <typename T>
static auto CeilDiv(T x, T y) -> T
{
    return y == 0 ? x : (x + y - 1) / y;
}

void SetByDtype(ge::DataType dataType, uint32_t& dtypeKey, uint32_t& dataPerBlock)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            dtypeKey = DTYPE_KEY_FP16;
            dataPerBlock = BYTE_SIZE_2_BLOCK_ALIGN_NUM;
            break;
        case ge::DT_BF16:
            dtypeKey = DTYPE_KEY_BF16;
            dataPerBlock = BYTE_SIZE_2_BLOCK_ALIGN_NUM;
            break;
        default:
            dtypeKey = DTYPE_KEY_FP32;
            dataPerBlock = FLOAT_BLOCK_ALIGN_NUM;
            break;
    }
}

} // namespace

static bool CheckInputShape4RmsNorm(const gert::TilingContext* context)
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    OPS_LOG_E_IF_NULL(context, xShape, return false);
    const gert::StorageShape* gammaShape = context->GetInputShape(1);
    OPS_LOG_E_IF_NULL(context, gammaShape, return false);
    const gert::StorageShape* yShape = context->GetOutputShape(0);
    OPS_LOG_E_IF_NULL(context, yShape, return false);
    const gert::StorageShape* rstdShape = context->GetOutputShape(1);
    OPS_LOG_E_IF_NULL(context, rstdShape, return false);

    size_t xDimNum = xShape->GetStorageShape().GetDimNum();
    size_t gammaDimNum = gammaShape->GetStorageShape().GetDimNum();
    size_t yDimNum = yShape->GetStorageShape().GetDimNum();
    size_t rstdDimNum = rstdShape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(xDimNum > MAX_DIM_NUM || xDimNum < MIN_DIM_X,
        OPS_LOG_E(context->GetNodeName(), "Input x's dim num should not greater than 8 or smaller than 1."),
        return false);
    OPS_ERR_IF(gammaDimNum > MAX_DIM_NUM || gammaDimNum < MIN_DIM_GAMMA,
        OPS_LOG_E(context->GetNodeName(), "Input gamma's dim num should not greater than 8 or smaller than 1."),
        return false);
    OPS_ERR_IF(gammaDimNum > xDimNum,
        OPS_LOG_E(context->GetNodeName(), "Input gamma's dim num should not greater than input x's."),
        return false);
    OPS_ERR_IF(xDimNum != yDimNum,
        OPS_LOG_E(context->GetNodeName(), "Input x's dim num must equal to output y's dim num."),
        return false);
    OPS_ERR_IF(xDimNum != rstdDimNum,
        OPS_LOG_E(context->GetNodeName(), "Output rstd's dim num must equal input x's dim num."),
        return false);
    for (uint32_t i = 0; i < gammaDimNum; i++) {
        OPS_ERR_IF(gammaShape->GetStorageShape().GetDim(i) <= 0,
            OPS_LOG_E(context->GetNodeName(), "Input gamma dimensions must be positive."),
            return false);
        OPS_ERR_IF(
            gammaShape->GetStorageShape().GetDim(i) != xShape->GetStorageShape().GetDim(xDimNum - gammaDimNum + i),
            OPS_LOG_E(context->GetNodeName(), "Input gamma shape invalid, gamma shape is not equal dy last few dim."),
            return false);
    }
    for (uint32_t i = 0; i < xDimNum; i++) {
        OPS_ERR_IF(
            xShape->GetStorageShape().GetDim(i) <= 0,
            OPS_LOG_E(context->GetNodeName(), "Input x dimensions must be positive."),
            return false);
        OPS_ERR_IF(
            yShape->GetStorageShape().GetDim(i) <= 0,
            OPS_LOG_E(context->GetNodeName(), "Output y dimensions must be positive."),
            return false);
        OPS_ERR_IF(
            xShape->GetStorageShape().GetDim(i) != yShape->GetStorageShape().GetDim(i),
            OPS_LOG_E(context->GetNodeName(), "Output y shape must equal to input x."),
            return false);
    }
    for (uint32_t i = 0; i < rstdDimNum; i++) {
        const int64_t expectedDim = i < xDimNum - gammaDimNum
                                        ? xShape->GetStorageShape().GetDim(i)
                                        : 1;
        OPS_ERR_IF(
            rstdShape->GetStorageShape().GetDim(i) <= 0,
            OPS_LOG_E(context->GetNodeName(), "Output rstd dimensions must be positive."),
            return false);
        OPS_ERR_IF(
            rstdShape->GetStorageShape().GetDim(i) != expectedDim,
            OPS_LOG_E(context->GetNodeName(), "Output rstd shape must equal the normalized broadcast shape."),
            return false);
    }
    return true;
}

bool CalMixDtypeTiling(uint32_t& modeKey, uint64_t& rowFactor,
    uint64_t& ubFactor, const AdnRMSNormTilingInfo& rmsTilInfo)
{
    uint64_t ubSize = rmsTilInfo.ubSize;
    uint64_t numColAlign =
        CeilDiv(rmsTilInfo.numCol, static_cast<uint64_t>(BYTE_SIZE_2_BLOCK_ALIGN_NUM)) * BYTE_SIZE_2_BLOCK_ALIGN_NUM;

    // Cal buffer size
    // bufsize(UB) = sizeof(dtype) * num * count
    uint64_t oneRowXYGammaBufSize = B16_BYTE_SIZE * 2 * numColAlign           // x&y
                                    + FLOAT_BYTE_SIZE * 1 * numColAlign;      // gamma, used numColAlign
    uint64_t oneRowRstdBufSize = FLOAT_BYTE_SIZE * 1 * FLOAT_BLOCK_ALIGN_NUM; // rstd
    uint64_t oneRowtmpBufSize = FLOAT_BYTE_SIZE * 2 * numColAlign;            // xFp32&sqx, used numColAlign
    uint64_t oneRowReduceBufSize = FLOAT_BYTE_SIZE * 1 * FLOAT_PER_REAPEAT;   // buffer for reduce

    uint64_t mutiRowRstdBufSize =
        static_cast<uint64_t>(FLOAT_BYTE_SIZE) * 1U *
        static_cast<uint64_t>(FLOAT_PER_REAPEAT); // rowFactor = FLOAT_PER_REAPEAT, bigger than oneRowRstdBufSize.

    // 1. Mode MergeN
    uint64_t oneRowBufSize = oneRowXYGammaBufSize + oneRowtmpBufSize + oneRowRstdBufSize + oneRowReduceBufSize;
    if (numColAlign <= SMALL_REDUCE_NUM && rmsTilInfo.isSoc910B) {
        modeKey = MODE_MERGE_N;
        rowFactor = ubSize / oneRowBufSize; // oneRowBufSize not be zero, div without check.
        ubFactor = rowFactor * numColAlign;
        return true;
    }

    // 2. Mode Normal
    uint64_t bufSizeNew = oneRowXYGammaBufSize + oneRowtmpBufSize + mutiRowRstdBufSize + oneRowReduceBufSize;
    if (bufSizeNew < ubSize) {
        modeKey = MODE_NORMAL;
        rowFactor = FLOAT_PER_REAPEAT;
        ubFactor = numColAlign;
        return true;
    }

    // 3. Mode SingleRow
    uint64_t oneRowXYGammaBufSizeNew = B16_BYTE_SIZE * 1 * numColAlign      // x
                                       + FLOAT_BYTE_SIZE * 1 * numColAlign; // gamma
    uint64_t oneRowBufSizeNew = oneRowXYGammaBufSizeNew + oneRowtmpBufSize + mutiRowRstdBufSize + oneRowReduceBufSize;
    if (oneRowBufSizeNew < ubSize) {
        modeKey = MODE_SINGLE_ROW;
        rowFactor = FLOAT_PER_REAPEAT;
        ubFactor = numColAlign;
        return true;
    }

    // 4. Mode SplitD
    modeKey = MODE_SPLIT_D;
    rowFactor = FLOAT_PER_REAPEAT;
    uint64_t oneColSize = B16_BYTE_SIZE * 2      // x&y
                          + FLOAT_BYTE_SIZE * 3; // gamma&xFp32&sqx
    uint64_t mutiRowSumBufSize = FLOAT_BYTE_SIZE * FLOAT_BLOCK_ALIGN_NUM * rowFactor;
    uint64_t notColBufSizeSum = mutiRowRstdBufSize + oneRowReduceBufSize + mutiRowSumBufSize;
    uint64_t tmpCol;
    if (ubSize > notColBufSizeSum) {
        tmpCol = (ubSize - notColBufSizeSum) / oneColSize; // oneColSize not be zero, div without check.
    } else {
        OP_LOGE("[AdnRmsNorm]", "Cal tiling failed, insufficient UB size for tiling calculation.");
        return false;
    }
    tmpCol = (tmpCol / BLOCK_ALIGN_NUM) * BLOCK_ALIGN_NUM;
    ubFactor = tmpCol;
    return true;
}

ASCENDC_EXTERN_C ge::graphStatus Tiling4AdnRmsNorm(gert::TilingContext* context)
{
    OPS_ERR_IF(
            !CheckInputShape4RmsNorm(context),
            OPS_LOG_E(context->GetNodeName(), "Input shape invalid."),
            return ge::GRAPH_FAILED);
    AdnRMSNormTilingData tiling;
    auto ptrCompileInfo = reinterpret_cast<const Tiling4AdnRmsNormCompileInfo*>(context->GetCompileInfo());
    uint32_t num_core;
    uint64_t ub_size;
    platform_ascendc::SocVersion curSocVersion;
    if (nullptr == ptrCompileInfo) {
        auto ascendc_platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        curSocVersion = ascendc_platform.GetSocVersion();
        num_core = ascendc_platform.GetCoreNumAiv();
        ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    } else {
        num_core = ptrCompileInfo->totalCoreNum;
        ub_size = ptrCompileInfo->totalUbSize;
        curSocVersion = ptrCompileInfo->curSocVersion;
    }
    OPS_ERR_IF(num_core == 0,
        OPS_LOG_E(context->GetNodeName(), "Available AIV core count must be greater than zero."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(ub_size <= UB_USED,
        OPS_LOG_E(context->GetNodeName(), "Available UB size is insufficient."),
        return ge::GRAPH_FAILED);
    bool isSoc910B = (curSocVersion == platform_ascendc::SocVersion::ASCEND910B);
    auto x_shape_ptr = context->GetInputShape(X_INDEX);
    OPS_LOG_E_IF_NULL(context, x_shape_ptr, return ge::GRAPH_FAILED);
    const gert::Shape x_shape = x_shape_ptr->GetStorageShape();

    auto gamma_shape_ptr = context->GetInputShape(GAMMA_INDEX);
    OPS_LOG_E_IF_NULL(context, gamma_shape_ptr, return ge::GRAPH_FAILED);
    const gert::Shape gamma_shape = gamma_shape_ptr->GetStorageShape();
    auto attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const float* epsilon = attrs->GetFloat(0);
    OPS_LOG_E_IF_NULL(context, epsilon, return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        !std::isfinite(*epsilon) || *epsilon < 0,
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "Epsilon must be finite and non-negative."),
        return ge::GRAPH_FAILED);
    int64_t shape_size = gamma_shape.GetShapeSize();
    OPS_ERR_IF(
        shape_size < 0,
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "Shape size is negative, please check."),
        return ge::GRAPH_FAILED);
    uint64_t num_col = static_cast<uint64_t>(shape_size);
    float avg_factor = (num_col == 0ULL) ? 0.0f : 1.0f / static_cast<float>(num_col);
    size_t x_dim_num = x_shape.GetDimNum();
    size_t gamma_dim_num = gamma_shape.GetDimNum();
    uint64_t num_row = 1;
    for (size_t i = 0; i < x_dim_num - gamma_dim_num; i++) {
        const uint64_t dim = static_cast<uint64_t>(x_shape.GetDim(i));
        OPS_ERR_IF(num_row > std::numeric_limits<uint64_t>::max() / dim,
            OPS_LOG_E(context->GetNodeName(), "Input shape product overflows uint64."),
            return ge::GRAPH_FAILED);
        num_row *= dim;
    }

    bool isMixDtype = false;
    auto xDesc = context->GetInputDesc(0);
    auto gammaDesc = context->GetInputDesc(1);
    OPS_LOG_E_IF_NULL(context, xDesc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, gammaDesc, return ge::GRAPH_FAILED);
    auto xDataType = xDesc->GetDataType();
    auto gammaDataType = gammaDesc->GetDataType();
    uint32_t xDtypeKey = DTYPE_KEY_FP16;

    size_t usrSize = 256;
    size_t sysWorkspaceSize = 16UL * 1024UL * 1024UL;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OPS_LOG_E_IF_NULL(context, currentWorkspace, return ge::GRAPH_FAILED);

    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    uint64_t num_col_align = 0;
    uint32_t mask{0};
    uint32_t last_mask{0};
    uint32_t left_num{0};
    uint32_t last_left_num{0};
    uint32_t rstd_size{0};
    uint64_t block_factor;
    uint64_t ub_factor;
    uint64_t row_factor;
    uint32_t mode_key = MODE_NORMAL;
    uint64_t ubLoop{0};
    uint64_t colBufferLength{0};
    uint32_t multiNNum = 0;
    uint32_t isNddma = 1;
    uint32_t maxValue{0};
    uint32_t minValue{0};
    uint32_t  block_count = 0;

    ub_size = ub_size - UB_USED;

    uint32_t data_per_block;
    SetByDtype(xDataType, xDtypeKey, data_per_block);
    if (xDataType != gammaDataType && gammaDataType == ge::DT_FLOAT) {
        // only support x fp16/bf16 gamma fp32
        isMixDtype = true;
    }

    num_col_align = CeilDiv(num_col, static_cast<uint64_t>(data_per_block)) * data_per_block;

    if (curSocVersion == platform_ascendc::SocVersion::ASCEND910) {
        OPS_LOG_E(context->GetNodeName(), "AdnRmsNorm do not support ASCEND910.");
        return ge::GRAPH_FAILED;
    } else if (isMixDtype) {
        block_factor = CeilDiv(num_row, static_cast<uint64_t>(num_core));
        uint32_t use_core_num = CeilDiv(num_row, block_factor);
        context->SetBlockDim(use_core_num);

        AdnRMSNormTilingInfo rmsNormTilingInfo;
        rmsNormTilingInfo.ubSize = ub_size;
        rmsNormTilingInfo.numCol = num_col;
        rmsNormTilingInfo.numRow = num_row;
        rmsNormTilingInfo.isSoc910B = isSoc910B;
        bool res = CalMixDtypeTiling(mode_key, row_factor, ub_factor, rmsNormTilingInfo);
        OPS_ERR_IF(
            !res,
            OPS_LOG_E(context->GetNodeName(), "CalMixDtypeTiling run failed."),
            return ge::GRAPH_FAILED);
    } else {
        ub_factor = (xDtypeKey == DTYPE_KEY_FP32) ? UB_FACTOR_B32 : UB_FACTOR_B16;
        block_factor = 1ULL;
        uint64_t tile_num = CeilDiv(num_row, num_core * block_factor);
        block_factor *= tile_num;
        uint32_t use_core_num = CeilDiv(num_row, block_factor);
        if ((curSocVersion == platform_ascendc::SocVersion::ASCEND310P) && (num_col == 128)) {
            uint64_t block_size = 64;
            const uint64_t block_count_64 = CeilDiv(num_row, block_size);
            OPS_ERR_IF(block_count_64 > std::numeric_limits<uint32_t>::max(),
                OPS_LOG_E(context->GetNodeName(), "310P block count exceeds uint32."),
                return ge::GRAPH_FAILED);
            block_count = static_cast<uint32_t>(block_count_64);
            use_core_num = block_count <= num_core ? block_count : num_core; //block_process set core num
            // block_process mininum block_factor per core
            block_factor = block_count <= num_core
                               ? block_size
                               : CeilDiv(static_cast<uint64_t>(block_count),
                                         static_cast<uint64_t>(use_core_num)) * block_size;
        }

        context->SetBlockDim(use_core_num);

        row_factor = FLOAT_PER_REAPEAT;

        if (num_col_align > ub_factor) {
            mode_key = MODE_SPLIT_D;
        }

        if (num_col_align <= SMALL_REDUCE_NUM && curSocVersion == platform_ascendc::SocVersion::ASCEND910B) {
            mode_key = MODE_MERGE_N;
        }

        if (mode_key == MODE_SPLIT_D) {
            uint64_t col_tile_num = CeilDiv(num_col, ub_factor);
            ub_factor = CeilDiv(num_col, col_tile_num * BLOCK_ALIGN_NUM) * BLOCK_ALIGN_NUM;
            while (num_col % ub_factor != 0UL && num_col % ub_factor < static_cast<uint64_t>(BLOCK_ALIGN_NUM)) {
                ub_factor -= BLOCK_ALIGN_NUM;
                OPS_ERR_IF(
                    ub_factor == 0,
                    OPS_REPORT_VECTOR_INNER_ERR(
                        context->GetNodeName(), "Tiling split last dim failed, please check."),
                    return ge::GRAPH_FAILED);
            }
        }
        if (mode_key == MODE_MERGE_N) {
            uint64_t num_col_align_weight = (xDtypeKey == DTYPE_KEY_FP32) ? 16 : 14;
            row_factor = ub_size / (num_col_align * num_col_align_weight + 260UL);
            if (curSocVersion == platform_ascendc::SocVersion::ASCEND310P) {
                row_factor = row_factor / FLOAT_BLOCK_ALIGN_NUM * FLOAT_BLOCK_ALIGN_NUM; // BroadCast need 32B Align
            }
            ub_factor = row_factor * num_col_align;
            OPS_ERR_IF(
                ub_factor == 0,
                OPS_REPORT_VECTOR_INNER_ERR(
                    context->GetNodeName(), "Tiling split last dim failed, please check."),
                return ge::GRAPH_FAILED);
        }
    }

    uint32_t tilingKey = mode_key;
    if ((curSocVersion == platform_ascendc::SocVersion::ASCEND310P) && (num_col == 128)) {
        tilingKey = tilingKey + 128;
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        std::vector<int64_t> srcShapeVec = {64, 1};
        std::vector<int64_t> dstShapeVec = {64, 128};
        ge::Shape srcShape(srcShapeVec);
        ge::Shape dstShape(dstShapeVec);
        AscendC::GetBroadCastMaxMinTmpSize(ascendcPlatform, srcShape, dstShape, 4, false, maxValue, minValue);
    }
    if ((curSocVersion == platform_ascendc::SocVersion::ASCEND910) && (mode_key == 0)) {
        tilingKey = tilingKey + xDtypeKey * DTYPE_WEIGHT;
    }

    OPS_ERR_IF(row_factor > std::numeric_limits<uint32_t>::max() ||
                   ub_factor > std::numeric_limits<uint32_t>::max(),
        OPS_LOG_E(context->GetNodeName(), "Tiling factors exceed uint32."),
        return ge::GRAPH_FAILED);

    context->SetTilingKey(tilingKey);

    tiling.set_num_row(num_row);
    tiling.set_num_col(num_col);
    tiling.set_num_col_align(num_col_align);

    tiling.set_reduce_mask(mask);
    tiling.set_last_reduce_mask(last_mask);

    tiling.set_block_factor(block_factor);
    tiling.set_row_factor(row_factor);
    tiling.set_ub_factor(ub_factor);
    tiling.set_left_num(left_num);
    tiling.set_last_left_num(last_left_num);

    tiling.set_epsilon(*epsilon);
    tiling.set_avg_factor(avg_factor);
    tiling.set_rstd_size(rstd_size);
    tiling.set_is_gemma(0);
    tiling.set_ub_loop(ubLoop);
    tiling.set_col_buffer_length(colBufferLength);
    tiling.set_multi_n_num(multiNNum);
    tiling.set_is_nddma(isNddma);
    tiling.set_broadcast_min(minValue);
    tiling.set_broadcast_max(maxValue);
    tiling.set_block_count(block_count);
    auto rawTilingData = context->GetRawTilingData();
    OPS_LOG_E_IF_NULL(context, rawTilingData, return ge::GRAPH_FAILED);
    OPS_ERR_IF(rawTilingData->GetCapacity() < tiling.GetDataSize(),
        OPS_LOG_E(context->GetNodeName(), "Raw tiling buffer capacity is insufficient."),
        return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4AdnRmsNorm(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<Tiling4AdnRmsNormCompileInfo>();
    OPS_LOG_E_IF_NULL(context, compileInfo, return ge::GRAPH_FAILED);
    auto platformInfo = context->GetPlatformInfo();
    OPS_LOG_E_IF_NULL(context, platformInfo, return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->curSocVersion = ascendcPlatform.GetSocVersion();
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->totalUbSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AdnRmsNorm).Tiling(Tiling4AdnRmsNorm).TilingParse<Tiling4AdnRmsNormCompileInfo>(
    TilingPrepare4AdnRmsNorm);

} // namespace optiling

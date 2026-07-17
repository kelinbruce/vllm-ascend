/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

/*!
 * \file adn_expand_tiling.cpp
 * \brief Tiling implementation for AdnExpand.
 */

#include "adn_expand_tiling.h"

#include <cstddef>
#include <limits>

#include "error/ops_error.h"
#include "log/ops_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr size_t INPUT_VALUES_INDEX = 0;
constexpr size_t CU_NUM_TOKENS_INDEX = 1;
constexpr size_t OUTPUT_VALUES_INDEX = 0;
constexpr size_t REPLACE_FROM_ATTR_INDEX = 0;
constexpr size_t REPLACE_TO_ATTR_INDEX = 1;
constexpr size_t EXPECTED_RANK = 1;
constexpr uint32_t USED_CORE_NUM = 1;
constexpr uint64_t INT32_TILING_KEY = 1;
constexpr uint64_t FLOAT32_TILING_KEY = 2;

ge::graphStatus GetCoreNum(gert::TilingContext* context, uint32_t& coreNum)
{
    const auto* compileInfo = reinterpret_cast<const AdnExpandCompileInfo*>(context->GetCompileInfo());
    if (compileInfo != nullptr) {
        coreNum = compileInfo->coreNum;
    } else {
        auto* platformInfo = context->GetPlatformInfo();
        OPS_LOG_E_IF_NULL(context, platformInfo, return ge::GRAPH_FAILED);
        const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum = ascendcPlatform.GetCoreNum();
    }

    OPS_ERR_IF(coreNum == 0, OPS_LOG_E(context, "AdnExpand cannot run with zero available AI cores."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4AdnExpand(gert::TilingContext* context)
{
    uint32_t coreNum = 0;
    if (GetCoreNum(context, coreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* inputShape = context->GetInputShape(INPUT_VALUES_INDEX);
    OPS_LOG_E_IF_NULL(context, inputShape, return ge::GRAPH_FAILED);
    const gert::StorageShape* cuShape = context->GetInputShape(CU_NUM_TOKENS_INDEX);
    OPS_LOG_E_IF_NULL(context, cuShape, return ge::GRAPH_FAILED);
    const gert::StorageShape* outputShape = context->GetOutputShape(OUTPUT_VALUES_INDEX);
    OPS_LOG_E_IF_NULL(context, outputShape, return ge::GRAPH_FAILED);

    // Kernel bounds are defined by the logical tensor views. Their physical
    // storage can be wider, for example when tests pass a canary-backed view.
    const gert::Shape& inputOriginShape = inputShape->GetOriginShape();
    const gert::Shape& cuOriginShape = cuShape->GetOriginShape();
    const gert::Shape& outputOriginShape = outputShape->GetOriginShape();
    OPS_ERR_IF(inputOriginShape.GetDimNum() != EXPECTED_RANK || cuOriginShape.GetDimNum() != EXPECTED_RANK ||
                   outputOriginShape.GetDimNum() != EXPECTED_RANK,
        OPS_LOG_E(context, "input_values, cu_num_tokens, and output_values must all be rank 1."),
        return ge::GRAPH_FAILED);

    const int64_t inputElements = inputOriginShape.GetDim(0);
    const int64_t cuElements = cuOriginShape.GetDim(0);
    const int64_t outputElements = outputOriginShape.GetDim(0);
    OPS_ERR_IF(inputElements < 0 || cuElements < 0 || outputElements < 0,
        OPS_LOG_E(context, "AdnExpand requires resolved runtime tensor dimensions."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(inputElements != cuElements,
        OPS_LOG_E(context, "input_values and cu_num_tokens must have the same number of elements."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(inputElements == 0, OPS_LOG_E(context, "AdnExpand requires at least one request."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(inputElements > std::numeric_limits<int32_t>::max() ||
                   outputElements > std::numeric_limits<int32_t>::max(),
        OPS_LOG_E(context, "AdnExpand tensor dimensions exceed the int32 cumulative-count contract."),
        return ge::GRAPH_FAILED);

    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(INPUT_VALUES_INDEX);
    OPS_LOG_E_IF_NULL(context, inputDesc, return ge::GRAPH_FAILED);
    const gert::CompileTimeTensorDesc* cuDesc = context->GetInputDesc(CU_NUM_TOKENS_INDEX);
    OPS_LOG_E_IF_NULL(context, cuDesc, return ge::GRAPH_FAILED);
    const gert::CompileTimeTensorDesc* outputDesc = context->GetOutputDesc(OUTPUT_VALUES_INDEX);
    OPS_LOG_E_IF_NULL(context, outputDesc, return ge::GRAPH_FAILED);

    const ge::DataType inputType = inputDesc->GetDataType();
    OPS_ERR_IF(inputType != ge::DT_INT32 && inputType != ge::DT_FLOAT,
        OPS_LOG_E(context, "AdnExpand supports only int32 and float32 input_values."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(cuDesc->GetDataType() != ge::DT_INT32,
        OPS_LOG_E(context, "cu_num_tokens must have int32 dtype."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(outputDesc->GetDataType() != inputType,
        OPS_LOG_E(context, "output_values dtype must match input_values dtype."), return ge::GRAPH_FAILED);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const int64_t* replaceFrom = attrs->GetAttrPointer<int64_t>(REPLACE_FROM_ATTR_INDEX);
    OPS_LOG_E_IF_NULL(context, replaceFrom, return ge::GRAPH_FAILED);
    const int64_t* replaceTo = attrs->GetAttrPointer<int64_t>(REPLACE_TO_ATTR_INDEX);
    OPS_LOG_E_IF_NULL(context, replaceTo, return ge::GRAPH_FAILED);
    OPS_ERR_IF(*replaceFrom < std::numeric_limits<int32_t>::min() ||
                   *replaceFrom > std::numeric_limits<int32_t>::max() ||
                   *replaceTo < std::numeric_limits<int32_t>::min() ||
                   *replaceTo > std::numeric_limits<int32_t>::max(),
        OPS_LOG_E(context, "replace_from and replace_to must fit in int32."), return ge::GRAPH_FAILED);

    AdnExpandTilingData tilingData;
    tilingData.set_replaceFrom(static_cast<int32_t>(*replaceFrom));
    tilingData.set_replaceTo(static_cast<int32_t>(*replaceTo));
    tilingData.set_batchSize(static_cast<uint32_t>(inputElements));
    tilingData.set_outputSize(static_cast<uint32_t>(outputElements));

    auto* rawTilingData = context->GetRawTilingData();
    OPS_LOG_E_IF_NULL(context, rawTilingData, return ge::GRAPH_FAILED);
    OPS_ERR_IF(tilingData.GetDataSize() > rawTilingData->GetCapacity(),
        OPS_LOG_E(context, "AdnExpand tiling buffer is too small."), return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());

    context->SetTilingKey(inputType == ge::DT_FLOAT ? FLOAT32_TILING_KEY : INT32_TILING_KEY);
    context->SetBlockDim(USED_CORE_NUM);
    OPS_LOG_D(context, "AdnExpand batch size: %ld, output size: %ld, available cores: %u.", inputElements,
        outputElements, coreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParse4AdnExpand(gert::TilingParseContext* context)
{
    AdnExpandCompileInfo* compileInfo = context->GetCompiledInfo<AdnExpandCompileInfo>();
    OPS_LOG_E_IF_NULL(context, compileInfo, return ge::GRAPH_FAILED);
    auto* platformInfo = context->GetPlatformInfo();
    OPS_LOG_E_IF_NULL(context, platformInfo, return ge::GRAPH_FAILED);

    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNum();
    OPS_ERR_IF(compileInfo->coreNum == 0,
        OPS_LOG_E(context, "AdnExpand compile info reported zero available AI cores."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(AdnExpand)
    .Tiling(Tiling4AdnExpand)
    .TilingParse<AdnExpandCompileInfo>(TilingParse4AdnExpand);

}  // namespace optiling

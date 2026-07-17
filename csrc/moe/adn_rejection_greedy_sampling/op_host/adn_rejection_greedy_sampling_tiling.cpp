/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

#include "adn_rejection_greedy_sampling_tiling.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "error/ops_error.h"
#include "log/ops_log.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {

constexpr size_t CU_NUM_DRAFT_TOKENS_INDEX = 0;
constexpr size_t DRAFT_TOKEN_IDS_INDEX = 1;
constexpr size_t TARGET_ARGMAX_INDEX = 2;
constexpr size_t BONUS_TOKEN_IDS_INDEX = 3;
constexpr size_t IS_GREEDY_INDEX = 4;
constexpr size_t OUTPUT_TOKEN_IDS_INDEX = 0;
constexpr size_t MAX_SPEC_LEN_ATTR_INDEX = 0;
constexpr size_t ALIGNED_LEN_ATTR_INDEX = 1;
constexpr size_t VECTOR_RANK = 1;
constexpr size_t MATRIX_RANK = 2;
constexpr int64_t TOKEN_ALIGNMENT = 8;

ge::graphStatus ValidateVectorShape(
    gert::TilingContext* context, const gert::StorageShape* storageShape, const char* tensorName)
{
    OPS_LOG_E_IF_NULL(context, storageShape, return ge::GRAPH_FAILED);
    OPS_ERR_IF(storageShape->GetOriginShape().GetDimNum() != VECTOR_RANK,
        OPS_LOG_E(context, "%s must be rank 1.", tensorName), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4AdnRejectionGreedySampling(gert::TilingContext* context)
{
    const gert::StorageShape* cumulativeShape = context->GetInputShape(CU_NUM_DRAFT_TOKENS_INDEX);
    const gert::StorageShape* draftShape = context->GetInputShape(DRAFT_TOKEN_IDS_INDEX);
    const gert::StorageShape* targetShape = context->GetInputShape(TARGET_ARGMAX_INDEX);
    const gert::StorageShape* bonusShape = context->GetInputShape(BONUS_TOKEN_IDS_INDEX);
    const gert::StorageShape* greedyShape = context->GetInputShape(IS_GREEDY_INDEX);
    if (ValidateVectorShape(context, cumulativeShape, "cu_num_draft_tokens") != ge::GRAPH_SUCCESS ||
        ValidateVectorShape(context, draftShape, "draft_token_ids") != ge::GRAPH_SUCCESS ||
        ValidateVectorShape(context, targetShape, "target_argmax") != ge::GRAPH_SUCCESS ||
        ValidateVectorShape(context, bonusShape, "bonus_token_ids") != ge::GRAPH_SUCCESS ||
        ValidateVectorShape(context, greedyShape, "is_greedy") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* outputShape = context->GetOutputShape(OUTPUT_TOKEN_IDS_INDEX);
    OPS_LOG_E_IF_NULL(context, outputShape, return ge::GRAPH_FAILED);
    const gert::Shape& outputOriginShape = outputShape->GetOriginShape();
    OPS_ERR_IF(outputOriginShape.GetDimNum() != MATRIX_RANK,
        OPS_LOG_E(context, "output_token_ids must be rank 2."), return ge::GRAPH_FAILED);

    const int64_t batchSize = cumulativeShape->GetOriginShape().GetDim(0);
    const int64_t totalTokens = draftShape->GetOriginShape().GetDim(0);
    const int64_t targetTokens = targetShape->GetOriginShape().GetDim(0);
    const int64_t bonusBatch = bonusShape->GetOriginShape().GetDim(0);
    const int64_t greedyBatch = greedyShape->GetOriginShape().GetDim(0);
    OPS_ERR_IF(batchSize <= 0 || totalTokens < 0 || targetTokens < 0,
        OPS_LOG_E(context, "AdnRejectionGreedySampling requires resolved nonempty batch dimensions."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(totalTokens != targetTokens,
        OPS_LOG_E(context, "draft_token_ids and target_argmax must have the same length."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(bonusBatch != batchSize || greedyBatch != batchSize,
        OPS_LOG_E(context, "bonus_token_ids and is_greedy must match the request batch."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(outputOriginShape.GetDim(0) != batchSize,
        OPS_LOG_E(context, "output_token_ids batch dimension mismatch."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(batchSize > std::numeric_limits<uint32_t>::max() ||
                   totalTokens > std::numeric_limits<uint32_t>::max(),
        OPS_LOG_E(context, "AdnRejectionGreedySampling tensor dimensions exceed uint32 bounds."),
        return ge::GRAPH_FAILED);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const int64_t* maxSpecLen = attrs->GetAttrPointer<int64_t>(MAX_SPEC_LEN_ATTR_INDEX);
    OPS_LOG_E_IF_NULL(context, maxSpecLen, return ge::GRAPH_FAILED);
    const int64_t* alignedLen = attrs->GetAttrPointer<int64_t>(ALIGNED_LEN_ATTR_INDEX);
    OPS_LOG_E_IF_NULL(context, alignedLen, return ge::GRAPH_FAILED);
    OPS_ERR_IF(*maxSpecLen < 0 || *maxSpecLen > std::numeric_limits<int32_t>::max(),
        OPS_LOG_E(context, "max_spec_len must fit in nonnegative int32."), return ge::GRAPH_FAILED);
    const int64_t logicalLen = *maxSpecLen + 1;
    const int64_t expectedAlignedLen = ((logicalLen + TOKEN_ALIGNMENT - 1) / TOKEN_ALIGNMENT) * TOKEN_ALIGNMENT;
    OPS_ERR_IF(*alignedLen != expectedAlignedLen || *alignedLen > std::numeric_limits<int32_t>::max(),
        OPS_LOG_E(context, "aligned_len does not match max_spec_len."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(outputOriginShape.GetDim(1) != *alignedLen,
        OPS_LOG_E(context, "output_token_ids width must equal aligned_len."), return ge::GRAPH_FAILED);

    const gert::CompileTimeTensorDesc* cumulativeDesc = context->GetInputDesc(CU_NUM_DRAFT_TOKENS_INDEX);
    const gert::CompileTimeTensorDesc* draftDesc = context->GetInputDesc(DRAFT_TOKEN_IDS_INDEX);
    const gert::CompileTimeTensorDesc* targetDesc = context->GetInputDesc(TARGET_ARGMAX_INDEX);
    const gert::CompileTimeTensorDesc* bonusDesc = context->GetInputDesc(BONUS_TOKEN_IDS_INDEX);
    const gert::CompileTimeTensorDesc* greedyDesc = context->GetInputDesc(IS_GREEDY_INDEX);
    const gert::CompileTimeTensorDesc* outputDesc = context->GetOutputDesc(OUTPUT_TOKEN_IDS_INDEX);
    OPS_LOG_E_IF_NULL(context, cumulativeDesc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, draftDesc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, targetDesc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, bonusDesc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, greedyDesc, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, outputDesc, return ge::GRAPH_FAILED);
    OPS_ERR_IF(cumulativeDesc->GetDataType() != ge::DT_INT32 || draftDesc->GetDataType() != ge::DT_INT32 ||
                   targetDesc->GetDataType() != ge::DT_INT64 || bonusDesc->GetDataType() != ge::DT_INT32 ||
                   greedyDesc->GetDataType() != ge::DT_BOOL || outputDesc->GetDataType() != ge::DT_INT32,
        OPS_LOG_E(context, "AdnRejectionGreedySampling received an unsupported dtype."),
        return ge::GRAPH_FAILED);

    AdnRejectionGreedySamplingTilingData tilingData;
    tilingData.set_batchSize(static_cast<uint32_t>(batchSize));
    tilingData.set_totalTokens(static_cast<uint32_t>(totalTokens));
    tilingData.set_maxSpecLen(static_cast<uint32_t>(*maxSpecLen));
    tilingData.set_alignedLen(static_cast<uint32_t>(*alignedLen));

    auto* rawTilingData = context->GetRawTilingData();
    OPS_LOG_E_IF_NULL(context, rawTilingData, return ge::GRAPH_FAILED);
    OPS_ERR_IF(tilingData.GetDataSize() > rawTilingData->GetCapacity(),
        OPS_LOG_E(context, "AdnRejectionGreedySampling tiling buffer is too small."),
        return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());
    context->SetBlockDim(static_cast<uint32_t>(batchSize));
    context->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParse4AdnRejectionGreedySampling(gert::TilingParseContext* context)
{
    auto* compileInfo = context->GetCompiledInfo<AdnRejectionGreedySamplingCompileInfo>();
    OPS_LOG_E_IF_NULL(context, compileInfo, return ge::GRAPH_FAILED);
    auto* platformInfo = context->GetPlatformInfo();
    OPS_LOG_E_IF_NULL(context, platformInfo, return ge::GRAPH_FAILED);
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNum();
    OPS_ERR_IF(compileInfo->coreNum == 0,
        OPS_LOG_E(context, "AdnRejectionGreedySampling cannot run with zero AI cores."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_OPTILING(AdnRejectionGreedySampling)
    .Tiling(Tiling4AdnRejectionGreedySampling)
    .TilingParse<AdnRejectionGreedySamplingCompileInfo>(TilingParse4AdnRejectionGreedySampling);

}  // namespace optiling

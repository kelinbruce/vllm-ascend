/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

#include <cstddef>
#include <cstdint>

#include "error/ops_error.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {

constexpr size_t CU_NUM_DRAFT_TOKENS_INDEX = 0;
constexpr size_t OUTPUT_TOKEN_IDS_INDEX = 0;
constexpr size_t ALIGNED_LEN_ATTR_INDEX = 1;
constexpr int64_t EXPECTED_INPUT_RANK = 1;

ge::graphStatus InferShape4AdnRejectionGreedySampling(gert::InferShapeContext* context)
{
    const gert::Shape* cumulativeShape = context->GetInputShape(CU_NUM_DRAFT_TOKENS_INDEX);
    OPS_LOG_E_IF_NULL(context, cumulativeShape, return ge::GRAPH_FAILED);
    OPS_ERR_IF(cumulativeShape->GetDimNum() != EXPECTED_INPUT_RANK,
        OPS_LOG_E(context, "cu_num_draft_tokens must be rank 1."), return ge::GRAPH_FAILED);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const int64_t* alignedLen = attrs->GetAttrPointer<int64_t>(ALIGNED_LEN_ATTR_INDEX);
    OPS_LOG_E_IF_NULL(context, alignedLen, return ge::GRAPH_FAILED);
    OPS_ERR_IF(*alignedLen <= 0, OPS_LOG_E(context, "aligned_len must be positive."), return ge::GRAPH_FAILED);

    gert::Shape* outputShape = context->GetOutputShape(OUTPUT_TOKEN_IDS_INDEX);
    OPS_LOG_E_IF_NULL(context, outputShape, return ge::GRAPH_FAILED);
    outputShape->SetDimNum(2);
    outputShape->SetDim(0, cumulativeShape->GetDim(0));
    outputShape->SetDim(1, *alignedLen);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4AdnRejectionGreedySampling(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUTPUT_TOKEN_IDS_INDEX, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(AdnRejectionGreedySampling)
    .InferShape(InferShape4AdnRejectionGreedySampling)
    .InferDataType(InferDataType4AdnRejectionGreedySampling);

}  // namespace ops

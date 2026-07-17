/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_sample_recovered_token_infershape.cpp
 * \brief Shape inference for AdnSampleRecoveredToken op
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/ops_log.h"

using namespace ge;

namespace ops {

static constexpr int32_t CACHE_LINE_SIZE_FOR_INT32 = 16;

// Input Indices
static constexpr int IDX_DRAFT_IDS = 1; // draft_token_ids

// Output Indices
static constexpr int IDX_OUT = 0;

static ge::graphStatus InferShape4AdnSampleRecoveredToken(gert::InferShapeContext* context)
{
    // 1. Get Shape from draft_token_ids [num_tokens]
    const gert::Shape* draftIdsShape = context->GetInputShape(IDX_DRAFT_IDS);
    OPS_LOG_E_IF_NULL(context, draftIdsShape, return ge::GRAPH_FAILED);

    // 2. Set Output Shape same as draft_token_ids
    gert::Shape* outShape = context->GetOutputShape(IDX_OUT);
    OPS_LOG_E_IF_NULL(context, outShape, return ge::GRAPH_FAILED);

    *outShape = *draftIdsShape;

    outShape->AppendDim(CACHE_LINE_SIZE_FOR_INT32);

    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AdnSampleRecoveredToken(gert::InferDataTypeContext* context)
{
    // Output DataType matches draft_token_ids (int32)
    const ge::DataType inputDtype = context->GetInputDataType(IDX_DRAFT_IDS);
    context->SetOutputDataType(IDX_OUT, inputDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdnSampleRecoveredToken)
    .InferShape(InferShape4AdnSampleRecoveredToken)
    .InferDataType(InferDataType4AdnSampleRecoveredToken);
} // namespace ops
/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_rejection_random_sampling_proto.cpp
 * \brief
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/ops_log.h"

using namespace ge;

namespace ops {

// Input Indices
static constexpr int IDX_CU_NUM = 0; // cu_num_draft_tokens

// Output Indices
static constexpr int IDX_OUT = 0;

// Attr Names
static const char* ATTR_MAX_SPEC_LEN = "aligned_len";

static ge::graphStatus InferShape4AdnRejectionRandomSampling(gert::InferShapeContext* context)
{
    // 1. Get Batch Size from cu_num_draft_tokens dim 0
    const gert::Shape* cuShape = context->GetInputShape(IDX_CU_NUM);
    OPS_LOG_E_IF_NULL(context, cuShape, return ge::GRAPH_FAILED);

    int64_t batchSize = cuShape->GetDim(0);

    // 2. Get aligned_len from Attribute
    const int64_t* alignedLenPtr = context->GetAttrs()->GetAttrPointer<int64_t>(0); // Index 0 based on definition order or use GetAttr
    // Robust way to get Attr by name if index is uncertain, but here we assume index 0 based on Def
    // Or strictly:
    int32_t alignedLen = 0;
    // Assuming framework passes attrs in order. If using Name:
    // context->GetAttrs()->GetInt(ATTR_MAX_SPEC_LEN, alignedLen); (API varies by version)
    // For GERT, usually pointer access:
    OPS_LOG_E_IF_NULL(context, alignedLenPtr, return ge::GRAPH_FAILED);
    alignedLen = *alignedLenPtr;

    // 3. Set Output Shape: [batch_size, aligned_len]
    gert::Shape* outShape = context->GetOutputShape(IDX_OUT);
    OPS_LOG_E_IF_NULL(context, outShape, return ge::GRAPH_FAILED);

    outShape->AppendDim(batchSize);
    outShape->AppendDim(alignedLen);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AdnRejectionRandomSampling(gert::InferDataTypeContext* context)
{
    // Output DataType usually matches Token ID inputs (Input 1: draft_token_ids)
    const ge::DataType inputDtype = context->GetInputDataType(1);
    context->SetOutputDataType(IDX_OUT, inputDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdnRejectionRandomSampling)
    .InferShape(InferShape4AdnRejectionRandomSampling)
    .InferDataType(InferDataType4AdnRejectionRandomSampling);
} // namespace ops
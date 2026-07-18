/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_rejection_random_sampling_proto.cpp
 * \brief
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include "error/ops_error.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

// Input Indices
static constexpr size_t IDX_CU_NUM = 0; // cu_num_draft_tokens

// Output Indices
static constexpr size_t IDX_OUT = 0;

// Attr Indices
static constexpr size_t ATTR_IDX_ALIGNED_LEN = 0;
static constexpr size_t EXPECTED_CU_NUM_RANK = 1;

static ge::graphStatus InferShape4AdnRejectionRandomSampling(gert::InferShapeContext* context)
{
    const gert::Shape* cuShape = context->GetInputShape(IDX_CU_NUM);
    OPS_LOG_E_IF_NULL(context, cuShape, return ge::GRAPH_FAILED);
    OPS_ERR_IF(cuShape->GetDimNum() != EXPECTED_CU_NUM_RANK,
               OPS_LOG_E(context->GetNodeName(), "cu_num_draft_tokens must be rank 1"),
               return ge::GRAPH_FAILED);

    const int64_t batchSize = cuShape->GetDim(0);
    OPS_ERR_IF(batchSize <= 0 || batchSize > std::numeric_limits<uint32_t>::max(),
               OPS_LOG_E(context->GetNodeName(), "Invalid batch size: %ld", batchSize),
               return ge::GRAPH_FAILED);

    const auto attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const int64_t* alignedLenPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_ALIGNED_LEN);
    OPS_LOG_E_IF_NULL(context, alignedLenPtr, return ge::GRAPH_FAILED);
    OPS_ERR_IF(*alignedLenPtr <= 0 || *alignedLenPtr > std::numeric_limits<int32_t>::max(),
               OPS_LOG_E(context->GetNodeName(), "Invalid aligned_len: %ld", *alignedLenPtr),
               return ge::GRAPH_FAILED);

    gert::Shape* outShape = context->GetOutputShape(IDX_OUT);
    OPS_LOG_E_IF_NULL(context, outShape, return ge::GRAPH_FAILED);

    outShape->SetDimNum(2);
    outShape->SetDim(0, batchSize);
    outShape->SetDim(1, *alignedLenPtr);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AdnRejectionRandomSampling(gert::InferDataTypeContext* context)
{
    const ge::DataType inputDtype = context->GetInputDataType(1);
    context->SetOutputDataType(IDX_OUT, inputDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdnRejectionRandomSampling)
    .InferShape(InferShape4AdnRejectionRandomSampling)
    .InferDataType(InferDataType4AdnRejectionRandomSampling);
} // namespace ops

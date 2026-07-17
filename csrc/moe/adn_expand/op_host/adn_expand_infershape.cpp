/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

/*!
 * \file adn_expand_infershape.cpp
 * \brief InferShape and InferDataType for AdnExpand.
 */

#include <cstddef>
#include <cstdint>

#include "log/ops_log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {

constexpr size_t INPUT_VALUES_INDEX = 0;
constexpr size_t CU_NUM_TOKENS_INDEX = 1;
constexpr size_t OUTPUT_VALUES_INDEX = 0;
constexpr int64_t EXPECTED_RANK = 1;

ge::graphStatus InferShape4AdnExpand(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(INPUT_VALUES_INDEX);
    OPS_LOG_E_IF_NULL(context, inputShape, return ge::GRAPH_FAILED);
    const gert::Shape* cuShape = context->GetInputShape(CU_NUM_TOKENS_INDEX);
    OPS_LOG_E_IF_NULL(context, cuShape, return ge::GRAPH_FAILED);
    gert::Shape* outputShape = context->GetOutputShape(OUTPUT_VALUES_INDEX);
    OPS_LOG_E_IF_NULL(context, outputShape, return ge::GRAPH_FAILED);

    if (inputShape->GetDimNum() != EXPECTED_RANK || cuShape->GetDimNum() != EXPECTED_RANK) {
        OPS_LOG_E(context, "input_values and cu_num_tokens must both be rank 1.");
        return ge::GRAPH_FAILED;
    }

    const int64_t inputElements = inputShape->GetShapeSize();
    const int64_t cuElements = cuShape->GetShapeSize();
    if (inputElements >= 0 && cuElements >= 0 && inputElements != cuElements) {
        OPS_LOG_E(context, "input_values and cu_num_tokens must have the same number of elements.");
        return ge::GRAPH_FAILED;
    }
    if (inputElements == 0) {
        OPS_LOG_E(context, "AdnExpand requires at least one request.");
        return ge::GRAPH_FAILED;
    }

    int64_t totalTokens = ge::UNKNOWN_DIM;
    if (cuElements > 0) {
        const gert::Tensor* cuTensor = context->GetInputTensor(CU_NUM_TOKENS_INDEX);
        if (cuTensor != nullptr) {
            const int32_t* cuData = cuTensor->GetData<int32_t>();
            if (cuData != nullptr) {
                int32_t previousEnd = 0;
                for (int64_t index = 0; index < cuElements; ++index) {
                    const int32_t currentEnd = cuData[index];
                    if (currentEnd < previousEnd) {
                        OPS_LOG_E(context, "cu_num_tokens must be nonnegative and nondecreasing.");
                        return ge::GRAPH_FAILED;
                    }
                    previousEnd = currentEnd;
                }
                totalTokens = static_cast<int64_t>(previousEnd);
            }
        }
    }

    outputShape->SetDimNum(EXPECTED_RANK);
    outputShape->SetDim(0, totalTokens);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4AdnExpand(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUTPUT_VALUES_INDEX, context->GetInputDataType(INPUT_VALUES_INDEX));
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(AdnExpand)
    .InferShape(InferShape4AdnExpand)
    .InferDataType(InferDataType4AdnExpand);

}  // namespace ops

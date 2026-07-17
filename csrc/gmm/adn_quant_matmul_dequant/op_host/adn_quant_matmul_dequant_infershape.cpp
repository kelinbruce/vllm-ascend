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
 * \file quant_matmul_dequant.cc
 * \brief
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/ops_log.h"
using namespace ge;
namespace ops {
static constexpr int64_t X_INPUT_IDX = 0;
static constexpr int64_t WEIGHT_SCALE_INPUT_IDX = 2;
static constexpr int64_t Y_OUTPUT_IDX = 0;

#define OPS_CHECK_NULL_WITH_CONTEXT(context, ptr)                 \
    do {                                                          \
        if ((ptr) == nullptr) {                                   \
            OPS_LOG_E((context)->GetNodeName(), "%s is nullptr", \
                      #ptr);                                      \
            return ge::GRAPH_FAILED;                              \
        }                                                         \
    } while (0)

static ge::graphStatus QuantMatmulDequantInferShape(gert::InferShapeContext* context) {
    const gert::Shape* xShape = context->GetInputShape(X_INPUT_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* weightScaleShape = context->GetInputShape(WEIGHT_SCALE_INPUT_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, weightScaleShape);
    gert::Shape* yShape = context->GetOutputShape(Y_OUTPUT_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, yShape);
    if (xShape->GetDimNum() != 2 || weightScaleShape->GetDimNum() != 1) {
        OPS_LOG_E(context->GetNodeName(),
                  "x must be rank 2 and weight_scale must be rank 1");
        return ge::GRAPH_FAILED;
    }
    auto M = xShape->GetDim(0);
    auto N = weightScaleShape->GetDim(0);
    if (M <= 0 || N <= 0) {
        OPS_LOG_E(context->GetNodeName(),
                  "M and N dimensions must be positive");
        return ge::GRAPH_FAILED;
    }
    gert::Shape shape{M, N};
    *yShape = shape;

    return GRAPH_SUCCESS;
}

static ge::graphStatus QuantMatmulDequantInferDataType(gert::InferDataTypeContext* context) {
    const ge::DataType xDtype = context->GetInputDataType(X_INPUT_IDX);
    context->SetOutputDataType(Y_OUTPUT_IDX, xDtype);

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdnQuantMatmulDequant)
    .InferShape(QuantMatmulDequantInferShape)
    .InferDataType(QuantMatmulDequantInferDataType);
}  // namespace ops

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
 * \file rms_norm_infershape.cpp
 * \brief
 */
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/ops_log.h"
using namespace ge;

namespace ops {

static ge::graphStatus InferShape4AdnRmsNorm(gert::InferShapeContext* context)
{
    // get input shapes
    const gert::Shape* x_shape = context->GetInputShape(0);
    OPS_LOG_E_IF_NULL(context, x_shape, return ge::GRAPH_FAILED);
    const gert::Shape* gamma_shape = context->GetInputShape(1);
    OPS_LOG_E_IF_NULL(context, gamma_shape, return ge::GRAPH_FAILED);
    // get output shapes
    gert::Shape* y_shape = context->GetOutputShape(0);
    OPS_LOG_E_IF_NULL(context, y_shape, return ge::GRAPH_FAILED);
    *y_shape = *x_shape;

    size_t x_dim_num = x_shape->GetDimNum();
    size_t gamma_dim_num = gamma_shape->GetDimNum();

    gert::Shape* rstd_shape = context->GetOutputShape(1);
    OPS_LOG_E_IF_NULL(context, rstd_shape, return ge::GRAPH_FAILED);

    rstd_shape->SetDimNum(x_dim_num);
    for (size_t i = 0; i < x_dim_num; i++) {
        if (i < x_dim_num - gamma_dim_num) {
            rstd_shape->SetDim(i, x_shape->GetDim(i));
        } else {
            rstd_shape->SetDim(i, 1);
        }
    }

    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AdnRmsNorm(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdnRmsNorm).InferShape(InferShape4AdnRmsNorm).InferDataType(InferDataType4AdnRmsNorm);
} // namespace ops
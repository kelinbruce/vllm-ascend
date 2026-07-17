/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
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
 * \file adn_reshape_and_cache_nz_proto.cpp
 * \brief
 */
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/ops_log.h"

using namespace ge;

namespace ops {
static constexpr int IDX_0 = 0;
static constexpr int IDX_1 = 1;
static constexpr int IDX_2 = 2;
static constexpr int IDX_3 = 3;

ge::graphStatus InferShape4ReshapeAndCacheNz(gert::InferShapeContext* context) {
    const gert::Shape* keyCacheShape = context->GetInputShape(IDX_2);
    const gert::Shape* valueCacheShape = context->GetInputShape(IDX_3);
    OPS_LOG_E_IF_NULL(context, keyCacheShape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, valueCacheShape, return ge::GRAPH_FAILED);
    auto y1Shape = context->GetOutputShape(IDX_0);
    auto y2Shape = context->GetOutputShape(IDX_1);
    OPS_LOG_E_IF_NULL(context, y1Shape, return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context, y2Shape, return ge::GRAPH_FAILED);
    *y1Shape = *keyCacheShape;
    *y2Shape = *valueCacheShape;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDtype4ReshapeAndCacheNz(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(IDX_0, context->GetInputDataType(IDX_2));
    context->SetOutputDataType(IDX_1, context->GetInputDataType(IDX_3));

    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(AdnReshapeAndCacheNz)
    .InferShape(InferShape4ReshapeAndCacheNz)
    .InferDataType(InferDtype4ReshapeAndCacheNz);
}

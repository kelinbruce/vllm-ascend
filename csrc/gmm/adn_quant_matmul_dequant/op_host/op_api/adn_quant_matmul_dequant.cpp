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
 * \file quant_matmul_dequant.cpp
 * \brief
 */

#include "adn_quant_matmul_dequant.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/common_types.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(AdnQuantMatmulDequant);

const aclTensor *AdnQuantMatmulDequant(const aclTensor *x, const aclTensor *weight, const aclTensor *weightScale,
    const aclTensor *bias, const aclTensor *xScale, const aclTensor *xOffset, const aclTensor *smoothScale,
    const char *xQuantMode, bool transposeWeight, const aclTensor *out, aclOpExecutor *executor)
{
    L0_DFX(AdnQuantMatmulDequant, x, weight, weightScale, bias, xScale,
        xOffset, smoothScale, xQuantMode, transposeWeight, out);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(AdnQuantMatmulDequant,
        OP_INPUT(x, weight, weightScale, bias, xScale, xOffset, smoothScale),
        OP_OUTPUT(out),
        OP_ATTR(xQuantMode, transposeWeight));
    OP_CHECK(ret ==  ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR,
        "AdnQuantMatmulDequantAiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
        return out;
}
}  // namespace l0op

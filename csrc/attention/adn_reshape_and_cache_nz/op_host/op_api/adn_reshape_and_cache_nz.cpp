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
 * \file adn_reshape_and_cache_nz.cpp
 * \brief
 */

#include "adn_reshape_and_cache_nz.h"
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
OP_TYPE_REGISTER(AdnReshapeAndCacheNz);

std::tuple<aclTensor*, aclTensor*> AdnReshapeAndCacheNz(
    const aclTensor *keyIn, const aclTensor *valueIn, const aclTensor *keyCacheIn, const aclTensor *valueCacheIn,
    const aclTensor *slotMapping, aclTensor *keyCacheOutOut, aclTensor *valueCacheOutOut, aclOpExecutor *executor)
{
    L0_DFX(AdnReshapeAndCacheNz, keyIn, valueIn, keyCacheIn,
        valueCacheIn, slotMapping, keyCacheOutOut, valueCacheOutOut);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(AdnReshapeAndCacheNz,
                                           OP_INPUT(keyIn, valueIn, keyCacheIn, valueCacheIn, slotMapping),
                                           OP_OUTPUT(keyCacheOutOut, valueCacheOutOut));
    if (ret !=  ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "AdnReshapeAndCacheNz ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return std::tuple<aclTensor*, aclTensor*>(nullptr, nullptr);
    }
    return std::make_tuple(keyCacheOutOut, valueCacheOutOut);
}
}  // namespace l0op

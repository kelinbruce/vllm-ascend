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
#ifndef OP_API_INC_RESHAPE_AND_CACHE_NZ_H_
#define OP_API_INC_RESHAPE_AND_CACHE_NZ_H_

#include <string>

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/* funtion: aclnnAdnReshapeAndCacheNzGetWorkspaceSize
 * parameters :
 * keyIn : required
 * valueIn : required
 * keyCacheIn : required
 * valueCacheIn : required
 * slotMapping : required
 * keyCacheOutOut : required
 * valueCacheOutOut : required
 * workspaceSize : size of workspace(output).
 * executor : executor context(output).
 */
ACLNN_API aclnnStatus aclnnAdnReshapeAndCacheNzGetWorkspaceSize(const aclTensor *keyIn, const aclTensor *valueIn,
    aclTensor *keyCacheIn, aclTensor *valueCacheIn, const aclTensor *slotMapping, aclTensor *keyCacheOutOut,
    aclTensor *valueCacheOutOut, uint64_t *workspaceSize, aclOpExecutor **executor);

/* funtion: aclnnReshapeAndCacheNz
 * parameters :
 * workspace : workspace memory addr(input).
 * workspaceSize : size of workspace(input).
 * executor : executor context(input).
 * stream : acl stream.
 */
ACLNN_API aclnnStatus aclnnAdnReshapeAndCacheNz(void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_RESHAPE_AND_CACHE_NZ_H_

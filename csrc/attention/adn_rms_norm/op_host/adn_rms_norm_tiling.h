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
 * \file rms_norm_tiling.h
 * \brief RmsNorm Op Tiling
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_RMS_NORM_H_
#define OPS_BUILT_IN_OP_TILING_RUNTIME_RMS_NORM_H_

#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "error/ops_error.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AdnRMSNormTilingData)
TILING_DATA_FIELD_DEF(uint64_t, num_row);
TILING_DATA_FIELD_DEF(uint64_t, num_col);
TILING_DATA_FIELD_DEF(uint64_t, num_col_align);
TILING_DATA_FIELD_DEF(uint64_t, block_factor);
TILING_DATA_FIELD_DEF(uint32_t, row_factor);
TILING_DATA_FIELD_DEF(uint32_t, ub_factor);
TILING_DATA_FIELD_DEF(uint32_t, reduce_mask);
TILING_DATA_FIELD_DEF(uint32_t, left_num);
TILING_DATA_FIELD_DEF(uint32_t, last_reduce_mask);
TILING_DATA_FIELD_DEF(uint32_t, last_left_num);
TILING_DATA_FIELD_DEF(uint32_t, rstd_size);
TILING_DATA_FIELD_DEF(uint32_t, ub_loop);
TILING_DATA_FIELD_DEF(uint32_t, col_buffer_length);
TILING_DATA_FIELD_DEF(uint32_t, multi_n_num);
TILING_DATA_FIELD_DEF(uint32_t, is_nddma);
TILING_DATA_FIELD_DEF(float, epsilon);
TILING_DATA_FIELD_DEF(float, avg_factor);
TILING_DATA_FIELD_DEF(uint8_t, is_gemma);
TILING_DATA_FIELD_DEF(uint32_t, broadcast_min);
TILING_DATA_FIELD_DEF(uint32_t, broadcast_max);
TILING_DATA_FIELD_DEF(uint32_t, block_count);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdnRmsNorm, AdnRMSNormTilingData)


struct Tiling4AdnRmsNormCompileInfo {
    uint32_t totalCoreNum = 0;
    uint64_t totalUbSize = 0;
    platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
};

class AdnRMSNormTilingInfo {
public:
    uint64_t ubSize{0};
    uint64_t numCol{0};
    uint64_t numRow{0};

    bool isSoc910B{false};
};

} // namespace optiling
#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_RMS_NORM_H_

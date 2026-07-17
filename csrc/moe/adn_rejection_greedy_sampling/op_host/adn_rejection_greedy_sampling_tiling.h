/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

#ifndef VLLM_ASCEND_ADN_REJECTION_GREEDY_SAMPLING_TILING_H
#define VLLM_ASCEND_ADN_REJECTION_GREEDY_SAMPLING_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AdnRejectionGreedySamplingTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);
    TILING_DATA_FIELD_DEF(uint32_t, totalTokens);
    TILING_DATA_FIELD_DEF(uint32_t, maxSpecLen);
    TILING_DATA_FIELD_DEF(uint32_t, alignedLen);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdnRejectionGreedySampling, AdnRejectionGreedySamplingTilingData)

struct AdnRejectionGreedySamplingCompileInfo {
    uint32_t coreNum = 0;
};

}  // namespace optiling

#endif  // VLLM_ASCEND_ADN_REJECTION_GREEDY_SAMPLING_TILING_H

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

/*!
 * \file adn_expand_tiling.h
 * \brief Tiling data for AdnExpand.
 */

#ifndef VLLM_ASCEND_ADN_EXPAND_TILING_H
#define VLLM_ASCEND_ADN_EXPAND_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(AdnExpandTilingData)
    TILING_DATA_FIELD_DEF(int32_t, replaceFrom);
    TILING_DATA_FIELD_DEF(int32_t, replaceTo);
    TILING_DATA_FIELD_DEF(uint32_t, batchSize);
    TILING_DATA_FIELD_DEF(uint32_t, outputSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdnExpand, AdnExpandTilingData)

struct AdnExpandCompileInfo {
    uint32_t coreNum = 0;
};

}  // namespace optiling

#endif  // VLLM_ASCEND_ADN_EXPAND_TILING_H

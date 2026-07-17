/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_rejection_random_sampling_tiling.h
 * \brief
 */
#ifndef adn_rejection_random_sampling_TILING_H
#define adn_rejection_random_sampling_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"

namespace optiling {

// Input Indices
constexpr uint32_t IDX_CU_NUM_DRAFT = 0;
constexpr uint32_t IDX_DRAFT_IDS = 1;
constexpr uint32_t IDX_DRAFT_PROBS = 2; // Optional
constexpr uint32_t IDX_TARGET_PROBS = 3;
constexpr uint32_t IDX_BONUS_IDS = 4;
constexpr uint32_t IDX_RECOVERED_IDS = 5;
constexpr uint32_t IDX_UNIFORM_PROBS = 6;
constexpr uint32_t IDX_IS_GREEDY = 7;

// Attr Indices
constexpr uint32_t ATTR_IDX_ALIGNED_LEN = 0;
constexpr uint32_t ATTR_IDX_VOCAB_SIZE = 1;

BEGIN_TILING_DATA_DEF(AdnRejectionRandomSamplingTilingData)
    TILING_DATA_FIELD_DEF(int32_t, aligned_len);
    TILING_DATA_FIELD_DEF(int32_t, vocab_size);
    TILING_DATA_FIELD_DEF(int32_t, no_draft_probs); // 1 if draft_probs is null, else 0
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdnRejectionRandomSampling, AdnRejectionRandomSamplingTilingData)

struct RequiredParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::StorageShape *shape;
};

struct OptionalParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::Tensor *tensor;
};

struct Tiling4AdnRejectionRandomSamplingCompileInfo {
    uint32_t coreNum;
    uint32_t ubSizePlatForm;
    platform_ascendc::SocVersion socVersion;
};

class AdnRejectionRandomSamplingTiling {
public:
    explicit AdnRejectionRandomSamplingTiling(gert::TilingContext* context) : context_(context) {};
    ~AdnRejectionRandomSamplingTiling() = default;

    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetShapeAttrsInfo();
    ge::graphStatus CheckInputLimits();
    ge::graphStatus DoOpTiling();
    ge::graphStatus PostTiling();

    gert::TilingContext *context_ = nullptr;

    // Inputs Info
    RequiredParaInfo cuNumDraftInfo_ = {nullptr, nullptr};
    OptionalParaInfo draftProbsInfo_ = {nullptr, nullptr};

    // Attrs
    int32_t alignedLen_ = 0;
    int32_t vocabSize_ = 0;

    // Calculated vars
    uint32_t batchSize_ = 0;
    uint32_t coreNum_ = 1;
    bool noDraftProbs_ = false;

    AdnRejectionRandomSamplingTilingData tilingData_;
};

} // namespace optiling
#endif // adn_rejection_random_sampling_TILING_H
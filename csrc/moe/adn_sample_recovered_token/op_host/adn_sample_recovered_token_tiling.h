/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_sample_recovered_token_tiling.h
 * \brief Tiling header for AdnSampleRecoveredToken
 */
#ifndef ADN_SAMPLE_RECOVERED_TOKEN_TILING_H
#define ADN_SAMPLE_RECOVERED_TOKEN_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"

namespace optiling {

// Input Indices
constexpr uint32_t IDX_CU_NUM_DRAFT = 0;
constexpr uint32_t IDX_DRAFT_IDS = 1;
constexpr uint32_t IDX_DRAFT_PROBS = 2; // Optional
constexpr uint32_t IDX_TARGET_PROBS = 3;
constexpr uint32_t IDX_Q = 4;

// Attr Indices
constexpr uint32_t ATTR_IDX_VOCAB_SIZE = 0;
constexpr uint32_t ATTR_IDX_MAX_SPEC_LEN = 1;

// Define Tiling Data structure
// Passed to kernel via __gm__ workspace
BEGIN_TILING_DATA_DEF(AdnSampleRecoveredTokenTilingData)
    TILING_DATA_FIELD_DEF(int32_t, vocab_size);
    TILING_DATA_FIELD_DEF(int32_t, max_spec_len);
    TILING_DATA_FIELD_DEF(int32_t, no_draft_probs); // 1 if True, 0 if False
    TILING_DATA_FIELD_DEF(int32_t, vocab_block_len);
    TILING_DATA_FIELD_DEF(int32_t, work_space_len);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdnSampleRecoveredToken, AdnSampleRecoveredTokenTilingData)

struct Tiling4AdnSampleRecoveredTokenCompileInfo {
    uint32_t coreNum;
    uint32_t ubSizePlatForm;
    platform_ascendc::SocVersion socVersion;
};

class AdnSampleRecoveredTokenTiling {
public:
    explicit AdnSampleRecoveredTokenTiling(gert::TilingContext* context) : context_(context) {};
    ~AdnSampleRecoveredTokenTiling() = default;

    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetShapeAttrsInfo();
    ge::graphStatus CheckInputLimits();
    ge::graphStatus DoOpTiling();
    ge::graphStatus PostTiling();
    uint32_t CalReduceMaxWorkspaceSize(uint32_t count);
    ge::graphStatus SetupBestVocabBlockLen();

    gert::TilingContext *context_ = nullptr;

    // Inputs Info
    const gert::StorageShape* cuNumDraftShape_ = nullptr;
    const gert::Tensor* draftProbsTensor_ = nullptr;

    // Attrs
    int32_t vocabSize_ = 0;

    // Calculated vars
    uint32_t batchSize_ = 0;
    uint32_t coreNum_ = 1;
    uint64_t ubSize_ = 0;
    int32_t maxSpecLen_ = 0;
    bool noDraftProbs_ = false;

    AdnSampleRecoveredTokenTilingData tilingData_;
};

} // namespace optiling
#endif // ADN_SAMPLE_RECOVERED_TOKEN_TILING_H

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_rejection_random_sampling_tiling.cpp
 * \brief
 */

#include <cstdint>
#include <limits>
#include <sstream>
#include "error/ops_error.h"
#include "tiling/tiling_base.h"
#include "adn_rejection_random_sampling_tiling.h"

namespace optiling {

ge::graphStatus AdnRejectionRandomSamplingTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OPS_ERR_IF(platformInfoPtr == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "GetPlatformInfo is nullptr."),
               return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAic();
    if (coreNum_ == 0) {
        coreNum_ = 1; // Safety fallback
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnRejectionRandomSamplingTiling::GetShapeAttrsInfo()
{
    // 1. Get Input Shapes
    cuNumDraftInfo_.desc = context_->GetInputDesc(IDX_CU_NUM_DRAFT);
    cuNumDraftInfo_.shape = context_->GetInputShape(IDX_CU_NUM_DRAFT);

    OPS_ERR_IF(cuNumDraftInfo_.shape == nullptr,
               OPS_LOG_E(context_->GetNodeName(), "cu_num_draft_tokens shape is nullptr"),
               return ge::GRAPH_FAILED);

    const auto& storageShape = cuNumDraftInfo_.shape->GetStorageShape();
    OPS_ERR_IF(storageShape.GetDimNum() != 1,
               OPS_LOG_E(context_->GetNodeName(), "cu_num_draft_tokens must be rank 1"),
               return ge::GRAPH_FAILED);
    const int64_t batchSize = storageShape.GetDim(0);
    OPS_ERR_IF(batchSize <= 0 || batchSize > std::numeric_limits<uint32_t>::max(),
               OPS_LOG_E(context_->GetNodeName(), "Invalid batch size: %ld", batchSize),
               return ge::GRAPH_FAILED);
    batchSize_ = static_cast<uint32_t>(batchSize);

    // 3. Check Optional Input (draft_probs)
    draftProbsInfo_.desc = context_->GetOptionalInputDesc(IDX_DRAFT_PROBS);
    draftProbsInfo_.tensor = context_->GetOptionalInputTensor(IDX_DRAFT_PROBS);

    if (draftProbsInfo_.tensor == nullptr) {
        noDraftProbs_ = true;
    } else {
        noDraftProbs_ = false;
    }

    // 4. Get Attributes
    const auto attrs = context_->GetAttrs();
    OPS_ERR_IF(attrs == nullptr, OPS_LOG_E(context_->GetNodeName(), "Attrs is nullptr"),
               return ge::GRAPH_FAILED);

    const int64_t* alignedLenPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_ALIGNED_LEN);
    OPS_ERR_IF(alignedLenPtr == nullptr, OPS_LOG_E(context_->GetNodeName(), "Attr aligned_len missing"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(*alignedLenPtr <= 0 || *alignedLenPtr > std::numeric_limits<int32_t>::max(),
               OPS_LOG_E(context_->GetNodeName(), "Invalid aligned_len: %ld", *alignedLenPtr),
               return ge::GRAPH_FAILED);
    alignedLen_ = static_cast<int32_t>(*alignedLenPtr);

    const int64_t* vocabSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_VOCAB_SIZE);
    OPS_ERR_IF(vocabSizePtr == nullptr, OPS_LOG_E(context_->GetNodeName(), "Attr vocab_size missing"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(*vocabSizePtr <= 0 || *vocabSizePtr > std::numeric_limits<int32_t>::max(),
               OPS_LOG_E(context_->GetNodeName(), "Invalid vocab_size: %ld", *vocabSizePtr),
               return ge::GRAPH_FAILED);
    vocabSize_ = static_cast<int32_t>(*vocabSizePtr);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnRejectionRandomSamplingTiling::CheckInputLimits()
{
    // Basic validation
    OPS_ERR_IF(batchSize_ == 0,
               OPS_LOG_E(context_->GetNodeName(), "Batch size cannot be 0"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnRejectionRandomSamplingTiling::DoOpTiling()
{
    // Setup Tiling Data for Kernel
    tilingData_.set_aligned_len(alignedLen_);
    tilingData_.set_vocab_size(vocabSize_);
    tilingData_.set_no_draft_probs(noDraftProbs_ ? 1 : 0);

    // Logging
    OPS_LOG_D(context_->GetNodeName(), "BatchSize: %u, SpecLen after aligned: %d, NoDraftProbs: %d",
              batchSize_, alignedLen_, noDraftProbs_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnRejectionRandomSamplingTiling::PostTiling()
{
    // Serialize Tiling Data
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    // Note(Shengyi): Set Block Dimension equal to Batch Size
    context_->SetBlockDim(batchSize_);

    // Set default tiling Key
    context_->SetTilingKey(0);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnRejectionRandomSamplingTiling::DoTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (GetShapeAttrsInfo() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (CheckInputLimits() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (DoOpTiling() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (PostTiling() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;

    return ge::GRAPH_SUCCESS;
}

// Entry function
ASCENDC_EXTERN_C ge::graphStatus AdnRejectionRandomSamplingTilingFunc(gert::TilingContext* context)
{
    AdnRejectionRandomSamplingTiling tiling(context);
    return tiling.DoTiling();
}

// Compile Info Parser
static ge::graphStatus TilingParseForAdnRejectionRandomSampling(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<Tiling4AdnRejectionRandomSamplingCompileInfo>();
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->coreNum = ascendcPlatform.GetCoreNum();
    compileInfo->socVersion = ascendcPlatform.GetSocVersion();

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSizePlatForm = static_cast<uint32_t>(ubSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AdnRejectionRandomSampling)
    .Tiling(AdnRejectionRandomSamplingTilingFunc)
    .TilingParse<Tiling4AdnRejectionRandomSamplingCompileInfo>(TilingParseForAdnRejectionRandomSampling);

} // namespace optiling

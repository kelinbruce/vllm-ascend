/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_sample_recovered_token_tiling.cc
 * \brief Tiling implementation for AdnSampleRecoveredToken
 */

#include <cstdint>
#include <limits>
#include "error/ops_error.h"
#include "tiling/tiling_base.h"
#include "adn_sample_recovered_token_tiling.h"

namespace optiling {

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t RESERVE_UB_BYTES = 8 * 1024; // 8KB fir reserve space
constexpr int32_t ALIGN_NUM = 64; // 256 Bytes / 4 Bytes (float) = 64 elements

uint32_t AdnSampleRecoveredTokenTiling::CalReduceMaxWorkspaceSize(uint32_t count)
{
    if (count == 0) return 0;
    // int32 -> 4B
    const uint32_t elementsPerBlock = 8;   // 32B / 4B = 8
    const uint32_t elementsPerRepeat = 64; // 256B / 4B = 64

    uint32_t totalSize = 0;
    uint32_t currentInputCount = count;

    // loop until one sets left (Val + Index)
    while (true) {
        // 1. Calculate the number of repeats.
        uint32_t repeatCount = (currentInputCount + elementsPerRepeat - 1) / elementsPerRepeat;

        // 2. The number of output elements, 2 for value and index.
        uint32_t outputCount = repeatCount * 2;

        // 3. Calculate the space needed, has to be multiples of 8 (elementsPerBlock).
        uint32_t alignedSize = (outputCount + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;

        // 4. Sum up.
        totalSize += alignedSize;

        // 5. Breaking condition.
        if (outputCount <= 2) {
            break;
        }
        currentInputCount = outputCount;
    }
    return totalSize;
}

ge::graphStatus AdnSampleRecoveredTokenTiling::SetupBestVocabBlockLen()
{
    if (ubSize_ <= RESERVE_UB_BYTES) {
        return ge::GRAPH_FAILED;
    }
    uint64_t availableUb = ubSize_ - RESERVE_UB_BYTES;

    // Buffers
    // - inQueueTarget (Buffer=2)
    // - inQueueQ      (Buffer=2)
    // - calcBuf       (Buffer=2)
    // - sharedTmpBuf  (Buffer=2, for reduce max)
    // - [Optional] inQueueDraft (Buffer=2)
    int dataBufferCount = 3; // Target + Q + Calc
    if (!noDraftProbs_) {
        dataBufferCount += 1; // + Draft
    }

    uint32_t maxPossibleN = availableUb / (BUFFER_NUM * 4 * dataBufferCount);
    uint32_t bestBlockLen = (maxPossibleN / ALIGN_NUM) * ALIGN_NUM;

    if (bestBlockLen == 0) bestBlockLen = ALIGN_NUM;

    // Normally, loop will be quickly ended.
    while (bestBlockLen > 0) {
        uint32_t workspaceElements = CalReduceMaxWorkspaceSize(bestBlockLen);

        uint64_t totalBytesNeeded =
            (uint64_t)BUFFER_NUM * (
                (uint64_t)dataBufferCount * bestBlockLen * 4 + // Data Buffer
                (uint64_t)workspaceElements * 4                // Workspace Buffer
            );

        if (totalBytesNeeded <= availableUb) {
            tilingData_.set_work_space_len(workspaceElements);
            break;
        }
        bestBlockLen -= ALIGN_NUM;
    }
    OPS_ERR_IF(bestBlockLen > static_cast<uint32_t>(vocabSize_),
               OPS_LOG_E(context_->GetNodeName(),
                         "The tiling block size exceeds vocab_size"),
               return ge::GRAPH_FAILED);
    tilingData_.set_vocab_block_len(bestBlockLen);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnSampleRecoveredTokenTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OPS_ERR_IF(platformInfoPtr == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context_->GetNodeName(), "GetPlatformInfo is nullptr."),
               return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAic();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    OPS_LOG_D(context_->GetNodeName(), "Detected UB Size: %lu Bytes.", ubSize_);

    if (coreNum_ == 0) {
        coreNum_ = 1; // Safety fallback
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnSampleRecoveredTokenTiling::GetShapeAttrsInfo()
{
    // 1. Get Batch Size from cu_num_draft_tokens [batch_size] dim 0
    cuNumDraftShape_ = context_->GetInputShape(IDX_CU_NUM_DRAFT);
    OPS_ERR_IF(cuNumDraftShape_ == nullptr,
               OPS_LOG_E(context_->GetNodeName(), "cu_num_draft_tokens shape is nullptr"),
               return ge::GRAPH_FAILED);

    const auto& storageShape = cuNumDraftShape_->GetStorageShape();
    OPS_ERR_IF(storageShape.GetDimNum() != 1,
               OPS_LOG_E(context_->GetNodeName(), "cu_num_draft_tokens must be rank 1"),
               return ge::GRAPH_FAILED);
    const int64_t batchSize = storageShape.GetDim(0);
    OPS_ERR_IF(batchSize <= 0 || batchSize > std::numeric_limits<uint32_t>::max(),
               OPS_LOG_E(context_->GetNodeName(), "Invalid batch size: %ld", batchSize),
               return ge::GRAPH_FAILED);
    batchSize_ = static_cast<uint32_t>(batchSize);

    // 2. Check Optional Input (draft_probs)
    // If tensor pointer is null, input is missing
    draftProbsTensor_ = context_->GetOptionalInputTensor(IDX_DRAFT_PROBS);
    if (draftProbsTensor_ == nullptr) {
        noDraftProbs_ = true;
    } else {
        noDraftProbs_ = false;
    }

    // 3. Get Attributes
    const auto attrs = context_->GetAttrs();
    OPS_ERR_IF(attrs == nullptr, OPS_LOG_E(context_->GetNodeName(), "Attrs is nullptr"), return ge::GRAPH_FAILED);

    const int64_t* vocabSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_VOCAB_SIZE);
    OPS_ERR_IF(vocabSizePtr == nullptr,
               OPS_LOG_E(context_->GetNodeName(), "Attr vocab_size missing"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(*vocabSizePtr <= 0 || *vocabSizePtr > std::numeric_limits<int32_t>::max(),
               OPS_LOG_E(context_->GetNodeName(), "Invalid vocab_size: %ld", *vocabSizePtr),
               return ge::GRAPH_FAILED);
    vocabSize_ = static_cast<int32_t>(*vocabSizePtr);

    const int64_t* maxSpecLenPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_MAX_SPEC_LEN);
    OPS_ERR_IF(maxSpecLenPtr == nullptr,
               OPS_LOG_E(context_->GetNodeName(), "Attr max_spec_len is missing"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(*maxSpecLenPtr <= 0 || *maxSpecLenPtr > std::numeric_limits<int32_t>::max(),
               OPS_LOG_E(context_->GetNodeName(), "Invalid max_spec_len: %ld", *maxSpecLenPtr),
               return ge::GRAPH_FAILED);
    maxSpecLen_ = static_cast<int32_t>(*maxSpecLenPtr);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnSampleRecoveredTokenTiling::CheckInputLimits()
{
    OPS_ERR_IF(batchSize_ == 0,
               OPS_LOG_E(context_->GetNodeName(), "Batch size cannot be 0"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnSampleRecoveredTokenTiling::DoOpTiling()
{
    // Setup Tiling Data for Kernel
    tilingData_.set_vocab_size(vocabSize_);
    tilingData_.set_no_draft_probs(noDraftProbs_ ? 1 : 0);
    tilingData_.set_max_spec_len(maxSpecLen_);

    if (SetupBestVocabBlockLen() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Logging for debug
    OPS_LOG_D(context_->GetNodeName(), "Tiling: BatchSize=%u, VocabSize=%d, NoDraftProbs=%d",
              batchSize_, vocabSize_, noDraftProbs_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnSampleRecoveredTokenTiling::PostTiling()
{
    // Serialize Tiling Data
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

    const uint64_t blockDim = static_cast<uint64_t>(batchSize_) * static_cast<uint64_t>(maxSpecLen_);
    OPS_ERR_IF(blockDim == 0 || blockDim > std::numeric_limits<uint32_t>::max(),
               OPS_LOG_E(context_->GetNodeName(), "Invalid block dimension: %lu", blockDim),
               return ge::GRAPH_FAILED);
    context_->SetBlockDim(static_cast<uint32_t>(blockDim));

    // Set default tiling Key
    context_->SetTilingKey(0);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdnSampleRecoveredTokenTiling::DoTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (GetShapeAttrsInfo() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (CheckInputLimits() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (DoOpTiling() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;
    if (PostTiling() != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;

    return ge::GRAPH_SUCCESS;
}

// Entry function
ASCENDC_EXTERN_C ge::graphStatus AdnSampleRecoveredTokenTilingFunc(gert::TilingContext* context)
{
    AdnSampleRecoveredTokenTiling tiling(context);
    return tiling.DoTiling();
}

// Compile Info Parser
static ge::graphStatus TilingParseForAdnSampleRecoveredToken(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<Tiling4AdnSampleRecoveredTokenCompileInfo>();
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->coreNum = ascendcPlatform.GetCoreNum();
    compileInfo->socVersion = ascendcPlatform.GetSocVersion();

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSizePlatForm = static_cast<uint32_t>(ubSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AdnSampleRecoveredToken)
    .Tiling(AdnSampleRecoveredTokenTilingFunc)
    .TilingParse<Tiling4AdnSampleRecoveredTokenCompileInfo>(TilingParseForAdnSampleRecoveredToken);

} // namespace optiling

/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t REJECTED_TOKEN_ID = -1;

class AdnRejectionGreedySamplingKernel {
public:
    __aicore__ inline AdnRejectionGreedySamplingKernel() = default;

    __aicore__ inline void Init(GM_ADDR cuNumDraftTokens, GM_ADDR draftTokenIds, GM_ADDR targetArgmax,
        GM_ADDR bonusTokenIds, GM_ADDR isGreedy, GM_ADDR outputTokenIds,
        const AdnRejectionGreedySamplingTilingData* tilingData)
    {
        batchSize_ = tilingData->batchSize;
        totalTokens_ = tilingData->totalTokens;
        maxSpecLen_ = tilingData->maxSpecLen;
        alignedLen_ = tilingData->alignedLen;
        requestIndex_ = GetBlockIdx();

        cuNumDraftTokensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuNumDraftTokens), batchSize_);
        draftTokenIdsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(draftTokenIds), totalTokens_);
        targetArgmaxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(targetArgmax), totalTokens_);
        bonusTokenIdsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(bonusTokenIds), batchSize_);
        isGreedyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bool*>(isGreedy), batchSize_);
        outputTokenIdsGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(outputTokenIds) + requestIndex_ * alignedLen_, alignedLen_);
    }

    __aicore__ inline void Process()
    {
        if (requestIndex_ >= batchSize_ || !HasValidCumulativeCounts()) {
            return;
        }

        for (uint32_t column = 0; column < alignedLen_; ++column) {
            outputTokenIdsGm_.SetValue(column, REJECTED_TOKEN_ID);
        }

        if (isGreedyGm_.GetValue(requestIndex_)) {
            const int32_t startIndex = requestIndex_ == 0 ? 0 : cuNumDraftTokensGm_.GetValue(requestIndex_ - 1);
            const int32_t endIndex = cuNumDraftTokensGm_.GetValue(requestIndex_);
            const int32_t draftCount = endIndex - startIndex;
            bool rejected = false;

            for (int32_t position = 0; position < draftCount; ++position) {
                const uint32_t tokenIndex = static_cast<uint32_t>(startIndex + position);
                const int32_t draftToken = draftTokenIdsGm_.GetValue(tokenIndex);
                const int32_t targetToken = static_cast<int32_t>(targetArgmaxGm_.GetValue(tokenIndex));
                outputTokenIdsGm_.SetValue(static_cast<uint32_t>(position), targetToken);
                if (draftToken != targetToken) {
                    rejected = true;
                    break;
                }
            }

            if (!rejected) {
                outputTokenIdsGm_.SetValue(
                    static_cast<uint32_t>(draftCount), bonusTokenIdsGm_.GetValue(requestIndex_));
            }
        }

        AscendC::DataCacheCleanAndInvalid<int32_t, AscendC::CacheLine::ENTIRE_DATA_CACHE>(outputTokenIdsGm_);
    }

private:
    __aicore__ inline bool HasValidCumulativeCounts()
    {
        int32_t previousEnd = 0;
        for (uint32_t index = 0; index < batchSize_; ++index) {
            const int32_t currentEnd = cuNumDraftTokensGm_.GetValue(index);
            if (currentEnd < previousEnd || currentEnd < 0 ||
                static_cast<uint32_t>(currentEnd) > totalTokens_ ||
                static_cast<uint32_t>(currentEnd - previousEnd) > maxSpecLen_) {
                return false;
            }
            previousEnd = currentEnd;
        }
        return static_cast<uint32_t>(previousEnd) == totalTokens_;
    }

    GlobalTensor<int32_t> cuNumDraftTokensGm_;
    GlobalTensor<int32_t> draftTokenIdsGm_;
    GlobalTensor<int64_t> targetArgmaxGm_;
    GlobalTensor<int32_t> bonusTokenIdsGm_;
    GlobalTensor<bool> isGreedyGm_;
    GlobalTensor<int32_t> outputTokenIdsGm_;

    uint32_t batchSize_;
    uint32_t totalTokens_;
    uint32_t maxSpecLen_;
    uint32_t alignedLen_;
    uint32_t requestIndex_;
};

}  // namespace

extern "C" __global__ __aicore__ void adn_rejection_greedy_sampling(GM_ADDR cuNumDraftTokens,
    GM_ADDR draftTokenIds, GM_ADDR targetArgmax, GM_ADDR bonusTokenIds, GM_ADDR isGreedy,
    GM_ADDR outputTokenIds, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(tilingData, tiling);
    AdnRejectionGreedySamplingKernel op;
    op.Init(cuNumDraftTokens, draftTokenIds, targetArgmax, bonusTokenIds, isGreedy, outputTokenIds, &tilingData);
    op.Process();
}

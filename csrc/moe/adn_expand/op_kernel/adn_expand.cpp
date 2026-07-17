/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * Adapted for the vLLM Ascend native csrc pipeline in 2026.
 */

#include "kernel_operator.h"

using namespace AscendC;

#define ADN_EXPAND_INT32_TILING_KEY 1
#define ADN_EXPAND_FLOAT32_TILING_KEY 2

namespace {

constexpr uint32_t USED_CORE_NUM = 1;

template <typename T>
class AdnExpandKernel {
public:
    __aicore__ inline AdnExpandKernel() = default;

    __aicore__ inline void Init(GM_ADDR inputValues, GM_ADDR cuNumTokens, GM_ADDR outputValues,
        const AdnExpandTilingData* tilingData)
    {
        replaceFrom_ = static_cast<T>(tilingData->replaceFrom);
        replaceTo_ = static_cast<T>(tilingData->replaceTo);
        batchSize_ = tilingData->batchSize;
        outputSize_ = tilingData->outputSize;

        inputValuesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputValues), batchSize_);
        cuNumTokensGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cuNumTokens), batchSize_);
        outputValuesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(outputValues), outputSize_);
    }

    __aicore__ inline void Process()
    {
        // Complete validation before the first store so invalid device-side
        // cumulative counts leave the caller-provided output untouched.
        if (!HasValidCumulativeCounts()) {
            return;
        }

        int32_t previousEnd = 0;
        for (uint32_t index = 0; index < batchSize_; ++index) {
            const T currentValue = inputValuesGm_.GetValue(index);
            const int32_t currentEnd = cuNumTokensGm_.GetValue(index);
            const int32_t count = currentEnd - previousEnd;
            const int32_t writeOffset = previousEnd;
            previousEnd = currentEnd;

            if (count == 0) {
                continue;
            }

            const T writeValue = currentValue == replaceFrom_ ? replaceTo_ : currentValue;
            for (int32_t offset = 0; offset < count; ++offset) {
                outputValuesGm_.SetValue(static_cast<uint32_t>(writeOffset + offset), writeValue);
            }
        }

        if (outputSize_ > 0) {
            AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(outputValuesGm_);
        }
    }

private:
    __aicore__ inline bool HasValidCumulativeCounts()
    {
        int32_t previousEnd = 0;
        for (uint32_t index = 0; index < batchSize_; ++index) {
            const int32_t currentEnd = cuNumTokensGm_.GetValue(index);
            if (currentEnd < 0 || currentEnd < previousEnd || static_cast<uint32_t>(currentEnd) > outputSize_) {
                return false;
            }
            previousEnd = currentEnd;
        }
        return static_cast<uint32_t>(previousEnd) == outputSize_;
    }

    GlobalTensor<T> inputValuesGm_;
    GlobalTensor<int32_t> cuNumTokensGm_;
    GlobalTensor<T> outputValuesGm_;

    T replaceFrom_;
    T replaceTo_;
    uint32_t batchSize_;
    uint32_t outputSize_;
};

}  // namespace

extern "C" __global__ __aicore__ void adn_expand(
    GM_ADDR inputValues, GM_ADDR cuNumTokens, GM_ADDR outputValues, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    if (GetBlockIdx() >= USED_CORE_NUM) {
        return;
    }
    GET_TILING_DATA(tilingData, tiling);

    // TILING_KEY_IS is parsed by the AscendC precompiler before C++ constant
    // evaluation, so its argument must expand to a numeric token.
    if (TILING_KEY_IS(ADN_EXPAND_FLOAT32_TILING_KEY)) {
        AdnExpandKernel<float> op;
        op.Init(inputValues, cuNumTokens, outputValues, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(ADN_EXPAND_INT32_TILING_KEY)) {
        AdnExpandKernel<int32_t> op;
        op.Init(inputValues, cuNumTokens, outputValues, &tilingData);
        op.Process();
    }
}

#undef ADN_EXPAND_FLOAT32_TILING_KEY
#undef ADN_EXPAND_INT32_TILING_KEY

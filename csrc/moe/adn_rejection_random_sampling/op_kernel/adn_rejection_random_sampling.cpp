#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

class AdnRejectionRandomSamplingKernel {
public:
    __aicore__ inline AdnRejectionRandomSamplingKernel() {}

    __aicore__ inline void Init(GM_ADDR cuNumDraftTokens, GM_ADDR draftTokenIds, GM_ADDR draftProbs,
                                GM_ADDR targetProbs, GM_ADDR bonusTokenIds, GM_ADDR recoveredTokenIds,
                                GM_ADDR uniformProbs, GM_ADDR isGreedy, GM_ADDR outputTokenIds,
                                const AdnRejectionRandomSamplingTilingData* tilingData)
    {
        this->alignedLen = tilingData->aligned_len;
        this->vocabSize = tilingData->vocab_size;
        this->noDraftProbs = tilingData->no_draft_probs;

        this->reqIdx = GetBlockIdx();

        cuNumDraftTokensGm.SetGlobalBuffer((__gm__ int32_t*)cuNumDraftTokens);

        int32_t startIdx = 0;
        if (this->reqIdx > 0) {
            startIdx = cuNumDraftTokensGm.GetValue(this->reqIdx - 1);
        }
        int32_t endIdx = cuNumDraftTokensGm.GetValue(this->reqIdx);
        this->numDraftTokens = endIdx - startIdx;
        this->globalTokenOffset = startIdx;

        // Setup global buffer of current request.
        draftTokenIdsGm.SetGlobalBuffer((__gm__ int32_t*)draftTokenIds + startIdx, this->numDraftTokens);
        recoveredTokenIdsGm.SetGlobalBuffer((__gm__ int32_t*)recoveredTokenIds + startIdx, this->numDraftTokens);
        uniformProbsGm.SetGlobalBuffer((__gm__ float*)uniformProbs + startIdx, this->numDraftTokens);

        // Scalar Inputs.
        bonusTokenIdsGm.SetGlobalBuffer((__gm__ int32_t*)bonusTokenIds + this->reqIdx, 1);
        isGreedyGm.SetGlobalBuffer((__gm__ bool*)isGreedy + this->reqIdx, 1);

        if (!noDraftProbs) draftProbsGm.SetGlobalBuffer((__gm__ float*)draftProbs);
        targetProbsGm.SetGlobalBuffer((__gm__ float*)targetProbs);

        // Output Global buffer, note that alignedLen must be multiple of 8 cuz token id data type is int32.
        outputTokenIdsGm.SetGlobalBuffer((__gm__ int32_t*)outputTokenIds + this->reqIdx * this->alignedLen,
            this->alignedLen);

        // Init local buffer.
        pipe.InitBuffer(inQueueDraft, BUFFER_NUM, this->alignedLen * sizeof(int32_t));
        pipe.InitBuffer(inQueueRecover, BUFFER_NUM, this->alignedLen * sizeof(int32_t));
        pipe.InitBuffer(inQueueUniform, BUFFER_NUM, this->alignedLen * sizeof(float));
        pipe.InitBuffer(outQueueResult, BUFFER_NUM, this->alignedLen * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        // Check Greedy.
        if (isGreedyGm.GetValue(0)) {
            return;
        }

        CopyIn();
        Compute();
        CopyOut();
    }

private:
    __aicore__ inline void CopyIn()
    {
        LocalTensor<int32_t> draftLocal = inQueueDraft.AllocTensor<int32_t>();
        LocalTensor<int32_t> recoverLocal = inQueueRecover.AllocTensor<int32_t>();
        LocalTensor<float> uniformLocal = inQueueUniform.AllocTensor<float>();

        // Note(Shengyi): Here we transfer token id from GM to LM one by one.
        // And SetValue() operation doesn't need to align 32 bytes in LM.
        for (int32_t i = 0; i < this->numDraftTokens; ++i) {
            draftLocal.SetValue(i, draftTokenIdsGm.GetValue(i));
            recoverLocal.SetValue(i, recoveredTokenIdsGm.GetValue(i));
            uniformLocal.SetValue(i, uniformProbsGm.GetValue(i));
        }

        inQueueDraft.EnQue(draftLocal);
        inQueueRecover.EnQue(recoverLocal);
        inQueueUniform.EnQue(uniformLocal);
    }

    __aicore__ inline void Compute()
    {
        LocalTensor<int32_t> draftLocal = inQueueDraft.DeQue<int32_t>();
        LocalTensor<int32_t> recoverLocal = inQueueRecover.DeQue<int32_t>();
        LocalTensor<float> uniformLocal = inQueueUniform.DeQue<float>();

        LocalTensor<int32_t> outLocal = outQueueResult.AllocTensor<int32_t>();

        // Initialize UB with -1, which is the mark of rejected token.
        AscendC::Duplicate(outLocal, (int32_t)-1, this->alignedLen);

        bool rejected = false;

        for (int32_t i = 0; i < this->numDraftTokens; ++i) {
            if (rejected) {
                break;
            }
            int32_t tokenId = draftLocal.GetValue(i);
            float uniformProb = uniformLocal.GetValue(i);

            // int64 for avoiding overflow.
            int64_t offset = (int64_t)(this->globalTokenOffset + i) * this->vocabSize + tokenId;

            float draftProb = 1.0f;
            if (!this->noDraftProbs) {
                draftProb = draftProbsGm.GetValue(offset);
            }
            float targetProb = targetProbsGm.GetValue(offset);

            // Sampling
            bool accept = (draftProb > 1e-6f) && ((targetProb / draftProb) >= uniformProb);

            if (accept) {
                outLocal.SetValue(i, tokenId);
            } else {
                rejected = true;
                outLocal.SetValue(i, recoverLocal.GetValue(i));
            }
        }

        // Handle bonus token if all draft tokens are accepted.
        if (!rejected) {
            int32_t bonusToken = bonusTokenIdsGm.GetValue(0);
            outLocal.SetValue(this->numDraftTokens, bonusToken);
        }

        outQueueResult.EnQue(outLocal);

        inQueueDraft.FreeTensor(draftLocal);
        inQueueRecover.FreeTensor(recoverLocal);
        inQueueUniform.FreeTensor(uniformLocal);
    }

    __aicore__ inline void CopyOut()
    {
        LocalTensor<int32_t> outLocal = outQueueResult.DeQue<int32_t>();

        // Safe to call Datacopy for GM cuz this->alignedLen is meant to be align 32 bytes.
        AscendC::DataCopy(outputTokenIdsGm, outLocal, this->alignedLen);

        outQueueResult.FreeTensor(outLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueDraft, inQueueRecover, inQueueUniform;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueResult;

    GlobalTensor<int32_t> cuNumDraftTokensGm;
    GlobalTensor<int32_t> draftTokenIdsGm;
    GlobalTensor<int32_t> recoveredTokenIdsGm;
    GlobalTensor<float> uniformProbsGm;
    GlobalTensor<int32_t> bonusTokenIdsGm;
    GlobalTensor<bool> isGreedyGm;
    GlobalTensor<int32_t> outputTokenIdsGm;

    GlobalTensor<float> draftProbsGm;
    GlobalTensor<float> targetProbsGm;

    int32_t reqIdx;
    int32_t alignedLen;
    int32_t vocabSize;
    int32_t noDraftProbs;
    int32_t numDraftTokens;
    int32_t globalTokenOffset;
};

extern "C" __global__ __aicore__ void adn_rejection_random_sampling(
    GM_ADDR cuNumDraftTokens, GM_ADDR draftTokenIds, GM_ADDR draftProbs,
    GM_ADDR targetProbs, GM_ADDR bonusTokenIds, GM_ADDR recoveredTokenIds,
    GM_ADDR uniformProbs, GM_ADDR isGreedy, GM_ADDR outputTokenIds,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    AdnRejectionRandomSamplingKernel op;
    op.Init(cuNumDraftTokens, draftTokenIds, draftProbs, targetProbs,
            bonusTokenIds, recoveredTokenIds, uniformProbs, isGreedy, outputTokenIds,
            &tilingData);
    op.Process();
}
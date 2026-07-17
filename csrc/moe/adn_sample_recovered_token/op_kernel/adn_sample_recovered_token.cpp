#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t CACHE_LINE_SIZE_FOR_INT32 = 16;

class AdnSampleRecoveredTokenKernel {
public:
    __aicore__ inline AdnSampleRecoveredTokenKernel() {}

    __aicore__ inline void Init(GM_ADDR cuNumDraftTokens, GM_ADDR draftTokenIds, GM_ADDR draftProbs,
                                GM_ADDR targetProbs, GM_ADDR q, GM_ADDR outputTokenIds,
                                const AdnSampleRecoveredTokenTilingData* tilingData)
    {
        this->vocabSize = tilingData->vocab_size;
        this->maxSpecLength = tilingData->max_spec_len;
        this->noDraftProbs = tilingData->no_draft_probs;
        this->vocabBlockLen = tilingData->vocab_block_len;
        this->workspaceLen = tilingData->work_space_len;

        // 1. Calculate metadata
        int32_t blockIdx = GetBlockIdx();
        this->reqId = blockIdx / this->maxSpecLength;
        this->posInReq = blockIdx % this->maxSpecLength;

        // 2. Get number of tokens in this req
        cuNumDraftTokensGm.SetGlobalBuffer((__gm__ int32_t*)cuNumDraftTokens);

        int32_t startIdx = 0;
        if (this->reqId > 0) {
            startIdx = cuNumDraftTokensGm.GetValue(this->reqId - 1);
        }
        int32_t endIdx = cuNumDraftTokensGm.GetValue(this->reqId);
        int32_t validLen = endIdx - startIdx;

        // 3. Early exit
        if (this->posInReq >= validLen) {
            this->isActive = false;
            return;
        }
        this->isActive = true;
        this->globalTokenIdx = startIdx + this->posInReq;

        // 4. Setup Global Buffer
        draftTokenIdsGm.SetGlobalBuffer((__gm__ int32_t*)draftTokenIds + this->globalTokenIdx);
        outputTokenIdsGm.SetGlobalBuffer((__gm__ int32_t*)outputTokenIds + (this->globalTokenIdx * CACHE_LINE_SIZE_FOR_INT32));

        targetProbsGm.SetGlobalBuffer((__gm__ float*)targetProbs + this->globalTokenIdx * this->vocabSize);
        if (!this->noDraftProbs) {
            draftProbsGm.SetGlobalBuffer((__gm__ float*)draftProbs + this->globalTokenIdx * this->vocabSize);
        }

        qGm.SetGlobalBuffer((__gm__ float*)q + this->reqId * this->vocabSize);

        // 5. Initialize Queues (Double Buffering)
        // NOTE(shengyi): Unified buffer size is 256KB on 310P and 192KB on 910.
        // So there will be maximum 8 buffer tensors with 2048 floats.
        // Total size: 2048 * 4 * 4 Bytes * 2 = 64KB, which should be safe.
        pipe.InitBuffer(inQueueTarget, BUFFER_NUM, this->vocabBlockLen * sizeof(float));
        pipe.InitBuffer(inQueueQ, BUFFER_NUM, this->vocabBlockLen * sizeof(float));
        if (!this->noDraftProbs) {
            pipe.InitBuffer(inQueueDraft, BUFFER_NUM, this->vocabBlockLen * sizeof(float));
        }

        pipe.InitBuffer(calcBuf, BUFFER_NUM, this->vocabBlockLen * sizeof(float));
        pipe.InitBuffer(sharedTmpBuf, BUFFER_NUM, this->workspaceLen * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (!this->isActive) return;
        this->currentDraftTokenId = draftTokenIdsGm.GetValue(0);
        this->maxScore = -1e20f;
        this->bestVocabId = 0;

        int32_t loopCount = (this->vocabSize + this->vocabBlockLen - 1) / this->vocabBlockLen;

        // Overlapping CopyIn(i+1) and Compute(i).
        for (int32_t j = 0; j < loopCount; ++j) {
            CopyIn(j);
            Compute(j);
        }
        outputTokenIdsGm.SetValue(0, this->bestVocabId);
    }

private:
    // Stage 1: Alloc -> DataCopy -> EnQue
    __aicore__ inline void CopyIn(int32_t loopIdx)
    {
        int32_t currentVocabStart = loopIdx * this->vocabBlockLen;
        int32_t currentBlockLen = this->vocabBlockLen;
        if (currentVocabStart + currentBlockLen > this->vocabSize) {
            currentVocabStart = this->vocabSize - currentBlockLen;
        }

        // 1. Target Probs
        LocalTensor<float> targetLocal = inQueueTarget.AllocTensor<float>();
        DataCopy(targetLocal, targetProbsGm[currentVocabStart], currentBlockLen);
        inQueueTarget.EnQue(targetLocal);

        // 2. Q, random noise
        LocalTensor<float> qLocal = inQueueQ.AllocTensor<float>();
        DataCopy(qLocal, qGm[currentVocabStart], currentBlockLen);
        inQueueQ.EnQue(qLocal);

        // 3. Draft Probs (Optional)
        if (!this->noDraftProbs) {
            LocalTensor<float> draftLocal = inQueueDraft.AllocTensor<float>();
            DataCopy(draftLocal, draftProbsGm[currentVocabStart], currentBlockLen);
            inQueueDraft.EnQue(draftLocal);
        }
    }

    // Stage 2：DeQue -> Compute -> FreeTensor
    __aicore__ inline void Compute(int32_t loopIdx)
    {
        int32_t currentVocabStart = loopIdx * this->vocabBlockLen;
        int32_t currentBlockLen = this->vocabBlockLen;
        if (currentVocabStart + currentBlockLen > this->vocabSize) {
            currentVocabStart = this->vocabSize - currentBlockLen;
        }

        LocalTensor<float> targetLocal = inQueueTarget.DeQue<float>();
        LocalTensor<float> qLocal = inQueueQ.DeQue<float>();
        LocalTensor<float> draftLocal;
        if (!this->noDraftProbs) {
            draftLocal = inQueueDraft.DeQue<float>();
        }

        LocalTensor<float> calcLocal = calcBuf.AllocTensor<float>();

        if (this->noDraftProbs) {
            if (this->currentDraftTokenId >= currentVocabStart &&
                this->currentDraftTokenId < currentVocabStart + currentBlockLen) {
                int32_t localOffset = this->currentDraftTokenId - currentVocabStart;
                targetLocal.SetValue(localOffset, 0.0f);
            }
            DataCopy(calcLocal, targetLocal, currentBlockLen);
        } else {
            Sub(calcLocal, targetLocal, draftLocal, currentBlockLen);
            Maxs(calcLocal, calcLocal, 0.0f, currentBlockLen);
        }

        Div(calcLocal, calcLocal, qLocal, currentBlockLen);

        // 4. ReduceMax
        LocalTensor<float> tmpLocal = sharedTmpBuf.AllocTensor<float>();
        ReduceMax(targetLocal, calcLocal, tmpLocal, currentBlockLen, true);
        sharedTmpBuf.FreeTensor(tmpLocal);

        float chunkMax = targetLocal.GetValue(0);
        float chunkIndexFloat = targetLocal.GetValue(1);
        uint32_t chunkIndex = *reinterpret_cast<uint32_t*>(&chunkIndexFloat);

        if (chunkMax > this->maxScore) {
            this->maxScore = chunkMax;
            this->bestVocabId = currentVocabStart + (int32_t)chunkIndex;
        }

        // 5. Free tensor.
        inQueueTarget.FreeTensor(targetLocal);
        inQueueQ.FreeTensor(qLocal);
        if (!this->noDraftProbs) {
            inQueueDraft.FreeTensor(draftLocal);
        }
        calcBuf.FreeTensor(calcLocal);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueTarget, inQueueQ, inQueueDraft;
    TQue<QuePosition::VECOUT, BUFFER_NUM> calcBuf;
    TQue<QuePosition::VECCALC, BUFFER_NUM> sharedTmpBuf;

    GlobalTensor<int32_t> cuNumDraftTokensGm;
    GlobalTensor<int32_t> draftTokenIdsGm;
    GlobalTensor<int32_t> outputTokenIdsGm;
    GlobalTensor<float> targetProbsGm;
    GlobalTensor<float> draftProbsGm;
    GlobalTensor<float> qGm;

    int32_t vocabSize;
    int32_t maxSpecLength;
    int32_t noDraftProbs;
    int32_t vocabBlockLen;
    int32_t workspaceLen;

    int32_t reqId;
    int32_t posInReq;
    int32_t globalTokenIdx;
    bool isActive;

    int32_t currentDraftTokenId;
    float maxScore;
    // NOTE(shengyi): the reason we use a scalar unit for storing the best result is that
    // we have to find a global best from all the local best during tiling process. And we
    // copy from scalar unit to GM, it makes code much more readable.
    int32_t bestVocabId;
};

extern "C" __global__ __aicore__ void adn_sample_recovered_token(
    GM_ADDR cuNumDraftTokens, GM_ADDR draftTokenIds, GM_ADDR draftProbs,
    GM_ADDR targetProbs, GM_ADDR q, GM_ADDR outputTokenIds,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    AdnSampleRecoveredTokenKernel op;
    op.Init(cuNumDraftTokens, draftTokenIds, draftProbs, targetProbs, q, outputTokenIds, &tilingData);
    op.Process();
}
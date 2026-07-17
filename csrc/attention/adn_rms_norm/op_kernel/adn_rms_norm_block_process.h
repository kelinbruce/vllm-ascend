/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file adn_rms_norm_block_process.h
 * \brief adn rms norm 310 block process h file
 */
#ifndef _ADN_RMS_NORM_310_BLOCK_PROCESS_
#define _ADN_RMS_NORM_310_BLOCK_PROCESS_
#include "adn_rms_norm_base.h"

namespace AdnRmsNorm {
using namespace AscendC;

constexpr uint32_t UB_SIZE = 8192;
constexpr uint32_t BUFFER_UNIT_SIZE = 128;
constexpr uint32_t SPECIAL_VALUE = 2048;

template <typename T, typename T_GAMMA>
class KernelRmsNormBlock : KernelRmsNormBase<T, T_GAMMA> {
public:
    __aicore__ inline KernelRmsNormBlock() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, const AdnRMSNormTilingData* tiling)
    {
        ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
        InitVar(tiling);

        blockIdx_ = GetBlockIdx();
        uint32_t block_per_core = block_count / GetBlockNum();
        if (blockIdx_ < block_count % GetBlockNum()) {
            this->row_work = (block_per_core + 1)*64;
            core_offset = blockIdx_ * row_work;
        } else if (blockIdx_ >=block_count % GetBlockNum() && blockIdx_ != GetBlockNum() - 1) {
            this->row_work = block_per_core * 64;
        core_offset = (block_count % GetBlockNum()) * (block_per_core+1)*64 +
            (blockIdx_ - block_count % GetBlockNum()) * block_per_core*64;
        } else { //last core
        core_offset = (block_count % GetBlockNum()) * (block_per_core + 1) * 64 +
            (blockIdx_ - block_count % GetBlockNum()) * block_per_core*64;
            this->row_work = num_row - core_offset;
        }
        // get start index for current core, core parallel
        xGm.SetGlobalBuffer((__gm__ T*)x + core_offset * num_col, row_work * num_col);
        gammaGm.SetGlobalBuffer((__gm__ T_GAMMA*)gamma, num_col);
        yGm.SetGlobalBuffer((__gm__ T*)y + core_offset * num_col, row_work * num_col);
        rstdGm.SetGlobalBuffer((__gm__ float*)rstd + core_offset, row_work);

        pipe.InitBuffer(inQueueX, DOUBLE_BUFFER_NUM, UB_SIZE * sizeof(T));
        pipe.InitBuffer(inQueueGamma, BUFFER_NUM, UB_SIZE * sizeof(T_GAMMA));
        pipe.InitBuffer(outQueueY, DOUBLE_BUFFER_NUM, UB_SIZE * sizeof(T));
        if (std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value || is_gemma == 1) {
            pipe.InitBuffer(x_fp32_buf, DOUBLE_BUFFER_NUM, UB_SIZE * sizeof(float));
        }
        pipe.InitBuffer(sqx_buf, DOUBLE_BUFFER_NUM, UB_SIZE * sizeof(float));
        pipe.InitBuffer(reduce_fp32_buf, DOUBLE_BUFFER_NUM, UB_SIZE / BUFFER_UNIT_SIZE * 16 * sizeof(float));
        pipe.InitBuffer(outQueueRstd, DOUBLE_BUFFER_NUM, UB_SIZE / BUFFER_UNIT_SIZE * sizeof(float));
        //float16 ub used 221696 , fp32 ub used 238080
        pipe.InitBuffer(BroadcastSharedTmpBuf, SPECIAL_VALUE * sizeof(uint8_t)); //min_value 334
        sharedTmpBuffer = BroadcastSharedTmpBuf.Get<uint8_t>();
    }

    __aicore__ inline void InitVar(const AdnRMSNormTilingData* tiling)
    {
        is_gemma = tiling->is_gemma;
        num_row = tiling->num_row;
        num_col = tiling->num_col;
        block_factor = tiling->block_factor;
        row_factor = tiling->row_factor;
        ub_factor = tiling->ub_factor;
        epsilon = tiling->epsilon;
        min_value = tiling->broadcast_min;
        max_value = tiling->broadcast_max;
        block_count = tiling->block_count;
        if (num_col != 0) {
            avg_factor = (float)1.0 / num_col;
        } else {
            avg_factor = 0;
        }

        num_row_align = ROUND_UP(num_row, NUM_PER_BLK_FP32);
    }
    __aicore__ inline void Process()
    {
        uint32_t row_ = row_work>UB_SIZE/num_col? UB_SIZE/num_col: row_work;
        CopyInBroadCastGamma(row_);
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.DeQue<T_GAMMA>();
        uint32_t i_o_max = CeilDiv(row_work, row_factor); //UB_SIZE/num_col ==row_factor
        uint32_t row_tail = row_work - (i_o_max - 1) * row_factor;
        uint32_t pingPongFlag = 0;
        for (uint32_t i_o = 0; i_o < i_o_max - 1; i_o++) {
            BlockProcess(i_o, row_factor, gammaLocal, pingPongFlag);
            pingPongFlag = !pingPongFlag;
        }
        BlockProcess(i_o_max - 1, row_tail, gammaLocal, pingPongFlag);
        inQueueGamma.FreeTensor(gammaLocal);
        }

    __aicore__ inline void BlockProcess(uint32_t i_o, uint32_t calc_row_num,
        LocalTensor<T_GAMMA>& gammaLocal, uint32_t pingPongFlag)
    {
        LocalTensor<float> reduce_fp32 = outQueueRstd.AllocTensor<float>();
#if defined(__CCE_AICORE__) && __CCE_AICORE__  == 200
            Duplicate(reduce_fp32, (float)0.0, ROUND_UP(calc_row_num, NUM_PER_BLK_FP32));
#endif
        uint32_t gm_bias = i_o * row_factor *num_col;
        eventId = pingPongFlag ? EVENT_ID0 : EVENT_ID1;
        SetFlag<HardEvent::MTE3_MTE2>(eventId);
        WaitFlag<HardEvent::MTE3_MTE2>(eventId);
        CopyInX(gm_bias, calc_row_num); //copyIn x calc_row_num * col_num
        LocalTensor<T> xLocal = inQueueX.DeQue<T>();
        LocalTensor<float> sqx = sqx_buf.AllocTensor<float>();
        LocalTensor<float> xBufFp32;
        // 1. Cast x and Cal x^2
        if constexpr (is_same<T, float>::value) {
            Mul(sqx, xLocal, xLocal, num_col*calc_row_num);
            sqx_buf.EnQue(sqx);
        } else {
            xBufFp32 = x_fp32_buf.AllocTensor<float>();
            Cast(xBufFp32, xLocal, RoundMode::CAST_NONE, num_col*calc_row_num);
            inQueueX.FreeTensor(xLocal);
            PipeBarrier<PIPE_V>();
            Mul(sqx, xBufFp32, xBufFp32, num_col*calc_row_num);
            x_fp32_buf.EnQue(xBufFp32);
            sqx_buf.EnQue(sqx);
        }
        PipeBarrier<PIPE_V>();

        // // 2. reducesum(x^2)
        LocalTensor<float> block_reduce_fp32 = reduce_fp32_buf.AllocTensor<float>();
        sqx = sqx_buf.DeQue<float>();

        BlockReduceSum<float>(block_reduce_fp32, sqx, calc_row_num*2, 64, 1, 1, 8); //add 8 elements per data block
        PipeBarrier<PIPE_V>();
        //add 16 elemts per repeats
        WholeReduceSum<float, true>(reduce_fp32, block_reduce_fp32, 16, calc_row_num, 1, 1, 2);
        PipeBarrier<PIPE_V>();
        //3. Rstd = 1 / sqrt(1 / reduceDim * reducesum(x^2) + eps)
        Muls(block_reduce_fp32, reduce_fp32, avg_factor, calc_row_num);
        PipeBarrier<PIPE_V>();
        Adds(reduce_fp32, block_reduce_fp32, epsilon, calc_row_num);
        PipeBarrier<PIPE_V>();
        Sqrt(reduce_fp32, reduce_fp32, calc_row_num);
        PipeBarrier<PIPE_V>();
        Duplicate(block_reduce_fp32, ONE, calc_row_num);
        PipeBarrier<PIPE_V>();
        Div(reduce_fp32, block_reduce_fp32, reduce_fp32, calc_row_num);
        PipeBarrier<PIPE_V>();
        outQueueRstd.EnQue(reduce_fp32);
        reduce_fp32_buf.FreeTensor(block_reduce_fp32);
        //4. copyout Rstd
        CopyOutRstd(i_o, calc_row_num);
        // 5. Y = x * rstd * gamma
        const uint32_t dstgamaShape_[] = {64, num_col};
        const uint32_t srcgamaShape_[] = {64, 1};
        Broadcast<float, 2, 1, false>(sqx, reduce_fp32, dstgamaShape_, srcgamaShape_, sharedTmpBuffer);
        PipeBarrier<PIPE_V>();
        outQueueRstd.FreeTensor(reduce_fp32);
        if constexpr (is_same<T, float>::value) {// fp32 use inQueueX store x
            Mul(sqx, xLocal, sqx, calc_row_num*num_col);
            inQueueX.FreeTensor(xLocal);
        } else {
            xBufFp32 = x_fp32_buf.DeQue<float>();// fp16/bf16 use xFp32Buf store x
            Mul(sqx, xBufFp32, sqx, calc_row_num*num_col);
            x_fp32_buf.FreeTensor(xBufFp32);
        }

        ComputeMulGammaCast(gammaLocal, sqx, calc_row_num*num_col);
        sqx_buf.FreeTensor(sqx);
        CopyOutY(gm_bias, calc_row_num*num_col);
    }

private:
    __aicore__ inline void CopyInX(uint32_t gm_bias, uint32_t calc_row_num)
    {
        LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
        DataCopyCustom<T>(xLocal, xGm[gm_bias], num_col*calc_row_num);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void CopyInBroadCastGamma(uint32_t elementNum)
    {
        LocalTensor<T_GAMMA> gammaLocal = inQueueGamma.AllocTensor<T_GAMMA>();
        DataCopyCustom<T_GAMMA>(gammaLocal, gammaGm, num_col);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        const uint32_t dstgamaShape_[] = {elementNum, num_col};
        const uint32_t srcgamaShape_[] = {1, num_col};
        Broadcast<T_GAMMA, 2, 0, true>(gammaLocal, gammaLocal, dstgamaShape_, srcgamaShape_, sharedTmpBuffer);
        inQueueGamma.EnQue(gammaLocal);
    }

    __aicore__ inline void ComputeMulGammaCast(LocalTensor<T_GAMMA> gammaLocal,
        LocalTensor<float> sqx, uint32_t elementNum)
    {
        LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();

        if constexpr (is_same<T, float>::value) {
            if (is_gemma == 1) {
                Adds(gammaLocal, gammaLocal, static_cast<float>(1.0), elementNum);
                PipeBarrier<PIPE_V>();
                Mul(yLocal, sqx, gammaLocal, elementNum);
            } else {
                Mul(yLocal, sqx, gammaLocal, elementNum);
            }
        } else {
            if constexpr (IS_MIX_DTYPE) {
                Mul(sqx, sqx, gammaLocal, elementNum);
            } else {
                LocalTensor<float> gammaFp32 = x_fp32_buf.AllocTensor<float>();
                Cast(gammaFp32, gammaLocal, RoundMode::CAST_NONE, elementNum);
                PipeBarrier<PIPE_V>();
                if (is_gemma == 1) {
                    Adds(gammaFp32, gammaFp32, static_cast<float>(1.0), elementNum);
                    PipeBarrier<PIPE_V>();
                }
                x_fp32_buf.EnQue<float>(gammaFp32);
                gammaFp32 = x_fp32_buf.DeQue<float>();
                Mul(sqx, sqx, gammaFp32, elementNum);
                x_fp32_buf.FreeTensor(gammaFp32);
            }
            PipeBarrier<PIPE_V>();
            if constexpr (is_same<T, half>::value) {
                Cast(yLocal, sqx, RoundMode::CAST_NONE, elementNum);
            } else {
                Cast(yLocal, sqx, RoundMode::CAST_RINT, elementNum);
            }
        }

        outQueueY.EnQue<T>(yLocal);
    }

    __aicore__ inline void CopyOutRstd(uint32_t outer_progress, uint32_t num)
    {
        LocalTensor<float> rstdLocal = outQueueRstd.DeQue<float>();
        uint32_t copyRstdNumAlgin32 = ROUND_UP(num, NUM_PER_BLK_FP32);
#if __CCE_AICORE__ == 220
            DataCopyCustom<float>(rstdGm[outer_progress * row_factor], rstdLocal, num);
#else
            DataCopy(rstdGm[outer_progress * row_factor], rstdLocal, copyRstdNumAlgin32);
#endif
    }

    __aicore__ inline void CopyOutY(uint32_t progress, uint32_t element_num)
    {
        LocalTensor<T> yLocal = outQueueY.DeQue<T>();
        DataCopyCustom<T>(yGm[progress], yLocal, element_num);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;
    // create queues for input, in this case depth is equal to buffer num
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGamma;
    // create queues for output, in this case depth is equal to buffer num
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueY;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> outQueueRstd;

    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> x_fp32_buf;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER_NUM> sqx_buf;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> reduce_fp32_buf;
    TBuf<TPosition::VECCALC> outTmpZeroBuf;
    TBuf<TPosition::VECCALC> BroadcastSharedTmpBuf;
    GlobalTensor<T> xGm;
    GlobalTensor<T_GAMMA> gammaGm;
    GlobalTensor<T> yGm;
    GlobalTensor<float> rstdGm;
    LocalTensor<uint8_t>sharedTmpBuffer;
    event_t eventId;
    uint32_t num_row;
    uint32_t num_col;
    uint32_t block_factor; // number of calculations rows on each core
    uint32_t row_factor;
    uint32_t ub_factor;
    uint32_t num_row_align;
    float epsilon;
    float avg_factor;
    int32_t blockIdx_;
    uint32_t row_work = 1;
    uint8_t is_gemma = 0;
    uint32_t min_value;
    uint32_t max_value;
    uint32_t core_offset;
    uint32_t block_count;
};
}
#endif // RMS_NORM_H_
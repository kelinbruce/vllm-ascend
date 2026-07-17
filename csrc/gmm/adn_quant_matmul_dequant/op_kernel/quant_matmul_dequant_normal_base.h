/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file quant_matmul_dequant_normal_base.h
 * \brief
 */
#ifndef _ASCENDC_QUANT_MATMUL_DEQUANT_NORMAL_BASE_H_
#define _ASCENDC_QUANT_MATMUL_DEQUANT_NORMAL_BASE_H_

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "quant_matmul_dequant_gemv.h"
using namespace AscendC;

namespace AscendC {
class AdnQuantMatmulDequantNormalBase : public AdnQuantMatmulDequantGemv {
public:
    __aicore__ inline AdnQuantMatmulDequantNormalBase() {}

protected:
    __aicore__ inline void ProcessX()
    {
        if (processXKloop == 0) {
            return;
        }

        DataCopyParams repeatParamsHalf;
        DataCopyParams repeatParamsHalfScale;
        DataCopyParams repeatParamsInt8;
        DataCopyParams repeatParamsFloat;
        UnaryRepeatParams unaryParamsH2I8;
        UnaryRepeatParams unaryParamsH2F;
        UnaryRepeatParams unaryParamsF2I;
        UnaryRepeatParams unaryParams;
        TransDataTo5HDParams transDataParamsX;
        BinaryRepeatParams binaryParams;
        int32_t fracMIdx_ = -1;
        uint64_t mulAlignMask[NUMBER_2] = {tilingData->ubKMask, 0};
        float pertokenScale[NM_FRACTAL_INT8];
        unaryParamsH2I8.dstRepStride = HALF_DEFAULT_REPEAT_STRIDE;
        unaryParamsH2F.srcRepStride = HALF_DEFAULT_REPEAT_STRIDE;
        if (tilingData->dynamicQuant) {
            repeatParamsFloat.blockLen = NM_FRACTAL_INT8;
        } else {
            repeatParamsFloat.blockLen = NM_FRACTAL_INT8 / FLOAT_PERBLOCK;
        }
        SetFlag<HardEvent::V_MTE2>(eventIdVToMTE2[0]);
        SetFlag<HardEvent::MTE3_V>(eventIdMTE3ToV[0]);
        SetFlag<HardEvent::MTE3_V>(eventIdMTE3ToV[1]);
        SetMaskCount();
        for (int32_t i = 0; i < processXKloop; i++) {
            uint32_t totalIdx = (block_id * processXKloop + i);
            if (totalIdx >= (processXKloopPerfracM * fracM)) {
                totalIdx = processXKloopPerfracM * fracM - 1;
            }
            uint32_t fracMIdx = totalIdx / processXKloopPerfracM;
            uint32_t kIdx = totalIdx % processXKloopPerfracM;

            uint32_t mOffset = fracMIdx * NM_FRACTAL_INT8 * tilingData->originK;
            uint32_t mOffsetAlignedK = fracMIdx * NM_FRACTAL_INT8 * tilingData->originKAligned32;
            uint32_t realBaseKAligned32 = processXKBaseN;
            realBaseKAligned32 -= (kIdx >= processXKTailN) ? K_FRACTAL_INT8 : 0;
            if (realBaseKAligned32 == 0) {
                isSkipPreloadW = true;
                continue;
            }
            uint32_t realBaseK = realBaseKAligned32;
            if (realBaseK == INT8_PERBLOCK) {
                if (kIdx == (processXKTailN - 1)) realBaseK -= tilingData->originKAligned32 - tilingData->originK;
            } else if (
                kIdx == processXKloopPerfracM-1) realBaseK -= tilingData->originKAligned32 - tilingData->originK;
            uint32_t kOffset = kIdx * processXKBaseN;
            kOffset -= (kIdx > processXKTailN) ? K_FRACTAL_INT8 * (kIdx - processXKTailN) : 0;
            uint32_t kOffsetZN = kOffset * NM_FRACTAL_INT8;
            uint32_t realBaseM = (fracMIdx == (fracM - 1)) ? tailM : NM_FRACTAL_INT8;

            if (tilingData->perToken && fracMIdx_ != (int)fracMIdx) {
                uint32_t pertoken_offset = fracMIdx * NM_FRACTAL_INT8 *
                    (tilingData->dynamicQuant ? FLOAT_PERBLOCK : 1);
                SetFlag<HardEvent::V_MTE2>(eventIdVToMTE2[1]);
                WaitFlag<HardEvent::V_MTE2>(eventIdVToMTE2[1]);
                DataCopy<float>(ubXScaleFloat, xScaleGm[pertoken_offset], repeatParamsFloat);
                SetFlag<HardEvent::MTE2_S>(eventIdMTE2ToS[0]);
            }

            WaitFlag<HardEvent::V_MTE2>(eventIdVToMTE2[0]);
            if (tilingData->smoothScale) {
                repeatParamsHalfScale.blockLen = realBaseK / HALF_PERBLOCK;
                DataCopy<half>(ubSmoothScale, smoothScaleGm[kOffset], repeatParamsHalfScale);
            }
            repeatParamsHalf.blockCount = realBaseM;
            repeatParamsHalf.blockLen = realBaseK / HALF_PERBLOCK;
            repeatParamsHalf.srcStride = (tilingData->originK - realBaseK) / HALF_PERBLOCK;
            repeatParamsHalf.dstStride = (processXKBaseN - realBaseK) / HALF_PERBLOCK;
            DataCopy<half>(ubXHalfND, xGm[kOffset + mOffset], repeatParamsHalf);
            SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV[0]);

            if (i == processXKloop - 1 && tilingData->smoothScale && !tilingData->perToken
                && realSingleCoreM != 0 && realSingleCoreN != 0) {
                isSkipPreloadW = false;
                DataCopyParams repeatParamsW;
                repeatParamsW.blockLen = baseN * NM_FRACTAL_INT8 * K_FRACTAL_INT8 / INT8_PERBLOCK;
                repeatParamsW.srcStride = (tilingData->fracN - baseN) *
                    NM_FRACTAL_INT8 * K_FRACTAL_INT8 / INT8_PERBLOCK;
                repeatParamsW.blockCount = baseK;
                PipeBarrier<PIPE_MTE2>();
                DataCopy<int8_t>(l1W_DB[0], quantizedWeightGm[(globalOffsetN) *
                    NM_FRACTAL_INT8 * K_FRACTAL_INT8], repeatParamsW);
                SetFlag<HardEvent::MTE2_MTE1>(eventIdMTE2ToMTE1[0]);
                WaitFlag<HardEvent::MTE2_MTE1>(eventIdMTE2ToMTE1[0]);
                LoadData2dParams loadData2DW;
                loadData2DW.srcStride = 1;
                loadData2DW.ifTranspose = false;
                loadData2DW.repeatTimes = baseK * baseN;
                LoadData<int8_t>(l0bW_DB[0], l1W_DB[0], loadData2DW);
                uint32_t realBaseKPreload = baseK - ((1 < baseKTail) ? 0 : 1);
                if (baseKNum > 1 && realBaseKPreload != 0) {
                    repeatParamsW.blockCount = realBaseKPreload;
                    DataCopy<int8_t>(l1W_DB[1], quantizedWeightGm[(baseK * tilingData->fracN + globalOffsetN) *
                        NM_FRACTAL_INT8 * K_FRACTAL_INT8], repeatParamsW);
                    SetFlag<HardEvent::MTE2_MTE1>(eventIdMTE2ToMTE1[1]);
                    WaitFlag<HardEvent::MTE2_MTE1>(eventIdMTE2ToMTE1[1]);
                    loadData2DW.repeatTimes = realBaseKPreload * baseN;
                    LoadData<int8_t>(l0bW_DB[1], l1W_DB[1], loadData2DW);
                }
            }

            WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV[0]);
            SetVectorMask<half, MaskMode::COUNTER>(NM_FRACTAL_INT8 * processXKBaseN);
            Cast<float, half, false>(ubXFloatND, ubXHalfND, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, unaryParamsH2F);

            if (tilingData->smoothScale) {
                SetVectorMask<half, MaskMode::COUNTER>(realBaseKAligned32);
                Cast<float, half, false>(ubSmoothScaleFloat, ubSmoothScale,
                    RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, unaryParamsH2F);
                PipeBarrier<PIPE_V>();
                uint32_t mulOffset = 0;
                for (int32_t k = 0; k < NM_FRACTAL_INT8; k++) {
                Mul<float, false>(ubXFloatND[mulOffset], ubXFloatND[mulOffset],
                    ubSmoothScaleFloat, MASK_PLACEHOLDER, 1, binaryParams);
                    mulOffset += processXKBaseN;
                }
            }

            PipeBarrier<PIPE_V>();
            if (tilingData->perToken) {
                SetVectorMask<half, MaskMode::COUNTER>(realBaseKAligned32);
                uint32_t mulOffset = 0;
                if (fracMIdx_ != (int)fracMIdx) {
                    WaitFlag<HardEvent::MTE2_S>(eventIdMTE2ToS[0]);
                }
                for (int32_t k = 0; k < NM_FRACTAL_INT8; k++) {
                    if (fracMIdx_ != (int)fracMIdx) {
                        if (tilingData->dynamicQuant) {
                            pertokenScale[k] = FLOAT_1 / ubXScaleFloat.GetValue(k * FLOAT_PERBLOCK);
                        } else {
                            pertokenScale[k] = FLOAT_1 / ubXScaleFloat.GetValue(k);
                        }
                    }
                    Muls<float, false>(ubXFloatND[mulOffset], ubXFloatND[mulOffset],
                        pertokenScale[k], MASK_PLACEHOLDER, 1, unaryParams);
                    mulOffset += processXKBaseN;
                }
                fracMIdx_ = fracMIdx;
            } else {
                SetVectorMask<half, MaskMode::COUNTER>(NM_FRACTAL_INT8 * processXKBaseN);
                Muls<float, false>(ubXFloatND, ubXFloatND, x_scale_quant, MASK_PLACEHOLDER, 1, unaryParams);
            }

            if (realBaseK != realBaseKAligned32) {
                PipeBarrier<PIPE_V>();
                SetMaskNorm();
                uint32_t mulOffset = 0;
                for (int32_t k = 0; k < NM_FRACTAL_INT8; k++) {
                    Duplicate<float>(ubXFloatND[mulOffset + realBaseKAligned32 - K_FRACTAL_INT8],
                        FLOAT_0, mulAlignMask, 1, DEFAULT_BLK_STRIDE, DEFAULT_REPEAT_STRIDE);
                    mulOffset += processXKBaseN;
                }
                SetMaskCount();
            }

            SetVectorMask<half, MaskMode::COUNTER>(NM_FRACTAL_INT8 * processXKBaseN);
            PipeBarrier<PIPE_V>();
            Cast<int32_t, float, false>(ubXFloatND.ReinterpretCast<int32_t>(), ubXFloatND,
                RoundMode::CAST_RINT, MASK_PLACEHOLDER, 1, unaryParamsF2I);
            PipeBarrier<PIPE_V>();
            SetDeqScale((half)1.000000e+00f);
            Cast<half, int32_t, false>(ubXHalfND, ubXFloatND.ReinterpretCast<int32_t>(),
                RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, unaryParamsH2I8);

            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(eventIdMTE3ToV[0]);
            transDataParamsX.repeatTimes = realBaseKAligned32 / HALF_PERBLOCK;
            transDataParamsX.dstRepStride = NUMBER_16;
            transDataParamsX.srcRepStride = 1;
            TransDataTo5HD<half>(ZNLocalList, NDLocalList, transDataParamsX);
            SetFlag<HardEvent::V_MTE2>(eventIdVToMTE2[0]);

            PipeBarrier<PIPE_V>();
            SetVectorMask<half, MaskMode::COUNTER>(NM_FRACTAL_INT8 * realBaseKAligned32);
            Cast<int8_t, half, false>(ubXInt8ZN, ubXHalfZN,
                RoundMode::CAST_ROUND, MASK_PLACEHOLDER, 1, unaryParamsH2I8);
            SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3[0]);

            WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3[0]);
            repeatParamsInt8.blockLen = realBaseKAligned32 * NM_FRACTAL_INT8 / INT8_PERBLOCK;
            DataCopy<int8_t>(xZNGM[kOffsetZN + mOffsetAlignedK], ubXInt8ZN, repeatParamsInt8);
            SetFlag<HardEvent::MTE3_V>(eventIdMTE3ToV[0]);
        }
        WaitFlag<HardEvent::MTE3_V>(eventIdMTE3ToV[0]);
        WaitFlag<HardEvent::MTE3_V>(eventIdMTE3ToV[1]);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMTE2[0]);
        SetMaskNorm();
        ResetMask();
    }

    __aicore__ inline void CopyWSkip(uint32_t i, uint32_t j, uint32_t k,
        uint32_t pingpong, uint32_t pingpong2, uint32_t realBaseK,
        uint32_t realBaseN, uint32_t offsetK, uint32_t offsetN)
    {
        if (i != 0 || j != 0 || k > 1 || !tilingData->smoothScale || tilingData->perToken || isSkipPreloadW) {
            LoadData2dParams loadData2DW;
            DataCopyParams repeatParamsW;
            WaitFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[pingpong2]);
            repeatParamsW.blockCount = realBaseK;
            repeatParamsW.blockLen = realBaseN * NM_FRACTAL_INT8 * K_FRACTAL_INT8 / INT8_PERBLOCK;
            repeatParamsW.srcStride = (tilingData->fracN - realBaseN) *
                NM_FRACTAL_INT8 * K_FRACTAL_INT8 / INT8_PERBLOCK;
            DataCopy<int8_t>(l1W_DB[pingpong], quantizedWeightGm[(offsetK * tilingData->fracN + offsetN) *
                NM_FRACTAL_INT8 * K_FRACTAL_INT8], repeatParamsW);
            SetFlag<HardEvent::MTE2_MTE1>(eventIdMTE2ToMTE1[pingpong2]);
            loadData2DW.srcStride = 1;
            loadData2DW.ifTranspose = false;
            WaitFlag<HardEvent::MTE2_MTE1>(eventIdMTE2ToMTE1[pingpong2]);
            loadData2DW.repeatTimes = realBaseK * realBaseN;
            LoadData<int8_t>(l0bW_DB[pingpong], l1W_DB[pingpong], loadData2DW);
            SetFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[pingpong2]);
        }
    }

    LocalTensor<half> ubXHalfND;
    LocalTensor<half> ubXHalfZN;
    LocalTensor<float> ubXFloatND;
    LocalTensor<int8_t> ubXInt8ZN;
    LocalTensor<half> ubSmoothScale;
    LocalTensor<float> ubXScaleFloat;
    LocalTensor<float> ubSmoothScaleFloat;

    LocalTensor<int8_t> l1X;
    LocalTensor<int8_t> l1W;
    LocalTensor<int8_t> l0aX;
    LocalTensor<int8_t> l0bW;
    LocalTensor<int32_t> l0cY;

    LocalTensor<int32_t> ubYInt32;
    LocalTensor<float> ubYFloat;
    LocalTensor<half> ubYHalfNZ;
    LocalTensor<half> ubYHalfND;
    LocalTensor<float> ubWScale;
    LocalTensor<float> ubPertokenScale;
    LocalTensor<float> ubPertokenScaleRaw;
    LocalTensor<float> ubPertokenScaleRaw_;

    uint64_t ZNLocalList[NUMBER_16];
    uint64_t NDLocalList[NUMBER_16];
    uint64_t pertokenDynamicLocalList[NUMBER_16];
    uint64_t pertokenDynamicRawLocalList[NUMBER_16];
    uint64_t pertokenLocalList[NUMBER_16];
    uint64_t pertokenRawLocalList[NUMBER_16];

    uint32_t processXKloop;
    uint32_t processXKloopPerfracM;
    uint32_t processXKBaseN;
    uint32_t processXKTailN;

    int32_t MCoreNum;
    int32_t NCoreNum;
    int32_t realSingleCoreM;
    int32_t realSingleCoreN;
    int32_t globalOffsetM;
    int32_t globalOffsetN;
    uint32_t baseMNum;
    uint32_t baseNNum;
    uint32_t baseKNum;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t baseMTail;
    uint32_t baseNTail;
    uint32_t baseKTail;
    bool isSkipPreloadW = true;

    LocalTensor<int8_t> l1X_DB[NUMBER_2];
    LocalTensor<int8_t> l1W_DB[NUMBER_2];
    LocalTensor<int8_t> l0aX_DB[NUMBER_2];
    LocalTensor<int8_t> l0bW_DB[NUMBER_2];
};
}  // namespace AscendC
#endif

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
 * \file quant_matmul_dequant_normal.h
 * \brief
 */
#ifndef _ASCENDC_QUANT_MATMUL_DEQUANT_NORMAL_H_
#define _ASCENDC_QUANT_MATMUL_DEQUANT_NORMAL_H_

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "quant_matmul_dequant_normal_base.h"
using namespace AscendC;

namespace AscendC {
class AdnQuantMatmulDequantNormal : public AdnQuantMatmulDequantNormalBase  {
public:
    __aicore__ inline AdnQuantMatmulDequantNormal() {}

    __aicore__ inline void Process()
    {
        if (tilingData->dynamicQuant) {
            ProcessXScale();
            MySyncAll();
        }
        //x quantize and ub->L1->L0A
        ProcessX();
        MySyncAll();
        // mm
        ProcessMM();
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR quantized_weight, GM_ADDR weight_scale,
        GM_ADDR bias, GM_ADDR x_scale, GM_ADDR x_offset, GM_ADDR smooth_scale,
        GM_ADDR y, GM_ADDR usrWorkspace, const AdnQuantMatmulDequantTilingData* __restrict qmmTiling)
    {
        // block_id
        block_id = GetBlockIdx();
        tilingData = qmmTiling;

        TilingInKernel();

        // alloc eventID
        InitEventId();

        InitGlobalTensors(x, quantized_weight, weight_scale, bias, x_scale, x_offset, smooth_scale, y, usrWorkspace);

        InitLocalTensors();

        InitSyncWs();

        InitTransLocalLists();
    }
protected:
    __aicore__ inline void InitGlobalTensors(
        GM_ADDR x, GM_ADDR quantized_weight, GM_ADDR weight_scale, GM_ADDR bias,
        GM_ADDR x_scale, GM_ADDR x_offset, GM_ADDR smooth_scale, GM_ADDR y, GM_ADDR usrWorkspace)
    {
        xZNGM.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(usrWorkspace),
            (tilingData->originM + NM_FRACTAL_INT8 - 1) / NM_FRACTAL_INT8 *
            NM_FRACTAL_INT8 * tilingData->originKAligned32);
        usrWorkspace += (tilingData->originM + NM_FRACTAL_INT8 - 1) /
            NM_FRACTAL_INT8 * NM_FRACTAL_INT8 * tilingData->originKAligned32;
        InitCommonGlobalTensors(x, quantized_weight, weight_scale, bias,
            x_scale, x_offset, smooth_scale, y, usrWorkspace);
    }

    __aicore__ inline void InitLocalTensors()
{
        pipe.InitBuffer(UbBuf, UB_SIZE);
        LocalTensor<uint8_t> tmp = UbBuf.Get<uint8_t>();

        InitCommonLocalTensors(tmp);

        ubXHalfND = tmp.ReinterpretCast<half>();
        ubXHalfZN = ubXHalfND[tilingData->processXKBaseNMax * NM_FRACTAL_INT8];
        ubXInt8ZN = ubXHalfND[tilingData->processXKBaseNMax * NM_FRACTAL_INT8].ReinterpretCast<int8_t>();
        ubXFloatND = ubXHalfZN[tilingData->processXKBaseNMax * NM_FRACTAL_INT8].ReinterpretCast<float>();
        if (tilingData->smoothScale) {
            ubSmoothScale = ubXFloatND[tilingData->processXKBaseNMax * NM_FRACTAL_INT8].ReinterpretCast<half>();
            ubSmoothScaleFloat = ubSmoothScale[tilingData->processXKBaseNMax].ReinterpretCast<float>();
            if (tilingData->perToken) {
                ubXScaleFloat = ubSmoothScaleFloat[tilingData->processXKBaseNMax].ReinterpretCast<float>();
            }
        } else {
            if (tilingData->perToken) {
                ubXScaleFloat = ubXFloatND[tilingData->processXKBaseNMax * NM_FRACTAL_INT8].ReinterpretCast<float>();
            }
        }

        if (tilingData->perToken) {
            ubPertokenScale = tmp.ReinterpretCast<float>();
            ubPertokenScaleRaw = ubPertokenScale[baseM * L0C_FRACTAL * (L0C_FRACTAL - 1)].ReinterpretCast<float>();
            if (tilingData->dynamicQuant) ubPertokenScaleRaw_ = ubPertokenScale.ReinterpretCast<float>();
            ubYInt32 = ubPertokenScale[baseM * L0C_FRACTAL * L0C_FRACTAL].ReinterpretCast<int32_t>();
        } else {
            ubYInt32 = tmp.ReinterpretCast<int32_t>();
        }
        ubYFloat = ubYInt32.ReinterpretCast<float>();
        ubYHalfNZ = ubYInt32.ReinterpretCast<half>();
        ubYHalfND = ubYHalfNZ[baseM * baseN * L0C_FRACTAL * L0C_FRACTAL].ReinterpretCast<half>();
        ubWScale = ubYHalfND[baseM * baseN * L0C_FRACTAL * L0C_FRACTAL].ReinterpretCast<float>();

        pipe.InitBuffer(L1Buf, L1_SIZE);
        l1W = L1Buf.Get<int8_t>();
        l1X = l1W[L0A_SIZE];
        l1W_DB[0] = l1W;
        l1W_DB[1] = l1W_DB[0][L0B_SIZE / NUMBER_2];
        l1X_DB[0] = l1W_DB[1][L0B_SIZE / NUMBER_2];
        l1X_DB[1] = l1X_DB[0][L0A_SIZE / NUMBER_2];
        pipe.InitBuffer(L0ABuf, L0A_SIZE);
        l0aX = L0ABuf.Get<int8_t>();
        l0aX_DB[0] = l0aX;
        l0aX_DB[1] = l0aX_DB[0][L0A_SIZE / NUMBER_2];
        pipe.InitBuffer(L0BBuf, L0B_SIZE);
        l0bW = L0BBuf.Get<int8_t>();
        l0bW_DB[0] = l0bW;
        l0bW_DB[1] = l0bW_DB[0][L0B_SIZE / NUMBER_2];
        pipe.InitBuffer(L0CBuf, L0C_SIZE);
        l0cY = L0CBuf.Get<int32_t>();
    }

    __aicore__ inline void InitTransLocalLists()
    {
        NDLocalList[0] = reinterpret_cast<uint64_t>(ubXHalfND.GetPhyAddr());
        ZNLocalList[0] = reinterpret_cast<uint64_t>(ubXHalfZN.GetPhyAddr());
        for (int32_t i = 1; i < NUMBER_16; i++) {
            NDLocalList[i] = NDLocalList[i - 1] + processXKBaseN * sizeof(half);
            ZNLocalList[i] = ZNLocalList[i - 1] + BLOCK_SIZE;
        }

        if (tilingData->perToken) {
            pertokenRawLocalList[0] = reinterpret_cast<uint64_t>(ubPertokenScaleRaw.GetPhyAddr());
            pertokenLocalList[0] = reinterpret_cast<uint64_t>(ubPertokenScale.GetPhyAddr());
            for (int32_t i = 1; i < NUMBER_16; i++) {
                pertokenRawLocalList[i] = pertokenRawLocalList[i - 1];
                pertokenLocalList[i] = pertokenLocalList[i - 1] + BLOCK_SIZE;
            }
            if (tilingData->dynamicQuant) {
                pertokenDynamicRawLocalList[0] = reinterpret_cast<uint64_t>(ubPertokenScaleRaw_.GetPhyAddr());
                pertokenDynamicLocalList[0] = reinterpret_cast<uint64_t>(ubPertokenScaleRaw.GetPhyAddr());
                pertokenDynamicLocalList[1] = pertokenDynamicLocalList[0] + BLOCK_SIZE;
                pertokenDynamicLocalList[NUMBER_2] = reinterpret_cast<uint64_t>(
                    ubPertokenScaleRaw_[baseM * NUMBER_128].GetPhyAddr());
                for (int32_t i = 1; i < NUMBER_16; i++) {
                    pertokenDynamicRawLocalList[i] = pertokenDynamicRawLocalList[i - 1] + BLOCK_SIZE;
                }
                for (int32_t i = NUMBER_3; i < NUMBER_16; i++) {
                    pertokenDynamicLocalList[i] = pertokenDynamicLocalList[i - 1] + BLOCK_SIZE;
                }
            }
        }
    }

    __aicore__ inline void TilingInKernel()
    {
        //x:quantize and ND->ZN
        realM = tilingData->originM;
        fracM = tilingData->fracM;
        tailM = tilingData->tailM;

        processXKloop = tilingData->processXKloop;
        processXKloopPerfracM = tilingData->processXKloopPerfracM;
        processXKBaseN = tilingData->processXKBaseN;
        processXKTailN = tilingData->processXKTailN;
        // mm
        MCoreNum = tilingData->MCoreNum;
        NCoreNum = tilingData->NCoreNum;
        int32_t tmpM = ((int32_t)block_id / tilingData->NCoreNum) - tilingData->singleCoreMTail;
        int32_t tmpN = ((int32_t)block_id % tilingData->NCoreNum) - tilingData->singleCoreNTail;
        realSingleCoreM = tilingData->singleCoreM - (tmpM < 0 ? 0 : 1);
        realSingleCoreN = tilingData->singleCoreN - (tmpN < 0 ? 0 : 1);
        globalOffsetM = tilingData->singleCoreM * ((int32_t)block_id / tilingData->NCoreNum) - (tmpM > 0 ? tmpM : 0);
        globalOffsetN = tilingData->singleCoreN * ((int32_t)block_id % tilingData->NCoreNum) - (tmpN > 0 ? tmpN : 0);

        baseMNum = tilingData->baseMNum;
        baseNNum = tilingData->baseNNum;
        baseKNum = tilingData->baseKNum;
        baseM = (realSingleCoreM + baseMNum - 1) / baseMNum;
        baseN = (realSingleCoreN + baseNNum - 1) / baseNNum;
        baseMTail = (realSingleCoreM-1) % baseMNum + 1;
        baseNTail = (realSingleCoreN-1) % baseNNum + 1;

        baseK = (tilingData->fracK + baseKNum - 1) / baseKNum;
        baseKTail = (tilingData->fracK-1) % baseKNum + 1;
    }

    __aicore__ inline void ProcessMM()
    {
        if (realSingleCoreM == 0 || realSingleCoreN == 0) {
            return;
        }
        DataCopyParams repeatParamsX;
        DataCopyParams repeatParamsY;
        DataCopyParams repeatParamsWScale;
        DataCopyParams repeatParamsPertokenScale;
        DataCopyParams repeatParamsYND;
        DataCopyParams repeatParamsNZ2ND;
        LoadData2dParams loadData2DX;
        DataCopyEnhancedParams enhancedParams;
        MmadParams mmadParams;
        UnaryRepeatParams unaryParams;
        UnaryRepeatParams unaryParamsI2F;
        UnaryRepeatParams unaryParamsF2H;
        BinaryRepeatParams binaryParams;
        BinaryRepeatParams binaryParamsPertoken;
        TransDataTo5HDParams transDataParams;
        unaryParamsF2H.dstRepStride = HALF_DEFAULT_REPEAT_STRIDE;
        enhancedParams.blockMode = BlockMode::BLOCK_MODE_MATRIX;
        loadData2DX.srcStride = 1;
        loadData2DX.ifTranspose = true;

        binaryParams.dstBlkStride = NUMBER_2;
        binaryParams.src0BlkStride = NUMBER_2;
        binaryParams.src1BlkStride = 0;
        binaryParams.dstRepStride = NUMBER_16;
        binaryParams.src0RepStride = NUMBER_16;
        binaryParams.src1RepStride = 0;
        SetFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[0]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[1]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[NUMBER_2]);
        SetFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[NUMBER_3]);
        SetFlag<HardEvent::V_MTE2>(eventIdVToMTE2[0]);
        SetFlag<HardEvent::V_MTE2>(eventIdVToMTE2[1]);
        uint32_t baseMNNumI = baseNNum;
        uint32_t baseMNNumJ = baseMNum;
        uint32_t offsetMNI = globalOffsetN;
        uint32_t offsetMNJ = globalOffsetM;
        uint32_t baseMNI = baseN;
        uint32_t baseMNJ = baseM;
        uint32_t baseMNTailI = baseNTail;
        uint32_t baseMNTailJ = baseMTail;
        bool MNK = MCoreNum > NCoreNum;
        if (MNK) {
            baseMNNumI = baseMNum;
            baseMNNumJ = baseNNum;
            offsetMNI = globalOffsetM;
            offsetMNJ = globalOffsetN;
            baseMNI = baseM;
            baseMNJ = baseN;
            baseMNTailI = baseMTail;
            baseMNTailJ = baseNTail;
        }

        uint32_t offsetMNI_ = offsetMNI;
        for (uint32_t i = 0; i < baseMNNumI; i++) {
            uint32_t realBaseMNI = baseMNI - ((i < baseMNTailI) ? 0 : 1);
            if (realBaseMNI == 0) break;

            uint32_t offsetMNJ_ = offsetMNJ;
            for (uint32_t j = 0; j < baseMNNumJ; j++) {
                uint32_t realBaseMNJ = baseMNJ - ((j < baseMNTailJ) ? 0 : 1);

                if (realBaseMNJ == 0) break;

                uint32_t realBaseM = realBaseMNJ;
                uint32_t realBaseN = realBaseMNI;
                uint32_t offsetM = offsetMNJ_;
                uint32_t offsetN = offsetMNI_;
                if (MNK) {
                    realBaseM = realBaseMNI;
                    realBaseN = realBaseMNJ;
                    offsetM = offsetMNI_;
                    offsetN = offsetMNJ_;
                }

                mmadParams.m = realBaseM * NM_FRACTAL_INT8;
                mmadParams.n = realBaseN * NM_FRACTAL_INT8;
                repeatParamsX.blockCount = realBaseM;

                mmadParams.cmatrixInitVal = true;
                uint32_t offsetK = 0;
                uint32_t pingpong;
                uint32_t pingpong2;
                for (uint32_t k = 0; k < baseKNum; k++) {
                    uint32_t realBaseK = baseK - ((k < baseKTail) ? 0 : 1);
                    if (realBaseK == 0) break;

                    mmadParams.k = realBaseK * K_FRACTAL_INT8;
                    pingpong = k % NUMBER_2;
                    pingpong2 = pingpong + NUMBER_2;
                    WaitFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[pingpong]);
                    repeatParamsX.blockLen = realBaseK * NM_FRACTAL_INT8 * K_FRACTAL_INT8 / INT8_PERBLOCK;
                    repeatParamsX.srcStride = (tilingData->fracK - realBaseK) *
                        NM_FRACTAL_INT8 * K_FRACTAL_INT8 / INT8_PERBLOCK;
                    DataCopy<int8_t>(l1X_DB[pingpong], xZNGM[(offsetM * tilingData->fracK + offsetK) *
                        NM_FRACTAL_INT8 * K_FRACTAL_INT8], repeatParamsX);
                    SetFlag<HardEvent::MTE2_MTE1>(eventIdMTE2ToMTE1[pingpong]);

                    WaitFlag<HardEvent::MTE2_MTE1>(eventIdMTE2ToMTE1[pingpong]);
                    loadData2DX.repeatTimes = realBaseM * realBaseK;
                    LoadData<int8_t>(l0aX_DB[pingpong], l1X_DB[pingpong], loadData2DX);
                    SetFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[pingpong]);

                    CopyWSkip(i, j, k, pingpong, pingpong2, realBaseK, realBaseN, offsetK, offsetN);

                    SetFlag<HardEvent::MTE1_M>(eventIdMTE1ToM[pingpong]);
                    WaitFlag<HardEvent::MTE1_M>(eventIdMTE1ToM[pingpong]);
                    Mmad<int32_t, int8_t, int8_t>(l0cY, l0aX_DB[pingpong], l0bW_DB[pingpong], mmadParams);
                    SetFlag<HardEvent::M_MTE1>(eventIdMToMTE1[pingpong]);
                    WaitFlag<HardEvent::M_MTE1>(eventIdMToMTE1[pingpong]);

                    if (k == 0) mmadParams.cmatrixInitVal = false;
                    offsetK += realBaseK;
                }
                if (tilingData -> perToken) {
                    WaitFlag<HardEvent::V_MTE2>(eventIdVToMTE2[1]);
                    if (tilingData -> dynamicQuant) {
                        repeatParamsPertokenScale.blockLen = realBaseM * L0C_FRACTAL;
                        DataCopy<float>(ubPertokenScaleRaw_, xScaleGm[
                            offsetM * L0C_FRACTAL * FLOAT_PERBLOCK], repeatParamsPertokenScale);
                        SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV[0]);

                        WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV[0]);
                        transDataParams.repeatTimes = realBaseM * L0C_FRACTAL / NUMBER_16;
                        if (transDataParams.repeatTimes == 1) {
                            transDataParams.dstRepStride = 0;
                            transDataParams.srcRepStride = 0;
                        } else {
                            transDataParams.dstRepStride = NUMBER_2;
                            transDataParams.srcRepStride = NUMBER_16;
                        }
                        TransDataTo5HD<float>(pertokenDynamicLocalList, pertokenDynamicRawLocalList, transDataParams);

                        PipeBarrier<PIPE_V>();
                    } else {
                        repeatParamsPertokenScale.blockLen = realBaseM * L0C_FRACTAL / FLOAT_PERBLOCK;
                        DataCopy<float>(ubPertokenScaleRaw, xScaleGm[
                            offsetM * L0C_FRACTAL], repeatParamsPertokenScale);
                        SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV[0]);

                        WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV[0]);
                    }
                    transDataParams.repeatTimes = realBaseM * L0C_FRACTAL / FLOAT_PERBLOCK;
                    transDataParams.dstRepStride = NUMBER_16;
                    transDataParams.srcRepStride = 1;
                    TransDataTo5HD<float>(pertokenLocalList, pertokenRawLocalList, transDataParams);
                }

                SetFlag<HardEvent::M_V>(eventIdMToV[0]);
                WaitFlag<HardEvent::M_V>(eventIdMToV[0]);
                repeatParamsY.blockLen = realBaseN * realBaseM;
                DataCopy<int32_t>(ubYInt32, l0cY, repeatParamsY, enhancedParams);
                SetFlag<HardEvent::V_M>(eventIdVToM[0]);
                WaitFlag<HardEvent::V_M>(eventIdVToM[0]);

                PipeBarrier<PIPE_V>();
                SetMaskCount();
                SetVectorMask<float, MaskMode::COUNTER>(realBaseN * realBaseM * L0C_FRACTAL * L0C_FRACTAL);
                Cast<float, int32_t, false>(ubYFloat, ubYInt32,
                    RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, unaryParamsI2F);

                WaitFlag<HardEvent::V_MTE2>(eventIdVToMTE2[0]);
                repeatParamsWScale.blockLen = realBaseN * L0C_FRACTAL / FLOAT_PERBLOCK;
                DataCopy<float>(ubWScale, wScaleGm[offsetN * L0C_FRACTAL], repeatParamsWScale);
                SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV[0]);

                WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV[0]);
                PipeBarrier<PIPE_V>();
                SetMaskNorm();
                ResetMask();
                uint32_t repeatTimes = realBaseM * L0C_FRACTAL / FLOAT_PERBLOCK;
                uint32_t mulOffsetA = 0;
                uint32_t mulOffsetB = 0;
                for (int32_t k = 0; k < realBaseN; k++) {
                    Mul<float, false>(ubYFloat[mulOffsetB], ubYFloat[mulOffsetB],
                        ubWScale[mulOffsetA], MASK_PLACEHOLDER, repeatTimes, binaryParams);
                    Mul<float, false>(ubYFloat[mulOffsetB+FLOAT_PERBLOCK],
                        ubYFloat[mulOffsetB+FLOAT_PERBLOCK], ubWScale[mulOffsetA+FLOAT_PERBLOCK],
                        MASK_PLACEHOLDER, repeatTimes, binaryParams);
                    mulOffsetA += L0C_FRACTAL;
                    mulOffsetB += realBaseM * L0C_FRACTAL * L0C_FRACTAL;
                }
                SetFlag<HardEvent::V_MTE2>(eventIdVToMTE2[0]);
                SetMaskCount();

                PipeBarrier<PIPE_V>();
                if (tilingData -> perToken) {
                    SetVectorMask<float, MaskMode::COUNTER>(realBaseM * L0C_FRACTAL * L0C_FRACTAL);
                    uint32_t mulOffset = 0;
                    for (int32_t k = 0; k < realBaseN; k++) {
                        Mul<float, false>(ubYFloat[mulOffset], ubYFloat[mulOffset],
                            ubPertokenScale, MASK_PLACEHOLDER, 1, binaryParamsPertoken);
                        mulOffset += realBaseM * L0C_FRACTAL * L0C_FRACTAL;
                    }
                    SetFlag<HardEvent::V_MTE2>(eventIdVToMTE2[1]);
                } else {
                    SetVectorMask<float, MaskMode::COUNTER>(realBaseN * realBaseM * L0C_FRACTAL * L0C_FRACTAL);
                    Muls<float, false>(ubYFloat, ubYFloat, x_scale_dequant, MASK_PLACEHOLDER, 1, unaryParams);
                }

                PipeBarrier<PIPE_V>();
                SetVectorMask<float, MaskMode::COUNTER>(realBaseN * realBaseM * L0C_FRACTAL * L0C_FRACTAL);
                Cast<half, float, false>(ubYHalfNZ, ubYFloat,
                    RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, unaryParamsF2H);
                PipeBarrier<PIPE_V>();
                uint32_t copyOffsetA = 0;
                uint32_t copyOffsetB = 0;
                repeatParamsNZ2ND.blockCount = realBaseM * L0C_FRACTAL;
                repeatParamsNZ2ND.blockLen = 1;
                repeatParamsNZ2ND.dstStride = (realBaseN - 1) * L0C_FRACTAL / HALF_PERBLOCK;
                for (int32_t k = 0; k < realBaseN; k++) {
                    DataCopy<half>(ubYHalfND[copyOffsetA], ubYHalfNZ[copyOffsetB], repeatParamsNZ2ND);
                    copyOffsetA += L0C_FRACTAL;
                    copyOffsetB += realBaseM * L0C_FRACTAL * L0C_FRACTAL;
                }

                SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3[0]);
                WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3[0]);
                uint32_t tmp = 0;
                if ((offsetM + realBaseM) == fracM) {
                    tmp = L0C_FRACTAL - tailM;
                }
                repeatParamsYND.blockCount = realBaseM * L0C_FRACTAL - tmp;
                repeatParamsYND.blockLen = realBaseN * L0C_FRACTAL / HALF_PERBLOCK;
                repeatParamsYND.dstStride = (tilingData->fracN - realBaseN) * L0C_FRACTAL / HALF_PERBLOCK;
                DataCopy<half>(yGm[offsetM * L0C_FRACTAL * tilingData->fracN * L0C_FRACTAL +
                    offsetN * L0C_FRACTAL], ubYHalfND, repeatParamsYND);
                SetFlag<HardEvent::MTE3_V>(eventIdMTE3ToV[0]);
                WaitFlag<HardEvent::MTE3_V>(eventIdMTE3ToV[0]);
                offsetMNJ_ += realBaseMNJ;
            }
            offsetMNI_ += realBaseMNI;
        }
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMTE2[0]);
        WaitFlag<HardEvent::V_MTE2>(eventIdVToMTE2[1]);
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[0]);
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[1]);
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[NUMBER_2]);
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdMTE1ToMTE2[NUMBER_3]);
    }
};
}  // namespace AscendC
#endif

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
 * \file adn_fused_infer_attention_tiling.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_INCREFLASHATTENTIONSCORE_NEW_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_INCREFLASHATTENTIONSCORE_NEW_H_

#include <cstdint>
#include <string>
#include <vector>
#include <queue>
#include <map>
#include <set>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "tiling/data_copy_transpose_tiling.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"
#include "adn_fused_infer_attention_tiling_base.h"
#include "adn_fused_infer_attention_tiling_data.h"

#ifdef ASCENDC_OP_TEST
#define IFA_EXTERN_C extern "C"
#else
#define IFA_EXTERN_C
#endif
namespace optiling {

struct IncreFlashAttentionCompileInfo {
    int64_t core_num;
};

struct RequiredParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::StorageShape *shape;
};

struct OptionalParaInfo {
    const gert::CompileTimeTensorDesc *desc;
    const gert::Tensor *tensor;
};

struct IncreFlashAttentionContext {
    const char *opName;
    fe::PlatFormInfos *platformInfo;
    RequiredParaInfo query;
    RequiredParaInfo key;
    RequiredParaInfo value;
    OptionalParaInfo attnMask;
    OptionalParaInfo actualSeqLengthsQ;
    OptionalParaInfo actualSeqLengths;
    OptionalParaInfo deqScale1;
    OptionalParaInfo quantScale1;
    OptionalParaInfo deqScale2;
    OptionalParaInfo quantScale2;
    OptionalParaInfo quantOffset2;
    OptionalParaInfo antiquantScale;
    OptionalParaInfo antiquantOffset;
    OptionalParaInfo blockTable;
    OptionalParaInfo queryPaddingSize;
    OptionalParaInfo kvPaddingSize;
    OptionalParaInfo keyAntiquantScale;
    OptionalParaInfo keyAntiquantOffset;
    OptionalParaInfo valueAntiquantScale;
    OptionalParaInfo valueAntiquantOffset;
    OptionalParaInfo keySharedPrefix;
    OptionalParaInfo valueSharedPrefix;
    OptionalParaInfo actualSharedPrefixLen;
    OptionalParaInfo queryRope;
    OptionalParaInfo keyRope;
    OptionalParaInfo keyRopeAntiquantScale;

    RequiredParaInfo attenOut;
    RequiredParaInfo lseOut;
    const uint32_t *numHeads;
    const int64_t *preToken;
    const int64_t *nextToken;
    const float *scaleValue;
    const uint32_t *kvHeadNums;
    const char *layOut;
    const uint32_t *blockSize;
    const uint32_t *innerPrecise;
    const int64_t *antiquantMode;
    const bool *softmaxLseFlag;
    const int64_t *keyAntiquantMode;
    const int64_t *valueAntiquantMode;
    const uint32_t *sparseMode;

    size_t *workSpaces;
    std::vector<gert::StorageShape *> kCache;
    std::vector<gert::StorageShape *> vCache;
    uint64_t tilingKey;
    uint32_t blockDim;
};

enum kvCacheLayout : uint32_t {
    KV_CACHE_BSH = 0,
    KV_CACHE_BNSD = 1,
};

enum class TilingInOutMode : uint32_t {
    IO_INVALID = 0,
    INT8_INT8 = 1,
    FP16_INT8 = 2,
    INT8_FP16 = 3,
    FP16_FP16 = 4,
    BF16_BF16 = 5,
    FP32_FP32 = 6,
    FP16_FP16_SPLITKV = 7,
    BF16_INT8 = 8,
    INT8_BF16 = 9,
};

enum class IfaPerfMode : uint32_t {
    NORMAL = 0,
    BMM_ALL_BY_VEC, // 1
    C1_V1, // 2
    CUBE_VIEW_MM, // 3
    CUBE_VIEW_MM_FULL_LOAD, // 4
    CUBE_VIEW_MM_MLA  // 5
};

enum IfaSocVersion : uint32_t {
    SOC_ASCEND_910B = 0,
    SOC_ASCEND_310P = 1,
    SOC_ASCEND_910_95 = 2,
    SOC_ASCEND_910_55 = 3,
};


enum IfaLayout : uint32_t {
    BSH_BSND = 0,
    BSND = 1,
    NZ = 2,
    TND = 3,
    NBSD = 4,
    NTD = 5
};

enum IfaAmlaMode : uint32_t {
    DISABLE_AMLA = 0, // 不使能AMLA
    AMLA = 1,
    AMLA_3BUF = 2
};

enum IfaMaskType : uint32_t {
    NO_MASK = 0,
    MASK_NORM = 1,
    MASK_COMPRESS = 2
};


class IFATiling {
public:
    IFATiling() = default;
    ~IFATiling() = default;

    ge::graphStatus DoTiling(gert::TilingContext &context);
    ge::graphStatus RunAdnFIAKernelTiling(IncreFlashAttentionContext &context, IncreFlashAttentionTilingDataV2 &tilingData,
                                       bool isWorkspace = false);
    ge::graphStatus IncreFlashAttentionSetTilingData(gert::TilingContext &context,
                                                     IncreFlashAttentionTilingDataV2 &tilingData);
    static ge::graphStatus ConvertContext(gert::TilingContext &context, IncreFlashAttentionContext &ifaContext);
    bool NeedRollBack()
    {
        return passToOldTiling_;
    }

private:
    ge::graphStatus GetNpuInfo();
    ge::graphStatus ProcessDequant1();
    ge::graphStatus ProcessDequant2();
    ge::graphStatus AtbTilingProcess();
    ge::graphStatus AtbParamSet();
    ge::graphStatus AtbParamGet();
    ge::graphStatus AtbSplitBlock();
    ge::graphStatus ParseMask();
    uint32_t GetTotalQTaskNum();

    ge::graphStatus InitPlatformInfo();
    ge::graphStatus ParseTilingAttributes();
    ge::graphStatus ValidateTilingParameters();
    bool CheckIfShouldRunAdnFIA();

    ge::graphStatus ParseTndVarlenParams(const gert::Shape& qShape);
    ge::graphStatus ParsePagedAttentionParams();

    ge::graphStatus CheckBaseInputsNull();

    ge::graphStatus CheckInputFormatAndLimits();
    ge::graphStatus CheckInputParameterFormat();
    ge::graphStatus CheckInputAntiquantFormat();
    ge::graphStatus ProcessCheckATBInput();
    ge::graphStatus CheckAtbBaseParams();
    ge::graphStatus CheckAtbInputDtype();
    ge::graphStatus CheckAtbPageAttention();
    ge::graphStatus CheckAtbQueryShape(const gert::StorageShape *queryShape);
    ge::graphStatus CheckAtbKvShapeAndToken(const gert::StorageShape *queryShape,
                                            const gert::StorageShape *keyShape,
                                            const gert::StorageShape *valueShape);

    bool IsSupportFormat(const ge::Format format);

    bool CalcUbQuant();
    bool CalcUbDeQuant();
    bool CalcUbAntiQuant();
    bool CalcUbPageAttention();
    bool CalcUbKvSplit();

    bool ShapeEqual(const gert::Shape &aShape, const gert::Shape &bShape);

    bool CheckWorkSpace();
    bool GetMatmulType(ge::DataType getype, matmul_tiling::DataType *mmType);

    ge::graphStatus GenTilingKey();

    void NormalCalcFDWorkSpace(const uint32_t actCoreNum);

    uint32_t CalcBalanceFDParamNums(const uint32_t actCoreNum);
    uint32_t CalcUnbalanceFDParamNums();

private:
    bool passToOldTiling_ = false;
    uint32_t numHeads_ = 0;
    float scaleValue_ = 0;
    uint32_t numKvHeads_ = 0;
    uint32_t qTokens_ = 0;
    uint32_t maskKvLen_ = 0;
    uint32_t blockSize_ = 0;
    uint32_t innerPrecise_ = 0;
    uint32_t nNumOfQInOneGroup_ = 1;
    uint32_t msdIterNum_ = 1;
    uint32_t antiquantMode_ = 0;
    uint32_t antiquantPerTensorFlag_ = 0;
    uint32_t antiquantPerHeadFlag_ = 0;
    uint32_t antiquantParamsInPagedAttentionFlag_ = 0;
    uint32_t antiquantNum_ = 2;
    uint32_t maskHeadStride_ = 0;
    uint32_t maskBatchStride_ = 0;
    uint32_t headSplit_ = 0;

    uint32_t headDimRope_ = 64;
    uint32_t headDim_ = 0;
    uint32_t seqSize_ = 0;
    uint32_t batchSize_ = 0;
    IfaLayout inputLayout_ = IfaLayout::BSH_BSND;
    IfaLayout inputKvLayout_ = IfaLayout::BSH_BSND;
    IfaLayout outputLayout_ = IfaLayout::BSH_BSND;
    uint32_t sMax_ = 0;
    uint32_t tSeqSize_ = 1; // TND格式T轴长度
    uint32_t qSeqSize_ = 1; // 默认S1 = 1
    uint32_t blockTypeSize_ = 0; // 计算中间量大小
    uint32_t kvSplitPart_ = 1;

    uint32_t sMaxPrefix_ = 0;
    uint32_t maxActualPrefixLen_ = 0;

    ge::DataType inputQType_ = ge::DT_FLOAT16;
    ge::DataType inputKvType_ = ge::DT_FLOAT16;
    ge::DataType outputType_ = ge::DT_FLOAT16;

    size_t ubSize_ = 0;
    size_t l1Size_ = 0;
    size_t l0cSize_ = 0;
    size_t l0bSize_ = 0;
    uint32_t coreNum_ = 0;
    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    IfaSocVersion socVersion_ = IfaSocVersion::SOC_ASCEND_910B;
    size_t libapiSize_ = 0;

    size_t mmResUbSize_ = 0;
    size_t bmm2ResUbSize_ = 0;
    size_t qPreSizeMla_ = 0;

    size_t softmaxFlashTmpSize_ = 0;
    size_t softmaxTmpSize_ = 0;
    size_t softMaxSize_ = 0;

    size_t selectWithByteMaskTmpMinSize_ = 0;

    bool pseShiftFlag_ = false;
    uint32_t pseShiftTypeSize_ = NUM_BYTES_FLOAT16;
    uint32_t pseShiftBatch_ = 0U;
    uint32_t pseShiftS1_ = 0U;

    uint32_t attenMaskFlag_ = IfaMaskType::NO_MASK;
    uint32_t attenMaskSize_ = 0;
    uint32_t attenMaskTypeSize_ = 0;

    bool antiQuantFlag_ = false;
    size_t antiquantUb_ = 0;
    bool kvAntiParamSplitFlag_ = false;

    bool pageAttentionFlag_ = false;
    uint32_t maxBlockNumPerBatch_ = 0;
    size_t kvPageResUbSize_ = 0;
    uint32_t totalBlockNum_ = 0;

    bool batchContinuousFlag_ = true;
    std::vector<int64_t> kvListSeqLens_;

    bool actualSeqLenFlag_ = false;
    bool kvPaddingSizeFlag_ = false;

    bool quantFlag_ = false;
    size_t quantUbSize_ = 0;

    bool isOutQuantPerChnOut_ = false;
    bool isOutQuantTypeBf16_ = false;

    uint32_t actualLenQDims_ = 0;
    uint32_t actualLenDims_ = 0;
    uint32_t maxActualseq_ = 0;
    bool isSameActualseq_ = true;
    bool isSameSeqAllKVTensor_ = true;
    bool hasZeroActualseq_ = false;
    bool hasZeroSeqKVTensor_ = false;
    uint32_t dealBN2Num_ = DEAL_BN2_NUM;
    uint32_t seqStepQ_ = 0;

    // flash config
    uint32_t sInnerLoopTimes_ = 0;
    uint32_t sInnerSize_ = 0; // flash attention
    uint32_t sInnerSizeTail_ = 0;
    uint32_t sInnerSizeAlign_ = 0;
    uint32_t headDimAlign_ = 0;
    // uint32_t sOuterSize_;  // flash decode s2

    bool isSplitBPolicy_ = false;
    bool splitKVFlag_ = false;
    uint32_t kvSplit_ = 0;
    bool splitKVFlagPrefix_ = false;
    uint32_t antiqSeqSize_ = 0;

    IfaPerfMode perfMode_ = IfaPerfMode::NORMAL;
    TilingInOutMode inOutMode_ = TilingInOutMode::FP16_FP16;
    IfaAmlaMode amlaMode_ = IfaAmlaMode::DISABLE_AMLA;
    size_t workspaceSize_ = 0;

    uint32_t taskRation_ = 0;
    uint32_t usedCoreNum_ = 0;

    uint32_t startIdxEachCore_[MAX_CORE_NUM] = {};
    IncreFlashAttentionContext *context_ = nullptr;
    IncreFlashAttentionTilingData *tilingData_ = nullptr;
    IncreFlashAttentionBaseParams *tilingDataBase_ = nullptr;
    IncreFlashAttentionSplitCoreParams *tilingDataCore_ = nullptr;
    bool isWorkspace_ = false;

    uint32_t formerCoreNum_ = 0;
    uint32_t blockSplitBn2Range_ = 0;
    uint32_t tailSplitedBatchRange_ = 0;
    uint32_t groupSplitSize_ = 0;
    uint32_t s1SplitSize_ = 0;
    uint32_t gOuter_ = 1;
    uint32_t s1Outer_ = 1;
    uint32_t sparseMode_ = 3;
    uint32_t gMax_ = 128;

    uint32_t l2CacheOffFlag_ = 0;
    // softmaxLse
    bool softmaxLseFlag_ = false;

    bool ropeFlag_ = false;

    bool isSysPrefixTiling_ = false;
    uint32_t batchSizeQ_ = 1;
    uint32_t actualLenDimsPrefix_ = 0;

    uint64_t prefixAttenOutOffset_ = 0;
    uint64_t userPromptAttenOutOffset_ = 0;
    uint64_t tmpLseOffset_ = 0;

    uint32_t formerCoreNumSp_ = 0;
    uint32_t blockSplitBn2RangeSp_ = 0;
    uint32_t tailSplitedBatchRangeSp_ = 0;
    uint32_t combinUsedCore_ = 0;

    IncreFlashAttentionTilingAtbDataV2 ifaTilingAtbData;

    bool balanceModeFlag_ = false;

    std::vector<uint32_t> tndQSeqLens_;
    std::vector<uint32_t> tndQPrefixSum_;
    uint32_t maxQSeqLen_ = 0;
};

std::string DataTypeToSerialString(ge::DataType type);

ge::graphStatus TilingPrepareForIncreFlashAttention(gert::TilingParseContext *context);
ge::graphStatus TilingAdnFIAAdapter(gert::TilingContext *context, IncreFlashAttentionContext &ifaContext,
                                                 IncreFlashAttentionTilingDataV2 &ifaTilingData);

IFA_EXTERN_C ge::graphStatus TilingIncreFlashAttention(gert::TilingContext *context);

} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_INCREFLASHATTENTIONSCORE_H_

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
 * \file adn_fused_infer_attention_tiling.cc
 * \brief
 */

#include "adn_fused_infer_attention_tiling.h"
#include "adn_fused_infer_attention_tiling_base.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>
#include <graph/utils/type_utils.h>
#include "error/ops_error.h"
#include "register/op_def_registry.h"

using namespace ge;
using namespace AscendC;
namespace optiling {

template <typename T> inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd) - 1) / (rnd) * (rnd)));
}

// 获取公约数
static uint32_t increGcd(uint32_t a, uint32_t b)
{
    if (b == 0) {
        return a;
    }
    if (a % b == 0) {
        return b;
    }
    return increGcd(b, a % b);
}

constexpr uint64_t RecursiveSum()
{
    return 0;
}

template <typename T, typename... Args> constexpr uint64_t RecursiveSum(T templateId, Args... templateIds)
{
    return static_cast<uint64_t>(templateId) + 10U * RecursiveSum(templateIds...);
}
constexpr uint64_t IFA_TILINGKEYOFFSET = uint64_t(10000000000000000UL);          // 10^16
constexpr uint64_t IFA_PERF_MODE_TILINGKEYOFFSET = uint64_t(1000000000000000UL); // 10^15
template <typename... Args> constexpr uint64_t IFA_GET_TILINGKEY(Args... templateIds)
{
    return RecursiveSum(templateIds...);
}

constexpr uint32_t PRE_LOAD_NUM = 4;
constexpr uint32_t PRE_LOAD_NUM_MLA = 2;
constexpr uint32_t ATB_MODE_VAL = 3;
constexpr uint32_t ATB_INNER_PRECISE = 2;
constexpr uint32_t DIM_NUM_ONE = 1;
constexpr uint32_t DIM_NUM_TWO = 2;
constexpr uint32_t DIM_NUM_THREE = 3;
constexpr uint32_t DIM_NUM_FOUR = 4;

ge::graphStatus IFATiling::GetNpuInfo()
{
    OPS_ERR_IF(context_->platformInfo == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);

    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    OPS_ERR_IF(ascendcPlatform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "AdnFusedInferAttention only supports Ascend 310P"),
        return ge::GRAPH_FAILED);
    socVersion_ = IfaSocVersion::SOC_ASCEND_310P;

    OPS_ERR_IF(aicNum_ == 0 || aivNum_ == 0,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "num of core obtained is 0."), return GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessDequant1()
{
    if (context_->deqScale1.tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessDequant2()
{
    if (context_->deqScale2.tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_SUCCESS;
}

uint32_t IFATiling::CalcBalanceFDParamNums(const uint32_t actCoreNum)
{
    return actCoreNum * 2 * numKvHeads_ * FIA_BALANCE_SG_BASIC_SIZE;  // 每个核可能有头规约和尾规约，一共两份规约信息
}

uint32_t IFATiling::CalcUnbalanceFDParamNums()
{
    return batchSizeQ_ * numHeads_ * kvSplitPart_;
}

bool IFATiling::GetMatmulType(ge::DataType getype, matmul_tiling::DataType *mmType)
{
    static struct {
        ge::DataType a;
        matmul_tiling::DataType b;
    } typeTrans[] = {{ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
                     {ge::DT_BF16, matmul_tiling::DataType::DT_BF16},
                     {ge::DT_INT8, matmul_tiling::DataType::DT_INT8},
                     {ge::DT_INT4, matmul_tiling::DataType::DT_INT4},
                     {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT}};

    for (uint32_t i = 0; i < sizeof(typeTrans) / sizeof(typeTrans[0]); i++) {
        if (typeTrans[i].a == getype) {
            *mmType = typeTrans[i].b;
            return true;
        }
    }
    return false;
}

ge::graphStatus IFATiling::GenTilingKey()
{
    uint8_t layoutVal{0};
    uint8_t inputQVal{0};
    uint8_t inputKvVal{0};
    uint8_t outputVal{0};
    uint8_t originVal{0};
    uint8_t splitKvVal = kvSplit_ > 0 ? 1 : 0;
    uint8_t paVal = pageAttentionFlag_ ? 1 * 2 : 0;
    uint8_t antiquantModeVal = antiquantMode_ == PER_TOKEN_MODE ? 1 * 4 : 0;
    uint64_t modeVal = static_cast<uint64_t>(ATB_MODE_VAL);
    uint8_t kvLayoutVal = 0;
    uint8_t amlaMode = 0;
    uint8_t balanceMode = static_cast<uint8_t>(balanceModeFlag_);

    // page attention 新模板上线后删除这里的特殊处理
    if (pageAttentionFlag_ && sMax_ == 0) {
        paVal = 0;
    }

    switch (inputLayout_) {
        case IfaLayout::BSND:
            layoutVal = 0;
            break;
        case IfaLayout::TND:
            layoutVal = 1;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support inputLayout%u", inputLayout_);
            return ge::GRAPH_FAILED;
    }
    switch (inputQType_) {
        case ge::DT_FLOAT16:
            inputQVal = 0;
            break;
        case ge::DT_BF16:
            inputQVal = 2U;
            break;
        case ge::DT_INT8:
            inputQVal = 3U;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support inputQType%d", inputQType_);
            return ge::GRAPH_FAILED;
    }
    switch (inputKvType_) {
        case ge::DT_FLOAT16:
            inputKvVal = 0;
            break;
        case ge::DT_BF16:
            inputKvVal = 2U;
            break;
        case ge::DT_INT8:
            inputKvVal = 3U;
            break;
        case ge::DT_INT4:
            inputKvVal = 4U;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support inputKvType%d", inputKvType_);
            return ge::GRAPH_FAILED;
    }
    switch (outputType_) {
        case ge::DT_FLOAT16:
            outputVal = 0;
            break;
        case ge::DT_BF16:
            outputVal = 2U;
            break;
        case ge::DT_INT8:
            outputVal = 3U;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support outputType %d", outputType_);
            return ge::GRAPH_FAILED;
    }

    originVal = inputQVal;
    if (ropeFlag_ && quantFlag_) {
        originVal = outputVal; // 此处应该获取ROPE的类型，需要修改
    }

    uint64_t baseOffset =
        modeVal * IFA_TILINGKEYOFFSET + (static_cast<uint64_t>(perfMode_)) * IFA_PERF_MODE_TILINGKEYOFFSET;
    if (antiquantMode_ == PER_TOKEN_MODE || antiquantMode_ == PER_CHANNEL_MODE) {
        context_->tilingKey = baseOffset + IFA_GET_TILINGKEY(layoutVal, inputQVal, inputKvVal, outputVal, originVal,
            (paVal + splitKvVal + antiquantModeVal), 0, kvLayoutVal, amlaMode, balanceMode);
    } else {
        context_->tilingKey = baseOffset + IFA_GET_TILINGKEY(layoutVal, inputQVal, inputKvVal, outputVal, originVal,
            (paVal + splitKvVal), antiquantMode_, kvLayoutVal, amlaMode, balanceMode);
    }

    constexpr uint64_t bsndTilingKey = 30000000000200000ULL;
    constexpr uint64_t tndTilingKey = 30000000000200001ULL;
    OPS_ERR_IF(context_->tilingKey != bsndTilingKey && context_->tilingKey != tndTilingKey,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "generated tiling key is not implemented by the migrated kernel"),
        return ge::GRAPH_FAILED);
    OPS_LOG_I(context_->opName, "IFA tilingKey: %lu.", context_->tilingKey);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ConvertContext(gert::TilingContext &context, IncreFlashAttentionContext &ifaContext)
{
    if (context.GetNodeName() == nullptr) {
        OPS_LOG_E("AdnFusedInferAttention", "opName got from TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    ifaContext.opName = context.GetNodeName();
    ifaContext.platformInfo = context.GetPlatformInfo();
    ifaContext.query.desc = context.GetInputDesc(QUERY_INPUT_INDEX);
    ifaContext.query.shape = context.GetInputShape(QUERY_INPUT_INDEX);
    ifaContext.key.desc = context.GetInputDesc(KEY_INPUT_INDEX);
    ifaContext.key.shape = context.GetInputShape(KEY_INPUT_INDEX);
    ifaContext.value.desc = context.GetInputDesc(VALUE_INPUT_INDEX);
    ifaContext.value.shape = context.GetInputShape(VALUE_INPUT_INDEX);
    OPS_ERR_IF((ifaContext.query.shape == nullptr) || (ifaContext.key.shape == nullptr) ||
                   (ifaContext.value.shape == nullptr),
               OPS_LOG_E(context.GetNodeName(), "shape of query, key, or value is null."),
               return ge::GRAPH_FAILED);

    auto keyShape = context.GetDynamicInputShape(KEY_INPUT_INDEX, 0);
    auto valueShape = context.GetDynamicInputShape(VALUE_INPUT_INDEX, 0);
    OPS_ERR_IF(keyShape == nullptr || valueShape == nullptr ||
                   context.GetDynamicInputShape(KEY_INPUT_INDEX, 1) != nullptr ||
                   context.GetDynamicInputShape(VALUE_INPUT_INDEX, 1) != nullptr,
               OPS_LOG_E(context.GetNodeName(), "key and value lists must each contain exactly one tensor."),
               return ge::GRAPH_FAILED);
    ifaContext.kCache = {const_cast<gert::StorageShape *>(keyShape)};
    ifaContext.vCache = {const_cast<gert::StorageShape *>(valueShape)};
    ifaContext.attnMask.desc = context.GetOptionalInputDesc(ATTN_MASK_INPUT_INDEX);
    ifaContext.attnMask.tensor = context.GetOptionalInputTensor(ATTN_MASK_INPUT_INDEX);
    ifaContext.attenOut.desc = context.GetOutputDesc(OUTPUT_INDEX);
    ifaContext.attenOut.shape = context.GetOutputShape(OUTPUT_INDEX);
    ifaContext.actualSeqLengthsQ.tensor = context.GetOptionalInputTensor(ACT_SEQ_LEN_Q_INPUT_INDEX);
    ifaContext.actualSeqLengths.tensor = context.GetOptionalInputTensor(ACT_SEQ_LEN_INPUT_INDEX);
    ifaContext.deqScale1.tensor = context.GetOptionalInputTensor(DEQUANT_SCALE_1_INPUT_INDEX);
    ifaContext.quantScale1.tensor = context.GetOptionalInputTensor(QUANT_SCALE_1_INPUT_INDEX);
    ifaContext.deqScale2.tensor = context.GetOptionalInputTensor(DEQUANT_SCALE_2_INPUT_INDEX);
    ifaContext.quantScale2.tensor = context.GetOptionalInputTensor(QUANT_SCALE_2_INPUT_INDEX);
    ifaContext.quantOffset2.tensor = context.GetOptionalInputTensor(QUANT_OFFSET_2_INPUT_INDEX);
    ifaContext.deqScale1.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_1_INPUT_INDEX);
    ifaContext.quantScale1.desc = context.GetOptionalInputDesc(QUANT_SCALE_1_INPUT_INDEX);
    ifaContext.deqScale2.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_2_INPUT_INDEX);
    ifaContext.quantScale2.desc = context.GetOptionalInputDesc(QUANT_SCALE_2_INPUT_INDEX);
    ifaContext.quantOffset2.desc = context.GetOptionalInputDesc(QUANT_OFFSET_2_INPUT_INDEX);
    ifaContext.antiquantScale.tensor = context.GetOptionalInputTensor(ANTIQUANT_SCALE_INPUT_INDEX);
    ifaContext.antiquantOffset.tensor = context.GetOptionalInputTensor(ANTIQUANT_OFFSET_INPUT_INDEX);
    ifaContext.antiquantScale.desc = context.GetOptionalInputDesc(ANTIQUANT_SCALE_INPUT_INDEX);
    ifaContext.antiquantOffset.desc = context.GetOptionalInputDesc(ANTIQUANT_OFFSET_INPUT_INDEX);
    ifaContext.blockTable.tensor = context.GetOptionalInputTensor(BLOCK_TABLE_INPUT_INDEX);
    ifaContext.blockTable.desc = context.GetOptionalInputDesc(BLOCK_TABLE_INPUT_INDEX);
    ifaContext.kvPaddingSize.tensor = context.GetOptionalInputTensor(KV_PADDING_SIZE_INPUT_INDEX);
    ifaContext.kvPaddingSize.desc = context.GetOptionalInputDesc(KV_PADDING_SIZE_INPUT_INDEX);

    auto attrs = context.GetAttrs();
    OPS_ERR_IF(attrs == nullptr, OPS_LOG_E(context.GetNodeName(), "attrs got from GE is nullptr"),
               return ge::GRAPH_FAILED);

    ifaContext.numHeads = attrs->GetAttrPointer<uint32_t>(NUM_HEADS_ATTR_INDEX);
    ifaContext.scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    ifaContext.layOut = attrs->GetStr(LAYOUT_ATTR_INDEX);
    ifaContext.kvHeadNums = attrs->GetAttrPointer<uint32_t>(KV_NUM_HEADS_ATTR_INDEX);
    ifaContext.blockSize = attrs->GetAttrPointer<uint32_t>(BLOCK_SIZE_ATTR_INDEX);
    ifaContext.innerPrecise = attrs->GetAttrPointer<uint32_t>(INNER_PRECISE_ATTR_INDEX);

    OPS_ERR_IF(context.GetWorkspaceSizes(1) == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "workSpaceSize got from GE is nullptr"),
               return ge::GRAPH_FAILED);
    ifaContext.workSpaces = context.GetWorkspaceSizes(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::RunAdnFIAKernelTiling(IncreFlashAttentionContext &context,
                                              IncreFlashAttentionTilingDataV2 &tilingData,
                                              bool isWorkspace)
{
    this->context_ = &context;
    this->tilingData_ = &tilingData.tilingBase;
    this->isWorkspace_ = isWorkspace;
    this->pageAttentionFlag_ = context_->blockTable.tensor != nullptr;

    if (this->context_->actualSeqLengths.tensor && !this->context_->actualSeqLengths.tensor->GetData<int64_t>()) {
        this->isWorkspace_ = true;
    }

    // step 1. 初始化硬件平台的相关信息。
    if (InitPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // step 2. 检查条件，决定是否满足走该算子的条件
    if (CheckIfShouldRunAdnFIA()) {
        return AtbTilingProcess();
    }

    OPS_LOG_E(context.opName, "Conditions for ATB Tiling are not met.");
    return ge::GRAPH_FAILED;
}

ge::graphStatus IFATiling::InitPlatformInfo()
{
    OPS_ERR_IF(context_->platformInfo == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "GetPlatformInfo is nullptr."),
               return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);

    aicNum_ = ascendcPlatform.GetCoreNumAic();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    OPS_ERR_IF(aicNum_ == 0 || aivNum_ == 0,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "num of core obtained is 0."),
        return ge::GRAPH_FAILED);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    context_->blockDim = ascendcPlatform.CalcTschBlockDim(aivNum_, aicNum_, aivNum_);

    OPS_ERR_IF(ascendcPlatform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND310P,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "AdnFusedInferAttention only supports Ascend 310P"),
        return ge::GRAPH_FAILED);
    socVersion_ = IfaSocVersion::SOC_ASCEND_310P;
    coreNum_ = aicNum_;

#ifdef ASCENDC_OP_TEST
    coreNum_ = 8;
    socVersion_ = IfaSocVersion::SOC_ASCEND_310P;
    libapiSize_ = 2 * 1024 * 1024;
    context_->blockDim = coreNum_;
#endif

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ParseTilingAttributes()
{
    // 1. 解析基础属性
    numHeads_ = *context_->numHeads;
    numKvHeads_ = (*context_->kvHeadNums == 0) ? numHeads_ : *context_->kvHeadNums;
    blockSize_ = *context_->blockSize;
    OPS_ERR_IF(numHeads_ == 0 || numKvHeads_ == 0 || numKvHeads_ > numHeads_ ||
                   numHeads_ % numKvHeads_ != 0,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "invalid query/KV head counts"),
        return ge::GRAPH_FAILED);
    nNumOfQInOneGroup_ = numHeads_ / numKvHeads_;

    // 2. 解析数据类型
    inputQType_ = context_->query.desc->GetDataType();
    inputKvType_ = context_->key.desc->GetDataType();
    outputType_ = context_->attenOut.desc->GetDataType();

    // 3. 解析 BatchSize
    const int64_t batchSize = pageAttentionFlag_
        ? context_->blockTable.tensor->GetStorageShape().GetDim(0)
        : context_->actualSeqLengths.tensor->GetShapeSize();
    OPS_ERR_IF(batchSize <= 0 ||
                   static_cast<uint64_t>(batchSize) > std::numeric_limits<uint32_t>::max(),
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "invalid batch size"),
        return ge::GRAPH_FAILED);
    batchSize_ = static_cast<uint32_t>(batchSize);

    // 4. 解析 HeadDim
    const auto& qShape = context_->query.shape->GetStorageShape();
    const auto dimNum = qShape.GetDimNum();
    if (dimNum == 0 || qShape.GetDim(dimNum - 1) <= 0 ||
        static_cast<uint64_t>(qShape.GetDim(dimNum - 1)) > std::numeric_limits<uint32_t>::max()) {
        OPS_LOG_E(context_->opName, "query shape is empty or scalar!");
        return ge::GRAPH_FAILED;
    }
    headDim_ = static_cast<uint32_t>(qShape.GetDim(dimNum - 1));

    // 5. 解析 query Layout 布局
    const std::string layout(context_->layOut);
    if (layout == "BSND") {
        inputLayout_ = IfaLayout::BSND;
    } else if (layout == "TND") {
        inputLayout_ = IfaLayout::TND;
    } else {
        OPS_LOG_E(context_->opName, "unsupported layout: %s", layout.c_str());
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ValidateTilingParameters()
{
    // 1. 拦截不支持的 Tensor 入参
    struct UnsupportedTensor {
        const gert::Tensor* tensor;
        const char* name;
    };

    UnsupportedTensor unsupportedList[] = {
        {context_->deqScale1.tensor, "deqScale1"},
        {context_->quantScale1.tensor, "quantScale1"},
        {context_->deqScale2.tensor, "deqScale2"},
        {context_->quantScale2.tensor, "quantScale2"},
        {context_->quantOffset2.tensor, "quantOffset2"},
        {context_->antiquantScale.tensor, "antiquantScale"},
        {context_->antiquantOffset.tensor, "antiquantOffset"},
        {context_->kvPaddingSize.tensor, "kvPaddingSize"}
    };

    for (const auto& item : unsupportedList) {
        if (item.tensor != nullptr) {
            OPS_LOG_E(context_->opName, "AdnFusedInferAttention gqa mode not support %s", item.name);
            return ge::GRAPH_FAILED;
        }
    }

    // 2. 深入检查格式与限制
    if (CheckInputFormatAndLimits() != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context_->opName, "Input format and limits check failed.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

bool IFATiling::CheckIfShouldRunAdnFIA()
{
#ifdef ASCENDC_OP_TEST
    return true;
#endif

    bool is310P = (socVersion_ == IfaSocVersion::SOC_ASCEND_310P);
    bool isPrecise = (*context_->innerPrecise == ATB_INNER_PRECISE);

    // 校验1：只有在 310P、开启精确模式、且是 PA 场景下，才去检查 Layout。
    if (!(is310P && isPrecise && pageAttentionFlag_)) {
        return false;
    }

    // 校验2：关键input的非空检查
    if (CheckBaseInputsNull() != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context_->opName, "Base inputs check failed.");
        return false;
    }

    // 操作3：解析并初始化算子属性 (提取 Tiling 所需的基础状态)
    if (ParseTilingAttributes() != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context_->opName, "Failed to parse tiling attributes.");
        return false;
    }

    // 校验4：业务强规则校验 (拦截不支持的功能、入参和数据类型)
    if (ValidateTilingParameters() != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context_->opName, "Tensor validation or limits check failed.");
        return false;
    }

    return true;
}

ge::graphStatus IFATiling::IncreFlashAttentionSetTilingData(gert::TilingContext &context,
                                                            IncreFlashAttentionTilingDataV2 &tilingData)
{
    OPS_ERR_IF(context.GetRawTilingData() == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "RawTilingData got from GE context is nullptr."),
               return GRAPH_FAILED);

    const size_t dataSize = pageAttentionFlag_
        ? ifaTilingAtbData.GetDataSize()
        : tilingData.GetDataSize();
    OPS_ERR_IF(context.GetRawTilingData()->GetCapacity() < dataSize,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "RawTilingData capacity is insufficient."),
               return GRAPH_FAILED);
    if (pageAttentionFlag_) {
        ifaTilingAtbData.SaveToBuffer(context.GetRawTilingData()->GetData(), context.GetRawTilingData()->GetCapacity());
        context.GetRawTilingData()->SetDataSize(ifaTilingAtbData.GetDataSize());
    } else {
        tilingData.SaveToBuffer(context.GetRawTilingData()->GetData(), context.GetRawTilingData()->GetCapacity());
        context.GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    }

    return ge::GRAPH_SUCCESS;
}

std::string DataTypeToSerialString(ge::DataType type)
{
    const auto it = DATATYPE_TO_STRING_MAP.find(type);
    if (it != DATATYPE_TO_STRING_MAP.end()) {
        return it->second;
    } else {
        OPS_LOG_E("AdnFusedInferAttention", "datatype %d not support", type);
        return "UNDEFINED";
    }
}

ge::graphStatus TilingAdnFIAAdapter(gert::TilingContext *context, IncreFlashAttentionContext &ifaContext,
                                                 IncreFlashAttentionTilingDataV2 &ifaTilingData)
{
    IFATiling ifaTilingNew;
    if (ifaTilingNew.RunAdnFIAKernelTiling(ifaContext, ifaTilingData) == ge::SUCCESS) {
        context->SetTilingKey(ifaContext.tilingKey);
        context->SetBlockDim(ifaContext.blockDim);
        return ifaTilingNew.IncreFlashAttentionSetTilingData(*context, ifaTilingData);
    }

    return ge::GRAPH_FAILED;
}

ge::graphStatus IFATiling::ParseMask()
{
    // 默认使能compress mask，若需调试，使用MASK_NORM
    attenMaskFlag_ = (context_->attnMask.tensor != nullptr) ? IfaMaskType::MASK_COMPRESS : IfaMaskType::NO_MASK;
    if (attenMaskFlag_) {
        OPS_LOG_D(context_->opName, "attenMaskFlag_:%d", attenMaskFlag_);
        const auto &maskShape = context_->attnMask.tensor->GetStorageShape();
        OPS_ERR_IF(maskShape.GetDimNum() != DIM_NUM_TWO,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "compressed attention mask must be rank 2"),
            return ge::GRAPH_FAILED);
        maskKvLen_ = static_cast<uint32_t>(maskShape.GetDim(1));
        maskHeadStride_ = 0;
        maskBatchStride_ = 0;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ParseTndVarlenParams(const gert::Shape& qShape)
{
    if (qShape.GetDimNum() < 1) {
        OPS_LOG_E(context_->opName, "invalid query dim num for TND");
        return ge::GRAPH_FAILED;
    }

    OPS_ERR_IF(qShape.GetDim(0) <= 0 ||
                   static_cast<uint64_t>(qShape.GetDim(0)) > std::numeric_limits<uint32_t>::max(),
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "invalid TND token dimension"),
        return ge::GRAPH_FAILED);
    tSeqSize_ = static_cast<uint32_t>(qShape.GetDim(0));

    OPS_ERR_IF(batchSize_ == 0,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "batchSize is zero in TND mode"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(context_->actualSeqLengthsQ.tensor == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "actualSeqLengthsQ is required in TND varlen concat mode"),
        return ge::GRAPH_FAILED);

    const int64_t *actualLenDataQ = context_->actualSeqLengthsQ.tensor->GetData<int64_t>();
    OPS_ERR_IF(actualLenDataQ == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "actualSeqLengthsQ data is nullptr in TND mode"),
        return ge::GRAPH_FAILED);

    actualLenQDims_ = static_cast<uint32_t>(context_->actualSeqLengthsQ.tensor->GetShapeSize());
    OPS_ERR_IF(actualLenQDims_ != batchSize_,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "actualSeqLengthsQ size must equal batchSize in TND mode"),
        return ge::GRAPH_FAILED);

    // 计算 TND 模式下的长度数组、前缀和以及 Max 长度
    tndQSeqLens_.resize(batchSize_);
    tndQPrefixSum_.resize(batchSize_ + 1, 0);
    maxQSeqLen_ = 0;

    uint64_t totalQTokens = 0;
    for (uint32_t b = 0; b < batchSize_; ++b) {
        OPS_ERR_IF(actualLenDataQ[b] <= 0 ||
                       static_cast<uint64_t>(actualLenDataQ[b]) > std::numeric_limits<uint32_t>::max(),
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "query sequence lengths must be positive uint32 values"),
            return ge::GRAPH_FAILED);
        uint32_t seqLen = static_cast<uint32_t>(actualLenDataQ[b]);
        tndQSeqLens_[b] = seqLen;
        OPS_ERR_IF(totalQTokens > std::numeric_limits<uint32_t>::max(),
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "query token count exceeds uint32"),
            return ge::GRAPH_FAILED);
        tndQPrefixSum_[b] = static_cast<uint32_t>(totalQTokens);
        totalQTokens += seqLen;
        maxQSeqLen_ = std::max(maxQSeqLen_, seqLen);
    }
    OPS_ERR_IF(totalQTokens > std::numeric_limits<uint32_t>::max(),
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "query token count exceeds uint32"),
        return ge::GRAPH_FAILED);
    tndQPrefixSum_[batchSize_] = static_cast<uint32_t>(totalQTokens);

    OPS_ERR_IF(totalQTokens != tSeqSize_,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "TND query first dim must equal sum(actualSeqLengthsQ)"),
        return ge::GRAPH_FAILED);

    qTokens_ = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ParsePagedAttentionParams()
{
    if (context_->kCache.empty()) {
        OPS_LOG_E(context_->opName, "The Key cache is empty in pa situation.");
        return ge::GRAPH_FAILED;
    }

    const int64_t maxBlocks = context_->blockTable.tensor->GetStorageShape().GetDim(1);
    const int64_t totalBlocks = context_->kCache[0]->GetStorageShape().GetDim(0);
    OPS_ERR_IF(maxBlocks <= 0 || totalBlocks <= 0 ||
                   static_cast<uint64_t>(maxBlocks) > std::numeric_limits<uint32_t>::max() ||
                   static_cast<uint64_t>(totalBlocks) > std::numeric_limits<uint32_t>::max() ||
                   static_cast<uint64_t>(maxBlocks) * blockSize_ > std::numeric_limits<uint32_t>::max(),
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "paged-attention dimensions exceed uint32"),
        return ge::GRAPH_FAILED);
    maxBlockNumPerBatch_ = static_cast<uint32_t>(maxBlocks);
    totalBlockNum_ = static_cast<uint32_t>(totalBlocks);
    sMax_ = maxBlockNumPerBatch_ * blockSize_;

    // 计算 Head 切分策略
    const uint32_t headUBSize = 128;
    headSplit_ = std::max(1u, headUBSize / ((blockSize_ + BLOCK_SIZE * 4 - 1) / BLOCK_SIZE * 4));

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::AtbParamGet()
{
    // 1. 获取基础简单属性
    scaleValue_ = *context_->scaleValue;
    if (headDim_ == 256) {
        seqStepQ_ = DEFAULT_QUERY_SEQ_STEP_HEAD_DIM_256;
    } else {
        seqStepQ_ = DEFAULT_QUERY_SEQ_STEP_HEAD_DIM_128_LESS;
    }

    const auto &qShape = context_->query.shape->GetStorageShape();

    // 2. 根据不同的 Layout 解析并强校验专属属性
    if (inputLayout_ == IfaLayout::TND) {
        if (ParseTndVarlenParams(qShape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else if (inputLayout_ == IfaLayout::BSND) {
        // BSND 模式：S 维度在 index 1
        OPS_ERR_IF(qShape.GetDim(DIM_NUM_ONE) <= 0 ||
                       static_cast<uint64_t>(qShape.GetDim(DIM_NUM_ONE)) > std::numeric_limits<uint32_t>::max(),
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "invalid BSND query sequence dimension"),
            return ge::GRAPH_FAILED);
        qTokens_ = static_cast<uint32_t>(qShape.GetDim(DIM_NUM_ONE));
    }

    // 3. 解析 Paged Attention 专属的 KV Cache 属性
    if (pageAttentionFlag_) {
        if (ParsePagedAttentionParams() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    // 4. 解析 Mask 属性
    if (ParseMask() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::AtbParamSet()
{
    tilingDataBase_->set_batchSize(batchSize_);
    tilingDataBase_->set_headSize(headDim_);
    tilingDataBase_->set_qHeadNum(numHeads_);
    tilingDataBase_->set_kvHeadNum(numKvHeads_);
    tilingDataBase_->set_totalBlockNum(totalBlockNum_);
    tilingDataBase_->set_scaleValue(scaleValue_);
    tilingDataBase_->set_querySeqStep(seqStepQ_);
    tilingDataCore_->set_qTokens(qTokens_);
    tilingDataCore_->set_isTriu(0);
    tilingDataBase_->set_attenMaskFlag(attenMaskFlag_);
    tilingDataCore_->set_maskHeadStride(maskHeadStride_);
    tilingDataCore_->set_maskBatchStride(maskBatchStride_);
    tilingDataCore_->set_maskKvLen(maskKvLen_);
    if (pageAttentionFlag_) {
        tilingDataBase_->set_blockSize(blockSize_);
        tilingDataBase_->set_maxBlockNumPerBatch(maxBlockNumPerBatch_);
        tilingDataCore_->set_headSplit(headSplit_);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::AtbSplitBlock()
{
    const uint32_t taskNum = GetTotalQTaskNum();
    context_->blockDim = taskNum < context_->blockDim ? taskNum : context_->blockDim;
    OPS_ERR_IF(context_->blockDim == 0, OPS_LOG_E(context_->opName, "block dim is zero."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->blockDim > MAX_CORE_NUM,
        OPS_LOG_E(context_->opName, "block dim exceeds the migrated tiling-data capacity."),
        return ge::GRAPH_FAILED);

    const uint32_t taskNumPerCore = taskNum / context_->blockDim;
    const uint32_t tailTaskNum = taskNum % context_->blockDim;
    uint32_t taskStart = 0;
    uint32_t taskEnd = 0;
    std::vector<uint32_t> startTaskId(MAX_CORE_NUM, 0U);
    std::vector<uint32_t> endTaskId(MAX_CORE_NUM, 0U);
    std::vector<uint32_t> startBatch(MAX_CORE_NUM, 0U);
    std::vector<uint32_t> endBatch(MAX_CORE_NUM, 0U);

    auto FindBatchByTaskId = [this](uint32_t taskId) -> uint32_t {
        uint64_t acc = 0;
        for (uint32_t b = 0; b < batchSize_; ++b) {
            const uint64_t qBlkNum =
                (static_cast<uint64_t>(tndQSeqLens_[b]) + seqStepQ_ - 1) / seqStepQ_;
            const uint64_t batchTaskNum = qBlkNum * numHeads_;
            if (taskId < acc + batchTaskNum) {
                return b;
            }
            acc += batchTaskNum;
        }
        return batchSize_ == 0 ? 0 : (batchSize_ - 1);
    };

    for (uint32_t blockIdx = 0; blockIdx < context_->blockDim; blockIdx++) {
        taskStart = taskEnd;
        taskEnd = blockIdx < tailTaskNum ? taskEnd + taskNumPerCore + 1 : taskEnd + taskNumPerCore;
        startTaskId[blockIdx] = taskStart;
        endTaskId[blockIdx] = taskEnd;

        startBatch[blockIdx] = FindBatchByTaskId(taskStart);
        endBatch[blockIdx] = (taskEnd == 0) ? 0 : FindBatchByTaskId(taskEnd - 1);
    }

    tilingDataCore_->set_startTaskId(startTaskId.data());
    tilingDataCore_->set_endTaskId(endTaskId.data());
    tilingDataCore_->set_startBatch(startBatch.data());
    tilingDataCore_->set_endBatch(endBatch.data());
    return ge::GRAPH_SUCCESS;
}

uint32_t IFATiling::GetTotalQTaskNum()
{
    // Both TND and BSND get total Q length from actual seq length.
    if (inputLayout_ == IfaLayout::TND || inputLayout_ == IfaLayout::BSND) {
        OPS_ERR_IF(context_->actualSeqLengthsQ.tensor == nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
                "actualSeqLengthsQ is required in TND mode"),
            return 0);

        const int64_t actualLenCount = context_->actualSeqLengthsQ.tensor->GetShapeSize();
        if (actualLenCount <= 0 || static_cast<uint64_t>(actualLenCount) > std::numeric_limits<uint32_t>::max()) {
            return 0;
        }
        actualLenQDims_ = static_cast<uint32_t>(actualLenCount);
        if (actualLenQDims_ != batchSize_) {
            return 0;
        }
        const int64_t *actualLenDataQ = context_->actualSeqLengthsQ.tensor->GetData<int64_t>();
        if (actualLenDataQ == nullptr) {
            return 0;
        }

        tndQSeqLens_.resize(batchSize_);
        uint64_t totalQblockSum = 0;
        for (uint32_t bIdx = 0; bIdx < actualLenQDims_; ++bIdx) {
            if (actualLenDataQ[bIdx] <= 0 ||
                static_cast<uint64_t>(actualLenDataQ[bIdx]) > std::numeric_limits<uint32_t>::max()) {
                return 0;
            }
            uint32_t curSeqLenQ = static_cast<uint32_t>(actualLenDataQ[bIdx]);
            if (inputLayout_ == IfaLayout::BSND && curSeqLenQ > qTokens_) {
                return 0;
            }
            const uint64_t tmpBlkNum =
                (static_cast<uint64_t>(curSeqLenQ) + seqStepQ_ - 1) / seqStepQ_;
            tndQSeqLens_[bIdx] = curSeqLenQ;
            totalQblockSum += tmpBlkNum;
        }
        const uint64_t taskCount = totalQblockSum * numHeads_;
        return taskCount <= std::numeric_limits<uint32_t>::max()
            ? static_cast<uint32_t>(taskCount)
            : 0;
    }
    // Fallback, which should never be reached.
    return batchSize_ * numHeads_;
}

ge::graphStatus IFATiling::AtbTilingProcess()
{
    if (pageAttentionFlag_) {
        this->tilingDataBase_ = &ifaTilingAtbData.tilingBase;
        this->tilingDataCore_ = &ifaTilingAtbData.tilingPerCore;
    }

    if (AtbParamGet() != ge::SUCCESS ||
        AtbParamSet() != ge::SUCCESS ||
        AtbSplitBlock() != ge::SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    workspaceSize_ = libapiSize_;
    if (context_->workSpaces) {
        context_->workSpaces[0] = workspaceSize_;
    }
    OPS_LOG_D(context_->opName, "IFA block dim:%u aivNum:%u aicNum:%u", context_->blockDim, aivNum_, aicNum_);
    OPS_LOG_D(context_->opName, "batchSize_:%d", batchSize_);

    OPS_LOG_D(context_->opName, "headDim_:%d", headDim_);
    OPS_LOG_D(context_->opName, "numHeads_:%d", numHeads_);
    OPS_LOG_D(context_->opName, "numKvHeads_:%d", numKvHeads_);
    OPS_LOG_D(context_->opName, "maxBlockNumPerBatch_:%d", maxBlockNumPerBatch_);
    OPS_LOG_D(context_->opName, "totalBlockNum_:%d", totalBlockNum_);
    OPS_LOG_D(context_->opName, "scaleValue_:%lf", scaleValue_);

    return GenTilingKey();
}

IFA_EXTERN_C ge::graphStatus TilingIncreFlashAttention(gert::TilingContext *context)
{
    OPS_ERR_IF(context == nullptr, OPS_REPORT_VECTOR_INNER_ERR("AdnFusedInferAttention", "Context is nullptr."),
               return ge::GRAPH_FAILED);
    IncreFlashAttentionTilingDataV2 tilingData;
    IncreFlashAttentionContext ifaContext{.opName = nullptr,
                                          .platformInfo = nullptr,
                                          .query = {nullptr, nullptr},
                                          .key = {nullptr, nullptr},
                                          .value = {nullptr, nullptr},
                                          .attnMask = {nullptr, nullptr},
                                          .actualSeqLengthsQ = {nullptr, nullptr},
                                          .actualSeqLengths = {nullptr, nullptr},
                                          .deqScale1 = {nullptr, nullptr},
                                          .quantScale1 = {nullptr, nullptr},
                                          .deqScale2 = {nullptr, nullptr},
                                          .quantScale2 = {nullptr, nullptr},
                                          .quantOffset2 = {nullptr, nullptr},
                                          .antiquantScale = {nullptr, nullptr},
                                          .antiquantOffset = {nullptr, nullptr},
                                          .blockTable = {nullptr, nullptr},
                                          .queryPaddingSize = {nullptr, nullptr},
                                          .kvPaddingSize = {nullptr, nullptr},
                                          .keyAntiquantScale = {nullptr, nullptr},
                                          .keyAntiquantOffset = {nullptr, nullptr},
                                          .valueAntiquantScale = {nullptr, nullptr},
                                          .valueAntiquantOffset = {nullptr, nullptr},
                                          .keySharedPrefix = {nullptr, nullptr},
                                          .valueSharedPrefix = {nullptr, nullptr},
                                          .actualSharedPrefixLen = {nullptr, nullptr},
                                          .queryRope = {nullptr, nullptr},
                                          .keyRope = {nullptr, nullptr},
                                          .keyRopeAntiquantScale = {nullptr, nullptr},
                                          .attenOut = {nullptr, nullptr},
                                          .lseOut = {nullptr, nullptr},
                                          .numHeads = nullptr,
                                          .preToken = nullptr,
                                          .nextToken = nullptr,
                                          .scaleValue = nullptr,
                                          .kvHeadNums = nullptr,
                                          .layOut = nullptr,
                                          .blockSize = nullptr,
                                          .innerPrecise = nullptr,
                                          .antiquantMode = nullptr,
                                          .softmaxLseFlag = nullptr,
                                          .keyAntiquantMode = nullptr,
                                          .valueAntiquantMode = nullptr,
                                          .sparseMode = nullptr,
                                          .workSpaces = nullptr,
                                          .kCache = {nullptr},
                                          .vCache = {nullptr},
                                          .tilingKey = 0,
                                          .blockDim = 0};
    if (IFATiling::ConvertContext(*context, ifaContext) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context->GetNodeName(), "Error occurred while converting tilingContext to ifa context");
        return ge::GRAPH_FAILED;
    }
    return TilingAdnFIAAdapter(context, ifaContext, tilingData);
}
} // namespace optiling

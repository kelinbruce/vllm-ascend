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
 * \file adn_fused_infer_attention_tiling_check.cc
 * \brief
 */

#include "adn_fused_infer_attention_tiling.h"
#include "adn_fused_infer_attention_tiling_base.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <graph/utils/type_utils.h>
#include "error/ops_error.h"
#include "register/op_def_registry.h"


using namespace ge;
using namespace AscendC;
namespace optiling {

ge::graphStatus IFATiling::CheckBaseInputsNull()
{
    // Check base input tensors
    OPS_ERR_IF(context_->query.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor query is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->query.shape->GetStorageShape().GetShapeSize() == 0,
               OPS_LOG_E(context_->opName, "Tensor q is empty cause shapesize is 0."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->query.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor query is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->key.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor k is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->key.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor k is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->value.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor value is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->value.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor value is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->attenOut.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor output is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->attenOut.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor output is nullptr"),
               return ge::GRAPH_FAILED);

    // Check base input attrs
    OPS_ERR_IF(context_->numHeads == nullptr, OPS_LOG_E(context_->opName, "attr numHeads is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->scaleValue == nullptr, OPS_LOG_E(context_->opName, "attr scaleValue is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->kvHeadNums == nullptr, OPS_LOG_E(context_->opName, "attr kvHeadNums is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->layOut == nullptr, OPS_LOG_E(context_->opName, "attr layOut is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->blockSize == nullptr, OPS_LOG_E(context_->opName, "attr blockSize is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->innerPrecise == nullptr, OPS_LOG_E(context_->opName, "attr innerPrecise is nullptr"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool IFATiling::IsSupportFormat(const ge::Format format)
{
    if (format == ge::FORMAT_ND) {
        return true;
    }
    if (format == ge::FORMAT_NCHW) {
        return true;
    }
    if (format == ge::FORMAT_NHWC) {
        return true;
    }
    if (format == ge::FORMAT_NCDHW) {
        return true;
    }
    return false;
}

ge::graphStatus IFATiling::CheckInputParameterFormat()
{
    auto qFormat = context_->query.desc->GetOriginFormat();
    auto kFormat = context_->key.desc->GetOriginFormat();
    auto vFormat = context_->value.desc->GetOriginFormat();

    OPS_ERR_IF(
        (!IsSupportFormat(qFormat)), OPS_LOG_E(
            context_->opName, "Query format %d should be ND/NCHW/NHWC/NCDHW", qFormat), return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (!IsSupportFormat(kFormat)), OPS_LOG_E(
            context_->opName, "Key format %d should be ND/NCHW/NHWC/NCDHW", kFormat), return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (!IsSupportFormat(vFormat)), OPS_LOG_E(
            context_->opName, "Value format %d should be ND/NCHW/NHWC/NCDHW", vFormat), return ge::GRAPH_FAILED);
    if (context_->attnMask.desc != nullptr) {
        auto mFormat = context_->attnMask.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(mFormat)),
                OPS_LOG_E(context_->opName, "attn_mask format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if (context_->kvPaddingSize.desc != nullptr) {
        auto kvPaddingFormat = context_->kvPaddingSize.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(kvPaddingFormat)),
                OPS_LOG_E(context_->opName, "padding_size format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if (context_->keySharedPrefix.desc != nullptr) {
        auto kPrefixFormat = context_->keySharedPrefix.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(kPrefixFormat)),
                OPS_LOG_E(context_->opName, "k_prefix format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if (context_->valueSharedPrefix.desc != nullptr) {
        auto vPrefixFormat = context_->valueSharedPrefix.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(vPrefixFormat)),
                OPS_LOG_E(context_->opName, "v_prefix format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckInputAntiquantFormat()
{
    if (context_->antiquantScale.desc != nullptr) {
        auto aScaleFormat = context_->antiquantScale.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(aScaleFormat)),
                OPS_LOG_E(context_->opName, "antiquantScale format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if (context_->antiquantOffset.desc != nullptr) {
        auto aOffsetFormat = context_->antiquantOffset.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(aOffsetFormat)),
                OPS_LOG_E(context_->opName, "antiquantOffset format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if (context_->keyAntiquantScale.desc != nullptr) {
        auto kScaleFormat = context_->keyAntiquantScale.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(kScaleFormat)),
                OPS_LOG_E(context_->opName, "keyAntiquantScale format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if (context_->keyAntiquantOffset.desc != nullptr) {
        auto kOffsetFormat = context_->keyAntiquantOffset.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(kOffsetFormat)),
                OPS_LOG_E(context_->opName, "keyAntiquantOffset format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if (context_->valueAntiquantScale.desc != nullptr) {
        auto vScaleFormat = context_->valueAntiquantScale.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(vScaleFormat)),
                OPS_LOG_E(context_->opName, "valueAntiquantScale format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if (context_->valueAntiquantOffset.desc != nullptr) {
        auto vOffsetFormat = context_->valueAntiquantOffset.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(vOffsetFormat)),
                OPS_LOG_E(context_->opName, "valueAntiquantOffset format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckAtbBaseParams()
{
    OPS_ERR_IF((numHeads_ <= 0),
        OPS_LOG_E(context_->opName, "headSize is invalid."),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((numKvHeads_ <= 0 || numKvHeads_ > numHeads_ || numHeads_ % numKvHeads_ != 0),
        OPS_LOG_E(context_->opName, "kvHead is invalid."),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((context_->kCache.empty()),
        OPS_LOG_E(context_->opName, "kCache is null."),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((context_->vCache.empty()),
        OPS_LOG_E(context_->opName, "vCache is null."),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((context_->actualSeqLengths.tensor == nullptr),
        OPS_LOG_E(context_->opName, "only support the length of actualSeqLength is batch in gqa mode, not nullptr"),
        return ge::GRAPH_FAILED);

    const int64_t actualKvCount = context_->actualSeqLengths.tensor->GetShapeSize();
    const int64_t *actualKvData = context_->actualSeqLengths.tensor->GetData<int64_t>();
    OPS_ERR_IF(actualKvCount != static_cast<int64_t>(batchSize_) || actualKvData == nullptr,
        OPS_LOG_E(context_->opName, "actualSeqLengthsKv must contain one host value per batch"),
        return ge::GRAPH_FAILED);
    const auto &blockTableShape = context_->blockTable.tensor->GetStorageShape();
    OPS_ERR_IF(blockTableShape.GetDimNum() != 2 || blockTableShape.GetDim(1) <= 0,
        OPS_LOG_E(context_->opName, "block_table must have positive rank-2 geometry"),
        return ge::GRAPH_FAILED);
    const uint64_t maxKvTokens = static_cast<uint64_t>(blockTableShape.GetDim(1)) * blockSize_;
    for (uint32_t batch = 0; batch < batchSize_; ++batch) {
        OPS_ERR_IF(actualKvData[batch] <= 0 ||
                       static_cast<uint64_t>(actualKvData[batch]) > maxKvTokens,
            OPS_LOG_E(context_->opName, "actualSeqLengthsKv values must fit the allocated block table"),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckAtbInputDtype()
{
    OPS_ERR_IF((inputQType_ != ge::DT_FLOAT16),
        OPS_LOG_E(context_->opName, "query dtype %u invalid, should be float16", inputQType_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((inputKvType_ != ge::DT_FLOAT16),
        OPS_LOG_E(context_->opName, "key and vaule dtype %u invalid, should be float16", inputKvType_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(context_->value.desc->GetDataType() != ge::DT_FLOAT16 ||
                   outputType_ != ge::DT_FLOAT16,
        OPS_LOG_E(context_->opName, "value and output dtype must be float16"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckAtbPageAttention()
{
    static const size_t BLOCK_TABLE_DIM_NUM = 2;

    if (!pageAttentionFlag_) {
        return ge::GRAPH_SUCCESS;
    }

    auto blockTablesShape = context_->blockTable.tensor->GetStorageShape();
    ge::DataType inputBlockTableType_ = context_->blockTable.desc->GetDataType();
    const uint64_t taskNum = static_cast<uint64_t>(numHeads_) * batchSize_;

    OPS_ERR_IF((inputBlockTableType_ != ge::DT_INT32),
        OPS_LOG_E(context_->opName, "block_table dtype %u invalid, should be int32", inputBlockTableType_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((blockTablesShape.GetDimNum() != BLOCK_TABLE_DIM_NUM),
        OPS_LOG_E(context_->opName, "blockTables dim num %lu, invalid, should be %lu",
            blockTablesShape.GetDimNum(), BLOCK_TABLE_DIM_NUM),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(blockTablesShape.GetDim(0) != static_cast<int64_t>(batchSize_) ||
                   blockTablesShape.GetDim(1) <= 0,
        OPS_LOG_E(context_->opName, "block_table shape must be [batch, max_blocks]"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(taskNum > std::numeric_limits<uint32_t>::max(),
        OPS_LOG_E(context_->opName, "param is invalid"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((blockSize_ <= 0 || blockSize_ % 16 != 0),
        OPS_LOG_E(context_->opName, "blockSize is invalid"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((static_cast<uint64_t>(headDim_) * blockSize_ > 128U * 128U),
        OPS_LOG_E(context_->opName, "headDim * blockSize should no greater than 128 * 128"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckAtbQueryShape(const gert::StorageShape *queryShape)
{
    static const size_t Q_CACHE_DIM_NUM_BSND = 4;
    static const size_t Q_CACHE_DIM_NUM_TND = 3;

    const size_t queryDimNum = queryShape->GetStorageShape().GetDimNum();

    if (inputLayout_ == IfaLayout::TND) {
        OPS_ERR_IF((queryDimNum != Q_CACHE_DIM_NUM_TND),
            OPS_LOG_E(context_->opName,
                "query dim num %lu, invalid, should be %lu for TND",
                queryDimNum, Q_CACHE_DIM_NUM_TND),
            return ge::GRAPH_FAILED);
    } else if (inputLayout_ == IfaLayout::BSND){
        OPS_ERR_IF((queryDimNum != Q_CACHE_DIM_NUM_BSND),
            OPS_LOG_E(context_->opName,
                "query dim num %lu, invalid, should be %lu",
                queryDimNum, Q_CACHE_DIM_NUM_BSND),
            return ge::GRAPH_FAILED);
    }

    const auto &shape = queryShape->GetStorageShape();
    const size_t headsIndex = inputLayout_ == IfaLayout::TND ? 1 : 2;
    OPS_ERR_IF(shape.GetDim(headsIndex) != static_cast<int64_t>(numHeads_) ||
                   shape.GetDim(shape.GetDimNum() - 1) <= 0,
        OPS_LOG_E(context_->opName, "query head geometry does not match numHeads"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckAtbKvShapeAndToken(const gert::StorageShape *queryShape,
                                                   const gert::StorageShape *keyShape,
                                                   const gert::StorageShape *valueShape)
{
    static const size_t KV_CACHE_DIM_NUM = 4;

    OPS_ERR_IF((keyShape->GetStorageShape().GetDimNum() != KV_CACHE_DIM_NUM),
        OPS_LOG_E(context_->opName,
            "key dim num %lu, invalid, should be %lu",
            keyShape->GetStorageShape().GetDimNum(), KV_CACHE_DIM_NUM),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((valueShape->GetStorageShape().GetDimNum() != KV_CACHE_DIM_NUM),
        OPS_LOG_E(context_->opName,
            "value dim num %lu, invalid, should be %lu",
            valueShape->GetStorageShape().GetDimNum(), KV_CACHE_DIM_NUM),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((keyShape->GetStorageShape().GetDim(3) != 16),
        OPS_LOG_E(context_->opName, "K_cache Shape should be in nz format"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((valueShape->GetStorageShape().GetDim(3) != 16),
        OPS_LOG_E(context_->opName, "V_cache Shape should be in nz format"),
        return ge::GRAPH_FAILED);

    const auto &keyStorageShape = keyShape->GetStorageShape();
    const auto &valueStorageShape = valueShape->GetStorageShape();
    OPS_ERR_IF(!ShapeEqual(keyStorageShape, valueStorageShape),
        OPS_LOG_E(context_->opName, "key and value cache shapes must match"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(keyStorageShape.GetDim(0) <= 0 || keyStorageShape.GetDim(1) <= 0 ||
                   keyStorageShape.GetDim(2) != static_cast<int64_t>(blockSize_) ||
                   static_cast<uint64_t>(keyStorageShape.GetDim(1)) * 16U !=
                       static_cast<uint64_t>(numKvHeads_) * headDim_,
        OPS_LOG_E(context_->opName, "invalid physical NZ cache geometry"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((headDim_ > 256 || headDim_ <= 0),
        OPS_LOG_E(context_->opName, "headdim is invalid"),
        return ge::GRAPH_FAILED);

    const int64_t numTokens = (inputLayout_ == IfaLayout::TND) ?
        queryShape->GetStorageShape().GetDim(0) :
        queryShape->GetStorageShape().GetDim(1);

    OPS_ERR_IF((numTokens <= 0 || batchSize_ <= 0 || numHeads_ <= 0),
        OPS_LOG_E(context_->opName, "param must > 0"),
        return ge::GRAPH_FAILED);

    // 默认使能compress mask，若需调试，使用MASK_NORM
    if (context_->attnMask.tensor != nullptr) {
        OPS_ERR_IF(context_->attnMask.desc == nullptr ||
                       context_->attnMask.desc->GetDataType() != ge::DT_FLOAT16,
            OPS_LOG_E(context_->opName, "compressed attention mask must be float16"),
            return ge::GRAPH_FAILED);
        const auto &maskShape = context_->attnMask.tensor->GetStorageShape();
        const bool mask128 = headDim_ == 128 && maskShape.GetDimNum() == 2 &&
            maskShape.GetDim(0) == 191 && maskShape.GetDim(1) == 128;
        const bool mask256 = headDim_ == 256 && maskShape.GetDimNum() == 2 &&
            maskShape.GetDim(0) == 95 && maskShape.GetDim(1) == 64;
        OPS_ERR_IF(!mask128 && !mask256,
            OPS_LOG_E(context_->opName, "invalid compressed attention mask shape"),
            return ge::GRAPH_FAILED);
        attenMaskFlag_ = IfaMaskType::MASK_COMPRESS;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessCheckATBInput()
{
    const gert::StorageShape *queryShape = context_->query.shape;
    const gert::StorageShape *keyShape = context_->kCache[0];
    const gert::StorageShape *valueShape = context_->vCache[0];

    if (CheckAtbBaseParams() != ge::GRAPH_SUCCESS ||
        CheckAtbInputDtype() != ge::GRAPH_SUCCESS ||
        CheckAtbPageAttention() != ge::GRAPH_SUCCESS ||
        CheckAtbQueryShape(queryShape) != ge::GRAPH_SUCCESS ||
        CheckAtbKvShapeAndToken(queryShape, keyShape, valueShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckInputFormatAndLimits()
{
    if (CheckInputParameterFormat() != ge::GRAPH_SUCCESS ||
        CheckInputAntiquantFormat() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(
        (!ropeFlag_) && (nNumOfQInOneGroup_ > 64),
        OPS_LOG_E(context_->opName, "numHeads_ / numKvHeads_ = %u, cannot be greater than 64", nNumOfQInOneGroup_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        ((!ropeFlag_) && inputQType_ == ge::DT_INT8 && inputKvType_ == ge::DT_INT8),
        OPS_LOG_E(context_->opName, "IFA not support qkv datatype all int8."), return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        ((inputQType_ == ge::DT_FLOAT16) &&
        (inputKvType_ != ge::DT_FLOAT16 && inputKvType_ != ge::DT_INT8 && inputKvType_ != ge::DT_INT4)),
        OPS_LOG_E(context_->opName, "when input Q type is fp16, KV type %d should be fp16 or int8 or int4",
        inputKvType_), return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        ((inputQType_ == ge::DT_BF16) &&
        (inputKvType_ != ge::DT_BF16 && inputKvType_ != ge::DT_INT8 && inputKvType_ != ge::DT_INT4)),
        OPS_LOG_E(context_->opName, "when input Q type is bf16, KV type %d should be bf16 or int8 or int4",
        inputKvType_), return ge::GRAPH_FAILED);

    if (pageAttentionFlag_) {
        OPS_ERR_IF(
            (inputKvType_ == ge::DT_FLOAT16 || inputKvType_ == ge::DT_BF16) && (blockSize_ % 16 != 0),
            OPS_LOG_E(context_->opName, "blockSize=%u, it need align to 16 when kv dtype is fp16/bf16.", blockSize_),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (inputKvType_ == ge::DT_INT8) && (blockSize_ % 32 != 0),
            OPS_LOG_E(context_->opName, "blockSize=%u, it need align to 32 when kv dtype is int8.", blockSize_),
            return ge::GRAPH_FAILED);
    }

    return ProcessCheckATBInput();
}

bool IFATiling::ShapeEqual(const gert::Shape &aShape, const gert::Shape &bShape)
{
    if (aShape.GetDimNum() != bShape.GetDimNum()) {
        return false;
    }

    for (size_t idx = 0; idx < aShape.GetDimNum(); idx++) {
        if (aShape.GetDim(idx) != bShape.GetDim(idx)) {
            return false;
        }
    }

    return true;
}

} // namespace optiling

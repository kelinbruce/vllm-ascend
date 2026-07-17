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
 * \file fallback_adn_fused_infer_attention.cpp
 * \brief
 */

#include <vector>
#include "fallback_comm.h"
#include "fallback.h"
#include "error/ops_error.h"

#ifdef __cplusplus
extern "C" {
#endif
namespace fallback {

using namespace ge;
using namespace gert;
static const size_t QUERY_INDEX = 0;
static const size_t KEY_INDEX = 1;
static const size_t VALUE_INDEX = 2;
static const size_t ATTEN_MASK_INDEX = 3;
static const size_t ACTUAL_SEQ_LEN_Q_INDEX = 4;
static const size_t ACTUAL_SEQ_LEN_KV_INDEX = 5;
static const size_t DEQUANT_SCALE_1_INDEX = 6;
static const size_t QUANT_SCALE_1_INDEX = 7;
static const size_t DEQUANT_SCALE_2_INDEX = 8;
static const size_t QUANT_SCALE_2_INDEX = 9;
static const size_t QUANT_OFFSET_2_INDEX = 10;
static const size_t ANTIQUANT_SCALE_INDEX = 11;
static const size_t ANTIQUANT_OFFSET_INDEX = 12;
static const size_t BLOCK_TABLE_INDEX = 13;
static const size_t KV_PADDING_SIZE_INDEX = 14;
static const size_t NUM_HEADS_INDEX = 0;
static const size_t SCALE_VALUE_INDEX = 1;
static const size_t LAYOUT_INDEX = 2;
static const size_t KV_HEAD_NUM_INDEX = 3;
static const size_t BLOCK_SIZE_INDEX = 4;
static const size_t INNER_PRECISE_INDEX = 5;

graphStatus IncreHostExecuteFunc(OpExecuteContext *host_api_ctx)
{
    OPS_ERR_IF(host_api_ctx == nullptr, OPS_LOG_E("aclnnfallback", "host_api_ctx is null"), return GRAPH_FAILED);

    auto query = host_api_ctx->GetInputTensor(QUERY_INDEX);
    OPS_ERR_IF(query == nullptr, OPS_LOG_E("aclnnfallback", "query is null"), return GRAPH_FAILED);

    auto key = host_api_ctx->GetDynamicInputTensor(KEY_INDEX, 0);
    OPS_ERR_IF(key == nullptr, OPS_LOG_E("aclnnfallback", "key is null"), return GRAPH_FAILED);
    OPS_ERR_IF(host_api_ctx->GetDynamicInputTensor(KEY_INDEX, 1) != nullptr,
               OPS_LOG_E("aclnnfallback", "key list must contain exactly one tensor"), return GRAPH_FAILED);

    auto value = host_api_ctx->GetDynamicInputTensor(VALUE_INDEX, 0);
    OPS_ERR_IF(value == nullptr, OPS_LOG_E("aclnnfallback", "value is null"), return GRAPH_FAILED);
    OPS_ERR_IF(host_api_ctx->GetDynamicInputTensor(VALUE_INDEX, 1) != nullptr,
               OPS_LOG_E("aclnnfallback", "value list must contain exactly one tensor"), return GRAPH_FAILED);

    auto output = host_api_ctx->GetOutputTensor(0);
    OPS_ERR_IF(output == nullptr, OPS_LOG_E("aclnnfallback", "output is null"), return GRAPH_FAILED);

    std::vector<const gert::Tensor *> ge_tenserListKey;
    ge_tenserListKey.push_back(key);

    std::vector<const gert::Tensor *> ge_tenserListValue;
    ge_tenserListValue.push_back(value);

    auto attenMaskGe = host_api_ctx->GetOptionalInputTensor(ATTEN_MASK_INDEX);
    auto actualSeqLengthsQGe = host_api_ctx->GetOptionalInputTensor(ACTUAL_SEQ_LEN_Q_INDEX);
    auto actualSeqLengthsKvGe = host_api_ctx->GetOptionalInputTensor(ACTUAL_SEQ_LEN_KV_INDEX);
    auto dequantScale1Ge = host_api_ctx->GetOptionalInputTensor(DEQUANT_SCALE_1_INDEX);
    auto quantScale1Ge = host_api_ctx->GetOptionalInputTensor(QUANT_SCALE_1_INDEX);
    auto dequantScale2Ge = host_api_ctx->GetOptionalInputTensor(DEQUANT_SCALE_2_INDEX);
    auto quantScale2Ge = host_api_ctx->GetOptionalInputTensor(QUANT_SCALE_2_INDEX);
    auto quantOffset2Ge = host_api_ctx->GetOptionalInputTensor(QUANT_OFFSET_2_INDEX);
    auto antiquantScaleGe = host_api_ctx->GetOptionalInputTensor(ANTIQUANT_SCALE_INDEX);
    auto antiquantOffsetGe = host_api_ctx->GetOptionalInputTensor(ANTIQUANT_OFFSET_INDEX);
    auto blocktableGe = host_api_ctx->GetOptionalInputTensor(BLOCK_TABLE_INDEX);
    auto kvPaddingSizeGe = host_api_ctx->GetOptionalInputTensor(KV_PADDING_SIZE_INDEX);
    OPS_ERR_IF(dequantScale1Ge != nullptr || quantScale1Ge != nullptr ||
                   dequantScale2Ge != nullptr || quantScale2Ge != nullptr ||
                   quantOffset2Ge != nullptr || antiquantScaleGe != nullptr ||
                   antiquantOffsetGe != nullptr || kvPaddingSizeGe != nullptr,
               OPS_LOG_E("aclnnfallback", "quantization, antiquantization, and KV padding are unsupported"),
               return GRAPH_FAILED);
    OPS_ERR_IF(actualSeqLengthsQGe == nullptr || actualSeqLengthsKvGe == nullptr || blocktableGe == nullptr,
               OPS_LOG_E("aclnnfallback", "sequence lengths and block table are required"),
               return GRAPH_FAILED);

    std::vector<int64_t> actSeqArrayQ;
    if (actualSeqLengthsQGe != nullptr) {
        const int64_t *actSeqDataQ = actualSeqLengthsQGe->GetData<int64_t>();
        if (actSeqDataQ != nullptr) {
            const size_t lenQ = static_cast<size_t>(actualSeqLengthsQGe->GetShapeSize());
            for (size_t i = 0; i < lenQ; i++) {
                actSeqArrayQ.push_back(actSeqDataQ[i]);
            }
        }
    }

    std::vector<int64_t> actSeqArrayKv;
    if (actualSeqLengthsKvGe != nullptr) {
        const int64_t *actSeqDataKv = actualSeqLengthsKvGe->GetData<int64_t>();
        if (actSeqDataKv != nullptr) {
            const size_t len = static_cast<size_t>(actualSeqLengthsKvGe->GetShapeSize());
            for (size_t i = 0; i < len; i++) {
                actSeqArrayKv.push_back(actSeqDataKv[i]);
            }
        }
    }

    auto attrs = host_api_ctx->GetAttrs();
    OPS_ERR_IF(attrs == nullptr, OPS_LOG_E("aclnnfallback", "attr is null"), return GRAPH_FAILED);

    const uint32_t *num_heads = attrs->GetAttrPointer<uint32_t>(NUM_HEADS_INDEX);
    const float *scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_INDEX);
    const char *layout = attrs->GetAttrPointer<char>(LAYOUT_INDEX);
    const uint32_t *kvHeadNum = attrs->GetAttrPointer<uint32_t>(KV_HEAD_NUM_INDEX);
    const uint32_t *blockSize = attrs->GetAttrPointer<uint32_t>(BLOCK_SIZE_INDEX);
    const uint32_t *innerPrecise = attrs->GetAttrPointer<uint32_t>(INNER_PRECISE_INDEX);
    OPS_ERR_IF(num_heads == nullptr || scaleValue == nullptr || layout == nullptr ||
                   kvHeadNum == nullptr || blockSize == nullptr || innerPrecise == nullptr,
               OPS_LOG_E("aclnnfallback", "required attr is null"), return GRAPH_FAILED);

    double dScaleValue = *scaleValue;

    // execute opapi
    auto api_ret =
        EXEC_OPAPI_CMD(
            aclnnAdnFusedInferAttention, query, ge_tenserListKey, ge_tenserListValue,
            attenMaskGe, actSeqArrayQ, actSeqArrayKv, dequantScale1Ge, quantScale1Ge, dequantScale2Ge,
            quantScale2Ge, quantOffset2Ge, antiquantScaleGe, antiquantOffsetGe, blocktableGe,
            kvPaddingSizeGe, *num_heads, dScaleValue, layout, *kvHeadNum, *blockSize, *innerPrecise, output);
    OPS_ERR_IF(api_ret != GRAPH_SUCCESS, OPS_LOG_E("aclnnfallback", "api_ret faild:%u", api_ret), return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

IMPL_OP(AdnFusedInferAttention).OpExecuteFunc(IncreHostExecuteFunc).HostInputs({ACTUAL_SEQ_LEN_Q_INDEX, ACTUAL_SEQ_LEN_KV_INDEX});

} // namespace fallback

#ifdef __cplusplus
}
#endif

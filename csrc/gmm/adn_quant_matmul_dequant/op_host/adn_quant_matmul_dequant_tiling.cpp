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
 * \file adn_quant_matmul_dequant_tiling.cc
 * \brief
 */

#include <cmath>
#include <limits>
#include <vector>
#include "log/ops_log.h"
#include "tiling/tiling_api.h"
#include "tiling/tiling_base.h"
#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "adn_quant_matmul_dequant_tiling.h"


namespace optiling {

#define OPS_CHECK_NULL_WITH_CONTEXT(context, ptr)                   \
    do {                                                            \
        if ((ptr) == nullptr) {                                     \
            OPS_LOG_E((context)->GetNodeName(), "%s is nullptr",  \
                      #ptr);                                        \
            return ge::GRAPH_FAILED;                               \
        }                                                           \
    } while (0)

#define OPS_CHECK_NULL_WITH_CONTEXT_RET(context, ptr, ret)          \
    do {                                                            \
        if ((ptr) == nullptr) {                                     \
            OPS_LOG_E((context)->GetNodeName(), "%s is nullptr",  \
                      #ptr);                                        \
            return ret;                                             \
        }                                                           \
    } while (0)

#define OP_TILING_CHECK(cond, log_func, expr) \
    do {                                        \
        if (cond) {                               \
            log_func;                               \
            expr;                                   \
        }                                         \
    } while (0)

#define VECTOR_INNER_ERR_REPORT_TILIING(op_name, err_msg, ...) \
    do {                                                        \
        OPS_LOG_E(op_name, err_msg, ##__VA_ARGS__);            \
    } while (0)


static bool AddWorkspace(gert::TilingContext* context, const size_t workspace)
{
    size_t* workspace_size = context->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, workspace_size, false);
    *workspace_size = workspace;
    return true;
}

bool AdnQuantMatmulDequantTiling::CheckInOutShapes(gert::TilingContext* context)
{
    uint32_t idx = 0;
    auto x = context->GetInputShape(idx++);
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, x, false);
    auto shape = x->GetStorageShape();
    OP_TILING_CHECK(shape.GetDimNum() != NUMBER_2,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant get x shape ndim is not 2, please check."), return false);
    const int64_t originM = shape.GetDim(0);
    const int64_t originK = shape.GetDim(1);
    constexpr uint64_t dimensionLimit =
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - L0_ADDR_ALIGN;
    OP_TILING_CHECK(originM <= 0 || originK <= 0 ||
            static_cast<uint64_t>(originM) > dimensionLimit ||
            static_cast<uint64_t>(originK) > dimensionLimit,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant x dimensions must be positive and fit tiling fields."), return false);
    _Params.originM = static_cast<uint64_t>(originM);
    _Params.originK = static_cast<uint64_t>(originK);
    _Params.fracK = (_Params.originK + K_FRACTAL_INT8 - 1) / K_FRACTAL_INT8;

    OP_TILING_CHECK(!CheckQuantizedWeight(context, idx++),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant check input quantized_weight, please check."), return false);
    OP_TILING_CHECK(!CheckWeightScale(context, idx++),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant check input weight_scale, please check."), return false);

    OP_TILING_CHECK(!CheckGroupList(context, idx),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant check input group_list, please check."), return false);

    auto bias = context->GetOptionalInputShape(idx++);
    OP_TILING_CHECK(bias != nullptr,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant not support bias for now, please check."), return false);
    OP_TILING_CHECK(!CheckXScale(context, idx++),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant check input x_scale, please check."), return false);

    auto x_offset = context->GetOptionalInputShape(idx++);
    OP_TILING_CHECK(x_offset != nullptr,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant not support x_offset for now, please check."),
        return false);

    OP_TILING_CHECK(!CheckSmoothScale(context, idx++),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant check input smooth_scale, please check."), return false);

    OP_TILING_CHECK(!CheckOutPutShapes(context),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant check output shape failed, please check."), return false);
    return true;
}

bool AdnQuantMatmulDequantTiling::CheckQuantizedWeight(gert::TilingContext* context, uint32_t idx)
{
    auto quantized_weight = context->GetInputShape(idx);
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, quantized_weight, false);
    auto shape = quantized_weight->GetStorageShape();
    if (isGrouped) {
        OPS_LOG_E(context->GetNodeName(), "AdnQuantMatmulDequant do not support Grouped.");
    } else {
        OP_TILING_CHECK(shape.GetDimNum() != NUMBER_4,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant get quantized_weight shape ndim is not 4, please check."),
            return false);
        OP_TILING_CHECK(shape.GetDim(0) <= 0 || shape.GetDim(1) <= 0,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant quantized_weight dimensions must be positive."), return false);
        _Params.fracN = static_cast<uint64_t>(shape.GetDim(1));
        OP_TILING_CHECK(static_cast<uint64_t>(shape.GetDim(0)) != _Params.fracK ||
          shape.GetDim(NUMBER_2) != NM_FRACTAL_INT8 || shape.GetDim(NUMBER_3) != K_FRACTAL_INT8,
              VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
              "AdnQuantMatmulDequant get quantized_weight shape not (K//32, N//16, 16, 32), please check."),
              return false);
    }
    return true;
}

bool AdnQuantMatmulDequantTiling::CheckWeightScale(gert::TilingContext* context, uint32_t idx)
{
    auto weight_scale = context->GetInputShape(idx);
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, weight_scale, false);
    auto shape = weight_scale->GetStorageShape();
    if (isGrouped) {
        OPS_LOG_E(context->GetNodeName(), "AdnQuantMatmulDequant do not support Grouped.");
    } else {
        OP_TILING_CHECK(shape.GetDimNum() != 1,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant get weight_scale shape ndim is not 1, please check."),
            return false);
        const int64_t originN = shape.GetDim(0);
        constexpr uint64_t dimensionLimit =
            static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - NM_FRACTAL_INT8;
        OP_TILING_CHECK(originN <= 0 || static_cast<uint64_t>(originN) > dimensionLimit,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant weight_scale length must be positive and fit tiling fields."),
            return false);
        _Params.originN = static_cast<uint64_t>(originN);
    }
    OP_TILING_CHECK((_Params.originN + NM_FRACTAL_INT8 - 1) / NM_FRACTAL_INT8 != _Params.fracN,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant get n-dim of weight_scale and quantized_weight not match, please check."),
            return false);
    return true;
}

bool AdnQuantMatmulDequantTiling::CheckXScale(gert::TilingContext* context, uint32_t idx)
{
    auto x_scale = context->GetOptionalInputShape(idx);
    if (x_scale == nullptr) {
        OP_TILING_CHECK(!_Params.perToken,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant only support pertoken in dynamic quant mode, please check."),
            return false);
        _Params.dynamicQuant = true;
    } else {
        auto shape = x_scale->GetStorageShape();
        if(_Params.perToken) {
            OP_TILING_CHECK(shape.GetDimNum() != 1,
                VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                "AdnQuantMatmulDequant get x_scale shape ndim is not 1, please check."), return false);
            OP_TILING_CHECK(_Params.originM != (uint64_t)shape.GetDim(0),
                VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                "AdnQuantMatmulDequant get m-dim of x_scale and x not match, please check."), return false);
        } else {
            OP_TILING_CHECK(shape.GetDimNum() != 1 && shape.GetDimNum() != 0,
                VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                "AdnQuantMatmulDequant get x_scale shape ndim is not 1 or 0, please check."), return false);
            if(shape.GetDimNum() == 1) {
                OP_TILING_CHECK(1 != (uint64_t)shape.GetDim(0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                    "AdnQuantMatmulDequant get x_scale shape not [1], please check."), return false);
            }
        }
        _Params.dynamicQuant = false;
    }
    return true;
}

bool AdnQuantMatmulDequantTiling::CheckGroupList(gert::TilingContext* context, uint32_t& idx)
{
    if (isGrouped) {
        OPS_LOG_E(context->GetNodeName(), "AdnQuantMatmulDequant do not support Grouped.");
    }
    return true;
}

bool AdnQuantMatmulDequantTiling::CheckSmoothScale(gert::TilingContext* context, uint32_t idx)
{
    auto smooth_scale = context->GetOptionalInputShape(idx);
    if (smooth_scale == nullptr) {
        _Params.smoothScale = false;
    } else {
        auto shape = smooth_scale->GetStorageShape();
        OP_TILING_CHECK(shape.GetDimNum() != 1,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant get smooth_scale shape ndim is not 1, please check."), return false);
        OP_TILING_CHECK(_Params.originK != (uint64_t)shape.GetDim(0),
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant get k-dim of smooth_scale and x not match, please check."), return false);
        _Params.smoothScale = true;
    }
    return true;
}

bool AdnQuantMatmulDequantTiling::CheckOutPutShapes(gert::TilingContext* context)
{
    auto y = context->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, y, false);
    auto shape = y->GetStorageShape();
    OP_TILING_CHECK(shape.GetDimNum() != NUMBER_2,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant get y shape ndim is not 2, please check."), return false);
    OP_TILING_CHECK(_Params.originM != (uint64_t)shape.GetDim(0),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant get m-dim of y and x not match, please check."), return false);
    OP_TILING_CHECK(_Params.originN != (uint64_t)shape.GetDim(1),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant get m-dim of y and y_scale not match, please check."), return false);
    return true;
}

bool AdnQuantMatmulDequantTiling::GetPlatformInfo(gert::TilingContext* context)
{
    auto compileInfoPtr = reinterpret_cast<const AdnQuantMatmulDequantCompileInfo*>(context->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, compileInfoPtr, false);
    _Params.CoreNum = compileInfoPtr->coreNum;
    _Params.UBSize = compileInfoPtr->ubSize;
    _Params.L1Size = compileInfoPtr->l1Size;
    _Params.L0ASize = compileInfoPtr->l0ASize;
    _Params.L0BSize = compileInfoPtr->l0BSize;
    _Params.L0CSize = compileInfoPtr->l0CSize;
    return true;
}

bool AdnQuantMatmulDequantTiling::GetTilingData(gert::TilingContext* context)
{
    _Params.originKAligned512 = (_Params.originK + L0_ADDR_ALIGN - 1) / L0_ADDR_ALIGN * L0_ADDR_ALIGN;
    _Params.originKAligned32 = (_Params.originK + K_FRACTAL_INT8 - 1) / K_FRACTAL_INT8 * K_FRACTAL_INT8;
    // 最低的 0 ~ kTailN 位被设置为 1，其余位保持为 0
    _Params.ubKMask = 0;
    uint32_t kTailN = _Params.originKAligned32 - _Params.originK;
    for (uint32_t i = 0; i < K_FRACTAL_INT8; i++) {
        _Params.ubKMask = _Params.ubKMask << 1;
        if(i < kTailN) {
            _Params.ubKMask = (_Params.ubKMask | 1);
        }
    }
    OP_TILING_CHECK(_Params.originK % FLOAT16_PERBLOCK != 0,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant get k-dim not align to 16, please check."), return false);
    OP_TILING_CHECK(_Params.originN % FLOAT16_PERBLOCK != 0,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant get n-dim not align to 16, please check."), return false);
    OP_TILING_CHECK(_Params.originM == 0,
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant get m-dim should not be 0, please check."), return false);

    if(isGrouped
        && (SWIFT_M_MIN <= _Params.originM && _Params.originM <= SWIFT_M_MAX)
        && (SWIFT_K_MIN <= _Params.originK && _Params.originK <= SWIFT_K_MAX)
        && (SWIFT_N_MIN <= _Params.originN && _Params.originN <= SWIFT_N_MAX)
        && (!_Params.perToken)
        && (_Params.smoothScale)) {
        OPS_LOG_E(context->GetNodeName(), "AdnQuantMatmulDequant do not support Grouped.");
    } else if (isGrouped) {
        OPS_LOG_E(context->GetNodeName(), "AdnQuantMatmulDequant do not support Grouped.");
    } else if (_Params.originM > GEMV_THRESHOLD ||
        _Params.originM > (_Params.L1Size / NUMBER_2) / _Params.originKAligned512) {
        tilingKey = AdnQuantMatmulDequantTilingKey::NORMAL;
        _Params.fracM = (_Params.originM + NM_FRACTAL_INT8 - 1) / NM_FRACTAL_INT8;
        _Params.tailM = (_Params.originM - 1) % NM_FRACTAL_INT8 + 1;

        const uint64_t processReserved = _Params.perToken ?
            static_cast<uint64_t>(NM_FRACTAL_INT8 * BLOCK_SIZE) : 0;
        const uint64_t processDenominator =
            NM_FRACTAL_INT8 * sizeof(int16_t) + NM_FRACTAL_INT8 *
            sizeof(int16_t) + NM_FRACTAL_INT8 * sizeof(float) +
            (_Params.smoothScale ? (sizeof(int16_t) + sizeof(float)) : 0);
        OP_TILING_CHECK(_Params.UBSize <= processReserved,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant UB is too small for normal tiling."), return false);
        _Params.processXKBaseNMax = (_Params.UBSize - processReserved)
            / processDenominator
            / NUMBER_256 * NUMBER_256;
        OP_TILING_CHECK(_Params.processXKBaseNMax == 0,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant normal tiling factor resolved to zero."), return false);
        _Params.processXKloopPerfracM = (
            _Params.originKAligned32 + _Params.processXKBaseNMax - 1) / _Params.processXKBaseNMax;
        _Params.processXKloop = (
            _Params.fracM * _Params.processXKloopPerfracM + _Params.CoreNum - 1 ) / _Params.CoreNum;
        _Params.processXKloopPerfracM = _Params.processXKloop * _Params.CoreNum / _Params.fracM;
        _Params.processXKBaseN = (
            _Params.fracK + _Params.processXKloopPerfracM - 1) / _Params.processXKloopPerfracM * K_FRACTAL_INT8;
        _Params.processXKTailN = _Params.fracK % _Params.processXKloopPerfracM;
        _Params.processXKTailN = _Params.processXKTailN == 0 ? _Params.processXKloopPerfracM : _Params.processXKTailN;

        uint32_t chosen = 0;
        uint32_t mte2Min = (_Params.fracN << NUMBER_3) + (_Params.fracM << 0);
        for (int i = 1; i < NUMBER_4; i++) {
            uint32_t mte2Now = (_Params.fracN << (NUMBER_3 - i)) + (_Params.fracM << i);
            if (mte2Now < mte2Min) {
                chosen = static_cast<uint32_t>(i);
                mte2Min = mte2Now;
            }
        }
        _Params.MCoreNum = 1 << (NUMBER_3 - chosen);
        _Params.NCoreNum = 1 << chosen;
        _Params.singleCoreM = (_Params.fracM + _Params.MCoreNum - 1) / _Params.MCoreNum;
        _Params.singleCoreN = (_Params.fracN + _Params.NCoreNum - 1) / _Params.NCoreNum;
        _Params.singleCoreMTail = (_Params.fracM - 1) % _Params.MCoreNum + 1;
        _Params.singleCoreNTail = (_Params.fracN - 1) % _Params.NCoreNum + 1;
        uint32_t l0CMNFractal = NUMBER_256;
        uint32_t oriBaseMN = static_cast<uint32_t>(floor(std::sqrt(static_cast<float>(l0CMNFractal))));
        uint32_t extraN = _Params.perToken ? 1 : 0;
        uint32_t singleCoreMNFractal = (_Params.singleCoreM + 1) * (_Params.singleCoreN + extraN);
        _Params.baseMNum = 1;
        _Params.baseNNum = 1;
        if (singleCoreMNFractal > l0CMNFractal) {
            _Params.baseMNum = (_Params.singleCoreM + (oriBaseMN - 1)  - 1) / (oriBaseMN - 1);
            _Params.baseNNum = (_Params.singleCoreN + (oriBaseMN - extraN) - 1) / (oriBaseMN - extraN);
            uint32_t BaseMFractalN_ = 0;
            uint32_t BaseNFractalN_ = 0;
            if (_Params.singleCoreM > _Params.singleCoreN) {
                BaseMFractalN_ = (_Params.singleCoreM + _Params.baseMNum - 1) / _Params.baseMNum + 1;
                while (_Params.baseNNum > 1 && BaseMFractalN_ *
                    ((_Params.singleCoreN + _Params.baseNNum - NUMBER_2) /
                    (_Params.baseNNum - 1) + extraN) <= l0CMNFractal) {
                    _Params.baseNNum -= 1;
                }
                BaseNFractalN_ = (_Params.singleCoreN + _Params.baseNNum - 1) / _Params.baseNNum + extraN;
                while (_Params.baseMNum > 1 && BaseNFractalN_ *
                    ((_Params.singleCoreM + _Params.baseMNum - NUMBER_2) /
                    (_Params.baseMNum - 1) + 1) <= l0CMNFractal) {
                    _Params.baseMNum -= 1;
                }
            } else {
                BaseNFractalN_ = (
                  _Params.singleCoreN + _Params.baseNNum - 1) / _Params.baseNNum + extraN;
                while (_Params.baseMNum > 1 && BaseNFractalN_ *
                    ((_Params.singleCoreM + _Params.baseMNum - NUMBER_2) /
                    (_Params.baseMNum - 1) + 1) <= l0CMNFractal) {
                    _Params.baseMNum -= 1;
                }
                BaseMFractalN_ = (_Params.singleCoreM + _Params.baseMNum - 1) / _Params.baseMNum + 1;
                while (_Params.baseNNum > 1 && BaseMFractalN_ *
                    ((_Params.singleCoreN + _Params.baseNNum - NUMBER_2) /
                    (_Params.baseNNum - 1) + extraN) <= l0CMNFractal) {
                    _Params.baseNNum -= 1;
                }
            }
        }

        uint32_t BaseMNumL0AB = (_Params.singleCoreM + NUMBER_128 / NUMBER_2 - 1) / (NUMBER_128 / NUMBER_2);
        uint32_t BaseNNumL0AB = (_Params.singleCoreN + NUMBER_128 / NUMBER_2 - 1) / (NUMBER_128 / NUMBER_2);
        if (_Params.baseMNum < BaseMNumL0AB) {
            _Params.baseMNum = BaseMNumL0AB;
        }
        if (_Params.baseNNum < BaseNNumL0AB) {
            _Params.baseNNum = BaseNNumL0AB;
        }

        uint32_t baseM = (_Params.singleCoreM + _Params.baseMNum - 1) / _Params.baseMNum;
        uint32_t baseN = (_Params.singleCoreN + _Params.baseNNum - 1) / _Params.baseNNum;
        uint32_t l0AMKFractal = static_cast<uint32_t>(NUMBER_128 / NUMBER_2 / baseM);
        uint32_t l0BNKFractal = NUMBER_128 / NUMBER_2 / baseN;
        uint32_t MKPieces = (_Params.fracK + l0AMKFractal - 1) / l0AMKFractal;
        uint32_t NKPieces = (_Params.fracK + l0BNKFractal - 1) / l0BNKFractal;
        _Params.baseKNum = MKPieces > NKPieces ? MKPieces : NKPieces;
    } else {
        tilingKey = AdnQuantMatmulDequantTilingKey::GEMV;
        _Params.singleCoreFracN = (_Params.fracN + _Params.CoreNum - 1) / _Params.CoreNum;
        _Params.singleCoreFracNTail = (_Params.fracN - 1) % _Params.CoreNum + 1;
        _Params.baseFracK = NUMBER_16;
        _Params.baseFracN = NUMBER_4;
        _Params.baseFracNL0C = _Params.UBSize / sizeof(int32_t) / L0C_FRACTAL / L0C_FRACTAL / _Params.originM;
        const uint64_t gemvReserved = _Params.perToken ? _Params.originM * BLOCK_SIZE : 0;
        const uint64_t gemvDenominator = _Params.originM * NUMBER_3 + NUMBER_4 +
            (_Params.smoothScale ? (NUMBER_2 + NUMBER_4) : 0);
        OP_TILING_CHECK(_Params.baseFracNL0C == 0 || _Params.UBSize <= gemvReserved,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant UB is too small for GEMV tiling."), return false);
        _Params.ubBaseK = (_Params.UBSize - gemvReserved)
                          / gemvDenominator
                          / NUMBER_256 * NUMBER_256;
        OP_TILING_CHECK(_Params.ubBaseK == 0,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant GEMV tiling factor resolved to zero."), return false);
        _Params.ubIterK = (_Params.originK + _Params.ubBaseK - 1) / _Params.ubBaseK;
        _Params.ubBaseKTail = (_Params.originK - 1) % _Params.ubBaseK + 1;
    }

    if (_Params.dynamicQuant) {
        const uint64_t dynamicReserved = BLOCK_SIZE * NUMBER_4;
        OP_TILING_CHECK(_Params.UBSize / NUMBER_2 <= dynamicReserved,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant UB is too small for dynamic quantization."), return false);
        _Params.dynamicBaseK = (_Params.UBSize / NUMBER_2 - BLOCK_SIZE * NUMBER_2 - BLOCK_SIZE * NUMBER_2) /
          (1 + (_Params.smoothScale ? 1 : 0)) / NUMBER_2 / NUMBER_256 * NUMBER_256;
        _Params.dynamicBaseK = _Params.dynamicBaseK > REDUCE_THRESHOLD ? REDUCE_THRESHOLD : _Params.dynamicBaseK;
        OP_TILING_CHECK(_Params.dynamicBaseK == 0,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant dynamic tiling factor resolved to zero."), return false);
        _Params.dynamicIterK = (_Params.originK + _Params.dynamicBaseK - 1) / _Params.dynamicBaseK;
        _Params.dynamicBaseKTail = (_Params.originK - 1) % _Params.dynamicBaseK + 1;
    }

    return true;
}

bool AdnQuantMatmulDequantTiling::SetTilingData(gert::TilingContext* context)
{
    tilingData.set_CoreNum(_Params.CoreNum);
    tilingData.set_perToken(_Params.perToken);
    tilingData.set_dynamicQuant(_Params.dynamicQuant);
    tilingData.set_smoothScale(_Params.smoothScale);
    tilingData.set_originE(_Params.originE);
    tilingData.set_originM(_Params.originM);
    tilingData.set_originN(_Params.originN);
    tilingData.set_originK(_Params.originK);
    tilingData.set_originKAligned32(_Params.originKAligned32);
    tilingData.set_originKAligned512(_Params.originKAligned512);
    tilingData.set_fracN(_Params.fracN);
    tilingData.set_fracK(_Params.fracK);
  //dynamic
    tilingData.set_dynamicBaseK(_Params.dynamicBaseK);
    tilingData.set_dynamicIterK(_Params.dynamicIterK);
    tilingData.set_dynamicBaseKTail(_Params.dynamicBaseKTail);
  //gemv
    tilingData.set_singleCoreFracN(_Params.singleCoreFracN);
    tilingData.set_singleCoreFracNTail(_Params.singleCoreFracNTail);
    tilingData.set_baseFracN(_Params.baseFracN);
    tilingData.set_baseFracK(_Params.baseFracK);
    tilingData.set_baseFracNL0C(_Params.baseFracNL0C);
    tilingData.set_ubBaseK(_Params.ubBaseK);
    tilingData.set_ubIterK(_Params.ubIterK);
    tilingData.set_ubBaseKTail(_Params.ubBaseKTail);
  //normal
    tilingData.set_fracM(_Params.fracM);
    tilingData.set_tailM(_Params.tailM);
    tilingData.set_processXKBaseNMax(_Params.processXKBaseNMax);
    tilingData.set_processXKBaseN(_Params.processXKBaseN);
    tilingData.set_processXKloop(_Params.processXKloop);
    tilingData.set_processXKloopPerfracM(_Params.processXKloopPerfracM);
    tilingData.set_processXKTailN(_Params.processXKTailN);
    tilingData.set_MMmod(_Params.MMmod);
    tilingData.set_MCoreNum(_Params.MCoreNum);
    tilingData.set_NCoreNum(_Params.NCoreNum);
    tilingData.set_singleCoreM(_Params.singleCoreM);
    tilingData.set_singleCoreN(_Params.singleCoreN);
    tilingData.set_singleCoreMTail(_Params.singleCoreMTail);
    tilingData.set_singleCoreNTail(_Params.singleCoreNTail);
    tilingData.set_baseMNum(_Params.baseMNum);
    tilingData.set_baseNNum(_Params.baseNNum);
    tilingData.set_baseKNum(_Params.baseKNum);
  //swift
    tilingData.set_swiftGEMVThreshold(_Params.swiftGEMVThreshold);
    tilingData.set_baseNNum_2(_Params.baseNNum_2);
    tilingData.set_baseKNum_2(_Params.baseKNum_2);
    tilingData.set_baseK(_Params.baseK);
    tilingData.set_baseKTail(_Params.baseKTail);
    tilingData.set_baseK_2(_Params.baseK_2);
    tilingData.set_baseKTail_2(_Params.baseKTail_2);
    tilingData.set_ubKMask(_Params.ubKMask);
    auto rawTilingData = context->GetRawTilingData();
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, rawTilingData, false);
    OP_TILING_CHECK(rawTilingData->GetCapacity() < tilingData.GetDataSize(),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant raw tiling buffer is too small."), return false);
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());
    return true;
}

bool AdnQuantMatmulDequantTiling::SetLaunchInfo(gert::TilingContext* context)
{
    context->SetBlockDim(_Params.CoreNum);

    context->SetTilingKey(static_cast<uint64_t>(tilingKey));

    uint64_t workspaceSize = static_cast<uint64_t>(SYS_WORKSPACE_310P)
        + _Params.CoreNum * BLOCK_SIZE
        + ((_Params.dynamicQuant && _Params.perToken) ? _Params.originM * BLOCK_SIZE : 0);
    if (tilingKey != AdnQuantMatmulDequantTilingKey::GEMV) {
        const uint64_t alignedM = (_Params.originM + NM_FRACTAL_INT8 - 1) /
            NM_FRACTAL_INT8 * NM_FRACTAL_INT8;
        OP_TILING_CHECK(alignedM >
                (std::numeric_limits<size_t>::max() - workspaceSize) / _Params.originKAligned32,
            VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
            "AdnQuantMatmulDequant workspace size overflows size_t."), return false);
        workspaceSize += alignedM * _Params.originKAligned32;
    }
    return AddWorkspace(context, static_cast<size_t>(workspaceSize));
}

bool AdnQuantMatmulDequantTiling::GetCheckAttr(gert::TilingContext* context)
{
    auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, attrs, false);
    //  optional
    const char* x_quant_mode_attr = attrs->GetStr(0);
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, x_quant_mode_attr, false);
    const std::string x_quant_mode(x_quant_mode_attr);
    const bool *transpose_weight = attrs->GetAttrPointer<bool>(1);
    OPS_CHECK_NULL_WITH_CONTEXT_RET(context, transpose_weight, false);

    OP_TILING_CHECK(x_quant_mode != "pertoken" && x_quant_mode != "pertensor",
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant attr x_quant_mode only support \"pertoken\" or \"pertensor\", please check."),
        return false);
    OP_TILING_CHECK(!(*transpose_weight),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant attr transpose_weight only support true, please check."), return false);

    _Params.perToken = x_quant_mode == "pertoken" ? true : false;
    return true;
}

ge::graphStatus AdnQuantMatmulDequantTiling::runTiling(gert::TilingContext* context, bool is_grouped)
{
    isGrouped = is_grouped;
    // 310P AscendC platformINFO
    OP_TILING_CHECK(!GetPlatformInfo(context),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "get platforminfo fail."),
        return ge::GRAPH_FAILED);
    // attr
    OP_TILING_CHECK(!GetCheckAttr(context),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "check attr fail."),
        return ge::GRAPH_FAILED);
    // shape
    OP_TILING_CHECK(!CheckInOutShapes(context),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "check shape fail."),
        return ge::GRAPH_FAILED);
    // calculate tilingdata
    OP_TILING_CHECK(!GetTilingData(context),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "get tiling data fail."),
        return ge::GRAPH_FAILED);

    // tilingdata
    OP_TILING_CHECK(!SetTilingData(context),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "set tiling data fail."),
        return ge::GRAPH_FAILED);

    // launchinfo: tilingkey, workspace, blockdim
    OP_TILING_CHECK(!SetLaunchInfo(context),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "set launchinfo fail."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ASCENDC_EXTERN_C ge::graphStatus TilingForAdnQuantMatmulDequant(gert::TilingContext* context)
{
    AdnQuantMatmulDequantTiling tiling_handle;
    return tiling_handle.runTiling(context, false);
}

ge::graphStatus TilingForQuantGroupedMatmulDequant(gert::TilingContext* context)
{
    AdnQuantMatmulDequantTiling tiling_handle;
    return tiling_handle.runTiling(context, true);
}

ge::graphStatus TilingPrepareForAdnQuantMatmulDequant(gert::TilingParseContext* context)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto compileInfoPtr = context->GetCompiledInfo<AdnQuantMatmulDequantCompileInfo>();
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

#ifdef ASCENDC_OP_TEST
#else
    // UT编译阶段报错
    std::string val;
    platformInfoPtr->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_fix_pipe_l0c2out", val);
    OP_TILING_CHECK(!val.empty(), VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "AdnQuantMatmulDequant support only ASCEND310P for now"), return false);
#endif

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    platformInfoPtr->GetPlatformRes("version", "SoC_version", compileInfoPtr->socVersionStr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNum();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);

    OP_TILING_CHECK((compileInfoPtr->coreNum == 0 || compileInfoPtr->ubSize == 0 || \
        compileInfoPtr->l1Size == 0 || compileInfoPtr->l0CSize == 0 || compileInfoPtr->l0ASize == 0 || \
        compileInfoPtr->l0BSize == 0),
        VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
        "platform info is invalid, coreNum=%u, ubSize=%lu, l1Size=%lu, l0CSize=%lu, l0ASize=%lu, l0BSize=%lu",
        compileInfoPtr->coreNum, compileInfoPtr->ubSize, compileInfoPtr->l1Size,
        compileInfoPtr->l0CSize, compileInfoPtr->l0ASize, compileInfoPtr->l0BSize),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AdnQuantMatmulDequant).Tiling(
    TilingForAdnQuantMatmulDequant).TilingParse<AdnQuantMatmulDequantCompileInfo>(
    TilingPrepareForAdnQuantMatmulDequant);
}  // namespace optiling

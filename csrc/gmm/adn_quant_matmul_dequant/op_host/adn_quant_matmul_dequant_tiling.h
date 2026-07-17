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
 * \file quant_matmul_dequant_tiling.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_QUANT_MATMUL_DEQUANT_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_QUANT_MATMUL_DEQUANT_H
#include <cstdint>
#include <string>
#include <vector>
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"

namespace optiling {

constexpr int32_t FLOAT16_PERBLOCK = 16;
constexpr int32_t BLOCK_SIZE = 32;
constexpr int32_t NUM_OF_AICORE = 8;
constexpr int32_t NUMBER_2 = 2;
constexpr int32_t NUMBER_3 = 3;
constexpr int32_t NUMBER_4 = 4;
constexpr int32_t NUMBER_5 = 5;
constexpr int32_t NUMBER_16 = 16;
constexpr int32_t NUMBER_256 = 256;
constexpr int32_t NUMBER_128 = 128;

constexpr int32_t K_FRACTAL_INT8 = 32;
constexpr int32_t NM_FRACTAL_INT8 = 16;
constexpr int32_t L0C_FRACTAL = 16;
constexpr int32_t L0_ADDR_ALIGN = 512;

constexpr int32_t GEMV_THRESHOLD = 8;
constexpr int32_t REDUCE_THRESHOLD = 32 * 1024;

constexpr int32_t SYS_WORKSPACE_310P = 2 * 1024 * 1024;

constexpr int32_t SWIFT_M_MIN = 20;
constexpr int32_t SWIFT_M_MAX = 192;
constexpr int32_t SWIFT_K_MIN = 512;
constexpr int32_t SWIFT_K_MAX = 5120;
constexpr int32_t SWIFT_N_MIN = 1025;
constexpr int32_t SWIFT_N_MAX = 5120;
constexpr float GMM_GEMV_THRESHOLD_C1 = -7.916f;
constexpr float GMM_GEMV_THRESHOLD_C2 = 22.07f;
constexpr int32_t GMM_GMEV_THRESHOLD_MIN = 7;
constexpr int32_t GMM_GMEV_THRESHOLD_MAX = 20;

enum class AdnQuantMatmulDequantTilingKey : uint64_t {
    GEMV = 10000001,
    NORMAL = 10000002,
    GROUPED = 10000003,
    SWIFT = 10000004,
    UNDFINED = 10000099
};

struct AdnQuantMatmulDequantCompileInfo {
    uint32_t coreNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l2Size;
    uint64_t l0CSize;
    uint64_t l0ASize;
    uint64_t l0BSize;
    platform_ascendc::SocVersion socVersion;
    std::string socVersionStr = "";
};
struct AdnQuantMatmulDequantParam {
    //platform
    uint64_t CoreNum;
    uint64_t UBSize;
    uint64_t L1Size;
    uint64_t L0ASize;
    uint64_t L0BSize;
    uint64_t L0CSize;
    //
    bool perToken;
    bool dynamicQuant;
    bool smoothScale;
    uint64_t originE;
    uint64_t originM;
    uint64_t originN;
    uint64_t originK;
    uint64_t originKAligned32;
    uint64_t originKAligned512;
    uint64_t fracK;
    uint64_t fracN;
    // dynamic
    uint64_t dynamicBaseK;
    uint64_t dynamicIterK;
    uint64_t dynamicBaseKTail;
    // gemv
    uint64_t singleCoreFracN;
    uint64_t singleCoreFracNTail;
    uint64_t baseFracN;
    uint64_t baseFracK;
    uint64_t baseFracNL0C;
    uint64_t ubBaseK;
    uint64_t ubIterK;
    uint64_t ubBaseKTail;
    // normal
    uint64_t fracM;
    uint64_t tailM;
    uint64_t processXKBaseNMax;
    uint64_t processXKBaseN;
    uint64_t processXKloop;
    uint64_t processXKloopPerfracM;
    uint64_t processXKTailN;
    bool MMmod;
    uint64_t MCoreNum;
    uint64_t NCoreNum;
    uint64_t singleCoreM;
    uint64_t singleCoreN;
    uint64_t singleCoreMTail;
    uint64_t singleCoreNTail;
    uint64_t baseMNum;
    uint64_t baseNNum;
    uint64_t baseKNum;
    // swift
    uint64_t swiftGEMVThreshold;
    uint64_t baseNNum_2;
    uint64_t baseKNum_2;
    uint64_t baseN;
    uint64_t baseN_2;
    uint64_t baseK;
    uint64_t baseK_2;
    uint64_t baseKTail;
    uint64_t baseKTail_2;

    uint64_t ubKMask;
};
BEGIN_TILING_DATA_DEF(AdnQuantMatmulDequantTilingData)

TILING_DATA_FIELD_DEF(uint32_t, CoreNum);
TILING_DATA_FIELD_DEF(uint32_t, perToken);
TILING_DATA_FIELD_DEF(uint32_t, dynamicQuant);
TILING_DATA_FIELD_DEF(uint32_t, smoothScale);
//
TILING_DATA_FIELD_DEF(uint32_t, originE);
TILING_DATA_FIELD_DEF(uint32_t, originM);
TILING_DATA_FIELD_DEF(uint32_t, originN);
TILING_DATA_FIELD_DEF(uint32_t, originK);
TILING_DATA_FIELD_DEF(uint32_t, originKAligned32);
TILING_DATA_FIELD_DEF(uint32_t, originKAligned512);
TILING_DATA_FIELD_DEF(uint32_t, fracN);
TILING_DATA_FIELD_DEF(uint32_t, fracK);
// dynamic
TILING_DATA_FIELD_DEF(uint32_t, dynamicBaseK);
TILING_DATA_FIELD_DEF(uint32_t, dynamicIterK);
TILING_DATA_FIELD_DEF(uint32_t, dynamicBaseKTail);
// gemv
TILING_DATA_FIELD_DEF(uint32_t, singleCoreFracN);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreFracNTail);
TILING_DATA_FIELD_DEF(uint32_t, baseFracN);
TILING_DATA_FIELD_DEF(uint32_t, baseFracK);
TILING_DATA_FIELD_DEF(uint32_t, baseFracNL0C);
TILING_DATA_FIELD_DEF(uint32_t, ubBaseK);
TILING_DATA_FIELD_DEF(uint32_t, ubIterK);
TILING_DATA_FIELD_DEF(uint32_t, ubBaseKTail);
// normal
TILING_DATA_FIELD_DEF(uint32_t, fracM);
TILING_DATA_FIELD_DEF(uint32_t, tailM);
TILING_DATA_FIELD_DEF(uint32_t, processXKBaseNMax);
TILING_DATA_FIELD_DEF(uint32_t, processXKBaseN);
TILING_DATA_FIELD_DEF(uint32_t, processXKloop);
TILING_DATA_FIELD_DEF(uint32_t, processXKloopPerfracM);
TILING_DATA_FIELD_DEF(uint32_t, processXKTailN);
TILING_DATA_FIELD_DEF(uint32_t, MMmod);
TILING_DATA_FIELD_DEF(uint32_t, MCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, NCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreM);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreN);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreMTail);
TILING_DATA_FIELD_DEF(uint32_t, singleCoreNTail);
TILING_DATA_FIELD_DEF(uint32_t, baseMNum);
TILING_DATA_FIELD_DEF(uint32_t, baseNNum);
TILING_DATA_FIELD_DEF(uint32_t, baseKNum);
//swift
TILING_DATA_FIELD_DEF(uint32_t, swiftGEMVThreshold);
TILING_DATA_FIELD_DEF(uint32_t, baseNNum_2);
TILING_DATA_FIELD_DEF(uint32_t, baseKNum_2);
TILING_DATA_FIELD_DEF(uint32_t, baseK);
TILING_DATA_FIELD_DEF(uint32_t, baseKTail);
TILING_DATA_FIELD_DEF(uint32_t, baseK_2);
TILING_DATA_FIELD_DEF(uint32_t, baseKTail_2);

TILING_DATA_FIELD_DEF(uint64_t, ubKMask);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdnQuantMatmulDequant, AdnQuantMatmulDequantTilingData)

class AdnQuantMatmulDequantTiling {
public:
  ge::graphStatus runTiling(gert::TilingContext* context, bool is_grouped = false);
private:
  bool GetPlatformInfo(gert::TilingContext* context);

  bool GetCheckAttr(gert::TilingContext* context);

  bool CheckInOutShapes(gert::TilingContext* context);

  bool CheckQuantizedWeight(gert::TilingContext* context, uint32_t idx);

  bool CheckWeightScale(gert::TilingContext* context, uint32_t idx);

  bool CheckXScale(gert::TilingContext* context, uint32_t idx);

  bool CheckSmoothScale(gert::TilingContext* context, uint32_t idx);

  bool CheckGroupList(gert::TilingContext* context, uint32_t& idx);

  bool CheckOutPutShapes(gert::TilingContext* context);

  bool GetTilingData(gert::TilingContext* context);

  bool SetTilingData(gert::TilingContext* context);

  bool SetLaunchInfo(gert::TilingContext* context);

  bool isGrouped{false};
  AdnQuantMatmulDequantTilingKey tilingKey{AdnQuantMatmulDequantTilingKey::UNDFINED};
  AdnQuantMatmulDequantTilingData tilingData{};
  AdnQuantMatmulDequantParam _Params{};
};


}  // namespace optiling
#endif  // OPS_BUILT_IN_OP_TILING_RUNTIME_QUANT_MATMUL_DEQUANT_H

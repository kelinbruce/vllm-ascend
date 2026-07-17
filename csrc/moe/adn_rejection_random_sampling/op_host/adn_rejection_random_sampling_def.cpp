/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_rejection_random_sampling_def.cpp
 * \brief
 */
#include "register/op_def_registry.h"

namespace ops {
class AdnRejectionRandomSampling : public OpDef {
public:
    explicit AdnRejectionRandomSampling(const char* name) : OpDef(name)
    {
        // Input 0: cu_num_draft_tokens [batch_size]
        this->Input("cu_num_draft_tokens")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 1: draft_token_ids [num_tokens]
        this->Input("draft_token_ids")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 2: draft_probs [num_tokens, vocab_size] (Optional)
        this->Input("draft_probs")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 3: target_probs [num_tokens, vocab_size]
        this->Input("target_probs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 4: bonus_token_ids [batch_size]
        this->Input("bonus_token_ids")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 5: recovered_token_ids [num_tokens]
        this->Input("recovered_token_ids")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 6: uniform_probs [num_tokens]
        this->Input("uniform_probs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 7: is_greedy [batch_size]
        this->Input("is_greedy")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BOOL}) // Accept int32 or bool
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Attributes
        this->Attr("aligned_len").AttrType(REQUIRED).Int();
        this->Attr("vocab_size").AttrType(REQUIRED).Int();

        // Output: [batch_size, aligned_len]
        this->Output("output_token_ids")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Config for 910B
        OpAICoreConfig config_910b;
        config_910b.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true);
        this->AICore().AddConfig("ascend910b", config_910b);

        // Config for 310P (Optional, usually same logic)
        OpAICoreConfig config_310p;
        config_310p.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        this->AICore().AddConfig("ascend310p", config_310p);
    }
};

OP_ADD(AdnRejectionRandomSampling);
} // namespace ops
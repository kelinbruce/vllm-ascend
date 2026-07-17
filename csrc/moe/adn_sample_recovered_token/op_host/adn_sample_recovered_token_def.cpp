/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */

/*!
 * \file adn_sample_recovered_token_def.cpp
 * \brief Definition for AdnSampleRecoveredToken op
 */
#include "register/op_def_registry.h"

namespace ops {
class AdnSampleRecoveredToken : public OpDef {
public:
    explicit AdnSampleRecoveredToken(const char* name) : OpDef(name)
    {
        // Input 0: cu_num_draft_tokens [batch_size]
        // Offset list for token indices per request
        this->Input("cu_num_draft_tokens")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 1: draft_token_ids [num_tokens]
        // The token IDs predicted by the draft model
        this->Input("draft_token_ids")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 2: draft_probs [num_tokens, vocab_size] (Optional)
        // Probability distribution from draft model
        this->Input("draft_probs")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 3: target_probs [num_tokens, vocab_size]
        // Probability distribution from target model
        this->Input("target_probs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Input 4: q [batch_size, vocab_size]
        // Random noise buffer for Gumbel sampling
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        // Attributes
        this->Attr("vocab_size").AttrType(REQUIRED).Int();

        this->Attr("max_spec_len").AttrType(REQUIRED).Int();

        // Output: output_token_ids [num_tokens]
        // The recovered token IDs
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

        // Config for 310P
        OpAICoreConfig config_310p;
        config_310p.DynamicCompileStaticFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        this->AICore().AddConfig("ascend310p", config_310p);
    }
};

OP_ADD(AdnSampleRecoveredToken);
} // namespace ops
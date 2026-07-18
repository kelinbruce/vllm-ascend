# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static regression checks for NetOps native build integration."""

import re
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]

_ADAPTER_PATHS = (
    "csrc/attention/adn_fused_infer_attention/adn_fused_infer_attention_torch_adpt.h",
    "csrc/attention/adn_reshape_and_cache_nz/adn_reshape_and_cache_nz_torch_adpt.h",
    "csrc/attention/adn_rms_norm/adn_rms_norm_torch_adpt.h",
    "csrc/gmm/adn_quant_matmul_dequant/adn_quant_matmul_dequant_torch_adpt.h",
    "csrc/moe/adn_expand/adn_expand_torch_adpt.h",
    "csrc/moe/adn_rejection_greedy_sampling/adn_rejection_greedy_sampling_torch_adpt.h",
    "csrc/moe/adn_rejection_random_sampling/adn_rejection_random_sampling_torch_adpt.h",
    "csrc/moe/adn_sample_recovered_token/adn_sample_recovered_token_torch_adpt.h",
)


def _read(relative_path: str) -> str:
    return (_REPOSITORY_ROOT / relative_path).read_text(encoding="utf-8")


def _exec_npu_cmd_invocations(source: str) -> list[str]:
    """Return balanced EXEC_NPU_CMD invocations from a C++ source file."""
    invocations: list[str] = []
    marker = "EXEC_NPU_CMD("
    offset = 0
    while (start := source.find(marker, offset)) != -1:
        depth = 0
        for end in range(start + len("EXEC_NPU_CMD"), len(source)):
            if source[end] == "(":
                depth += 1
            elif source[end] == ")":
                depth -= 1
                if depth == 0:
                    invocations.append(source[start : end + 1])
                    offset = end + 1
                    break
        else:
            raise AssertionError("unterminated EXEC_NPU_CMD invocation")
    return invocations


def test_extension_target_has_repository_csrc_private_include():
    cmake = _read("CMakeLists.txt")
    target_include = re.search(
        r"target_include_directories\(\s*vllm_ascend_C\s+PRIVATE\s+"
        r"\$\{CMAKE_CURRENT_SOURCE_DIR\}/csrc\s*\)",
        cmake,
    )
    assert target_include is not None


def test_macro_users_include_their_direct_provider():
    rms_tiling = _read("csrc/attention/adn_rms_norm/op_host/adn_rms_norm_tiling.cpp")
    rms_header = _read("csrc/attention/adn_rms_norm/op_host/adn_rms_norm_tiling.h")
    quant_tiling = _read("csrc/gmm/adn_quant_matmul_dequant/op_host/adn_quant_matmul_dequant_tiling.cpp")
    greedy_infershape = _read(
        "csrc/moe/adn_rejection_greedy_sampling/op_host/adn_rejection_greedy_sampling_infershape.cpp"
    )

    assert '#include "error/ops_error.h"' in rms_tiling
    assert '#include "tiling_base/error_log.h"' in rms_tiling
    assert '#include "error/ops_error.h"' not in rms_header
    assert '#include "log/ops_log.h"' in quant_tiling
    assert '#include "error/ops_error.h"' in greedy_infershape


def test_exec_npu_cmd_arguments_are_named_lvalues():
    invocations = []
    for adapter_path in _ADAPTER_PATHS:
        invocations.extend(_exec_npu_cmd_invocations(_read(adapter_path)))

    assert invocations, "no migrated EXEC_NPU_CMD invocation was found"
    for invocation in invocations:
        assert re.search(r"(?:^|[,\s])(true|false)(?:[,\s)]|$)", invocation) is None
        assert re.search(r"std::(?:string|vector)\s*\(", invocation) is None

    quant_adapter = _read("csrc/gmm/adn_quant_matmul_dequant/adn_quant_matmul_dequant_torch_adpt.h")
    assert "bool transpose_weight = true;" in quant_adapter
    assert all("transpose_weight" in invocation for invocation in _exec_npu_cmd_invocations(quant_adapter))


def test_integer_attributes_are_checked_before_narrowing():
    random_infershape = _read(
        "csrc/moe/adn_rejection_random_sampling/op_host/adn_rejection_random_sampling_infershape.cpp"
    )
    random_tiling = _read("csrc/moe/adn_rejection_random_sampling/op_host/adn_rejection_random_sampling_tiling.cpp")
    recovered_tiling = _read("csrc/moe/adn_sample_recovered_token/op_host/adn_sample_recovered_token_tiling.cpp")

    assert "context->GetAttrs()->" not in random_infershape
    assert "GetAttrPointer<int64_t>" in random_infershape
    for source in (random_tiling, recovered_tiling):
        assert "GetAttrPointer<int32_t>" not in source
        assert source.count("GetAttrPointer<int64_t>") == 2
        assert "std::numeric_limits<int32_t>::max()" in source
        assert "static_cast<int32_t>" in source

    assert "static_cast<uint64_t>(batchSize_)" in recovered_tiling
    assert "std::numeric_limits<uint32_t>::max()" in recovered_tiling

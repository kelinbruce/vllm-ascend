# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static SoC-boundary checks for migrated NetOps packaging entries."""

import re
from pathlib import Path

_MIGRATED_OPERATORS = {
    "adn_expand",
    "adn_rejection_greedy_sampling",
    "adn_rejection_random_sampling",
    "adn_sample_recovered_token",
    "adn_fused_infer_attention",
    "adn_reshape_and_cache_nz",
    "adn_quant_matmul_dequant",
    "adn_rms_norm",
}

_DECLARED_BY_SOC = {
    "ascend310": _MIGRATED_OPERATORS,
    "ascend910b": {
        "adn_expand",
        "adn_rejection_greedy_sampling",
        "adn_rejection_random_sampling",
        "adn_sample_recovered_token",
        "adn_rms_norm",
    },
    "ascend910_93": {"adn_rms_norm"},
    "ascend950": set(),
}

_BRANCH_PATTERN = re.compile(
    r'(?:if|elif) \[\[ "\$SOC_VERSION" =~ \^(?P<soc>ascend[0-9a-z_]+) \]\]; then'
    r"(?P<body>.*?)(?=\nelif \[\[|\nelse\b)",
    re.DOTALL,
)
_ARRAY_PATTERN = re.compile(r"CUSTOM_OPS_ARRAY=\((?P<body>.*?)\)", re.DOTALL)
_QUOTED_VALUE_PATTERN = re.compile(r'"([A-Za-z0-9_]+)"')


def _configured_ops_by_soc(build_script: str) -> dict[str, set[str]]:
    configured: dict[str, set[str]] = {}
    for branch_match in _BRANCH_PATTERN.finditer(build_script):
        array_match = _ARRAY_PATTERN.search(branch_match.group("body"))
        if array_match is not None:
            configured[branch_match.group("soc")] = set(_QUOTED_VALUE_PATTERN.findall(array_match.group("body")))
    return configured


def test_migrated_operators_are_absent_from_unsupported_soc_lists():
    repository_root = Path(__file__).resolve().parents[3]
    build_script = (repository_root / "csrc" / "build_aclnn.sh").read_text(encoding="utf-8")
    configured = _configured_ops_by_soc(build_script)

    assert set(_DECLARED_BY_SOC) <= set(configured), "a known SoC packaging branch was not parsed"
    for soc, declared_operators in _DECLARED_BY_SOC.items():
        selected_migrated_operators = configured[soc] & _MIGRATED_OPERATORS
        missing = declared_operators - selected_migrated_operators
        unsupported = selected_migrated_operators - declared_operators
        assert not missing, f"{soc} is missing supported migrated operators: {sorted(missing)}"
        assert not unsupported, f"{soc} packages unsupported migrated operators: {sorted(unsupported)}"

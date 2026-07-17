# SPDX-License-Identifier: Apache-2.0

from enum import Enum
from types import SimpleNamespace

import pytest

from vllm_ascend.sample.netops_support import (
    AscendPlatformFamily,
    EmbeddedNetOpsOperator,
    OperatorActivationStatus,
    RejectionSamplingFeatures,
    TensorMetadata,
    can_dispatch_operator,
    has_registered_operator,
    normalize_platform_family,
    supports_platform,
    supports_rejection_sampling_features,
    tensor_metadata_matches,
)


class _TargetDeviceType(Enum):
    A2 = 0
    A3 = 1
    _310P = 2


class _FakeTensor:
    def __init__(self) -> None:
        self.shape = (2, 4)
        self.dtype = "torch.float32"
        self.device = SimpleNamespace(type="npu")
        self.item_called = False

    def is_contiguous(self) -> bool:
        return True

    def item(self) -> None:
        self.item_called = True
        raise AssertionError("support guards must not read tensor values")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_TargetDeviceType.A2, AscendPlatformFamily.A2),
        (_TargetDeviceType.A3, AscendPlatformFamily.A3),
        (_TargetDeviceType._310P, AscendPlatformFamily._310P),
        ("ascend910b1", AscendPlatformFamily.A2),
        ("ascend910_9391", AscendPlatformFamily.A3),
        ("ascend310p1", AscendPlatformFamily._310P),
        ("ascend950", None),
    ],
)
def test_normalize_platform_family(value, expected):
    assert normalize_platform_family(value) == expected


def test_source_declared_platform_matrix():
    assert supports_platform(EmbeddedNetOpsOperator.EXPAND, _TargetDeviceType.A2)
    assert not supports_platform(EmbeddedNetOpsOperator.EXPAND, _TargetDeviceType.A3)
    assert supports_platform(EmbeddedNetOpsOperator.FUSED_INFER_ATTENTION, "310P")
    assert not supports_platform(EmbeddedNetOpsOperator.FUSED_INFER_ATTENTION, "A2")
    assert supports_platform(EmbeddedNetOpsOperator.RMS_NORM, "A3")
    assert not supports_platform(EmbeddedNetOpsOperator.RMS_NORM, "ascend950")


def test_tensor_metadata_uses_no_tensor_values():
    tensor = _FakeTensor()

    metadata = TensorMetadata.from_tensor(tensor)

    assert not tensor.item_called
    assert tensor_metadata_matches(
        metadata,
        ranks={2},
        dtypes={"float32"},
    )
    assert not tensor_metadata_matches(
        metadata,
        ranks={1},
        dtypes={"float32"},
    )


@pytest.mark.parametrize(
    "feature_name",
    [
        "reduce_sampling",
        "block_verification",
        "entropy_verification",
        "selected_vocabulary",
    ],
)
def test_advanced_rejection_features_require_fallback(feature_name):
    features = RejectionSamplingFeatures(**{feature_name: True})

    assert not supports_rejection_sampling_features(
        EmbeddedNetOpsOperator.REJECTION_RANDOM,
        features,
    )


def test_missing_draft_probabilities_remain_gated():
    features = RejectionSamplingFeatures(draft_probabilities_present=False)

    assert supports_rejection_sampling_features(
        EmbeddedNetOpsOperator.REJECTION_GREEDY,
        features,
    )
    assert not supports_rejection_sampling_features(
        EmbeddedNetOpsOperator.REJECTION_RANDOM,
        features,
    )
    assert supports_rejection_sampling_features(
        EmbeddedNetOpsOperator.REJECTION_RANDOM,
        features,
        allow_missing_draft_probabilities=True,
    )


def test_registered_operator_lookup_handles_missing_symbol():
    namespace = SimpleNamespace(npu_adn_expand=object())

    assert has_registered_operator(namespace, EmbeddedNetOpsOperator.EXPAND)
    assert not has_registered_operator(
        namespace,
        EmbeddedNetOpsOperator.REJECTION_GREEDY,
    )


def test_dispatch_requires_all_validation_gates():
    namespace = SimpleNamespace(npu_adn_expand=object())
    verified = OperatorActivationStatus(
        accuracy_verified=True,
        memory_safety_verified=True,
        meta_verified=True,
        aclgraph_verified=True,
        hardware_verified=True,
        performance_verified=True,
    )

    assert not can_dispatch_operator(
        namespace,
        EmbeddedNetOpsOperator.EXPAND,
        _TargetDeviceType.A2,
        OperatorActivationStatus(),
    )
    assert can_dispatch_operator(
        namespace,
        EmbeddedNetOpsOperator.EXPAND,
        _TargetDeviceType.A2,
        verified,
    )
    assert not can_dispatch_operator(
        namespace,
        EmbeddedNetOpsOperator.EXPAND,
        _TargetDeviceType.A3,
        verified,
    )

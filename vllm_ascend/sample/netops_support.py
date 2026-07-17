# SPDX-License-Identifier: Apache-2.0

"""Host-only support guards for embedded NetOps-compatible operators.

The helpers in this module inspect configuration and tensor metadata only. They
must not read tensor values or query the NPU, so they are safe to evaluate
before selecting an eager or captured operator path.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum
from typing import Protocol


class _DeviceMetadataSource(Protocol):
    type: str


class _TensorMetadataSource(Protocol):
    shape: Collection[object]
    dtype: object
    device: _DeviceMetadataSource

    def is_contiguous(self) -> bool: ...


class EmbeddedNetOpsOperator(str, Enum):
    EXPAND = "npu_adn_expand"
    REJECTION_GREEDY = "npu_adn_rejection_greedy_sampling"
    REJECTION_RANDOM = "npu_adn_rejection_random_sampling"
    SAMPLE_RECOVERED_TOKEN = "npu_adn_sample_recovered_token"
    FUSED_INFER_ATTENTION = "npu_adn_fused_infer_attention"
    RESHAPE_AND_CACHE_NZ = "npu_adn_reshape_and_cache_nz"
    QUANT_MATMUL_DEQUANT = "npu_adn_quant_matmul_dequant"
    RMS_NORM = "npu_adn_rms_norm"


class AscendPlatformFamily(str, Enum):
    A2 = "A2"
    A3 = "A3"
    _310P = "_310P"


_SUPPORTED_PLATFORM_FAMILIES = {
    EmbeddedNetOpsOperator.EXPAND: frozenset({AscendPlatformFamily.A2, AscendPlatformFamily._310P}),
    EmbeddedNetOpsOperator.REJECTION_GREEDY: frozenset({AscendPlatformFamily.A2, AscendPlatformFamily._310P}),
    EmbeddedNetOpsOperator.REJECTION_RANDOM: frozenset({AscendPlatformFamily.A2, AscendPlatformFamily._310P}),
    EmbeddedNetOpsOperator.SAMPLE_RECOVERED_TOKEN: frozenset({AscendPlatformFamily.A2, AscendPlatformFamily._310P}),
    EmbeddedNetOpsOperator.FUSED_INFER_ATTENTION: frozenset({AscendPlatformFamily._310P}),
    EmbeddedNetOpsOperator.RESHAPE_AND_CACHE_NZ: frozenset({AscendPlatformFamily._310P}),
    EmbeddedNetOpsOperator.QUANT_MATMUL_DEQUANT: frozenset({AscendPlatformFamily._310P}),
    EmbeddedNetOpsOperator.RMS_NORM: frozenset(
        {
            AscendPlatformFamily.A2,
            AscendPlatformFamily.A3,
            AscendPlatformFamily._310P,
        }
    ),
}


@dataclass(frozen=True)
class TensorMetadata:
    """Tensor properties that do not require reading device data."""

    shape: tuple[object, ...]
    dtype: str
    device_type: str
    contiguous: bool

    @classmethod
    def from_tensor(cls, tensor: _TensorMetadataSource) -> TensorMetadata:
        return cls(
            shape=tuple(tensor.shape),
            dtype=_normalize_dtype(tensor.dtype),
            device_type=str(tensor.device.type),
            contiguous=bool(tensor.is_contiguous()),
        )

    @property
    def rank(self) -> int:
        return len(self.shape)


@dataclass(frozen=True)
class RejectionSamplingFeatures:
    """Host-known features that affect speculative-sampling dispatch."""

    reduce_sampling: bool = False
    block_verification: bool = False
    entropy_verification: bool = False
    selected_vocabulary: bool = False
    draft_probabilities_present: bool = True


@dataclass(frozen=True)
class OperatorActivationStatus:
    """Validation evidence required before production dispatch is eligible."""

    accuracy_verified: bool = False
    memory_safety_verified: bool = False
    meta_verified: bool = False
    aclgraph_verified: bool = False
    hardware_verified: bool = False
    performance_verified: bool = False

    @property
    def ready(self) -> bool:
        return all(
            (
                self.accuracy_verified,
                self.memory_safety_verified,
                self.meta_verified,
                self.aclgraph_verified,
                self.hardware_verified,
                self.performance_verified,
            )
        )


def _normalize_dtype(dtype: object) -> str:
    name = str(dtype)
    torch_prefix = "torch."
    if name.startswith(torch_prefix):
        return name[len(torch_prefix) :]
    return name


def normalize_platform_family(
    device_type: AscendPlatformFamily | Enum | str,
) -> AscendPlatformFamily | None:
    """Normalize build-info or ``AscendDeviceType`` values without NPU I/O."""

    if isinstance(device_type, AscendPlatformFamily):
        return device_type

    value = getattr(device_type, "name", device_type)
    normalized = str(value).upper()
    aliases = {
        "A2": AscendPlatformFamily.A2,
        "ASCEND910B": AscendPlatformFamily.A2,
        "ASCEND910B1": AscendPlatformFamily.A2,
        "A3": AscendPlatformFamily.A3,
        "ASCEND910_93": AscendPlatformFamily.A3,
        "ASCEND910_9391": AscendPlatformFamily.A3,
        "_310P": AscendPlatformFamily._310P,
        "310P": AscendPlatformFamily._310P,
        "ASCEND310P": AscendPlatformFamily._310P,
        "ASCEND310P1": AscendPlatformFamily._310P,
    }
    return aliases.get(normalized)


def supports_platform(
    operator: EmbeddedNetOpsOperator,
    device_type: AscendPlatformFamily | Enum | str,
) -> bool:
    family = normalize_platform_family(device_type)
    return family is not None and family in _SUPPORTED_PLATFORM_FAMILIES[operator]


def has_registered_operator(namespace: object, operator: EmbeddedNetOpsOperator) -> bool:
    """Return whether a Torch namespace already contains the requested op."""

    try:
        getattr(namespace, operator.value)
    except (AttributeError, RuntimeError):
        return False
    return True


def can_dispatch_operator(
    namespace: object,
    operator: EmbeddedNetOpsOperator,
    device_type: AscendPlatformFamily | Enum | str,
    activation: OperatorActivationStatus,
) -> bool:
    """Apply the common symbol, platform, and validation dispatch gates."""

    return (
        activation.ready and supports_platform(operator, device_type) and has_registered_operator(namespace, operator)
    )


def tensor_metadata_matches(
    metadata: TensorMetadata,
    *,
    ranks: Collection[int],
    dtypes: Collection[str],
    device_types: Collection[str] = ("npu",),
    require_contiguous: bool = True,
) -> bool:
    normalized_dtypes = {_normalize_dtype(dtype) for dtype in dtypes}
    return (
        metadata.rank in ranks
        and metadata.dtype in normalized_dtypes
        and metadata.device_type in device_types
        and (metadata.contiguous or not require_contiguous)
    )


def supports_rejection_sampling_features(
    operator: EmbeddedNetOpsOperator,
    features: RejectionSamplingFeatures,
    *,
    allow_missing_draft_probabilities: bool = False,
) -> bool:
    """Check the basic embedded rejection-sampling feature intersection."""

    supported_operators = {
        EmbeddedNetOpsOperator.REJECTION_GREEDY,
        EmbeddedNetOpsOperator.REJECTION_RANDOM,
        EmbeddedNetOpsOperator.SAMPLE_RECOVERED_TOKEN,
    }
    if operator not in supported_operators:
        return False

    if (
        features.reduce_sampling
        or features.block_verification
        or features.entropy_verification
        or features.selected_vocabulary
    ):
        return False

    needs_draft_probabilities = operator in {
        EmbeddedNetOpsOperator.REJECTION_RANDOM,
        EmbeddedNetOpsOperator.SAMPLE_RECOVERED_TOKEN,
    }
    return not needs_draft_probabilities or features.draft_probabilities_present or allow_missing_draft_probabilities

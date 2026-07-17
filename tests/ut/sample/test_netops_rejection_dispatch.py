# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import vllm_ascend.sample.rejection_sampler as rejection_sampler
from vllm_ascend.sample.netops_support import (
    EmbeddedNetOpsOperator,
    RejectionSamplingFeatures,
)


def _ascend_config(*, block=False, entropy=False, reduce=False):
    return SimpleNamespace(
        enable_reduce_sample=reduce,
        rejection_sampler_config=SimpleNamespace(
            enable_block_verify=block,
            enable_entropy_verify=entropy,
            posterior_threshold=0.95,
            posterior_alpha=0.4,
        ),
    )


def _sampling_metadata(*, all_greedy, all_random):
    temperature = torch.tensor([0.0 if all_greedy else 1.0], dtype=torch.float32)
    return SimpleNamespace(
        all_greedy=all_greedy,
        all_random=all_random,
        temperature=temperature,
        generators={},
    )


def test_embedded_dispatch_is_default_disabled_without_platform_or_symbol_probe():
    with patch.object(
        rejection_sampler,
        "get_ascend_device_type",
        side_effect=AssertionError("default-disabled dispatch must stop before platform discovery"),
    ):
        for operator in (
            EmbeddedNetOpsOperator.EXPAND,
            EmbeddedNetOpsOperator.REJECTION_GREEDY,
            EmbeddedNetOpsOperator.REJECTION_RANDOM,
            EmbeddedNetOpsOperator.SAMPLE_RECOVERED_TOKEN,
        ):
            assert not rejection_sampler._EMBEDDED_NETOPS_ACTIVATION[operator].ready
            assert rejection_sampler._ready_embedded_operator(operator) is None


def test_expand_dispatch_selects_embedded_operator_before_existing_paths():
    x = torch.tensor([10, 20], dtype=torch.int32)
    cu_num_tokens = torch.tensor([1, 3], dtype=torch.int32)
    embedded = Mock(side_effect=lambda *args: args[-1].fill_(7))

    with (
        patch.object(rejection_sampler, "_select_embedded_expand_operator", return_value=embedded),
        patch.object(rejection_sampler, "HAS_TRITON", True),
        patch.object(rejection_sampler, "expand_triton") as triton_fallback,
        patch.object(rejection_sampler, "expand_pytorch") as pytorch_fallback,
    ):
        result = rejection_sampler.expand_batch_to_tokens(x, cu_num_tokens, 3)

    embedded.assert_called_once()
    triton_fallback.assert_not_called()
    pytorch_fallback.assert_not_called()
    assert result.tolist() == [7, 7, 7]


def test_expand_dispatch_retains_pytorch_fallback_when_guard_fails():
    x = torch.tensor([10, 20], dtype=torch.int32)
    cu_num_tokens = torch.tensor([1, 3], dtype=torch.int32)

    with (
        patch.object(rejection_sampler, "_select_embedded_expand_operator", return_value=None),
        patch.object(rejection_sampler, "HAS_TRITON", False),
        patch.object(rejection_sampler, "expand_pytorch") as pytorch_fallback,
    ):
        rejection_sampler.expand_batch_to_tokens(x, cu_num_tokens, 3)

    pytorch_fallback.assert_called_once()


def test_greedy_dispatch_selects_embedded_operator_and_preserves_output_contract():
    embedded = Mock(side_effect=lambda *args: args[-1].fill_(13))
    draft_token_ids = torch.tensor([1], dtype=torch.int32)
    cu_num_draft_tokens = torch.tensor([1], dtype=torch.int32)
    target_logits = torch.tensor([[0.0, 2.0]], dtype=torch.float32)
    bonus_token_ids = torch.tensor([[3]], dtype=torch.int32)

    with (
        patch.object(rejection_sampler, "get_ascend_config", return_value=_ascend_config()),
        patch.object(rejection_sampler, "HAS_TRITON", False),
        patch.object(rejection_sampler, "_select_embedded_greedy_operator", return_value=embedded),
        patch.object(rejection_sampler, "rejection_greedy_sample_spec_len_1_pytorch") as fallback,
    ):
        result = rejection_sampler.rejection_sample(
            draft_token_ids,
            [1],
            1,
            cu_num_draft_tokens,
            None,
            target_logits,
            bonus_token_ids,
            _sampling_metadata(all_greedy=True, all_random=False),
        )

    embedded.assert_called_once()
    fallback.assert_not_called()
    assert result.shape == (1, 2)
    assert result.dtype == torch.int32
    assert result.tolist() == [[13, 13]]


def test_greedy_dispatch_retains_existing_fallback_when_guard_fails():
    draft_token_ids = torch.tensor([1], dtype=torch.int32)
    cu_num_draft_tokens = torch.tensor([1], dtype=torch.int32)
    target_logits = torch.tensor([[0.0, 2.0]], dtype=torch.float32)
    bonus_token_ids = torch.tensor([[3]], dtype=torch.int32)

    with (
        patch.object(rejection_sampler, "get_ascend_config", return_value=_ascend_config()),
        patch.object(rejection_sampler, "HAS_TRITON", False),
        patch.object(rejection_sampler, "_select_embedded_greedy_operator", return_value=None),
        patch.object(rejection_sampler, "rejection_greedy_sample_spec_len_1_pytorch") as fallback,
    ):
        rejection_sampler.rejection_sample(
            draft_token_ids,
            [1],
            1,
            cu_num_draft_tokens,
            None,
            target_logits,
            bonus_token_ids,
            _sampling_metadata(all_greedy=True, all_random=False),
        )

    fallback.assert_called_once()


def test_random_dispatch_selects_embedded_operator_for_full_vocabulary_only():
    embedded = Mock(side_effect=lambda *args: args[-1].fill_(17))
    draft_token_ids = torch.tensor([1], dtype=torch.int32)
    cu_num_draft_tokens = torch.tensor([1], dtype=torch.int32)
    draft_probs = torch.tensor([[0.25, 0.75]], dtype=torch.float32)
    target_logits = torch.tensor([[0.0, 2.0]], dtype=torch.float32)
    bonus_token_ids = torch.tensor([[3]], dtype=torch.int32)

    with (
        patch.object(rejection_sampler, "get_ascend_config", return_value=_ascend_config()),
        patch.object(rejection_sampler, "HAS_TRITON", False),
        patch.object(
            rejection_sampler,
            "sample_recovered_tokens",
            return_value=torch.tensor([0], dtype=torch.int32),
        ),
        patch.object(
            rejection_sampler,
            "generate_uniform_probs",
            return_value=torch.tensor([0.5], dtype=torch.float32),
        ),
        patch.object(rejection_sampler, "_select_embedded_random_operator", return_value=embedded),
        patch.object(rejection_sampler, "rejection_random_sample_pytorch") as fallback,
    ):
        result = rejection_sampler.rejection_sample(
            draft_token_ids,
            [1],
            1,
            cu_num_draft_tokens,
            draft_probs,
            target_logits,
            bonus_token_ids,
            _sampling_metadata(all_greedy=False, all_random=True),
        )

    embedded.assert_called_once()
    fallback.assert_not_called()
    assert embedded.call_args.args[-3:-1] == (8, 2)
    assert result.tolist() == [[17, 17]]


def test_recovered_token_dispatch_has_observable_custom_and_fallback_routes():
    tensors = (
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([[0.25, 0.75]], dtype=torch.float32),
        torch.tensor([[0.4, 0.6]], dtype=torch.float32),
        torch.tensor([[1.0, 2.0]], dtype=torch.float32),
    )
    output = torch.empty(1, dtype=torch.int32)
    features = RejectionSamplingFeatures()
    embedded = Mock()

    with patch.object(
        rejection_sampler,
        "_select_embedded_recovered_operator",
        side_effect=(embedded, None),
    ):
        assert rejection_sampler._try_embedded_recovered_sampling(
            *tensors,
            1,
            output,
            features,
            all_random=True,
        )
        assert not rejection_sampler._try_embedded_recovered_sampling(
            *tensors,
            1,
            output,
            features,
            all_random=True,
        )

    embedded.assert_called_once()


class _NoValueReadTensor:
    def __init__(self, shape, dtype, device):
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.item_called = False

    def is_contiguous(self):
        return True

    def item(self):
        self.item_called = True
        raise AssertionError("dispatch guards must not read device tensor values")


def test_dispatch_metadata_guards_do_not_read_device_values():
    device = SimpleNamespace(type="npu")
    x = _NoValueReadTensor((2,), "torch.int32", device)
    cu_num_tokens = _NoValueReadTensor((2,), "torch.int32", device)
    out = _NoValueReadTensor((3,), "torch.int32", device)
    embedded = Mock()

    with patch.object(rejection_sampler, "_ready_embedded_operator", return_value=embedded):
        selected = rejection_sampler._select_embedded_expand_operator(x, cu_num_tokens, out, 0, 0)

    assert selected is embedded
    assert not any(tensor.item_called for tensor in (x, cu_num_tokens, out))


def test_random_and_recovered_guards_preserve_all_unsupported_feature_combinations():
    advanced_features = (
        RejectionSamplingFeatures(reduce_sampling=True),
        RejectionSamplingFeatures(block_verification=True),
        RejectionSamplingFeatures(entropy_verification=True),
        RejectionSamplingFeatures(selected_vocabulary=True),
        RejectionSamplingFeatures(draft_probabilities_present=False),
    )

    with patch.object(
        rejection_sampler,
        "_ready_embedded_operator",
        side_effect=AssertionError("feature gates must reject before symbol selection"),
    ):
        for features in advanced_features:
            draft_probs = None if not features.draft_probabilities_present else object()
            assert (
                rejection_sampler._select_embedded_random_operator(
                    None,
                    None,
                    draft_probs,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    features,
                    all_random=True,
                )
                is None
            )
            assert (
                rejection_sampler._select_embedded_recovered_operator(
                    None,
                    None,
                    draft_probs,
                    None,
                    None,
                    None,
                    1,
                    features,
                    all_random=True,
                )
                is None
            )

        assert (
            rejection_sampler._select_embedded_random_operator(
                None,
                None,
                object(),
                None,
                None,
                None,
                None,
                None,
                None,
                RejectionSamplingFeatures(),
                all_random=False,
            )
            is None
        )

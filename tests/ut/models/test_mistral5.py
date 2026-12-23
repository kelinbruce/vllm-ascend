# SPDX-License-Identifier: Apache-2.0
import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from vllm import ModelRegistry
from vllm.config import CacheConfig, CompilationConfig, CompilationMode, CUDAGraphMode, ParallelConfig

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.mistral5.config import Mistral5NanoConfig
from vllm_ascend.models.mistral5.gdp_metadata import NanoGDPMetadataBuilder
from vllm_ascend.models.mistral5.ops import (
    batch_causal_conv,
    combine_tokens,
    copy_expert_shard,
    dequantize_expert_shard,
    read_gdp_states,
    route_tokens,
    routed_clamped_relu2,
    write_gdp_states,
)


class TestMistral5Nano(unittest.TestCase):
    def _import_nano(self, module):
        if not {"Mistral5ForCausalLM", "MistralLarge5ForCausalLM"}.intersection(ModelRegistry.get_supported_archs()):
            self.skipTest("requires vLLM's Mistral 5 implementation")
        return import_module(f"vllm_ascend.models.mistral5.{module}")

    def test_indexer_vector_scale_and_rounding(self):
        round_index = self._import_nano("sparse").round_index
        values = torch.tensor([[448.0, 1.0625], [449.0, 0.0]])
        torch.testing.assert_close(round_index(values, 1e-10).float(), torch.tensor([[448.0, 1.0], [448.0, 0.0]]))

    def test_sparse_page_maps_preserve_physical_slots(self):
        page_maps = self._import_nano("sparse").page_maps
        _, _, kv, index = page_maps(torch.tensor([[3, 1]]), torch.tensor([511, 135, -1]), 128)
        torch.testing.assert_close((kv, index), (torch.tensor([607, 167, -1]), torch.tensor([2559, 1159, -1])))

    def test_indexer_software_rounding_matches_native_e4m3(self):
        sparse = self._import_nano("sparse")
        x = torch.randn(32, 4, 128, generator=torch.Generator().manual_seed(127)).bfloat16()
        x[0].zero_()
        x[2, 0, :3] = torch.tensor([450, 2**-9, -3 * 2**-9])
        x[1, 0, :8] = torch.tensor([448, 2**-10, 3 * 2**-10, -1.0625, 1.1875, -432, 400, -(2**-6)])
        with patch.object(
            sparse, "get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A5)
        ):
            reference = sparse.round_index(x, 0.0)
            self.assertTrue(torch.equal(reference[0], torch.zeros_like(reference[0])))
        with (
            patch.object(
                sparse, "get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A2)
            ),
            patch.object(torch, "float8_e4m3fn", object()),
        ):
            actual = sparse.round_index(x, 0.0)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_nano_prefix_copy_uses_matching_accepted_slots(self):
        from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec

        model = self._import_nano("model")
        pages = [4, 2, 6, 5, 1, 3]
        for cls in (model.AscendMistral5NanoForConditionalGeneration, model.AscendMistral5NanoForCausalLM):
            # Check the same dispatch path used by V2. The widened conv buffer
            # is a snapshot, not a moving window within the first block.
            copies = cls.get_mamba_state_copy_funcs({"gdn"})["gdn"]
            self.assertEqual(copies, (get_temporal_copy_spec, get_temporal_copy_spec))
            for accepted in range(1, 5):
                for copy_state, shape, dtype in (
                    (copies[0], (6, 12), torch.bfloat16),
                    (copies[1], (2, 4, 8), torch.float32),
                ):
                    pool = torch.zeros(7, 120, dtype=dtype)
                    slots = pool[:, : torch.Size(shape).numel()].view(7, *shape)
                    spec = copy_state(slots, pages, 1, accepted)
                    expected = slots[pages[accepted]]
                    self.assertEqual(spec.start_addr, expected.data_ptr())
                    self.assertEqual(spec.num_elements, expected.numel())

    def test_nano_prefix_cache_with_three_draft_tokens(self):
        draft = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="mistral_large5_mtp"))
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
            ),
            cache_config=CacheConfig(enable_prefix_caching=True),
            parallel_config=ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp"),
            speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3, draft_model_config=draft),
        )
        for name, tp in (("mistral5_mtp", 2), ("mistral_large5_mtp", 4)):
            with self.subTest(draft=name, tp=tp):
                draft.hf_text_config.model_type = name
                cfg.parallel_config = ParallelConfig(tensor_parallel_size=tp, distributed_executor_backend="mp")
                cfg.cache_config = CacheConfig(enable_prefix_caching=True)
                Mistral5NanoConfig.verify_and_update_config(cfg)
                self.assertTrue(cfg.cache_config.enable_prefix_caching)
                self.assertEqual(cfg.cache_config.mamba_ssm_cache_dtype, "float32")
                self.assertEqual(cfg.compilation_config.cudagraph_mode, CUDAGraphMode.FULL_DECODE_ONLY)
        cfg.speculative_config = None
        Mistral5NanoConfig.verify_and_update_config(cfg)
        self.assertTrue(cfg.cache_config.enable_prefix_caching)
        cfg.cache_config.mamba_ssm_cache_dtype = "bfloat16"
        with self.assertRaisesRegex(ValueError, "FP32 recurrent state"):
            Mistral5NanoConfig.verify_and_update_config(cfg)

    def test_nano_decode_graph_is_opt_in(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            compilation_config=CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL),
            cache_config=CacheConfig(enable_prefix_caching=False),
            parallel_config=ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp"),
            speculative_config=None,
        )
        # --enforce-eager takes precedence even when a graph mode was supplied.
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.cache_config.mamba_ssm_cache_dtype, "float32")

        config.model_config.enforce_eager = False
        config.compilation_config = CompilationConfig()
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.NONE)
        config.compilation_config = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
        Mistral5NanoConfig.verify_and_update_config(config)
        self.assertEqual(config.compilation_config.mode, CompilationMode.NONE)
        self.assertEqual(config.compilation_config.cudagraph_mode, CUDAGraphMode.FULL_DECODE_ONLY)
        for mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE):
            config.compilation_config = CompilationConfig(cudagraph_mode=mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "FULL_DECODE_ONLY"):
                Mistral5NanoConfig.verify_and_update_config(config)

    def test_prefill_chunks_follow_householder_steps_per_request(self):
        builder = object.__new__(NanoGDPMetadataBuilder)
        text = SimpleNamespace(linear_num_householder=3, linear_num_value_heads=24)
        builder.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=4), model_config=SimpleNamespace(hf_text_config=text)
        )
        # One decode followed by three prompts. Only the last spans two 64-step chunks.
        starts = (0, 10, 20, 42)
        meta = SimpleNamespace(
            num_prefills=3,
            non_spec_query_start_loc=torch.tensor([0, 1, 11, 21, 43]),
            prefill_query_start_loc=torch.tensor(starts),
            has_initial_state=None,
            non_spec_prefill_metadata=None,
        )
        builder._attach_non_spec_prefill_metadata(meta, SimpleNamespace(cu_seqlens_host=starts), torch.arange(4))
        prefill = meta.non_spec_prefill_metadata
        self.assertEqual(prefill.chunk.cu_seqlens_host, starts)
        self.assertEqual(prefill.step_offsets.tolist(), [0, 30, 60, 126])
        self.assertEqual(prefill.step_chunks.cu_seqlens_host, (0, 30, 60, 126))
        self.assertEqual(prefill.step_chunks.chunk_indices_chunk64.tolist(), [[0, 0], [1, 0], [2, 0], [2, 1]])

    def test_mixed_batch_convolution_keeps_separate_histories(self):
        x = torch.arange(21).view(7, 3).float() / 10
        weight = torch.arange(12).view(3, 4).float() / 10
        history = torch.arange(27).view(3, 3, 3).float()
        inputs = [torch.cat((prev, part.T), dim=1) for prev, part in zip(history, x.split([1, 2, 4]))]
        expected = [F.conv1d(seq, weight[:, None], groups=3).T for seq in inputs]
        output = batch_causal_conv(x, history, weight, 1, (0, 2, 6))
        torch.testing.assert_close(output, F.silu(torch.cat(expected)))
        torch.testing.assert_close(history, torch.stack([seq[:, -3:] for seq in inputs]))

    def test_gdp_prefill_pads_kernel_values_only(self):
        attention = self._import_nano("attention")
        layer = SimpleNamespace(num_householder=3)
        q = torch.randn(2, 1, 128)
        k = torch.randn(2, 1, 3, 128)
        v = torch.randn(2, 1, 3, 64)
        state = torch.randn(1, 1, 64, 128)

        def chunk(*, v, initial_state, **kwargs):
            self.assertEqual(v.shape, (1, 6, 1, 128))
            self.assertEqual(initial_state.shape, (1, 1, 128, 128))
            self.assertEqual(v[..., 64:].count_nonzero(), 0)
            self.assertEqual(initial_state[..., 64:].count_nonzero(), 0)
            return v, initial_state + 1

        with patch.object(attention, "chunk_gated_delta_rule", chunk):
            out, final = attention.NanoGDP._prefill(
                layer, q, k, v, torch.zeros(2, 1), torch.ones(2, 1, 3), state, torch.tensor([0, 6]), None
            )
        torch.testing.assert_close(out, v[:, :, -1])
        torch.testing.assert_close(final, state + 1)

    def test_gdp_prefill_hands_off_both_caches_to_decode(self):
        attention = self._import_nano("attention")

        def chunk_reference(q, k, v, g, beta, *, initial_state, cu_seqlens, **kwargs):
            self.assertEqual(cu_seqlens.tolist(), [0, 66])
            q = q.double() / (q.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            k = k.double() / (k.double().square().sum(-1, keepdim=True) + 1e-6).sqrt()
            state, outputs = initial_state.double(), []
            for i in range(66):
                key, strength = k[:, i, :, :, None], beta[:, i, :, None, None]
                state = g[:, i, :, None, None].exp() * ((torch.eye(2) - strength * key @ key.mT) @ state)
                state = state + strength * key @ v[:, i, :, None, :].double()
                outputs.append((q[:, i, :, None, :] @ state).squeeze(-2) / 2**0.5)
            return torch.stack(outputs, dim=1).float(), state.float()

        # The two slots begin dirty. The unequal K/V dimensions expose state layout errors.
        hidden = torch.randn(23, 11, generator=torch.Generator().manual_seed(21))
        conv, state = torch.ones(2, 11, 1), torch.ones(2, 1, 1, 2)
        weight = torch.tensor([[0.2, 0.5]]).expand(11, 2)
        prefill = SimpleNamespace(
            chunk=SimpleNamespace(cu_seqlens_host=(0, 22)), step_offsets=torch.tensor([0, 66]), step_chunks=None
        )

        def split(x):
            q, k, v = x.split((2, 6, 3), dim=1)
            return q.reshape(-1, 1, 2), k.reshape(-1, 1, 3, 2), v.reshape(-1, 1, 3, 1)

        layer = SimpleNamespace(
            num_householder=3,
            local_v_heads=1,
            head_v_dim=1,
            kv_cache=(conv, state),
            vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)),
            _project=lambda x, qkv_gate_input=None: (x, None, -x[:, :1].abs(), x[:, None, :3].sigmoid()),
            _split_qkv=split,
            _conv_state_and_weight=lambda: (conv, weight),
            o_norm=lambda x, _: x,
            o_proj=lambda x: (x, None),
        )
        layer.num_spec = 0
        layer._regular = attention.NanoGDP._regular.__get__(layer)
        layer._prefill = attention.NanoGDP._prefill.__get__(layer)

        def run(start, end, slot):
            decode = int(end - start == 1)
            meta = SimpleNamespace(
                num_decodes=decode,
                num_spec_decodes=0,
                num_decode_tokens=decode,
                num_prefills=1 - decode,
                num_actual_tokens=end - start,
                non_spec_prefill_metadata=prefill,
                non_spec_query_start_loc=torch.tensor([0, end - start]),
                non_spec_state_indices_tensor=torch.tensor([slot]),
            )
            layer._metadata = lambda: meta
            return attention.NanoGDP.forward(layer, torch.arange(start, end), hidden[start:end])

        with patch.object(attention, "chunk_gated_delta_rule", chunk_reference):
            chunked = torch.cat((run(0, 22, 0), run(22, 23, 0)))
        tokenwise = torch.cat([run(i, i + 1, 1) for i in range(23)])
        torch.testing.assert_close(chunked, tokenwise)
        torch.testing.assert_close((conv[0], state[0]), (conv[1], state[1]))

    def test_mtp_windows_commit_only_the_accepted_prefix(self):
        attention = self._import_nano("attention")
        layer = SimpleNamespace(
            q_dim=2,
            k_dim=6,
            v_dim=3,
            tp_size=1,
            local_k_heads=1,
            local_v_heads=1,
            num_householder=3,
            head_k_dim=2,
            head_v_dim=1,
        )
        layer._split_qkv = attention.NanoGDP._split_qkv.__get__(layer)
        rng = torch.Generator().manual_seed(13)
        weight = torch.randn(11, 4, generator=rng)

        def read(conv, state, slots, offsets):
            return conv[slots], state[slots]

        def store(conv, state, hist, updated, slots, offsets):
            valid = slots > 0
            conv[slots[valid]] = hist[valid]
            state[slots[valid]] = updated[valid]

        with patch.object(attention, "read_gdp_states", read), patch.object(attention, "write_gdp_states", store):
            for width, lengths in [(2, [2, 2]), (3, [1, 3, 0]), (4, [2, 4, 3])]:
                slots = torch.arange(1, 1 + len(lengths) * width).view(-1, width).int()
                starts = torch.tensor([0] + lengths).cumsum(0).int()
                hist = torch.randn(1 + slots.numel(), 11, 3, generator=rng)
                state = torch.randn(1 + slots.numel(), 1, 1, 2, generator=rng)
                for accepted in range(1, width + 1):
                    with self.subTest(width=width, accepted=accepted):
                        n = sum(lengths)
                        x = torch.randn(n, 11, generator=rng)
                        decay = -torch.rand(n, 1, generator=rng)
                        beta = torch.rand(n, 1, 3, generator=rng)
                        meta = SimpleNamespace(
                            spec_state_indices_tensor=slots,
                            spec_query_start_loc=starts,
                            num_accepted_tokens=(torch.arange(len(lengths)) + accepted - 1) % width + 1,
                        )
                        expected_h, expected_s = hist.clone(), state.clone()
                        out = []
                        for row, count in enumerate(lengths):
                            src = slots[row, meta.num_accepted_tokens[row] - 1]
                            h = hist[src].unsqueeze(0).clone()
                            cur = state[src].unsqueeze(0).clone()
                            for j in range(count):
                                i = len(out)
                                v = batch_causal_conv(x[i : i + 1], h, weight, 1, ())
                                y, cur = attention.gdp_decode(
                                    *layer._split_qkv(v), decay[i : i + 1], beta[i : i + 1], cur
                                )
                                out.append(y)
                                dest = slots[row, j]
                                expected_h[dest] = h[0]
                                expected_s[dest] = cur[0]
                        actual = attention.NanoGDP._verify_window(layer, meta, (hist, state, weight), x, decay, beta)
                        torch.testing.assert_close(actual, torch.cat(out))
                        torch.testing.assert_close(hist, expected_h)
                        torch.testing.assert_close(state, expected_s)

    def test_mtp_sparse_decode_uses_request_offsets(self):
        from vllm_ascend.device.device_op import DeviceOperator

        sparse = self._import_nano("sparse")
        meta = SimpleNamespace(
            num_actual_tokens=3,
            num_decodes=2,
            num_prefills=0,
            slot_mapping=torch.tensor([1, 2, 128]),
            block_tables=torch.tensor([[0], [1]], dtype=torch.int32),
            seq_lens_gpu=torch.tensor([3, 1], dtype=torch.int32),
            query_start_loc_gpu=torch.tensor([0, 2, 3], dtype=torch.int32),
        )
        layer = SimpleNamespace(layer_name="mqa", kv_cache=(torch.empty(2, 128, 640),))
        context = SimpleNamespace(attn_metadata={"mqa": meta})
        q = torch.zeros(4, 256)
        indexer = unittest.mock.Mock(
            topk=2048, return_value=(torch.zeros(4, 4, 128), torch.zeros(4, 128), torch.zeros(4, 4))
        )
        with (
            patch.object(sparse, "get_forward_context", return_value=context),
            patch.object(DeviceOperator, "scatter_cache"),
            patch.object(sparse, "native_attention", return_value=torch.ones(3, 256)) as native,
        ):
            out = sparse.sparse_mqa(layer, indexer, q, q, q, q)
        cu_q, lens = native.call_args.args[-3:-1]
        torch.testing.assert_close(cu_q, meta.query_start_loc_gpu[1:])
        torch.testing.assert_close(lens, meta.seq_lens_gpu)
        torch.testing.assert_close(out[:3], torch.ones_like(q[:3]))
        torch.testing.assert_close(out[3], torch.zeros_like(q[3]))

    def test_mtp_mixed_prefill_restores_token_order(self):
        attention = self._import_nano("attention")
        meta = SimpleNamespace(
            num_actual_tokens=5,
            num_prefills=1,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=1,
            spec_token_indx=torch.tensor([1, 2]),
            non_spec_token_indx=torch.tensor([0, 3, 4]),
        )
        x = torch.arange(6).float().view(-1, 1)
        layer = SimpleNamespace(
            num_spec=1,
            local_v_heads=1,
            head_v_dim=1,
            _metadata=lambda: meta,
            _project=lambda y, _: (y, y, y, y),
            kv_cache=(None, None),
            _conv_state_and_weight=lambda: (x, torch.zeros(1, 4)),
            _verify_window=lambda m, c, y, d, b: (y + 10).unsqueeze(-1),
            _regular=lambda m, c, p, y, d, b: (y + p[:, None]).unsqueeze(-1),
            o_norm=lambda y, g: y + g,
            o_proj=lambda y: (y, None),
        )
        out = attention.NanoGDP.forward(layer, torch.arange(6) + 20, x)
        torch.testing.assert_close(out.flatten(), torch.tensor([20.0, 12.0, 14.0, 29.0, 32.0, 0.0]))

    def test_mtp_config_rejects_unrelated_proposers_and_excess_depth(self):
        draft = SimpleNamespace(hf_text_config=SimpleNamespace(model_type="mistral_large5_mtp"))
        spec = SimpleNamespace(method="mtp", num_speculative_tokens=1, draft_model_config=draft)
        cfg = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=True),
            cache_config=CacheConfig(enable_prefix_caching=False),
            parallel_config=ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp"),
            speculative_config=spec,
        )
        Mistral5NanoConfig.verify_and_update_config(cfg)
        for method, depth in [("ngram", 1), ("mtp", 0), ("mtp", 4)]:
            spec.method, spec.num_speculative_tokens = method, depth
            with self.assertRaisesRegex(ValueError, "sequential MTP"):
                Mistral5NanoConfig.verify_and_update_config(cfg)
        spec.num_speculative_tokens = 1
        draft.hf_text_config.model_type = "other_mtp"
        with self.assertRaisesRegex(ValueError, "own MTP"):
            Mistral5NanoConfig.verify_and_update_config(cfg)
        spec.draft_model_config = None
        with self.assertRaisesRegex(ValueError, "own MTP"):
            Mistral5NanoConfig.verify_and_update_config(cfg)
        draft.hf_text_config.model_type = "mistral5_mtp"
        spec.draft_model_config = draft
        cfg.cache_config.use_replayssm = True
        with self.assertRaisesRegex(ValueError, "ReplaySSM"):
            Mistral5NanoConfig.verify_and_update_config(cfg)

    def test_mtp_draft_matches_target_context_without_mutating_config(self):
        mtp = self._import_nano("mtp")
        hf = SimpleNamespace(
            num_hidden_layers=1,
            mtp_norm_strategy="megatron",
            latent_moe_shortcut=True,
            ffn_layer_types=["moe"],
            vocab_size=8,
            hidden_size=4,
            rms_norm_eps=1e-6,
            n_routed_experts=1,
            nano_topk=2048,
        )
        draft = SimpleNamespace(hf_text_config=hf, max_model_len=4096)
        target = SimpleNamespace(get_total_num_hidden_layers=lambda: 40)
        cfg = SimpleNamespace(model_config=target, speculative_config=SimpleNamespace(draft_model_config=draft))
        with (
            patch.object(mtp, "VocabParallelEmbedding", return_value=torch.nn.Embedding(8, 4)),
            patch.object(mtp, "ParallelLMHead", return_value=torch.nn.Linear(4, 8, bias=False)),
            patch.object(mtp, "RMSNorm", torch.nn.RMSNorm),
            patch.object(mtp, "_Projection", return_value=torch.nn.Linear(8, 4, bias=False)),
            patch.object(mtp, "NanoMTPBlock", return_value=torch.nn.Module()) as block,
            patch.object(mtp, "LogitsProcessor"),
        ):
            for length in (2048, 2049):
                target.max_model_len = length
                head = mtp.AscendMistral5NanoMTP(vllm_config=cfg)
                self.assertEqual(list(head.model.layers), ["40"])
                self.assertEqual(head.model.sparse, length > 2048)
                self.assertEqual(block.call_args.args[-1], length > 2048)
                self.assertEqual(draft.max_model_len, 4096)

    @torch.no_grad()
    def test_mtp_loads_only_draft_weights_after_target_layers(self):
        model = self._import_nano("model")
        cls = self._import_nano("mtp").AscendMistral5NanoMTP
        head = cls.__new__(cls)
        torch.nn.Module.__init__(head)
        head.config = SimpleNamespace(num_hidden_layers=1)
        head.num_routed_experts = head.num_moe_layers = 1
        head.layer_offset = 40
        head.model = torch.nn.Module()
        head.model.sparse = False
        head.model.embed_tokens = torch.nn.Embedding(8, 1)
        head.lm_head = torch.nn.Linear(1, 8, bias=False)
        head.model.norm = torch.nn.RMSNorm(1)
        layer = torch.nn.Module()
        head.model.layers = torch.nn.ModuleDict({"40": layer})
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = torch.nn.ParameterDict(
            {name: torch.nn.Parameter(torch.zeros(1, 32, 1, dtype=torch.bfloat16)) for name in ("w1", "w2")}
        )
        weights = [
            ("norm.weight", torch.tensor([5.0])),
            ("mtp_norm.weight", torch.tensor([2.0])),
            ("mtp_layers.0.attention.indexer.wk.weight", torch.ones(1)),
        ]
        for projection in ("w1", "w2"):
            key = f"mtp_layers.0.experts.0.{projection}"
            weights.append((f"{key}.weight_scale", torch.full((1, 1), 127, dtype=torch.uint8)))
            weights.append((f"{key}.weight", torch.full((1, 16), 0x21, dtype=torch.uint8)))
        with (
            patch.object(model, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(model, "get_tensor_model_parallel_world_size", return_value=1),
        ):
            loaded = head.load_weights(iter(weights))
            self.assertEqual(loaded, set(dict(head.named_parameters())))
            torch.testing.assert_close(head.model.norm.weight, torch.tensor([2.0]))
            expected = torch.tensor([0.5, 1.0] * 16, dtype=torch.bfloat16).view(1, 32, 1)
            for weight in layer.mlp.experts.values():
                torch.testing.assert_close(weight, expected)
            with self.assertRaisesRegex(ValueError, "Incomplete Nano expert checkpoint"):
                head.load_weights(iter(weights[:-1]))

    def test_read_gdp_states_gathers_only_requested_pages(self):
        def gather(cache, packed, indices, starts, packed_indices, *, write_back):
            self.assertFalse(write_back)
            self.assertTrue(packed.is_contiguous())
            self.assertEqual(len(packed), len(indices) + 1)
            self.assertEqual(packed_indices.dtype, torch.int32)
            active = (indices >= 0) & (indices < len(cache)) & (starts[1:] > starts[:-1])
            packed[:-1].copy_(cache[indices.masked_fill(~active, 0)])

        slots = torch.tensor([4, 1, 2, 3])
        # One decode token, a multi-token prefill and two padded requests.
        offsets = torch.tensor([0, 1, 6, 6, 6], dtype=torch.int32)
        pages = torch.arange(5 * 48, dtype=torch.float32).view(5, 48)
        conv_rows = pages.bfloat16()[:, :15]
        state_cache = pages[:, 16:40].view(5, 2, 3, 4)
        for conv_cache in (conv_rows.view(5, 3, 5).transpose(1, 2), conv_rows.view(5, 5, 3)):
            with patch("vllm_ascend.models.mistral5.ops.copy_conv_state", gather):
                history, state = read_gdp_states(conv_cache, state_cache, slots, offsets)
            torch.testing.assert_close(history[:2], conv_cache[[4, 1]])
            torch.testing.assert_close(state[:2], state_cache[[4, 1]])
            self.assertEqual(history.shape, (4, 5, 3))
            self.assertEqual(state.shape, (4, 2, 3, 4))
            history.zero_()
            state.zero_()
            torch.testing.assert_close(pages, torch.arange(5 * 48, dtype=torch.float32).view(5, 48))
            torch.testing.assert_close(conv_rows, pages.bfloat16()[:, :15])

    def test_decode_writeback_skips_null_and_empty_rows(self):
        def copy_rows(cache, packed, indices, starts, packed_indices, *, write_back):
            self.assertTrue(write_back)
            self.assertTrue(packed.is_contiguous())
            active = (indices >= 0) & (starts[1:] > starts[:-1])
            cache[indices[active]] = packed[active]

        slots = torch.tensor([2, 0, 1, 3])
        offsets = torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32)
        history = torch.arange(60).view(4, 5, 3).bfloat16()
        state = torch.arange(96).view(4, 2, 3, 4).float()
        conv_cache = torch.full((4, 3, 5), -1, dtype=torch.bfloat16).transpose(1, 2)
        pages = torch.full((4, 28), -1.0)
        state_cache = pages[:, :24].view_as(state)
        with patch("vllm_ascend.models.mistral5.ops.copy_conv_state", copy_rows):
            write_gdp_states(conv_cache, state_cache, history, state, slots, offsets)
        for cache, updates in ((conv_cache, history), (state_cache, state)):
            torch.testing.assert_close(cache[[2, 1]], updates[[0, 2]])
            self.assertTrue((cache[[0, 3]] == -1).all())
        self.assertTrue((pages[:, 24:] == -1).all())

    def test_tp_experts_preserve_mx_groups_in_matmul_layout(self):
        buffer = torch.empty(8, 64, dtype=torch.uint8)
        scales = torch.arange(32, dtype=torch.uint8).view(8, 4) % 7 + 124
        # Low and high nibbles decode to 0.5 and 1.0. Each scale covers 32 values.
        values = torch.tensor([0.5, 1.0]).repeat(64)
        expected = values * torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
        for projection, axis in (("w1", 1), ("w2", 0)):
            shards = []
            for rank in range(4):
                weight = copy_expert_shard(buffer.fill_(0x21), projection, rank, 4)
                # Reuse the same loader buffer for the scale tensor.
                scale = copy_expert_shard(buffer[:, :4].copy_(scales), projection, rank, 4)
                shards.append(dequantize_expert_shard(weight, scale))
            torch.testing.assert_close(torch.cat(shards, axis), expected.T.bfloat16(), rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "scale group"):
            copy_expert_shard(scales, "w2", 0, 8)

    def test_expert_loader_stages_weights_first_within_host_budget(self):
        model = self._import_nano("model")
        loader = torch.nn.Module()
        loader.config = SimpleNamespace(hybrid_layer_pattern="ME")
        loader.num_moe_layers = loader.num_routed_experts = 1
        loader._packed_weights_mapper = lambda: None
        loader.model = torch.nn.Module()
        loader.model.sparse = True
        layer = torch.nn.Module()
        loader.model.layers = torch.nn.ModuleList([layer])
        layer.mlp = torch.nn.Module()
        experts = torch.nn.ParameterDict(
            {p: torch.nn.Parameter(torch.zeros(1, 32, 1, dtype=torch.bfloat16)) for p in ("w1", "w2")}
        )
        layer.mlp.experts = experts

        def checkpoint():
            for projection in ("w1", "w2"):
                yield f"layers.1.experts.0.{projection}.weight", torch.full((1, 16), 0x21, dtype=torch.uint8)
            self.assertFalse(experts.w1.any())
            self.assertTrue(experts.w2.any())
            for projection in ("w1", "w2"):
                yield f"layers.1.experts.0.{projection}.weight_scale", torch.full((1, 1), 127, dtype=torch.uint8)

        with (
            patch.object(model, "get_tensor_model_parallel_rank", return_value=0),
            patch.object(model, "get_tensor_model_parallel_world_size", return_value=1),
            patch.object(model, "_MAX_PENDING_EXPERT_BYTES", 16),
        ):
            model.AscendMistral5NanoForCausalLM.load_weights(loader, checkpoint())
        expected = torch.tensor([0.5, 1.0] * 16, dtype=torch.bfloat16).view(1, 32, 1)
        for expert in experts.values():
            torch.testing.assert_close(expert, expected)

    def test_routing_restores_order_with_padding_and_unused_experts(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        ids = torch.tensor([[3, 1], [1, 0], [-1, -1]])
        scores = torch.tensor([[0.25, 0.75], [0.6, 0.4], [0.0, 0.0]])
        grouped, order, ends = route_tokens(x, ids, 5)
        self.assertEqual(ends.tolist(), [3, 5, 5, 6, 6])
        gains = torch.tensor([2, 3, 5, 7, 11])
        result = grouped * gains.repeat_interleave(torch.diff(ends, prepend=ends.new_zeros(1)))[:, None]
        expected = x * (scores * gains[ids]).sum(1, keepdim=True)
        torch.testing.assert_close(combine_tokens(result, order, scores), expected)

    def test_route_repeated_high_expert_ids(self):
        x = torch.arange(8).view(4, 2).float()
        ids = torch.tensor([[511, 510], [509, 511], [510, 509], [-1, -1]])
        scores = torch.tensor([[0.25, 0.75], [0.5, 0.5], [1.0, 0.0], [0.0, 0.0]])
        grouped, order, ends = route_tokens(x, ids, 512)
        self.assertEqual(ends[-4:].tolist(), [2, 4, 6, 8])
        sorted_ids = ids.flatten().clamp_min(0)[order]
        expected_ids = torch.tensor([0, 0, 509, 509, 510, 510, 511, 511])
        torch.testing.assert_close(sorted_ids, expected_ids)
        output = combine_tokens(grouped * sorted_ids[:, None], order, scores)
        torch.testing.assert_close(output, x * (ids * scores).sum(1, keepdim=True))

    def test_routed_experts_round_before_squaring(self):
        x = torch.linspace(-20, 20, 128).bfloat16()
        expected = (16.0 * torch.tanh(x.float() / 16.0)).bfloat16().relu().square()
        torch.testing.assert_close(routed_clamped_relu2(x, 16.0), expected, rtol=0, atol=0)

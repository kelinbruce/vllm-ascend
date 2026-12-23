# SPDX-License-Identifier: Apache-2.0
"""Sequential Mistral 5 Nano drafter using the target's Ascend MQA and MoE."""

from copy import copy
from functools import partial
from importlib import import_module

from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.utils import maybe_prefix

from . import upstream
from .attention import NanoMQA
from .model import NanoMoE, load_nano_weights

mtp = import_module(f"{upstream._backend}.mtp")
if upstream._legacy:
    _Head = mtp.MistralLarge5MTP
    _Model = mtp.MistralLarge5MTPModel
    _Block = mtp.MistralLarge5MTPDecoderLayer
    _Projection = mtp.MistralLarge5MTPInputProjection
    _map = mtp.map_ml5_mtp_weight_name
else:
    _Head = mtp.Mistral5MTP
    _Model = mtp.Mistral5MTPModel
    _Block = mtp.Mistral5MTPDecoderLayer
    _Projection = mtp.Mistral5MTPInputProjection
    _map = mtp.map_mistral5_mtp_weight_name


class NanoMTPBlock(_Block):
    def __init__(self, config, prefix, sparse):
        nn.Module.__init__(self)
        hf = config.model_config.hf_text_config
        self.input_layernorm = RMSNorm(hf.hidden_size, eps=hf.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(hf.hidden_size, eps=hf.rms_norm_eps)
        self.self_attn = NanoMQA(config, f"{prefix}.self_attn", sparse, has_indexer=True)
        self.has_shortcut = True
        self.mlp = NanoMoE(hf, f"{prefix}.mlp", wide_residual=False)


class NanoMTPModel(_Model):
    def __init__(self, config, layer_offset, prefix):
        nn.Module.__init__(self)
        self.do_not_compile = True
        self.config = hf = config.model_config.hf_text_config
        self.layer_offset = layer_offset
        # Match the target's cache geometry even when the draft config has
        # a different max_model_len. Dense MQA covers all keys up to top-k.
        self.sparse = config.model_config.max_model_len > hf.nano_topk
        h = hf.hidden_size
        self.embed_tokens = VocabParallelEmbedding(hf.vocab_size, h, prefix=f"{prefix}.embed_tokens")
        self.norm_e = RMSNorm(h, eps=hf.rms_norm_eps)
        self.norm_h = RMSNorm(h, eps=hf.rms_norm_eps)
        self.eagle_linear = _Projection(2 * h, h, bias=False, input_is_parallel=True, prefix=f"{prefix}.eagle_linear")
        self.layers = nn.ModuleDict(
            {str(layer_offset): NanoMTPBlock(config, f"{prefix}.layers.{layer_offset}", self.sparse)}
        )
        self.norm = RMSNorm(h, eps=hf.rms_norm_eps)


class AscendMistral5NanoMTP(_Head):
    """Use vLLM's verified sequential MTP forward, mapping and shared LM head."""

    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        draft = copy(vllm_config)
        draft.model_config = copy(vllm_config.speculative_config.draft_model_config)
        draft.model_config.max_model_len = vllm_config.model_config.max_model_len
        self.config = hf = draft.model_config.hf_text_config
        if not (
            hf.num_hidden_layers == 1
            and hf.mtp_norm_strategy == "megatron"
            and hf.latent_moe_shortcut
            and hf.ffn_layer_types == ["moe"]
        ):
            raise ValueError("Expected the single-layer Nano MTP head with Megatron norms and shortcut MoE")
        self.quant_config = draft.quant_config = None
        self.layer_offset = vllm_config.model_config.get_total_num_hidden_layers()
        self.model = NanoMTPModel(draft, self.layer_offset, maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(hf.vocab_size, hf.hidden_size, prefix=maybe_prefix(prefix, "lm_head"))
        self.logits_processor = LogitsProcessor(hf.vocab_size, soft_cap=getattr(hf, "softmax_tanh_gating", None))
        self.num_moe_layers = 1
        self.num_routed_experts = hf.n_routed_experts

    def load_weights(self, weights):
        mapper = partial(_map, layer_offset=self.layer_offset, latent_moe_shortcut=True)
        # load_eagle_model replaces both placeholders with the target modules.
        return load_nano_weights(
            self, weights, mapper, self.model.sparse, ("model.embed_tokens.weight", "lm_head.weight")
        )

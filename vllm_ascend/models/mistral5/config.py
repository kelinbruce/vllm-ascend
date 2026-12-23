# SPDX-License-Identifier: Apache-2.0
import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.model_executor.models.config import VerifyAndUpdateConfig

NANO_FAMILIES = ("Mistral5", "MistralLarge5")
NANO_ARCHITECTURES = tuple(
    f"{family}For{task}" for family in NANO_FAMILIES for task in ("CausalLM", "ConditionalGeneration")
)


class Mistral5NanoConfig(VerifyAndUpdateConfig):
    @staticmethod
    def verify_and_update_model_config(model_config):
        config = model_config.hf_text_config
        if (config.hidden_size, config.moe_latent_size, config.linear_num_householder) != (3072, 768, 3):
            raise ValueError("Ascend Mistral 5 currently supports the Nano preview checkpoint only")
        if model_config.dtype != torch.bfloat16:
            raise ValueError("Mistral 5 Nano requires --dtype bfloat16")
        mm = model_config.multimodal_config
        if mm is not None and not mm.language_model_only:
            raise ValueError("Mistral 5 Nano requires --language-model-only")
        if model_config.quantization or model_config.quantization_config:
            raise ValueError("Nano loads the original MXFP4 experts into BF16. Omit --quantization.")
        quant = model_config.model_arch_config.quantization_config
        if quant and quant.get("quant_method") not in ("mistral5", "mistral_large5"):
            raise ValueError("Nano requires the original Mistral 5 MXFP4 checkpoint")

        if getattr(config, "index_topk", None) != 2048 or model_config.max_model_len > 1_048_576:
            raise ValueError("Nano MQA requires --max-model-len 1048576 or less (prompt plus output)")
        if model_config.max_model_len > config.index_topk and (
            config.index_n_heads,
            config.index_head_dim,
            config.num_key_value_heads,
            config.head_dim,
        ) != (4, 128, 1, 256):
            raise ValueError("Sparse Nano requires four 128-wide index heads and one 256-wide KV head")
        # Avoid selecting MLA/SFA and its hybrid page packing for ordinary MQA.
        config.nano_topk = config.index_topk
        del config.index_topk

        # The model loader consumes the packed weights itself. Do this before
        # vLLM resolves the checkpoint's mixed mistral5 quantization.
        model_config.model_arch_config.quantization_config = None
        for cfg in (model_config.hf_config, config):
            if hasattr(cfg, "quantization_config"):
                del cfg.quantization_config

    @staticmethod
    def verify_and_update_config(vllm_config):
        cache = vllm_config.cache_config
        parallel = vllm_config.parallel_config
        spec = vllm_config.speculative_config
        if spec is not None:
            if spec.method != "mtp" or spec.num_speculative_tokens not in (1, 2, 3):
                raise ValueError("Nano supports sequential MTP with 1 to 3 draft tokens")
            if getattr(cache, "use_replayssm", False):
                raise ValueError("Nano MTP needs a separate GDP state for each candidate and cannot use ReplaySSM")
            draft = getattr(spec.draft_model_config, "hf_text_config", None)
            if getattr(draft, "model_type", None) not in ("mistral_large5_mtp", "mistral5_mtp"):
                raise ValueError("Nano requires the checkpoint's own MTP head")
        if (
            cache.cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_cache_dtype not in ("auto", "bfloat16")
            or cache.mamba_ssm_cache_dtype not in ("auto", "float32")
        ):
            raise ValueError("Nano requires BF16 KV and convolution history with FP32 recurrent state")
        if parallel.tensor_parallel_size not in (1, 2, 4, 8):
            raise ValueError("Nano TP size must divide both 16 attention heads and 24 GDP heads")
        if (
            parallel.enable_expert_parallel
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
        ):
            raise ValueError("Nano supports tensor parallelism only")
        # vLLM resolves --enforce-eager after this hook. Keep decode graphs opt-in.
        if not vllm_config.model_config.enforce_eager:
            compilation = vllm_config.compilation_config
            if compilation.mode:
                raise ValueError("Nano requires compilation mode NONE")
            compilation.mode = CompilationMode.NONE
            if not compilation.cudagraph_mode:
                compilation.cudagraph_mode = CUDAGraphMode.NONE
            if compilation.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
                raise ValueError("Nano supports eager execution or FULL_DECODE_ONLY ACLGraph")
        cache.mamba_ssm_cache_dtype = "float32"
        # vLLM runs the shared hybrid cache hook after this model-specific hook.


def register_mistral5_config(family="Mistral5"):
    from vllm.model_executor.models.config import register_model_config

    register_model_config(f"{family}MTP", Mistral5NanoConfig)
    for task in ("CausalLM", "ConditionalGeneration"):
        register_model_config(f"{family}For{task}", Mistral5NanoConfig)

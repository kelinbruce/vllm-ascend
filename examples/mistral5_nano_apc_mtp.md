# Mistral 5 Nano with prefix caching and sequential MTP

This branch builds on the sparse MQA implementation from [PR #27089](https://github.com/vllm-project/vllm-ascend/pull/27089) in [issue #26873](https://github.com/vllm-project/vllm-ascend/issues/26873). It integrates [the implementation](https://github.com/singzhou/vllm-ascend/commit/acce512375ad9b87be0f78d1970d15b9bcc60a75) from [Discussion #81](https://github.com/singzhou/vllm-ascend/discussions/81) with the newer hardware checks.

## Choose a vLLM revision

Use the original Mistral-format `NemoChonk-Nano-95B-A7B-Preview` checkpoint with `params.json`, `tekken.json` and the MTP tensors. This text-only path expands MXFP4 experts to BF16 at load time. Omit `--quantization`. KV and convolution history use BF16, and the GDP recurrent state uses FP32.

| Reference | vLLM commit | Architecture prefix |
| --- | --- | --- |
| PR #27089 | [f29d4b85c](https://github.com/vllm-project/vllm/commit/f29d4b85cbd206a23d36fe7f145f739351011f82) | `Mistral5` |
| Discussion #81 | [b4ba5f853](https://github.com/vllm-project/vllm/commit/b4ba5f85324f7a54149b031723a347f2f3c0199f) | `MistralLarge5` |

Both revisions have CPU unit coverage. The hardware measurements in #81 are for its own 910B3 TP4 setup. Recheck the merged code on the target hardware. The runtime override `VLLM_VERSION=0.36.0.dev0` cannot add model support to an older installation.

## Build in a separate Ascend development environment

Use a container with CANN loaded and the matching PyTorch, torch_npu, Triton-Ascend, FLA, Python and build dependencies installed. See #81 for its exact 910B3 versions. Use the correct `SOC_VERSION` for the target device. For example, `ascend910b3` applies to 910B3. Run these commands in a fresh directory. Set `VLLM_REF` to the second commit above to use the older model names.

```bash
git clone --single-branch -b feat/mistral5-nano-prefix-cache-mtp https://github.com/kelinbruce/vllm-ascend.git
git clone https://github.com/vllm-project/vllm.git
git -C vllm checkout --detach "${VLLM_REF:-f29d4b85cbd206a23d36fe7f145f739351011f82}"
export VLLM_TARGET_DEVICE=empty
unset VLLM_BATCH_INVARIANT
python3 -m pip install --no-deps --no-build-isolation -e ./vllm
COMPILE_CUSTOM_KERNELS=1 VLLM_BATCH_INVARIANT=0 \
    python3 -m pip install -v --no-deps --no-build-isolation -e ./vllm-ascend
cd vllm-ascend
```

## Start one local server

The [launcher](run_mistral5_nano_apc_mtp.sh) enables automatic prefix caching (APC), chunked prefill, three sequential MTP draft tokens, and decode-only ACLGraph. It serves `nano` on loopback. Change the model path and select an unused port.

For a short-context TP2 check on Ascend 950, run the following command.

```bash
MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Preview \
    ASCEND_RT_VISIBLE_DEVICES=0,1 MAX_MODEL_LEN=2048 PORT=1719 \
    bash examples/run_mistral5_nano_apc_mtp.sh
```

For the 910B3 TP4 configuration from #81, run the following command.

```bash
MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Preview \
    ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 MAX_MODEL_LEN=131072 PORT=18765 \
    bash examples/run_mistral5_nano_apc_mtp.sh
```

The target and draft both use dense MQA at a configured limit of 2,048 tokens or less. Larger windows select sparse MQA on A2 or A5 and require CANN Lightning Indexer and Sparse Flash Attention. The limit covers input and output together. Eight scheduler slots do not guarantee eight full windows. Check the KV capacity and maximum concurrency in the startup log. Look for `ACL graph replay is active` on both target and drafter after generation.

## Check prefix hits and MTP together

Use a second terminal in this repository with no other requests on the server. Run only the matching line.

```bash
python3 examples/check_mistral5_nano_apc_mtp.py --port 1719 --lines 96
python3 examples/check_mistral5_nano_apc_mtp.py --port 18765
```

The [check](check_mistral5_nano_apc_mtp.py) sends two identical greedy completions with a fresh cache salt shared by the pair. It reports per-request changes in the model's Prometheus counters. A pass requires a cold miss, a warm hit, a positive number of draft tokens in both runs and equality of all 128 generated token IDs. The accepted-token count measures MTP usefulness separately. A zero acceptance rate warrants investigation even when drafting is active.

To isolate a mismatch, repeat the same prompt with MTP disabled by omitting `--speculative-config` in the launch command. Compare token IDs with the same greedy settings. The automated check itself requires MTP. For a state-level check on A2, see the [GDP operator test](../vllm_ascend/ops/triton/docs/gdp.md#test-cases).

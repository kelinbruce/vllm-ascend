#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Original Mistral-format Nano checkpoint, with the Ascend plugin installed.
# Reference setup and vLLM pin: https://github.com/singzhou/vllm-ascend/discussions/81
#   MODEL_DIR=/models/NemoChonk-Nano-95B-A7B-Preview bash examples/run_mistral5_nano_apc_mtp.sh
# Set ASCEND_RT_VISIBLE_DEVICES=0,1 for TP2. The script uses one rank per visible NPU.
set -euo pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the local NemoChonk-Nano-95B-A7B-Preview directory}"
for file in params.json tekken.json; do
    if [[ ! -s "$MODEL_DIR/$file" ]]; then
        echo "Missing or empty file: $MODEL_DIR/$file" >&2
        exit 1
    fi
done

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
IFS=, read -ra devices <<< "$ASCEND_RT_VISIBLE_DEVICES"
tp=${#devices[@]}
case "$tp" in
    1|2|4|8) ;;
    *) echo "Nano needs 1, 2, 4 or 8 visible devices" >&2; exit 1 ;;
esac
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_TARGET_DEVICE="${VLLM_TARGET_DEVICE:-empty}"
# The source revisions in the guide use vLLM's post-0.35 V2 runner API.
export VLLM_VERSION="${VLLM_VERSION:-0.36.0.dev0}"
unset VLLM_BATCH_INVARIANT

# Check the actual model registry. A version string alone cannot supply the MTP head.
python3 - <<'PY'
from vllm import ModelRegistry

archs = ModelRegistry.get_supported_archs()
if not any({f"{name}ForCausalLM", f"{name}MTP"} <= set(archs) for name in ("Mistral5", "MistralLarge5")):
    raise SystemExit("Install a vLLM revision with Mistral 5 Nano and MTP. See the example guide.")
PY

# Use mode 0 for eager prefill with ACLGraph replay of decode batches.
exec vllm serve "$MODEL_DIR" \
    --served-model-name nano --host 127.0.0.1 --port "${PORT:-18765}" \
    --config-format mistral --load-format mistral --tokenizer-mode mistral \
    --reasoning-parser mistral --language-model-only --dtype bfloat16 \
    --tensor-parallel-size "$tp" --enable-prefix-caching --enable-chunked-prefill \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8]}' \
    --max-model-len "${MAX_MODEL_LEN:-131072}" --max-num-batched-tokens 8192 --max-num-seqs 8 \
    --gpu-memory-utilization 0.90 --seed 42 "$@"

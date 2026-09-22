# KEV Qwen3 决策模型使用教程

本文档介绍了如何在 vLLM-Ascend 中部署和使用 KEV Qwen3 决策模型。该模型使用自定义的 `KevQwen3ForDecision` 架构和 Plugin Pooler 提供决策概率计算，而不生成文本。

## 1. 模型导出
由于模型发布时使用了 LoRA 并附带特定的 readout 头，使用前需要先合并权重并导出结构化配置：
```bash
python3 tools/kev/export.py \
    --checkpoint <path_to_lora> \
    --base <path_to_qwen3_4b_base> \
    --base-revision <base_commit> \
    --dtype bfloat16 \
    --output ./kev-qwen3-4b-exported
```

## 2. 启动服务
启动参数中必须指定使用 VLLM V1 引擎（`VLLM_USE_V2_MODEL_RUNNER=0` 且关闭 APC 和 Chunked Prefill）：
```bash
python3 -m vllm.entrypoints.openai.api_server \
    --model ./kev-qwen3-4b-exported \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 16 \
    --enforce-eager
```

## 3. 发起请求
决策模型使用 SystemOne API (`/v1/systemone`)，支持 `choice`, `score`, `noul` 三种类型的决策：
```bash
curl -X POST http://localhost:8000/v1/systemone \
    -H "Content-Type: application/json" \
    -d '{
      "model": "kev-qwen3-4b",
      "state": "商品尺码错误，且银行卡被重复扣款。",
      "questions": {
        "department": {
          "type": "choice",
          "instructions": "哪个部门优先处理？",
          "criteria": {
            "billing": "重复扣款和支付问题",
            "returns": "退换货和尺码问题"
          }
        },
        "urgency": {
          "type": "score",
          "instructions": "处理紧急程度",
          "criteria": ["低", "中", "高"]
        },
        "duplicate_charge": {
          "type": "noul",
          "instructions": "是否发生重复扣款？"
        }
      }
    }'
```

## 4. 限额与错误处理
- 超过单题 token 限制、选项过多（>255），或未识别的请求格式将返回 `422 Unprocessable Entity` 错误。
- 服务内部实现了独立的问题序列隔离，若单一分支失败，请求会整体取消并返回 `500`。
- 如果请求超载，会返回 `429 Too Many Requests`。

## 5. 验收状态与后续范围
- 当前在 910 Ascend NPU 上的精度与阈值一致性正在测试中，请根据 benchmark 及 validation logs 查看确认。
- 后续版本将考虑实现 APC（前缀缓存）与 chunked prefill 以提升重复 state 的利用率。

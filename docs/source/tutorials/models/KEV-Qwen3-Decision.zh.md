# KEV Qwen3 决策服务

## 1 简介与验证状态

KEV Qwen3 是使用 Qwen3 causal decoder、训练后 LoRA 和 FP32 pointer head 的专用
决策模型。它通过 `/v1/systemone` 一次返回 `noul`、`choice`、`score` 问题的概率，
不执行文本生成。

本文对应固定的上游 vLLM `v0.26.0` KEV patch 和 vLLM-Ascend 0.26 交付基线。
当前代码和 CPU dummy 测试已完成，但以下状态必须保持区分：

| 项目 | 状态 |
|---|---|
| CPU renderer、pointer、API、调度和制品校验 | 已通过单元测试 |
| Ascend 910 + CANN 9.0.1 | **待验证**；官方 0.26 配套目标为 CANN 9.1.0 |
| Ascend dummy pooling | 未执行 |
| Ascend 真实 KEV-4B 权重精度、并发和性能 | 未执行 |
| APC、chunked prefill、图模式、量化、动态 LoRA、多卡 | 第一版不支持 |

因此本文是部署与验收操作手册，不表示 CANN 9.0.1 或真实模型已经通过认证。

## 2 准备离线制品

不要在 Ascend 运行容器中加载 adapter，也不要允许运行时下载权重或执行远程模型
代码。先在独立导出环境准备以下固定 revision 的本地目录：

- `jaredpalmer/kev-4b@c4bfa11b0dc07691884f2d97f1c4c4c05c92e416`
  的 `qwen3` checkpoint；
- `Qwen/Qwen3-4B-Base@906bfd4b4dc7f14ee4320094d8b41684abff8539`；
- 本交付仓库的 `evidence/sources/qwen3-checkpoint.json`。

在交付仓库根目录执行导出。命令只读取本地文件，不会下载模型：

```bash
./.venv/bin/python tools/kev_artifact.py export \
  --source /models/source/kev-4b-qwen3 \
  --base /models/source/Qwen3-4B-Base \
  --provenance evidence/sources/qwen3-checkpoint.json \
  --output /models/serving/kev-qwen3-4b \
  --model-id kev-qwen3-4b \
  --dtype bfloat16 \
  --max-branch-tokens 8192

./.venv/bin/python tools/kev_artifact.py validate \
  /models/serving/kev-qwen3-4b
```

导出器在 FP32 中合并 LoRA，将 backbone 转为显式 dtype，保留 FP32 pointer
weight/bias，并生成 `kev_manifest.json`。manifest 包含不可变来源、结构 token ID、
导出参数、工具版本和所有输出文件 SHA256。不要手工修改导出目录；修改后运行时
校验会阻止服务进入 ready 状态。

`--force` 仅在明确替换旧制品时使用。导出先在临时目录完成并验证，通过后才替换
目标；失败时原目录保持不变。

## 3 安装与启动

按[安装指南](../../installation.md)准备与 vLLM 0.26 匹配的 vLLM-Ascend 环境，
并应用交付的 `evidence/patches/vllm-kev-qwen3-v0.26.0.patch`。在实际容器内记录：

```bash
npu-smi info
python -c 'import torch, torch_npu, vllm, vllm_ascend; print(torch.__version__); print(torch_npu.__version__); print(vllm.__file__); print(vllm_ascend.__file__)'
cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg
```

还应记录驱动、固件、NNAL、Triton Ascend、镜像 digest 和两个仓库 commit。若环境
是 CANN 9.0.1，报告必须写“待验证”，不能自动升级或描述为已支持。

首版只允许单卡、显式 dtype 和 eager 模式：

```bash
vllm serve /models/serving/kev-qwen3-4b \
  --served-model-name kev-qwen3-4b \
  --runner pooling \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --enforce-eager \
  --no-enable-prefix-caching \
  --no-enable-chunked-prefill \
  --max-num-batched-tokens 8192 \
  --port 8000
```

不要添加 `--quantization`、`--enable-lora` 或图执行配置。配置不满足首版约束时，
服务会明确拒绝启动。HTTP 进程启动后还会校验 manifest、已加载 config/tokenizer，
并执行一条有效决策 warm-up；任一步失败时 `/v1/systemone` 返回 503。

## 4 请求示例

以下请求同时覆盖三种问题类型：

```bash
curl -sS http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "kev-qwen3-4b",
    "state": {
      "customer": "企业客户",
      "days_overdue": 12,
      "renewal": true
    },
    "questions": {
      "renew": {
        "type": "noul",
        "instructions": "是否优先续约跟进"
      },
      "owner": {
        "type": "choice",
        "instructions": "选择跟进团队",
        "criteria": {
          "sales": "销售团队",
          "success": "客户成功团队"
        }
      },
      "risk": {
        "type": "score",
        "instructions": "评估流失风险",
        "criteria": ["低", "中", "高"]
      }
    }
  }'
```

成功响应包含规范 model ID、逐题答案/概率、逻辑 `usage` 和包含排队时间的
`latency_ms`。概率显示保留两位小数，因此显示值之和可能不精确等于 1；内部原始
概率仍必须归一化。

生成接口在 KEV 专用实例中不可用：

```bash
curl -i http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"kev-qwen3-4b","messages":[{"role":"user","content":"hi"}]}'
```

## 5 限额和错误

默认限制为：父请求 32、全局子请求 16、单父请求并发 4、每请求最多 32 题、每题
最多 255 个候选项、单分支最多 8192 tokens。服务在提交任何分支前完成全请求
token 检查，不会静默截断。

| HTTP | code | 含义和处理 |
|---|---|---|
| 404 | `model_not_found` | model ID 错误；改用启动时的规范 ID 或 `kev-latest` |
| 422 | `invalid_request` | 字段、类型、非有限数值或 token 限额非法；修正整个请求 |
| 429 | `too_many_requests` | 父请求容量已满；退避后重试 |
| 500 | `inference_failed` | 分支失败；服务已 abort 同级分支，不会返回部分结果 |
| 503 | `model_not_ready` | 制品校验、模型加载或 warm-up 未完成/失败；检查启动日志 |
| 504 | `deadline_exceeded` | 包含排队时间的 deadline 超时；服务已执行 abort |

客户端断开映射为内部 `client_disconnected` 取消状态；取消和超时不会计入成功吞吐。

## 6 观测与验收

`/metrics` 暴露以下 KEV 指标：

- `vllm:systemone_input_tokens_total`（logical/actual）；
- `vllm:systemone_success_total`（request/question）；
- `vllm:systemone_queue_duration_seconds`；
- `vllm:systemone_request_duration_seconds`；
- `vllm:systemone_in_flight`（request/branch）；
- `vllm:systemone_errors_total`（按稳定错误 code）。

真实验收必须另外保存三类型请求、边界输入、原始概率、参考/NPU 误差、argmax、
Brier/ECE、并发取消恢复、P50/P95、吞吐和峰值显存。dummy 通过、服务启动或本文档
存在都不能替代真实权重验收。

## 7 回滚

1. 停止 KEV 专用进程并保留其日志、manifest 和镜像 digest。
2. 将流量切回原有非 KEV 实例；KEV 没有数据库迁移，不需要数据回滚。
3. 若仅制品异常，恢复上一份已验证的不可变制品目录并重新启动；不要原地修改
   `kev_manifest.json` 或权重。
4. 若代码异常，回到固定上游 `v0.26.0` checkout，移除 KEV patch 后重新构建。
5. 回滚后重新检查 `/v1/models`、健康检查和 `/metrics`，并记录恢复时间。

# gdp_window_states

## Description

- **Function** — Return the FP32 GDP state after each candidate token in a Mistral 5 Nano verification window on Atlas A2.
- **Formula** — Apply `S = exp(log_decay) * S` once per token. For each of its three updates, compute `delta = beta * (v - S @ k)` and `S = S + outer(delta, k)`.
- **Algorithm flow** — Pack each request's tokens in order. Seed one scratch row per request with the input state. Pass zero slot IDs for the first two updates of each token and one distinct snapshot ID for the third. The caller selects the accepted token's snapshot and matching convolution history on the next step.
- **Supported modes** — A2 eager and fixed-shape decode graph replay. On A5, the model uses the serial PyTorch recurrence.

## Parameters

All inputs are required. Let `B` be the batch size, `H` the local head count and `N = B * width`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| keys | Input | Normalized keys in request order | FP32 | [N, H, 3, 128] |
| values | Input | Three values per token | BF16 | [N, H, 3, 64] |
| log_decay | Input | Nonpositive log decay per token | FP32 | [N, H] |
| beta | Input | Update gates in [0, 1] | FP32 | [N, H, 3] |
| initial_state | Input | State before each window, preserved by the operator | FP32 | [B, H, 64, 128] |
| width | Attribute | One target token plus one to three draft tokens | int | Scalar |
| snapshots | Output | State after each complete token | FP32 | [N, H, 64, 128] |

## Constraints

All tensors must be on the same device with matching batch and head counts. The caller pads ragged requests to a common width and masks the padded snapshots before cache writeback. The wrapper uses scratch storage, leaving the live cache untouched. Capture requires stable shapes and a warmed kernel.

## Origin and Differences

The [wrapper](../kda/gdp.py) reuses the [fused recurrent kernel](../kda/fused_recurrent_kda.py) with scalar decay, separate head gates and packed sequence offsets. It emits only complete token states. The model computes the query readout separately to preserve its reduction order. Batch size and total sequence length remain runtime arguments.

## Test Cases

Run on an A2 device. The test compares every FP32 snapshot and checks that the original state remains unchanged.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_gdp_window_states.py
```

## Example

With two requests and three draft tokens each, `width=4` yields eight snapshots. If the first request keeps two tokens and the second keeps three, their zero-based snapshot indices are 1 and 6.

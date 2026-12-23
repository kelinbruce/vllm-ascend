# SPDX-License-Identifier: Apache-2.0
"""Check APC reuse, MTP counters and greedy output equality on an idle local server."""

import argparse
import time
import uuid

import requests
from prometheus_client.parser import text_string_to_metric_families

_COUNTERS = {
    "finished": "vllm:request_success_total",
    "cached": "vllm:prompt_tokens_cached_total",
    "drafted": "vllm:spec_decode_num_draft_tokens_total",
    "accepted": "vllm:spec_decode_num_accepted_tokens_total",
}


def snapshot(client, base, model):
    response = client.get(f"{base}/metrics", timeout=10)
    response.raise_for_status()
    names = {name: key for key, name in _COUNTERS.items()}
    counters = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            key = names.get(sample.name)
            if key and sample.labels.get("model_name") == model:
                counters[key] = counters.get(key, 0) + int(sample.value)
    missing = _COUNTERS.keys() - counters.keys()
    if missing:
        raise RuntimeError(f"Missing counters for {model}: {sorted(missing)}. Check the served name and MTP settings.")
    return counters


def run(client, base, payload, phase):
    model = payload["model"]
    before = snapshot(client, base, model)
    response = client.post(f"{base}/v1/completions", json=payload, timeout=(5, 600))
    response.raise_for_status()
    completion = response.json()
    ids = completion["choices"][0].get("token_ids")
    if not ids or len(ids) != payload["max_tokens"]:
        raise RuntimeError(
            f"{phase}: expected a full response with token IDs. Check return_token_ids and max_model_len."
        )
    # Allow for metrics publication after the HTTP response.
    deadline = time.monotonic() + 10
    while True:
        after = snapshot(client, base, model)
        if after["finished"] != before["finished"] or time.monotonic() >= deadline:
            break
        time.sleep(0.2)
    delta = {key: after[key] - before[key] for key in before}
    if delta["finished"] != 1 or min(delta.values()) < 0:
        raise RuntimeError(f"{phase}: expected one completed request on an idle server, got {delta}")
    cached, drafted, accepted = delta["cached"], delta["drafted"], delta["accepted"]
    prompt = completion["usage"]["prompt_tokens"]
    print(f"{phase}: prompt={prompt}, cached={cached}, drafted={drafted}, accepted={accepted}")
    if not 0 <= cached <= prompt or (phase == "cold") != (cached == 0):
        raise RuntimeError(f"{phase}: expected a cold miss followed by a warm hit. Check APC and prompt length.")
    if drafted <= 0 or accepted > drafted:
        raise RuntimeError(f"{phase}: invalid MTP counters {delta}")
    print(f"{phase}: acceptance={accepted / drafted:.2%}")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--model", default="nano")
    parser.add_argument("--lines", type=int, default=256, help="Shorten the input for small context windows")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    document = "".join(f"Item {i} has code {i * 13 + 7}.\n" for i in range(args.lines))
    payload = {
        "model": args.model,
        "prompt": document + "Continue the numbered list, keeping the same pattern.\n",
        "cache_salt": uuid.uuid4().hex,
        "temperature": 0,
        "max_tokens": 128,
        "return_token_ids": True,
        "ignore_eos": True,
    }
    with requests.Session() as client:
        client.trust_env = False
        client.get(f"{base}/v1/models", timeout=10).raise_for_status()
        cold = run(client, base, payload, "cold")
        warm = run(client, base, payload, "warm")
    for pos, (first, second) in enumerate(zip(cold, warm)):
        if first != second:
            raise RuntimeError(f"Greedy mismatch at generated token {pos}: cold={first}, warm={second}")
    print(f"PASS: {len(cold)} greedy token IDs match, prefix reused and speculative decoding active.")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Create deterministic engineering parity inputs (not an accuracy benchmark)."""

import argparse
import hashlib
import json
from pathlib import Path


def freeze(output):
    if output.exists():
        raise ValueError("refusing to overwrite a frozen suite")
    output.mkdir(parents=True)
    rows = []
    for index in range(72):
        state = [
            f"Case {index}. refund charged twice. 客户要求退款。" * (1 + index % 8),
            {
                "case": index,
                "active": True,
                "missing": None,
                "literal": "<|fim_suffix|> <|box_end|>",
                "nested": [1, {"a": "中文"}],
            },
        ]
        count = (2, 8, 32)[index % 3]
        rows.append(
            {
                "id": f"parity-{index:03d}",
                "request": {
                    "state": state[index % 2],
                    "questions": {
                        "noul": {"type": "noul", "instructions": "是否需要处理退款？"},
                        "choice": {
                            "type": "choice",
                            "instructions": ["Choose the best action", {"优先": "退款"}],
                            "criteria": {f"action-{i}": f"处理方式 {i}" for i in range(count)},
                        },
                        "score": {
                            "type": "score",
                            "instructions": "Rate urgency",
                            "criteria": ["low", "medium", "high"],
                        },
                    },
                },
            }
        )
    boundaries = []
    for count in (1, 255, 256):
        boundaries.append(
            {
                "id": f"options-{count}",
                "expected_valid": count <= 255,
                "request": {
                    "state": "边界",
                    "questions": {
                        "q": {"type": "choice", "instructions": "选", "criteria": {str(i): "" for i in range(count)}}
                    },
                },
            }
        )
    for count in (32, 33):
        boundaries.append(
            {
                "id": f"questions-{count}",
                "expected_valid": count <= 32,
                "request": {
                    "state": "boundary",
                    "questions": {str(i): {"type": "noul", "instructions": "yes?"} for i in range(count)},
                },
            }
        )
    for name, data in (("parity.jsonl", rows), ("boundaries.jsonl", boundaries)):
        (output / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data), encoding="utf-8"
        )
    manifest = {
        "version": 1,
        "questions": 216,
        "types": {"noul": 72, "choice": 72, "score": 72},
        "purpose": "synthetic engineering parity; no ground-truth accuracy or calibration claim",
        "reference_outputs": "not_run",
        "real_weight_validation": "not_run",
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    freeze(parser.parse_args().output)

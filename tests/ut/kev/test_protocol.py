# SPDX-License-Identifier: Apache-2.0
"""Input contract: exact KEV rendering and branch boundaries, fail before submission."""

import pytest
from kev import api as reference
from kev.model import encode, rows_of
from pydantic import ValidationError
from vllm.entrypoints.pooling.systemone.protocol import (
    Limits,
    SystemOneRequest,
    answer,
    output_tokens,
    prepare,
)


def mixed_request():
    return {
        "state": {"客户": [True, None, {"标记": "<|fim_suffix|>"}]},
        "questions": {
            "n": {"type": "noul", "instructions": [False, {"x": 3}], "criteria": {"true": "是"}},
            "c": {"type": "choice", "instructions": "选", "criteria": {"甲": None, "乙": {"x": [1, 2]}}},
            "s": {"type": "score", "instructions": None, "criteria": ["低", "中", "高"]},
        },
    }


def test_input_and_answers_match_pinned_reference(tokenizer):
    raw = mixed_request()
    ours = prepare(SystemOneRequest(**raw), tokenizer, Limits())
    record, meta = reference.to_record(reference.SystemOneRequest(**raw))
    enc = encode(tokenizer, record, max_state=8192, max_branch=8192, strict=True)
    state, _, rows = rows_of(enc)
    for branch, row in zip(ours.branches, rows):
        assert branch.token_ids == state + row["ids"]
        assert branch.option_indices == [len(state) + i for i in row["opts"]]
        assert branch.decide_index == len(state) + row["decide"]
    probabilities = [[0.05, 0.95], [0.496, 0.504], [0.1, 0.7, 0.2]]
    answers = {b.question_id: answer(b, p) for b, p in zip(ours.branches, probabilities)}
    assert answers == reference.to_answers(probabilities, meta)
    assert answers["c"]["choice"] == "乙"
    assert ours.logical_tokens == len(enc["ids"])
    assert ours.actual_tokens == sum(len(b.token_ids) for b in ours.branches)
    assert output_tokens(tokenizer, answers) == reference.output_tokens(tokenizer, answers)


@pytest.mark.parametrize(
    "bad",
    [
        {"stream": True},
        {"max_tokens": 10},
        {"state": {"x": float("nan")}},
        {"state": [float("inf")]},
        {"questions": {}},
        {"questions": {"q": {"type": "noul", "instructions": "x", "criteria": {"yes": 1}}}},
        {"questions": {"q": {"type": "score", "instructions": "x", "criteria": [1]}}},
        {"questions": {"q": {"type": "choice", "instructions": "x", "criteria": {}}}},
        {"questions": {"q": {"type": "noul", "instructions": "x", "extra": 1}}},
    ],
)
def test_invalid_input_is_rejected(bad):
    with pytest.raises(ValidationError):
        SystemOneRequest(**(mixed_request() | bad))


def test_isolation_and_question_renaming(tokenizer):
    raw = mixed_request()
    original = prepare(SystemOneRequest(**raw), tokenizer, Limits()).branches[1]
    raw["questions"] = {"renamed": raw["questions"]["c"]}
    solo = prepare(SystemOneRequest(**raw), tokenizer, Limits()).branches[0]
    assert original.token_ids == solo.token_ids
    assert original.metadata() == solo.metadata()


@pytest.mark.parametrize(
    "limits", [Limits(state_tokens=2), Limits(branch_tokens=10), Limits(logical_tokens=10), Limits(questions=1)]
)
def test_limits_do_not_truncate(tokenizer, limits):
    with pytest.raises(ValueError):
        prepare(SystemOneRequest(**mixed_request()), tokenizer, limits)


@pytest.mark.parametrize("count", [1, 2, 8, 255])
def test_choice_cardinality_and_first_tie(tokenizer, count):
    request = SystemOneRequest(
        state="x",
        questions={"q": {"type": "choice", "instructions": "x", "criteria": {str(i): "" for i in range(count)}}},
    )
    branch = prepare(request, tokenizer, Limits()).branches[0]
    result = answer(branch, [1 / count] * count)
    assert result["choice"] == "0"
    assert len(result["probabilities"]) == count


def test_probabilities_are_validated_before_rounding(tokenizer):
    branch = prepare(SystemOneRequest(**mixed_request()), tokenizer, Limits()).branches[0]
    for bad in ([1.0], [0.8, 0.8], [float("nan"), 0], [-0.1, 1.1]):
        with pytest.raises(ValueError):
            answer(branch, bad)

# SPDX-License-Identifier: Apache-2.0
import multiprocessing

import msgspec
import numpy as np
import pytest
import torch
from kev.model import PointerHead
from vllm.model_executor.layers.pooler.kev import KevPooler
from vllm.pooling_params import PoolingParams
from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates


def metadata(counts, profile=False):
    lengths = [count + 3 for count in counts]
    params = [
        PoolingParams(
            task="plugin",
            extra_kwargs={"version": 1, "option_indices": list(range(1, count + 1)), "decide_index": length - 1},
        )
        for count, length in zip(counts, lengths)
    ]
    result = PoolingMetadata(
        torch.tensor(lengths), None, None, params, [PoolingStates() for _ in lengths], is_profile=profile
    )
    result.build_pooling_cursor(np.array(lengths), torch.tensor(lengths), torch.device("cpu"))
    return result


@pytest.mark.parametrize("counts", [[1, 2, 8, 255], [255, 8, 1, 2]])
def test_ragged_pooler_matches_fp32_reference_after_reordering(counts):
    torch.manual_seed(73)
    pooler = KevPooler(32, 16, 2.1)
    reference = PointerHead(32, 16).eval()
    reference.load_state_dict(pooler.state_dict())
    reference.temperature = 2.1
    data = metadata(counts)
    h = torch.randn(sum(data.prompt_lens.tolist()), 32)
    actual = pooler(h, data)
    start = 0
    for index, (count, length) in enumerate(zip(counts, data.prompt_lens.tolist())):
        local = h[start : start + length]
        expected = reference(local[-1], local[1 : count + 1]).softmax(-1)
        torch.testing.assert_close(actual[index], expected, atol=1e-5, rtol=1e-5)
        solo = pooler(local, metadata([count]))[0]
        torch.testing.assert_close(actual[index], solo, atol=1e-5, rtol=1e-5)
        start += length
    assert actual[counts.index(1)].tolist() == [1.0]


def test_profile_metadata_does_not_relax_normal_validation():
    pooler = KevPooler(8, 4, 1)
    data = metadata([1, 2], profile=True)
    for param in data.pooling_params:
        param.extra_kwargs = None
    assert len(pooler(torch.randn(9, 8), data)) == 2
    data.is_profile = False
    with pytest.raises(ValueError, match="metadata"):
        pooler(torch.randn(9, 8), data)


@pytest.mark.parametrize("indices,decision", [([100], 3), ([-1], 3), ([1, 1], 3), ([True], 3), ([1], 1)])
def test_invalid_positions_fail(indices, decision):
    data = metadata([1])
    data.pooling_params[0].extra_kwargs.update(option_indices=indices, decide_index=decision)
    with pytest.raises(ValueError):
        KevPooler(8, 4, 1)(torch.randn(4, 8), data)


def decode_in_process(encoded, queue):
    params = msgspec.msgpack.decode(encoded, type=PoolingParams)
    queue.put(params.extra_kwargs)


def test_pooling_metadata_survives_serialization_and_process_boundary():
    params = metadata([8]).pooling_params[0]
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=decode_in_process, args=(msgspec.msgpack.encode(params), queue))
    process.start()
    try:
        assert queue.get(timeout=30) == params.extra_kwargs
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        queue.close()

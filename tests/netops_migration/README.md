# NetOps migration fixture contract

This directory defines the common fixture and process boundary used to compare
the CPU golden, current vLLM Ascend path, old NetOps package, and newly embedded
operator. It does not define operator-specific golden calculations.

## Fixture layout

Each case is one directory:

```text
<operator>/<case>/
├── manifest.json
└── tensors.npz
```

`manifest.json` records the schema and version, operator and case names, input
and output tensor descriptors, and free-form JSON metadata. Tensor descriptors
record the stable NPZ key, exact NumPy dtype string, and shape. `tensors.npz`
contains only numeric or boolean arrays and is always loaded with pickle
disabled.

Writers sort logical tensor names, normalize arrays to C order, emit sorted
JSON, and use fixed ZIP metadata. Given the same materialized arrays and
metadata, the two files are byte-for-byte reproducible. A producer must record
any seed and generation parameters in metadata; consumers must not regenerate
random inputs from the seed.

```python
from pathlib import Path

import numpy as np

from tests.netops_migration.fixture import write_fixture

write_fixture(
    Path("fixtures/adn_expand/basic"),
    operator="adn_expand",
    case="basic",
    inputs={"input": np.arange(8, dtype=np.float32)},
    outputs={"output": np.arange(8, dtype=np.float32)},
    metadata={"seed": 17, "producer": "cpu-golden"},
)
```

## Adapter command protocol

An adapter command loads exactly one implementation stack. The runner appends
these arguments to the command:

- `--fixture-dir <absolute-case-directory>`: read-only source fixture.
- `--result-dir <absolute-result-directory>`: empty directory where the
  adapter writes `manifest.json` and `tensors.npz` with `write_fixture`.

The result must preserve the source `operator` and `case`. It may omit inputs,
but must write the outputs produced by that implementation. A nonzero exit,
missing result, invalid fixture, or mismatched operator/case fails the run.

The coordinator never imports Torch, torch-npu, an operator package, or an OPP.
It starts a fresh subprocess for every implementation. Old NetOps, the current
vLLM Ascend baseline, and the embedded operator must use separate adapter
commands, Python environments, and custom OPP environments. Never make one
adapter import or register both old and embedded operators. Environment entries
can be set or removed independently with `ImplementationCommand.environment`.

Random rejection-sampling cases are defined by
`adn_rejection_random_sampling_fixtures.py`. Each case persists the exact
uniform, draft, and target probabilities; draft, bonus, and recovered token
IDs; greedy mask; initial aligned output; expected exact output; vocabulary
size; logical width; and physical aligned width. The ngram case records the
intentional absence of `draft_probs` in metadata. These fixtures contain no
RNG recipe: every consumed value is materialized before an implementation is
started.

The Python API can execute all implementations in one coordinated run:

```python
from tests.netops_migration.runner import ImplementationCommand, run_implementations_isolated

commands = [
    ImplementationCommand("cpu-golden", ("/opt/cpu/bin/python", "cpu_adapter.py")),
    ImplementationCommand("old-netops", ("/opt/netops/bin/python", "old_adapter.py")),
    ImplementationCommand("current-va", ("/opt/va/bin/python", "baseline_adapter.py")),
    ImplementationCommand("embedded", ("/opt/va/bin/python", "embedded_adapter.py")),
]
results = run_implementations_isolated("fixtures/adn_expand/basic", "results/adn_expand/basic", commands)
```

Migration validation also exposes a dedicated old/new pair API. The two
commands always run in different child processes and receive independent
environment overlays. Real jobs should use the absolute interpreter for each
environment and explicitly set or remove custom OPP variables such as
`ASCEND_CUSTOM_OPP_PATH`; an adapter must still load only its assigned stack.

```python
from tests.netops_migration.runner import run_old_netops_and_new_embedded_isolated

results = run_old_netops_and_new_embedded_isolated(
    "fixtures/adn_expand/basic",
    "results/adn_expand/basic",
    old_netops_command=("/opt/netops/bin/python", "old_adapter.py"),
    new_embedded_command=("/opt/va/bin/python", "embedded_adapter.py"),
    old_netops_environment={"ASCEND_CUSTOM_OPP_PATH": "/opt/netops/opp"},
    new_embedded_environment={"ASCEND_CUSTOM_OPP_PATH": None},
)
```

## Golden comparison report

The source fixture's `outputs` are the independent Golden. Comparison first
requires the same operator/case, output names, dtype, and shape. Integer and
boolean tensors are exact; nonzero tolerance is rejected. Every floating
output requires an explicit `TensorComparisonRule`, and failure reports include
mismatch count plus maximum absolute and relative error.

```python
from tests.netops_migration.comparison import compare_migration_run
from tests.netops_migration.fixture import read_fixture

golden = read_fixture("fixtures/adn_expand/basic")
report = compare_migration_run(golden, results)
print(report.to_json())
```

The classifier produces these outcomes:

| Old vs Golden | Embedded vs Golden | Old/embedded agree | Approved correction | Classification |
|---|---|---|---|---|
| pass | pass | any | no | `migration_compatible` |
| fail | pass | no | no | `old_regression` |
| pass | fail | no | no | `new_regression` |
| fail | fail | yes | no | `shared_semantic_error` |
| fail | pass | no | yes | `intentional_behavior_correction` |
| fail | fail | no | no | `divergent_regressions` |

An intentional correction requires a non-empty external review note passed to
the comparator. Fixture metadata cannot self-approve a behavior change.

For one implementation, the same contract is available as a command:

```bash
python -m tests.netops_migration.runner \
    --fixture-dir fixtures/adn_expand/basic \
    --result-root results/adn_expand/basic \
    --implementation old-netops \
    -- /opt/netops/bin/python old_adapter.py
```

## Per-operator rollback

Runtime activation and packaging are independent. Rolling back a migrated
operator must leave its established Triton, PyTorch, custom-op, or `torch_npu`
fallback intact.

For speculative-sampling operators, set the corresponding entry in
`vllm_ascend.sample.rejection_sampler._EMBEDDED_NETOPS_ACTIVATION` back to a
default `OperatorActivationStatus()`. This disables selection before platform
or Torch-symbol probing and routes execution through the existing fallback:

- `EXPAND` restores `expand_triton`/`expand_pytorch`.
- `REJECTION_GREEDY` restores the Triton/PyTorch greedy verifier.
- `REJECTION_RANDOM` restores the full existing random verifier.
- `SAMPLE_RECOVERED_TOKEN` restores the Triton/PyTorch recovered-token path,
  including the 310P override.

To remove packaged code for one SoC, delete only that operator name from the
matching `CUSTOM_OPS_ARRAY` branch in `csrc/build_aclnn.sh`. Do not remove its
fallback implementation, and do not reuse another SoC's entry. The static
packaging test in `tests/ut/netops_migration/test_netops_packaging.py` checks
that no migrated operator appears in an unsupported SoC list.

The attention, cache, quantization, and RMSNorm migrations have no enabled
runtime selector in this change. Their rollback therefore consists only of
removing the relevant packaging-list entry; current vLLM Ascend call sites
continue to use their pre-migration implementations.

## Ascend 310P build-integration bring-up

The following sequence checks the migrated operators through OPP compilation,
the `vllm_ascend_C` extension build, editable installation, extension loading,
Dispatcher registration, and one real RMSNorm ACLNN invocation. It is a focused
build-integration smoke, not a full accuracy, performance, ACLGraph, or model
qualification run.

Start from a clean checkout of the exact candidate commit. If a previous OPP
configure was interrupted or partially removed, delete the complete managed
build directory before running the script again:

```bash
NETOPS_REPO_ROOT=$(git rev-parse --show-toplevel)
test -f "$NETOPS_REPO_ROOT/csrc/build_aclnn.sh"
rm -rf -- "$NETOPS_REPO_ROOT/csrc/build"

bash "$NETOPS_REPO_ROOT/csrc/build_aclnn.sh" \
  "$NETOPS_REPO_ROOT" \
  ascend310p3
```

Do not delete only `csrc/build/CMakeFiles`; a retained `build.ninja` still
references generated files below that directory and leaves the build tree
inconsistent. The complete `csrc/build` directory is generated and safe to
recreate after the guard above verifies the repository root.

Build and install the package in editable mode with the same target SoC:

```bash
cd "$NETOPS_REPO_ROOT"
export SOC_VERSION=ascend310p3
python -m pip install -v -e . --no-build-isolation
```

The extension is a package submodule. Load it as
`vllm_ascend.vllm_ascend_C`, not as the top-level module `vllm_ascend_C`:

```bash
python -c 'import vllm_ascend.vllm_ascend_C; print("extension import: OK")'
```

Run the Dispatcher and RMSNorm hardware smoke from the repository root:

```bash
python -m pytest -q \
  tests/e2e/nightly/310p/single_node/ops/singlecard_ops/test_netops_bringup.py
```

Record `git rev-parse HEAD` with the test result. A candidate may be pushed to
the fork branch for bring-up, but the OpenSpec change is complete only after
the clean-build evidence identifies the exact validated commit SHA. Do not
force-push a different commit over a SHA that is being validated.

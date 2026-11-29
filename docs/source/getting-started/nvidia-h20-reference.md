# NVIDIA H20 reference self-check

This diagnostic runs the dataset's existing test functions with the reference
implementation on **both** sides of the comparison. It checks the test and
runtime setup; it does **not** independently validate reference correctness or
measure kernel speedup. No model service or API key is needed.

H20-3e on the tested host reports CUDA compute capability 9.0. The existing
NVIDIA backend applies; no separate vendor backend is required. For a host
whose CUDA installation does not contain `/usr/local/cuda/lib64/libcublas.so.12`,
a CUDA 12 container can supply the expected library without changing the host.

The following example uses a locally available `vllm/vllm-openai:v0.12.0` image
with PyTorch 2.9 and CUDA 12.9 for ATen and cuBLAS only. It is **not** the
project's requested vLLM 0.13 baseline: use a separate compatible vLLM 0.13
environment for `--category vllm13`. Install pytest in an isolated directory
and mount it read-only; do not install into another user's running container.
Replace paths and GPU number as appropriate, and ensure the GPU is available.

```bash
# Run inside a compatible Python/CUDA environment, with this repo's src on PYTHONPATH.
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/path/to/pytest-deps:/path/to/KernelGenBench/src
python scripts/h20_reference_check.py --output /path/to/new-results \
  --category aten --category cublas --timeout 1800

# In the separate vLLM 0.13 environment, after the GPU becomes available:
python scripts/h20_reference_check.py --output /path/to/new-vllm-results \
  --category vllm13 --vllm-default-stream --timeout 1800
```

`--vllm-default-stream` is an explicit compatibility mode for the vLLM 0.13
reference self-check. Some upstream vLLM 0.13 kernels use the CUDA default stream
instead of PyTorch's current stream; without this option the checker uses its
original verifier stream and can expose that race. The option does **not** fix
vLLM's general non-default-stream correctness, and must be recorded with results.
The runner stores the selected stream mode in its result metadata.

Omit `--category` to select all 210 operators in an environment satisfying all
requirements, or use `--operator aten::erfc` for one operator. Output directories
must not already exist. The runner isolates each operator in a subprocess,
records full case results and tracebacks, and marks timeouts, setup errors, and
incomplete coverage explicitly. It stops starting new operators if output
storage falls below 5 GiB. The upstream tests also contain performance loops;
those loops still execute and the full run may take a long time. Ref-versus-ref
performance numbers are diagnostic noise and must not be presented as speedups.

## Explicit index-case exclusions

The H20 test set excludes two invalid-input cases at the user's request:
`aten::index` with an empty index list, and `aten::index_put_` with all indices
`None`. PyTorch 2.9 raised an internal assertion for these inputs on the tested
host. Removing the cases narrows error-handling coverage; it does not fix the
underlying PyTorch behavior. The remaining sets contain 29 `index` cases and
44 `index_put_` cases, including the too-many-indices and repeated-index tests.

## Optional SM90 AllSpark reference adapter

The stock vLLM 0.13 wheel does not contain the required SM90 AllSpark GEMM and
weight-repack kernels. A separately built, private extension can be enabled for
this benchmark without replacing vLLM's global operators. In a compatible
PyTorch 2.9.0 / CUDA 12.9 environment, obtain the official PyPI
`vllm-0.13.0.tar.gz` and run:

```bash
python scripts/build_h20_allspark.py --source-archive /path/to/vllm-0.13.0.tar.gz \
  --output /path/to/new-allspark-build
export KERNELGENBENCH_H20_ALLSPARK_LIBRARY=/path/to/new-allspark-build/build/kg_allspark_h20.so
python scripts/validate_h20_allspark.py
python scripts/h20_reference_check.py --output /path/to/new-allspark-results \
  --operator vllm13::allspark_w8a16_gemm --vllm-default-stream
```

The builder verifies the pinned official source SHA256, compiles only `sm_90`,
and stores the extension and build metadata under the new output directory.
The adapter checks device capability and is opt-in; without the environment
variable the original vLLM baseline remains unchanged. It uses an isolated
operator namespace and per-invocation workspace. This is a benchmark reference
adapter, not a modification to a running vLLM installation; validate your own
hardware and runtime versions before use.

For a Docker container exposing only physical GPU 6, CUDA typically sees that
device as `cuda:0`; pass `--gpus device=6` to Docker and set
`CUDA_VISIBLE_DEVICES=0` inside. Avoid overlapping other workloads. Keep the
test container network disabled and do not expose a vLLM service: old vLLM
versions are used solely for reproducing the benchmark baseline.

## Agent evaluation on H20

For a mixed-namespace run, keep the fully qualified operator names in prompts,
workspaces, generated filenames and verification requests (for example,
`vllm13__rms_norm.py` and `cublas__cublasSaxpy_v2.py`). `--op` accepts a
fully qualified name, a `namespace__name` stem, or a bare name. A bare name
may select more than one namespace; use the fully qualified form to avoid that.
Older runs using bare filenames must be copied to a new run with the correct
namespace before verification; do not infer the namespace from an ambiguous file.

`agent_bench/verify.py` and `agent_bench/tools/verify_single.py` default
`OPENBLAS_NUM_THREADS` to 1 when it is unset. This prevents each spawned worker
from trying to create dozens of BLAS threads in a process-limited container;
explicit environment settings take precedence. Tune CPU thread and process
limits for larger parallel runs. The default does not address CUDA stream
compatibility or replace isolation for generated code.

Check the per-operator case counts and failures in `results.json` and the
verification reports. A reference self-check and a model-generated candidate
verification answer different questions. Avoid treating speedup measurements
from overlapping jobs as reliable performance comparisons.

The API-based `scripts/generate_kernel_and_verify.py` may generate concurrently.
It associates returned code and verification results by operator identity, so
completion order does not determine filenames. Missing generation results are
reported as failures; duplicate or unexpected identities are rejected. When
resuming a round, verification is skipped only for operators with an existing
report. Review generation and verification summaries before interpreting a run.

When `CUDA_VISIBLE_DEVICES` is already set, multi-device verification selects
from that list instead of replacing it with unmasked host ordinals. The requested
`--device-count` must not exceed the number of visible devices. GPU sharing and
availability should still be checked before running.

## H20 prompts and paper protocol

The 210 KernelGenBench prompts use the repository's original namespace-specific
ATen, vLLM and cuBLAS templates. The ATen fields contain runtime schemas,
overloads, implementation names and available PyTorch docstrings. The vLLM
and cuBLAS fields contain the benchmark's Python baseline wrapper, signature
and interface metadata. The generator fails when required fields cannot be
loaded, rather than silently inserting documentation placeholders. It does not
insert accuracy test functions, vLLM's internal `_custom_ops` wrapper, native
schemas or production CUDA/C++ kernel implementations into model prompts.

The `normal_cc` method reads the committed complete prompts from
`agent_bench/fixed_prompts/KernelGenBench`; it does not regenerate them at run
time. It only binds the assigned GPU and verifier location. Other methods using
the generated base prompts require a manifest binding those files to their
source and runtime versions. A full run requires the exact 210-operator inventory.

For the H20 environment described above, one possible full regeneration is:

```bash
docker run --rm --network none --gpus device=1 --entrypoint python3 \
  -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/vllm13:/deps:/workspace/src \
  -v /data/KernelGenBench:/workspace \
  -v /data/KernelGenBench-h20-vllm013-20261128:/vllm13:ro \
  -v /data/KernelGenBench-h20-pytest-20261128:/deps:ro \
  vllm/vllm-openai:v0.12.0 /workspace/agent_bench/generate_prompts.py \
  --dataset KernelGenBench --force
```

Select an available GPU and verify shared resources first. `--force` replaces
existing generated prompts; make a backup before using it if local edits matter.
For a subset, use `--op` with full operator names and a separate `--output-dir`.
The GPU ID in each generated base file is the generator default; agent methods
bind it to the assigned GPU and reject unresolved template variables before launch.
Original template examples and illustrative ellipses remain unchanged.

The prompts follow the source-information boundaries described in the paper;
this alone does not reproduce the paper's full hardware, software, workload,
verification or agent configuration. Some semantics and conditional mutations
are not explicit in the exposed wrapper and require offline inspection of the
fixed framework sources and targeted tests; do not add those test functions or
production kernels to a prompt intended to follow this protocol.

## Reliable concurrent agent evaluation

The agent launcher defaults to `agent.temp_isolation: bwrap` and checks that
bubblewrap can create the required namespaces before launching tasks. Each
task receives its own directory mounted at `/tmp`, so even literal paths such
as `/tmp/kernel.py` are not shared; the assigned CUDA device nodes remain
available. This is collision isolation, not a security sandbox: other files
remain accessible according to the surrounding user's and container's
permissions. `agent.bwrap_bin` may specify the executable. Explicit
`agent.temp_isolation: none` disables the protection and logs a warning.

On the H20 Docker image used here, bubblewrap also needs its executable
mounted and user/mount namespaces permitted. The configuration tested for this
image is `-v /usr/bin/bwrap:/usr/bin/bwrap:ro --security-opt
seccomp=unconfined --security-opt apparmor=unconfined`. These settings relax
container restrictions; use an appropriately restricted environment and never
expose credentials or unrelated sensitive mounts to generated code. A failed
preflight aborts before starting any tasks. Existing containers are not changed.

The single and batch verifiers select the test module for each qualified
operator; unrelated vLLM or cuBLAS test modules are not imported. An import
failure is reported as `test_initialization`, and a zero-test result is kept
separate from a tested correctness failure. `pass_rate_verified` uses the
verified-submission denominator; `overall_pass_rate` uses the recorded task
scope, including missing submissions. The overall score is withheld if the run
is incomplete or has unreported results, infrastructure failures or zero-test
outcomes requiring review.

When an agent times out, `kernel.py` from its stopped workspace, if present,
is copied into `timeout_candidates/` with a SHA-256 hash and metadata. It is
diagnostic evidence, not an entry in `kernels/` and not a passing result. A
previous run can be independently examined with
`agent_bench/tools/reverify_timeout_candidates.py --source-run <run-dir>
--output <new-dir> --devices 0,1`; the tool reads the source run, snapshots
timed-out candidates, and writes a separate report without altering its score.
The snapshot is the file at collection time, not proof that the same bytes
passed an earlier self-test.

The paper's main configuration uses 30 minutes per operator and exclusive
device assignment. Runs with a user-selected four-hour limit or shared GPUs
must be reported as different experimental settings; shared-device timings
should not be compared as controlled speedups.

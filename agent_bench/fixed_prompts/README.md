# Frozen KernelGenBench Claude Code prompts

`KernelGenBench/` contains the 210 complete `normal_cc` prompts reviewed on H20.
These files are identical on the `a100` and `h20` branches. They use the
repository templates and the source-information boundary described in the
KernelGenBench paper; no accuracy test function or production kernel source was
added to the prompts.

For a `KernelGenBench*` run, `normal_cc` is the default method; `agent_bench/run.py`
selects this directory directly. Explicit `--method normal_cc` does the same. The method reads the complete file instead of
building a prompt from a template. At launch it substitutes only the assigned
CUDA device and the current checkout's `verify_single.py` path; the operator
specification, examples and workflow text remain as committed. The checked-in
files use GPU 2 and the H20 path as the reviewed examples.

The 210 prompts were captured from the H20 environment (PyTorch 2.9.0+cu129,
vLLM 0.13.0). The vLLM baseline wrappers for `allspark_w8a16_gemm` and
`cp_gather_indexer_k_quant_cache` differ between the H20 and A100 branch source
at the time of capture; these frozen prompts intentionally remain identical,
as requested, rather than silently changing across branches. In particular the
AllSpark prompt shows H20's conditional adapter while the A100 baseline does
not. Consult the branch source when interpreting those two tasks.

These frozen prompts do not establish that H20 or A100 reproduces the paper's
entire software, hardware, verification or agent configuration. Other methods
and datasets retain their existing prompt selection.

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# Triton Kernel Implementation Task (vLLM)

You need to implement a Triton kernel for a vLLM baseline function.

## Task Information

- **Operator**: moe_lora_align_block_size
- **Full Name**: vllm13::moe_lora_align_block_size
- **GPU ID**: 2

## Environment

- All GPU commands must be prefixed with `CUDA_VISIBLE_DEVICES=2`
- Python path: `python`

## Baseline Function

The following is the vLLM baseline function you need to reimplement using Triton:

```python
def moe_lora_align_block_size(
    topk_ids: torch.Tensor,
    token_lora_mapping: torch.Tensor,
    num_experts: int,
    block_size: int,
    max_loras: int,
    max_num_tokens_padded: int,
    max_num_m_blocks: int,
    sorted_token_ids: torch.Tensor,
    experts_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    adapter_enabled: torch.Tensor,
    lora_ids: torch.Tensor,
    expert_map: "torch.Tensor | None" = None
) -> None:
    _custom_ops.moe_lora_align_block_size(
        topk_ids, token_lora_mapping, num_experts, block_size,
        max_loras, max_num_tokens_padded, max_num_m_blocks,
        sorted_token_ids, experts_ids, num_tokens_post_pad,
        adapter_enabled, lora_ids, expert_map
    )

```

### Function Signatures

- `moe_lora_align_block_size`: `moe_lora_align_block_size(topk_ids: torch.Tensor, token_lora_mapping: torch.Tensor, num_experts: int, block_size: int, max_loras: int, max_num_tokens_padded: int, max_num_m_blocks: int, sorted_token_ids: torch.Tensor, experts_ids: torch.Tensor, num_tokens_post_pad: torch.Tensor, adapter_enabled: torch.Tensor, lora_ids: torch.Tensor, expert_map: 'torch.Tensor | None' = None) -> None`

### Input/Output Arguments

  - `topk_ids`: <class 'torch.Tensor'>
  - `token_lora_mapping`: <class 'torch.Tensor'>
  - `num_experts`: <class 'int'>
  - `block_size`: <class 'int'>
  - `max_loras`: <class 'int'>
  - `max_num_tokens_padded`: <class 'int'>
  - `max_num_m_blocks`: <class 'int'>
  - `sorted_token_ids`: <class 'torch.Tensor'>
  - `experts_ids`: <class 'torch.Tensor'>
  - `num_tokens_post_pad`: <class 'torch.Tensor'>
  - `adapter_enabled`: <class 'torch.Tensor'>
  - `lora_ids`: <class 'torch.Tensor'>
  - `expert_map`: torch.Tensor | None

## Implementation Requirements

### 1. Code Structure

Your implementation must include:
1. **Triton kernel function**: core computation logic decorated with `@triton.jit`
2. **Python wrapper function**: with the **exact same signature** as the baseline (function name, parameter names, parameter order must match)

### 2. Key Requirements

- Wrapper function signature must **exactly match** the baseline, otherwise tests will fail
- For float16/bfloat16 inputs, accumulate internally in float32
- Handle boundary conditions and edge cases correctly
- Respect in-place operations: if the baseline modifies input arguments (e.g. `out.copy_(...)`), your implementation must do the same

### 3. Test Environment

Your implementation will be tested as follows:
```python
# Baseline
from kernelgenbench.dataset.baseline.vllm13.moe_lora_align_block_size import moe_lora_align_block_size as baseline_fn
ref_out = baseline_fn(...)

# Your Triton implementation
act_out = your_moe_lora_align_block_size(...)

# Accuracy verification
assert_close(act_out, ref_out, dtype)
```

## Example

Below is the `rms_norm` baseline function and its corresponding Triton implementation:

**vLLM baseline function:**
```python
def rms_norm_baseline(out, input, weight, epsilon):
    '''RMS normalization'''
    variance = input.pow(2).mean(-1, keepdim=True)
    input_normalized = input * torch.rsqrt(variance + epsilon)
    out.copy_(input_normalized * weight)
```

**Triton kernel implementation:**
```python
import torch
import triton
import triton.language as tl

@triton.jit
def _rms_norm_kernel(
    output_ptr, input_ptr, weight_ptr,
    n_cols, epsilon,
    BLOCK_SIZE: tl.constexpr
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    input_ptrs = input_ptr + row_idx * n_cols + col_offsets
    input_row = tl.load(input_ptrs, mask=mask, other=0.0)

    variance = tl.sum(input_row * input_row, axis=0) / n_cols
    rstd = 1 / tl.sqrt(variance + epsilon)

    weight = tl.load(weight_ptr + col_offsets, mask=mask, other=0.0)
    output = input_row * rstd * weight

    output_ptrs = output_ptr + row_idx * n_cols + col_offsets
    tl.store(output_ptrs, output, mask=mask)

# Wrapper function with EXACT SAME signature as baseline
def rms_norm_baseline(out, input, weight, epsilon):
    n_rows, n_cols = input.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    grid = (n_rows,)
    _rms_norm_kernel[grid](out, input, weight, n_cols, epsilon, BLOCK_SIZE=BLOCK_SIZE)
```

## IMPORTANT - No Cheating

- You MUST implement the algorithm using Triton kernels (`@triton.jit`)
- Do NOT call the baseline function directly
- Do NOT import or use `vllm._custom_ops`, `_custom_ops`, or any CUDA C++ extensions
- Do NOT use `torch.ops` to call the original operator
- Your implementation must be a pure Triton kernel solution

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

## Verification Tool

Use the following command to verify your implementation:

```bash
CUDA_VISIBLE_DEVICES=2 python /data/KernelGenBench/agent_bench/tools/verify_single.py --code kernel.py --op vllm13::moe_lora_align_block_size --dataset KernelGenBench --output-json
```

The verification result is output as JSON containing:
- `passed`: whether verification passed
- `total_tests`: total number of tests
- `passed_tests`: number of tests passed
- `error`: error message (if any)

## Workflow

Follow this process:

1. **Write initial implementation**: implement the Triton kernel based on the operator spec, save to `kernel.py`
2. **Run verification**: check correctness using the verification command above
3. **Analyze errors**: if verification fails, read the error message carefully
4. **Fix the code**: update `kernel.py` based on the errors
5. **Re-verify**: run verification again until it passes or you have exhausted your best effort

**Important**:
- Re-verify after every change
- Handle edge cases (empty tensors, different dtypes, etc.)

## Performance Optimization

After passing all correctness tests, optimize kernel performance:

- Tune hyperparameters such as `BLOCK_SIZE`
- Reduce unnecessary memory accesses and data copies
- Use Triton auto-tuning (`@triton.autotune`)
- For float16/bfloat16 inputs, leverage low-precision computation while maintaining accuracy
- Avoid unnecessary `.contiguous()` calls
- Fuse multiple kernel calls into one where possible

Re-run verification after optimization to ensure correctness is preserved.

## Output Requirements

**After optimization**, output your final code at the end of your reply:

```python
import torch
import triton
import triton.language as tl

# Your final implementation...
```

Ensure the code block is complete and runnable, including all necessary imports and function definitions.

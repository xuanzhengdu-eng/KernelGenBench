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

# Triton Kernel Implementation Task

You need to implement a Triton kernel for a PyTorch operator.

## Task Information

- **Operator**: sort
- **Full Name**: aten::sort
- **GPU ID**: 2

## Environment

- All GPU commands must be prefixed with `CUDA_VISIBLE_DEVICES=2`
- Python path: `python`

## Operator Specification

### Function Signatures

- `sort`: aten::sort(Tensor self, int dim=-1, bool descending=False) -> (Tensor values, Tensor indices)
- `sort.stable`: aten::sort.stable(Tensor self, *, bool? stable, int dim=-1, bool descending=False) -> (Tensor values, Tensor indices)
- `sort.values_stable`: aten::sort.values_stable(Tensor self, *, bool? stable, int dim=-1, bool descending=False, Tensor(a!) values, Tensor(b!) indices) -> (Tensor(a!) values, Tensor(b!) indices)
- `sort.values`: aten::sort.values(Tensor self, int dim=-1, bool descending=False, *, Tensor(a!) values, Tensor(b!) indices) -> (Tensor(a!) values, Tensor(b!) indices)
- `sort.dimname`: aten::sort.dimname(Tensor self, str dim, bool descending=False) -> (Tensor values, Tensor indices)
- `sort.dimname_values`: aten::sort.dimname_values(Tensor self, str dim, bool descending=False, *, Tensor(a!) values, Tensor(b!) indices) -> (Tensor(a!) values, Tensor(b!) indices)
- `sort.dimname_stable`: aten::sort.dimname_stable(Tensor self, *, bool? stable, str dim, bool descending=False) -> (Tensor values, Tensor indices)
- `sort.dimname_values_stable`: aten::sort.dimname_values_stable(Tensor self, *, bool? stable, str dim, bool descending=False, Tensor(a!) values, Tensor(b!) indices) -> (Tensor(a!) values, Tensor(b!) indices)
- `sort.int`: aten::sort.int(int[](a!) self, bool reverse=False) -> ()
- `sort.float`: aten::sort.float(float[](a!) self, bool reverse=False) -> ()
- `sort.Tensor`: aten::sort.Tensor(Tensor[](a!) self, bool reverse=False) -> ()
- `sort.bool`: aten::sort.bool(bool[](a!) self, bool reverse=False) -> ()
- `sort.str`: aten::sort.str(str[](a!) self, bool reverse=False) -> ()
- `sort.any`: aten::sort.any(t[](a!) self, bool reverse=False) -> ()

### Interfaces to Implement

- `sort` (autograd: disable)
- `sort.stable` (autograd: disable)
- `sort.values_stable` (autograd: disable)
- `sort.values` (autograd: disable)
- `sort.dimname` (autograd: disable)
- `sort.dimname_values` (autograd: disable)
- `sort.dimname_stable` (autograd: disable)
- `sort.dimname_values_stable` (autograd: disable)
- `sort.int` (autograd: disable)
- `sort.float` (autograd: disable)
- `sort.Tensor` (autograd: disable)
- `sort.bool` (autograd: disable)
- `sort.str` (autograd: disable)
- `sort.any` (autograd: disable)

### Input/Output Arguments

```
aten::sort(Tensor self, int dim=-1, bool descending=False) -> (Tensor values, Tensor indices)
```

sort(input, dim=-1, descending=False, *, stable=False, out=None) -> (Tensor, LongTensor)

Sorts the elements of the :attr:`input` tensor along a given dimension
in ascending order by value.

If :attr:`dim` is not given, the last dimension of the `input` is chosen.

If :attr:`descending` is ``True`` then the elements are sorted in descending
order by value.

If :attr:`stable` is ``True`` then the sorting routine becomes stable, preserving
the order of equivalent elements.

A namedtuple of (values, indices) is returned, where the `values` are the
sorted values and `indices` are the indices of the elements in the original
`input` tensor.

Args:
    input (Tensor): the input tensor.
    dim (int, optional): the dimension to sort along
    descending (bool, optional): controls the sorting order (ascending or descending)

Keyword args:
    stable (bool, optional): makes the sorting routine stable, which guarantees that the order
        of equivalent elements is preserved.
    out (tuple, optional): the output tuple of (`Tensor`, `LongTensor`) that can
        be optionally given to be used as output buffers

Example::

    >>> x = torch.randn(3, 4)
    >>> sorted, indices = torch.sort(x)
    >>> sorted
    tensor([[-0.2162,  0.0608,  0.6719,  2.3332],
            [-0.5793,  0.0061,  0.6058,  0.9497],
            [-0.5071,  0.3343,  0.9553,  1.0960]])
    >>> indices
    tensor([[ 1,  0,  2,  3],
            [ 3,  1,  0,  2],
            [ 0,  3,  1,  2]])

    >>> sorted, indices = torch.sort(x, 0)
    >>> sorted
    tensor([[-0.5071, -0.2162,  0.6719, -0.5793],
            [ 0.0608,  0.0061,  0.9497,  0.3343],
            [ 0.6058,  0.9553,  1.0960,  2.3332]])
    >>> indices
    tensor([[ 2,  0,  0,  1],
            [ 0,  1,  1,  2],
            [ 1,  2,  2,  0]])
    >>> x = torch.tensor([0, 1] * 9)
    >>> x.sort()
    torch.return_types.sort(
        values=tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        indices=tensor([ 2, 16,  4,  6, 14,  8,  0, 10, 12,  9, 17, 15, 13, 11,  7,  5,  3,  1]))
    >>> x.sort(stable=True)
    torch.return_types.sort(
        values=tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
        indices=tensor([ 0,  2,  4,  6,  8, 10, 12, 14, 16,  1,  3,  5,  7,  9, 11, 13, 15, 17]))

## Implementation Requirements

### 1. Code Structure

Your implementation must include:
1. **Triton kernel function**: core computation logic decorated with `@triton.jit`
2. **Python wrapper functions**: one for each ATen interface variant

### 2. Key Requirements

**Must handle:**
- **Broadcasting**: support inputs with different shapes following PyTorch broadcast semantics
- **Non-contiguous tensors**: do not assume inputs are contiguous, use correct stride calculations
- **All overload variants**: implement every listed interface variant

**Naming convention:**
- Wrapper function names must match ATen operator names
- Replace `.` with `_` (e.g. `add.Tensor` → `add_Tensor`)

### 3. Precision Requirements

- For float16/bfloat16 inputs, accumulate internally in float32
- Use `allow_tf32=False` for matrix operations to maintain precision

## Example

Implementation example for the `add` operator:

```python
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y

    tl.store(output_ptr + offsets, output, mask=mask)


def add_Tensor(self: torch.Tensor, other: torch.Tensor, alpha: float = 1) -> torch.Tensor:
    """Implements aten::add.Tensor"""
    # Handle broadcasting
    self, other = torch.broadcast_tensors(self, other)
    # Ensure contiguity
    self = self.contiguous()
    other = other.contiguous()

    output = torch.empty_like(self)
    n_elements = output.numel()

    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

    # Handle alpha
    if alpha != 1:
        other = other * alpha

    add_kernel[grid](self, other, output, n_elements, BLOCK_SIZE=1024)

    return output


def add_Scalar(self: torch.Tensor, other: float, alpha: float = 1) -> torch.Tensor:
    """Implements aten::add.Scalar"""
    return add_Tensor(self, torch.full_like(self, other), alpha)


def add_out(self: torch.Tensor, other: torch.Tensor, alpha: float = 1, *, out: torch.Tensor) -> torch.Tensor:
    """Implements aten::add.out"""
    result = add_Tensor(self, other, alpha)
    out.copy_(result)
    return out
```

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
CUDA_VISIBLE_DEVICES=2 python /data/KernelGenBench/agent_bench/tools/verify_single.py --code kernel.py --op aten::sort --dataset KernelGenBench --output-json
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

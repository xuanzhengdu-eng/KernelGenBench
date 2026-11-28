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

- **Operator**: empty_strided
- **Full Name**: aten::empty_strided
- **GPU ID**: 2

## Environment

- All GPU commands must be prefixed with `CUDA_VISIBLE_DEVICES=2`
- Python path: `python`

## Operator Specification

### Function Signatures

- `empty_strided`: aten::empty_strided(SymInt[] size, SymInt[] stride, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
- `empty_strided.out`: aten::empty_strided.out(SymInt[] size, SymInt[] stride, *, Tensor(a!) out) -> Tensor(a!)

### Interfaces to Implement

- `empty_strided` (autograd: disable)
- `empty_strided.out` (autograd: disable)

### Input/Output Arguments

```
aten::empty_strided(SymInt[] size, SymInt[] stride, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
```

empty_strided(size, stride, *, dtype=None, layout=None, device=None, requires_grad=False, pin_memory=False) -> Tensor

Creates a tensor with the specified :attr:`size` and :attr:`stride` and filled with undefined data.

.. warning::
    If the constructed tensor is "overlapped" (with multiple indices referring to the same element
    in memory) its behavior is undefined.

.. note::
    If :func:`torch.use_deterministic_algorithms()` and
    :attr:`torch.utils.deterministic.fill_uninitialized_memory` are both set to
    ``True``, the output tensor is initialized to prevent any possible
    nondeterministic behavior from using the data as an input to an operation.
    Floating point and complex tensors are filled with NaN, and integer tensors
    are filled with the maximum value.

Args:
    size (tuple of int): the shape of the output tensor
    stride (tuple of int): the strides of the output tensor

Keyword args:
    dtype (:class:`torch.dtype`, optional): the desired data type of returned tensor.
        Default: if ``None``, uses a global default (see :func:`torch.set_default_dtype`).
    layout (:class:`torch.layout`, optional): the desired layout of returned Tensor.
        Default: ``torch.strided``.
    device (:class:`torch.device`, optional): the desired device of returned tensor.
        Default: if ``None``, uses the current device for the default tensor type
        (see :func:`torch.set_default_device`). :attr:`device` will be the CPU
        for CPU tensor types and the current CUDA device for CUDA tensor types.
    requires_grad (bool, optional): If autograd should record operations on the
        returned tensor. Default: ``False``.
    pin_memory (bool, optional): If set, returned tensor would be allocated in
        the pinned memory. Works only for CPU tensors. Default: ``False``.

Example::

    >>> a = torch.empty_strided((2, 3), (1, 2))
    >>> a
    tensor([[8.9683e-44, 4.4842e-44, 5.1239e+07],
            [0.0000e+00, 0.0000e+00, 3.0705e-41]])
    >>> a.stride()
    (1, 2)
    >>> a.size()
    torch.Size([2, 3])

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
CUDA_VISIBLE_DEVICES=2 python /data/KernelGenBench/agent_bench/tools/verify_single.py --code kernel.py --op aten::empty_strided --dataset KernelGenBench --output-json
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

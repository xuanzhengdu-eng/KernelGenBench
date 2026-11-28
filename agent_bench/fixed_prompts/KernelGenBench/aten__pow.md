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

- **Operator**: pow
- **Full Name**: aten::pow
- **GPU ID**: 2

## Environment

- All GPU commands must be prefixed with `CUDA_VISIBLE_DEVICES=2`
- Python path: `python`

## Operator Specification

### Function Signatures

- `pow.Tensor_Tensor`: aten::pow.Tensor_Tensor(Tensor self, Tensor exponent) -> Tensor
- `pow.Tensor_Scalar`: aten::pow.Tensor_Scalar(Tensor self, Scalar exponent) -> Tensor
- `pow.Scalar`: aten::pow.Scalar(Scalar self, Tensor exponent) -> Tensor
- `pow.Scalar_out`: aten::pow.Scalar_out(Scalar self, Tensor exponent, *, Tensor(a!) out) -> Tensor(a!)
- `pow.Tensor_Scalar_out`: aten::pow.Tensor_Scalar_out(Tensor self, Scalar exponent, *, Tensor(a!) out) -> Tensor(a!)
- `pow.Tensor_Tensor_out`: aten::pow.Tensor_Tensor_out(Tensor self, Tensor exponent, *, Tensor(a!) out) -> Tensor(a!)
- `pow.int`: aten::pow.int(int a, int b) -> float
- `pow.complex`: aten::pow.complex(complex a, complex b) -> complex
- `pow.float`: aten::pow.float(float a, float b) -> float
- `pow.int_float`: aten::pow.int_float(int a, float b) -> float
- `pow.float_int`: aten::pow.float_int(float a, int b) -> float
- `pow.float_complex`: aten::pow.float_complex(float a, complex b) -> complex
- `pow.complex_float`: aten::pow.complex_float(complex a, float b) -> complex
- `pow.Scalar_Scalar`: aten::pow.Scalar_Scalar(Scalar a, Scalar b) -> float
- `pow.int_to_int`: aten::pow.int_to_int(int a, int b) -> int

### Interfaces to Implement

- `pow.Tensor_Tensor` (autograd: disable)
- `pow.Tensor_Scalar` (autograd: disable)
- `pow.Scalar` (autograd: disable)
- `pow.Scalar_out` (autograd: disable)
- `pow.Tensor_Scalar_out` (autograd: disable)
- `pow.Tensor_Tensor_out` (autograd: disable)
- `pow.int` (autograd: disable)
- `pow.complex` (autograd: disable)
- `pow.float` (autograd: disable)
- `pow.int_float` (autograd: disable)
- `pow.float_int` (autograd: disable)
- `pow.float_complex` (autograd: disable)
- `pow.complex_float` (autograd: disable)
- `pow.Scalar_Scalar` (autograd: disable)
- `pow.int_to_int` (autograd: disable)

### Input/Output Arguments

```
aten::pow.Tensor_Tensor(Tensor self, Tensor exponent) -> Tensor
```

pow(input, exponent, *, out=None) -> Tensor

Takes the power of each element in :attr:`input` with :attr:`exponent` and
returns a tensor with the result.

:attr:`exponent` can be either a single ``float`` number or a `Tensor`
with the same number of elements as :attr:`input`.

When :attr:`exponent` is a scalar value, the operation applied is:

.. math::
    \text{out}_i = x_i ^ \text{exponent}

When :attr:`exponent` is a tensor, the operation applied is:

.. math::
    \text{out}_i = x_i ^ {\text{exponent}_i}

When :attr:`exponent` is a tensor, the shapes of :attr:`input`
and :attr:`exponent` must be :ref:`broadcastable <broadcasting-semantics>`.

Args:
    input (Tensor): the input tensor.
    exponent (float or tensor): the exponent value

Keyword args:
    out (Tensor, optional): the output tensor.

Example::

    >>> a = torch.randn(4)
    >>> a
    tensor([ 0.4331,  1.2475,  0.6834, -0.2791])
    >>> torch.pow(a, 2)
    tensor([ 0.1875,  1.5561,  0.4670,  0.0779])
    >>> exp = torch.arange(1., 5.)

    >>> a = torch.arange(1., 5.)
    >>> a
    tensor([ 1.,  2.,  3.,  4.])
    >>> exp
    tensor([ 1.,  2.,  3.,  4.])
    >>> torch.pow(a, exp)
    tensor([   1.,    4.,   27.,  256.])

.. function:: pow(self, exponent, *, out=None) -> Tensor
   :noindex:

:attr:`self` is a scalar ``float`` value, and :attr:`exponent` is a tensor.
The returned tensor :attr:`out` is of the same shape as :attr:`exponent`

The operation applied is:

.. math::
    \text{out}_i = \text{self} ^ {\text{exponent}_i}

Args:
    self (float): the scalar base value for the power operation
    exponent (Tensor): the exponent tensor

Keyword args:
    out (Tensor, optional): the output tensor.

Example::

    >>> exp = torch.arange(1., 5.)
    >>> base = 2
    >>> torch.pow(base, exp)
    tensor([  2.,   4.,   8.,  16.])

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
CUDA_VISIBLE_DEVICES=2 python /data/KernelGenBench/agent_bench/tools/verify_single.py --code kernel.py --op aten::pow --dataset KernelGenBench --output-json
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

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

# Triton Kernel Implementation Task (cuBLAS)

You need to implement a Triton kernel for a cuBLAS baseline function.

## Task Information

- **Operator**: cublasCgemm_v2
- **Full Name**: cublas::cublasCgemm_v2
- **GPU ID**: 2

## Environment

- All GPU commands must be prefixed with `CUDA_VISIBLE_DEVICES=2`
- Python path: `python`

## Baseline Function

The following is the cuBLAS baseline function (calling cuBLAS C API via ctypes) you need to reimplement using Triton:

```python
def cublasCgemm_v2(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc):
    '''ctypes cuBLAS C API baseline for cublasCgemm_v2
    NOTE: cublasCgemm_v2 returns status 1 on driver 470 + cuBLAS 12.4.
    Fall back to torch complex matmul with equivalent column-major semantics.
    '''
    # Map transa/transb if strings
    if isinstance(transa, str):
        ta = transa.upper()
        transa = 0 if ta == 'N' else (1 if ta == 'T' else 2)
    if isinstance(transb, str):
        tb = transb.upper()
        transb = 0 if tb == 'N' else (1 if tb == 'T' else 2)

    # cuBLAS stores column-major: A is lda×k contiguous block viewed as m×k
    # In torch (row-major), the same memory is a k×lda or lda×k tensor.
    # We interpret A as column-major m×k with leading dim lda.
    # torch.as_strided to get the m×k view in column-major:
    #   element (i,j) is at offset i + j*lda
    dtype = torch.complex64

    A_cm = torch.as_strided(A.view(-1), (m, k) if transa == 0 else (k, m), (1, lda))
    B_cm = torch.as_strided(B.view(-1), (k, n) if transb == 0 else (n, k), (1, ldb))
    C_cm = torch.as_strided(C.view(-1), (m, n), (1, ldc))

    # Apply transpose/conjugate ops
    if transa == 0:    # N
        opA = A_cm
    elif transa == 1:  # T
        opA = A_cm.T
    else:              # C (conjugate transpose)
        opA = A_cm.T.conj()

    if transb == 0:
        opB = B_cm
    elif transb == 1:
        opB = B_cm.T
    else:
        opB = B_cm.T.conj()

    alpha_t = torch.tensor(alpha, dtype=dtype, device=A.device) if not isinstance(alpha, torch.Tensor) else alpha
    beta_t = torch.tensor(beta, dtype=dtype, device=A.device) if not isinstance(beta, torch.Tensor) else beta

    # C = alpha * opA @ opB + beta * C
    result = alpha_t * (opA @ opB) + beta_t * C_cm
    C_cm.copy_(result)

    return C

```

### Function Signatures

- `cublasCgemm_v2`: `cublasCgemm_v2(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)`

### Input/Output Arguments

  - `transa`
  - `transb`
  - `m`
  - `n`
  - `k`
  - `alpha`
  - `A`
  - `lda`
  - `B`
  - `ldb`
  - `beta`
  - `C`
  - `ldc`

**Description**: ctypes cuBLAS C API baseline for cublasCgemm_v2
NOTE: cublasCgemm_v2 returns status 1 on driver 470 + cuBLAS 12.4.
Fall back to torch complex matmul with equivalent column-major semantics.

## Implementation Requirements

### 1. Code Structure

Your implementation must include:
1. **Triton kernel function**: core computation logic decorated with `@triton.jit`
2. **Python wrapper function**: with the **exact same signature** as the baseline (function name, parameter names, parameter order must match)

### 2. Key Requirements

- Wrapper function signature must **exactly match** the baseline, otherwise tests will fail
- For float16/bfloat16 inputs, accumulate internally in float32
- Use `allow_tf32=False` for matrix operations to maintain precision
- Handle BLAS parameters correctly (e.g. `incx`, `incy`, `lda`, `ldb`, `ldc`, `trans`, etc.)
- Note cuBLAS column-major storage convention

### 3. Test Environment

Your implementation will be tested as follows:
```python
# Baseline (cuBLAS C API wrapper)
from kernelgenbench.dataset.baseline.cublas.cublasCgemm_v2 import cublasCgemm_v2 as baseline_fn
ref_out = baseline_fn(...)

# Your Triton implementation
act_out = your_cublasCgemm_v2(...)

# Accuracy verification
assert_close(act_out, ref_out, dtype)
```

## Example

Below is the `saxpy` baseline function and its corresponding Triton implementation:

**cuBLAS baseline function:**
```python
def saxpy(n, alpha, x, incx, y, incy):
    '''SAXPY: y = alpha * x + y'''
    cublasSaxpy_v2(handle, n, alpha, x, incx, y, incy)
```

**Triton kernel implementation:**
```python
import torch
import triton
import triton.language as tl

@triton.jit
def saxpy_kernel(n, alpha, x_ptr, incx, y_ptr, incy, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n

    x_idx = offsets * incx
    y_idx = offsets * incy

    x = tl.load(x_ptr + x_idx, mask=mask)
    y = tl.load(y_ptr + y_idx, mask=mask)

    result = alpha * x + y
    tl.store(y_ptr + y_idx, result, mask=mask)

def saxpy(n, alpha, x, incx, y, incy):
    grid = lambda meta: (triton.cdiv(n, meta['BLOCK_SIZE']),)
    saxpy_kernel[grid](n, alpha, x, incx, y, incy, BLOCK_SIZE=1024)
    return y
```

## IMPORTANT - No Cheating

- You MUST implement the algorithm using Triton kernels (`@triton.jit`)
- Do NOT call the baseline function or cuBLAS C API directly
- Do NOT use ctypes to call cuBLAS functions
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
CUDA_VISIBLE_DEVICES=2 python /data/KernelGenBench/agent_bench/tools/verify_single.py --code kernel.py --op cublas::cublasCgemm_v2 --dataset KernelGenBench --output-json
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

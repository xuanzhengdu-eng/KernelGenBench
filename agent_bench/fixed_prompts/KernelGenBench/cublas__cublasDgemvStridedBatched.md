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

- **Operator**: cublasDgemvStridedBatched
- **Full Name**: cublas::cublasDgemvStridedBatched
- **GPU ID**: 2

## Environment

- All GPU commands must be prefixed with `CUDA_VISIBLE_DEVICES=2`
- Python path: `python`

## Baseline Function

The following is the cuBLAS baseline function (calling cuBLAS C API via ctypes) you need to reimplement using Triton:

```python
def cublasDgemvStridedBatched(trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount):
    '''ctypes cuBLAS C API baseline for cublasDgemvStridedBatched'''
    handle = get_or_create_handle()
    func = _get_cublas_func()

    # Convert string trans to int if needed (N->0, T->1)
    if isinstance(trans, str):
        trans = 0 if trans == 'N' else 1
    trans = map_op(trans)

    # Convert tensors to GPU pointers (void*) and cast to typed pointers
    A_ptr = ctypes.c_void_p(A.data_ptr())
    x_ptr = ctypes.c_void_p(x.data_ptr())
    y_ptr = ctypes.c_void_p(y.data_ptr())

    A_typed = ctypes.cast(A_ptr, ctypes.POINTER(ctypes.c_double))
    x_typed = ctypes.cast(x_ptr, ctypes.POINTER(ctypes.c_double))
    y_typed = ctypes.cast(y_ptr, ctypes.POINTER(ctypes.c_double))

    # Get cached scalar GPU tensors
    alpha_gpu = _get_scalar_gpu('alpha', float(alpha), torch.float64)
    beta_gpu = _get_scalar_gpu('beta', float(beta), torch.float64)
    alpha_ptr = ctypes.c_void_p(alpha_gpu.data_ptr())
    beta_ptr = ctypes.c_void_p(beta_gpu.data_ptr())
    alpha_typed = ctypes.cast(alpha_ptr, ctypes.POINTER(ctypes.c_double))
    beta_typed = ctypes.cast(beta_ptr, ctypes.POINTER(ctypes.c_double))

    # Call cuBLAS C API
    status = func(
        handle,
        ctypes.c_int(trans),
        ctypes.c_int(m),
        ctypes.c_int(n),
        alpha_typed,
        A_typed,
        ctypes.c_int(lda),
        ctypes.c_longlong(int(strideA)),
        x_typed,
        ctypes.c_int(incx),
        ctypes.c_longlong(int(stridex)),
        beta_typed,
        y_typed,
        ctypes.c_int(incy),
        ctypes.c_longlong(int(stridey)),
        ctypes.c_int(batchCount)
    )
    if status != 0:
        raise RuntimeError(f"cublasDgemvStridedBatched failed with status {status}")

    return y

```

### Function Signatures

- `cublasDgemvStridedBatched`: `cublasDgemvStridedBatched(trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount)`

### Input/Output Arguments

  - `trans`
  - `m`
  - `n`
  - `alpha`
  - `A`
  - `lda`
  - `strideA`
  - `x`
  - `incx`
  - `stridex`
  - `beta`
  - `y`
  - `incy`
  - `stridey`
  - `batchCount`

**Description**: ctypes cuBLAS C API baseline for cublasDgemvStridedBatched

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
from kernelgenbench.dataset.baseline.cublas.cublasDgemvStridedBatched import cublasDgemvStridedBatched as baseline_fn
ref_out = baseline_fn(...)

# Your Triton implementation
act_out = your_cublasDgemvStridedBatched(...)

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
CUDA_VISIBLE_DEVICES=2 python /data/KernelGenBench/agent_bench/tools/verify_single.py --code kernel.py --op cublas::cublasDgemvStridedBatched --dataset KernelGenBench --output-json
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

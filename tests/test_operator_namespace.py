# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Namespace and baseline-routing regressions, adapted from A100 75a3525."""
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from kernelgenbench.dataset import is_pytorch_op
from sandbox.utils.accuracy_utils import VerifyResult
from sandbox.verifier import Source, VerifyRequest
from sandbox.verifier.verifier import Verifier
import sandbox.verifier.verifier as verifier_module


@pytest.mark.parametrize('operator', [
    'cublas::cublasSdot_v2',
    'vllm13::awq_gemm',
    'unknown_namespace::add',
])
def test_non_aten_qualified_operators_are_not_pytorch_ops(operator):
    assert is_pytorch_op(operator) is False


@pytest.mark.parametrize('operator', ['add', 'aten::add'])
def test_aten_operators_are_still_recognized(operator):
    assert is_pytorch_op(operator) is True


def test_explicit_registration_namespace_is_not_pytorch():
    assert is_pytorch_op('add', namespace='triton') is False


@pytest.mark.parametrize('aten_op,other_op', [
    ('aten::add', 'cublas::add'),
    ('aten::rms_norm', 'vllm13::rms_norm'),
])
def test_non_aten_name_not_misclassified_by_cached_aten_name(aten_op, other_op):
    assert is_pytorch_op(aten_op) is True
    assert is_pytorch_op(other_op) is False


@pytest.mark.parametrize('operator,function', [
    ('cublas::cublasSdot_v2', 'cublasSdot_v2'),
    ('vllm13::awq_gemm', 'awq_gemm'),
])
def test_non_aten_name_preserved_for_baseline_lookup(operator, function):
    assert is_pytorch_op(operator) is False
    baseline = Verifier._auto_load_baseline(None, operator)
    assert baseline is not None
    assert f'def {function}(' in baseline


@pytest.mark.parametrize('operator,function', [
    ('cublas::cublasSdot_v2', 'cublasSdot_v2'),
    ('vllm13::awq_gemm', 'awq_gemm'),
])
def test_verify_routes_official_baseline_and_candidate(operator, function, monkeypatch):
    """Exercise _verify's classification/routing, without executing kernels."""
    verifier = object.__new__(Verifier)
    verifier._running_config = SimpleNamespace()
    calls = []
    seen = []
    monkeypatch.setattr(verifier_module, 'DISPATCH_TORCH_LIB', True)
    monkeypatch.setattr(verifier, '_init_test_func', lambda: None)
    monkeypatch.setattr(verifier, '_check_code',
                        lambda code, name, namespace: calls.append((code, name, namespace)))
    monkeypatch.setattr(verifier, 'run_test',
                        lambda name, config: seen.append(name) or VerifyResult(op_name=name, success=True))
    request = VerifyRequest(source=[Source(source=f'def {function}(*args): pass',
                                           function_name=operator, namespace='triton')])
    result = verifier._verify(request)
    assert result.success is True, result.traceback
    assert seen == [operator]
    assert [entry[1:] for entry in calls] == [(operator, 'baseline'), (operator, 'triton')]
    assert f'def {function}(' in calls[0][0]


@pytest.mark.parametrize('operator,function', [
    ('cublas::cublasSdot_v2', 'cublasSdot_v2'),
    ('vllm13::awq_gemm', 'awq_gemm'),
])
def test_verify_registers_real_baseline_and_dummy_candidate(operator, function):
    """Exercise the real import/registration path, but no GPU or model API."""
    code = textwrap.dedent('''
        import sys
        from types import SimpleNamespace
        import kernelgenbench
        from sandbox.verifier import Source, VerifyRequest
        from sandbox.verifier.verifier import Verifier
        from sandbox.utils.accuracy_utils import VerifyResult
        operator, function = sys.argv[1:3]
        verifier = object.__new__(Verifier)
        verifier._running_config = SimpleNamespace()
        verifier._init_test_func = lambda: None
        verifier.run_test = lambda name, config: VerifyResult(op_name=name, success=True)
        request = VerifyRequest(source=[Source(
            source=f'def {function}(*args, **kwargs): return None',
            function_name=operator, namespace='triton')])
        result = verifier._verify(request)
        assert result.success is True, result.traceback
        assert result.op_name == operator
        assert callable(getattr(kernelgenbench.baseline, function))
        assert callable(getattr(kernelgenbench.triton, function))
        print('BASELINE_AND_CANDIDATE_REGISTERED')
    ''')
    env = dict(os.environ, DISPATCH_TORCH_LIB='1', PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-c', code, operator, function], env=env,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    assert 'BASELINE_AND_CANDIDATE_REGISTERED' in result.stdout

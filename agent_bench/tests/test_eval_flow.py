import json
import pytest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run as agent_run
import h20_prompt_builder
from sandbox.verifier.verifier import Verifier, VerifyConfig
from sandbox.utils.accuracy_utils import VerifyResult


def test_concurrent_namespaces_keep_workspaces_and_kernels_distinct(tmp_path):
    prompts = tmp_path / 'prompts' / 'KernelGenBench'
    prompts.mkdir(parents=True)
    for name in ('aten__same', 'vllm13__same'):
        (prompts / f'{name}.md').write_text(name)
    config = tmp_path / 'config.yaml'
    config.write_text('paths:\n  prompts: prompts\n  runs: runs\npoll_interval: 0\n')
    launched = []

    class Devices:
        gpu_ids = [0, 1]
        def __init__(self, **kwargs): self.available = [0, 1]
        def acquire(self): return self.available.pop(0) if self.available else None
        def release(self, gpu): self.available.append(gpu)
        def release_all(self): pass

    class Method:
        name = 'mock'
        def get_timeout(self, config): return 60
        def launch(self, operator, prompt_path, workspace_dir, gpu_id, config):
            launched.append((operator, workspace_dir.name))
            return workspace_dir.name
        def get_process(self, handle): return SimpleNamespace(poll=lambda: 0)
        def finish(self, operator, handle, workspace_dir, config):
            return SimpleNamespace(code=f'# {handle}')

    args = SimpleNamespace(config=config, dataset='KernelGenBench', method='mock',
        max_optimize_calls=None, target_speedup=None, resume=None, op=None, device_count=None)
    with patch.object(agent_run, 'SCRIPT_DIR', tmp_path), \
         patch.object(agent_run, 'DeviceManager', Devices), \
         patch.object(agent_run, 'get_method', return_value=Method()), \
         patch.object(agent_run, 'validate_prompt_inventory'), \
         patch.object(h20_prompt_builder, 'validate_prompt_set'), \
         patch.object(agent_run.signal, 'signal'), patch.object(agent_run.os, 'system'):
        agent_run.run(args)
    run_dir = next((tmp_path / 'runs').glob('mock_*'))
    assert sorted(launched) == [('aten::same', 'aten__same'), ('vllm13::same', 'vllm13__same')]
    assert (run_dir / 'kernels' / 'aten__same.py').read_text() == '# aten__same'
    assert (run_dir / 'kernels' / 'vllm13__same.py').read_text() == '# vllm13__same'
    progress = json.loads((run_dir / 'progress.json').read_text())
    assert set(progress['operators']) == {'aten::same', 'vllm13::same'}
    assert progress['summary']['completed'] == 2


def test_summary_replaces_stale_result_and_preserves_other_operators(tmp_path):
    verifier = Verifier(VerifyConfig(run_name='r', run_dir=str(tmp_path)))
    verifier._summary([VerifyResult(op_name='vllm13::rms_norm', success=False),
                       VerifyResult(op_name='aten::add', success=True)])
    summary, info = verifier._summary([VerifyResult(op_name='vllm13::rms_norm', success=True)])
    assert summary == {'total': 2, 'passed': 2, 'failed': 0}
    assert info['failed_name_list'] == []


def test_api_generation_keeps_identity_when_results_arrive_out_of_order_or_missing(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
    import generate_kernel_and_verify as script
    tester = object.__new__(script.PassAtKTester)
    tester.output_dir = tmp_path
    tester.test_type = 'triton'
    tester.reflection = False
    tester.adapter = SimpleNamespace(get_impl_info=lambda name: None)
    tester.create_generate_args = lambda torch_op_name, torch_op_func_or_namespace, impl_info: SimpleNamespace(
        op_name=torch_op_name if torch_op_func_or_namespace == 'aten' else f'{torch_op_func_or_namespace}::{torch_op_name}', sample_id=0)
    tester.gen_config = SimpleNamespace(sample_id=0)
    tester.prompt_builder = None
    tester.generated_codes = {}
    tester.generation_summaries = []
    class Generator:
        def __init__(self, *args, **kwargs): pass
        def __call__(self, args):
            return [('vllm code', args[1].op_name, 0), ('aten code', args[0].op_name, 0)]
    with patch.dict(script.GENERATOR, {'triton': Generator}):
        d = tester.generate_round(0, {'aten::add': None, 'vllm13::rms_norm': None, 'cublas::cublasSaxpy_v2': None})
    assert (d / 'aten::add.py').read_text() == 'aten code'
    assert (d / 'vllm13::rms_norm.py').read_text() == 'vllm code'
    assert not (d / 'cublas::cublasSaxpy_v2.py').exists()
    info = json.loads((d / 'generation_summary.json').read_text())
    assert info['failed_operators'] == ['cublas::cublasSaxpy_v2']


@pytest.mark.parametrize("cached", [True, False])
def test_api_verification_tracks_result_identity_and_resumes(tmp_path, cached):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
    import generate_kernel_and_verify as script
    tester = object.__new__(script.PassAtKTester)
    tester.output_dir = tmp_path
    tester.test_type = 'triton'
    tester.verify_config = SimpleNamespace(sample_id=0)
    tester.custom_test_modules = None
    tester.device_count = 2
    tester.passed_operators = set()
    tester.verify_results = {}
    round_dir = tmp_path / 'round_0'
    round_dir.mkdir()
    for name in ('vllm13::rms_norm', 'cublas::cublasSaxpy_v2'):
        (round_dir / f'{name}.py').write_text('# code')
    report_dir = tmp_path / 'verification' / 'log_0'
    report_dir.mkdir(parents=True)
    if cached:
        (report_dir / 'result.json').write_text(json.dumps([{'op_name': 'vllm13::rms_norm', 'success': True}]))
    submitted = []
    class FakeVerifier:
        def __init__(self, config): pass
        def only_verify(self, name_source_map, device_count):
            submitted.extend(r.source[0].function_name for r in name_source_map)
            results = [VerifyResult(op_name=name, success=True) for name in reversed(submitted)]
            reports = [{'op_name': 'vllm13::rms_norm', 'success': True}] if cached else []
            reports.extend({'op_name': r.op_name, 'success': True} for r in results)
            (report_dir / 'result.json').write_text(json.dumps(reports))
            return {}, results
    with patch.object(script, 'Verifier', FakeVerifier):
        passed = tester.verify_round(0, round_dir, {'vllm13::rms_norm': None, 'cublas::cublasSaxpy_v2': None})
    assert submitted == (['cublas::cublasSaxpy_v2'] if cached else ['vllm13::rms_norm', 'cublas::cublasSaxpy_v2'])
    assert passed == {'vllm13::rms_norm', 'cublas::cublasSaxpy_v2'}
    assert set(tester.verify_results) == passed


def test_batch_filter_accepts_full_namespace(tmp_path):
    import verify as batch
    import sandbox.verifier.verifier as verifier_module
    kernels = tmp_path / 'kernels'
    kernels.mkdir()
    for name in ('vllm13__same', 'cublas__same'):
        (kernels / f'{name}.py').write_text('# code')
    custom_test = tmp_path / 'custom_test.py'
    custom_test.write_text('# custom test')
    seen = []
    class FakeVerifier:
        def __init__(self, config): pass
        def set_modules(self, **kwargs): pass
        def only_verify(self, name_source_map, device_count):
            seen.extend(r.source[0].function_name for r in name_source_map)
            return {}, [VerifyResult(op_name=name, success=True, info={'total': 1, 'success': 1, 'failed': 0}) for name in seen]
    with patch.object(verifier_module, 'Verifier', FakeVerifier):
        results = batch.verify_kernels(tmp_path, 'KernelGenBench',
                                       {'test_modules': {'KernelGenBench': [str(custom_test)]}},
                                       device_count=1, operators=['vllm13::same'])
    assert seen == ['vllm13::same']
    assert set(results['operators']) == {'vllm13::same'}


def test_impl_info_uses_requested_namespace():
    from kernelgenbench.framework.kernelgenbench_adapter import KernelGenBenchAdapter
    adapter = object.__new__(KernelGenBenchAdapter)
    adapter.torch_adapter = SimpleNamespace(get_impl_info=lambda name: ('aten', name))
    adapter.vllm_adapter = SimpleNamespace(get_impl_info=lambda name: ('vllm13', name))
    adapter.cublas_adapter = SimpleNamespace(get_impl_info=lambda name: ('cublas', name))
    assert adapter.get_impl_info('aten::same') == ('aten', 'same')
    assert adapter.get_impl_info('vllm13::same') == ('vllm13', 'same')
    assert adapter.get_impl_info('cublas::same') == ('cublas', 'same')


def test_verifier_respects_inherited_device_mask(tmp_path, monkeypatch):
    import os
    import sandbox.verifier.verifier as module
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,3')
    captured = []
    class FakeProcess:
        exitcode = 0
        def __init__(self, **kwargs): pass
        def start(self): captured.append(os.environ['CUDA_VISIBLE_DEVICES'])
        def join(self, timeout=None): pass
        def is_alive(self): return False
    context = SimpleNamespace(Process=FakeProcess)
    verifier = Verifier(VerifyConfig(run_name='r', run_dir=str(tmp_path)))
    request = module.VerifyRequest(source=[module.Source(source='x', function_name='aten::add')])
    with patch.object(module.mp, 'get_context', return_value=context):
        verifier._verify_with_one_device([request], 1, None)
    assert captured == ['3']
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '2,3')
    with pytest.raises(ValueError, match='device_count'):
        verifier.verify([request], device_count=3)

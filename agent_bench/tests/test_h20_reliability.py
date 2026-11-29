import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_isolation import check_isolation, isolate_command
from test_modules import get_test_modules
from timeout_candidates import snapshot_candidate
from run import Progress


@pytest.mark.parametrize("op,tail", [
    ("aten::asin", "accuracy/test_ops_with_benchmark.py"),
    ("vllm13::fused_add_rms_norm", "accuracy/vllm13/test_fused_add_rms_norm.py"),
    ("cublas::cublasCdotu_v2", "accuracy/cublas/test_cublasCdotu_v2.py"),
])
def test_operator_selects_only_its_own_builtin_test(op, tail):
    modules = get_test_modules("KernelGenBench", {}, op)
    assert len(modules) == 1 and modules[0].replace("\\", "/").endswith(tail)
    assert Path(modules[0]).is_file()


def test_all_frozen_prompts_have_test_files():
    fixed = Path(__file__).resolve().parents[1] / "fixed_prompts/KernelGenBench"
    prompts = list(fixed.glob("*.md"))
    assert len(prompts) == 210
    for prompt in prompts:
        operator = prompt.stem.replace("__", "::", 1)
        assert all(Path(p).is_file() for p in get_test_modules("KernelGenBench", {}, operator)), operator


def test_failed_test_import_is_explicit_infrastructure_error(tmp_path):
    from sandbox.verifier.verifier import Verifier, VerifyConfig, VerifyRequest, Source
    v = Verifier(VerifyConfig(run_name="r", run_dir=str(tmp_path)))
    request = VerifyRequest(source=[Source(source="x", function_name="aten::asin")])
    with patch.object(v, "_init_test_func", side_effect=ImportError("missing test dependency")):
        result = v._verify(request)
    assert result.info["error_kind"] == "test_initialization"
    assert result.info["total"] == 0 and not result.success
    assert "missing test dependency" in result.traceback


def test_batch_keeps_zero_test_result_separate(tmp_path):
    import verify
    import sandbox.verifier.verifier as verifier_module
    from sandbox.utils.accuracy_utils import VerifyResult
    kernels = tmp_path / "kernels"
    kernels.mkdir()
    (kernels / "aten__asin.py").write_text("# candidate")
    class FakeVerifier:
        def __init__(self, config): pass
        def set_modules(self, **kwargs): pass
        def only_verify(self, name_source_map, device_count):
            return {}, [VerifyResult(op_name="aten::asin", success=False,
                                     info={"total": 0, "success": 0, "failed": 0})]
    with patch.object(verifier_module, "Verifier", FakeVerifier):
        result = verify.verify_kernels(tmp_path, "KernelGenBench", {}, device_count=1)
    assert result["operators"]["aten::asin"]["status"] == "not_verified"
    assert result["summary"]["not_verified"] == 1 and result["summary"]["failed"] == 0


def test_batch_reports_full_denominator_and_withholds_unreliable_score(tmp_path):
    import verify
    import sandbox.verifier.verifier as verifier_module
    from sandbox.utils.accuracy_utils import VerifyResult
    kernels = tmp_path / "kernels"
    kernels.mkdir()
    (kernels / "aten__asin.py").write_text("# candidate")
    progress = {"expected_operators": ["aten::asin", "aten::add", "aten::sin"],
                "end_time": "done", "operators": {"aten::asin": {"status": "completed"},
                "aten::add": {"status": "failed"}, "aten::sin": {"status": "timeout"}}}
    (tmp_path / "progress.json").write_text(json.dumps(progress))
    class FakeVerifier:
        def __init__(self, config): pass
        def set_modules(self, **kwargs): pass
        def only_verify(self, name_source_map, device_count):
            return {}, [VerifyResult(op_name="aten::asin", success=True,
                                     info={"total": 1, "success": 1, "failed": 0})]
    with patch.object(verifier_module, "Verifier", FakeVerifier):
        summary = verify.verify_kernels(tmp_path, "KernelGenBench", {}, device_count=1)["summary"]
    assert summary["pass_rate_verified"] == "100.0%"
    assert summary["overall_pass_rate"] == "33.3%" and summary["expected_tasks"] == 3
    assert summary["pass_rate"] == "33.3%"
    progress["operators"]["aten::add"]["failure_kind"] = "launch_error"
    (tmp_path / "progress.json").write_text(json.dumps(progress))
    with patch.object(verifier_module, "Verifier", FakeVerifier):
        summary = verify.verify_kernels(tmp_path, "KernelGenBench", {}, device_count=1)["summary"]
    assert summary["overall_pass_rate"] is None and summary["pass_rate"] is None and summary["generation_errors"]


def test_claude_api_error_is_not_a_model_submission(tmp_path):
    from methods.normal_cc.method import NormalCCMethod
    from types import SimpleNamespace
    output = tmp_path / "out.jsonl"
    output.write_text(json.dumps({"type": "result", "is_error": True, "result": "API unavailable"}) + "\n")
    (tmp_path / "kernel.py").write_text("# unsubmitted candidate")
    with (tmp_path / "out.log").open("w") as stdout, (tmp_path / "err.log").open("w") as stderr:
        result = NormalCCMethod().finish("aten::asin", {"stdout_path": output, "stdout_file": stdout,
                                           "stderr_file": stderr, "proc": SimpleNamespace(returncode=1)},
                                         tmp_path, {})
    assert result.code is None and result.metadata["failure_kind"] == "agent_error"


def test_timeout_candidate_is_hashed_and_never_added_to_submissions(tmp_path):
    workspace, run_dir = tmp_path / "ws", tmp_path / "run"
    workspace.mkdir()
    source = b"def candidate():\n    return 1\n"
    (workspace / "kernel.py").write_bytes(source)
    item = snapshot_candidate(workspace, run_dir, "vllm13::concat_and_cache_mla", 1)
    assert item["sha256"] == hashlib.sha256(source).hexdigest()
    assert item["purpose"] == "diagnostic_only" and not item["verified"]
    assert (run_dir / item["candidate"]).read_bytes() == source
    assert not (run_dir / "kernels").exists()
    assert json.loads((run_dir / item["candidate"]).with_suffix(".json").read_text()) == item
    assert snapshot_candidate(tmp_path / "missing", run_dir, "aten::add", 1) is None


def test_resume_preserves_prior_progress(tmp_path):
    p = Progress(tmp_path / "progress.json", "KernelGenBench")
    p.add_operator("aten::add", 0, 1)
    p.update_operator("aten::add", status="completed", code_generated=True)
    p.finalize()
    resumed = Progress(p.path, "KernelGenBench", resume=True)
    assert resumed.data["operators"]["aten::add"]["status"] == "completed"
    assert resumed.data["end_time"] is None


def test_timeout_captures_candidate_without_scoring_it(tmp_path):
    import run as agent_run
    import h20_prompt_builder
    from types import SimpleNamespace
    prompts = tmp_path / "prompts/KernelGenBench"
    prompts.mkdir(parents=True)
    (prompts / "aten__asin.md").write_text("prompt")
    config = tmp_path / "config.yaml"
    config.write_text("paths:\n  prompts: prompts\n  runs: runs\npoll_interval: 0\nagent:\n  max_retries: 1\n")
    class Devices:
        gpu_ids = [0]
        def __init__(self, **kw): self.free = [0]
        def acquire(self): return self.free.pop() if self.free else None
        def release(self, device): self.free.append(device)
        def release_all(self): pass
    class Method:
        name = "mock"
        def get_timeout(self, config): return 1e-9
        def launch(self, operator, prompt_path, workspace_dir, gpu_id, config):
            workspace_dir.mkdir(parents=True)
            (workspace_dir / "kernel.py").write_text("# partial")
            return {}
        def get_process(self, handle): return SimpleNamespace(poll=lambda: None)
    args = SimpleNamespace(config=config, dataset="KernelGenBench", method="mock",
                           max_optimize_calls=None, target_speedup=None, resume=None,
                           op="aten::asin", device_count=None)
    with patch.object(agent_run, "SCRIPT_DIR", tmp_path), patch.object(agent_run, "DeviceManager", Devices), \
         patch.object(agent_run, "get_method", return_value=Method()), \
         patch.object(h20_prompt_builder, "validate_prompt_set"), \
         patch.object(agent_run, "kill_process"), patch.object(agent_run.signal, "signal"), \
         patch.object(agent_run.os, "system"):
        agent_run.run(args)
    run_dir = next((tmp_path / "runs").glob("mock_*"))
    record = json.loads((run_dir / "progress.json").read_text())["operators"]["aten::asin"]
    assert record["status"] == "timeout" and not record["code_generated"]
    assert (run_dir / record["timeout_candidate"]["candidate"]).read_text() == "# partial"
    assert not list((run_dir / "kernels").glob("*.py"))


def test_isolation_preflight_fails_closed():
    with patch("agent_isolation.shutil.which", return_value=None), pytest.raises(RuntimeError, match="bubblewrap"):
        check_isolation({})


def test_absolute_tmp_is_isolated_between_agents(tmp_path):
    check_isolation({})
    processes = []
    for value in ("alpha", "beta"):
        work = tmp_path / value
        work.mkdir()
        env = os.environ.copy()
        cmd = isolate_command(["/bin/sh", "-c", f"echo {value} > /tmp/kernel.py; sleep 1; cat /tmp/kernel.py"], work, {}, env)
        processes.append(subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True))
    assert [p.communicate(timeout=10)[0].strip() for p in processes] == ["alpha", "beta"]
    assert all(p.returncode == 0 for p in processes)


def test_isolation_preserves_cuda_device_access(tmp_path):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    check_isolation({})
    env = os.environ.copy()
    command = [sys.executable, "-c", "import torch; assert torch.cuda.is_available(); "
               "assert (torch.ones(1, device='cuda') + 1).item() == 2"]
    subprocess.run(isolate_command(command, tmp_path, {}, env), env=env, check=True, timeout=60)


def test_two_claude_launches_do_not_share_absolute_tmp(tmp_path):
    from methods.normal_cc.method import NormalCCMethod
    check_isolation({})
    method = NormalCCMethod()
    handles = []
    for operator in ("aten::asin", "aten::add"):
        workspace = tmp_path / operator.replace("::", "__")
        workspace.mkdir()
        fake = workspace / "fake-claude"
        fake.write_text("#!/usr/bin/python3\nimport json, time\n"
                        f"open('/tmp/kernel.py', 'w').write({operator!r})\n"
                        "time.sleep(1)\n"
                        "code = open('/tmp/kernel.py').read()\n"
                        "print(json.dumps({'type':'result', 'is_error':False, "
                        "'result':'```python\\n# ' + code + '\\n```'}))\n")
        fake.chmod(0o755)
        config = {"dataset": "KernelGenBench", "agent": {"bin": str(fake)}}
        handle = method.launch(operator, Path(operator.replace("::", "__") + ".md"), workspace, 0, config)
        handles.append((operator, workspace, config, handle))
    for operator, workspace, config, handle in handles:
        assert handle["proc"].wait(timeout=20) == 0
        result = method.finish(operator, handle, workspace, config)
        assert result.code == "# " + operator


@pytest.mark.parametrize("operator", ["aten::asin", "vllm13::cutlass_scaled_mm_azp",
                                     "vllm13::fused_add_rms_norm", "vllm13::gptq_marlin_24_gemm"])
def test_real_verifier_imports_operator_tests_without_unrelated_modules(tmp_path, operator):
    # The deliberately incomplete candidate must fail the code check only after
    # the actual operator's test module has imported successfully.
    candidate = tmp_path / "kernel.py"
    candidate.write_text("# deliberately incomplete candidate\n")
    tool = Path(__file__).resolve().parents[1] / "tools/verify_single.py"
    process = subprocess.run([sys.executable, str(tool), "--code", str(candidate),
                              "--op", operator, "--dataset", "KernelGenBench", "--output-json"],
                             text=True, capture_output=True, timeout=120)
    result = json.loads(process.stdout)
    assert result["total_tests"] == 0
    assert result.get("error_kind") != "test_initialization", result
    assert "no func" in result["error"], result

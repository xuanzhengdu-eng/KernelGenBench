import ast
import json
import subprocess
import re
import shlex
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

AGENT = Path(__file__).resolve().parents[1]
ROOT = AGENT.parent
sys.path.insert(0, str(AGENT))
from methods.normal_cc.method import NormalCCMethod, FIXED_PROMPTS_DIR, VERIFY_SCRIPT


class FixedPromptTests(unittest.TestCase):
    def test_exact_benchmark_inventory_and_prompt_bindings(self):
        tree = ast.parse((ROOT / "src/kernelgenbench/dataset/kernel_list.py").read_text(encoding="utf-8"))
        names = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                key = node.targets[0].id
                if key in ("TORCH_OPERATOR_NAMES", "VLLM_OPERATOR_NAMES", "CUBLAS_OPERATOR_NAMES"):
                    names[key] = ast.literal_eval(node.value)
        expected = {f"{ns}__{name}.md" for ns, key in (("aten", "TORCH_OPERATOR_NAMES"),
                    ("vllm13", "VLLM_OPERATOR_NAMES"), ("cublas", "CUBLAS_OPERATOR_NAMES")) for name in names[key]}
        actual = {p.name for p in FIXED_PROMPTS_DIR.glob("*.md")}
        self.assertEqual(len(expected), 210)
        self.assertEqual(actual, expected)
        for name in expected:
            namespace, op = name[:-3].split("__", 1)
            full = f"{namespace}::{op}"
            text = (FIXED_PROMPTS_DIR / name).read_text(encoding="utf-8")
            self.assertIn(f"- **Full Name**: {full}", text)
            self.assertEqual(text.count(f"--op {full} --dataset KernelGenBench"), 1)
            self.assertNotRegex(text, r"\{\{[A-Z][A-Z0-9_]*\}\}")
            self.assertNotRegex(text, r"(?m)^\s*def test_[A-Za-z0-9_]+\(")
            self.assertNotIn("### vLLM 0.13 CUDA implementation", text)
            bound = NormalCCMethod()._read_fixed_prompt(Path(name), full, 5)
            self.assertIn("- **GPU ID**: 5", bound)
            self.assertEqual(bound.count("CUDA_VISIBLE_DEVICES=5"), 2)
            self.assertIn(str(VERIFY_SCRIPT.resolve()), bound)
            # Only the device and checkout-specific verify path may differ.
            self.assertEqual(bound.replace("- **GPU ID**: 5", "- **GPU ID**: 2", 1)
                             .replace("CUDA_VISIBLE_DEVICES=5", "CUDA_VISIBLE_DEVICES=2")
                             .replace(shlex.quote(str(VERIFY_SCRIPT.resolve())), "/data/KernelGenBench/agent_bench/tools/verify_single.py", 1), text)

    def test_missing_or_mismatched_frozen_prompt_fails_closed(self):
        method = NormalCCMethod()
        with self.assertRaises(ValueError): method._read_fixed_prompt(Path("aten__add.md"), "vllm13::rms_norm", 1)
        with tempfile.TemporaryDirectory() as d, patch("methods.normal_cc.method.FIXED_PROMPTS_DIR", Path(d)):
            with self.assertRaises(FileNotFoundError): method._read_fixed_prompt(Path("aten__add.md"), "aten::add", 1)

    def test_claude_receives_fixed_prompt_without_rebuilding(self):
        method = NormalCCMethod()
        with tempfile.TemporaryDirectory() as d, patch("methods.normal_cc.method.subprocess.Popen") as spawn, \
             patch.object(method, "_build_enhanced_prompt", side_effect=AssertionError("must not rebuild")), \
             patch("device_manager.get_device_env_var", return_value="CUDA_VISIBLE_DEVICES"):
            handle = method.launch("vllm13::rms_norm", Path("ignored/vllm13__rms_norm.md"), Path(d), 3,
                                   {"dataset": "KernelGenBench", "agent": {"bin": "claude"}})
            prompt = (Path(d) / "prompt.md").read_text(encoding="utf-8")
            args, kwargs = spawn.call_args
            self.assertEqual(args[0][2], prompt)
            self.assertIn("--op vllm13::rms_norm --dataset KernelGenBench", prompt)
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "3")
            handle["stdout_file"].close(); handle["stderr_file"].close()

    def test_runner_uses_fixed_directory_and_saves_namespace(self):
        import run
        captured = []
        class Devices:
            gpu_ids = [3]
            def __init__(self, **kw): self.free = [3]
            def acquire(self): return self.free.pop() if self.free else None
            def release(self, device): self.free.append(device)
            def release_all(self): pass
        class Method:
            name = "normal_cc"
            def get_timeout(self, config): return 30
            def launch(self, operator, prompt_path, workspace_dir, gpu_id, config):
                captured.append(prompt_path)
                return None
            def get_process(self, handle): return types.SimpleNamespace(poll=lambda: 0)
            def finish(self, **kwargs): return types.SimpleNamespace(code="# result")
        with tempfile.TemporaryDirectory() as d:
            args = types.SimpleNamespace(config=None, dataset="KernelGenBench", method=None,
                max_optimize_calls=None, target_speedup=None, resume=None, op="vllm13::rms_norm", device_count=None)
            config = {"paths": {"prompts": "absent-dynamic-prompts", "runs": d}, "poll_interval": 0, "agent": {}}
            with patch.object(run, "load_config", return_value=config), patch.object(run, "DeviceManager", Devices), \
                 patch.object(run, "get_method", return_value=Method()) as get_method, patch.object(run.signal, "signal"), \
                 patch.object(run.os, "system"):
                run.run(args)
            get_method.assert_called_once_with("normal_cc")
            self.assertEqual(captured, [FIXED_PROMPTS_DIR / "vllm13__rms_norm.md"])
            self.assertEqual(len(list(Path(d).glob("*/kernels/vllm13__rms_norm.py"))), 1)

    def test_verify_json_redirects_child_stdout_to_stderr(self):
        script = r"""
import importlib.util, subprocess, sys
from pathlib import Path
agent = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('verify_single_probe', agent / 'tools/verify_single.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
def fake(**kwargs):
    print('parent diagnostic')
    subprocess.run([sys.executable, '-c', 'print("child diagnostic")'], check=True)
    return {'passed': True, 'total_tests': 1}
m.verify_single_kernel = fake
sys.argv = ['verify_single.py', '--code', 'ignored.py', '--op', 'aten::add', '--output-json']
m.main()
"""
        process = subprocess.run([sys.executable, "-c", script, str(AGENT)], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout), {"passed": True, "total_tests": 1})
        self.assertIn("parent diagnostic", process.stderr)
        self.assertIn("child diagnostic", process.stderr)

    def test_single_verifier_uses_all_three_source_modules(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("verify_single_test", AGENT / "tools/verify_single.py")
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        seen = {}
        class Record:
            def __init__(self, **kw): self.__dict__.update(kw)
        class Verifier:
            def __init__(self, config): pass
            def set_modules(self, modules, mode): seen["modules"] = modules
            def only_verify(self, name_source_map, device_count):
                seen["operator"] = name_source_map[0].source[0].function_name
                return {}, [types.SimpleNamespace(success=True, traceback=None, info={"total": 1, "success": 1, "failed": 0}, speedup=[])]
        fake = types.ModuleType("sandbox.verifier.verifier")
        fake.Verifier=Verifier; fake.VerifyConfig=Record; fake.VerifyRequest=Record; fake.Source=Record
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules, {"sandbox.verifier.verifier": fake}):
            code=Path(d)/"kernel.py"; code.write_text("# candidate")
            result=module.verify_single_kernel(code, "vllm13::rms_norm", "KernelGenBench")
        self.assertTrue(result["passed"])
        self.assertEqual(seen["operator"], "vllm13::rms_norm")
        self.assertEqual(len(seen["modules"]), 3)
        self.assertTrue(any("accuracy/vllm13" in p.replace("\\", "/") for p in seen["modules"]))
        self.assertTrue(any("accuracy/cublas" in p.replace("\\", "/") for p in seen["modules"]))


if __name__ == "__main__": unittest.main()

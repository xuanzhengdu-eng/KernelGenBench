"""Render original H20 templates with source-specific operator information."""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
import re
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
VERSION = 4
BAD_TEXT = re.compile(r"\{\{[A-Z][A-Z0-9_]*\}\}|\b(?:TODO|TBD|FIXME)\b|\(See (?:vllm13|cublas) documentation|Could not load schema|Source code not available", re.I)
SHARED = [
    "agent_bench/h20_prompt_builder.py", "agent_bench/generate_prompts.py",
    "agent_bench/templates/triton_kernel_aten.md", "agent_bench/templates/triton_kernel_vllm.md",
    "agent_bench/templates/triton_kernel_cublas.md", "agent_bench/methods/base.py",
    "agent_bench/methods/normal_cc/method.py", "agent_bench/methods/normal_cc/templates/instructions.md",
    "agent_bench/methods/naive_cc/method.py", "agent_bench/methods/naive_cc/templates/instructions.md",
    "agent_bench/methods/normal_opencode/method.py", "agent_bench/methods/normal_opencode/templates/instructions.md",
    "agent_bench/methods/naive_opencode/method.py", "agent_bench/methods/naive_opencode/templates/instructions.md",
    "src/kernelgenbench/dataset/kernel_list.py",
    "src/kernelgenbench/dataset/dataloader.py", "src/sandbox/config.py",
    "src/kernelgenbench/dataset/baseline/vllm13/__init__.py", "src/kernelgenbench/dataset/baseline/cublas/__init__.py",
    "src/kernelgenbench/dataset/baseline/cublas/_backend.py", "src/kernelgenbench/runtime/h20_allspark.py",
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _aten_doc(name: str) -> str:
    """Use framework docstrings only; do not synthesize operator descriptions."""
    import torch
    doc = getattr(getattr(torch, name, None), "__doc__", "") or ""
    if not doc and hasattr(torch.nn.functional, name):
        doc = getattr(getattr(torch.nn.functional, name), "__doc__", "") or ""
    if not doc and hasattr(torch.Tensor, name):
        doc = getattr(getattr(torch.Tensor, name), "__doc__", "") or ""
    # PyTorch escapes braces in a few math docstrings; normalize those escapes
    # without changing the operator information they express.
    return doc.strip().replace("{{", "{").replace("}}", "}")


def _render(namespace: str, name: str, baseline, python_path: str = "python"):
    """Fill the original namespace template with its source-specific fields."""
    from generate_prompts import get_operator_info, get_baseline_operator_info, render_prompt
    from device_manager import get_device_env_var
    template_names = {"aten": "triton_kernel_aten.md", "vllm13": "triton_kernel_vllm.md", "cublas": "triton_kernel_cublas.md"}
    if namespace not in template_names: raise ValueError(f"Unknown namespace {namespace}")
    template = (ROOT / "agent_bench/templates" / template_names[namespace]).read_text(encoding="utf-8")
    dependencies = []
    if namespace == "aten":
        import torch
        from kernelgenbench.dataset.kernel_list import IMPL_INFO
        from kernelgenbench.dataset.dataloader import TorchOpsLoader
        info = get_operator_info(name, namespace)
        schemas = getattr(torch.ops.aten, name)._schemas
        registered = TorchOpsLoader(to_str=True).get_operator("aten", name).schemas
        if not schemas or set(schemas) != set(registered) or not IMPL_INFO.get(name):
            raise ValueError(f"aten::{name}: missing overload or verifier mapping")
        if not info["signatures"] or not info["impl_info"] or not info["input_args"]:
            raise ValueError(f"aten::{name}: missing operator information")
        doc = _aten_doc(name)
        if doc: info["input_args"] += "\n\n" + doc
    else:
        info = get_baseline_operator_info(name, namespace, baseline)
        if not info["baseline_code"] or not info["signatures"] or not info["input_args"]:
            raise ValueError(f"{namespace}::{name}: missing baseline source or signature")
        rel = Path(inspect.getsourcefile(baseline)).resolve().relative_to(ROOT).as_posix()
        dependencies.append(rel)
    full_name = f"{namespace}::{name}"
    text = render_prompt(template, name, full_name, info, gpu_id=0, python_path=python_path)
    text = "\n".join(line.rstrip() for line in text.split("\n")).rstrip() + "\n"
    if BAD_TEXT.search(text): raise ValueError(f"{full_name}: unresolved or fallback placeholder")
    if text.count("- **GPU ID**: 0") != 1 or text.count(f"`{get_device_env_var()}=0`") != 1:
        raise ValueError(f"{full_name}: template GPU fields changed")
    return text, dependencies


def build_prompts(flat_ops: dict, output_dir: Path, selected: list[str] | None, force: bool, python_path: str = "python"):
    """Generate all selected files in a temporary directory before publishing."""
    import torch
    if selected:
        requested = set(selected)
        flat_ops = {k: v for k, v in flat_ops.items() if k in requested or k.replace("::", "__") in requested or k.split("::", 1)[1] in requested}
        matched = {x for x in requested if any(x in (k, k.replace("::", "__"), k.split("::", 1)[1]) for k in flat_ops)}
        if matched != requested: raise ValueError(f"Unknown operators: {sorted(requested - matched)}")
    if not flat_ops: raise ValueError("No operators selected")
    namespaces = {k.split("::", 1)[0] for k in flat_ops}
    dest = output_dir / "KernelGenBench"
    from kernelgenbench.dataset.kernel_list import KERNELGENBENCH_OPERATOR_NAMES
    if set(flat_ops) != set(KERNELGENBENCH_OPERATOR_NAMES) and (dest / "manifest.json").exists():
        raise ValueError("A partial generation must use a separate empty output directory")
    if not force and any((dest / (k.replace("::", "__") + ".md")).exists() for k in flat_ops):
        raise FileExistsError(f"Prompt already exists in {dest}; use --force to replace it")
    common_hashes = {p: digest(ROOT / p) for p in SHARED}
    metadata = {"format": VERSION, "torch_version": torch.__version__,
                "vllm_version": None, "common_sources": common_hashes, "operators": {}}
    if "vllm13" in namespaces:
        metadata["vllm_version"] = importlib.metadata.version("vllm")
        custom_source = Path(inspect.getsourcefile(importlib.import_module("vllm._custom_ops"))).resolve()
        metadata["vllm_custom_ops_sha256"] = digest(custom_source)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="h20-prompts-", dir=output_dir) as temp:
        stage = Path(temp)
        for full_name, baseline in sorted(flat_ops.items()):
            ns, name = full_name.split("::", 1)
            text, deps = _render(ns, name, baseline, python_path)
            filename = full_name.replace("::", "__") + ".md"
            (stage / filename).write_text(text, encoding="utf-8")
            metadata["operators"][full_name] = {"file": filename, "sha256": digest(stage / filename),
                "sources": {p: digest(ROOT / p) for p in deps}}
        (stage / "ops_list.txt").write_text("\n".join(sorted(flat_ops)) + "\n", encoding="utf-8")
        (stage / "manifest.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        dest.mkdir(parents=True, exist_ok=True)
        for file in stage.iterdir(): os.replace(file, dest / file.name)
    print(f"Generated and validated {len(flat_ops)} H20 prompts in {dest}")


def validate_prompt_set(directory: Path, operators: list[str]):
    """Fail before generation when a prompt, its source, or environment drifts."""
    path = directory / "manifest.json"
    if not path.exists(): raise ValueError(f"Missing H20 prompt manifest in {directory}; regenerate prompts")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta.get("format") != VERSION: raise ValueError("Unsupported H20 prompt manifest version")
    for rel, expected in meta["common_sources"].items():
        if not (ROOT / rel).is_file() or digest(ROOT / rel) != expected:
            raise ValueError(f"Prompt source changed: {rel}; regenerate prompts")
    import torch
    if torch.__version__ != meta["torch_version"]: raise ValueError("Prompt PyTorch version differs from runtime; regenerate")
    if any(op.startswith("vllm13::") for op in operators):
        if importlib.metadata.version("vllm") != meta["vllm_version"]: raise ValueError("Prompt vLLM version differs from runtime")
        source = Path(inspect.getsourcefile(importlib.import_module("vllm._custom_ops")))
        if digest(source) != meta["vllm_custom_ops_sha256"]: raise ValueError("vLLM wrapper source changed; regenerate prompts")
    for op in operators:
        info = meta["operators"].get(op)
        if not info: raise ValueError(f"No validated prompt for {op}")
        prompt = directory / info["file"]
        if not prompt.is_file() or digest(prompt) != info["sha256"]: raise ValueError(f"Prompt changed: {op}")
        text = prompt.read_text(encoding="utf-8")
        if f"- **Full Name**: {op}" not in text or BAD_TEXT.search(text): raise ValueError(f"Invalid prompt: {op}")
        for rel, expected in info["sources"].items():
            if not (ROOT / rel).is_file() or digest(ROOT / rel) != expected:
                raise ValueError(f"Prompt evidence changed: {rel}; regenerate prompts")

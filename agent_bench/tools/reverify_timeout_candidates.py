#!/usr/bin/env python3
"""Snapshot and independently reverify timed-out workspace files as diagnostics.

The report does not change the original run, official submissions, or scores.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH))
from timeout_candidates import snapshot_candidate


def collect(run_dir, output_dir):
    progress = json.loads((run_dir / "progress.json").read_text())
    captured, missing, errors = [], [], []
    for operator, state in sorted(progress["operators"].items()):
        if state.get("status") != "timeout":
            continue
        workspace = run_dir / "workspaces" / operator.replace("::", "__")
        try:
            item = snapshot_candidate(workspace, output_dir, operator, state.get("attempt", 1))
            (captured if item else missing).append(item if item else operator)
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"operator": operator, "error": str(exc)})
    return {"source_run": str(run_dir), "captured_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "diagnostic_only", "captured": captured, "missing": missing, "errors": errors}


def verify_one(item, output, gpu, timeout):
    candidate = output / item["candidate"]
    actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if actual != item["sha256"]:
        return {"operator": item["operator"], "status": "error", "error": "snapshot hash mismatch"}
    task_dir = output / "verification" / item["operator"].replace("::", "__")
    task_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "TMPDIR": str(task_dir),
                "TRITON_CACHE_DIR": str(task_dir / "triton_cache"),
                "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    cmd = [sys.executable, str(BENCH / "tools/verify_single.py"), "--code", str(candidate),
           "--op", item["operator"], "--dataset", "KernelGenBench", "--timeout", str(timeout),
           "--output-json"]
    try:
        process = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout + 60)
        (task_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
        (task_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
        data = None
        for line in reversed(process.stdout.splitlines()):
            try:
                value = json.loads(line)
                if isinstance(value, dict) and "total_tests" in value:
                    data = value
                    break
            except json.JSONDecodeError:
                pass
        if data is None:
            data = {"passed": False, "total_tests": 0, "error_kind": "verifier_process",
                    "error": f"No structured result (exit {process.returncode})"}
    except subprocess.TimeoutExpired:
        data = {"passed": False, "total_tests": 0, "error_kind": "diagnostic_timeout",
                "error": f"Diagnostic exceeded {timeout + 60}s"}
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != actual:
        data = {"passed": False, "total_tests": 0, "error_kind": "snapshot_changed",
                "error": "Candidate bytes changed during verification"}
    data.update({"operator": item["operator"], "sha256": actual, "gpu": gpu,
                 "status": ("error" if data.get("error_kind") else
                            "not_verified" if not data.get("total_tests", 0) else
                            "passed" if data.get("passed") else "failed"),
                 "purpose": "diagnostic_only"})
    (task_dir / "result.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    devices = [int(x) for x in args.devices.split(",")]
    if len(devices) != len(set(devices)) or not devices or any(x < 0 for x in devices):
        raise ValueError("devices must be unique non-negative IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = collect(args.source_run, args.output)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    available = queue.Queue()
    for device in devices:
        available.put(device)
    def worker(item):
        gpu = available.get()
        try:
            return verify_one(item, args.output, gpu, args.timeout)
        finally:
            available.put(gpu)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        results = list(pool.map(worker, manifest["captured"]))
    summary = {s: sum(r["status"] == s for r in results)
               for s in ("passed", "failed", "not_verified", "error")}
    report = {"purpose": "diagnostic_only", "source_run": str(args.source_run),
              "summary": summary, "results": results, "missing_candidates": manifest["missing"],
              "collection_errors": manifest["errors"]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()

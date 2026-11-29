#!/usr/bin/env python3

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

"""Batch verify generated Triton kernels."""

import argparse
import json
import logging
import os
import sys

# Each spawned worker may import SciPy/OpenBLAS. Avoid exhausting container
# thread limits; explicit user settings remain authoritative.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Add project paths
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from test_modules import get_test_modules  # noqa: E402

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict:
    """Load YAML config file."""
    if yaml is None:
        print("Error: 'pyyaml' required. Install: pip install pyyaml")
        sys.exit(1)
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_run_scope(run_dir: Path, operators: list[str] | None):
    """Return the known task denominator and whether generation finished."""
    progress_file = run_dir / "progress.json"
    if not progress_file.exists():
        return None, False, []
    progress = json.loads(progress_file.read_text())
    known = progress.get("expected_operators") or (
        list(progress.get("operators", {})) if progress.get("end_time") else None)
    scope = set(known) if known is not None else None
    if scope is not None and operators:
        filters = set(operators)
        scope = {name for name in scope if name in filters or
                 name.replace("::", "__") in filters or
                 name.split("::", 1)[-1] in filters}
    records = progress.get("operators", {})
    issues = []
    if scope is not None:
        for name in sorted(scope):
            record = records.get(name)
            if record is None:
                issues.append({"operator": name, "kind": "missing_generation_record"})
            elif record.get("failure_kind"):
                issues.append({"operator": name, "kind": record["failure_kind"]})
            elif record.get("status") not in {"completed", "failed", "timeout"}:
                issues.append({"operator": name, "kind": "generation_not_terminal"})
    return scope, bool(progress.get("end_time")), issues


def verify_kernels(
    run_dir: Path,
    dataset: str,
    config: dict,
    device_count: int = 8,
    operators: list[str] | None = None,
    timeout: int = 600,
) -> dict:
    """Verify generated kernels using Verifier.

    Args:
        run_dir: Run directory containing kernels/
        dataset: Dataset name
        config: Config dict
        device_count: Number of GPUs
        operators: Optional specific operators to verify
        timeout: Timeout per operator

    Returns:
        Results dict
    """
    from sandbox.verifier.verifier import Verifier, VerifyConfig, VerifyRequest, Source

    kernels_dir = run_dir / "kernels"
    if not kernels_dir.exists():
        raise ValueError(f"Kernels directory not found: {kernels_dir}")

    # Get test modules
    test_modules = get_test_modules(dataset, config)

    # Setup environment
    os.environ["DISPATCH_TORCH_LIB"] = "1"
    os.environ["KERNELGENBENCH_SKIP_BOTH_TEST"] = "1"

    # Create verifier
    verify_config = VerifyConfig(
        run_name="",
        test_type="triton",
        run_dir=str(run_dir / "verification"),
        store_type="local",
        strict_check=True,
        seed=42,
        sample_id=0,
        save_log=True,
        acc_timeout=timeout,
    )

    verifier = Verifier(verify_config)
    verifier.set_modules(modules=test_modules, mode="accuracy")

    # Collect kernels to verify
    kernel_files = list(kernels_dir.glob("*.py"))
    if operators:
        filter_ops = set(operators)
        kernel_files = [f for f in kernel_files
                        if f.stem in filter_ops
                        or (dataset.startswith("KernelGenBench") and "__" in f.stem
                            and (f.stem.replace("__", "::", 1) in filter_ops
                                 or f.stem.split("__", 1)[1] in filter_ops))]

    logger.info(f"Found {len(kernel_files)} kernels to verify")

    # Prepare verification requests
    verify_requests = []
    op_names = []

    # Determine namespace: for KernelGenBench, extract from filename (namespace__opname.py)
    default_namespace = "aten"

    for kernel_file in sorted(kernel_files):
        stem = kernel_file.stem
        if dataset.startswith("KernelGenBench") and "__" in stem:
            ns, op_name = stem.split("__", 1)
            full_name = f"{ns}::{op_name}"
        else:
            op_name = stem
            full_name = f"{default_namespace}::{op_name}"

        with open(kernel_file) as f:
            kernel_code = f.read()

        selected_modules = get_test_modules(dataset, config, full_name)
        for module in selected_modules:
            if not Path(module).exists():
                raise ValueError(f"Test module not found for {full_name}: {module}")
        verify_req = VerifyRequest(
            source=[Source(
                source=kernel_code,
                function_name=full_name,
                namespace=""
            )],
            test_func=None,
            test_modules=selected_modules,
        )
        verify_requests.append(verify_req)
        op_names.append(op_name)

    if not verify_requests:
        logger.warning("No kernels to verify")
        scope, run_complete, generation_errors = get_run_scope(run_dir, operators)
        return {
            "run_name": run_dir.name,
            "dataset": dataset,
            "summary": {"total": 0, "passed": 0, "failed": 0, "errors": 0,
                        "not_verified": 0,
                        "pass_rate": "0.0%" if scope and run_complete and not generation_errors else None,
                        "pass_rate_verified": None,
                        "expected_tasks": len(scope) if scope is not None else None,
                        "missing_submissions": sorted(scope) if scope is not None else None,
                        "generation_errors": generation_errors,
                        "unreported_results": [], "run_complete": run_complete,
                        "overall_pass_rate": "0.0%" if scope and run_complete and not generation_errors else None},
            "operators": {},
        }

    # Run verification
    logger.info(f"Verifying {len(verify_requests)} kernels with {device_count} GPUs...")
    summary, results = verifier.only_verify(
        name_source_map=verify_requests,
        device_count=device_count,
    )

    # Process results
    # NOTE: Verifier uses mp.Queue which returns results in completion order,
    # not input order. Use result.op_name to map back to the correct operator.
    operators_results = {}
    passed = 0
    failed = 0
    errors = 0
    not_verified = 0
    requested_names = {r.source[0].function_name for r in verify_requests}

    for result in results:
        # Use full op_name (e.g., "aten::add") as key to avoid namespace collisions
        result_op = result.op_name
        if result_op not in requested_names:
            logger.warning("Ignoring unexpected verifier result for %s", result_op)
            continue
        if result_op in operators_results:
            raise ValueError(f"Duplicate verifier result: {result_op}")

        error_kind = (result.info or {}).get("error_kind")
        total_tests = result.info.get("total", 0) if result.info else 0
        status = ("error" if error_kind else "not_verified" if not total_tests else
                  "passed" if result.success else "failed")
        op_result = {
            "status": status,
            "total_tests": total_tests,
            "passed_tests": result.info.get("success", 0) if result.info else 0,
            "failed_tests": result.info.get("failed", 0) if result.info else 0,
        }
        if error_kind:
            op_result["error_kind"] = error_kind

        if not result.success and result.traceback:
            # Truncate traceback
            tb = result.traceback
            if len(tb) > 500:
                tb = tb[:500] + "..."
            op_result["error"] = tb

        operators_results[result_op] = op_result

        if status == "error":
            errors += 1
        elif status == "not_verified":
            not_verified += 1
        elif status == "passed":
            passed += 1
        else:
            failed += 1

    total = len(operators_results)
    tested = passed + failed
    pass_rate_verified = f"{passed / tested * 100:.1f}%" if tested else None
    unreported = sorted(requested_names - set(operators_results))
    scope, run_complete, generation_errors = get_run_scope(run_dir, operators)
    missing_submissions = sorted(scope - requested_names) if scope is not None else None
    unexpected_submissions = sorted(requested_names - scope) if scope is not None else None
    overall = (f"{passed / len(scope) * 100:.1f}%" if scope and run_complete and not unreported
               and not unexpected_submissions and not errors and not not_verified and not generation_errors
               else None)

    return {
        "run_name": run_dir.name,
        "dataset": dataset,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "not_verified": not_verified,
            "pass_rate": overall,
            "pass_rate_verified": pass_rate_verified,
            "expected_tasks": len(scope) if scope is not None else None,
            "missing_submissions": missing_submissions,
            "unexpected_submissions": unexpected_submissions,
            "generation_errors": generation_errors,
            "unreported_results": unreported,
            "run_complete": run_complete,
            "overall_pass_rate": overall,
        },
        "operators": operators_results,
    }


def main():
    parser = argparse.ArgumentParser(description="Batch verify generated Triton kernels")
    parser.add_argument(
        "--run", "-r",
        type=str,
        required=True,
        help="Run directory name to verify"
    )
    parser.add_argument(
        "--op", "-o",
        type=str,
        default=None,
        help="Specific operator(s) to verify, comma-separated"
    )
    parser.add_argument(
        "--device-count", "-d",
        type=int,
        default=8,
        help="Number of GPUs for verification (default: 8)"
    )
    parser.add_argument(
        "--timeout", "-t",
        type=int,
        default=600,
        help="Timeout per operator in seconds (default: 600)"
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=None,
        help="Path to config.yaml"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Override dataset (auto-detected from run if not specified)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging"
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load config
    config_path = args.config or (SCRIPT_DIR / "config.yaml")
    config = load_config(config_path)

    # Find run directory
    runs_dir = SCRIPT_DIR / config.get("paths", {}).get("runs", "runs")
    run_dir = runs_dir / args.run

    if not run_dir.exists():
        print(f"Error: Run directory not found: {run_dir}")
        sys.exit(1)

    # Load run config to get dataset
    dataset = args.dataset  # User override takes priority
    run_config_path = run_dir / "config.yaml"
    if run_config_path.exists():
        run_config = load_config(run_config_path)
        if not dataset:
            dataset = run_config.get("dataset")
    else:
        run_config = config

    # Try to get dataset from progress.json
    if not dataset:
        progress_path = run_dir / "progress.json"
        if progress_path.exists():
            with open(progress_path) as f:
                progress_data = json.load(f)
                dataset = progress_data.get("dataset")

    # Infer dataset from run name if needed
    if not dataset:
        run_name = args.run
        for ds in ["KernelGenBench"]:
            if ds in run_name:
                dataset = ds
                break

    if not dataset:
        print("Error: Could not determine dataset. Specify in config or run name.")
        sys.exit(1)

    # Parse operators
    operators = args.op.split(",") if args.op else None

    # Run verification
    logger.info(f"Verifying run: {args.run}")
    logger.info(f"Dataset: {dataset}")

    try:
        results = verify_kernels(
            run_dir=run_dir,
            dataset=dataset,
            config=config,
            device_count=args.device_count,
            operators=operators,
            timeout=args.timeout,
        )

        # Save results
        results_path = run_dir / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # Print summary
        s = results["summary"]
        print(f"\n{'='*50}")
        print(f"Verification Results: {args.run}")
        print(f"Dataset: {dataset}")
        print(f"Total: {s['total']}, Passed: {s['passed']}, Failed: {s['failed']}")
        print(f"Pass Rate: {s['pass_rate']}")
        print(f"Results saved to: {results_path}")
        print(f"{'='*50}")

        # Print failed operators
        if s["failed"] > 0:
            print("\nFailed operators:")
            for op, info in results["operators"].items():
                if info["status"] == "failed":
                    error = info.get("error", "Unknown error")[:100]
                    print(f"  - {op}: {error}")

    except Exception as e:
        logger.error(f"Verification failed: {e}")
        raise


if __name__ == "__main__":
    main()

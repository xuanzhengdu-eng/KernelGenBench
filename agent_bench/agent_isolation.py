"""Per-agent /tmp isolation for concurrent local agent processes.

This prevents accidental cross-task temporary-file collisions.  It is not a
security sandbox: the rest of the filesystem remains accessible as before.
"""
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def _settings(config):
    agent = config.get("agent", {}) or {}
    mode = agent.get("temp_isolation", "bwrap")
    if mode not in {"bwrap", "none"}:
        raise ValueError(f"Unknown agent.temp_isolation: {mode!r}")
    binary = agent.get("bwrap_bin", "bwrap")
    return mode, binary


def check_isolation(config):
    """Fail before launching any tasks if the configured isolation cannot run."""
    mode, binary = _settings(config)
    if mode == "none":
        logger.warning("Agent /tmp isolation disabled explicitly; absolute /tmp paths are shared")
        return
    if not shutil.which(binary):
        raise RuntimeError(f"Cannot find bubblewrap: {binary!r}; configure agent.bwrap_bin")
    cmd = [binary, "--unshare-user", "--bind", "/", "/", "--dev-bind", "/dev", "/dev",
           "--tmpfs", "/tmp", "--", "/bin/sh", "-c", "head -c 1 /dev/urandom >/dev/null"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Could not initialize per-agent /tmp isolation: {exc}") from exc
    if result.returncode:
        raise RuntimeError("Per-agent /tmp isolation unavailable; bubblewrap needs user and mount "
                           "namespaces. Check container seccomp/AppArmor settings. "
                           f"Details: {result.stderr.strip()[:500]}")


def isolate_command(cmd, workspace_dir: Path, config: dict, env: dict):
    """Bind a unique task-owned directory at /tmp for this command and its children."""
    mode, binary = _settings(config)
    if mode == "none":
        return cmd
    workspace_dir = Path(workspace_dir).resolve()
    temp_parent = workspace_dir / ".agent_tmp"
    temp_parent.mkdir(parents=True, exist_ok=True)
    task_tmp = tempfile.mkdtemp(prefix="run-", dir=temp_parent)
    env.update({"TMPDIR": "/tmp", "TMP": "/tmp", "TEMP": "/tmp",
                "TRITON_CACHE_DIR": "/tmp/triton_cache"})
    wrapped = [binary, "--unshare-user", "--bind", "/", "/", "--dev-bind", "/dev", "/dev",
               "--bind", task_tmp, "/tmp"]
    # A workspace may itself live below /tmp. Re-expose only that workspace at
    # its original path after mounting the task-private /tmp.
    if workspace_dir.is_relative_to("/tmp"):
        parents = list(reversed(list(workspace_dir.parents)))
        for parent in parents:
            if parent != Path("/tmp") and parent.is_relative_to("/tmp"):
                wrapped.extend(["--dir", str(parent)])
        wrapped.extend(["--dir", str(workspace_dir), "--bind", str(workspace_dir), str(workspace_dir)])
    return [*wrapped, "--die-with-parent", "--chdir", str(workspace_dir), "--", *cmd]

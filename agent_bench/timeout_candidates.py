"""Preserve unfinished workspace candidates as diagnostic evidence, never scores."""
import hashlib
import json
import os
import stat
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


def snapshot_candidate(workspace_dir: Path, run_dir: Path, operator: str, attempt: int):
    """Snapshot kernel.py after a task stops; do not add it to final kernels/."""
    source = Path(workspace_dir) / "kernel.py"
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(source, flags)
    except FileNotFoundError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 10 * 1024 * 1024:
            raise ValueError(f"Candidate is not a regular file under 10 MiB: {source}")
        with os.fdopen(fd, "rb") as stream:
            fd = None
            content = stream.read()
            after = os.fstat(stream.fileno())
        if (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Candidate changed during snapshot: {source}")
    finally:
        if fd is not None:
            os.close(fd)
    dest_dir = Path(run_dir) / "timeout_candidates" / operator.replace("::", "__")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"attempt_{attempt}_{uuid.uuid4().hex}.py"
    with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False) as temp:
        temp.write(content)
        temp_path = Path(temp.name)
    os.replace(temp_path, dest)
    metadata = {"operator": operator, "attempt": attempt,
                "captured_utc": datetime.now(timezone.utc).isoformat(),
                "source": str(source), "candidate": str(dest.relative_to(run_dir)),
                "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content),
                "purpose": "diagnostic_only", "verified": False}
    dest.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata

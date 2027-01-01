"""Cleanup utilities for old runs and temporary Docker images (`hgepa clean`)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

RUN_MARKER_FILENAME = ".hgepa-run"


def mark_run_dir(run_dir: Path) -> Path:
    """Write an ownership marker inside an hgepa-managed run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / RUN_MARKER_FILENAME
    marker.write_text("hgepa-run\n", encoding="utf-8")
    return marker


def clean_runs(runs_dir: Path, *, keep: int = 0) -> list[Path]:
    """Remove old hgepa-owned run directories under .runs/, preserving history.jsonl and unrelated dirs."""
    if not runs_dir.is_dir():
        return []
    run_dirs = sorted(
        (p for p in runs_dir.iterdir() if p.is_dir() and (p / RUN_MARKER_FILENAME).is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    to_remove = run_dirs[keep:] if keep > 0 else run_dirs
    removed: list[Path] = []
    for d in to_remove:
        shutil.rmtree(d)
        removed.append(d)
    cache_file = runs_dir / "cache.json"
    if keep == 0 and cache_file.is_file():
        cache_file.unlink()
    return removed


def clean_images(prefix: str = "hgepa-tmp-") -> list[str]:
    """Remove temporary Docker images that match the prefix."""
    proc = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    removed: list[str] = []
    for line in proc.stdout.splitlines():
        tag = line.strip()
        if tag.startswith(prefix):
            rm_proc = subprocess.run(
                ["docker", "rmi", tag],
                capture_output=True,
                text=True,
                check=False,
            )
            if rm_proc.returncode == 0:
                removed.append(tag)
    return removed

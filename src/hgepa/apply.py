"""Preview and apply a winning candidate with backups."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hgepa.config import HgepaConfig, resolve_editable_file


@dataclass(frozen=True)
class ApplyPlan:
    """Pinned preview state captured before asking the user to approve `hgepa apply`."""

    run_id: str
    preview: str
    candidate_hashes: dict[str, str]
    live_hashes: dict[str, str | None]


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_run_dir(config: HgepaConfig, run_id: str | None = None) -> Path:
    """Resolve a specific run directory or the latest run under .runs/."""
    runs_dir = config.optimize.runs_dir
    if run_id:
        run_dir = runs_dir / run_id
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run directory not found: {run_dir}")
        return run_dir

    latest_file = runs_dir / "latest.txt"
    if latest_file.is_file():
        latest_id = latest_file.read_text(encoding="utf-8").strip()
        candidate_dir = runs_dir / latest_id
        if candidate_dir.is_dir():
            return candidate_dir

    run_dirs = (
        sorted(
            (p for p in runs_dir.iterdir() if p.is_dir() and (p / "best").is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if runs_dir.is_dir()
        else []
    )
    if not run_dirs:
        raise FileNotFoundError(f"No completed runs found in {runs_dir}")
    return run_dirs[0]


def load_run_summary(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return {"run_id": run_dir.name}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def prepare_apply(config: HgepaConfig, run_id: str | None = None) -> ApplyPlan:
    """Resolve a run and pin the files shown in the approval preview."""
    run_dir = resolve_run_dir(config, run_id)
    summary = load_run_summary(run_dir)
    best_dir = run_dir / "best"
    if not best_dir.is_dir():
        raise FileNotFoundError(f"No best/ candidate directory in {run_dir}")

    changes: list[str] = []
    candidate_hashes: dict[str, str] = {}
    live_hashes: dict[str, str | None] = {}

    for rel in config.project.editable:
        live_path = resolve_editable_file(config.project.target, rel)
        best_path = best_dir / rel
        if not best_path.is_file():
            continue
        candidate_hashes[rel] = _sha256_path(best_path)
        live_hashes[rel] = _sha256_path(live_path) if live_path.is_file() else None
        if live_hashes[rel] is None:
            changes.append(f"  Add {rel}")
        elif live_hashes[rel] != candidate_hashes[rel]:
            changes.append(f"  Update {rel}")

    header = [
        f"Run: {summary.get('run_id', run_dir.name)}",
        f"Validation score: {summary.get('baseline_val_score', 0.0):.4f} -> "
        f"{summary.get('best_val_score', 0.0):.4f}",
        f"Live target: {config.project.target}",
        f"Winning files: {best_dir}",
    ]
    header.extend(changes or ["No live file changes."])
    return ApplyPlan(
        run_id=run_dir.name,
        preview="\n".join(header),
        candidate_hashes=candidate_hashes,
        live_hashes=live_hashes,
    )


def format_saved_changes(run_dir: Path, changed_files: tuple[str, ...]) -> str:
    """Show which files changed and where to open both versions."""
    names = ", ".join(changed_files) if changed_files else "none"
    return f"Changed files: {names}\nOriginal files: {run_dir / 'seed'}\nWinning files: {run_dir / 'best'}"


def apply_winner(
    config: HgepaConfig,
    run_id: str | None = None,
    *,
    expected_candidate_hashes: dict[str, str] | None = None,
    expected_live_hashes: dict[str, str | None] | None = None,
) -> tuple[Path, list[Path]]:
    """Back up live editable files and copy the winning candidate into live target.

    Preserves existing live file mode bits (e.g. 0755) on both backups and updated live files.
    When expected hashes are provided, verifies candidate and live state before modifying any file.
    """
    run_dir = resolve_run_dir(config, run_id)
    best_dir = run_dir / "best"
    if not best_dir.is_dir():
        raise FileNotFoundError(f"No best/ candidate directory in {run_dir}")

    planned_files: list[tuple[str, Path, Path]] = []
    for rel in config.project.editable:
        best_path = best_dir / rel
        if not best_path.is_file():
            if expected_candidate_hashes is not None and rel in expected_candidate_hashes:
                raise ValueError(
                    f"Winning candidate file missing after preview: {best_path}. "
                    "Re-run `hgepa apply` to review."
                )
            continue
        live_path = resolve_editable_file(config.project.target, rel)
        if expected_candidate_hashes is not None:
            expected_digest = expected_candidate_hashes.get(rel)
            if expected_digest is None or _sha256_path(best_path) != expected_digest:
                raise ValueError(
                    f"Winning candidate file changed after preview: {rel}. "
                    "Re-run `hgepa apply` to review."
                )
        if expected_live_hashes is not None and rel in expected_live_hashes:
            expected_live = expected_live_hashes[rel]
            actual_live = _sha256_path(live_path) if live_path.is_file() else None
            if actual_live != expected_live:
                raise ValueError(
                    f"Live target file changed after preview: {rel}. "
                    "Re-run `hgepa apply` to review."
                )
            if expected_candidate_hashes is not None and actual_live == expected_digest:
                continue
        planned_files.append((rel, best_path, live_path))

    ts = f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    backup_dir = run_dir / "backup" / ts
    backup_dir.mkdir(parents=True, exist_ok=True)

    applied: list[Path] = []
    for rel, best_path, live_path in planned_files:
        live_mode: int | None = None
        if live_path.is_file():
            live_mode = stat.S_IMODE(live_path.stat().st_mode)
            bkp_file = backup_dir / rel
            bkp_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(live_path, bkp_file)
            os.chmod(bkp_file, live_mode)
        live_path.parent.mkdir(parents=True, exist_ok=True)
        if live_mode is not None:
            shutil.copyfile(best_path, live_path)
            os.chmod(live_path, live_mode)
        else:
            shutil.copy2(best_path, live_path)
        applied.append(live_path)

    return backup_dir, applied

"""Harbor trial runner and verifier output parser."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from hgepa.config import HgepaConfig, TaskSpec


class TrialExecutionError(RuntimeError):
    """Raised when a Harbor trial fails due to execution, timeout, or invalid verifier output."""


@dataclass(frozen=True)
class TrialResult:
    task_id: str
    score: float
    diagnostics: str
    runtime_sec: float
    trial_dir: str = ""
    from_cache: bool = False
    error: str = ""


class TrialRunner(Protocol):
    """Protocol for running a candidate on a single Harbor task."""

    def run_trial(
        self,
        task: TaskSpec,
        candidate: dict[str, str],
        run_dir: Path,
        trial_label: str,
    ) -> TrialResult: ...


_COPY_IGNORE_NAMES = frozenset({".git", "__pycache__", ".DS_Store", ".venv"})


def stage_exclude_paths(config: HgepaConfig) -> tuple[Path, ...]:
    """Paths that must never be copied into candidate staging or hashed into cache."""
    return (
        config.optimize.runs_dir,
        config.bench.dir,
        config.bench.lock_file,
        config.config_path,
    )


def _resolve_excluded_dirs(
    dest_dir: Path | None = None,
    exclude_dirs: Sequence[Path] | None = None,
) -> tuple[Path, ...]:
    resolved: list[Path] = []
    if dest_dir is not None:
        resolved.append(dest_dir.resolve())
    if exclude_dirs:
        for d in exclude_dirs:
            resolved.append(Path(d).resolve())
    return tuple(dict.fromkeys(resolved))


def _is_excluded_path(path: Path, excluded: tuple[Path, ...]) -> bool:
    if not excluded:
        return False
    resolved = path.resolve()
    return any(resolved == excl or excl in resolved.parents for excl in excluded)


def _iter_stage_entries(
    base_target: Path,
    excluded: tuple[Path, ...],
) -> tuple[list[str], list[tuple[str, Path, int]]]:
    """Traverse `base_target` consistently for both staging and hashing.

    Follows symlinked directories/files (matching `shutil.copytree` semantics),
    skips ignored names and `excluded` subtrees, and avoids infinite recursion
    on symlink cycles using active-ancestor `(st_dev, st_ino)` tracking.

    Returns `(rel_dirs, file_entries)` where each file entry is `(rel_posix, path, mode)`.
    """
    base_resolved = base_target.resolve()
    root_st = base_resolved.stat()
    root_id = (root_st.st_dev, root_st.st_ino)

    rel_dirs: list[str] = []
    file_entries: list[tuple[str, Path, int]] = []

    def _walk(cur_dir: Path, rel_prefix: Path, ancestors: frozenset[tuple[int, int]]) -> None:
        for entry in sorted(cur_dir.iterdir(), key=lambda p: p.name):
            if entry.name in _COPY_IGNORE_NAMES:
                continue
            if _is_excluded_path(entry, excluded):
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            rel_path = rel_prefix / entry.name
            if stat.S_ISDIR(st.st_mode):
                dir_id = (st.st_dev, st.st_ino)
                if dir_id in ancestors:
                    continue
                rel_dirs.append(rel_path.as_posix())
                _walk(entry, rel_path, ancestors | {dir_id})
            elif stat.S_ISREG(st.st_mode):
                file_entries.append((rel_path.as_posix(), entry, stat.S_IMODE(st.st_mode)))

    _walk(base_resolved, Path(), frozenset({root_id}))
    return rel_dirs, file_entries


def candidate_hash(candidate: dict[str, str]) -> str:
    """Deterministic SHA-256 hash of a candidate dict."""
    h = hashlib.sha256()
    for key in sorted(candidate):
        h.update(key.encode("utf-8"))
        h.update(b"\0")
        h.update(candidate[key].encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def staged_candidate_hash(
    candidate: dict[str, str],
    base_target: Path | None = None,
    *,
    exclude_dirs: Sequence[Path] | None = None,
) -> str:
    """Deterministic SHA-256 hash of the actual staged candidate tree.

    Includes frozen supporting files (and their mode bits) copied from
    `base_target`, following non-cyclic symlinked directories while excluding
    ignored names and configured `exclude_dirs` (such as `.runs`), overlaid
    with `candidate`.
    """
    staged_files: dict[str, tuple[int, bytes]] = {}
    excluded = _resolve_excluded_dirs(exclude_dirs=exclude_dirs)

    if base_target is not None and base_target.is_dir():
        _, file_entries = _iter_stage_entries(base_target, excluded)
        for rel, fpath, mode in file_entries:
            staged_files[rel] = (mode, fpath.read_bytes())

    for rel_path, content in candidate.items():
        norm = Path(rel_path).as_posix()
        existing_mode = staged_files[norm][0] if norm in staged_files else 0o644
        staged_files[norm] = (existing_mode, content.encode("utf-8"))

    h = hashlib.sha256()
    for rel in sorted(staged_files):
        mode, data = staged_files[rel]
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(f"{mode:04o}".encode("ascii"))
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")
    return h.hexdigest()


def materialize_candidate(
    candidate: dict[str, str],
    dest_dir: Path,
    base_target: Path | None = None,
    *,
    overwrite: bool = True,
    exclude_dirs: Sequence[Path] | None = None,
) -> Path:
    """Write candidate files to an isolated directory (never live target).

    If base_target is a directory, its frozen sibling files (including non-cyclic
    symlinked directories and file modes) are copied first so scripts/ and
    references/ remain visible inside the container, while excluding `dest_dir`
    and any configured `exclude_dirs` (such as `.runs`).
    """
    if dest_dir.exists():
        if not overwrite:
            return dest_dir
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    excluded = _resolve_excluded_dirs(dest_dir=dest_dir, exclude_dirs=exclude_dirs)
    if base_target is not None and base_target.is_dir():
        rel_dirs, file_entries = _iter_stage_entries(base_target, excluded)
        for rel_dir in rel_dirs:
            (dest_dir / rel_dir).mkdir(parents=True, exist_ok=True)
        for rel, src_path, mode in file_entries:
            out_path = dest_dir / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, out_path)
            os.chmod(out_path, mode)
    for rel_path, content in candidate.items():
        out_path = (dest_dir / rel_path).resolve()
        try:
            out_path.relative_to(dest_dir.resolve())
        except ValueError as exc:
            raise ValueError(f"Candidate path escapes staging dir: {rel_path!r}") from exc
        out_path.parent.mkdir(parents=True, exist_ok=True)
        existing_mode = stat.S_IMODE(out_path.stat().st_mode) if out_path.is_file() else None
        out_path.write_text(content, encoding="utf-8")
        if existing_mode is not None:
            os.chmod(out_path, existing_mode)
    return dest_dir


def parse_reward(text: str) -> float:
    """Parse a finite float reward in [0.0, 1.0] from reward.txt text.

    Raises ValueError on empty, malformed, non-finite, or out-of-range rewards.
    Legitimate 0 / 0.0 scores return 0.0 cleanly.
    """
    non_empty = [line.strip() for line in text.splitlines() if line.strip()]
    if not non_empty:
        raise ValueError("empty reward.txt")
    if len(non_empty) != 1:
        raise ValueError(
            f"malformed reward.txt: expected single numeric value, got {len(non_empty)} lines"
        )
    token = non_empty[0]
    try:
        val = float(token)
    except ValueError as exc:
        raise ValueError(f"malformed reward value: {token!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"non-finite reward value: {token!r}")
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"out-of-range reward value {val!r} (expected [0.0, 1.0])")
    return val


def _read_exception_summary(exc_path: Path) -> str:
    exc_text = exc_path.read_text(encoding="utf-8", errors="replace").strip()
    if not exc_text:
        return ""
    return exc_text.splitlines()[-1][:400]


def find_verifier_outputs(job_dir: Path) -> tuple[float, str, Path | None, str]:
    """Locate verifier/reward.txt and verifier/diagnostics.txt inside a Harbor job dir."""
    reward_files = sorted(job_dir.rglob("verifier/reward.txt"))
    if not reward_files:
        exc_files = sorted(job_dir.rglob("exception.txt"))
        for exc_file in exc_files:
            last_line = _read_exception_summary(exc_file)
            if last_line:
                return (
                    0.0,
                    f"FAIL: harbor trial exception: {last_line}",
                    exc_file.parent,
                    f"trial_exception: {last_line}",
                )
        return 0.0, "FAIL: missing verifier/reward.txt", None, "missing_reward"

    reward_path = reward_files[0]
    verifier_dir = reward_path.parent
    trial_dir = verifier_dir.parent

    trial_exc = trial_dir / "exception.txt"
    if trial_exc.is_file():
        last_line = _read_exception_summary(trial_exc)
        if last_line:
            return (
                0.0,
                f"FAIL: harbor trial exception: {last_line}",
                trial_dir,
                f"trial_exception: {last_line}",
            )

    try:
        score = parse_reward(reward_path.read_text(encoding="utf-8", errors="replace"))
    except ValueError as exc:
        return (
            0.0,
            f"FAIL: invalid verifier/reward.txt: {exc}",
            trial_dir,
            f"invalid_reward: {exc}",
        )

    diag_path = verifier_dir / "diagnostics.txt"
    if diag_path.is_file():
        diagnostics = diag_path.read_text(encoding="utf-8", errors="replace").strip()
    else:
        stdout_path = verifier_dir / "test-stdout.txt"
        if stdout_path.is_file():
            snippet = stdout_path.read_text(encoding="utf-8", errors="replace").strip()
            diagnostics = snippet[-1000:] if snippet else "FAIL: missing diagnostics.txt"
        else:
            diagnostics = (
                "PASS: reward >= 1.0 (no diagnostics.txt)"
                if score >= 1.0
                else "FAIL: missing diagnostics.txt"
            )

    return score, diagnostics, trial_dir, ""


class HarborTrialRunner:
    """Runs Harbor CLI jobs in Docker for a given candidate and task."""

    def __init__(self, config: HgepaConfig) -> None:
        self.config = config

    def build_command(
        self,
        task: TaskSpec,
        cand_dir: Path,
        jobs_dir: Path,
        job_name: str,
    ) -> list[str]:
        cmd = [
            "harbor",
            "run",
            "--path",
            str(task.path),
            "--agent",
            self.config.player.harbor_agent,
            "--jobs-dir",
            str(jobs_dir),
            "--job-name",
            job_name,
            "--n-concurrent",
            str(self.config.player.n_concurrent),
            "--yes",
            "--quiet",
        ]
        if self.config.player.model:
            cmd.extend(["--model", self.config.player.model])

        if self.config.project.mount_target:
            mounts = [
                {
                    "type": "bind",
                    "source": str(cand_dir),
                    "target": self.config.project.mount_target,
                    "read_only": True,
                }
            ]
            cmd.extend(["--mounts", json.dumps(mounts)])
        elif (cand_dir / "SKILL.md").is_file():
            cmd.extend(["--skill", str(cand_dir)])

        if self.config.player.extra_args:
            cmd.extend(self.config.player.extra_args)

        return cmd

    def run_trial(
        self,
        task: TaskSpec,
        candidate: dict[str, str],
        run_dir: Path,
        trial_label: str,
    ) -> TrialResult:
        exclude_dirs = stage_exclude_paths(self.config)
        cand_digest = staged_candidate_hash(
            candidate,
            base_target=self.config.project.target,
            exclude_dirs=exclude_dirs,
        )[:12]
        cand_dir = materialize_candidate(
            candidate,
            run_dir / "candidates" / cand_digest,
            base_target=self.config.project.target,
            overwrite=False,
            exclude_dirs=exclude_dirs,
        )
        jobs_dir = run_dir / "harbor_jobs"
        jobs_dir.mkdir(parents=True, exist_ok=True)
        safe_task = task.task_id.replace("/", "_")
        job_name = f"{trial_label}_{safe_task}_{cand_digest}"
        cmd = self.build_command(task, cand_dir, jobs_dir, job_name)

        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.player.timeout_sec + 120,
                check=False,
            )
            elapsed = round(time.monotonic() - t0, 3)
        except subprocess.TimeoutExpired:
            elapsed = round(time.monotonic() - t0, 3)
            return TrialResult(
                task_id=task.task_id,
                score=0.0,
                diagnostics=f"FAIL: harbor run timed out after {elapsed:.1f}s",
                runtime_sec=elapsed,
                error=f"timeout: harbor run timed out after {elapsed:.1f}s",
            )
        except FileNotFoundError:
            elapsed = round(time.monotonic() - t0, 3)
            return TrialResult(
                task_id=task.task_id,
                score=0.0,
                diagnostics="FAIL: harbor CLI not found in PATH",
                runtime_sec=elapsed,
                error="harbor_not_found: harbor CLI not found in PATH",
            )

        job_dir = jobs_dir / job_name
        score, diagnostics, trial_dir, verifier_err = find_verifier_outputs(job_dir)
        err = verifier_err
        if proc.returncode != 0:
            proc_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[-500:]
            if not err:
                err = f"harbor_exit_{proc.returncode}: {proc_err}"
                diagnostics = f"FAIL: harbor exited {proc.returncode}: {proc_err}"

        return TrialResult(
            task_id=task.task_id,
            score=score,
            diagnostics=diagnostics,
            runtime_sec=elapsed,
            trial_dir=str(trial_dir) if trial_dir else str(job_dir),
            error=err,
        )

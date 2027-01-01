"""Benchmark integrity locking (bench.lock.sha256)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

LOCK_EXIT_CODE = 2

_IGNORED_NAMES = frozenset({".DS_Store", "__pycache__", ".git", ".pytest_cache"})


class LockMismatchError(RuntimeError):
    """Raised when bench.lock.sha256 is missing or does not match current files."""


@dataclass(frozen=True)
class LockInfo:
    bench_hash: str
    files: dict[str, str]
    lock_path: Path


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_bench_files(bench_dir: Path) -> list[Path]:
    if not bench_dir.is_dir():
        return []
    result: list[Path] = []
    for p in sorted(bench_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in _IGNORED_NAMES for part in p.relative_to(bench_dir).parts):
            continue
        result.append(p)
    return result


def compute_bench_manifest(bench_dir: Path, config_path: Path) -> tuple[str, dict[str, str]]:
    """Compute per-file SHA-256 hashes and an overall bench_hash."""
    manifest: dict[str, str] = {}
    if not config_path.is_file():
        raise LockMismatchError(f"Config file missing: {config_path}")
    manifest["optimize.toml"] = _sha256_file(config_path)

    if not bench_dir.is_dir():
        raise LockMismatchError(f"Benchmark directory missing: {bench_dir}")

    for file_path in _iter_bench_files(bench_dir):
        rel = f"bench/{file_path.relative_to(bench_dir).as_posix()}"
        manifest[rel] = _sha256_file(file_path)

    combined = hashlib.sha256()
    for rel in sorted(manifest):
        combined.update(f"{manifest[rel]}  {rel}\n".encode())
    return combined.hexdigest(), manifest


def write_lock(bench_dir: Path, config_path: Path, lock_path: Path) -> LockInfo:
    """Write bench.lock.sha256 over bench/ + optimize.toml."""
    bench_hash, manifest = compute_bench_manifest(bench_dir, config_path)
    lines = [f"# hgepa-lock v1 bench_hash={bench_hash}"]
    for rel in sorted(manifest):
        lines.append(f"{manifest[rel]}  {rel}")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return LockInfo(bench_hash=bench_hash, files=manifest, lock_path=lock_path)


def read_lock(lock_path: Path) -> LockInfo:
    """Parse an existing bench.lock.sha256 file."""
    if not lock_path.is_file():
        raise LockMismatchError(f"Lock file not found: {lock_path}. Run `hgepa lock` first.")
    bench_hash = ""
    files: dict[str, str] = {}
    for raw_line in lock_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if "bench_hash=" in line:
                bench_hash = line.split("bench_hash=", 1)[1].strip().split()[0]
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise LockMismatchError(f"Malformed line in {lock_path}: {raw_line!r}")
        digest, rel = parts[0].strip(), parts[1].strip()
        files[rel] = digest
    if not files:
        raise LockMismatchError(f"Lock file is empty: {lock_path}")
    if not bench_hash:
        combined = hashlib.sha256()
        for rel in sorted(files):
            combined.update(f"{files[rel]}  {rel}\n".encode())
        bench_hash = combined.hexdigest()
    return LockInfo(bench_hash=bench_hash, files=files, lock_path=lock_path)


def verify_lock(bench_dir: Path, config_path: Path, lock_path: Path) -> LockInfo:
    """Verify current bench/ + optimize.toml match bench.lock.sha256.

    Raises LockMismatchError on any missing, added, or modified file.
    """
    locked = read_lock(lock_path)
    current_hash, current_files = compute_bench_manifest(bench_dir, config_path)

    problems: list[str] = []
    locked_keys = set(locked.files)
    current_keys = set(current_files)

    for missing in sorted(locked_keys - current_keys):
        problems.append(f"missing: {missing}")
    for added in sorted(current_keys - locked_keys):
        problems.append(f"unexpected: {added}")
    for common in sorted(locked_keys & current_keys):
        if locked.files[common] != current_files[common]:
            problems.append(f"modified: {common}")

    if problems or current_hash != locked.bench_hash:
        detail = "; ".join(problems) if problems else "bench_hash mismatch"
        raise LockMismatchError(f"Benchmark integrity check failed ({lock_path.name}): {detail}")
    return locked

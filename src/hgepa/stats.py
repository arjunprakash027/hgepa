"""Local run history and optional agent quota snapshots."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HISTORY_FILENAME = "history.jsonl"


@dataclass
class RunRecord:
    run_id: str
    timestamp: str
    command: str  # "baseline" | "run"
    bench_hash: str
    player_agent: str
    coach_mode: str
    total_trials: int
    cache_hits: int
    reflections: int
    baseline_val_score: float
    best_val_score: float
    best_train_score: float | None = None
    runtime_sec: float = 0.0
    stopped_reason: str = "completed"
    per_task_results: dict[str, dict[str, Any]] = field(default_factory=dict)
    quota_before: dict[str, Any] | None = None
    quota_after: dict[str, Any] | None = None
    quota_delta: dict[str, float] | None = None
    best_candidate_dir: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        return cls(
            run_id=str(data["run_id"]),
            timestamp=str(data["timestamp"]),
            command=str(data.get("command", "run")),
            bench_hash=str(data.get("bench_hash", "")),
            player_agent=str(data.get("player_agent", "")),
            coach_mode=str(data.get("coach_mode", "")),
            total_trials=int(data.get("total_trials", 0)),
            cache_hits=int(data.get("cache_hits", 0)),
            reflections=int(data.get("reflections", 0)),
            baseline_val_score=float(data.get("baseline_val_score", 0.0)),
            best_val_score=float(data.get("best_val_score", 0.0)),
            best_train_score=(
                float(data["best_train_score"])
                if data.get("best_train_score") is not None
                else None
            ),
            runtime_sec=float(data.get("runtime_sec", 0.0)),
            stopped_reason=str(data.get("stopped_reason", "completed")),
            per_task_results=dict(data.get("per_task_results", {})),
            quota_before=data.get("quota_before"),
            quota_after=data.get("quota_after"),
            quota_delta=data.get("quota_delta"),
            best_candidate_dir=str(data.get("best_candidate_dir", "")),
        )


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def history_path(runs_dir: Path) -> Path:
    return runs_dir / HISTORY_FILENAME


def append_history(runs_dir: Path, record: RunRecord) -> Path:
    """Append a RunRecord line to .runs/history.jsonl."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = history_path(runs_dir)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.to_json() + "\n")
    return path


def load_history(runs_dir: Path) -> list[RunRecord]:
    """Load all RunRecords from .runs/history.jsonl."""
    path = history_path(runs_dir)
    if not path.is_file():
        return []
    records: list[RunRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(RunRecord.from_dict(json.loads(line)))
    return records


def snapshot_agent_quota() -> dict[str, Any] | None:
    """Capture agent-quota --json snapshot if available; otherwise return None."""
    try:
        proc = subprocess.run(
            ["agent-quota", "--json"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def compute_quota_delta(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, float] | None:
    """Compute remaining_5h_pct delta per runner/pool between two snapshots."""
    if not before or not after:
        return None
    before_pools = {
        f"{p.get('runner')}/{p.get('pool')}": p.get("remaining_5h_pct")
        for p in before.get("pools", [])
        if p.get("remaining_5h_pct") is not None
    }
    deltas: dict[str, float] = {}
    for p in after.get("pools", []):
        key = f"{p.get('runner')}/{p.get('pool')}"
        after_val = p.get("remaining_5h_pct")
        if after_val is not None and key in before_pools:
            delta = round(float(after_val) - float(before_pools[key]), 2)
            if delta != 0.0:
                deltas[key] = delta
    return deltas

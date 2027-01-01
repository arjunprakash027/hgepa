"""Benchmark and optimize.toml scaffolding (`hgepa scaffold`)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from hgepa.config import VALID_COACH_CLIS, VALID_PLAYER_AGENTS

DEFAULT_PLAYER_MODELS: dict[str, str] = {
    "codex": "gpt-5.3-codex",
}

TASK_TOML_TEMPLATE = """schema_version = "1.3"
artifacts = []

[metadata]

[verifier]
timeout_sec = 300.0
collect = []

[verifier.env]

[agent]
timeout_sec = 300.0

[environment]
network_mode = "public"
build_timeout_sec = 300.0
os = "linux"
mcp_servers = []

[environment.env]

[solution.env]
"""

DOCKERFILE_TEMPLATE = """FROM ubuntu:24.04

WORKDIR /app
"""

INSTRUCTION_TEMPLATE = """# {task_name} ({split})

Replace this placeholder with a concrete, reproducible task that exercises the target skill or prompt.
"""

TEST_SH_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier
REWARD_FILE="/logs/verifier/reward.txt"
DIAG_FILE="/logs/verifier/diagnostics.txt"

# Replace these checks with deterministic verification of the player's output.
PASS=0
TOTAL=1
: > "$DIAG_FILE"

if [ -d /app ]; then
  echo "PASS: /app workspace exists" >> "$DIAG_FILE"
  PASS=$((PASS + 1))
else
  echo "FAIL: /app workspace missing" >> "$DIAG_FILE"
fi

awk -v p="$PASS" -v t="$TOTAL" 'BEGIN { printf "%.4f\\n", (t > 0 ? p / t : 0.0) }' > "$REWARD_FILE"
"""

OPTIMIZE_TOML_TEMPLATE = """[project]
name = {name}
target = {target}
editable = [{editable_list}]
mount_target = {mount_target}

[bench]
dir = "bench"
lock_file = "bench.lock.sha256"

[player]
agent = {agent}
model = {player_model}
n_concurrent = 1
timeout_sec = 600
extra_args = []

[coach]
mode = {coach_mode}
cli = {coach_cli}
model = ""
timeout_sec = 300

[optimize]
target_score = 0.95
max_calls = 20
minibatch_size = 2
seed = 0
runs_dir = ".runs"
"""


def _detect_editable(target: Path) -> list[str]:
    if target.is_file():
        return [target.name]
    if target.is_dir():
        for preferred in ("SKILL.md", "CLAUDE.md", "AGENTS.md", "PROMPT.md"):
            if (target / preferred).is_file():
                return [preferred]
        md_files = sorted(p.name for p in target.glob("*.md"))
        if md_files:
            return [md_files[0]]
    return ["SKILL.md"]


def _write_task(task_dir: Path, task_name: str, split: str) -> None:
    (task_dir / "environment").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)

    task_toml = task_dir / "task.toml"
    if not task_toml.exists():
        task_toml.write_text(TASK_TOML_TEMPLATE, encoding="utf-8")

    instruction_md = task_dir / "instruction.md"
    if not instruction_md.exists():
        instruction_md.write_text(
            INSTRUCTION_TEMPLATE.format(task_name=task_name, split=split),
            encoding="utf-8",
        )

    dockerfile = task_dir / "environment" / "Dockerfile"
    if not dockerfile.exists():
        dockerfile.write_text(
            DOCKERFILE_TEMPLATE,
            encoding="utf-8",
        )

    test_sh = task_dir / "tests" / "test.sh"
    if not test_sh.exists():
        test_sh.write_text(TEST_SH_TEMPLATE, encoding="utf-8")
        mode = os.stat(test_sh).st_mode
        os.chmod(test_sh, mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def scaffold_benchmark(
    dest_dir: Path,
    target: Path,
    *,
    name: str | None = None,
    agent: str = "codex",
    player_model: str | None = None,
    coach_cli: str = "codex",
    coach_mode: str = "",
    editable: list[str] | None = None,
    force: bool = False,
) -> Path:
    """Create optimize.toml, bench/train/task-01, and bench/val/task-01."""
    if agent not in VALID_PLAYER_AGENTS:
        raise ValueError(f"Unsupported player agent: {agent!r}")
    if coach_cli not in VALID_COACH_CLIS:
        raise ValueError(f"Unsupported coach CLI: {coach_cli!r}")

    dest = dest_dir.expanduser().resolve()
    target_resolved = target.expanduser().resolve()
    config_path = dest / "optimize.toml"
    if config_path.exists() and not force:
        raise FileExistsError(f"{config_path} already exists (pass --force to overwrite)")

    dest.mkdir(parents=True, exist_ok=True)
    proj_name = name or (
        target_resolved.stem if target_resolved.is_file() else target_resolved.name
    )
    editable_files = editable or _detect_editable(target_resolved)
    editable_toml = ", ".join(json.dumps(p) for p in editable_files)
    # Leave mount_target empty for SKILL.md targets so Harbor's native --skill
    # flag registers the skill with the selected player agent.
    mount_target = "" if "SKILL.md" in editable_files else f"/workspace/target/{proj_name}"
    resolved_player_model = (
        player_model if player_model is not None else DEFAULT_PLAYER_MODELS.get(agent, "")
    )

    config_path.write_text(
        OPTIMIZE_TOML_TEMPLATE.format(
            name=json.dumps(proj_name),
            target=json.dumps(str(target_resolved)),
            editable_list=editable_toml,
            mount_target=json.dumps(mount_target),
            agent=json.dumps(agent),
            player_model=json.dumps(resolved_player_model),
            coach_mode=json.dumps(coach_mode),
            coach_cli=json.dumps(coach_cli),
        ),
        encoding="utf-8",
    )

    _write_task(dest / "bench" / "train" / "task-01", "task-01", "train")
    _write_task(dest / "bench" / "val" / "task-01", "task-01", "val")

    return config_path

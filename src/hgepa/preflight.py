"""Preflight validation checks (`hgepa validate`)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hgepa.config import (
    HgepaConfig,
    discover_tasks,
    load_seed_candidate,
)
from hgepa.lock import LockMismatchError, verify_lock

RunCmdFn = Callable[[list[str]], tuple[int, str, str]]


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # "ok" | "warn" | "fail"
    detail: str


def _default_run_cmd(cmd: list[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out: {' '.join(cmd)}"


def _check_verifier_contract(test_script: Path) -> tuple[str, str]:
    if not test_script.is_file():
        return "fail", f"missing {test_script.name}"
    text = test_script.read_text(encoding="utf-8", errors="replace")
    if "reward.txt" not in text:
        return "fail", f"{test_script} does not reference reward.txt"
    if not os.access(test_script, os.X_OK):
        return "warn", f"{test_script} is not executable (chmod +x)"
    if "diagnostics.txt" not in text:
        return "warn", f"{test_script} does not write diagnostics.txt"
    return "ok", "writes reward.txt and diagnostics.txt"


def run_preflight(
    config: HgepaConfig,
    *,
    run_cmd: RunCmdFn | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    disk_usage_fn: Callable[[Path], tuple[int, int, int]] | None = None,
) -> list[CheckResult]:
    """Run all preflight checks for hgepa validate."""
    exec_cmd = run_cmd or _default_run_cmd
    results: list[CheckResult] = []

    # 1. Target & editable files
    try:
        cand = load_seed_candidate(config)
        results.append(
            CheckResult(
                "config",
                "ok",
                f"target={config.project.target} ({len(cand)} editable file(s))",
            )
        )
    except Exception as exc:
        results.append(CheckResult("config", "fail", str(exc)))

    # 2. Benchmark splits & verifier contract
    train_tasks, val_tasks = discover_tasks(config.bench.dir)
    if not train_tasks or not val_tasks:
        results.append(
            CheckResult(
                "benchmark",
                "fail",
                f"need >=1 train and >=1 val task in {config.bench.dir} "
                f"(found train={len(train_tasks)}, val={len(val_tasks)})",
            )
        )
    else:
        results.append(
            CheckResult(
                "benchmark",
                "ok",
                f"train={len(train_tasks)} task(s), val={len(val_tasks)} task(s)",
            )
        )

    for task in [*train_tasks, *val_tasks]:
        if not task.instruction_path.is_file():
            results.append(
                CheckResult(
                    f"task:{task.task_id}",
                    "fail",
                    "missing instruction.md",
                )
            )
            continue
        if not task.dockerfile_path.is_file():
            results.append(
                CheckResult(
                    f"task:{task.task_id}",
                    "fail",
                    "missing environment/Dockerfile",
                )
            )
            continue
        v_status, v_detail = _check_verifier_contract(task.test_script_path)
        results.append(CheckResult(f"verifier:{task.task_id}", v_status, v_detail))

    # 3. Lock status
    if config.bench.lock_file.is_file():
        try:
            info = verify_lock(config.bench.dir, config.config_path, config.bench.lock_file)
            results.append(CheckResult("lock", "ok", f"verified ({info.bench_hash[:12]})"))
        except LockMismatchError as exc:
            results.append(CheckResult("lock", "fail", str(exc)))
    else:
        results.append(
            CheckResult("lock", "warn", "bench.lock.sha256 not created yet; run `hgepa lock`")
        )

    # 4. Harbor CLI
    harbor_bin = which_fn("harbor")
    if harbor_bin:
        rc, out, err = exec_cmd(["harbor", "--version"])
        if rc == 0:
            results.append(CheckResult("harbor", "ok", f"harbor {out}"))
        else:
            results.append(CheckResult("harbor", "fail", err or f"exit {rc}"))
    else:
        results.append(CheckResult("harbor", "fail", "harbor CLI not found in PATH"))

    # 5. Docker daemon
    docker_bin = which_fn("docker")
    if docker_bin:
        rc, out, err = exec_cmd(["docker", "info", "--format", "{{.ServerVersion}}"])
        if rc == 0:
            results.append(CheckResult("docker", "ok", f"Docker {out}"))
        else:
            results.append(CheckResult("docker", "fail", err or "Docker daemon unreachable"))
    else:
        results.append(CheckResult("docker", "fail", "docker CLI not found in PATH"))

    # 6. Disk space
    usage = disk_usage_fn(config.root_dir) if disk_usage_fn else shutil.disk_usage(config.root_dir)
    free_gb = usage[2] / (1024**3)
    if free_gb < 1.0:
        results.append(CheckResult("disk", "fail", f"only {free_gb:.2f} GB free (< 1 GB)"))
    elif free_gb < 5.0:
        results.append(CheckResult("disk", "warn", f"{free_gb:.2f} GB free (< 5 GB recommended)"))
    else:
        results.append(CheckResult("disk", "ok", f"{free_gb:.1f} GB free"))

    # 7. Player model, Coach CLI & auth check
    if config.player.agent == "codex":
        if config.player.model:
            results.append(CheckResult("player-model", "ok", config.player.model))
        else:
            results.append(
                CheckResult(
                    "player-model",
                    "fail",
                    "player.model is required for Harbor codex (set player.model in optimize.toml)",
                )
            )

    coach_cli = config.coach.cli
    if which_fn(coach_cli):
        results.append(CheckResult("coach-cli", "ok", f"{coach_cli} available"))
    else:
        results.append(
            CheckResult("coach-cli", "warn", f"coach CLI {coach_cli!r} not found in PATH")
        )

    if config.player.agent == "codex":
        auth_json_path = os.environ.get("CODEX_AUTH_JSON_PATH", "").strip()
        force_auth_json = os.environ.get("CODEX_FORCE_AUTH_JSON", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        default_auth_json = Path.home() / ".codex" / "auth.json"
        if auth_json_path:
            if Path(auth_json_path).expanduser().is_file():
                results.append(CheckResult("auth", "ok", f"CODEX_AUTH_JSON_PATH={auth_json_path}"))
            else:
                results.append(
                    CheckResult(
                        "auth",
                        "fail",
                        f"CODEX_AUTH_JSON_PATH points to missing file: {auth_json_path}",
                    )
                )
        elif force_auth_json:
            if default_auth_json.is_file():
                results.append(
                    CheckResult("auth", "ok", f"CODEX_FORCE_AUTH_JSON -> {default_auth_json}")
                )
            else:
                results.append(
                    CheckResult(
                        "auth",
                        "fail",
                        f"CODEX_FORCE_AUTH_JSON is set but {default_auth_json} does not exist",
                    )
                )
        elif os.environ.get("OPENAI_API_KEY"):
            results.append(CheckResult("auth", "ok", "env OPENAI_API_KEY set"))
        else:
            results.append(
                CheckResult(
                    "auth",
                    "fail",
                    "Harbor codex requires OPENAI_API_KEY, CODEX_FORCE_AUTH_JSON=1 "
                    "(with ~/.codex/auth.json), or CODEX_AUTH_JSON_PATH",
                )
            )
    else:
        auth_env_hints = {
            "claude": ("ANTHROPIC_API_KEY",),
            "claude-code": ("ANTHROPIC_API_KEY",),
            "agy": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
            "antigravity-cli": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
            "pi": ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"),
        }
        needed_envs = auth_env_hints.get(config.player.agent, ())
        if needed_envs:
            present = [k for k in needed_envs if os.environ.get(k)]
            if present:
                results.append(CheckResult("auth", "ok", f"env {', '.join(present)} set"))
            else:
                results.append(
                    CheckResult(
                        "auth",
                        "warn",
                        f"unverified: no {', '.join(needed_envs)} set; Harbor container auth "
                        f"for {config.player.agent} was not verified",
                    )
                )

    if config.coach.mode == "hc" and not which_fn("hc"):
        results.append(CheckResult("herdr", "fail", "hc CLI not found for coach.mode='hc'"))

    # 8. agent-quota check
    if which_fn("agent-quota"):
        rc, out, err = exec_cmd(["agent-quota", "--json"])
        if rc == 0 and out:
            try:
                data = json.loads(out)
                runner_key = (
                    "agy"
                    if config.player.agent in ("agy", "antigravity-cli")
                    else config.player.agent.split("-")[0]
                )
                matching = [p for p in data.get("pools", []) if p.get("runner") == runner_key]
                blocked = [p for p in matching if p.get("status") in ("low", "blocked")]
                if blocked:
                    results.append(
                        CheckResult(
                            "agent-quota",
                            "fail",
                            f"runner {runner_key!r} quota low/blocked: {blocked[0].get('status')}",
                        )
                    )
                elif matching:
                    statuses = ", ".join(
                        f"{p.get('pool')}={p.get('remaining_5h_pct')}% ({p.get('status')})"
                        for p in matching
                    )
                    results.append(CheckResult("agent-quota", "ok", statuses))
                else:
                    results.append(
                        CheckResult("agent-quota", "warn", f"no quota pool for {runner_key!r}")
                    )
            except json.JSONDecodeError:
                results.append(CheckResult("agent-quota", "warn", "unparseable JSON output"))
        else:
            results.append(CheckResult("agent-quota", "warn", err or "agent-quota check failed"))
    else:
        results.append(CheckResult("agent-quota", "warn", "agent-quota CLI not found"))

    return results


def format_preflight(results: list[CheckResult]) -> str:
    icons = {"ok": "PASS", "warn": "WARN", "fail": "FAIL"}
    lines = [f"[{icons.get(r.status, r.status)}] {r.name}: {r.detail}" for r in results]
    n_fail = sum(1 for r in results if r.status == "fail")
    n_warn = sum(1 for r in results if r.status == "warn")
    lines.append(f"\nSummary: {len(results)} checks, {n_fail} failed, {n_warn} warnings")
    return "\n".join(lines)

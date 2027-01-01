"""Acceptance tests for review blockers 1-3 (Codex/Harbor defaults, coach sandbox/handoff, isolation/clean)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from hgepa.clean import clean_runs, mark_run_dir
from hgepa.coach import HeadlessCoach, HerdrCoach
from hgepa.config import CoachConfig, discover_tasks, load_config
from hgepa.harbor_runner import (
    HarborTrialRunner,
    materialize_candidate,
    stage_exclude_paths,
    staged_candidate_hash,
)
from hgepa.herdr_space import HerdrSpaceSession
from hgepa.lock import write_lock
from hgepa.preflight import run_preflight
from hgepa.scaffold import scaffold_benchmark


def test_scaffold_codex_defaults_and_preflight_model_and_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / 'my "quoted" skill'
    target.mkdir()
    (target / "SKILL.md").write_text("# Skill\n", encoding="utf-8")

    eval_dir = tmp_path / "eval"
    cfg_path = scaffold_benchmark(eval_dir, target, agent="codex")
    cfg = load_config(cfg_path)

    # #1 & #6 & #11: non-empty default codex model, empty mount_target -> --skill, valid TOML
    assert cfg.player.model != ""
    assert cfg.project.mount_target == ""
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)

    train, _ = discover_tasks(cfg.bench.dir)
    cmd = HarborTrialRunner(cfg).build_command(train[0], target, tmp_path / "jobs", "j1")
    assert "--skill" in cmd
    assert "--mounts" not in cmd
    assert "--model" in cmd

    # #8: preflight fails when no Harbor Codex credentials are configured
    for var in ("OPENAI_API_KEY", "CODEX_FORCE_AUTH_JSON", "CODEX_AUTH_JSON_PATH"):
        monkeypatch.delenv(var, raising=False)

    def ok_cmd(c: list[str]) -> tuple[int, str, str]:
        if c[0] == "harbor":
            return 0, "0.20.0", ""
        if c[:2] == ["docker", "info"]:
            return 0, "29.8.2", ""
        if c[0] == "agent-quota":
            return (
                0,
                json.dumps(
                    {
                        "pools": [
                            {
                                "runner": "codex",
                                "pool": "codex",
                                "remaining_5h_pct": 80,
                                "status": "ok",
                            }
                        ]
                    }
                ),
                "",
            )
        return 0, "", ""

    res_no_auth = {
        r.name: r
        for r in run_preflight(
            cfg,
            run_cmd=ok_cmd,
            which_fn=lambda name: f"/usr/bin/{name}",
            disk_usage_fn=lambda _: (100 * 1024**3, 50 * 1024**3, 50 * 1024**3),
        )
    }
    assert res_no_auth["auth"].status == "fail"
    assert res_no_auth["player-model"].status == "ok"

    # Passes with CODEX_AUTH_JSON_PATH pointing to an existing file
    auth_file = tmp_path / "auth.json"
    auth_file.write_text('{"OPENAI_API_KEY": "k"}', encoding="utf-8")
    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", str(auth_file))
    res_with_auth = {
        r.name: r
        for r in run_preflight(
            cfg,
            run_cmd=ok_cmd,
            which_fn=lambda name: f"/usr/bin/{name}",
            disk_usage_fn=lambda _: (100 * 1024**3, 50 * 1024**3, 50 * 1024**3),
        )
    }
    assert res_with_auth["auth"].status == "ok"

    # #1: empty player.model for codex fails preflight
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace(f'model = "{cfg.player.model}"', 'model = ""'),
        encoding="utf-8",
    )
    cfg_empty_model = load_config(cfg_path)
    res_no_model = {
        r.name: r
        for r in run_preflight(
            cfg_empty_model,
            run_cmd=ok_cmd,
            which_fn=lambda name: f"/usr/bin/{name}",
            disk_usage_fn=lambda _: (100 * 1024**3, 50 * 1024**3, 50 * 1024**3),
        )
    }
    assert res_no_model["player-model"].status == "fail"


def test_headless_codex_gets_writable_isolated_codex_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_src_codex = tmp_path / "host-codex"
    fake_src_codex.mkdir()
    (fake_src_codex / "auth.json").write_text('{"token":"x"}', encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(fake_src_codex))

    captured_env: dict[str, str] = {}

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_env.update(kwargs.get("env") or {})
        assert (Path(captured_env["CODEX_HOME"]) / "auth.json").is_file()
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="<<<FILE:SKILL.md>>>\nImproved\n<<<END_FILE>>>\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    coach = HeadlessCoach(config=CoachConfig(mode="headless", cli="codex"), run_dir=tmp_path)
    out = coach.propose({"SKILL.md": "Old"}, {"SKILL.md": []}, ["SKILL.md"])
    assert out == {"SKILL.md": "Improved\n"}

    isolated_home = Path(captured_env["CODEX_HOME"])
    assert isolated_home != fake_src_codex
    assert isolated_home.is_relative_to((tmp_path / "coach-work-1").resolve())
    assert not (tmp_path / "coach-work-1").exists()


def test_herdr_codex_flags_codex_home_partial_handoff_and_diff_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wait_calls = 0
    launch_argv: list[str] = []
    handoff = tmp_path / "coach-work-1" / "reflect-1.out.md"

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal wait_calls
        if cmd[:2] == ["hc", "run"]:
            launch_argv.extend(cmd)
            # Simulate a partial/in-progress write right after launch
            handoff.parent.mkdir(parents=True, exist_ok=True)
            handoff.write_text("<<<FILE:SKILL.md>>>\nPartial...", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if cmd[:2] == ["hc", "wait"]:
            wait_calls += 1
            if wait_calls == 2:
                # Complete the handoff on the second wait cycle
                handoff.write_text(
                    "<<<FILE:SKILL.md>>>\nComplete fix\n<<<END_FILE>>>\n",
                    encoding="utf-8",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if cmd[:2] == ["hc", "get"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"live": True, "state": "working"}), stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    session = HerdrSpaceSession(
        space_name="test-space",
        space_id="sp_1",
        changes_log=tmp_path / "skill-changes.log",
    )
    coach = HerdrCoach(
        config=CoachConfig(mode="hc", cli="codex", timeout_sec=30),
        run_dir=tmp_path,
        workdir=tmp_path,
        space_id="sp_1",
        space_session=session,
    )
    full_cand = {"SKILL.md": "Old\n", "references/guide.md": "Keep me\n"}
    out = coach.propose(full_cand, {"SKILL.md": []}, ["SKILL.md"])

    # #3: --full-auto removed; external sandbox uses --dangerously-bypass-approvals-and-sandbox
    assert "--full-auto" not in launch_argv
    assert "--dangerously-bypass-approvals-and-sandbox" in launch_argv
    assert any(arg.startswith("CODEX_HOME=") for arg in launch_argv)
    # #9: did NOT kill pane on partial write; waited until <<<END_FILE>>> completed
    assert wait_calls == 2
    assert out == {"SKILL.md": "Complete fix\n"}
    # #13: untouched component not shown as changed/deleted in skill-changes.log
    diff_log = session.changes_log.read_text(encoding="utf-8")
    assert "SKILL.md" in diff_log
    assert "references/guide.md" not in diff_log


def test_nested_bench_excluded_from_stage_and_cache(tmp_path: Path) -> None:
    proj = tmp_path / "project"
    proj.mkdir()
    (proj / "SKILL.md").write_text("# Project Skill\n", encoding="utf-8")
    (proj / "helper.py").write_text("print('ok')\n", encoding="utf-8")

    # Project-local bench/ directly inside project.target
    cfg_path = scaffold_benchmark(proj, proj, agent="codex")
    cfg = load_config(cfg_path)
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)

    excludes = stage_exclude_paths(cfg)
    cand = {"SKILL.md": "# Project Skill\n"}
    digest_before = staged_candidate_hash(cand, base_target=proj, exclude_dirs=excludes)
    staged = materialize_candidate(
        cand, tmp_path / "staged", base_target=proj, exclude_dirs=excludes
    )

    assert (staged / "SKILL.md").is_file()
    assert (staged / "helper.py").is_file()
    assert not (staged / "bench").exists()
    assert not (staged / "optimize.toml").exists()
    assert not (staged / "bench.lock.sha256").exists()

    # Mutating a grader under bench/ must not change staged_candidate_hash
    test_sh = proj / "bench" / "train" / "task-01" / "tests" / "test.sh"
    test_sh.write_text(
        "#!/usr/bin/env bash\necho 0 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )
    digest_after = staged_candidate_hash(cand, base_target=proj, exclude_dirs=excludes)
    assert digest_after == digest_before


def test_clean_runs_removes_owned_including_incomplete_and_preserves_unrelated(
    tmp_path: Path,
) -> None:
    runs_dir = tmp_path / ".runs"
    completed = runs_dir / "run-completed"
    incomplete = runs_dir / "run-crashed"
    unrelated = runs_dir / "my-notes"

    mark_run_dir(completed)
    (completed / "summary.json").write_text("{}", encoding="utf-8")
    mark_run_dir(incomplete)  # no summary.json (simulates crashed/incomplete run)
    unrelated.mkdir(parents=True)
    (unrelated / "keep.txt").write_text("important", encoding="utf-8")
    (runs_dir / "history.jsonl").write_text("{}\n", encoding="utf-8")

    removed = clean_runs(runs_dir, keep=0)
    assert {p.name for p in removed} == {"run-completed", "run-crashed"}
    assert unrelated.is_dir()
    assert (unrelated / "keep.txt").read_text(encoding="utf-8") == "important"
    assert (runs_dir / "history.jsonl").is_file()

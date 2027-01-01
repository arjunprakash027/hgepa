"""Tests for coach parsing and modes, Harbor runner, preflight, clean, and CLI."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from hgepa.clean import clean_runs, mark_run_dir
from hgepa.cli import main
from hgepa.coach import (
    CoachError,
    HeadlessCoach,
    HerdrCoach,
    _prepare_codex_home,
    parse_coach_output,
)
from hgepa.config import CoachConfig, load_config
from hgepa.harbor_runner import (
    HarborTrialRunner,
    find_verifier_outputs,
    parse_reward,
)
from hgepa.lock import write_lock
from hgepa.preflight import run_preflight
from hgepa.scaffold import scaffold_benchmark


def test_parse_coach_output_enforces_editable_allowlist() -> None:
    raw = (
        "<<<FILE:SKILL.md>>>\nUpdated skill\n<<<END_FILE>>>\n"
        "<<<FILE:bench/train/task-01/tests/test.sh>>>\nHACKED\n<<<END_FILE>>>\n"
    )
    fallback = {"SKILL.md": "Original"}
    parsed = parse_coach_output(raw, ["SKILL.md"], fallback)
    assert parsed == {"SKILL.md": "Updated skill\n"}
    assert "bench/train/task-01/tests/test.sh" not in parsed


def test_parse_coach_output_rejects_unformatted_chatter() -> None:
    with pytest.raises(CoachError, match="did not contain any valid"):
        parse_coach_output("Sorry, I cannot help with that.", ["SKILL.md"], {"SKILL.md": "Old"})


def test_headless_coach_writes_in_and_out_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert "codex" in cmd
        idx = cmd.index("codex")
        assert cmd[idx : idx + 2] == ["codex", "exec"]
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="<<<FILE:SKILL.md>>>\nBetter text\n<<<END_FILE>>>\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    coach = HeadlessCoach(config=CoachConfig(mode="headless", cli="codex"), run_dir=tmp_path)
    out = coach.propose(
        {"SKILL.md": "Old"},
        {"SKILL.md": [{"Feedback": "FAIL: needs clarity"}]},
        ["SKILL.md"],
    )
    assert out == {"SKILL.md": "Better text\n"}
    assert coach.reflection_count == 1
    assert (tmp_path / "reflect-1.in.md").is_file()
    assert (tmp_path / "reflect-1.out.md").is_file()
    assert not (tmp_path / "coach-work-1").exists()
    assert not (tmp_path / "reflect-1.sb").exists()


def test_herdr_coach_file_handoff_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[:2] == ["hc", "run"]:
            # Simulate agent writing reflect-1.out.md
            (tmp_path / "reflect-1.out.md").write_text(
                "<<<FILE:SKILL.md>>>\nHerdr updated\n<<<END_FILE>>>\n",
                encoding="utf-8",
            )
            assert "--no-daemon" in cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    coach = HerdrCoach(
        config=CoachConfig(mode="hc", cli="codex"),
        run_dir=tmp_path,
        workdir=tmp_path,
    )
    out = coach.propose(
        {"SKILL.md": "Old"},
        {"SKILL.md": [{"Feedback": "FAIL: fix it"}]},
        ["SKILL.md"],
    )
    assert out == {"SKILL.md": "Herdr updated\n"}
    assert [c[:2] for c in calls] == [
        ["hc", "run"],
        ["hc", "kill"],
        ["hc", "rm"],
    ]
    assert not (tmp_path / "coach-work-1").exists()
    assert not (tmp_path / "reflect-1.sb").exists()


def test_herdr_coach_errors_if_out_file_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["hc", "get"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps({"live": False, "state": "exited"}), stderr=""
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    coach = HerdrCoach(
        config=CoachConfig(mode="hc", cli="agy"),
        run_dir=tmp_path,
        workdir=tmp_path,
    )
    with pytest.raises(CoachError, match="without writing"):
        coach.propose({"SKILL.md": "Old"}, {"SKILL.md": []}, ["SKILL.md"])
    assert not (tmp_path / "coach-work-1").exists()
    assert not (tmp_path / "reflect-1.sb").exists()


def test_prepare_codex_home_strips_hooks_and_trusts_workdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_codex = tmp_path / "src-codex"
    src_codex.mkdir()
    (src_codex / "auth.json").write_text('{"token":"ok"}', encoding="utf-8")
    (src_codex / "config.toml").write_text(
        'model = "gpt-5.3-codex"\n'
        'model_reasoning_effort = "medium"\n'
        "[[hooks.PreToolUse]]\n"
        'matcher = "Bash"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("CODEX_HOME", str(src_codex))

    workdir = tmp_path / "coach-work-1"
    codex_home = _prepare_codex_home(workdir)

    assert (codex_home / "auth.json").read_text(encoding="utf-8") == '{"token":"ok"}'
    cfg_text = (codex_home / "config.toml").read_text(encoding="utf-8")
    assert 'model = "gpt-5.3-codex"' in cfg_text
    assert 'model_reasoning_effort = "medium"' in cfg_text
    assert "hooks" not in cfg_text
    assert f"[projects.{json.dumps(str(workdir.resolve()))}]" in cfg_text
    assert 'trust_level = "trusted"' in cfg_text


def test_harbor_runner_command_and_verifier_parser(tmp_path: Path) -> None:
    target = tmp_path / "skill"
    target.mkdir()
    (target / "SKILL.md").write_text("hi\n", encoding="utf-8")
    cfg_path = scaffold_benchmark(tmp_path / "eval", target, agent="agy")
    cfg = load_config(cfg_path)

    runner = HarborTrialRunner(cfg)
    task_dir = cfg.bench.dir / "train" / "task-01"
    from hgepa.config import discover_tasks

    train, _ = discover_tasks(cfg.bench.dir)
    cmd = runner.build_command(train[0], target, tmp_path / "jobs", "job1")
    assert "antigravity-cli" in cmd
    assert "--skill" in cmd
    assert "--mounts" not in cmd
    assert str(task_dir) in cmd

    # Verifier output parsing
    vdir = tmp_path / "jobs" / "job1" / "trial-1" / "verifier"
    vdir.mkdir(parents=True)
    (vdir / "reward.txt").write_text("0.75\n", encoding="utf-8")
    (vdir / "diagnostics.txt").write_text("PASS: step 1\nFAIL: step 2\n", encoding="utf-8")
    score, diag, trial_dir, err = find_verifier_outputs(tmp_path / "jobs" / "job1")
    assert score == 0.75
    assert "FAIL: step 2" in diag
    assert trial_dir == vdir.parent
    assert err == ""
    assert parse_reward("0.0") == 0.0
    for bad in ("1.5", "-0.1", "nan", "inf", "not-a-number", ""):
        with pytest.raises(ValueError):
            parse_reward(bad)


def test_materialize_candidate_preserves_frozen_siblings(tmp_path: Path) -> None:
    from hgepa.harbor_runner import materialize_candidate

    target = tmp_path / "live"
    (target / "scripts").mkdir(parents=True)
    (target / "SKILL.md").write_text("old", encoding="utf-8")
    (target / "scripts" / "helper.py").write_text("print('frozen')\n", encoding="utf-8")

    staged = materialize_candidate(
        {"SKILL.md": "new"},
        tmp_path / "staged",
        base_target=target,
    )
    assert (staged / "SKILL.md").read_text(encoding="utf-8") == "new"
    assert (staged / "scripts" / "helper.py").read_text(encoding="utf-8") == "print('frozen')\n"


def test_preflight_checks_all_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    target = tmp_path / "skill"
    target.mkdir()
    (target / "SKILL.md").write_text("hi\n", encoding="utf-8")
    cfg_path = scaffold_benchmark(tmp_path / "eval", target, agent="codex")
    cfg = load_config(cfg_path)
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)

    quota_json = json.dumps(
        {
            "pools": [
                {
                    "runner": "codex",
                    "pool": "codex",
                    "remaining_5h_pct": 85.0,
                    "status": "ok",
                }
            ]
        }
    )

    def fake_cmd(cmd: list[str]) -> tuple[int, str, str]:
        if cmd[0] == "harbor":
            return 0, "0.20.0", ""
        if cmd[:2] == ["docker", "info"]:
            return 0, "29.8.2", ""
        if cmd[0] == "agent-quota":
            return 0, quota_json, ""
        return 0, "", ""

    results = run_preflight(
        cfg,
        run_cmd=fake_cmd,
        which_fn=lambda name: f"/usr/bin/{name}",
        disk_usage_fn=lambda _: (100 * 1024**3, 50 * 1024**3, 50 * 1024**3),
    )
    assert all(r.status == "ok" for r in results), results


def test_cli_skill_and_clean(tmp_path: Path, capsys: Any) -> None:
    assert main(["--skill"]) == 0
    skill_text = capsys.readouterr().out
    assert "grilling" in skill_text
    assert "hgepa lock" in skill_text
    assert "~/Drive/projects/evals/" in skill_text

    runs_dir = tmp_path / ".runs"
    mark_run_dir(runs_dir / "run-1")
    mark_run_dir(runs_dir / "run-2")
    (runs_dir / "unrelated-notes").mkdir(parents=True)
    (runs_dir / "history.jsonl").write_text("{}\n", encoding="utf-8")
    removed = clean_runs(runs_dir, keep=1)
    assert len(removed) == 1
    assert (runs_dir / "unrelated-notes").is_dir()
    assert (runs_dir / "history.jsonl").is_file()

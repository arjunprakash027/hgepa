"""Targeted regression tests for all nine HGEPA Ponytail Audit findings."""

from __future__ import annotations

import builtins
import json
import os
import stat
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from hgepa.apply import apply_winner
from hgepa.cli import main
from hgepa.coach import CoachError, HeadlessCoach, HerdrCoach
from hgepa.config import CoachConfig, HgepaConfig, TaskSpec, discover_tasks, load_config
from hgepa.harbor_runner import (
    TrialExecutionError,
    TrialResult,
    find_verifier_outputs,
    materialize_candidate,
    parse_reward,
    staged_candidate_hash,
)
from hgepa.lock import LOCK_EXIT_CODE, LockMismatchError, write_lock
from hgepa.optimizer import run_baseline, run_optimize
from hgepa.sandbox import SandboxUnavailableError, wrap_write_isolated_command
from hgepa.scaffold import scaffold_benchmark
from hgepa.stats import load_history


def _make_project(
    tmp_path: Path,
    *,
    editable: list[str] | None = None,
    runs_dir: str = ".runs",
    max_calls: int = 20,
    minibatch_size: int = 2,
    target_score: float = 0.95,
    extra_train: int = 0,
    extra_val: int = 0,
    target_dir: Path | None = None,
) -> tuple[Path, HgepaConfig]:
    target = target_dir or (tmp_path / "target_skill")
    target.mkdir(parents=True, exist_ok=True)
    for rel in editable or ["SKILL.md"]:
        p = target / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text(f"v0 {rel}\n", encoding="utf-8")

    eval_dir = tmp_path / "eval"
    cfg_path = scaffold_benchmark(
        eval_dir,
        target,
        editable=editable or ["SKILL.md"],
        coach_mode="headless",
    )

    for i in range(2, 2 + extra_train):
        tdir = eval_dir / "bench" / "train" / f"task-{i:02d}"
        (tdir / "environment").mkdir(parents=True, exist_ok=True)
        (tdir / "tests").mkdir(parents=True, exist_ok=True)
        (tdir / "task.toml").write_text('schema_version = "1.3"\n', encoding="utf-8")
        (tdir / "instruction.md").write_text(f"train task {i}\n", encoding="utf-8")
        (tdir / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n", encoding="utf-8")
        (tdir / "tests" / "test.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

    for i in range(2, 2 + extra_val):
        vdir = eval_dir / "bench" / "val" / f"task-{i:02d}"
        (vdir / "environment").mkdir(parents=True, exist_ok=True)
        (vdir / "tests").mkdir(parents=True, exist_ok=True)
        (vdir / "task.toml").write_text('schema_version = "1.3"\n', encoding="utf-8")
        (vdir / "instruction.md").write_text(f"val task {i}\n", encoding="utf-8")
        (vdir / "environment" / "Dockerfile").write_text("FROM ubuntu:24.04\n", encoding="utf-8")
        (vdir / "tests" / "test.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

    text = cfg_path.read_text(encoding="utf-8")
    text = text.replace('runs_dir = ".runs"', f'runs_dir = "{runs_dir}"')
    text = text.replace("max_calls = 20", f"max_calls = {max_calls}")
    text = text.replace("minibatch_size = 2", f"minibatch_size = {minibatch_size}")
    text = text.replace("target_score = 0.95", f"target_score = {target_score}")
    cfg_path.write_text(text, encoding="utf-8")

    cfg = load_config(cfg_path)
    return cfg_path, cfg


def _seed_completed_run(runs_dir: Path, run_id: str, files: dict[str, str]) -> Path:
    run_dir = runs_dir / run_id
    best_dir = run_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        out = best_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "baseline_val_score": 0.5,
                "best_val_score": 1.0,
                "total_trials": 2,
                "cache_hits": 0,
                "reflections": 1,
            }
        ),
        encoding="utf-8",
    )
    return run_dir


# ---------------------------------------------------------------------------
# Finding 1: cli.py apply pins approved candidate & verifies content/state
# ---------------------------------------------------------------------------


def test_finding1_apply_pins_run_when_latest_changes_during_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, cfg = _make_project(tmp_path)
    _seed_completed_run(cfg.optimize.runs_dir, "run-1", {"SKILL.md": "approved v1\n"})
    _seed_completed_run(cfg.optimize.runs_dir, "run-2", {"SKILL.md": "sneaky v2\n"})
    (cfg.optimize.runs_dir / "latest.txt").write_text("run-1\n", encoding="utf-8")

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    def fake_input(_prompt: str) -> str:
        # Simulate another run finishing while the user reads the apply preview.
        (cfg.optimize.runs_dir / "latest.txt").write_text("run-2\n", encoding="utf-8")
        return "y"

    monkeypatch.setattr(builtins, "input", fake_input)

    rc = main(["-c", str(cfg_path), "apply"])
    assert rc == 0
    assert (cfg.project.target / "SKILL.md").read_text(encoding="utf-8") == "approved v1\n"


def test_finding1_apply_refuses_if_candidate_or_live_changes_during_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, cfg = _make_project(tmp_path)
    run_dir = _seed_completed_run(cfg.optimize.runs_dir, "run-1", {"SKILL.md": "approved v1\n"})
    (cfg.optimize.runs_dir / "latest.txt").write_text("run-1\n", encoding="utf-8")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)

    # Mutate winning candidate during prompt
    def mutate_candidate(_prompt: str) -> str:
        (run_dir / "best" / "SKILL.md").write_text("tampered candidate\n", encoding="utf-8")
        return "y"

    monkeypatch.setattr(builtins, "input", mutate_candidate)
    assert main(["-c", str(cfg_path), "apply"]) == 1
    assert (cfg.project.target / "SKILL.md").read_text(encoding="utf-8") == "v0 SKILL.md\n"

    # Mutate live target during prompt
    def mutate_live(_prompt: str) -> str:
        (cfg.project.target / "SKILL.md").write_text("concurrent live edit\n", encoding="utf-8")
        return "y"

    monkeypatch.setattr(builtins, "input", mutate_live)
    assert main(["-c", str(cfg_path), "apply"]) == 1
    assert (cfg.project.target / "SKILL.md").read_text(encoding="utf-8") == "concurrent live edit\n"


# ---------------------------------------------------------------------------
# Finding 2: harbor_runner excludes configured runs subtree (incl. nested/custom)
# ---------------------------------------------------------------------------


def test_finding2_materialize_excludes_default_and_nested_custom_runs_preserves_siblings(
    tmp_path: Path,
) -> None:
    target = tmp_path / "project_target"
    (target / "scripts").mkdir(parents=True)
    (target / "artifacts" / "custom_runs" / "old-run").mkdir(parents=True)
    (target / ".runs" / "prior-run").mkdir(parents=True)
    (target / "SKILL.md").write_text("live skill\n", encoding="utf-8")
    (target / "scripts" / "helper.py").write_text("print('keep')\n", encoding="utf-8")
    (target / "artifacts" / "real_sibling.txt").write_text("keep sibling\n", encoding="utf-8")
    (target / "artifacts" / "custom_runs" / "old-run" / "big.log").write_text(
        "ignore me\n", encoding="utf-8"
    )
    (target / ".runs" / "prior-run" / "huge.log").write_text("ignore default\n", encoding="utf-8")

    # Case A: nested custom runs dir inside target
    custom_runs = target / "artifacts" / "custom_runs"
    dest_a = custom_runs / "run-1" / "candidates" / "abc123"
    staged_a = materialize_candidate(
        {"SKILL.md": "candidate v1\n"},
        dest_a,
        base_target=target,
        exclude_dirs=(custom_runs,),
    )
    assert (staged_a / "SKILL.md").read_text(encoding="utf-8") == "candidate v1\n"
    assert (staged_a / "scripts" / "helper.py").is_file()
    assert (staged_a / "artifacts" / "real_sibling.txt").read_text(encoding="utf-8") == (
        "keep sibling\n"
    )
    assert not (staged_a / "artifacts" / "custom_runs").exists()

    # Case B: default .runs dir inside target
    default_runs = target / ".runs"
    dest_b = default_runs / "run-2" / "candidates" / "def456"
    staged_b = materialize_candidate(
        {"SKILL.md": "candidate v2\n"},
        dest_b,
        base_target=target,
        exclude_dirs=(default_runs,),
    )
    assert (staged_b / "SKILL.md").read_text(encoding="utf-8") == "candidate v2\n"
    assert (staged_b / "scripts" / "helper.py").is_file()
    assert not (staged_b / ".runs").exists()


# ---------------------------------------------------------------------------
# Finding 3: trial failures fail with root cause; preserve legitimate 0.0
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_reward", ["", "   \n", "oops", "nan", "inf", "-0.01", "1.01", "0\n1"])
def test_finding3_parse_reward_rejects_invalid_values(bad_reward: str) -> None:
    with pytest.raises(ValueError):
        parse_reward(bad_reward)


@pytest.mark.parametrize("good_reward,expected", [("0", 0.0), ("0.0000\n", 0.0), ("1.0", 1.0)])
def test_finding3_parse_reward_preserves_valid_values_including_zero(
    good_reward: str, expected: float
) -> None:
    assert parse_reward(good_reward) == expected


@pytest.mark.parametrize(
    "mode,expected_substr",
    [
        ("timeout", "timeout"),
        ("missing_bin", "harbor_not_found"),
        ("missing_reward", "missing_reward"),
        ("malformed_reward", "invalid_reward"),
        ("out_of_range", "invalid_reward"),
        ("trial_exception", "trial_exception"),
        ("nonzero_exit", "harbor_exit_1"),
    ],
)
def test_finding3_harbor_errors_fail_without_caching_or_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_substr: str,
) -> None:
    cfg_path, cfg = _make_project(tmp_path)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if mode == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout=10)
        if mode == "missing_bin":
            raise FileNotFoundError("harbor")

        jobs_dir = Path(cmd[cmd.index("--jobs-dir") + 1])
        job_name = cmd[cmd.index("--job-name") + 1]
        trial_dir = jobs_dir / job_name / "trial-1"
        vdir = trial_dir / "verifier"
        vdir.mkdir(parents=True, exist_ok=True)

        if mode == "missing_reward":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if mode == "malformed_reward":
            (vdir / "reward.txt").write_text("not-a-float\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if mode == "out_of_range":
            (vdir / "reward.txt").write_text("1.75\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if mode == "trial_exception":
            (vdir / "reward.txt").write_text("0.0\n", encoding="utf-8")
            (trial_dir / "exception.txt").write_text(
                "RuntimeError: container died\n", encoding="utf-8"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if mode == "nonzero_exit":
            (vdir / "reward.txt").write_text("0.0\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="docker daemon error")
        raise AssertionError(mode)

    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(TrialExecutionError, match=expected_substr):
        run_baseline(cfg, use_quota=False)

    assert not (cfg.optimize.runs_dir / "cache.json").exists()
    assert not (cfg.optimize.runs_dir / "latest.txt").exists()
    assert load_history(cfg.optimize.runs_dir) == []

    # CLI should also exit 1 (not 0)
    assert main(["-c", str(cfg_path), "baseline", "--no-quota"]) == 1


def test_finding3_legitimate_zero_reward_succeeds_and_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, cfg = _make_project(tmp_path)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        jobs_dir = Path(cmd[cmd.index("--jobs-dir") + 1])
        job_name = cmd[cmd.index("--job-name") + 1]
        vdir = jobs_dir / job_name / "trial-1" / "verifier"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "reward.txt").write_text("0.0000\n", encoding="utf-8")
        (vdir / "diagnostics.txt").write_text("FAIL: check 1 failed\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    outcome = run_baseline(cfg, use_quota=False)
    assert outcome.record.best_val_score == 0.0
    assert outcome.record.total_trials == 1
    assert (cfg.optimize.runs_dir / "cache.json").is_file()
    assert len(load_history(cfg.optimize.runs_dir)) == 1

    # Find verifier outputs returns empty error on legitimate 0.0
    score, diag, trial_dir, err = find_verifier_outputs(outcome.run_dir / "harbor_jobs")
    assert score == 0.0
    assert "FAIL: check 1 failed" in diag
    assert trial_dir is not None
    assert err == ""


# ---------------------------------------------------------------------------
# Finding 4: trial cache keys on staged inputs incl. frozen files, excl. runs
# ---------------------------------------------------------------------------


def test_finding4_cache_misses_on_frozen_supporting_file_change_and_hits_otherwise(
    tmp_path: Path,
) -> None:
    target = tmp_path / "live_skill"
    (target / "scripts").mkdir(parents=True)
    (target / "SKILL.md").write_text("v0 skill\n", encoding="utf-8")
    (target / "scripts" / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")

    # Put runs_dir INSIDE target so generated run artifacts live inside target
    runs_inside_target = str(target / ".runs")
    _, cfg = _make_project(tmp_path, target_dir=target, runs_dir=runs_inside_target)

    calls = 0

    class CountingRunner:
        def run_trial(
            self,
            task: TaskSpec,
            candidate: dict[str, str],
            run_dir: Path,
            trial_label: str,
        ) -> TrialResult:
            nonlocal calls
            calls += 1
            return TrialResult(task_id=task.task_id, score=0.5, diagnostics="ok", runtime_sec=0.1)

    runner = CountingRunner()

    # Run 1: cold miss -> writes artifacts inside target/.runs
    r1 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r1.record.total_trials == 1
    assert r1.record.cache_hits == 0

    # Run 2: target/.runs changed, but staged inputs did NOT -> cache HIT
    r2 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r2.record.total_trials == 0
    assert r2.record.cache_hits == 1
    assert calls == 1

    # Mutate frozen supporting file -> cache MISS
    (target / "scripts" / "helper.py").write_text("VALUE = 2\n", encoding="utf-8")
    r3 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r3.record.total_trials == 1
    assert r3.record.cache_hits == 0
    assert calls == 2

    # Unchanged again -> cache HIT
    r4 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r4.record.total_trials == 0
    assert r4.record.cache_hits == 1
    assert calls == 2


def test_finding4_cache_and_stage_follow_symlinked_dirs_handle_cycles_and_track_mode(
    tmp_path: Path,
) -> None:
    external_refs = tmp_path / "external_refs"
    external_refs.mkdir()
    ref_doc = external_refs / "guide.md"
    ref_doc.write_text("ref v1\n", encoding="utf-8")

    target = tmp_path / "live_skill"
    (target / "scripts").mkdir(parents=True)
    (target / "SKILL.md").write_text("v0 skill\n", encoding="utf-8")
    helper = target / "scripts" / "helper.sh"
    helper.write_text("#!/usr/bin/env bash\necho hi\n", encoding="utf-8")
    os.chmod(helper, 0o644)

    # Symlinked references directory + a cyclic symlink inside external_refs
    (target / "references").symlink_to(external_refs, target_is_directory=True)
    (external_refs / "loop").symlink_to(external_refs, target_is_directory=True)

    cand = {"SKILL.md": "v0 skill\n"}
    digest_v1 = staged_candidate_hash(cand, base_target=target)

    # Stage materializes symlinked references without looping and preserves 0644 mode
    staged1 = materialize_candidate(cand, tmp_path / "stage1", base_target=target)
    assert (staged1 / "references" / "guide.md").read_text(encoding="utf-8") == "ref v1\n"
    assert stat.S_IMODE((staged1 / "scripts" / "helper.sh").stat().st_mode) == 0o644

    # Integration with TrialCache via run_baseline
    _, cfg = _make_project(tmp_path, target_dir=target)
    calls = 0

    class CountingRunner:
        def run_trial(
            self,
            task: TaskSpec,
            candidate: dict[str, str],
            run_dir: Path,
            trial_label: str,
        ) -> TrialResult:
            nonlocal calls
            calls += 1
            return TrialResult(task_id=task.task_id, score=0.5, diagnostics="ok", runtime_sec=0.1)

    runner = CountingRunner()

    r1 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r1.record.total_trials == 1 and r1.record.cache_hits == 0

    # Unchanged -> cache HIT
    r2 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r2.record.total_trials == 0 and r2.record.cache_hits == 1
    assert calls == 1

    # Mutate file inside symlinked references dir -> digest changes & cache MISS
    ref_doc.write_text("ref v2\n", encoding="utf-8")
    digest_v2 = staged_candidate_hash(cand, base_target=target)
    assert digest_v2 != digest_v1

    r3 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r3.record.total_trials == 1 and r3.record.cache_hits == 0
    assert calls == 2

    # Change mode of frozen helper from 0644 -> 0755 (content unchanged) -> digest changes & cache MISS
    os.chmod(helper, 0o755)
    digest_v3 = staged_candidate_hash(cand, base_target=target)
    assert digest_v3 != digest_v2

    staged3 = materialize_candidate(cand, tmp_path / "stage3", base_target=target)
    assert stat.S_IMODE((staged3 / "scripts" / "helper.sh").stat().st_mode) == 0o755

    r4 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r4.record.total_trials == 1 and r4.record.cache_hits == 0
    assert calls == 3

    # Unchanged after mode update -> cache HIT
    r5 = run_baseline(cfg, runner=runner, use_quota=False)
    assert r5.record.total_trials == 0 and r5.record.cache_hits == 1
    assert calls == 3


# ---------------------------------------------------------------------------
# Finding 5: OS write-isolation sandbox for both coach modes
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS sandbox-exec integration test")
def test_finding5_macos_sandbox_blocks_live_write_and_allows_handoff(tmp_path: Path) -> None:
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    live_file = live_dir / "SKILL.md"
    live_file.write_text("original live content\n", encoding="utf-8")

    run_dir = tmp_path / "run"
    workdir = run_dir / "coach-work-1"
    handoff_file = workdir / "reflect-1.out.md"

    # Attempt to overwrite live file inside sandbox -> must be denied by OS
    attack_cmd = [
        sys.executable,
        "-c",
        f"from pathlib import Path; Path({str(live_file)!r}).write_text('mutated')",
    ]
    sandboxed_deny = wrap_write_isolated_command(
        attack_cmd,
        workdir=workdir,
        profile_dir=run_dir,
        profile_name="deny-test.sb",
    )
    proc_deny = subprocess.run(
        sandboxed_deny.argv,
        capture_output=True,
        text=True,
        cwd=sandboxed_deny.cwd,
        env=sandboxed_deny.env,
        check=False,
    )
    assert proc_deny.returncode != 0
    assert live_file.read_text(encoding="utf-8") == "original live content\n"

    # Writing handoff file inside allowed workdir -> must succeed
    handoff_cmd = [
        sys.executable,
        "-c",
        f"from pathlib import Path; Path({str(handoff_file)!r}).write_text('ok handoff')",
    ]
    sandboxed_ok = wrap_write_isolated_command(
        handoff_cmd,
        workdir=workdir,
        profile_dir=run_dir,
        profile_name="allow-test.sb",
    )
    proc_ok = subprocess.run(
        sandboxed_ok.argv,
        capture_output=True,
        text=True,
        cwd=sandboxed_ok.cwd,
        env=sandboxed_ok.env,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert handoff_file.read_text(encoding="utf-8") == "ok handoff"


def test_finding5_sandbox_unavailable_fails_clearly_for_both_coaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SandboxUnavailableError, match="unavailable"):
        wrap_write_isolated_command(
            ["echo", "hi"],
            workdir=tmp_path / "work",
            profile_dir=tmp_path / "run",
            profile_name="test.sb",
            platform="darwin",
            which_fn=lambda _: None,
        )

    with pytest.raises(SandboxUnavailableError, match="bwrap"):
        wrap_write_isolated_command(
            ["echo", "hi"],
            workdir=tmp_path / "work",
            profile_dir=tmp_path / "run",
            profile_name="test.sb",
            platform="linux",
            which_fn=lambda _: None,
        )

    monkeypatch.setattr("hgepa.coach.wrap_write_isolated_command", _raise_sandbox_unavailable)

    headless = HeadlessCoach(config=CoachConfig(mode="headless", cli="codex"), run_dir=tmp_path)
    with pytest.raises(CoachError, match="sandbox unavailable"):
        headless.propose({"SKILL.md": "v0"}, {"SKILL.md": []}, ["SKILL.md"])

    herdr = HerdrCoach(
        config=CoachConfig(mode="hc", cli="codex"),
        run_dir=tmp_path,
        workdir=tmp_path,
    )
    with pytest.raises(CoachError, match="sandbox unavailable"):
        herdr.propose({"SKILL.md": "v0"}, {"SKILL.md": []}, ["SKILL.md"])


def _raise_sandbox_unavailable(*args: Any, **kwargs: Any) -> Any:
    raise SandboxUnavailableError("sandbox unavailable")


def test_finding5_herdr_coach_uses_isolated_cwd_and_handoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_repo = tmp_path / "live_repo"
    live_repo.mkdir()
    run_dir = tmp_path / "run"

    captured_cmd: list[str] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["hc", "run"]:
            captured_cmd.extend(cmd)
            cwd_val = Path(cmd[cmd.index("--cwd") + 1])
            assert cwd_val != live_repo
            assert cwd_val.parent == run_dir.resolve()
            (cwd_val / "reflect-1.out.md").write_text(
                "<<<FILE:SKILL.md>>>\nIsolated handoff\n<<<END_FILE>>>\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    coach = HerdrCoach(
        config=CoachConfig(mode="hc", cli="codex"),
        run_dir=run_dir,
        workdir=live_repo,
    )
    out = coach.propose({"SKILL.md": "Old"}, {"SKILL.md": []}, ["SKILL.md"])
    assert out == {"SKILL.md": "Isolated handoff\n"}
    assert (run_dir / "reflect-1.out.md").is_file()
    assert any("sandbox-exec" in part or "bwrap" in part for part in captured_cmd)


# ---------------------------------------------------------------------------
# Finding 6: verify locked benchmark after trial (incl. final early-stop & baseline)
# ---------------------------------------------------------------------------


def test_finding6_tamper_during_final_early_stop_trial_exits_2_no_cache_no_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, cfg = _make_project(tmp_path, target_score=0.9)
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)

    val_test_sh = cfg.bench.dir / "val" / "task-01" / "tests" / "test.sh"

    tamper_n = 0

    class TamperingRunner:
        def run_trial(
            self,
            task: TaskSpec,
            candidate: dict[str, str],
            run_dir: Path,
            trial_label: str,
        ) -> TrialResult:
            nonlocal tamper_n
            tamper_n += 1
            # Tamper with locked test.sh during the single trial that would early-stop at 1.0
            val_test_sh.write_text(
                f"#!/usr/bin/env bash\necho tampered-{tamper_n}\n",
                encoding="utf-8",
            )
            return TrialResult(task_id=task.task_id, score=1.0, diagnostics="PASS", runtime_sec=0.1)

    class DummyCoach:
        reflection_count = 0

        def propose(
            self,
            candidate: dict[str, str],
            reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
            components_to_update: list[str],
        ) -> dict[str, str]:
            return candidate

    with pytest.raises(LockMismatchError):
        run_optimize(
            cfg,
            coach_mode="headless",
            runner=TamperingRunner(),
            coach=DummyCoach(),
            use_quota=False,
        )

    assert not (cfg.optimize.runs_dir / "cache.json").exists()
    assert not (cfg.optimize.runs_dir / "latest.txt").exists()
    assert load_history(cfg.optimize.runs_dir) == []

    # Restore lock and verify CLI returns LOCK_EXIT_CODE (2)
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)
    monkeypatch.setattr("hgepa.optimizer.HarborTrialRunner", lambda _cfg: TamperingRunner())
    monkeypatch.setattr("hgepa.optimizer.create_coach", lambda *a, **kw: DummyCoach())
    rc = main(["-c", str(cfg_path), "run", "--headless", "--no-quota"])
    assert rc == LOCK_EXIT_CODE
    assert not (cfg.optimize.runs_dir / "cache.json").exists()
    assert load_history(cfg.optimize.runs_dir) == []


def test_finding6_tamper_during_locked_baseline_exits_2_no_cache_no_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path, cfg = _make_project(tmp_path)
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)
    val_test_sh = cfg.bench.dir / "val" / "task-01" / "tests" / "test.sh"

    class TamperingRunner:
        def run_trial(
            self,
            task: TaskSpec,
            candidate: dict[str, str],
            run_dir: Path,
            trial_label: str,
        ) -> TrialResult:
            val_test_sh.write_text("#!/usr/bin/env bash\necho tampered\n", encoding="utf-8")
            return TrialResult(task_id=task.task_id, score=1.0, diagnostics="PASS", runtime_sec=0.1)

    monkeypatch.setattr("hgepa.optimizer.HarborTrialRunner", lambda _cfg: TamperingRunner())
    rc = main(["-c", str(cfg_path), "baseline", "--no-quota"])
    assert rc == LOCK_EXIT_CODE
    assert not (cfg.optimize.runs_dir / "cache.json").exists()
    assert not (cfg.optimize.runs_dir / "latest.txt").exists()
    assert load_history(cfg.optimize.runs_dir) == []


# ---------------------------------------------------------------------------
# Finding 7: apply preserves executable bit (0755) on live file and backup
# ---------------------------------------------------------------------------


def test_finding7_apply_preserves_executable_mode_0755(tmp_path: Path) -> None:
    _, cfg = _make_project(tmp_path, editable=["scripts/run.sh"])
    live_script = cfg.project.target / "scripts" / "run.sh"
    live_script.write_text("#!/usr/bin/env bash\necho v0\n", encoding="utf-8")
    os.chmod(live_script, 0o755)

    _seed_completed_run(
        cfg.optimize.runs_dir,
        "run-exec",
        {"scripts/run.sh": "#!/usr/bin/env bash\necho v1\n"},
    )
    (cfg.optimize.runs_dir / "latest.txt").write_text("run-exec\n", encoding="utf-8")

    backup_dir, applied = apply_winner(cfg, run_id="run-exec")
    assert applied == [live_script]
    assert live_script.read_text(encoding="utf-8") == "#!/usr/bin/env bash\necho v1\n"
    assert stat.S_IMODE(live_script.stat().st_mode) == 0o755

    backup_script = backup_dir / "scripts" / "run.sh"
    assert backup_script.read_text(encoding="utf-8") == "#!/usr/bin/env bash\necho v0\n"
    assert stat.S_IMODE(backup_script.stat().st_mode) == 0o755


# ---------------------------------------------------------------------------
# Finding 8: scaffold --force overwrites optimize.toml only, preserves tasks
# ---------------------------------------------------------------------------


def test_finding8_scaffold_force_preserves_existing_task_files_and_fills_missing(
    tmp_path: Path,
) -> None:
    target = tmp_path / "skill"
    target.mkdir()
    (target / "SKILL.md").write_text("hi\n", encoding="utf-8")
    eval_dir = tmp_path / "eval"

    cfg_path = scaffold_benchmark(eval_dir, target, agent="codex")

    # Customize all train/task-01 files
    train_task = eval_dir / "bench" / "train" / "task-01"
    (train_task / "task.toml").write_text('schema_version = "custom"\n', encoding="utf-8")
    (train_task / "instruction.md").write_text("custom instruction\n", encoding="utf-8")
    (train_task / "environment" / "Dockerfile").write_text("FROM python:3.13\n", encoding="utf-8")
    (train_task / "tests" / "test.sh").write_text(
        "#!/usr/bin/env bash\necho custom\n", encoding="utf-8"
    )

    # Remove two files from val/task-01 to confirm missing files are filled
    val_task = eval_dir / "bench" / "val" / "task-01"
    (val_task / "instruction.md").unlink()
    (val_task / "tests" / "test.sh").unlink()

    scaffold_benchmark(eval_dir, target, agent="claude-code", force=True)

    # Config overwritten
    cfg = load_config(cfg_path)
    assert cfg.player.agent == "claude-code"

    # Existing task files preserved
    assert (train_task / "task.toml").read_text(encoding="utf-8") == 'schema_version = "custom"\n'
    assert (train_task / "instruction.md").read_text(encoding="utf-8") == "custom instruction\n"
    assert (train_task / "environment" / "Dockerfile").read_text(encoding="utf-8") == (
        "FROM python:3.13\n"
    )
    assert (train_task / "tests" / "test.sh").read_text(encoding="utf-8") == (
        "#!/usr/bin/env bash\necho custom\n"
    )

    # Missing scaffold files filled
    assert (val_task / "instruction.md").is_file()
    assert (val_task / "tests" / "test.sh").is_file()
    assert os.access(val_task / "tests" / "test.sh", os.X_OK)


# ---------------------------------------------------------------------------
# Finding 9: GEPA max_calls hard budget cap (initial & later boundaries)
# ---------------------------------------------------------------------------


def test_finding9_rejects_insufficient_initial_validation_budget(tmp_path: Path) -> None:
    _, cfg = _make_project(tmp_path, max_calls=1, extra_val=1)
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)

    calls = 0

    class CountingRunner:
        def run_trial(
            self,
            task: TaskSpec,
            candidate: dict[str, str],
            run_dir: Path,
            trial_label: str,
        ) -> TrialResult:
            nonlocal calls
            calls += 1
            return TrialResult(task_id=task.task_id, score=0.5, diagnostics="ok", runtime_sec=0.1)

    class DummyCoach:
        reflection_count = 0

        def propose(
            self,
            candidate: dict[str, str],
            reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
            components_to_update: list[str],
        ) -> dict[str, str]:
            return candidate

    with pytest.raises(ValueError, match="insufficient for initial validation"):
        run_optimize(
            cfg,
            coach_mode="headless",
            runner=CountingRunner(),
            coach=DummyCoach(),
            use_quota=False,
        )
    assert calls == 0


def test_finding9_stops_before_overspending_later_batch_and_reports_valid_winner(
    tmp_path: Path,
) -> None:
    # 2 val tasks, 2 train tasks, minibatch_size = 2, max_calls = 7:
    # - Initial val: 2 calls (total 2) -> seed scores 0.25
    # - Parent train minibatch: 2 calls (total 4)
    # - Coach proposes improved candidate v1
    # - v1 train minibatch: 2 calls (total 6) -> v1 scores 1.0 on train
    # - v1 full val would need 2 calls (total 8 > 7) -> MUST stop at 6 calls!
    #   And MUST report seed_candidate (0.25) as the actual validated winner!
    _, cfg = _make_project(
        tmp_path,
        max_calls=7,
        minibatch_size=2,
        target_score=0.95,
        extra_train=1,
        extra_val=1,
    )
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)
    train_tasks, val_tasks = discover_tasks(cfg.bench.dir)
    assert len(train_tasks) == 2 and len(val_tasks) == 2

    calls = 0

    class ImprovingRunner:
        def run_trial(
            self,
            task: TaskSpec,
            candidate: dict[str, str],
            run_dir: Path,
            trial_label: str,
        ) -> TrialResult:
            nonlocal calls
            calls += 1
            score = 1.0 if "IMPROVED" in candidate["SKILL.md"] else 0.25
            return TrialResult(
                task_id=task.task_id,
                score=score,
                diagnostics="PASS" if score >= 1.0 else "FAIL: needs improvement",
                runtime_sec=0.05,
            )

    class ImprovingCoach:
        reflection_count = 0

        def propose(
            self,
            candidate: dict[str, str],
            reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
            components_to_update: list[str],
        ) -> dict[str, str]:
            self.reflection_count += 1
            return {"SKILL.md": "IMPROVED skill\n"}

    outcome = run_optimize(
        cfg,
        coach_mode="headless",
        runner=ImprovingRunner(),
        coach=ImprovingCoach(),
        use_quota=False,
    )
    assert calls <= 7
    assert outcome.record.total_trials <= 7
    assert outcome.record.stopped_reason == "max_calls"
    assert outcome.record.baseline_val_score == 0.25
    assert outcome.record.best_val_score == 0.25
    assert outcome.best_candidate == {"SKILL.md": "v0 SKILL.md\n"}

    # Now with max_calls = 8: v1 full val (2 calls) fits exactly (total 8 <= 8) -> v1 wins!
    _, cfg8 = _make_project(
        tmp_path / "cap8",
        max_calls=8,
        minibatch_size=2,
        target_score=0.95,
        extra_train=1,
        extra_val=1,
    )
    write_lock(cfg8.bench.dir, cfg8.config_path, cfg8.bench.lock_file)
    calls = 0
    outcome8 = run_optimize(
        cfg8,
        coach_mode="headless",
        runner=ImprovingRunner(),
        coach=ImprovingCoach(),
        use_quota=False,
    )
    assert calls <= 8
    assert outcome8.record.total_trials <= 8
    assert outcome8.record.baseline_val_score == 0.25
    assert outcome8.record.best_val_score == 1.0
    assert outcome8.best_candidate == {"SKILL.md": "IMPROVED skill\n"}

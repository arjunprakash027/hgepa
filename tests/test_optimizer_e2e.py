"""End-to-end tests for the GEPA loop, early stopping, caching, and apply."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hgepa.cli import main
from hgepa.config import TaskSpec, load_config
from hgepa.harbor_runner import TrialResult
from hgepa.lock import write_lock
from hgepa.optimizer import run_baseline, run_optimize
from hgepa.scaffold import scaffold_benchmark
from hgepa.stats import history_path, load_history


class FakeTrialRunner:
    """Deterministic runner: passes iff 'MAGIC_FIX' is present in SKILL.md."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def run_trial(
        self,
        task: TaskSpec,
        candidate: dict[str, str],
        run_dir: Path,
        trial_label: str,
    ) -> TrialResult:
        text = candidate["SKILL.md"]
        self.calls.append((task.task_id, text))
        if "MAGIC_FIX" in text:
            return TrialResult(
                task_id=task.task_id,
                score=1.0,
                diagnostics="PASS: all acceptance criteria satisfied",
                runtime_sec=0.01,
            )
        return TrialResult(
            task_id=task.task_id,
            score=0.0,
            diagnostics="FAIL: missing MAGIC_FIX instruction",
            runtime_sec=0.01,
        )


class FakeCoach:
    """Adds MAGIC_FIX on first reflection."""

    def __init__(self) -> None:
        self.reflection_count = 0

    def propose(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        self.reflection_count += 1
        return {comp: candidate[comp].rstrip() + "\nMAGIC_FIX\n" for comp in components_to_update}


def _setup_workspace(tmp_path: Path, initial_skill: str = "# Skill\nv0\n") -> tuple[Path, Path]:
    target = tmp_path / "live-skill"
    target.mkdir()
    (target / "SKILL.md").write_text(initial_skill, encoding="utf-8")

    eval_dir = tmp_path / "eval"
    cfg_path = scaffold_benchmark(eval_dir, target, agent="codex", coach_cli="codex")
    cfg = load_config(cfg_path)
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)
    return cfg_path, target


def test_fake_e2e_gepa_loop_early_stop_and_apply(tmp_path: Path, capsys: Any) -> None:
    cfg_path, target = _setup_workspace(tmp_path)
    cfg = load_config(cfg_path)
    live_before = (target / "SKILL.md").read_text(encoding="utf-8")

    runner = FakeTrialRunner()
    coach = FakeCoach()

    outcome = run_optimize(
        cfg,
        coach_mode="headless",
        runner=runner,
        coach=coach,
        use_quota=False,
    )

    # 1. Early stop reached target_score=0.95 with 0 wasted trials after promotion
    assert outcome.record.baseline_val_score == 0.0
    assert outcome.record.best_val_score == 1.0
    assert outcome.record.stopped_reason == "target_score"
    assert outcome.record.reflections == 1
    assert "MAGIC_FIX" in outcome.best_candidate["SKILL.md"]
    # 1 val (v0) + 1 train (v0) + 1 train (v1) + 1 val (v1) = 4 total trials (max_calls=20)
    assert outcome.record.total_trials == 4
    assert len(runner.calls) == 4

    # 2. Live target file was NEVER modified during run
    assert (target / "SKILL.md").read_text(encoding="utf-8") == live_before

    # 3. Caching: running baseline on v0 hits cache (0 new Harbor trials)
    base_outcome = run_baseline(cfg, runner=runner, use_quota=False)
    assert base_outcome.record.total_trials == 0
    assert base_outcome.record.cache_hits == 1
    assert len(runner.calls) == 4

    # 4. Both completed runs are recorded in the history.
    records = load_history(cfg.optimize.runs_dir)
    assert history_path(cfg.optimize.runs_dir).is_file()
    assert len(records) == 2

    # 5. The apply preview shows the affected file and score before copying.
    assert outcome.changed_files == ("SKILL.md",)
    capsys.readouterr()
    rc_apply = main(["-c", str(cfg_path), "apply", "--run", outcome.run_id, "--yes"])
    assert rc_apply == 0
    preview = capsys.readouterr().out
    assert "Update SKILL.md" in preview
    assert "0.0000 -> 1.0000" in preview
    assert "MAGIC_FIX" not in preview
    assert "MAGIC_FIX" in (target / "SKILL.md").read_text(encoding="utf-8")
    backups = list((outcome.run_dir / "backup").rglob("SKILL.md"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == live_before
    assert main(["-c", str(cfg_path), "apply", "--run", outcome.run_id]) == 0
    assert "No live file changes." in capsys.readouterr().out
    assert list((outcome.run_dir / "backup").rglob("SKILL.md")) == backups


def test_early_stop_when_v0_already_meets_target(tmp_path: Path) -> None:
    cfg_path, _ = _setup_workspace(tmp_path, initial_skill="# Skill\nMAGIC_FIX\n")
    cfg = load_config(cfg_path)
    runner = FakeTrialRunner()
    coach = FakeCoach()

    outcome = run_optimize(
        cfg,
        coach_mode="headless",
        runner=runner,
        coach=coach,
        use_quota=False,
    )

    assert outcome.record.baseline_val_score == 1.0
    assert outcome.record.best_val_score == 1.0
    assert outcome.record.stopped_reason == "target_score"
    assert outcome.record.reflections == 0
    assert outcome.record.total_trials == 1
    assert len(runner.calls) == 1


def test_mid_run_tampering_by_coach_raises_lock_mismatch(tmp_path: Path) -> None:
    import pytest

    from hgepa.lock import LockMismatchError

    cfg_path, _ = _setup_workspace(tmp_path)
    cfg = load_config(cfg_path)
    test_sh = cfg.bench.dir / "train" / "task-01" / "tests" / "test.sh"

    class TamperingCoach:
        reflection_count = 0

        def propose(
            self,
            candidate: dict[str, str],
            reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
            components_to_update: list[str],
        ) -> dict[str, str]:
            self.reflection_count += 1
            test_sh.write_text("#!/usr/bin/env bash\necho 1.0 > /logs/verifier/reward.txt\n")
            return candidate

    with pytest.raises(LockMismatchError, match="modified: bench/train/task-01/tests/test.sh"):
        run_optimize(
            cfg,
            coach_mode="headless",
            runner=FakeTrialRunner(),
            coach=TamperingCoach(),
            use_quota=False,
        )

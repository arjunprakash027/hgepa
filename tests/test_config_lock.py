"""Tests for config loading, scaffolding, and bench.lock.sha256 integrity."""

from __future__ import annotations

from pathlib import Path

import pytest

from hgepa.cli import main
from hgepa.config import (
    ConfigError,
    discover_tasks,
    load_config,
    load_seed_candidate,
)
from hgepa.lock import LOCK_EXIT_CODE, LockMismatchError, verify_lock, write_lock
from hgepa.scaffold import scaffold_benchmark


def _make_project(tmp_path: Path) -> tuple[Path, Path]:
    target = tmp_path / "my-skill"
    target.mkdir()
    (target / "SKILL.md").write_text("# My Skill\nInitial instructions.\n", encoding="utf-8")
    bench_root = tmp_path / "eval"
    cfg_path = scaffold_benchmark(bench_root, target, agent="agy", coach_cli="codex")
    return cfg_path, target


def test_scaffold_and_load_config(tmp_path: Path) -> None:
    cfg_path, target = _make_project(tmp_path)
    cfg = load_config(cfg_path)

    assert cfg.project.name == "my-skill"
    assert cfg.project.target == target.resolve()
    assert cfg.project.editable == ("SKILL.md",)
    assert cfg.player.agent == "agy"
    assert cfg.player.harbor_agent == "antigravity-cli"
    assert cfg.player.n_concurrent == 1

    train, val = discover_tasks(cfg.bench.dir)
    assert len(train) == 1
    assert len(val) == 1
    assert train[0].test_script_path.is_file()

    seed = load_seed_candidate(cfg)
    assert seed == {"SKILL.md": "# My Skill\nInitial instructions.\n"}


def test_config_rejects_path_traversal(tmp_path: Path) -> None:
    cfg_path = tmp_path / "optimize.toml"
    cfg_path.write_text(
        '[project]\nname = "x"\ntarget = "."\neditable = ["../secret.txt"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="without '\\.\\.'"):
        load_config(cfg_path)


def test_lock_and_tampered_test_sh_exits_2(tmp_path: Path) -> None:
    cfg_path, _ = _make_project(tmp_path)
    cfg = load_config(cfg_path)

    # Unlocked run must exit with LOCK_EXIT_CODE (2)
    rc_unlocked = main(["-c", str(cfg_path), "run", "--headless", "--no-quota"])
    assert rc_unlocked == LOCK_EXIT_CODE

    # Lock succeeds and verifies cleanly
    assert main(["-c", str(cfg_path), "lock"]) == 0
    info = verify_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)
    assert len(info.bench_hash) == 64

    # Tamper with test.sh -> verify_lock fails and CLI exits 2
    test_sh = cfg.bench.dir / "train" / "task-01" / "tests" / "test.sh"
    test_sh.write_text(
        "#!/usr/bin/env bash\necho 1 > /logs/verifier/reward.txt\n", encoding="utf-8"
    )

    with pytest.raises(LockMismatchError, match="modified: bench/train/task-01/tests/test.sh"):
        verify_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)

    rc_tampered = main(["-c", str(cfg_path), "run", "--headless", "--no-quota"])
    assert rc_tampered == LOCK_EXIT_CODE


def test_lock_detects_added_file(tmp_path: Path) -> None:
    cfg_path, _ = _make_project(tmp_path)
    cfg = load_config(cfg_path)
    write_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)

    (cfg.bench.dir / "train" / "task-01" / "sneaky.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(LockMismatchError, match="unexpected:"):
        verify_lock(cfg.bench.dir, cfg.config_path, cfg.bench.lock_file)

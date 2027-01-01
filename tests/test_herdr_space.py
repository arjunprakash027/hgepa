"""Tests for Herdr space creation, run naming, and change summaries."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from hgepa.coach import HerdrCoach
from hgepa.config import CoachConfig
from hgepa.herdr_space import (
    HerdrSpaceSession,
    generate_random_run_name,
    slugify_run_name,
)


def test_random_and_slugified_run_names() -> None:
    name1 = generate_random_run_name()
    name2 = generate_random_run_name()
    assert name1.startswith("hgepa-")
    assert name1 != name2
    assert slugify_run_name("forge tweak #1!") == "forge-tweak-1"


def test_herdr_space_creation_and_change_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[:3] == ["herdr-app", "do", "space.new"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if cmd[:2] == ["herdr-app", "ls"]:
            payload = {
                "spaces": [
                    {"id": "sp_other", "name": "Master"},
                    {"id": "sp_forge_run", "name": "forge-polish"},
                ]
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    session = HerdrSpaceSession.create(
        space_name="forge-polish",
        run_dir=tmp_path,
        project_name="forge",
        target=tmp_path / "live",
        editable=("SKILL.md",),
        bench_hash="abcdef1234567890",
    )

    assert session.space_id == "sp_forge_run"
    assert session.changes_log.is_file()
    assert calls[0][:3] == ["herdr-app", "do", "space.new"]
    assert "forge-polish" in calls[0]
    assert "changes" in calls[0]

    session.record_proposal(1, {"SKILL.md": "v0\n"}, {"SKILL.md": "v0\nNEW_RULE\n"})
    session.record_final(
        run_id="forge-polish-123",
        baseline_val=0.0,
        best_val=1.0,
        best_train=1.0,
        changed_files=("SKILL.md",),
    )
    log_text = session.changes_log.read_text(encoding="utf-8")
    assert "Reflection #1 proposed changes: SKILL.md" in log_text
    assert "Changed files: SKILL.md" in log_text
    assert f"Original files: {tmp_path / 'seed'}" in log_text
    assert f"Winning files: {tmp_path / 'best'}" in log_text
    assert "NEW_RULE" not in log_text
    assert "FINAL RESULT (forge-polish-123)" in log_text
    assert "Val score: 0.0000 -> 1.0000" in log_text


def test_herdr_coach_adopts_space_label_and_records_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        launched_cmds.append(cmd)
        if cmd[:2] == ["hc", "run"]:
            (tmp_path / "reflect-1.out.md").write_text(
                "<<<FILE:SKILL.md>>>\nUpdated rule\n<<<END_FILE>>>\n",
                encoding="utf-8",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)

    session = HerdrSpaceSession(
        space_name="my-run",
        space_id="sp_abc123",
        changes_log=tmp_path / "skill-changes.log",
    )
    coach = HerdrCoach(
        config=CoachConfig(mode="hc", cli="agy"),
        run_dir=tmp_path,
        workdir=tmp_path,
        space_id=session.space_id,
        space_session=session,
    )
    out = coach.propose({"SKILL.md": "Old rule\n"}, {"SKILL.md": []}, ["SKILL.md"])
    assert out == {"SKILL.md": "Updated rule\n"}
    hc_run_cmd = launched_cmds[0]
    assert "--label" in hc_run_cmd
    assert "herdr.space=sp_abc123" in hc_run_cmd
    log_text = session.changes_log.read_text(encoding="utf-8")
    assert "Reflection #1 proposed changes: SKILL.md" in log_text
    assert "Updated rule" not in log_text

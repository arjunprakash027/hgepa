"""Herdr space lifecycle and change summaries for `--hc` runs."""

from __future__ import annotations

import json
import random
import re
import shlex
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from hgepa.apply import format_saved_changes

_ADJECTIVES = (
    "amber",
    "brisk",
    "cedar",
    "cobalt",
    "crisp",
    "ember",
    "fern",
    "flint",
    "ivory",
    "jade",
    "lumen",
    "maple",
    "onyx",
    "prism",
    "quartz",
    "solar",
)

_NOUNS = (
    "badger",
    "beacon",
    "compass",
    "falcon",
    "forge",
    "harbor",
    "heron",
    "lantern",
    "lynx",
    "otter",
    "pebble",
    "raven",
    "river",
    "spruce",
    "summit",
    "wren",
)


def generate_random_run_name() -> str:
    """Generate a short human-readable random run/space name."""
    adj = random.choice(_ADJECTIVES)
    noun = random.choice(_NOUNS)
    suffix = uuid.uuid4().hex[:4]
    return f"hgepa-{adj}-{noun}-{suffix}"


def slugify_run_name(name: str) -> str:
    """Sanitize a user-provided run name for filesystem and pane identifiers."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-.")
    return slug[:48] or "run"


def _discover_space_id(space_name: str) -> str | None:
    """Look up a Herdr space ID by name via `herdr-app ls`."""
    try:
        proc = subprocess.run(
            ["herdr-app", "ls"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    for space in reversed(data.get("spaces", [])):
        if space.get("name") == space_name and space.get("id"):
            return str(space["id"])
    return None


@dataclass
class HerdrSpaceSession:
    """Tracks a dedicated Herdr Space for a single `hgepa run --hc` invocation."""

    space_name: str
    space_id: str | None
    changes_log: Path

    @classmethod
    def create(
        cls,
        space_name: str,
        run_dir: Path,
        *,
        project_name: str,
        target: Path,
        editable: tuple[str, ...],
        bench_hash: str,
    ) -> HerdrSpaceSession:
        """Create a Herdr space with a tab for run progress and results."""
        run_dir.mkdir(parents=True, exist_ok=True)
        changes_log = (run_dir / "skill-changes.log").resolve()
        header = [
            f"=== hgepa run: {space_name} ===",
            f"Project:  {project_name}",
            f"Target:   {target}",
            f"Editable: {', '.join(editable)}",
            f"Bench:    {bench_hash[:12]}",
            "",
            "Waiting for coach reflections and skill changes...",
            "",
        ]
        changes_log.write_text("\n".join(header), encoding="utf-8")

        tail_cmd = f"tail -n +1 -f {shlex.quote(str(changes_log))}"
        space_id: str | None = None
        try:
            proc = subprocess.run(
                [
                    "herdr-app",
                    "do",
                    "space.new",
                    "--name",
                    space_name,
                    "--folder",
                    str(run_dir.resolve()),
                    "--tab",
                    "changes",
                    "--argv",
                    json.dumps(["bash", "-lc", tail_cmd]),
                    "--focus",
                    "false",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                space_id = _discover_space_id(space_name)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            space_id = None

        return cls(space_name=space_name, space_id=space_id, changes_log=changes_log)

    def _append(self, text: str) -> None:
        self.changes_log.parent.mkdir(parents=True, exist_ok=True)
        with self.changes_log.open("a", encoding="utf-8") as f:
            f.write(text)
            if not text.endswith("\n"):
                f.write("\n")

    def record_proposal(
        self,
        reflection_idx: int,
        old_candidate: dict[str, str],
        new_candidate: dict[str, str],
    ) -> None:
        """List the files the coach proposed changing."""
        paths = ", ".join(
            sorted(path for path, text in new_candidate.items() if old_candidate.get(path) != text)
        )
        self._append(f"Reflection #{reflection_idx} proposed changes: {paths or 'none'}")

    def record_final(
        self,
        run_id: str,
        baseline_val: float,
        best_val: float,
        best_train: float | None,
        changed_files: tuple[str, ...],
    ) -> None:
        """Show final scores and the locations of the files for review."""
        changes = format_saved_changes(self.changes_log.parent, changed_files)
        train_line = f"Best train score: {best_train:.4f}\n" if best_train is not None else ""
        block = (
            f"\n=== FINAL RESULT ({run_id}) ===\n"
            f"Val score: {baseline_val:.4f} -> {best_val:.4f}\n"
            f"{train_line}"
            f"\n{changes}\n\n"
            f"Apply after review: hgepa apply --run {run_id}\n"
        )
        self._append(block)

"""Reflective coach implementations (`--hc` Herdr pane and `--headless` CLI)."""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from hgepa.config import CoachConfig
from hgepa.herdr_space import HerdrSpaceSession
from hgepa.sandbox import SandboxUnavailableError, wrap_write_isolated_command

FILE_BLOCK_RE = re.compile(
    r"<<<FILE:(?P<path>[^\n>]+)>>>\r?\n(?P<content>.*?)<<<END_FILE>>>",
    re.DOTALL,
)


class CoachError(RuntimeError):
    """Raised when the reflective coach fails to produce a valid proposal."""


class Coach(Protocol):
    """Protocol for reflective candidate proposal."""

    reflection_count: int

    def propose(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]: ...


def build_reflection_prompt(
    candidate: dict[str, str],
    reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
    components_to_update: list[str],
    *,
    out_file: Path | None = None,
) -> str:
    """Build a crisp reflection prompt with current editable files and verifier diagnostics."""
    sections = [
        "# hgepa Reflective Coach",
        "",
        "You are improving ONLY the editable files listed below based on verifier diagnostics from failed or partial training trials.",
        "Do NOT touch benchmark tests, task instructions, or any file not listed in Editable Components.",
        "",
        "## Editable Components to Update",
        ", ".join(f"`{c}`" for c in components_to_update),
        "",
        "## Current Contents",
    ]
    for comp in components_to_update:
        sections.extend(
            [
                f"<<<FILE:{comp}>>>",
                candidate.get(comp, ""),
                "<<<END_FILE>>>",
                "",
            ]
        )

    sections.append("## Trial Diagnostics & Feedback")
    for comp in components_to_update:
        records = reflective_dataset.get(comp, [])
        sections.append(f"### Component: {comp}")
        sections.append(json.dumps(list(records), indent=2, ensure_ascii=False))
        sections.append("")

    sections.extend(
        [
            "## Required Output Format",
            "Return the complete updated text for each requested component wrapped in exact markers:",
            "",
        ]
    )
    for comp in components_to_update:
        sections.extend(
            [
                f"<<<FILE:{comp}>>>",
                "<full updated file content here>",
                "<<<END_FILE>>>",
            ]
        )

    if out_file is not None:
        sections.extend(
            [
                "",
                "## Delivery",
                f"Write ONLY the formatted output above directly to: {out_file}",
                "Do not edit any other file in the repository. Exit or reply DONE once written.",
            ]
        )

    return "\n".join(sections) + "\n"


def parse_coach_output(
    raw_text: str,
    components_to_update: list[str],
    fallback_candidate: dict[str, str],
) -> dict[str, str]:
    """Parse <<<FILE:path>>> blocks from coach output; enforce editable allowlist."""
    allowed = set(components_to_update)
    proposed: dict[str, str] = {}

    for match in FILE_BLOCK_RE.finditer(raw_text):
        rel = match.group("path").strip()
        if rel in allowed:
            proposed[rel] = match.group("content")

    if not proposed:
        raise CoachError(
            "Coach output did not contain any valid <<<FILE:...>>> block for requested components: "
            + ", ".join(components_to_update)
        )

    result: dict[str, str] = {}
    for comp in components_to_update:
        result[comp] = proposed.get(comp, fallback_candidate[comp])
    return result


@dataclass
class HeadlessCoach:
    """Runs the coach CLI in non-interactive headless mode (`-p` / `exec`)."""

    config: CoachConfig
    run_dir: Path
    reflection_count: int = 0

    def _build_cmd(self, prompt: str) -> tuple[list[str], str | None]:
        cli = self.config.cli
        model = self.config.model
        if cli == "codex":
            cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral"]
            if model:
                cmd.extend(["-m", model])
            cmd.append("-")
            return cmd, prompt
        if cli == "claude":
            cmd = ["claude", "-p", prompt]
            if model:
                cmd.extend(["--model", model])
            return cmd, None
        if cli == "agy":
            cmd = ["agy", "-p", prompt]
            if model:
                cmd.extend(["--model", model])
            return cmd, None
        if cli == "pi":
            cmd = ["pi", "-p", prompt]
            if model:
                cmd.extend(["--model", model])
            return cmd, None
        raise CoachError(f"Unsupported headless coach CLI: {cli!r}")

    def propose(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        self.reflection_count += 1
        idx = self.reflection_count
        self.run_dir.mkdir(parents=True, exist_ok=True)
        in_path = self.run_dir / f"reflect-{idx}.in.md"
        out_path = self.run_dir / f"reflect-{idx}.out.md"
        coach_workdir = (self.run_dir / f"coach-work-{idx}").resolve()

        prompt = build_reflection_prompt(candidate, reflective_dataset, components_to_update)
        in_path.write_text(prompt, encoding="utf-8")

        cmd, stdin_text = self._build_cmd(prompt)
        try:
            sandboxed = wrap_write_isolated_command(
                cmd,
                workdir=coach_workdir,
                profile_dir=self.run_dir,
                profile_name=f"reflect-{idx}.sb",
            )
        except SandboxUnavailableError as exc:
            raise CoachError(str(exc)) from exc

        try:
            proc = subprocess.run(
                sandboxed.argv,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=self.config.timeout_sec,
                check=False,
                cwd=sandboxed.cwd,
                env=sandboxed.env,
            )
        except FileNotFoundError as exc:
            raise CoachError(f"Coach CLI not found: {self.config.cli}") from exc
        except subprocess.TimeoutExpired as exc:
            raise CoachError(f"Headless coach timed out after {self.config.timeout_sec}s") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()[-400:]
            raise CoachError(f"Headless coach exited {proc.returncode}: {err}")

        out_path.write_text(proc.stdout, encoding="utf-8")
        return parse_coach_output(proc.stdout, components_to_update, candidate)


@dataclass
class HerdrCoach:
    """Runs the coach in a visible Herdr (`hc`) pane with `.out.md` file handoff."""

    config: CoachConfig
    run_dir: Path
    workdir: Path
    space_id: str | None = None
    space_session: HerdrSpaceSession | None = None
    reflection_count: int = 0

    def _build_agent_cmd(self, brief: str) -> list[str]:
        cli = self.config.cli
        model = self.config.model
        if cli == "codex":
            cmd = ["codex", "--no-daemon", "--full-auto"]
            if model:
                cmd.extend(["-m", model])
            cmd.append(brief)
            return cmd
        if cli == "agy":
            cmd = ["agy", "--dangerously-skip-permissions"]
            if model:
                cmd.extend(["--model", model])
            cmd.extend(["-i", brief])
            return cmd
        if cli == "claude":
            cmd = ["claude"]
            if model:
                cmd.extend(["--model", model])
            cmd.append(brief)
            return cmd
        if cli == "pi":
            cmd = ["pi"]
            if model:
                cmd.extend(["--model", model])
            cmd.append(brief)
            return cmd
        raise CoachError(f"Unsupported Herdr coach CLI: {cli!r}")

    def propose(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        self.reflection_count += 1
        idx = self.reflection_count
        self.run_dir.mkdir(parents=True, exist_ok=True)
        in_path = (self.run_dir / f"reflect-{idx}.in.md").resolve()
        out_path = (self.run_dir / f"reflect-{idx}.out.md").resolve()
        coach_workdir = (self.run_dir / f"coach-work-{idx}").resolve()
        handoff_out = (coach_workdir / f"reflect-{idx}.out.md").resolve()
        if out_path.exists():
            out_path.unlink()
        if handoff_out.exists():
            handoff_out.unlink()

        prompt = build_reflection_prompt(
            candidate,
            reflective_dataset,
            components_to_update,
            out_file=handoff_out,
        )
        in_path.write_text(prompt, encoding="utf-8")

        pane_name = f"hgepa-coach-{self.run_dir.name[-8:]}-{idx}"
        brief = (
            f"Read {in_path} and write the updated editable file(s) in the exact "
            f"<<<FILE:...>>> format directly to {handoff_out}. Do not edit any other file. "
            f"Stop once {handoff_out} is written."
        )
        agent_cmd = self._build_agent_cmd(brief)
        try:
            sandboxed = wrap_write_isolated_command(
                agent_cmd,
                workdir=coach_workdir,
                profile_dir=self.run_dir,
                profile_name=f"reflect-{idx}.sb",
            )
        except SandboxUnavailableError as exc:
            raise CoachError(str(exc)) from exc

        isolated_cmd = [
            "env",
            f"TMPDIR={sandboxed.env['TMPDIR']}",
            f"TEMP={sandboxed.env['TEMP']}",
            f"TMP={sandboxed.env['TMP']}",
            *sandboxed.argv,
        ]
        launch_cmd = [
            "hc",
            "run",
            "--bg",
            "--name",
            pane_name,
            "--cwd",
            str(sandboxed.cwd),
        ]
        if self.space_id:
            launch_cmd.extend(["--label", f"herdr.space={self.space_id}"])
        launch_cmd.extend(["--", *isolated_cmd])

        def _read_handoff() -> str:
            for candidate_out in (handoff_out, out_path):
                if candidate_out.is_file():
                    text = candidate_out.read_text(encoding="utf-8")
                    if text.strip():
                        return text
            return ""

        launched = False
        try:
            proc = subprocess.run(
                launch_cmd,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout).strip()[-400:]
                raise CoachError(f"Failed to launch Herdr coach pane: {err}")
            launched = True

            deadline = time.monotonic() + self.config.timeout_sec
            while time.monotonic() < deadline:
                if _read_handoff():
                    break
                remaining = max(1, int(deadline - time.monotonic()))
                subprocess.run(
                    [
                        "hc",
                        "wait",
                        pane_name,
                        "--timeout",
                        str(min(remaining, 30)),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=min(remaining, 30) + 15,
                    check=False,
                )
                if _read_handoff():
                    break
                # Check if pane exited without writing handoff file
                info_proc = subprocess.run(
                    ["hc", "get", pane_name],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if info_proc.returncode != 0:
                    break
                try:
                    info = json.loads(info_proc.stdout)
                    if not info.get("live", True) or info.get("state") in ("exited", "finished"):
                        break
                except json.JSONDecodeError:
                    if "finished" in info_proc.stdout or "exited" in info_proc.stdout:
                        break
                time.sleep(1.0)
        except FileNotFoundError as exc:
            raise CoachError("hc CLI not found in PATH") from exc
        finally:
            if launched:
                subprocess.run(
                    ["hc", "kill", pane_name],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                time.sleep(0.3)
                subprocess.run(
                    ["hc", "rm", pane_name],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )

        raw_out = _read_handoff()
        if not raw_out:
            raise CoachError(
                f"Herdr coach pane {pane_name!r} finished without writing {handoff_out}"
            )

        out_path.write_text(raw_out, encoding="utf-8")
        proposed = parse_coach_output(raw_out, components_to_update, candidate)
        if self.space_session is not None:
            self.space_session.record_proposal(idx, candidate, proposed)
        return proposed


def create_coach(
    mode: str,
    config: CoachConfig,
    run_dir: Path,
    workdir: Path,
    *,
    space_id: str | None = None,
    space_session: HerdrSpaceSession | None = None,
) -> Coach:
    if mode == "headless":
        return HeadlessCoach(config=config, run_dir=run_dir)
    if mode == "hc":
        return HerdrCoach(
            config=config,
            run_dir=run_dir,
            workdir=workdir,
            space_id=space_id,
            space_session=space_session,
        )
    raise CoachError(f"Coach mode must be explicitly set to 'hc' or 'headless' (got {mode!r})")

"""Defensive OS filesystem write-isolation wrapper for coach subprocesses."""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path


class SandboxUnavailableError(RuntimeError):
    """Raised when no OS filesystem write-isolation backend is available."""


@dataclass(frozen=True)
class SandboxedCommand:
    """A command wrapped in an OS-enforced filesystem write sandbox."""

    argv: list[str]
    cwd: Path
    env: dict[str, str]
    backend: str
    profile_path: Path | None = None


def _escape_sbpl_string(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_macos_write_profile(
    writable_dirs: Sequence[Path],
    *,
    writable_files: Sequence[Path] = (),
) -> str:
    """Build a macOS Seatbelt (SBPL) profile denying all file writes except explicit allowlist."""
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        '(allow file-write* (subpath "/dev"))',
    ]
    seen_dirs: set[str] = set()
    for d in writable_dirs:
        resolved = str(Path(d).resolve())
        if resolved not in seen_dirs:
            seen_dirs.add(resolved)
            lines.append(f'(allow file-write* (subpath "{_escape_sbpl_string(resolved)}"))')

    seen_files: set[str] = set()
    for f in writable_files:
        resolved = str(Path(f).resolve())
        if resolved not in seen_files:
            seen_files.add(resolved)
            lines.append(f'(allow file-write* (literal "{_escape_sbpl_string(resolved)}"))')

    return "\n".join(lines) + "\n"


def wrap_write_isolated_command(
    cmd: Sequence[str],
    *,
    workdir: Path,
    profile_dir: Path,
    profile_name: str,
    extra_writable_dirs: Sequence[Path] = (),
    writable_files: Sequence[Path] = (),
    platform: str | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> SandboxedCommand:
    """Wrap `cmd` in an OS write-isolation sandbox allowing writes only under `workdir`.

    Fails clearly with SandboxUnavailableError when the platform sandbox backend is missing.
    """
    resolved_workdir = workdir.resolve()
    resolved_workdir.mkdir(parents=True, exist_ok=True)
    tmp_dir = resolved_workdir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_writable_dirs = [resolved_workdir, *(Path(d).resolve() for d in extra_writable_dirs)]
    resolved_files = [Path(f).resolve() for f in writable_files]

    env = dict(os.environ)
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)

    plat = platform if platform is not None else sys.platform
    if plat == "darwin":
        sandbox_exec = which_fn("sandbox-exec")
        if (
            sandbox_exec is None
            and which_fn is shutil.which
            and Path("/usr/bin/sandbox-exec").is_file()
        ):
            sandbox_exec = "/usr/bin/sandbox-exec"
        if not sandbox_exec:
            raise SandboxUnavailableError(
                "Filesystem write sandbox backend 'sandbox-exec' is unavailable; "
                "refusing to run unsandboxed coach subprocess."
            )
        profile_dir_resolved = profile_dir.resolve()
        profile_dir_resolved.mkdir(parents=True, exist_ok=True)
        profile_path = profile_dir_resolved / profile_name
        profile_text = build_macos_write_profile(
            all_writable_dirs,
            writable_files=resolved_files,
        )
        profile_path.write_text(profile_text, encoding="utf-8")
        return SandboxedCommand(
            argv=[sandbox_exec, "-f", str(profile_path), *cmd],
            cwd=resolved_workdir,
            env=env,
            backend="sandbox-exec",
            profile_path=profile_path,
        )

    if plat.startswith("linux"):
        bwrap = which_fn("bwrap")
        if not bwrap:
            raise SandboxUnavailableError(
                "Filesystem write sandbox backend 'bwrap' is unavailable; "
                "refusing to run unsandboxed coach subprocess."
            )
        argv: list[str] = [bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
        for d in all_writable_dirs:
            argv.extend(["--bind", str(d), str(d)])
        argv.extend(["--chdir", str(resolved_workdir), "--", *cmd])
        return SandboxedCommand(
            argv=argv,
            cwd=resolved_workdir,
            env=env,
            backend="bwrap",
            profile_path=None,
        )

    raise SandboxUnavailableError(
        f"No filesystem write sandbox backend is supported on platform {plat!r}; "
        "refusing to run unsandboxed coach subprocess."
    )

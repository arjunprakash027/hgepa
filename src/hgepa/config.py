"""Configuration loading and benchmark discovery for hgepa."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

VALID_PLAYER_AGENTS = frozenset(
    {"codex", "agy", "antigravity-cli", "claude-code", "pi", "nop", "oracle"}
)
VALID_COACH_MODES = frozenset({"", "hc", "headless"})
VALID_COACH_CLIS = frozenset({"codex", "agy", "claude", "pi"})

HARBOR_AGENT_ALIASES = {
    "agy": "antigravity-cli",
}


class ConfigError(ValueError):
    """Raised when optimize.toml is missing or invalid."""


@dataclass(frozen=True)
class TaskSpec:
    """A single Harbor benchmark task."""

    task_id: str
    split: str  # "train" | "val"
    path: Path
    instruction_path: Path
    dockerfile_path: Path
    test_script_path: Path


@dataclass(frozen=True)
class ProjectConfig:
    name: str
    target: Path
    editable: tuple[str, ...]
    mount_target: str = ""


@dataclass(frozen=True)
class BenchConfig:
    dir: Path
    lock_file: Path


@dataclass(frozen=True)
class PlayerConfig:
    agent: str = "codex"
    model: str = ""
    n_concurrent: int = 1
    timeout_sec: int = 600
    extra_args: tuple[str, ...] = ()

    @property
    def harbor_agent(self) -> str:
        return HARBOR_AGENT_ALIASES.get(self.agent, self.agent)


@dataclass(frozen=True)
class CoachConfig:
    mode: str = ""
    cli: str = "codex"
    model: str = ""
    timeout_sec: int = 300


@dataclass(frozen=True)
class OptimizeConfig:
    target_score: float = 0.95
    max_calls: int = 20
    minibatch_size: int = 2
    seed: int = 0
    runs_dir: Path = field(default_factory=lambda: Path(".runs"))


@dataclass(frozen=True)
class HgepaConfig:
    config_path: Path
    root_dir: Path
    project: ProjectConfig
    bench: BenchConfig
    player: PlayerConfig
    coach: CoachConfig
    optimize: OptimizeConfig


def _resolve_path(base: Path, raw: str) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (base / p).resolve()


def _validate_editable_paths(editable: list[str]) -> tuple[str, ...]:
    if not editable:
        raise ConfigError("project.editable must list at least one editable file")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in editable:
        if not isinstance(item, str) or not item.strip():
            raise ConfigError("project.editable entries must be non-empty strings")
        p = Path(item)
        if p.is_absolute() or ".." in p.parts:
            raise ConfigError(f"project.editable path must be relative without '..': {item!r}")
        norm = p.as_posix()
        if norm not in seen:
            seen.add(norm)
            cleaned.append(norm)
    return tuple(cleaned)


def load_config(config_path: Path | None = None) -> HgepaConfig:
    """Load and validate optimize.toml."""
    path = (config_path or Path("optimize.toml")).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")

    try:
        with path.open("rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc

    root = path.parent

    proj_raw = raw.get("project")
    if not isinstance(proj_raw, dict):
        raise ConfigError("Missing [project] section in optimize.toml")

    name = str(proj_raw.get("name") or root.name).strip()
    target_raw = proj_raw.get("target")
    if not isinstance(target_raw, str) or not target_raw.strip():
        raise ConfigError("Missing project.target in optimize.toml")
    target = _resolve_path(root, target_raw)
    editable = _validate_editable_paths(proj_raw.get("editable", []))
    mount_target = str(proj_raw.get("mount_target", "")).strip()

    bench_raw = raw.get("bench", {})
    bench_dir = _resolve_path(root, str(bench_raw.get("dir", "bench")))
    lock_file = _resolve_path(root, str(bench_raw.get("lock_file", "bench.lock.sha256")))

    player_raw = raw.get("player", {})
    agent = str(player_raw.get("agent", "codex")).strip()
    if agent not in VALID_PLAYER_AGENTS:
        raise ConfigError(
            f"Unsupported player.agent {agent!r}; choose from {sorted(VALID_PLAYER_AGENTS)}"
        )
    n_concurrent = int(player_raw.get("n_concurrent", 1))
    if n_concurrent < 1:
        raise ConfigError("player.n_concurrent must be >= 1")
    timeout_sec = int(player_raw.get("timeout_sec", 600))
    if timeout_sec < 1:
        raise ConfigError("player.timeout_sec must be >= 1")
    extra_args = tuple(str(a) for a in player_raw.get("extra_args", []))

    coach_raw = raw.get("coach", {})
    coach_mode = str(coach_raw.get("mode", "")).strip()
    if coach_mode not in VALID_COACH_MODES:
        raise ConfigError(
            f"Unsupported coach.mode {coach_mode!r}; choose from 'hc', 'headless', or ''"
        )
    coach_cli = str(coach_raw.get("cli", "codex")).strip()
    if coach_cli not in VALID_COACH_CLIS:
        raise ConfigError(
            f"Unsupported coach.cli {coach_cli!r}; choose from {sorted(VALID_COACH_CLIS)}"
        )
    coach_timeout = int(coach_raw.get("timeout_sec", 300))
    if coach_timeout < 1:
        raise ConfigError("coach.timeout_sec must be >= 1")

    opt_raw = raw.get("optimize", {})
    target_score = float(opt_raw.get("target_score", 0.95))
    if not (0.0 <= target_score <= 1.0):
        raise ConfigError("optimize.target_score must be between 0.0 and 1.0")
    max_calls = int(opt_raw.get("max_calls", 20))
    if max_calls < 1:
        raise ConfigError("optimize.max_calls must be >= 1")
    minibatch_size = int(opt_raw.get("minibatch_size", 2))
    if minibatch_size < 1:
        raise ConfigError("optimize.minibatch_size must be >= 1")
    seed = int(opt_raw.get("seed", 0))
    runs_dir = _resolve_path(root, str(opt_raw.get("runs_dir", ".runs")))

    return HgepaConfig(
        config_path=path,
        root_dir=root,
        project=ProjectConfig(
            name=name,
            target=target,
            editable=editable,
            mount_target=mount_target,
        ),
        bench=BenchConfig(dir=bench_dir, lock_file=lock_file),
        player=PlayerConfig(
            agent=agent,
            model=str(player_raw.get("model", "")).strip(),
            n_concurrent=n_concurrent,
            timeout_sec=timeout_sec,
            extra_args=extra_args,
        ),
        coach=CoachConfig(
            mode=coach_mode,
            cli=coach_cli,
            model=str(coach_raw.get("model", "")).strip(),
            timeout_sec=coach_timeout,
        ),
        optimize=OptimizeConfig(
            target_score=target_score,
            max_calls=max_calls,
            minibatch_size=minibatch_size,
            seed=seed,
            runs_dir=runs_dir,
        ),
    )


def resolve_editable_file(target: Path, rel_path: str) -> Path:
    """Resolve an editable file path against project.target (file or directory)."""
    if target.is_file():
        if target.name == rel_path or rel_path == ".":
            return target
        raise ConfigError(
            f"project.target is a single file ({target.name}), cannot resolve editable {rel_path!r}"
        )
    resolved = (target / rel_path).resolve()
    try:
        resolved.relative_to(target.resolve())
    except ValueError as exc:
        raise ConfigError(f"Editable path escapes project.target: {rel_path!r}") from exc
    return resolved


def load_seed_candidate(config: HgepaConfig) -> dict[str, str]:
    """Read editable files from live project.target into a candidate dict."""
    candidate: dict[str, str] = {}
    for rel in config.project.editable:
        src = resolve_editable_file(config.project.target, rel)
        if not src.is_file():
            raise ConfigError(f"Editable file does not exist: {src}")
        candidate[rel] = src.read_text(encoding="utf-8")
    return candidate


def _discover_split(bench_dir: Path, split: str) -> list[TaskSpec]:
    split_dir = bench_dir / split
    if not split_dir.is_dir():
        return []
    tasks: list[TaskSpec] = []
    for entry in sorted(split_dir.iterdir()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        task_toml = entry / "task.toml"
        if not task_toml.is_file():
            continue
        tasks.append(
            TaskSpec(
                task_id=f"{split}/{entry.name}",
                split=split,
                path=entry,
                instruction_path=entry / "instruction.md",
                dockerfile_path=entry / "environment" / "Dockerfile",
                test_script_path=entry / "tests" / "test.sh",
            )
        )
    return tasks


def discover_tasks(bench_dir: Path) -> tuple[list[TaskSpec], list[TaskSpec]]:
    """Discover train and val Harbor tasks under bench_dir."""
    return _discover_split(bench_dir, "train"), _discover_split(bench_dir, "val")

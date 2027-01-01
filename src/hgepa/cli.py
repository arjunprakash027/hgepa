"""CLI entrypoint for hgepa."""

from __future__ import annotations

import argparse
import sys
from importlib import resources
from pathlib import Path

from hgepa import __version__
from hgepa.apply import apply_winner, format_saved_changes, prepare_apply
from hgepa.clean import clean_images, clean_runs
from hgepa.coach import CoachError
from hgepa.config import ConfigError, load_config
from hgepa.harbor_runner import TrialExecutionError
from hgepa.lock import LOCK_EXIT_CODE, LockMismatchError, write_lock
from hgepa.optimizer import run_baseline, run_optimize
from hgepa.preflight import format_preflight, run_preflight
from hgepa.scaffold import scaffold_benchmark


def load_skill_doc() -> str:
    return resources.files("hgepa").joinpath("skill_doc.md").read_text(encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hgepa",
        description="Connect Harbor, GEPA, and Herdr to optimize skills, prompts, and scripts.",
    )
    parser.add_argument("--version", action="version", version=f"hgepa {__version__}")
    parser.add_argument(
        "--skill",
        action="store_true",
        help="Print the Setup Agent manual (references grilling) and exit.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Path to optimize.toml (default: ./optimize.toml).",
    )

    sub = parser.add_subparsers(dest="command")

    # scaffold
    p_scaf = sub.add_parser("scaffold", help="Generate optimize.toml and starter bench/ tasks.")
    p_scaf.add_argument(
        "dir", type=Path, help="Destination directory for benchmark & optimize.toml."
    )
    p_scaf.add_argument("--target", type=Path, required=True, help="Path to live skill/file/dir.")
    p_scaf.add_argument("--name", default=None, help="Project name (defaults to target name).")
    p_scaf.add_argument("--agent", default="codex", help="Player CLI (default: codex).")
    p_scaf.add_argument("--coach-cli", default="codex", help="Coach CLI (default: codex).")
    p_scaf.add_argument("--coach-mode", default="", choices=["", "hc", "headless"])
    p_scaf.add_argument(
        "--editable", action="append", default=None, help="Editable relative path (repeatable)."
    )
    p_scaf.add_argument("--force", action="store_true", help="Overwrite existing optimize.toml.")

    # validate
    sub.add_parser("validate", help="Run dry-run preflight checks.")

    # lock
    sub.add_parser("lock", help="Write bench.lock.sha256 over bench/ + optimize.toml.")

    # baseline
    p_base = sub.add_parser("baseline", help="Evaluate v0 on val/ tasks only.")
    p_base.add_argument("--no-quota", action="store_true", help="Skip agent-quota snapshot.")

    # run
    p_run = sub.add_parser("run", help="Run Harbor + GEPA reflective optimization.")
    mode_group = p_run.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--hc",
        action="store_true",
        help="Run the coach in a dedicated Herdr space with a changes tab.",
    )
    mode_group.add_argument(
        "--headless", action="store_true", help="Run coach in headless CLI mode."
    )
    p_run.add_argument(
        "--name",
        dest="run_name",
        default=None,
        help="Run name (also used as the Herdr space name in --hc mode; random if omitted).",
    )
    p_run.add_argument("--no-quota", action="store_true", help="Skip agent-quota snapshot.")

    # apply
    p_apply = sub.add_parser("apply", help="Apply winning candidate to live target with backup.")
    p_apply.add_argument("--run", dest="run_id", default=None, help="Specific run ID.")
    p_apply.add_argument(
        "-y", "--yes", action="store_true", help="Confirm applying changes without prompt."
    )

    # clean
    p_clean = sub.add_parser("clean", help="Remove old runs and/or temporary Docker images.")
    p_clean.add_argument("--runs", action="store_true", help="Clean .runs/ run directories.")
    p_clean.add_argument("--images", action="store_true", help="Remove hgepa-* Docker images.")
    p_clean.add_argument("--keep", type=int, default=0, help="Number of most recent runs to keep.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.skill:
        print(load_skill_doc(), end="")
        return 0

    if not args.command:
        parser.print_help()
        return 0

    try:
        if args.command == "scaffold":
            cfg_path = scaffold_benchmark(
                args.dir,
                args.target,
                name=args.name,
                agent=args.agent,
                coach_cli=args.coach_cli,
                coach_mode=args.coach_mode,
                editable=args.editable,
                force=args.force,
            )
            print(f"Scaffolded hgepa benchmark at {cfg_path.parent}")
            print(f"  Config: {cfg_path}")
            print("  Tasks:  bench/train/task-01, bench/val/task-01")
            print("  Next:   edit tasks & test.sh -> hgepa validate -> hgepa lock -> hgepa run")
            return 0

        config = load_config(args.config)

        if args.command == "validate":
            results = run_preflight(config)
            print(format_preflight(results))
            return 1 if any(r.status == "fail" for r in results) else 0

        if args.command == "lock":
            info = write_lock(config.bench.dir, config.config_path, config.bench.lock_file)
            print(f"Locked {len(info.files)} file(s) -> {info.lock_path}")
            print(f"bench_hash: {info.bench_hash}")
            return 0

        if args.command == "baseline":
            outcome = run_baseline(config, use_quota=not args.no_quota)
            rec = outcome.record
            print(
                f"Baseline {outcome.run_id}: val={rec.best_val_score:.4f} "
                f"(trials={rec.total_trials}, cache={rec.cache_hits}, {rec.runtime_sec:.1f}s)"
            )
            return 0

        if args.command == "run":
            mode = "hc" if args.hc else ("headless" if args.headless else None)
            outcome = run_optimize(
                config,
                coach_mode=mode,
                run_name=args.run_name,
                use_quota=not args.no_quota,
            )
            rec = outcome.record
            print(
                f"Completed {outcome.run_id}: val {rec.baseline_val_score:.4f} -> "
                f"{rec.best_val_score:.4f} (trials={rec.total_trials}, cache={rec.cache_hits}, "
                f"reflections={rec.reflections}, stopped={rec.stopped_reason}, {rec.runtime_sec:.1f}s)"
            )
            print(format_saved_changes(outcome.run_dir, outcome.changed_files))
            print(f"Apply after review: hgepa apply --run {outcome.run_id}")
            return 0

        if args.command == "apply":
            plan = prepare_apply(config, run_id=args.run_id)
            print(plan.preview)
            if plan.candidate_hashes == plan.live_hashes:
                return 0
            if not args.yes:
                if not sys.stdin.isatty():
                    print(
                        "Refusing to apply without approval (pass --yes or run interactively).",
                        file=sys.stderr,
                    )
                    return 1
                ans = input("\nApply these changes to live target? [y/N]: ").strip().lower()
                if ans not in ("y", "yes"):
                    print("Aborted.")
                    return 0
            backup_dir, applied = apply_winner(
                config,
                run_id=plan.run_id,
                expected_candidate_hashes=plan.candidate_hashes,
                expected_live_hashes=plan.live_hashes,
            )
            print(f"Applied {len(applied)} file(s). Backup saved at: {backup_dir}")
            return 0

        if args.command == "clean":
            did_any = False
            if args.runs or (not args.runs and not args.images):
                removed_runs = clean_runs(config.optimize.runs_dir, keep=args.keep)
                print(f"Removed {len(removed_runs)} run directory(ies).")
                did_any = True
            if args.images:
                removed_imgs = clean_images()
                print(f"Removed {len(removed_imgs)} Docker image(s).")
                did_any = True
            return 0 if did_any else 1

    except LockMismatchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return LOCK_EXIT_CODE
    except (
        ConfigError,
        CoachError,
        TrialExecutionError,
        FileNotFoundError,
        FileExistsError,
        ValueError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

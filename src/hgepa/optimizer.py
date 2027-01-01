"""GEPA optimization loop with caching, early-stop, and run artifact persistence."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gepa
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gepa.utils.stop_condition import MaxMetricCallsStopper, ScoreThresholdStopper

from hgepa.clean import mark_run_dir
from hgepa.coach import Coach, create_coach
from hgepa.config import HgepaConfig, TaskSpec, discover_tasks, load_seed_candidate
from hgepa.harbor_runner import (
    HarborTrialRunner,
    TrialExecutionError,
    TrialResult,
    TrialRunner,
    materialize_candidate,
    stage_exclude_paths,
    staged_candidate_hash,
)
from hgepa.herdr_space import (
    HerdrSpaceSession,
    generate_random_run_name,
    slugify_run_name,
)
from hgepa.lock import compute_bench_manifest, verify_lock
from hgepa.stats import (
    RunRecord,
    append_history,
    compute_quota_delta,
    snapshot_agent_quota,
    utc_now_iso,
)


def make_run_id(prefix: str = "run", name: str | None = None) -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    base = slugify_run_name(name) if name else prefix
    return f"{base}-{ts}-{uuid.uuid4().hex[:6]}"


class TrialCache:
    """Content-addressed disk cache keyed by (bench_hash, candidate_hash, task_id)."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._data: dict[str, dict[str, Any]] = {}
        if cache_path.is_file():
            try:
                self._data = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._data = {}

    @staticmethod
    def _key(bench_hash: str, cand_hash: str, task_id: str) -> str:
        return f"{bench_hash}:{cand_hash}:{task_id}"

    def get(self, bench_hash: str, cand_hash: str, task_id: str) -> TrialResult | None:
        raw = self._data.get(self._key(bench_hash, cand_hash, task_id))
        if not raw:
            return None
        return TrialResult(
            task_id=task_id,
            score=float(raw["score"]),
            diagnostics=str(raw["diagnostics"]),
            runtime_sec=0.0,
            trial_dir=str(raw.get("trial_dir", "")),
            from_cache=True,
        )

    def put(self, bench_hash: str, cand_hash: str, result: TrialResult) -> None:
        if result.error:
            return
        self._data[self._key(bench_hash, cand_hash, result.task_id)] = {
            "score": result.score,
            "diagnostics": result.diagnostics,
            "trial_dir": result.trial_dir,
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._data, indent=2, sort_keys=True),
            encoding="utf-8",
        )


class _BudgetExhaustedError(Exception):
    """Internal signal raised before spending beyond optimize.max_calls."""


class HgepaAdapter(GEPAAdapter[TaskSpec, dict[str, Any], str]):
    """GEPAAdapter bridging Harbor trials, content-addressed cache, and Coach."""

    def __init__(
        self,
        runner: TrialRunner,
        coach: Coach | None,
        cache: TrialCache,
        bench_hash: str,
        run_dir: Path,
        verify_lock_fn: Callable[[], None] | None = None,
        *,
        base_target: Path | None = None,
        exclude_dirs: Sequence[Path] = (),
        max_calls: int | None = None,
        minibatch_size: int = 1,
        val_task_ids: frozenset[str] = frozenset(),
    ) -> None:
        self.runner = runner
        self.coach = coach
        self.cache = cache
        self.bench_hash = bench_hash
        self.run_dir = run_dir
        self.verify_lock_fn = verify_lock_fn
        self.base_target = base_target
        self.exclude_dirs = tuple(exclude_dirs)
        self.max_calls = max_calls
        self.minibatch_size = minibatch_size
        self.val_task_ids = val_task_ids
        self.total_trials = 0
        self.cache_hits = 0
        self.metric_calls = 0
        self.best_train_score: float | None = None
        self.per_task_results: dict[str, dict[str, Any]] = {}
        self.completed_val_evals: list[tuple[float, dict[str, str]]] = []
        self._eval_counter = 0

    def evaluate(
        self,
        batch: list[TaskSpec],
        candidate: dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[dict[str, Any], str]:
        if self.max_calls is not None and self.metric_calls + len(batch) > self.max_calls:
            raise _BudgetExhaustedError(
                f"Batch of {len(batch)} call(s) would exceed max_calls={self.max_calls} "
                f"(spent={self.metric_calls})"
            )
        if self.verify_lock_fn is not None:
            self.verify_lock_fn()
        self._eval_counter += 1
        cand_digest = staged_candidate_hash(
            candidate,
            base_target=self.base_target,
            exclude_dirs=self.exclude_dirs,
        )
        outputs: list[str] = []
        scores: list[float] = []
        trajectories: list[dict[str, Any]] = []

        for idx, task in enumerate(batch):
            cached = self.cache.get(self.bench_hash, cand_digest, task.task_id)
            if cached is not None:
                self.cache_hits += 1
                res = cached
            else:
                label = f"e{self._eval_counter:03d}_t{idx:02d}"
                res = self.runner.run_trial(task, candidate, self.run_dir, label)
                if self.verify_lock_fn is not None:
                    self.verify_lock_fn()
                if res.error:
                    raise TrialExecutionError(
                        f"Trial failed for {task.task_id}: {res.error} ({res.diagnostics})"
                    )
                self.total_trials += 1
                self.cache.put(self.bench_hash, cand_digest, res)
                agg = self.per_task_results.setdefault(
                    task.task_id, {"passed": 0, "total": 0, "last_score": 0.0}
                )
                agg["total"] += 1
                if res.score >= 1.0:
                    agg["passed"] += 1
                agg["last_score"] = res.score

            self.metric_calls += 1
            outputs.append(res.diagnostics)
            scores.append(res.score)
            if capture_traces:
                instr = (
                    task.instruction_path.read_text(encoding="utf-8", errors="replace").strip()[
                        :2000
                    ]
                    if task.instruction_path.is_file()
                    else ""
                )
                trajectories.append(
                    {
                        "task_id": task.task_id,
                        "instruction": instr,
                        "score": res.score,
                        "diagnostics": res.diagnostics,
                        "from_cache": res.from_cache,
                    }
                )

        if batch and all(t.split == "train" for t in batch):
            batch_avg = sum(scores) / len(scores)
            if self.best_train_score is None or batch_avg > self.best_train_score:
                self.best_train_score = round(batch_avg, 4)

        if (
            self.val_task_ids
            and len(batch) == len(self.val_task_ids)
            and {t.task_id for t in batch} == self.val_task_ids
        ):
            val_avg = sum(scores) / len(scores)
            self.completed_val_evals.append((val_avg, dict(candidate)))

        return EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: dict[str, str],
        eval_batch: EvaluationBatch[dict[str, Any], str],
        components_to_update: list[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        traces = eval_batch.trajectories or []
        records: list[dict[str, Any]] = []
        for trace in traces:
            records.append(
                {
                    "Inputs": {
                        "task_id": trace["task_id"],
                        "instruction": trace.get("instruction", ""),
                    },
                    "Generated Outputs": f"score={trace['score']:.3f}",
                    "Feedback": trace["diagnostics"],
                    "score": trace["score"],
                }
            )
        return {comp: records for comp in components_to_update}

    def propose_new_texts(
        self,
        candidate: dict[str, str],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
    ) -> dict[str, str]:
        if self.coach is None:
            raise RuntimeError("No coach configured for reflective proposal")
        if self.max_calls is not None and self.metric_calls + self.minibatch_size > self.max_calls:
            raise _BudgetExhaustedError(
                f"Remaining budget insufficient for proposed minibatch of {self.minibatch_size} "
                f"(spent={self.metric_calls}, max_calls={self.max_calls})"
            )
        proposed = self.coach.propose(candidate, reflective_dataset, components_to_update)
        if self.verify_lock_fn is not None:
            self.verify_lock_fn()
        return proposed


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    run_dir: Path
    best_candidate: dict[str, str]
    record: RunRecord
    changed_files: tuple[str, ...] = ()


def _save_run_artifacts(
    runs_dir: Path,
    run_dir: Path,
    best_candidate: dict[str, str],
    seed_candidate: dict[str, str],
    record: RunRecord,
) -> Path:
    best_dir = materialize_candidate(best_candidate, run_dir / "best")
    materialize_candidate(seed_candidate, run_dir / "seed")
    record.best_candidate_dir = str(best_dir)
    summary_path = run_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "run_id": record.run_id,
                "command": record.command,
                "bench_hash": record.bench_hash,
                "baseline_val_score": record.baseline_val_score,
                "best_val_score": record.best_val_score,
                "best_train_score": record.best_train_score,
                "total_trials": record.total_trials,
                "cache_hits": record.cache_hits,
                "reflections": record.reflections,
                "runtime_sec": record.runtime_sec,
                "stopped_reason": record.stopped_reason,
                "best_candidate_dir": str(best_dir),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    latest_file = runs_dir / "latest.txt"
    latest_file.write_text(record.run_id + "\n", encoding="utf-8")
    append_history(runs_dir, record)
    return best_dir


def run_baseline(
    config: HgepaConfig,
    *,
    runner: TrialRunner | None = None,
    use_quota: bool = True,
) -> RunOutcome:
    """Evaluate seed candidate (v0) on val/ tasks without optimization."""
    _, val_tasks = discover_tasks(config.bench.dir)
    if not val_tasks:
        raise ValueError(f"No val tasks found in {config.bench.dir / 'val'}")

    verify_fn: Callable[[], Any] | None = None
    if config.bench.lock_file.is_file():

        def _verify_baseline_lock() -> Any:
            return verify_lock(config.bench.dir, config.config_path, config.bench.lock_file)

        verify_fn = _verify_baseline_lock
        lock_info = verify_fn()
        bench_hash = lock_info.bench_hash
    else:
        bench_hash, _ = compute_bench_manifest(config.bench.dir, config.config_path)

    seed_candidate = load_seed_candidate(config)
    run_id = make_run_id("baseline")
    run_dir = config.optimize.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    mark_run_dir(run_dir)

    quota_before = snapshot_agent_quota() if use_quota else None
    t0 = time.monotonic()

    trial_runner = runner or HarborTrialRunner(config)
    cache = TrialCache(config.optimize.runs_dir / "cache.json")
    adapter = HgepaAdapter(
        runner=trial_runner,
        coach=None,
        cache=cache,
        bench_hash=bench_hash,
        run_dir=run_dir,
        verify_lock_fn=verify_fn,
        base_target=config.project.target,
        exclude_dirs=stage_exclude_paths(config),
    )
    batch_res = adapter.evaluate(val_tasks, seed_candidate, capture_traces=False)
    val_score = sum(batch_res.scores) / len(batch_res.scores)

    elapsed = round(time.monotonic() - t0, 3)
    quota_after = snapshot_agent_quota() if use_quota else None

    if verify_fn is not None:
        verify_fn()

    record = RunRecord(
        run_id=run_id,
        timestamp=utc_now_iso(),
        command="baseline",
        bench_hash=bench_hash,
        player_agent=config.player.agent,
        coach_mode="none",
        total_trials=adapter.total_trials,
        cache_hits=adapter.cache_hits,
        reflections=0,
        baseline_val_score=round(val_score, 4),
        best_val_score=round(val_score, 4),
        runtime_sec=elapsed,
        stopped_reason="completed",
        per_task_results=adapter.per_task_results,
        quota_before=quota_before,
        quota_after=quota_after,
        quota_delta=compute_quota_delta(quota_before, quota_after),
    )
    _save_run_artifacts(config.optimize.runs_dir, run_dir, seed_candidate, seed_candidate, record)
    return RunOutcome(
        run_id=run_id,
        run_dir=run_dir,
        best_candidate=seed_candidate,
        record=record,
    )


def run_optimize(
    config: HgepaConfig,
    *,
    coach_mode: str | None = None,
    run_name: str | None = None,
    runner: TrialRunner | None = None,
    coach: Coach | None = None,
    use_quota: bool = True,
) -> RunOutcome:
    """Verify lock, then run GEPA reflective optimization over train/ and val/."""

    def _verify_run_lock() -> Any:
        return verify_lock(config.bench.dir, config.config_path, config.bench.lock_file)

    lock_info = _verify_run_lock()
    bench_hash = lock_info.bench_hash

    train_tasks, val_tasks = discover_tasks(config.bench.dir)
    if not train_tasks or not val_tasks:
        raise ValueError(
            f"Need >=1 train and >=1 val task in {config.bench.dir} "
            f"(found train={len(train_tasks)}, val={len(val_tasks)})"
        )

    if config.optimize.max_calls < len(val_tasks):
        raise ValueError(
            f"optimize.max_calls ({config.optimize.max_calls}) is insufficient for "
            f"initial validation of {len(val_tasks)} val task(s)"
        )

    resolved_mode = coach_mode or config.coach.mode
    if coach is None and resolved_mode not in ("hc", "headless"):
        raise ValueError(
            "Coach mode is required: pass `--hc` or `--headless` (or set coach.mode in optimize.toml)"
        )

    seed_candidate = load_seed_candidate(config)
    display_name = (run_name or "").strip() or generate_random_run_name()
    run_id = make_run_id("run", name=display_name)
    run_dir = config.optimize.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    mark_run_dir(run_dir)

    space_session: HerdrSpaceSession | None = None
    if coach is None and resolved_mode == "hc":
        space_session = HerdrSpaceSession.create(
            space_name=display_name,
            run_dir=run_dir,
            project_name=config.project.name,
            target=config.project.target,
            editable=config.project.editable,
            bench_hash=bench_hash,
        )

    quota_before = snapshot_agent_quota() if use_quota else None
    t0 = time.monotonic()

    minibatch_size = min(config.optimize.minibatch_size, len(train_tasks))
    trial_runner = runner or HarborTrialRunner(config)
    active_coach = coach or create_coach(
        resolved_mode,
        config.coach,
        run_dir,
        Path.cwd(),
        space_id=space_session.space_id if space_session else None,
        space_session=space_session,
    )
    cache = TrialCache(config.optimize.runs_dir / "cache.json")
    adapter = HgepaAdapter(
        runner=trial_runner,
        coach=active_coach,
        cache=cache,
        bench_hash=bench_hash,
        run_dir=run_dir,
        verify_lock_fn=_verify_run_lock,
        base_target=config.project.target,
        exclude_dirs=stage_exclude_paths(config),
        max_calls=config.optimize.max_calls,
        minibatch_size=minibatch_size,
        val_task_ids=frozenset(t.task_id for t in val_tasks),
    )

    stoppers = [
        ScoreThresholdStopper(config.optimize.target_score),
        MaxMetricCallsStopper(config.optimize.max_calls),
    ]

    budget_exhausted = False
    gepa_result = None
    try:
        gepa_result = gepa.optimize(
            seed_candidate=seed_candidate,
            trainset=train_tasks,
            valset=val_tasks,
            adapter=adapter,
            stop_callbacks=stoppers,
            reflection_minibatch_size=minibatch_size,
            perfect_score=1.0,
            seed=config.optimize.seed,
            run_dir=str(run_dir / "gepa_state"),
            display_progress_bar=False,
        )
    except _BudgetExhaustedError:
        budget_exhausted = True

    elapsed = round(time.monotonic() - t0, 3)
    quota_after = snapshot_agent_quota() if use_quota else None

    _verify_run_lock()

    if budget_exhausted:
        if not adapter.completed_val_evals:
            raise ValueError(
                "Optimization exhausted max_calls before completing initial validation"
            )
        baseline_val = float(adapter.completed_val_evals[0][0])
        best_val_raw, best_cand = max(adapter.completed_val_evals, key=lambda item: item[0])
        best_val = float(best_val_raw)
        best_candidate = dict(best_cand)
        stopped_reason = "target_score" if best_val >= config.optimize.target_score else "max_calls"
    else:
        assert gepa_result is not None
        val_scores = list(gepa_result.val_aggregate_scores)
        baseline_val = float(val_scores[0]) if val_scores else 0.0
        best_val = max(val_scores) if val_scores else baseline_val
        best_candidate = dict(gepa_result.best_candidate)

        if best_val >= config.optimize.target_score:
            stopped_reason = "target_score"
        elif gepa_result.total_metric_calls >= config.optimize.max_calls:
            stopped_reason = "max_calls"
        else:
            stopped_reason = "completed"

    record = RunRecord(
        run_id=run_id,
        timestamp=utc_now_iso(),
        command="run",
        bench_hash=bench_hash,
        player_agent=config.player.agent,
        coach_mode=resolved_mode or "custom",
        total_trials=adapter.total_trials,
        cache_hits=adapter.cache_hits,
        reflections=active_coach.reflection_count,
        baseline_val_score=round(baseline_val, 4),
        best_val_score=round(best_val, 4),
        best_train_score=adapter.best_train_score,
        runtime_sec=elapsed,
        stopped_reason=stopped_reason,
        per_task_results=adapter.per_task_results,
        quota_before=quota_before,
        quota_after=quota_after,
        quota_delta=compute_quota_delta(quota_before, quota_after),
    )
    _save_run_artifacts(config.optimize.runs_dir, run_dir, best_candidate, seed_candidate, record)
    changed_files = tuple(
        sorted(path for path, text in best_candidate.items() if seed_candidate.get(path) != text)
    )
    if space_session is not None:
        space_session.record_final(
            run_id=run_id,
            baseline_val=record.baseline_val_score,
            best_val=record.best_val_score,
            best_train=record.best_train_score,
            changed_files=changed_files,
        )
    return RunOutcome(
        run_id=run_id,
        run_dir=run_dir,
        best_candidate=best_candidate,
        record=record,
        changed_files=changed_files,
    )

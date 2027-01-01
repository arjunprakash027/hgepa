# hgepa — Setup Agent Manual

`hgepa` connects Harbor (Docker benchmark runner), GEPA (reflective optimizer), and optionally Herdr (`hc`) to optimize skills, prompts, instruction files, and helper scripts with measured before/after scores.

## Setup Agent Workflow

1. **Interview first (`grilling` / `grill-me`, stop early):**
   Before creating files, interview the user briefly to identify:
   - What specific failure modes happen today.
   - Which files are editable (for example `SKILL.md`, `scripts/*`, `references/*`, `CLAUDE.md`).
   - What measurable checks define success (`PASS`/`FAIL` rules) on `train/` and unseen `val/` tasks.
   - Which player CLI (`codex`, `agy`, `claude-code`, `pi`) and coach mode (`--hc` or `--headless`) to use.
   Stop the interview as soon as these four items are clear.

2. **Choose benchmark location:**
   - For a project-local target: use `bench/` inside the project.
   - For a global skill under `~/.agents/skills/<name>/`: put the benchmark in `~/Drive/projects/evals/<name>/` so `~/.agents/skills/` stays clean.

3. **Scaffold and write real tasks:**
   ```sh
   hgepa scaffold <bench-parent-dir> --target <live-target-path> --agent <cli>
   ```
   Populate `bench/train/*` and `bench/val/*` with realistic tasks.
   Every `tests/test.sh` must write:
   - `/logs/verifier/reward.txt` — a float in `[0.0, 1.0]`.
   - `/logs/verifier/diagnostics.txt` — crisp `PASS:` / `FAIL:` lines explaining what passed or failed.

4. **Validate before asking for approval:**
   ```sh
   hgepa validate
   ```
   Fix every `FAIL` item before continuing.

5. **Show a 5-line approval summary:**
   Present:
   1. Target & editable files (frozen files stay untouched).
   2. Train/val task count and verifier contract.
   3. Player CLI, concurrency (`n_concurrent = 1` default on 8 GB Mac), and coach mode (`--hc` or `--headless`).
   4. Budget (`target_score`, `max_calls`).
   5. Exact commands to run (`hgepa lock && hgepa run --hc` or `--headless`).

   Wait for user approval before running `hgepa lock` and `hgepa run`.

6. **Run, inspect, and apply only on approval:**
   - `hgepa lock` writes `bench.lock.sha256` over `bench/` and `optimize.toml`. Any mid-run tampering exits with code `2`.
   - `hgepa baseline` runs `v0` only (useful after updating tasks).
   - `hgepa run --hc [--name <run-name>]` runs the coach in a dedicated Herdr space. The `changes` tab lists the files the coach proposes to change.
   - `hgepa run --headless [--name <run-name>]` optimizes editable files headlessly in isolation (never edits live target files).
   - Review the validation scores and changed file names in the run summary. Open the original and winning files at the paths shown.
   - Run `hgepa apply --run <id>` after review. It lists the affected live files and backs up existing files before applying the winner.

## Command Reference

| Command | Purpose |
| --- | --- |
| `hgepa --skill` | Print this manual. |
| `hgepa scaffold <dir> --target <path>` | Generate `optimize.toml`, Dockerfiles, `bench/train/`, `bench/val/`, `test.sh`. |
| `hgepa validate` | Checks the config, Harbor, Docker, disk space, agent quota, and verifier contract. |
| `hgepa lock` | Write `bench.lock.sha256` over `bench/` + `optimize.toml`. |
| `hgepa baseline` | Evaluate `v0` on `val/` tasks. |
| `hgepa run <--hc \| --headless>` | Run Harbor + GEPA with caching and early stop. |
| `hgepa apply [--run <id>] [--yes]` | Back up live target and apply winning candidate. |
| `hgepa clean [--runs] [--images]` | Remove old runs and temporary Docker images. |

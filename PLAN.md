# `hgepa` — Plan (Short & Clear)

**What it is:** A small Python CLI (`~/Drive/projects/hgepa/`) that connects **Harbor** (Docker benchmark runner), **GEPA** (reflective optimizer), and optionally **Herdr (`hc`)** so you can improve any skill, prompt, instruction file, or script with real before/after scores.

**Workflow.** Tell the setup agent what to improve. It prepares the benchmark and configuration for your approval. After the run, review the saved files and approve the changes with `hgepa apply`.

---

## 1. The 3 Roles

```text
You ("improve forge for X")
  └─► Setup Agent: reads `hgepa --skill` → quick `grilling` → `hgepa scaffold` + `validate`
        └─► you approve 5-line summary → `hgepa lock && hgepa run`
              ├─► Player (Harbor Docker, 1 CLI): runs task with candidate skill
              ├─► Verifier (tests/test.sh): writes `reward.txt` (0–1) + `diagnostics.txt` (PASS/FAIL reasons)
              └─► Coach (GEPA + `--hc` pane or `--headless`): reads train failures → rewrites editable files
                    └─► promotes only if unseen `val/` improves → stops at target/cap → review saved files → `hgepa apply`
```

---

## 2. Locked Decisions

- **Name:** `hgepa` (Python 3.13+, `uv`, only `gepa` as Python dep + stdlib `tomllib`).
- **Setup Agent interview:** `hgepa --skill` references `grilling` / `grill-me` (stop early) so the agent pins down real failures before scaffolding.
- **Benchmarks location:** `bench/` next to a project, or `~/Drive/projects/evals/<skill-name>/` for global skills (`~/.agents/skills/` stays clean).
- **Editable vs. Frozen (`hgepa lock`):**
  - GEPA may only edit files listed in `optimize.toml` (`SKILL.md`, `scripts/*`, `references/*`, `CLAUDE.md`, etc.).
  - `hgepa lock` hashes `bench/` + `optimize.toml` (`bench.lock.sha256`) so nothing tampers with tests mid-run and every stat entry is tagged with its exact `bench_hash`.
- **Who writes `diagnostics.txt`:** Your verifier (`tests/test.sh` / `verify.py`) writes crisp `PASS`/`FAIL` lines after grading the player's output (or calls a locked-rubric LLM judge for fuzzy tasks). Raw chat transcripts stay separate.
- **Coach mode:** Explicit `--hc` or `--headless` (or set in `optimize.toml`). In `--hc` mode, the coach runs in a visible Herdr pane and writes its proposed candidate to `.runs/<run-id>/reflect-<n>.out.md` (clean file handoff, no terminal scraping).
- **Player CLI in v0.1** Use one player CLI (`codex`, `agy`, `claude-code`, or `pi`). On an 8 GB Mac, use the default `n_concurrent = 1`.
- **Review and apply.** Show the score change, changed file names, and paths to the saved original and winning files. Use the same summary in the terminal and Herdr. Before approval, show which live files `hgepa apply` will change. Back up existing files before writing the winner.

---

## 3. CLI Surface (v0.1)

| Command | Purpose |
| --- | --- |
| `hgepa --skill` | Agent manual (references `grilling`, registered in `climan`). |
| `hgepa scaffold <dir> --target <path>` | Generates `optimize.toml`, Dockerfiles, `bench/train/`, `bench/val/`, `test.sh`. |
| `hgepa validate` | Checks the config, Docker, authentication, disk space, agent quota, and verifier contract. |
| `hgepa lock` | Writes `bench.lock.sha256` over `bench/` + `optimize.toml`. |
| `hgepa baseline` | Runs `v0` only (use after tweaking a benchmark). |
| `hgepa run <--hc \| --headless>` | Runs Harbor + GEPA with caching, early-stop callback (`target_score`), and `max_calls`. |
| `hgepa apply` | Show the affected live files. Apply the winner after approval and back up existing files. |
| `hgepa clean [--runs] [--images]` | Removes old runs and temporary Docker images. |

---

## 4. Build Order & Acceptance Checks

1. **v0.1 Core Build (`src/hgepa/` + `tests/` + `Taskfile.yml`):**
   - Modules: `cli`, `config`, `lock`, `stats`, `preflight`, `harbor_runner`, `coach` (`--hc` + `--headless`), `optimizer` (GEPA + early-stop + cache), `scaffold`, `apply`, `skill_doc.md`.
   - Run `task check`. Verify that a run lists changed files and gives the paths to both versions. Verify that apply pins the selected run and backs up existing files.
   - Verify that a change to `test.sh` stops optimization with exit code `2`. Verify that optimization stops at `target_score`.
   - Complete one live run with `--hc` and one with `--headless`.
2. **Phase 0 Validation Gate (`forge`):**
   - Test `hgepa` on **a small, targeted tweak to `forge`** (benchmark in `~/Drive/projects/evals/forge/`).
   - Compare **v0 baseline** vs. **1-shot LLM rewrite** vs. **GEPA loop** on unseen `val/` tasks.
3. **v0.2 (only if Phase 0 proves multi-step value):**
   - Multi-CLI matrix (`codex` + `agy` + `claude-code`), GEPA `merge`/`refiner`, built-in LLM-judge helper.

---

## 5. Ponytail Audit Repair Plan (v0.1 Hardening)

| # | Area | Fix | Verification |
| --- | --- | --- | --- |
| 1 | `cli.py` / `apply.py` | Keep the selected run and the file hashes from the preview. Reject changes to those files before writing. | Tests verify that changing `latest.txt` keeps the selected run and that file changes stop the apply. |
| 2 | `harbor_runner.py` | Exclude configured `runs_dir` (including nested/custom paths) and staging destination when copying `base_target` into stage, preserving real siblings. | Regression test with target containing default and nested custom runs dirs verifies no recursion and sibling preservation. |
| 3 | `harbor_runner.py` / `optimizer.py` / `cli.py` | Reject timeouts, missing `harbor`, non-zero errors, and missing/malformed/out-of-range rewards with `TrialExecutionError` (no 0.0/success/history/cache); preserve legitimate `0.0`. | Regression tests for each failure mode and legitimate `0.0` score. |
| 4 | `harbor_runner.py` / `optimizer.py` | Key trial cache and staging digest on actual staged files (editable + frozen siblings), excluding generated `runs_dir`. | Regression test confirms changed supporting file misses cache, unchanged hits, and generated tree changes still hit. |
| 5 | `sandbox.py` / `coach.py` | Enforce OS write-isolation sandbox (`sandbox-exec` on macOS, `bwrap` on Linux) for both `--headless` and `--hc` coaches; preserve handoff; fail clearly when backend unavailable. | Real macOS `sandbox-exec` test with temp files blocks live writes, allows handoff, and missing backend raises `CoachError`. |
| 6 | `optimizer.py` | Re-verify `bench.lock.sha256` after each trial before caching/scoring and before publishing artifacts, including final early-stop trial and locked `baseline`. | Regression tests tampering during final trial and locked baseline return exit code `2` with no cache/publish. |
| 7 | `apply.py` | Preserve live file permissions when applying changes and creating backups. | A test verifies that permissions of `0755` remain on the applied file and its backup. |
| 8 | `scaffold.py` | Make `scaffold --force` overwrite only `optimize.toml`, preserving existing task/verifier/Dockerfile/instructions while filling missing scaffold files. | Regression test verifies custom task files are preserved and missing ones restored. |
| 9 | `optimizer.py` | Reject `max_calls < len(val_tasks)` upfront and enforce hard budget guard before overspending later batches, reporting actual validated winner/scores. | Regression tests cover insufficient initial budget and mid-loop batch cap boundary. |

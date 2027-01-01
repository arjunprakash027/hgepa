<div align="center">
  <img src="assets/hgepa-icon.png" alt="hgepa icon" width="128" height="128" />
  <h1>hgepa</h1>
  <p><strong>Optimize AI agent skills, prompts, instructions, and helper scripts with measured before/after scores.</strong></p>
  <p>
    Connects <a href="https://github.com/harbor-framework/harbor">Harbor</a> (Docker benchmark runner),
    <a href="https://github.com/gepa-ai/gepa">GEPA</a> (reflective prompt evolution), and optionally
    <a href="https://herdr.dev">Herdr</a> (<code>hc</code> / <code>herdr-app</code>) for live coach panes.
  </p>
</div>

---

## What Is `hgepa`?

`hgepa` is a standalone Python 3.13+ CLI for improving the text artifacts that guide coding agents—such as `SKILL.md`, `CLAUDE.md`, `AGENTS.md`, system prompts, and helper scripts—using real containerized benchmarks instead of guesswork.

Each run evaluates candidate edits against isolated **Harbor** Docker tasks, feeds crisp `PASS:` / `FAIL:` verifier diagnostics to a **GEPA** reflective coach, promotes edits only when unseen validation tasks improve, and never touches your live files until you review and explicitly run `hgepa apply`.

## How Harbor, GEPA, and Herdr Fit Together

```mermaid
flowchart LR
    U["You / Setup Agent\n(hgepa --skill -> scaffold -> validate -> lock)"] --> R["hgepa run\n(GEPA optimization loop)"]

    subgraph Loop["Isolated Optimization Loop (live files untouched)"]
        R --> P["Player (Harbor + Docker)\nRuns train/ and val/ tasks\nwith staged candidate files"]
        P --> V["Verifier (tests/test.sh)\nWrites reward.txt (0..1)\n+ diagnostics.txt (PASS/FAIL)"]
        V --> C["Coach (GEPA Reflection)\nSandboxed CLI (--hc or --headless)\nReads train failures -> edits allowed files"]
        C -->|Promotes only if val/ improves| R
    end

    C -. "--hc mode" .-> H["Herdr Space\nVisible coach pane +\nlive changes tab"]
    R --> A["Saved Artifacts (.runs/<run-id>/)\nseed/ vs best/ + summary.json"]
    A --> AP["hgepa apply\nApproval + timestamped backup"]
```

- **[Harbor](https://github.com/harbor-framework/harbor)** runs your coding-agent CLI (the **Player**: `codex`, `agy`, `claude-code`, `pi`, etc.) inside clean, reproducible Docker containers against `bench/train/` and `bench/val/` tasks and collects `reward.txt` + `diagnostics.txt` from `tests/test.sh`.
- **[GEPA](https://github.com/gepa-ai/gepa)** drives the reflective optimization loop: it maintains a Pareto-efficient frontier of candidates, inspects per-task verifier diagnostics, asks the **Coach** to rewrite only the declared `editable` files, and stops early at `target_score` or `max_calls`.
- **[Herdr](https://herdr.dev)** *(optional, `--hc` mode)* gives each run its own dedicated Herdr space with a live `changes` tab tailing proposed edits and final scores, plus visible coach panes using clean file handoff (`.out.md`) instead of terminal scraping.

## When to Use `hgepa` vs. `gepa.optimize_anything` vs. `dspy.GEPA`

All three use GEPA's reflective evolution under the hood, but each targets a different layer:

| Tool | Best for | Execution environment | What gets optimized |
| --- | --- | --- | --- |
| **`hgepa`** | Optimizing **agent skills, prompts, `CLAUDE.md`, and helper scripts** executed by an AI coding agent CLI | Isolated **Harbor** Docker containers with locked `train/` and `val/` tasks, OS-sandboxed coach, and backup-on-apply | Files listed in `project.editable` (`SKILL.md`, `CLAUDE.md`, `scripts/*`, `references/*`) |
| **[`gepa.optimize_anything`](https://gepa-ai.github.io/gepa/api/optimize_anything/optimize_anything/)** | Optimizing **standalone code or text artifacts** (C++ latency kernels, SQL queries, configs, SVGs, schedules) scored by a fast local Python evaluator—no AI player needed | Direct Python function call (`evaluator(candidate, example) -> (score, side_info)`) | Any string or dict of text components |
| **[`dspy.GEPA`](https://dspy.ai/api/optimizers/GEPA/overview/)** | Optimizing **multi-step Python LLM pipelines** (`dspy.Module` programs) that you build and run yourself | Native DSPy program execution + DSPy metric with textual feedback | Prompts / instructions across every predictor in a DSPy module |

**Rule of thumb:**
- Need an **AI agent CLI** (`codex`, `claude-code`, `agy`, `pi`) to run inside Docker against real filesystem/CLI tasks and be graded by `test.sh`? Use **`hgepa`**.
- Have a **fast local evaluator** in Python for code, SQL, or configs with no AI player in the loop? Use **`gepa.optimize_anything`** directly.
- Building a **compound LLM pipeline** in Python with DSPy modules? Use **`dspy.GEPA`**.

---

## Installation

### Prerequisites
- **Python 3.13+** and **[`uv`](https://docs.astral.sh/uv/)**
- **Docker** (running locally for Harbor containers)
- **[Harbor CLI](https://docs.harborframework.com)** (`uv tool install harbor`)
- At least one supported player/coach CLI installed and authenticated (`codex`, `agy`, `claude-code` / `claude`, or `pi`)
- *(Optional)* **[Herdr](https://herdr.dev)** (`herdr-app` + `hc`) if you want `--hc` mode

### Install `hgepa`

From a local checkout:

```bash
git clone <repo-url> hgepa
cd hgepa
uv sync
uv run hgepa --version
```

Or install as a global `uv` tool from the checkout:

```bash
uv tool install --editable .
hgepa --help
```

---

## Quickstart

### 1. Scaffold a benchmark

Point `hgepa scaffold` at the live skill directory or file you want to optimize (for global skills under `~/.agents/skills/<name>/`, keep the benchmark in a separate directory such as `~/Drive/projects/evals/<name>/`):

```bash
hgepa scaffold ./evals/my-skill \
  --target ~/.agents/skills/my-skill \
  --agent codex \
  --coach-cli codex
cd ./evals/my-skill
```

This creates:

```text
evals/my-skill/
├── optimize.toml
└── bench/
    ├── train/task-01/
    │   ├── task.toml
    │   ├── instruction.md
    │   ├── environment/Dockerfile
    │   └── tests/test.sh
    └── val/task-01/
        ├── task.toml
        ├── instruction.md
        ├── environment/Dockerfile
        └── tests/test.sh
```

### 2. Write real `train/` and `val/` tasks

Replace the starter tasks with realistic scenarios. Each `tests/test.sh` must write two files:
- `/logs/verifier/reward.txt` — a float in `[0.0, 1.0]`
- `/logs/verifier/diagnostics.txt` — concise `PASS:` / `FAIL:` lines explaining what passed or failed

### 3. Validate, lock, and run

```bash
# Check config, Docker, Harbor, disk space, quota, and verifier contract
hgepa validate

# Lock bench/ + optimize.toml into bench.lock.sha256
hgepa lock

# (Optional) Measure v0 baseline on val/ tasks only
hgepa baseline

# Optimize with a visible Herdr space (--hc) or headlessly (--headless)
hgepa run --hc --name my-skill-v1
# or:
hgepa run --headless --name my-skill-v1
```

### 4. Review and apply

`hgepa run` prints the before/after validation score, changed file names, and paths to `.runs/<run-id>/seed` (original) and `.runs/<run-id>/best` (winner). After inspecting the files:

```bash
hgepa apply --run <run-id>
```

`hgepa apply` shows the exact live files that will change, asks for confirmation, backs up your existing live files to `.runs/<run-id>/backup/<timestamp>/`, and copies the winner into place.

> **Tip (Setup Agent workflow):** Run `hgepa --skill` to print the built-in Setup Agent manual, which instructs a coding agent to run a short `grilling` / `grill-me` interview, scaffold tasks, validate them, and present a 5-line approval summary before running `hgepa lock` and `hgepa run`.

---

## CLI Command Overview

Global options: `--version`, `--skill`, `-c / --config <path>` (defaults to `./optimize.toml`).

| Command | Key flags | Purpose |
| --- | --- | --- |
| `hgepa --skill` | — | Print the Setup Agent manual and exit. |
| `hgepa scaffold <dir>` | `--target <path>`, `--name`, `--agent`, `--coach-cli`, `--coach-mode {hc,headless}`, `--editable <rel>` (repeatable), `--force` | Generate `optimize.toml` and starter `bench/train/` and `bench/val/` tasks (`--force` overwrites only `optimize.toml` and fills missing scaffold files). |
| `hgepa validate` | — | Run dry-run preflight checks (config, Harbor, Docker, disk space, agent quota, and verifier contract). |
| `hgepa lock` | — | Hash `bench/` + `optimize.toml` into `bench.lock.sha256`. |
| `hgepa baseline` | `--no-quota` | Evaluate `v0` on `val/` tasks only (useful after editing a benchmark). |
| `hgepa run` | `--hc \| --headless`, `--name <name>`, `--no-quota` | Run Harbor + GEPA with content-addressed trial caching, `target_score` early stop, and `max_calls` budget guard. |
| `hgepa apply` | `--run <run-id>`, `-y / --yes` | Preview affected live files, back up existing files, and apply the winning candidate after approval. |
| `hgepa clean` | `--runs`, `--images`, `--keep <n>` | Remove old `.runs/` directories and/or temporary `hgepa-*` Docker images. |

---

## `optimize.toml` Overview

```toml
[project]
name = "my-skill"
target = "/path/to/live/skill"   # File or directory; never modified during `hgepa run`
editable = ["SKILL.md"]          # Relative paths inside `target` that GEPA may edit
mount_target = ""                # Optional container mount override

[bench]
dir = "bench"
lock_file = "bench.lock.sha256"

[player]
agent = "codex"                  # codex | agy | antigravity-cli | claude-code | pi | nop | oracle
model = "gpt-5.3-codex"          # Optional model override
n_concurrent = 1                 # Default 1 (safe on 8 GB Macs)
timeout_sec = 600
extra_args = []

[coach]
mode = ""                        # "" (pass --hc or --headless on CLI), "hc", or "headless"
cli = "codex"                    # codex | agy | claude | pi
model = ""                       # Optional model override
timeout_sec = 300

[optimize]
target_score = 0.95              # Early-stop validation threshold in [0.0, 1.0]
max_calls = 20                   # Hard trial budget (must be >= number of val tasks)
minibatch_size = 2               # Train tasks sampled per GEPA reflection step
seed = 0
runs_dir = ".runs"
```

---

## Herdr Space & Live Changes Workflow (`--hc`)

When you run `hgepa run --hc [--name <run-name>]`:

1. **Dedicated Herdr space:** `hgepa` creates a Herdr space named `<run-name>` (or a random name such as `hgepa-amber-falcon-3a9f`) anchored to `.runs/<run-id>/`.
2. **Live `changes` tab:** The space opens a `changes` tab tailing `.runs/<run-id>/skill-changes.log`, which streams each reflection's proposed file changes as they happen and prints the final `val` score delta, changed file names, and paths to `seed/` and `best/`.
3. **Clean file handoff:** Each reflection launches the coach inside a visible Herdr pane and writes its proposed candidate to `.runs/<run-id>/reflect-<n>.out.md`—no brittle terminal scraping.
4. **Review & apply:** Compare `.runs/<run-id>/seed` against `.runs/<run-id>/best` with your preferred diff tool, then run `hgepa apply --run <run-id>`.

---

## Safety Guarantees

- **Locked benchmark integrity (`bench.lock.sha256`):** `hgepa lock` hashes every file under `bench/` plus `optimize.toml`. `hgepa run` (and locked `baseline`) re-verifies the lock before and after trials and before publishing artifacts. Any missing, added, or modified benchmark file aborts immediately with **exit code `2`** without caching or publishing results.
- **Live target is never touched during `run`:** Candidates are materialized into isolated staging directories under `.runs/`, excluding any configured `runs_dir` to prevent recursive copies. The trial cache is keyed on `(bench_hash, staged_candidate_hash, task_id)` across both editable files and frozen siblings.
- **OS-sandboxed coach subprocesses:** Both `--hc` and `--headless` coaches run under an OS-enforced filesystem write-isolation sandbox (`sandbox-exec` Seatbelt profile on macOS, `bwrap` read-only root bind on Linux) that denies all writes outside the coach's scratch/handoff directory. If no supported sandbox backend is available, `hgepa` refuses to run an unsandboxed coach.
- **Pinned, backed-up `apply`:** `hgepa apply` pins the selected `run_id` and the SHA-256 hashes of both winning candidate files and live target files at preview time. If either side changes before confirmation, `apply` aborts. On approval, it backs up existing live files to `.runs/<run-id>/backup/<timestamp>/` and preserves file permissions (such as `0755` on scripts).
- **Strict trial and budget accounting:** Timeouts, missing `harbor`, non-zero errors, or missing/malformed/out-of-range rewards raise `TrialExecutionError` instead of silently recording `0.0` or poisoning the cache. `max_calls` is validated upfront (`>= len(val_tasks)`) and enforced before overspending batches.

---

## Development

```bash
# Run lint, format check, and pytest
task check

# Optional: install Git 2.54+ Ruff pre-commit hook
task hooks:install
```

See [PLAN.md](PLAN.md) for architecture decisions and [ROADMAP.md](ROADMAP.md) for planned improvements.

---

## References

- **GEPA Repository:** [gepa-ai/gepa](https://github.com/gepa-ai/gepa)
- **GEPA Paper:** Agrawal et al., *GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning* — [arXiv:2507.19457](https://arxiv.org/abs/2507.19457)
- **GEPA Docs & `optimize_anything`:** [Documentation](https://gepa-ai.github.io/gepa/) · [Introducing `optimize_anything` Blog](https://gepa-ai.github.io/gepa/blog/introducing-optimize-anything/) · [`optimize_anything` API Reference](https://gepa-ai.github.io/gepa/api/optimize_anything/optimize_anything/)
- **Harbor Framework:** [harbor-framework/harbor](https://github.com/harbor-framework/harbor) · [Harbor Docs](https://docs.harborframework.com)
- **DSPy & `dspy.GEPA`:** [stanfordnlp/dspy](https://github.com/stanfordnlp/dspy) · [`dspy.GEPA` Overview](https://dspy.ai/api/optimizers/GEPA/overview/)
- **Herdr:** [herdr.dev](https://herdr.dev) · [herdrdev/herdr](https://github.com/herdrdev/herdr) · [herdrdev/herdr-core](https://github.com/herdrdev/herdr-core)

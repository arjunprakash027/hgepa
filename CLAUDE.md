# hgepa

Standalone Python CLI connecting **Harbor** (Docker benchmark runner), **GEPA** (reflective optimizer), and optionally **Herdr (`hc`)** (visible coach panes) to optimize skills, prompts, instructions, and helper scripts.

## Read First
- [PLAN.md](PLAN.md) — approved, Plannotator-reviewed design & build plan with all locked decisions.
- [ROADMAP.md](ROADMAP.md) lists release priorities and planned improvements.

## Key Decisions Already Locked
- **Tool name:** `hgepa` (uv-managed Python 3.13+, only `gepa` as Python dep; stdlib `tomllib`).
- **Setup Agent contract:** `hgepa --skill` instructs agents to run `grilling` / `grill-me` (stop early) before `hgepa scaffold` and `hgepa validate`.
- **Benchmarks location:** `bench/` inside a project, or `~/Drive/projects/evals/<skill-name>/` for global skills.
- **Safety:** `hgepa lock` hashes `bench/` + `optimize.toml` (prevents test tampering & tags stats by benchmark version); `hgepa run` never edits live target files; `hgepa apply` requires explicit approval.
- **Coach modes:** explicit `--hc` (Herdr pane with `.out.md` file handoff) or `--headless` (`-p`/`exec`).
- **Run results.** The terminal and Herdr show validation scores, changed file names, and paths to the saved files.
- **First real validation target:** a small tweak to `forge` (1 player CLI in v0.1).

## Checks
- With Git 2.54 or later, run `task hooks:install` once per checkout. The hook runs Ruff lint on staged files.
- Run `task check` before claiming work done. GitHub Actions runs the same lint, format, and test checks on pushes and pull requests.

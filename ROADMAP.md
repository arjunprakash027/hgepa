# hgepa roadmap

This roadmap tracks release priorities. See [PLAN.md](PLAN.md) for implementation details and acceptance checks.

## v0.1 core workflow

- Run one player against one benchmark with training and validation tasks.
- Save the original files, the winning files, and the validation scores for each run.
- Require approval before applying the winner. Back up existing files before writing changes.
- Validate the workflow on a small Forge change. Compare the original skill, a single rewrite, and the GEPA winner on the same validation tasks.

## Later releases

| Item | Current state | Acceptance check |
| --- | --- | --- |
| Diff review | v0.1 lists changed files and links the saved original and winner by path. | Review the winner file by file in a dedicated viewer. Apply the reviewed run only if the files match the preview. |
| Run statistics | v0.1 shows the result of each run and retains local run records. | Compare runs against the same benchmark version. Report new trials and cache hits separately. |
| Harbor recipes | Explore how to find and reuse well-tested Harbor tasks shared by other authors. | Reuse a published task in an hgepa benchmark. Record its source, version, and setup requirements. |
| More agents and optimization strategies | The core workflow uses one player. | Validate the core workflow before comparing more players or adding search strategies. |

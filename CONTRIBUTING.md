# Contributing

Run commands from the repository root. Python 3.10 or newer is required; CI
tests Python 3.11 on Linux and 3.12 on Windows. Node.js runs the dashboard
regressions, and FFmpeg runs the video encoder checks.

## Isolated development

Use a separate worktree when the existing checkout has ongoing work:

```bash
git fetch origin
git worktree add -b my-change .worktrees/my-change <base-branch>
cd .worktrees/my-change
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,webrtc,vlm]'
```

Replace `<base-branch>` with the branch you intend to change. On PowerShell,
create the environment with `python -m venv .venv` and activate it with
`.\.venv\Scripts\Activate.ps1`. Each worktree needs its own environment and
local settings. Copy `.env.example` to `.env` only when running the service;
the offline tests do not need service credentials or model downloads.

## Local development

After activating the environment above, start the production console with analysis stopped:

```bash
HARNESS_AUTOSTART=false HARNESS_HOST=127.0.0.1 goodvision-harness
```

In PowerShell, set `$env:HARNESS_AUTOSTART = 'false'` and
`$env:HARNESS_HOST = '127.0.0.1'` before running the same launcher. Open
`http://127.0.0.1:8080`. The console persists settings under `.goodvision/` by
default; override `HARNESS_DEPLOYMENT_SETTINGS_PATH` to select another writable
data directory. Configure credentials and model services, connect video, then
start analysis. Missing dependencies produce an error rather than synthetic
results. Offline tests inject their own runtimes and fake clients.

`goodvision-harness-cli` retains the window lifecycle, `vision_result` and final-state JSONL output.
For source containers, use the [deployment guide](docs/guides/deployment.md).

### Known-person gallery

For real local face recognition, install `python -m pip install -e '.[face]'`
and provision authorized detection/recognition weights under
`FACE_MODEL_ROOT/models/<configured-profile>/` (or use the configured first-use
download). Configure the [inference route](docs/guides/configuration.md).

Enroll a stable person ID, name and clear single-face image in the console's
known-person gallery; it persists at `FACE_GALLERY_PATH`. The face-only API mode
remains supported. See [event evidence](docs/architecture/event-evidence.md#people-and-continuity)
for identity continuity, overlays and source-time association, and
[reference memory](docs/guides/configuration.md#face-and-reference-memory)
for the separate optional remote-reference path.

Use [WINDOWS_HYBRID.md](WINDOWS_HYBRID.md) for DirectML and the
[runtime guide](docs/guides/runtime.md#optional-gpu-face-recognition) for CUDA.
Face models are not bundled; their licenses must cover the intended use.

## Checks

```bash
python tools/check_repo_hygiene.py
python -m pytest
git diff --check
```

The Python suite also invokes all dashboard checks when Node is installed;
there is no need to run them a second time. For a dashboard-only change, use
`node --test tests/*.cjs`. The [test guide](tests/README.md) lists focused runs
and the coverage expected when adding or consolidating tests.
CI installs Node, FFmpeg and the development extras explicitly. Real model, paid inference, remote GPU and
customer image checks are separate; use the relevant entries in the
[tools index](tools/README.md) and record which environment was exercised.

Every non-draft pull request also runs the PR guard (`tools/pr_guard.py`). Its
Actions job summary reports deleted tests or test functions, deleted or heavily
rewritten docs, and new `except` blocks that silently ignore errors. It is
advisory, not a required check. Both same-repository and fork PRs get a summary
only: the workflow never writes comments or adds/removes labels. Existing
`needs-human-review` labels are left for maintainers to review and clear.

The `pull_request` trigger works without enabling restricted
`pull_request_target` runs. Because its workflow definition is PR-controlled,
the workflow requests only read access and is not a tamper-proof merge gate.
Review changes to the workflow itself. Analysis checks out the default branch's
scanner, not the PR's code or target branch, even for stacked PRs. It fetches the
exact base/head Git objects with a temporary read-only credential helper, then
runs the scanner in a separate step without that credential. The summary records
the base, head and scanner commit IDs. PR files are read as Git objects, never
executed. Operational failures fail the job instead of claiming a clean result;
a missing default-branch scanner or changed PR head is reported as not analyzed.

Changes to the scanner take effect after merging into the default branch. If an
error is deliberate, say why on the `except` line with
`# pr-guard: allow <reason>`. To see the report before pushing:

```bash
python tools/pr_guard.py --base origin/main
```

## What belongs in Git

Commit source, tests, schemas, deployment recipes, public configuration
templates, documentation and reviewed test fixtures. Keep secrets, local
environment files, credentials, private media, person galleries, model weights,
logs, caches, exported images and evaluation output outside Git.

- Use `.env` or a local `.env.*` file for credentials; only reviewed
  `.env*.example` templates belong in Git.
- Keep runtime state in `.goodvision/`, weights in `.models/`, private reference
  images in `memory/`, and generated runs in `output/` or `outputs/`. Use `dist/`
  for delivery staging and exported bundles.
- Put intentional public documentation images in `docs/assets/` and reviewed
  test media in `tests/fixtures/`. Include source/license information where
  relevant. Review image contents before adding them.
- Keep reviewed validation summaries and provenance in `docs/validation/`;
  raw captures, predictions and logs stay in an ignored output directory.
- Update `.dockerignore` alongside `.gitignore` when introducing a new local
  artifact directory, including the Paddle worker's separate build context.

`git config core.hooksPath .githooks` turns on the pre-commit hook: it runs
`tools/check_sim_style.py --staged`, ruff on the staged simulation files.
The MuJoCo CI job runs the same check on all of them.

Before committing, inspect `git status --short` and the staged diff. Use
`git check-ignore -v <path>` to explain an ignore rule. The hygiene command
checks the Git index against the repository's `.gitignore` files and fails if
an ignored file was tracked (including with `git add --force`). It does not
inspect file contents or Git history for secrets. Review new public templates
and fixtures even when the check passes. Personal global Git exclusions do not
affect the CI check.

## Organization and stable paths

Start with the [documentation index](docs/README.md) for the repository map.
Keep new guides under `docs/guides/`, API references under `docs/reference/`,
designs under `docs/architecture/`, and maintained validation conclusions under
`docs/validation/`. Update the existing topic instead of adding a report for
every run. Remove superseded notes and unused attachments; keep only necessary
reviewed evidence under `docs/validation/evidence/` and update affected links.

Root Compose files, Dockerfiles, environment examples and customer delivery
documents are stable entrypoints used by scripts, tests and operators. Review
their consumers before moving them. `config.yaml` and
`src/goodvision_harness/config.yaml` must remain identical: one is the checkout
default, the other is installed package data. An existing regression test
enforces this. Preserve the bundled font and its license/source files.

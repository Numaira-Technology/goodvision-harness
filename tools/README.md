# Tools

Decisions API, VideoJev and self-hosted Qwen benchmarks retain their historical
protocols in `tools/benchmark_runtime/`. Production grounding stays on main; these
benchmark results are not measurements of the restored product path. See
[scope and provenance](../docs/guides/pr48-49-person-grounding-integration.md).

Run command-line tools from the repository root in an activated development
environment. Most support `python tools/<name>.py --help`; runtime helpers are
used through their documented callers. See [CONTRIBUTING.md](../CONTRIBUTING.md)
for installation and offline checks. Generated outputs belong in `output/`,
`outputs/` or `dist/`.

## Startup and delivery

| Tool | Purpose |
| --- | --- |
| `start_delivery.py` | Start the recorded `2026.09.10-full.4` customer package. |
| `start_windows_hybrid_demo.ps1` | Start the native Windows / Docker worker demo. |
| `start_local_gpu.py` | Detect NVIDIA GPUs and start SAM on this host using the Contour runtime; `--streams N` provisions camera lanes, `--with-local-inference` also starts the local VLM and CPU processing companion. |
| `start_modular.py` | Deploy application, SAM or VLM separately; `main --inference-server ... --inference-protocol goodvision` delegates VLM image preparation to the model host. See [modular services](../docs/guides/modular-services.md). |
| `setup_bbox.py` | Install pinned YOLO dependencies and weights in an independent CPU/CUDA environment; never modifies the main service environment. |
| `deploy_modules.py` | Plan/configure/build/start/check/stop independent main, Contour, Bbox and System 1 Docker projects on one shared network; base GPU images are versioned and built once. `plan` and `--dry-run` never call Docker or write files. [Guide](../docs/guides/docker-modules.md). |
| `neural_container.py` | Add/start/check the independent V2.0 CLIP container beside the original installation, reusing its network, GPU and read-only models. [Commands](../workers/neural/README.md). |
| `package_neural_container.py` | Package the dedicated CLIP image as an offline add-on with verified V2.0 base layers, build sources and validation evidence. [Module versions](../docs/internal/docker-module-catalog.md). |
| `r2_delivery.py` | Publish delivery files to R2 with resumable multipart uploads and independent component reuse; issue temporary download plans and verify fetched releases on a Docker test VM. [Guide](../docs/guides/docker-modules.md#r2-发布与-vast-验收). |
| `package_modules.py` | Export each of the five independent source installers with the required source, a standard-library launcher and checksums; `--check` verifies inputs without generating a package. No images, models or credentials are bundled. |
| `build_gpu_runtime.py` | Build the shared CUDA/Python base and compatible PyTorch layers for Contour, Bbox and System 1; `--plan` prints commands without building. |
| `export_full_delivery.py` | Export the recorded full.4 image pair, metadata and checksums. |
| `run_full_delivery_smoke.ps1` | Run isolated image protocol checks; accepts candidate image tags. |
| `delivery_smoke.py` | Exercise a disposable main container using synthetic frames. |
| `paddle_delivery_smoke.py` | Check worker HTTP behavior with synthetic models. |
| `face_gpu_smoke.py` | Check runtime packages or run real accelerated face warmup. |
| `customer_check.py` | Installed check dispatcher; mode comes from its installed filename. |
| `runtime_gateway.py` | Runtime process supervisor and customer diagnostic filtering. |
| `update_docker.py` | Update an installed Compose harness or Contour deployment from source or loaded images, with readiness checks and image rollback. [Usage](../docs/guides/docker-updates.md). |
| `customer_update.py` | Verify a customer package, stop local analysis, and restore startup settings for the update window. |
| `customer_update_gui.py` | Windows customer update window; distributed as `Update.exe` with prepared images so customers can update by double-clicking. [Customer steps](../docs/guides/docker-updates.md#customer-updates-on-windows). |
| `package_customer_docker_update.py` | Package validated images and a standalone Windows updater in a customer ZIP. [Maintainer steps](../docs/guides/docker-updates.md#package-a-windows-customer-update). |

See [release development](../docs/guides/release.md) and the
[customer deployment guide](../DEPLOY.md). Recorded image tags and release
checks describe that delivery, not subsequent source changes.

## Evaluation

| Tool | Purpose |
| --- | --- |
| `face_provider_benchmark.py` | Compare ONNX Runtime face inference providers. |
| `face_llm_interop_eval.py` | Check real CPU face inference alongside synthetic remote blocking. |
| `low_resolution_face_eval.py` | Evaluate local media/models with a disposable face gallery. |
| `low_resolution_model_eval.py` | Replay listed samples through a real model service. |
| `replay_stress.py` | Paced active-scene replay with recorded tracks, temporal HTTP fault injection, compressed timelines and a shared request budget. [Scope and usage](../docs/guides/diagnostics-replay.md). |
| `low_resolution_tracking_eval.py` | Replay saved observations through person tracking. |
| `summarize_sam_timing.py` | Join saved client, SAM worker and cloud pool timing logs offline, keeping stage durations and missing measurements separate. |
| `low_resolution_evidence_eval.py` | Exercise synthetic event continuity and H.264 evidence offline. |
| `benchmark_display_cadence.py` | Compare local synthetic display cadence, lag and frame drops. |
| `evaluate_camera_live.cjs` | Replay authorized video through a running dashboard and real models; optionally record exact Worker motion traces for `replay_camera_motion.cjs`. [Scope and usage](EVALUATE_CAMERA_CONTOURS.md#live-recording-and-exact-motion-replay). |
| `evaluate_camera_contours.cjs` | Evaluate saved contour fixtures and optional synthetic browser scheduling without model calls. [Guide](EVALUATE_CAMERA_CONTOURS.md). |
| `render_camera_contour_case.cjs` | Render a selected saved quality row against its source-image manifest without rerunning tracking. [Usage](EVALUATE_CAMERA_CONTOURS.md#render-a-saved-quality-case). |
| `render_camera_contour_failure.cjs` | Render captured synthetic dense Worker failures; consumes a different report section from saved quality cases. [Guide](EVALUATE_CAMERA_CONTOURS.md#synthetic-scheduling-check). |
| `evaluate_pipeline_latency.cjs` | Play a complete original video through an isolated real pipeline and production Chrome renderer; record actual presented-frame contour coverage, SSE arrivals and delay. Requires Playwright, Chrome, and an authorized real-model service with a same-origin byte-range video URL; see the script header and [measurement record](../docs/validation/network-and-display.md). |
| `rich_label_benchmark.py` | Benchmark the JPEG `/v1/labels` worker on local video. |
| `vlm_speed_matrix.py` | Measure the native rich client with an explicit local `--cases` JSON file. |
| `vlm_benchmark/modes.py` | Compare events, compact grounding, and parallel with per-lane results and optional telemetry. `--monitor` shows live inputs/results; `--record` saves the browser viewport as MP4. [Guide](../docs/guides/vlm-mode-benchmark.md). |
| `detector_benchmark` | Detector-only scoring and opt-in crop/VLM/VideoJev experiments. [Guide](../docs/guides/yoloe-open-vocab.md). |
| `tracked_decisions` | `python -m tools.tracked_decisions plan` plans the frozen twelve-stream YOLO26-S + native Decisions suite offline. Explicit `--execute` is required for API runs. [Guide](../docs/guides/yolo-decisions-benchmark.md). |
| `tracked_grounding` | Frozen YOLO26-S + Qwen35B reference flow and shared detector/ID monitor. [Guide](../docs/guides/yolo-qwen-tracked-grounding.md). |
| `decisions_benchmark` | Native Decisions scene-event adapter, standalone events runner and source-only packaging. [Guide](../docs/guides/decisions-api-benchmark.md). |
| `vlm_benchmark/local_model.sh` | Package/install/start/check a pinned local Qwen3.8 27B W4A16 service on a 4090, then run the mode benchmark. [Guide](../docs/guides/vlm-local-model.md). |
| `vlm_simple_jev_benchmark.py` | Compare Simple Jev direct vision with Qwen event-only and full JSON; see below. |
| `vlm_delivery_probe.py` | Independently receive real VLM/general/event SSE, poll SAM/face progress, and pull live/annotated MJPEG; preserve arrival times and pending positive observations. |
| `mujoco/airport_mvp` | Produce labelled synthetic patrol clips: airport halls (Xiang'an T1 or seeded) built from modular assets, people with staged fall, fight and weapon events, a simulated Unitree Go1 walking the patrol, its camera rendered in MuJoCo through a camera model, and when each event is visible. One command (`produce.py`) runs layouts x seeds into a dataset manifest. [Guide](mujoco/airport_mvp/README.md). |

Model/GPU/service runs need the corresponding environment and authorized inputs.
Protocol success is not model accuracy. See the
[validation reports](../docs/README.md#validation-records) for reviewed measurements.

The retained `diag/run_multistream_diag.sh`, `diag/gpu_sampler.sh` and
`diag/parse_pipeline_log.py` document their arguments in their headers. The
[historical multi-stream diagnostic record](../diag/analysis-summary-20260924.md)
contains the original lane-scaling and latest-only comparisons; its old measurements
are not current capacity acceptance results.

## Simple Jev direct vision comparison

Run only with authorized media and API usage. The default batch sends 20 public
Simple Jev requests without authentication and 76 OpenRouter requests using
`OPENROUTER_API_KEY` from the given environment file (or environment). The four
original images go directly to each service. The public demo accepted images in
the recorded experiment even though its documentation describes text-only input;
future deployment behavior may differ.

```powershell
python tools/vlm_simple_jev_benchmark.py --env-file .env --video path/to/authorized-sample.mp4 --output artifacts/simplejev-comparison --repeats 3
```

The output directory must not already exist. Defaults use six four-frame windows,
720-pixel images and three repetitions, plus one warmup per route and one blank
control. Each request has a 45-second timeout and is not retried. Results include
failed attempts; summaries exclude controls and warmups. `--cases`, `--endpoints`
and `--side` can restrict the batch. This is an offline experiment, not a
production integration. Event-only cases do not supply person boxes.

See [recognition findings](../docs/validation/recognition-quality.md) for the
recorded configuration, latency scope, observed misses and comparison limits.

### Frozen multi-video datasets

`vlm_simple_jev_dataset_benchmark.py` reuses exactly the same model request and
decode functions for multiple videos. A dataset JSON contains `samples` with
neutral `sample_id` values, local `path`, `endpoint`, video `sha256`, four
`frame_sha256` values, `group`, and separate `expected` labels. References must be
visually reviewed and marked `annotation_status: verified_before_inference`
before the runner will accept them. Filenames, groups and reference annotations
are never inserted into model messages.

```powershell
python tools/vlm_simple_jev_dataset_benchmark.py --dataset path/to/dataset.json --env-file .env --output artifacts/dataset-preflight --prepare-only
python tools/vlm_simple_jev_dataset_benchmark.py --dataset path/to/dataset.json --env-file .env --output artifacts/dataset-run --repeats 3 --max-requests 456
```

With 30 videos, this runs 450 measured requests, five warmups and one blank
control. It interleaves fall, daily-activity and smoking groups, rotates route
order, keeps inference serial and never retries. The preflight only verifies
media/frame fingerprints and writes a manifest. Output directories must be new.
Unknown predictions and request errors remain separate from negative answers;
repetitions of a clip are not independent samples.

## Repository hygiene

`check_repo_hygiene.py` checks tracked paths against repository ignore rules;
run it without arguments locally or in CI.

`pr_guard.py` reports, on every pull request, deleted tests, deleted or heavily
rewritten docs, and newly added `except` blocks that silently ignore errors
(`--base origin/main` to run it locally). It only reports; see CONTRIBUTING.md.

Superseded deployment recipes, the old fixed-bundle auditor, and redundant VLM
probes/fixed comparison cases have been deleted. Their source is available in the
pre-cleanup main revision `a7e5ec8`; there is no second archive
copy to maintain in the working tree. Maintained topic summaries and necessary reviewed evidence remain in
`docs/validation/`; raw runs stay in ignored output directories.

`audit_customer_bundle.py` checks customer bundles or the repository (`--repository`)
for the anonymization patterns recorded in [交付与升级检查](../docs/validation/delivery-and-updates.md).


## Parallel event JSON experiment

`vlm_parallel_benchmark.py` compares one 8B model/provider with full output,
conditional compact-negative output, event-only JSON, and concurrent event/compact
requests on identical frozen windows. Thirty clips and three repetitions use 450
measured requests plus five warmups. Each pair publishes its two replies separately;
different trials do not overlap. It uses the existing frozen dataset format above.

```powershell
python tools/vlm_parallel_benchmark.py --dataset path/to/dataset.json --env-file .env --output artifacts/parallel-run --repeats 3 --max-requests 455
python tools/vlm_parallel_analyze.py artifacts/parallel-run
```

Real API usage and media transmission require authorized inputs. Output directories
must be new; there are no retries. Latency excludes initial video decode and SAM.
The experiment retains failed attempts, missing judgments and unknowns. A short
negative reply is not useful acceleration if it misses positive events.

The isolated runtime defaults to `SCENE_VLM_OUTPUT_MODE=parallel`; `full` and
`compact` require an explicit override. Runtime information publishes through existing VLM
interfaces. The grounding lane alone supplies display/person-event evidence and
is retained separately on `branch.grounding_results`. When both lanes admit a window they share `request_id` and
`window_id`. Each lane admits independently; a full grounding lane does not block
new information windows. Both lanes publish completed replies without waiting for slower earlier calls.
Superseded replies remain in history and accounting but cannot overwrite live
state. The default Qwen information HTTP timeout remains capped at five seconds;
the opt-in native Decisions suite uses its separately frozen twenty-second limit.
Each lane allows `SCENE_MAX_IN_FLIGHT` requests (up to eight total in parallel mode).
Before replay, verify `/v1/vlm/status` reports `output_mode=parallel`,
`state=running`, and both `events` and `compact` lanes. Stop a mismatched run
before playback and save the effective status with its evidence.
When display has pending positives or active person events, subsequent windows
request full grounded negative/uncertain follow-up; `no_events` cannot clear a person.

## Text observation comparison

`vlm_jev_benchmark.py` compares direct JSON with Qwen descriptions followed by
TypeSafe Jev text classification. It is an offline experiment; the intermediate
description lost fall evidence in the recorded comparison and is not a production
replacement. It reuses `jev_observation.py` and the current strict result parser.

```powershell
python tools/vlm_jev_benchmark.py --env-file .env --video path/to/authorized-sample.mp4 --output artifacts/jev-new-run --repeats 3 --smoking high --description-style brief
```

Use a new output directory. `--description-style temporal` tests per-frame prose;
`--smoking standard` changes that sensitivity. Qwen receives the authorized images,
TypeSafe receives descriptions only; both services require configured credentials.
See [recognition findings](../docs/validation/recognition-quality.md).

- [Vast FP8 本地部署与十二路测试](../docs/guides/vast-fp8-yolo.md)：固定模型和镜像、持久卷、离线预检与六轮入口；默认只打印计划。

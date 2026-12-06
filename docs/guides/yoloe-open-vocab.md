# YOLOE-26 open-vocabulary detector

YOLOE-26 is Ultralytics' open-vocabulary YOLO: you name the classes in text and
it detects them, without training. Weights: `yoloe-26{n,s,m,l,x}-seg.pt` from the
Ultralytics v8.4.0 GitHub release. Needs `ultralytics>=8.4.116`.

License: AGPL-3.0 or a paid Ultralytics Enterprise license, like the YOLOv8 and
YOLO26 weights this repository already uses. Shipping it to a customer, or
serving it over a network, carries AGPL source obligations unless the company
holds an Enterprise license.

## 1. Freeze the prompts (offline, once per class list)

The worker and the benchmark never load the text encoder. They load a small
model-bound NPZ of prompt embeddings, built once in a scratch directory:

```sh
cd /some/scratch/dir   # set_classes downloads mobileclip2_b.ts (~254 MB) here
python /path/to/repo/tools/yoloe_prompts.py --weights yoloe-26s-seg.pt \
  --classes person bag knife bottle --output prompts/bag-v1-26s.npz
```

The NPZ only loads into the same YOLOE architecture (s into s). The JSON sidecar
records the classes, weight and NPZ SHA-256 and package versions.

Class names compete per box: with both `bottle` and `wine bottle` in one list, a
box gets only one of them. Keep each list to the names you actually score.

## 2. Detector worker

`workers/detector_rich_label` has the model key `yoloe26-s`:

| Variable | Meaning |
|---|---|
| `DETECTOR_MODEL=yoloe26-s` | select YOLOE-26-S |
| `DETECTOR_PROMPTS` | path to the prompt NPZ (required) |
| `DETECTOR_PROMPTS_SHA256` | optional pin, fails closed on mismatch |
| `DETECTOR_LABELS` | comma-separated labels to emit; default `person` |
| `DETECTOR_WEIGHTS` / `DETECTOR_WEIGHTS_DIR` | as for the other YOLO models |

By default it emits only `person` boxes, so the existing person-box contract and
console behaviour do not change. Labels such as `knife` are emitted only when
listed in `DETECTOR_LABELS`. Non-person tracks get `O…` track ids. The worker
returns boxes only and ignores the segmentation masks.

Wiring object boxes into the Canvas objects node (Bbox → VideoJev crop) and adding
the model to the console list are not done yet.

Speed (Mac CPU, 640 px, one image): YOLOE-26-S about 62–66 ms, YOLOE-26-M about
130 ms, YOLO26-S (COCO) about 40 ms.

## 3. Benchmark

`tools/detector_benchmark/run.py` scores YOLO26 (COCO classes) and YOLOE-26 (text
prompts) on the object questions of the current-frame benchmark (by default
`bag_knife` and `bag_alcohol_bottle`). Protocol `detector-1fps-maxconf-v1`:

1. One frame per second, starting at each whole second (as the native CLIP run
   does). The detector runs with confidence floor 0.01.
2. Frame score: the highest confidence among the event's mapped classes, or 0.
   Question score: the maximum over all its frames.
3. Positive when `score > threshold`. Records use the CLIP record format and are
   scored by `tools/clip_benchmark/scoring.py`. The report adds per-event AUC.

```sh
python tools/detector_benchmark/run.py collect --split test \
  --samples inputs/samples.json --manifest inputs/manifest_202.json \
  --media-dir demo-media/bag --model yoloe26-s --weights yoloe-26s-seg.pt \
  --prompts prompts/bag-v1-26s.npz \
  --event-classes '{"bag_knife":["knife"],"bag_alcohol_bottle":["bottle"]}' \
  --output out/yoloe26s-test
# thresholds come from validation only:
python tools/detector_benchmark/run.py select --bundle out/yoloe26s-val \
  --samples inputs/validation-samples.json --output out/yoloe26s-thresholds.json
python tools/detector_benchmark/run.py report --bundle out/yoloe26s-test \
  --samples inputs/samples.json --thresholds out/yoloe26s-thresholds.json \
  --output out/yoloe26s-report
```

`select` refuses test bundles. Without a validation run, `report
--fixed-threshold` gives a pre-declared threshold, and the report labels it
`fixed_pre_declared_uncalibrated`. Outputs never overwrite. This is a separate
object-detector table: it does not touch the frozen event benchmark or its
qwen-vl-8b baseline.

Video decoding is streamed rather than buffered in memory. Sampling uses decoded
presentation timestamps; backends without them fall back to nominal FPS, with the
fallback count recorded in `run.json`. A supplied manifest must contain every
selected video. Frozen validation thresholds must include every selected event
and match the model, prompt, runtime, device and inference resolution.


## 4. Crop pipeline experiments (not frozen benchmark rows)

`tools/detector_benchmark/pipeline.py` (`detector-crop-vlm-v1`) compares whole
frames, detector-proposed crops, whole-plus-crop, and detector-only answers. It
uses the event runner's midpoint sampling (about 1 FPS), not the detector
benchmark's start-of-second sampling. A missing proposal is a negative for the
crop/detector arm; whole-plus-crop falls back to the whole frame. Failed VLM
answers remain unknown. Local detector-only runs need no hosted API credentials.

Hosted inference is opt-in: pass `--allow-remote-media` only after verifying
permission to upload these selected videos. VLM arms send images to OpenRouter
and its selected provider; VLM1 proposers send full-resolution JPEG frames to
Ultralytics even when the only selected arm is `detector`. VLM1 requires
`ULTRALYTICS_API_KEY`, VLM arms require `OPENROUTER_API_KEY`, both read from the
explicit `--env-file`. Do not put keys or private outputs in Git. VLM1 returns no
confidence: every returned box counts, not a calibrated confidence score.

```sh
# Local proposer, hosted VLM arms; requires authorized media and existing weights.
python tools/detector_benchmark/pipeline.py \
  --samples inputs/samples.json --manifest inputs/manifest.json \
  --media-dir demo-media --events smoking \
  --event-classes '{"smoking":["cigarette"]}' \
  --detector yoloe26-s --weights yoloe-26s-seg.pt --prompts prompts/smoking.npz \
  --env-file /private/path/inference.env --allow-remote-media \
  --output outputs/crop-vlm

# Reuse the saved proposal rectangles with a local native VideoJev scorer.
python tools/detector_benchmark/videojev_crop.py \
  --proposals outputs/crop-vlm/results.json --media-dir demo-media \
  --events smoking --endpoint http://127.0.0.1:8093 \
  --output outputs/crop-videojev
```

VideoJev replay requires an explicitly selected `--media-dir` and verifies every
selected video's saved SHA-256 before any inference. Embedded source paths are
ignored; files outside that directory (including escaping symlinks) are refused.
Non-loopback scorer endpoints require `--allow-remote-media`; a local tunnel is
still the operator's responsibility to authorize for its remote destination.

This replay is a different protocol (`detector-crop-videojev-v1`), **not an
identical-input model comparison**. It reuses the final-frame crop rectangle on
2–4 temporal frames at 2.5 FPS, without tracking the object through the window,
and uses VideoJev's native questions rather than the VLM language envelope.
The native and uncalibrated 0.95-gated variants are reported separately. An
all-failed/insufficient video stays unknown; a valid negative plus an unknown
frame is negative under this experiment's declared aggregation rule.

`requests` and `requests_by_arm` count unique logical windows, not retries.
Each `request_records` entry records all HTTP attempts, request ID/hash, input
window, and success/failure (successful records also pin model/revision).
`question_frame_evaluations` is per-event use of those requests: one whole-frame
request answers multiple events, so those counts must not be added as API calls.
Offline entrypoint tests use generated synthetic FFmpeg media and mocked
providers. They establish data flow and accounting, not live accuracy, GPU
throughput, provider availability, or production deployment authorization.

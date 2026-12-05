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

# Model optimization: serving variants

One trained model can be run several ways. This harness produces those **serving variants** —
the same weights expressed as a different runtime, numeric precision, and input resolution —
measures each for both accuracy and latency on the identical test split, publishes every
artifact to the model registry, and logs an optimization report onto a child of the model
version's tracking MLFlow run.

There are two deployment targets:

- **Server** — GPU machine that serves the streaming consumer.
- **Edge** — a **Raspberry Pi 5** (ARM CPU, no CUDA), reached over the LAN. Served by **NCNN**,
  the format the [ultralytics Raspberry Pi guide](https://docs.ultralytics.com/guides/raspberry-pi)
  measures fastest on that hardware.

The harness runs by hand against any model, and automatically in the continuous-training
pipeline on every gate winner, before it is promoted to champion.

```mermaid
flowchart LR
  model[("model version<br/>MLflow")]

  subgraph harness["mlops_cv.optimize"]
    portable["ONNX graph"]
    engines["TRT engine<br/>+ fingerprint"]
    ncnn["NCNN models<br/>fp32 · fp16"]
    measure["measure each variant<br/>val() + latency (+ memory on GPU)"]
    portable -.->|"equivalent graph,<br/>re-exported by the compiler"| engines
    portable --> measure
    engines --> measure
    ncnn --> measure
  end

  subgraph device["edge device (Pi 5), see edge.md"]
    bench["mlops_cv.edge.bench"]
  end
  edgegate["mlops_cv.optimize.edge_gate<br/>(desktop, make edge-gate)"]

  train[("training run<br/>train · val · test readings")]
  record[("optimize child run<br/>optimize/* + artifacts")]

  model --> portable
  model --> engines
  model --> ncnn
  model --> measure
  train -.->|"parent of"| record
  measure -->|"optimize/&lt;variant&gt;/* metrics<br/>optimization.md · variants.csv"| record
  portable -->|"published + version-tagged"| record
  engines -->|"published + version-tagged"| record
  ncnn -->|"published + version-tagged"| record
  record -->|"pull NCNN by version tag"| bench
  bench -->|"device latency · detections.json"| record
  record -->|"dumps"| edgegate
  edgegate -->|"optimize/&lt;variant&gt;/device/&lt;label&gt;/*"| record
```

## The variant ladder

One ladder per deployment target (`--target server|edge`), each in that target's own registered
model (`aerial-object-detector-<target>`), every rung at the model's **training imgsz**, read off
its training run (`<imgsz>` below). A target builds nothing another target serves.

| Target | Rung | What it isolates |
|---|---|---|
| both | `torch-fp32-<imgsz>` | the baseline — should reproduce the evaluation harness's recorded reading |
| server | `onnx-ort-fp32-<imgsz>` | **served**: the cost of leaving the training framework for a portable runtime |
| server | `trt-fp16-<imgsz>` | the payoff of ahead-of-time compilation + reduced precision (published, not served) |
| edge | `ncnn-fp32-<imgsz>` | the edge runtime at full precision — the accuracy anchor |
| edge | `ncnn-fp16-<imgsz>` | **served**: half precision alone |

Promotion requires only the target's served tag: `optimize.onnx_<imgsz>` for the server,
`optimize.ncnn_fp16_<imgsz>` for the edge. The device's own readings ([edge.md](edge.md)) are
never required.

## Detection head

`--head one-to-one|one-to-many` (default `one-to-many`). One-to-one exports YOLO26's end2end
NMS-free graph; one-to-many exports with `end2end=False, nms=True, conf=0.001` (iou 0.7,
`max_det` 300), so the output stays `(1, 300, 6)` and serving's post-processing is unchanged. TRT
re-exports the graph with the same head, and the torch rung is measured on it too. NCNN has no
end2end export, so the edge is always one-to-many. The record says which ran (`optimize.head`),
and the server's ONNX rung also times the other head's graph under
`optimize/onnx-ort-fp32-<imgsz>/<other head>/latency/*`: what in-graph NMS costs.

## Run it

```bash
# The server champion, whole ladder (brings the tracking stack up first):
make optimize

# A specific model, recorded on a child of its training run (what the pipeline does):
make optimize MODEL=runs:/<run_id>/weights/best.pt RUN_ID=<run_id> TARGET=edge

# Iterate on one rung:
uv run python -m mlops_cv.optimize --variants trt-fp16-1280
```

`--model` takes an MLflow model URI with a training run; with none, the champion of the target's served
model line is optimized — and if no champion has been promoted yet - exits.
The pipeline passes the gate winner's own `runs:/` weights URI instead. `--run-id`
names the model version's training run — the record lands on a **child** of it, and
re-optimizing the same version reuses that child rather than adding a sibling. Without it the
record goes to a standalone `optimize-*` run. `--variants` filters the ladder; `--split` /
`--device` mirror the evaluation harness (the dataset is always `DATA__SUBSET_DIR`, so accuracy
and latency are measured on the same subset).

The NCNN variants are re-measured on the device itself: the device dumps its detections and
`make edge-gate` scores them here, see [edge.md](edge.md).

## Every artifact is published

Everything the harness produces lands on the record run and is addressed from the registered
model version by tag, so a consumer resolves any serving artifact the same way it resolves the
champion's weights:

| Tag | Artifact |
|---|---|
| `optimize.onnx_<imgsz>` | `onnx/best_<imgsz>.onnx` — the portable graph (server) |
| `optimize.trt_fp16_<imgsz>` | `engines/trt-fp16-<imgsz>.engine` (server) |
| `optimize.trt_fp16_<imgsz>_fingerprint` | `engines/trt-fp16-<imgsz>.fingerprint.json` (server) |
| `optimize.ncnn_fp32_<imgsz>` / `…_fp16_<imgsz>` | `ncnn/<variant>_ncnn_model/` (edge) |

with `optimization.md` and `variants.csv` at the artifact root.

An engine is still valid only for the GPU architecture and compiler version that built it — that
constraint is now expressed by the **fingerprint** (content hash, size, build arguments,
compiler version, GPU name, compute capability) travelling next to the binary, instead of by
withholding the binary. Anything pulling an engine must check the fingerprint against its own
hardware first. NCNN directories and ONNX graphs are
architecture-independent and travel freely — the Pi pulls its models straight from the registry.

## Where readings live

The record goes to a **child run** of the model version's training run, named `optimize` and
linked by MLflow's parent tag (the UI nests it under the parent).

Practically, a ladder produces about a dozen readings per rung — roughly 40 keys for three rungs,
plus 10 more per device label ([edge.md](edge.md)), and they accumulate forever: a rung retired
today leaves its keys behind. On the training run those would bury the two dozen readings that
describe the model itself (`train/*`, `val/*`, `test/*`, per-epoch `metrics/*`).

Within the record run every reading is namespaced: `optimize/<variant>/mAP50-95`,
`optimize/<variant>/latency/p50_ms`, `optimize/<variant>/speed/inference_ms`. A device's
readings, accuracy, latency and tracking alike, sit under `optimize/<variant>/device/<label>/`.

## How it is measured

- **Latency** is end-to-end single-image inference — pre-process, inference, post-process —
  because that is what a request or a streamed frame actually costs. A generous warm-up precedes
  a fixed timed run (compiled runtimes pay setup on their first calls), reported as P50/P95/P99.
- **`Infer ms`** is the library's own inference-only stage, recorded next to the end-to-end
  number so the gap between them is visible.
- **Edge-rung latency on the desktop is relative only.** It ranks the NCNN rungs against each
  other on the producing host's CPU; it says nothing about the deployment device. The device's
  numbers come from the [on-device harness](edge.md).
- **Memory** is read per-process through NVIDIA's management library, GPU rungs only (CPU rungs
  never touch the GPU and get no reading). The table reports what each variant **added**, not the
  process total.
- **Validation** runs at batch 1 for every variant, matching the single-image exports and
  keeping the rows comparable.

## In the continuous-training pipeline

The pipeline runs optimization **only on a gate pass, before promotion**, because promotion
refuses a version that is not servable. The task is addressed exactly like evaluation:
by the training run's own weights URI, one identifier keying the whole
container chain.

## Production step-ups

- **Strongly-typed quantization.** TensorRT 11 removed the builder-level precision flags and the
  calibration interface, so precision must be baked into the graph beforehand — the export
  library routes both fp16 and int8 through NVIDIA ModelOpt to do it. Architecturally that is
  the better design. It is not used here because that toolkit pins the portable runtime back
  several releases, pulls a CUDA-12-flavoured dependency into a CUDA-13 environment, and is
  fetched by an install-at-runtime mechanism inside an image.
- **Tuning the portable runtime's memory.** The measured row uses stock session options, since
  that is what a service gets by default. Its memory-pattern planner and arena growth strategy
  are the two levers that matter, and neither is exposed through the export library's session
  construction.
- **Batched inference.** Ruled "later". Everything here is fixed-shape, single-image, and at
  this load there is nothing to batch: the inference consumer reads one paced stream, requests
  carry one image each, and CPU JPEG decode costs more than the GPU pass. A batch axis is costly
  too: the export becomes dynamic in height and width as well, and the runtimes rebuild or retune
  per batch size. Revisit on sustained consumer lag at the paced rate (several live feeds), or
  when a stage split shows `session.run` dominating. Threaded decode comes before batching, since
  it changes no graph.
- **A dedicated inference server.** Compiled engines are what such a server consumes; it would
  pull them from the registry and validate the fingerprint on startup.
- **Quantization (int8), by any route.** NCNN has its own offline table tooling
  (`ncnn2table`/`ncnn2int8`) outside the export library's path; TensorRT has the ModelOpt route.
  There is no int8 rung today and no calibration machinery. Worth revisiting only if fp16 misses the latency
  budget. Needs a **calibration set** to fit activation scales.
  Never draw from the split the model's accuracy is reported on (the scales would be fitted to
  the images being scored).

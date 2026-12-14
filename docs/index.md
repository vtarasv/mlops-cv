# Documentation

Per-component docs for the **mlops-cv** project. Each component adds or extends a
page here as it lands.

## Available now

- [Configuration & environment switch](config.md) — layered `.env` settings,
  `local`/`dev`/`stage`/`prod`, precedence rules.
- [GPU setup](gpu-setup.md) — CUDA torch install, NVIDIA Container Toolkit.
- [macOS dev box](macos.md) — what runs on Apple Silicon + Docker Desktop.
- [VisDrone-VID dataset](data.md) — download, frame/label conversion, 3-class merge, validation.
- [MLflow tracking & registry](mlflow.md) — Postgres + RustFS + MLflow Compose stack.
- [Training](training.md) — YOLO26 transfer learning per deployment target, MLflow logging.
- [Tuning: YOLO26 on VisDrone-VID](tuning/yolo26-visdrone-vid.md) — each experiment's purpose,
  command and results, and the recipe they chose.
- [Auto-labeler](autolabel.md) — Grounding DINO B + TrackTrack labeling of VisDrone-VID footage,
  VisDrone-VID annotation files, FiftyOne review.
- [Tuning: auto-labeling VisDrone-VID](tuning/autolabel-visdrone-vid.md) — each experiment's
  purpose, command and results, and the labeling config they chose.
- [Evaluation](evaluation.md) — metrics (P/R/mAP), promotion gate, demo videos, error analysis,
  latency stub.
- [Orchestration](orchestration.md) — Airflow continuous-training DAG (LocalExecutor,
  DockerOperator GPU tasks, asset-event trigger).
- [Batch data pipelines](batch-pipeline.md) — Apache Beam ingestion (raw → subset + demo store)
  and dataset profiling / drift baseline.
- [Streaming inference](streaming.md) — Redpanda/Kafka: demo-store producer, GPU champion
  consumer, anomaly alerts; delivery semantics + scaling paths.
- [Model optimization](optimization.md) — serving variants for two targets (GPU server: portable
  runtime + compiled FP16 engine; Raspberry Pi 5 edge: NCNN), every artifact published, the
  accuracy-vs-latency record.
- [Edge device](edge.md) — Raspberry Pi 5: on-device mAP50-95 and latency, checked against the
  desktop's mAP50-95, per-device report, torch-free NCNN runtime, Pi setup, live camera view.
- [Tuning: edge tracking on the Pi 5](tuning/edge-tracking.md) — the measurement harness (PyTorch
  baseline venv on `/data`, NCNN true FP32, CPU hog, QR-clock glass-to-glass) and the replay
  comparison: PyTorch → NCNN per cell, 3.4–4.0× at Δ HOTA ≥ −0.27.
- [Containers & Compose stacks](containers.md) — image inventory, the group-opt-in build
  pattern, stack topology, GPU policy.
- [Serving](serving.md) — the HTTP detection service: champion's published ONNX graph on
  onnxruntime CUDA, pre/post contract, API, observability.
- [Drift monitoring](monitoring.md) — input drift against the champion's own training baseline:
  the statistic, derived thresholds, windows and episodes, episode evidence.

## Projects

- **Edge tracking on the Raspberry Pi 5**: [architecture](projects/edge-tracking/ARCHITECTURE.md)
  (requirements and measured values, C4, latency budget, failures, cost);
  ADRs [001 serving configuration](projects/edge-tracking/adr/0001-edge-serving-configuration.md),
  [002 boxes drawn into frames](projects/edge-tracking/adr/0002-boxes-drawn-into-frames.md),
  [003 two processes split by core](projects/edge-tracking/adr/0003-two-processes-split-by-core.md);
  [tuning page](tuning/edge-tracking.md) (every measurement); [edge device](edge.md) (the
  application).

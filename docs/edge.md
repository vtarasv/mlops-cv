# Edge device: Raspberry Pi 5

What the Pi is for, none of it with torch or ultralytics:

| To | Run |
|---|---|
| measure a model on the Pi and gate it | `edge.bench` on the Pi, then `make edge-gate` on the desktop |
| measure tracking on the whole test split | `edge.bench --tracking` on the Pi |
| make the replay files | `edge.replay` on the Pi |
| watch the model on the camera | `edge.live_view` on the Pi, then open `http://<pi-host>:8090/` |
| stream the camera into the desktop's streaming pipeline | `rpicam-vid` on the Pi, the producer on the desktop: [streaming.md](streaming.md#example-streaming-from-an-edge-devices-camera-raspberry-pi-5) |

The two edge tools act on `aerial-object-detector-edge`, the edge target's registered model, and pull its NCNN
variants (published by [optimization](optimization.md)) from the desktop's MLflow.

`<pi>` below is the Pi's ssh target: `root@raspberrypi5.local` on the edge image (this repo's
Yocto build), your user and host on the stock Raspberry Pi OS.

## Set up the Pi

Once per card. Pick the OS:

- **Edge image** (this repo's Yocto build): the runtime, the tracking stack (`trackers`, MediaMTX,
  `ffmpeg`) and the camera stack are in the image. Build and flash it:
  [yocto/README.md](../yocto/README.md). The edge image is Python 3.14 with the runtime packages
  above plus `rpicam-vid`; no pip, torch or git. Its rootfs holds about 591 MiB (350 packages) in
  a 1 GiB partition. The first boot formats the rest of the card as `/data`, where the code,
  `.env`, models and frames live.

- **Raspberry Pi OS:** install the camera apps and a venv of the lock's `edge` group. On the desktop:

  ```bash
  uv export --no-default-groups --group edge --no-hashes --no-emit-project > requirements-edge.txt
  scp requirements-edge.txt <pi>:
  ```

  On the Pi:

  ```bash
  sudo apt install -y rpicam-apps      # ships on full Pi OS; rpicam-apps-lite on Lite
  python3 -m venv ~/.venvs/mlops-cv && source ~/.venvs/mlops-cv/bin/activate
  pip install --no-cache-dir -r ~/requirements-edge.txt
  ```

  The file pins the lock's OpenCV, which byte-exact preprocessing needs (`pip install ncnn` alone
  pulls any `opencv-python`). The venv is about 340 MB. Re-run both steps after a relock.

Then copy the code, the test-split frames and, for tracking and replay, the raw test sequences
(2.2 GB (M), 6,635 frames) from the desktop into `<dir>`: `/data/mlops-cv` on the edge image,
`~/mlops-cv` on Raspberry Pi OS. Copy the code again after every change; a reflash wipes all of it.

```bash
rsync -a --delete src <pi>:<dir>/
cd <subset-dir> && rsync -a --relative images/test <pi>:<dir>/subset/   # the desktop's DATA__SUBSET_DIR
cd <raw-dir> && rsync -a --relative VisDrone2019-VID-test-dev/sequences <pi>:<dir>/raw/   # DATA__RAW_DIR
```

On the edge image, `mlops-cv-edge.service` starts the tracking view from `/data/mlops-cv` once
the code is there; stop it before a measurement
([yocto/README.md](../yocto/README.md#data-and-the-edge-service)).

## Every session

On the desktop, `make mlflow-up`. On the Pi:

```bash
source ~/.venvs/mlops-cv/bin/activate                          # Raspberry Pi OS only
cd <dir> && export PYTHONPATH=$PWD/src
export MLFLOW__TRACKING_URI=http://${SSH_CONNECTION%% *}:5000  # the desktop, over ssh
export DATA__SUBSET_DIR=$PWD/subset
export DATA__RAW_DIR=$PWD/raw
```

## Benchmark and gate a model

On the Pi:

```bash
python3 -m mlops_cv.edge.bench                                   # edge champion, every NCNN variant
python3 -m mlops_cv.edge.bench --model-version 2 --variants ncnn-fp16-1280
```

Then on the desktop:

```bash
make edge-gate                                   # champion
make edge-gate MODEL_VERSION=2
```

The bench times each variant and dumps its test-split detections onto the version's optimize
record run. The gate scores those dumps with ultralytics' validator and compares them with the
desktop's NCNN mAP50-95. It passes, and sets `optimize.measured.pi5` on the run, when every |Δ| is
within 0.5 pt (`OPTIMIZE__DEVICE_TOLERANCE_PT`); otherwise it exits 1. The run gets an
`edge/pi5.md` report.

**Tracking mode** (`--tracking`, on the edge image; `--threads`, default 4, sets ncnn's threads
before the model loads, for the whole bench) adds a pass over every frame of the 17 test sequences
after the detection dump. Frames are decoded in chunks of at most 1.2 GB ahead of the timed
frames (the largest sequence decodes to 3.3 GB (M), too much for the Pi's 8 GB beside the rest);
decode is timed but left out of the frame-to-tracks rate. Frame timestamps are frame index ÷ 30 fps
(VisDrone-VID publishes no rate, (A)). The tracker is `edge/tracker.py`: one ByteTrack per merged
class, fresh per sequence, no camera-motion compensation, set by `EDGE__TRACKER__*`. Activation
0.6, high 0.6 and IoU 0.1 with a 0.25 floor were chosen on val at 30 Hz (M); 2 updates to confirm
and the 1 s lost budget are the library's defaults (D). The run gets
`edge/<label>/<variant>/tracks.json`, a `timings.json` (per-frame ms per stage, SoC temperature
and ARM clock at 1 Hz during the pass), stage p50/p95/p99 under `.../latency/<stage>/*` and the
frame-to-tracks rate under `.../tracking/*`. The bench does no warm-up and checks no thermal
plateau: a measurement session runs those around it. Stop `mlops-cv-edge` first; nothing else
heavy may run.

**Tracking readings.** When the record run holds tracks dumps (every variant directory with a
`tracks.json`, a PyTorch baseline's too) or per-shown-frame records, the gate also scores them
against the full-rate ground truth of the test sequences (`DATA__RAW_DIR`) with the tracking
scorer ([evaluation.md](evaluation.md#tracking-scores)): HOTA, DetA, AssA, IDF1 and ID switches,
combined and per class, and time-to-track p50/p95 with the share of objects a track ever matched
(the percentiles cover only those). A dump lands under `optimize/<variant>/device/<label>/tracking/*`,
beside the bench's frame-to-tracks rate; its time-to-track adds the pass's p95 latency (every
stage but decode, from `timings.json`). A shown record from a live replay is scored as the
operator saw it: the tracks drawn on each shown frame against ground truth resized into the replay
frame (`EDGE__FRAME_SIZE`), under `optimize/device/<label>/shown/<name>/*`, with no latency added
(stale boxes are already in what was drawn). A camera record has no ground truth and is skipped.
The run gets `edge/<label>-tracking.md`. These readings are recorded, never gated: the verdict and
`optimize.measured.<label>` depend on detections alone. Served line (n640 v3, `ncnn-fp16-640`, 4
threads) (M): HOTA 0.358, IDF1 0.420, AssA 0.492, DetA 0.266, 1,434 ID switches, 14.13 frames/s,
time-to-track p50 0.27 s and p95 5.74 s over the 57.6 % of objects ever tracked.

**Another device:** run the bench with `--device-label <label>` and the gate with
`DEVICE_LABEL=<label>`. The bench decides the label (default `pi5`) and the gate can't relabel, so a
bench run without it overwrites the Pi 5's readings.

**Running again** replaces the readings: the bench clears the pass tag and overwrites the dumps,
and the gate rescores every published variant. After a reflash or a package change, re-bench every
variant (no `--variants`), with `--tracking` too if the run has tracks, before gating.
The bench tags its ncnn thread count as `optimize.threads.<label>`.

## Replay files

A test sequence replayed through the live application enters as the camera's frames do: one raw
I420 file per sequence, 1280×720 (`EDGE__FRAME_SIZE`), frames back to back, in
`EDGE__REPLAY_DIR` (`/data/replay`). Make them on the Pi from the raw sequences (9.2 GB for the
split, 4.5 min on the Pi 5 (M)):

```bash
python3 -m mlops_cv.edge.replay
```

Each `<sequence>.yuv` has a `<sequence>.json` beside it (`edge.replay.ReplayFile`): fps (30, (A)),
the frame file names in order, and the source size. Frames are resized, not letterboxed (every
test sequence is 16:9 (M)), so ground truth maps into the replay frame by
`x · width / source_width`, `y · height / source_height`.

## Live view

```bash
python3 -m mlops_cv.edge.live_view                              # web: http://<pi-host>:8090/
python3 -m mlops_cv.edge.live_view --pull-only                  # pull the champion's ncnn-fp16-<imgsz>, print its dir
python3 -m mlops_cv.edge.live_view --model <dir>_ncnn_model     # a pulled model, no MLflow
DISPLAY=:0 python3 -m mlops_cv.edge.live_view --show screen     # Raspberry Pi OS desktop; q quits
```

It runs the camera through one variant, always on the newest frame, and shows frames/s, inference
ms, frame age and counts per class. Other flags: `--model-version`, `--variant`,
`--size 1280x720` (widths are multiples of 64), `--conf 0.3`, `--port 8090`. Stop it with Ctrl-C;
a background run takes `kill`, and then its `rpicam-vid` child needs one too.

## Troubleshooting

- **The Pi talks to `localhost:5000`:** use `MLFLOW__TRACKING_URI` (double underscore); a plain
  `MLFLOW_TRACKING_URI` is overwritten by the default.
- **403 "Invalid Host header":** the desktop's `MLFLOW_SERVER_ALLOWED_HOSTS` must allow LAN hosts
  (the default does).
- **The gate fails on the edge image:** its numpy and OpenCV come from Yocto, not the lock. The
  golden tests `tests/unit/test_serving_prepost.py` and `tests/unit/test_edge_runtime.py`, run on
  the Pi, show where the numerics drift.
- **After a reflash:** `ssh-keygen -R raspberrypi5.local` (new host keys), then copy the code and
  the frames again.

## How it works

```mermaid
flowchart LR
  registry[("model version<br/>optimize.ncnn_* tags")]
  record[("optimize record run")]

  subgraph device["device (no torch)"]
    bench["edge.bench<br/>latency + detections dump"]
    live["edge.live_view<br/>camera → boxes"]
  end

  gate["desktop: make edge-gate<br/>score dumps · Δ vs desktop · track scores"]

  registry --> bench
  registry --> live
  bench -->|"latency · detections.json · tracks.json · version tags"| record
  record --> gate
  gate -->|"device mAP · Δ · edge/&lt;label&gt;.md · tracking readings<br/>pass: optimize.measured.&lt;label&gt;"| record
```

`edge/runtime.py` runs an NCNN variant with `ncnn`, numpy, OpenCV and PyYAML: `serving.prepost`
for pre- and post-processing, plus a numpy port of ultralytics' NMS (NCNN export drops YOLO26's
NMS-free head). It matches `YOLO(dir).predict` exactly, pinned by a golden fixture. The tools also
need pydantic-settings for the `Settings` config, and the MLflow pull needs mlflow-skinny.

The bench logs latency under `optimize/<variant>/device/<label>/latency/*`, detections (at val's
settings, standing in for `model.val`) as `edge/<label>/<variant>/detections.json`, and the
device's ncnn/numpy/OpenCV versions as `optimize.<label>.*` tags. The gate adds
`optimize/<variant>/device/<label>/{precision,recall,mAP50,mAP50-95,delta_mAP50-95_pt}`. Δ is
against the desktop's NCNN reading, not the training run's `test/*`.

Tracking adds to the same record run, all built in `tracking/edge_record.py` and
`tracking/metric_keys.py`: a tracks dump `edge/<label>/<variant>/tracks.json` (rows
`[x1, y1, x2, y2, conf, cls, track_id]` per frame file name) with its `timings.json`, the
per-shown-frame record `edge/<label>/shown/<name>.jsonl` (one `ShownFrame` per frame the operator
saw: its arrival stamp, the frame whose tracks it drew and that frame's stamp, the tracks, the
degradation level), tracking scores and the frame-to-tracks rate under
`optimize/<variant>/device/<label>/tracking/*`, a shown record's as-seen scores under
`optimize/device/<label>/shown/<name>/*`, per-stage timings under `.../latency/<stage>/*`, and the
gate's `edge/<label>-tracking.md`.

The device is never on the promotion path: the CT pipeline publishes the edge ladder and promotes
on the served tag alone. The bench and the gate run out of band, adding readings to the same
record run.

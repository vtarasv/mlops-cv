# Edge device: Raspberry Pi 5

What the Pi is for, none of it with torch or ultralytics:

| To | Run |
|---|---|
| measure a model on the Pi and gate it | `edge.bench` on the Pi, then `make edge-gate` on the desktop |
| measure tracking on the whole test split | `edge.bench --tracking` on the Pi |
| make the replay files | `edge.replay` on the Pi |
| track the camera or a replay file live and watch it | `edge.track_view` on the Pi, then open `http://<pi-host>:8090/` |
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
  a 1 GiB partition. The first boot formats the rest of the card as `/data` (27.4 GiB on a 32 GB
  card, M), where the code, `.env`, models and frames live.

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

On the edge image, `mlops-cv-edge.service` starts `edge.track_view` from `/data/mlops-cv` once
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

**Tracking readings.** The gate also scores every tracks dump on the run (a PyTorch baseline's
too) and every shown record, against the test sequences' full-rate ground truth (`DATA__RAW_DIR`).
They are recorded, never gated: the verdict and `optimize.measured.<label>` come from detections
alone, and a tracking error is only logged.

- A dump: HOTA, DetA, AssA, IDF1, ID switches (combined and per class), and time-to-track p50/p95
  plus the pass's p95 latency, under `optimize/<variant>/device/<label>/tracking/*`. A dump must
  cover every frame.
- A shown record: what the operator saw. Each frame of a shown sequence is scored with the tracks
  on screen (the last shown frame's) against ground truth resized into the replay frame. Also the
  detector rate, the arrival gap p95 (the record's part of detection age) and the seconds per
  degradation level, under `optimize/device/<label>/shown/<name>/*`. A camera record gets only the
  latter.
- The report: `edge/<label>-tracking.md`.

Served line (n640 v3, `ncnn-fp16-640`, 4 threads, at the thermal plateau) (M): HOTA 0.358, IDF1
0.420, 1,434 ID switches, 14.79 frames/s, time-to-track p50 0.27 s and p95 5.74 s over the 57.6 %
of objects ever tracked.

The PyTorch baseline (`torch-fp32-<imgsz>`) and NCNN in true FP32 are measured with the
harness in [tuning/edge-tracking.md](tuning/edge-tracking.md), onto the same record.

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

## Live tracking

`edge.track_view` tracks the served line (`EDGE__SERVED_LINE`) on the camera or one replay file,
always on the newest frame, draws the tracks into the video and serves the operator page.
`mlops-cv-edge.service` runs it on the camera. Two processes, split by core
([ADR-003](projects/edge-tracking/adr/0003-two-processes-split-by-core.md)):

| Core | Process | Runs |
|---|---|---|
| 0 (`EDGE__VIDEO_CORES`) | video, OpenCV 1 thread | `rpicam-vid` (`--mode 1920:1080:10 --flush`, 1280×720 I420 at 30 fps), the frame source, the newest-frame slot write, the overlay, `ffmpeg`, the operator page |
| 1–3 (`EDGE__TRACKING_CORES`) | tracking, spawned and respawned (1 s) by the video process | ncnn (3 threads, set before load; both lines' models) and OpenCV (3) on the newest frame, then the tracker |

MediaMTX is its own unit, also on core 0.

```mermaid
flowchart LR
  src["camera (rpicam-vid)<br/>or replay file"] -->|I420 30 fps| video
  subgraph core0["core 0: video process"]
    video["frame source"] --> draw["overlay: newest tracks'<br/>boxes + ids"] --> ffmpeg["ffmpeg libx264"]
    video --> rec[("shown record<br/>EDGE__SHOWN_RECORD")]
    page["operator page :8090<br/>SSE status"]
  end
  video -->|newest-frame slot| tracking["cores 1–3: tracking process<br/>ncnn → ByteTrack"]
  tracking -->|tracks, pipe| draw
  video -.->|line to run| tracking
  ffmpeg -->|MPEG-TS, Unix socket| mediamtx["MediaMTX<br/>WHEP :8889/view/whep"]
  mediamtx -->|WebRTC| browser["operator's browser"]
  page -->|page + status| browser
```

Each frame gets the newest tracks' boxes, classes and ids drawn in, with no forward prediction
([ADR-002](projects/edge-tracking/adr/0002-boxes-drawn-into-frames.md)): converted I420 → BGR →
I420 on core 0 only when there are boxes to draw. `ffmpeg` encodes it (libx264 `ultrafast`,
`zerolatency`, constrained baseline, 1 thread, an IDR frame every second, 2 Mbit/s) into
MediaMTX's socket (`EDGE__VIDEO_SOCKET`, `/run/mediamtx/view.sock`). The write blocks while the
encoder is behind. Frames are dropped while the socket is missing (MediaMTX removes it for ~5 s of
every 15 s while nothing writes, M), and a dead `ffmpeg` is restarted at most once a second.

Camera frames are stamped on arrival (monotonic clock), replay frames index ÷ fps, paced at the
file's fps. The tracker's 1 s lost budget follows these stamps. Every 10 s the video process logs
read rate, dropped frames, longest gap and tracks rate to the journal.

```bash
python3 -m mlops_cv.edge.track_view --pull-only                 # once: both lines' champions into EDGE__MODELS_DIR
python3 -m mlops_cv.edge.track_view                             # the camera
python3 -m mlops_cv.edge.track_view --replay uav0000009_03358_v # a replay file; exits at its end
```

On the Pi 5 with the camera, before the video output existed (M, 4 min, n640): 30.0 frames/s
read, 0 dropped, 13.6 tracks/s (preprocess about 4.3 ms, inference 68, NMS 0.7, tracker 0.3),
core 0 at 16 %, cores 1–3 at 91–94 %. A killed tracking process is tracking again 2.4 s later (1 s wait, then spawn and model
load); the read rate doesn't move. With the encoder and one viewer (M, 5 min, dark room): 30.0
frames/s decoded in the browser, 12.0–12.4 tracks/s (inference about 76 ms), core 0 at 64 % mean
and 71 % max (`ffmpeg` 42 %, `rpicam-vid` 10 %, video process 8 %, MediaMTX 3 %), the tracking
process at 274 % of cores 1–3. A replay sequence (no `rpicam-vid`) with up to ~30 boxes drawn: core 0 at 65 % mean
(73 % max), 9.8–11.3 tracks/s, tracker 2.7–3.7 ms. After a reboot the video is up in 8.3 s.

Each line's model lives at `/data/models/<model>-<imgsz>/ncnn-fp16-<imgsz>_ncnn_model`; the
degradation ladder needs both lines' (`--pull-only`). Stop
`mlops-cv-edge` before a manual run: the camera, the page's port and MediaMTX's socket take one
user each.

## Degradation ladder

The live application steps down a level when compute or the camera fails and back up by itself
([ADR-002](projects/edge-tracking/adr/0002-boxes-drawn-into-frames.md), failure table in
[the architecture document](projects/edge-tracking/ARCHITECTURE.md)). The level is on the
status line, in the shown record and in a journal line at each change. The highest level that
holds is shown:

| Level | Down when | What runs | Back when |
|---|---|---|---|
| L1 reduced detector | the served line below 5 Hz for 3 s | the fallback line's champion, same tracker (ids kept) | the fallback's rate ÷ 4.3 predicts ≥ 7 Hz on the served line for 10 s |
| L2 tracking down | the tracking process exits | video without boxes; respawn after 1 s (fresh tracker) | its first tracks |
| L3 camera lost | `rpicam-vid` exits, or sends no frame within 0.5 s of the video process waiting for one | a generated "CAMERA LOST" frame at 30 fps into the encoder; `rpicam-vid` restarted at once, then every 2 s | the first real frame |

A rate is 1000 ÷ one track set's frame-to-tracks ms (preprocess to tracker, not the wait for a
frame), so it follows load on cores 1–3, not the source's fps. The 5–7 Hz gap is the hysteresis.
Every threshold is in `EDGE__DEGRADATION__*`; the hold times, 0.5 s and the 2 s restart period
are (A). The restart period must exceed `rpicam-vid`'s time to its first frame (0.34–0.36 s, M),
or a restarting camera is killed before it sends one.

**Two thresholds are known not to hold and await remeasurement** (M,
[reproduced failure](tuning/edge-tracking.md#reproduced-failure-a-cpu-hog-degradation-off-and-on)):

- 5 Hz was set to keep detection age p95 near 400 ms. At a steady rate that needs about 9 Hz,
  and under a CPU hog the slow tail of set times decides it, whatever the mean rate.
- 4.3 is n640's per-frame detect time (conversion, preprocess, forward, NMS) over n320's on the
  Pi 5 beside the encoder: 11.1 Hz against 47.5 Hz. It scales the whole frame-to-tracks time, as
  it was measured. Under three busy loops on cores 1–3 the ratio was 6.3–6.9× by median and
  2.2–2.4× by mean.

Temperature is in each level-change line and the 10 s journal line, and on the status line; it
is never a trigger. The line the tracking process runs is a shared index it reads before each
frame; a set in flight at a switch is rated as its own line's. L3 covers a camera lost after the
first frame: no first frame is still a startup error.

On the Pi 5 with the camera (M): a killed tracking process is back (L2 → L0) in 2.55 s, both
models loading; a killed `rpicam-vid` in 0.43–0.45 s; a stalled one is L3 after 0.49 s and back
0.86–0.89 s after the stall. A CPU hog on cores 1–3 (busy loops, `tuning.edge_tracking.hog`)
drops to L1 in 3.2–6.4 s, and it is back at L0 10.1–15.4 s after the hog stops. Under three
busy loops n320's mean set time was only 1.85× shorter than n640's (5.0 against 3.0 sets/s); with
four or six, n320 sank to 1.6–3.0 sets/s, about n640's 1.0–3.2.

`EDGE__DEGRADATION__ON=false` turns L1 and L3 off, to compare the run without them: only the
served line loads. A camera that exits ends the run (exit 1, systemd restarts); one that stalls
without exiting freezes the stream until it sends again.

## Operator page

`http://<pi-host>:8090/` (`EDGE__PAGE_PORT`): the video, played from MediaMTX over WHEP with its
`reader.js`, each box labelled with class and track id in black on a strip of its class's colour
(legible through the 2 Mbit/s encode), and a status line the video process sends once a second
over server-sent events:
degradation level, model line, frames/s into the encoder, detector rate, inference ms, frame age (how old the
frame behind the drawn boxes is), SoC temperature and objects per class. The browser adds the link
state: "link degraded" below 15 decoded frames/s for 2 s, "connection lost" after 2 s without a
status. Both the video and the status reconnect by themselves.

**Shown record.** Set `EDGE__SHOWN_RECORD` on the run's command line, never in `.env` (the
service would then write it on every start):

```bash
EDGE__SHOWN_RECORD=/data/shown/<name>.jsonl python3 -m mlops_cv.edge.track_view --replay uav0000009_03358_v
```

The video process writes one `ShownFrame` line per frame it hands to the encoder: the frame, its
arrival, the processed frame whose tracks it drew and that frame's arrival (one monotonic clock),
the tracks, the model line and the degradation level. It refuses to start if the file exists. A line is about 1.1 KB (M: 1.1 MB for a
1,000-frame replay). On
replay, frames are named by their file names, so the gate scores what the operator saw once the
file is on the served version's record run (the run `edge.bench` logs to). H12's live-run script
logs it; by hand, on the desktop:

```bash
uv run mlflow artifacts log-artifact --run-id <record-run> --local-file <name>.jsonl --artifact-path edge/pi5/shown
```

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
    live["edge.track_view<br/>camera or replay → tracks → video + operator page"]
  end

  gate["desktop: make edge-gate<br/>score dumps · Δ vs desktop · track scores"]
  browser["operator's browser"]

  registry --> bench
  registry -->|"--pull-only:<br/>both lines' champions"| live
  live -->|"WebRTC video ·<br/>SSE status"| browser
  live -.->|"shown record,<br/>once logged"| record
  bench -->|"latency · detections.json ·<br/>tracks.json · version tags"| record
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

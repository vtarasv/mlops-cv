# Tuning: edge tracking on the Raspberry Pi 5

These measurements compare the [edge device](../edge.md)'s tracking stage against its baselines and
check it live. The harness is `mlops_cv.tuning.edge_tracking`: production never imports it, and none
of it is in the edge image. Each tool is below. Results come with the runs that use them.

| Tool | What it is for | Runs on |
|---|---|---|
| `bench --detector torch` | the PyTorch baseline: the version's `best.pt` through `edge.bench`'s tracking pass, as `torch-fp32-<imgsz>` | the Pi, in the `/data` venv |
| `bench --detector ncnn-truefp32` | NCNN with all three FP16 options off, as `ncnn-truefp32-<imgsz>`: the runtime step without the precision step | the Pi, the image's Python |
| `bench --detector ncnn-served` | the served NCNN variant again, `--out` only: the noise check's reruns | the Pi, the image's Python |
| `session` | a measurement session: 1 Hz thermal log, warm-up, plateau-checked passes, reruns | the Pi, either Python |
| `compare` | paired-bootstrap Δ HOTA / Δ IDF1 between two tracks dumps | the desktop |
| `hog` | busy-loops on cores 1–3 (core 0 runs MediaMTX and the video) | the Pi |
| `qr_clock` | glass-to-glass latency: a time QR beside the WHEP video, screenshotted, both QRs decoded | the desktop |

## Tracking passes with a harness detector

`bench` is `edge.bench --tracking` with another detector: the same stages, chunked decode, 1 Hz SoC
temperature and ARM clock, and the same record (`edge/<label>/<variant>/{tracks,timings}.json` and the
stage and rate metrics on the version's record run), plus `packages.json`: the versions of torch,
ultralytics, ncnn, numpy, OpenCV, scipy, supervision and trackers in the Python it ran in (the torch
venv and the image differ). On the record run it clears `optimize.measured.<label>`, as `edge.bench`
does: new readings are ungated. Before the pass it runs 5 untimed forwards. It does no warm-up and
checks no thermal plateau: `session` does.

- `torch`: `best.pt` is loaded as ultralytics' predictor loads it (`end2end = False` before `fuse()`),
  so its raw output is the NCNN graph's `out0` and goes through `edge.runtime`'s decode. torch and
  OpenCV run 4 threads (`--threads`, `edge.bench`'s default).
- `ncnn-truefp32`: the published `ncnn-fp32-<imgsz>` graph with `use_fp16_storage`,
  `use_fp16_packed` and `use_fp16_arithmetic` off. With ncnn's defaults, which `edge/runtime.py` keeps,
  that graph computes in FP16 on the Pi 5.
- `ncnn-served`: `NcnnDetector` on the served `ncnn-fp16-<imgsz>`, as `edge.bench` runs it. Only with
  `--out`: on the record run it would overwrite `edge.bench`'s readings.

`--out DIR` writes the same files under `DIR` (rates in `metrics.json`) instead of the record run.
`--sequences N` tracks only the first N test sequences and needs `--out`: the gate scores only
dumps of the whole split.

### The PyTorch venv on the edge image

The edge image has no pip, venv or torch, and its Python 3.14 lacks modules torch's import chain
loads. The baseline gets a standalone `uv`, a uv-managed CPython 3.12 and a venv under `/data/torch`.
The packages are the lock's versions, with CPU torch wheels and headless OpenCV (`opencv-python`'s Qt
needs `libGL`, absent from the image). PyPI's aarch64 torch is the CUDA build, so the lock can't be
exported as is: it serves as constraints instead.

On the desktop:

```bash
D=runs/edge-torch && mkdir -p $D   # from the repo root
uv export --frozen --no-hashes --no-emit-project --all-groups | grep -E '^[a-zA-Z0-9]' \
  | sed -E 's/\+cu[0-9]+//' > $D/lock.txt
printf '%s\n' torch torchvision ultralytics lap trackers supervision mlflow-skinny pydantic-settings \
  | uv pip compile - -c $D/lock.txt --python-version 3.12 --python-platform aarch64-manylinux_2_28 \
      --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple \
      --index-strategy unsafe-best-match --no-header --no-annotate \
  | sed 's/^opencv-python==/opencv-python-headless==/' > $D/requirements.txt
curl -sSL --output-dir $D -O https://github.com/astral-sh/uv/releases/download/0.13.15/uv-aarch64-unknown-linux-gnu.tar.gz \
  -O https://github.com/astral-sh/uv/releases/download/0.13.15/uv-aarch64-unknown-linux-gnu.tar.gz.sha256
(cd $D && sha256sum -c uv-aarch64-unknown-linux-gnu.tar.gz.sha256 && tar -xzf uv-aarch64-unknown-linux-gnu.tar.gz)
ssh <pi> mkdir -p /data/torch/bin
scp $D/uv-aarch64-unknown-linux-gnu/uv <pi>:/data/torch/bin/
scp $D/requirements.txt <pi>:/data/torch/
```

On the Pi:

```bash
export UV_PYTHON_INSTALL_DIR=/data/torch/python UV_CACHE_DIR=/data/torch/cache
cd /data/torch && ./bin/uv venv --python 3.12 venv
./bin/uv pip install --python venv --no-deps -r requirements.txt \
  --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple \
  --index-strategy unsafe-best-match
```

The install takes about 50 s and 1.5 GB of `/data` (M): CPython 3.12.16, torch 2.12.1+cpu, 83
packages. Redo both after a relock; a reflash wipes `/data`.

### Running a pass

On the Pi, set up the session as in [edge.md](../edge.md#every-session), stop `mlops-cv-edge`, then:

```bash
/data/torch/venv/bin/python -m mlops_cv.tuning.edge_tracking.bench --detector torch --model-version 3
python3 -m mlops_cv.tuning.edge_tracking.bench --detector ncnn-truefp32 --model-version 3
# smoke: first sequence, files under --out, nothing on the record run
python3 -m mlops_cv.tuning.edge_tracking.bench --detector ncnn-truefp32 --model-version 3 --sequences 1 --out /data/smoke
```

`make edge-gate` on the desktop then scores every tracks dump on the run, these too. On the first
test sequence (219 frames, n640 v3, cold), both detectors gave the same tracks: same rows, classes
and ids on every frame, boxes within 0.001 px (M).

## Sessions

`session` runs one measurement session in the Python that starts it, so Session A (NCNN) runs on the
image's `python3` and Session B (PyTorch) in `/data/torch/venv`. It logs SoC temperature and ARM
clock at 1 Hz to `thermal.csv` throughout (wall time and monotonic time per line; the Pi has no
RTC, so everything else uses the monotonic clock, and an unreadable sensor only skips a sample). It
sits idle for `idle_s` (60 s), then warms up for `warmup.minutes` (20), forwarding one real frame
through the warm-up detector (`warmup`). The warm-up and every pass run as subprocesses, so the
driver itself never loads torch. A pass starts only on a plateau: the temperature changed by less than
1 °C over the last 5 min. The two ends are 10-s means, and the log must cover 90 % of the window.
Between passes the SoC cools (scoring and uploads are light), so until the rule holds the driver
runs the warm-up's detector as a heater, checking every 10 s, for at most `settle_max_s` (15 min).
A pass that still starts off a plateau, or exits non-zero, runs once more at the end of the
session. Each pass's check, times and exit code go to `session.json`, rewritten after every pass.
A session refuses an `--out` that already holds one.

A session file lists the passes. Each is a module under `mlops_cv` and its arguments; `{out}` is
the session directory. `configs/tuning/edge-tracking/session-a.yaml` is the NCNN session. Per cell
(v2 n320, v3 n640, v4 s320, v5 s640) it runs the served variant with tracking, true FP32, and the FP32
graph's detections (the gate needs every NCNN variant's), then the noise check: n320 as served three
more times under `{out}`. `session-b.yaml` is the PyTorch session.

```bash
# desktop: the session files go with the code
rsync -a configs <pi>:<dir>/
# Pi, after the session set-up above; Session B runs /data/torch/venv/bin/python instead
setsid nohup python3 -m mlops_cv.tuning.edge_tracking.session configs/tuning/edge-tracking/session-a.yaml \
  --out /data/sessions/a > /data/sessions/a.log 2>&1 < /dev/null &
# only the 1 Hz log (a live run), until stopped by its PID
setsid nohup python3 -m mlops_cv.tuning.edge_tracking.session --log-only --out /data/sessions/live \
  > /data/sessions/live.log 2>&1 < /dev/null &
```

Poll the log over one persistent ssh connection (`tail -f`): fresh connections every few seconds
disturb the passes.

## Comparing two passes

On the desktop (TrackEval is in the training group), with `DATA__RAW_DIR` and `DATA__SUBSET_DIR`:

```bash
uv run python -m mlops_cv.tuning.edge_tracking.compare \
  runs:/<record run>/edge/pi5/torch-fp32-640/tracks.json runs:/<record run>/edge/pi5/ncnn-truefp32-640/tracks.json
```

Each side is a `runs:/` artifact URI or a local `tracks.json` (a `--out` dump). It prints candidate
minus baseline for HOTA and IDF1 in points with the 95 % interval of a paired bootstrap over the
sequences both cover (1,000 resamples, `track_scores.paired_bootstrap`).

## CPU hog

```bash
setsid nohup python3 -m mlops_cv.tuning.edge_tracking.hog --spinners 3 > /data/hog.log 2>&1 < /dev/null &
kill <pid>   # the PID it prints; its spinners stop with it
```

The process pins itself to cores 1–3 (`os.sched_setaffinity`) and starts `--spinners` busy
processes, which inherit the pinning. Raise the count until n640 falls below the ladder's 5 Hz.

## QR clock

The page `qr_clock.html` draws the desktop's time (ms) as a QR every display frame, beside the
Pi's WHEP video. The Pi's camera films the monitor. In one screenshot, the clock QR is now and the
newest QR inside the video is when the camera saw the clock, so their difference is glass-to-glass.
No clock sync is needed, the screenshot's own delay cancels, and the monitor's lag counts once.
The video also holds older copies of itself, so the newest QR is taken. The QR library is
qrcode-generator 2.0.4, from jsDelivr with an integrity hash.

On the desktop, with Chrome installed. Playwright stays off the lock:

```bash
uv run --with playwright==1.66.0 python -m mlops_cv.tuning.edge_tracking.qr_clock capture \
  --whep http://raspberrypi5.local:8889/view/whep --out runs/qr-clock/<name>   # 2 min, 10/s
uv run python -m mlops_cv.tuning.edge_tracking.qr_clock analyse runs/qr-clock/<name>
```

`capture` opens the page full screen and saves about 1,200 JPEG screenshots and the page layout.
`--video <url>` loops a video file instead of a stream, and `--headless` runs without a window
(no camera can film it then). `analyse` decodes both QRs with OpenCV's ArUco-based
`QRCodeDetectorAruco` (the classic detector misses one of two QRs in an image). It writes
`glass_to_glass.json`: the per-screenshot differences, p50/p95/max, and the read rate. Unreadable
screenshots are only counted. So are differences below 0 or above 2,000 ms (8× the 250 ms bar): a
misread QR or a frozen video, not latency. The read rate counts only differences kept. Below 80 %
the result says `repeat` and `analyse` exits 1: repeat the capture.

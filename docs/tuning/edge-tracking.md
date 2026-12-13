# Tuning: edge tracking on the Raspberry Pi 5

These measurements compare the [edge device](../edge.md)'s tracking stage against its baselines and
check it live. The harness is `mlops_cv.tuning.edge_tracking`: production never imports it, and none
of it is in the edge image. Each tool is below. Results come with the runs that use them.

| Tool | What it is for | Runs on |
|---|---|---|
| `bench --detector torch` | the PyTorch baseline: the version's `best.pt` through `edge.bench`'s tracking pass, as `torch-fp32-<imgsz>` | the Pi, in the `/data` venv |
| `bench --detector ncnn-truefp32` | NCNN with all three FP16 options off, as `ncnn-truefp32-<imgsz>`: the runtime step without the precision step | the Pi, the image's Python |
| `hog` | busy-loops on cores 1–3 (core 0 runs MediaMTX and the video) | the Pi |
| `qr_clock` | glass-to-glass latency: a time QR beside the WHEP video, screenshotted, both QRs decoded | the desktop |

## Tracking passes with a harness detector

`bench` is `edge.bench --tracking` with another detector: the same stages, chunked decode, 1 Hz SoC
temperature and ARM clock, and the same record (`edge/<label>/<variant>/{tracks,timings}.json` and the
stage and rate metrics on the version's record run). Before the pass it runs 5 untimed forwards. Like
`edge.bench`, it does no warm-up and checks no thermal plateau. A measurement session does those
around it.

- `torch`: `best.pt` is loaded as ultralytics' predictor loads it (`end2end = False` before `fuse()`),
  so its raw output is the NCNN graph's `out0` and goes through `edge.runtime`'s decode. torch and
  OpenCV run 4 threads (`--threads`). The pass tags the run with the torch and ultralytics versions
  (`optimize.<label>.<package>`). A later `edge.bench` clears them, so run the PyTorch pass after it.
- `ncnn-truefp32`: the published `ncnn-fp32-<imgsz>` graph with `use_fp16_storage`,
  `use_fp16_packed` and `use_fp16_arithmetic` off. With ncnn's defaults, which `edge/runtime.py` keeps,
  that graph computes in FP16 on the Pi 5.

`--sequences N` tracks only the first N test sequences, and `--out DIR` writes the same files under
`DIR` instead of the record run: a smoke run that leaves the version's readings alone.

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
screenshots are only counted. A run below 80 % readable is repeated.

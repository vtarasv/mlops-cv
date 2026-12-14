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

## Replay comparison: PyTorch → NCNN on the Pi 5

Every cell (v2 n320, v3 n640, v4 s320, v5 s640) replays the whole test split (17 sequences, 6,635
frames) on 4 threads, through the sessions above (2026-12-13/14). Each pass is gated with
`optimize.edge_gate --model-version <v>` and compared step by step with `compare`. All numbers are
(M) unless labelled.

**The chain per cell.** Rate is frame-to-tracks, in frames/s. × is the step's speed-up. Δ is the
paired-bootstrap Δ HOTA / Δ IDF1 in points, with its 95 % interval.

| cell | PyTorch FP32 | → NCNN true FP32 (runtime) | → NCNN FP16 as served (precision) | PyTorch → served |
|---|---|---|---|---|
| n320 | 13.17 | 29.64, 2.25×, Δ 0.00 / 0.00 | 52.81, 1.78×, Δ −0.03 [−0.20, +0.18] / −0.13 [−0.38, +0.19] | **4.01×** |
| n640 | 4.20 | 7.11, 1.69×, Δ 0.00 / 0.00 | 14.79, 2.08×, Δ −0.22 [−0.51, +0.07] / −0.34 [−0.80, +0.03] | **3.52×** |
| s320 | 6.21 | 11.83, 1.91×, Δ 0.00 / 0.00 | 23.72, 2.01×, Δ −0.27 [−0.46, −0.12] / −0.39 [−0.72, −0.10] | **3.82×** |
| s640 | 1.72 | 2.89, 1.68×, Δ 0.00 / 0.00 | 5.87, 2.03×, Δ +0.05 [−0.25, +0.34] / +0.16 [−0.33, +0.62] | **3.41×** |

PyTorch and NCNN true FP32 give the same tracks in every cell: the same rows, classes and ids on
all 6,635 frames, with boxes within 8.1 px. So the runtime step changes only speed, and all of the
accuracy change is the FP16 step. Every cell meets both requirements: ≥ 2× the PyTorch rate, and
Δ HOTA and Δ IDF1 ≥ −2.0 points.

**Trade-off over the four cells**, as served. HOTA and IDF1 are in %. Time-to-track is over the
objects ever matched, plus the pass's p95 latency.

| cell | frames/s | inference p50 ms | HOTA | IDF1 | IDSW | time-to-track p50 / p95 s | objects matched |
|---|---|---|---|---|---|---|---|
| n320 | 52.81 | 13.1 | 25.19 | 25.55 | 1130 | 0.49 / 6.69 | 35.6 % |
| n640 | 14.79 | 58.7 | 35.83 | 41.95 | 1434 | 0.27 / 5.74 | 57.6 % |
| s320 | 23.72 | 36.2 | 29.38 | 32.13 | 1090 | 0.41 / 5.84 | 44.1 % |
| s640 | 5.87 | 161.1 | 39.82 | 48.12 | 1734 | 0.27 / 5.33 | 65.9 % |

Per class, n640 as served: HOTA 20.64 person, 49.01 vehicle, 22.14 two-three-wheeler; IDF1 22.66 /
61.34 / 25.10. Its detector's test mAP50-95 (v3's training run) is 10.6 / 39.3 / 9.3, 19.7 overall
and 11.6 on small objects; medium and large objects are not recorded.

**INT8 is a negative result** from the earlier scratch sessions, not rerun here (aciq, 96 of 102
convolutions in int8). It ran at 0.99× / 0.93× / 1.17× / 1.10× the FP16 rate (n320 / n640 / s320 /
s640). Against FP16 its Δ HOTA was −2.28 / −1.49 / −2.31 / −1.82 and its Δ IDF1 −1.92 / −1.72 /
−3.47 / −2.72. It is barely faster or slower, and it misses the −2.0 bar in three cells.

**Reproduction.** Every tracks dump is byte-identical to the scratch sessions' dump of the same row,
so the scores, the per-step Δs and their intervals match exactly. The noise check (n320 as served,
three times) read 53.52 / 53.48 / 53.29 frames/s, a 0.43 % spread.

Against the scratch sessions, the PyTorch rates differ by −0.3 to +2.4 % and the NCNN rates by +2.5
to +10.5 %, both beyond that noise. The firmware throttles the Arm cores progressively from 80 °C,
and the GPU too at 85 °C (D). The scratch NCNN session ran the SoC at 82–84 °C mean (max 86.5 °C).
In its hottest passes (s320 and s640 as served, s320 true FP32), 16–26 % of frames fell in a slow
inference mode (≥ 8 % above the median). s640 true FP32, at 360 ms a frame, ran uniformly 7 %
slower instead. This run kept the SoC at 72–79 °C mean (max 81.5 °C), and ≤ 1.5 % of frames were
slow. The scratch PyTorch session ran at 79–83 °C mean, nearer the onset, and its rates moved less.
The firmware throttle flags were read at 1 Hz (as `vcgencmd get_throttled` reads them) through the
second part of Session A and all of Session B. They showed the soft temperature limit active for
1 s, and the measured Arm clock was 2.4 GHz in all but 0–14 s of each pass. So these rates are
those of a Pi held below the throttle onset. A hotter room or a weaker cooler costs up to about
10 % on NCNN (inferred).

**Thermals and protocol.** Idle before Session A was 45–48 °C (the room was not measured). Session B
started straight after it, at 57 °C. Each session warmed up on s640 for 20 min (forward p50 160 ms
NCNN, 570 ms PyTorch). Every pass in the tables started on a plateau. Each waited 0–30 s for one,
and none hit the 15-min settle limit. Session A ran in two parts. The first
used the driver without the settle wait, so its off-plateau passes were remeasured in the second;
the reruns read within 1.7 % of the originals.

**Package versions.** Edge image: kernel 6.18.33-v8-16k, Python 3.14.7, ncnn 1.0.20260526, numpy
2.4.3, OpenCV 4.13.0 (Yocto), scipy 1.18.0, supervision 0.33.2, trackers 2.7.1. PyTorch venv:
CPython 3.12.16, torch 2.12.1+cpu, ultralytics 8.4.72, numpy 2.4.6, opencv-python-headless
4.13.0.92, and the same scipy, supervision and trackers. Each pass logs its set as `packages.json`.

## Reproduced failure: a CPU hog, degradation off and on

The live application replays the whole test split (17 sequences, 6,635 frames) at 30 frames/s on
the Pi 5, served line n640 v3, while `hog --spinners 3` busy-loops on cores 1–3. Three spinners is
the load where the fallback line still runs faster than n640; with four or six it does not
([edge.md](../edge.md#degradation-ladder)). The pair, ladder off (`EDGE__DEGRADATION__ON=false`,
n640 only) then ladder on, ran twice (2026-12-14). Each shown record is
scored as seen by `optimize.edge_gate`, on v3's record run as `hog3-degradation-{off,on}[-repeat]`.
All numbers are (M); the two values are the run and its repeat.

How it was run (commands under [Reproducing these runs](#reproducing-these-runs)): one
`track_view` process for the whole split, so the ladder's state carries across sequences as it
would on the camera. 10 s of black frames come
first and are left out of the record, so model loading is not scored. The hog starts with the first
real frame. The tracker's clock jumps 10 s between sequences, so ByteTrack's 1 s lost budget drops
every track and each sequence starts fresh, as in the replay passes. Before each mode: 20 min of
n640 warm-up (5 min before the repeats), then the plateau rule. During the modes the SoC sat at
66–73 °C, the ARM clock at 2.4 GHz, and no firmware throttle flag was set.

| | degradation off | degradation on |
|---|---|---|
| HOTA, % | 10.81 / 10.76 | 9.86 / 10.04 |
| IDF1, % | 7.10 / 6.86 | 6.60 / 6.62 |
| ID switches | 387 / 369 | 426 / 394 |
| detector rate, track sets/s | 2.26 / 2.29 | 5.30 / 4.90 |
| arrival gap p95 (the record's part of detection age), s | 1.25 / 1.23 | 1.03 / 1.03 |
| detection age p95, s (+ the live run's glass-to-glass p95, 0.170) | 1.42 / 1.40 | 1.20 / 1.20 |
| time-to-track p50 / p95, s | 2.28 / 7.90, 2.00 / 7.79 | 1.67 / 8.19, 1.70 / 7.03 |
| objects ever tracked | 21.5 / 20.4 % | 19.6 / 21.0 % |
| time per level | L0 220.8 s | L0 3.9 / 3.8 s, then L1 216.8 / 217.0 s |
| video into the encoder | 30.0 frames/s, every frame | 30.0 frames/s, every frame |

Without the hog the same line scores HOTA 35.83 and IDF1 41.95 on the replay passes. With the
degradation on, the application drops to L1 3.8–3.9 s after the hog starts and never comes back up.
L1 doubles the detector rate, cuts the arrival gap p95 by 0.2 s and time-to-track p50 by 0.3–0.6 s.
It costs 0.7–1.0 HOTA points and 0.2–0.5 IDF1 points, in both pairs: under this hog the fallback
line's faster boxes do not make up for its weaker detector. Detection age misses its 400 ms bar
three times over either way.

**The 4.3× ratio does not hold under load.** n640's set time under the hog is uniformly slow (p50
438 / 421 ms, mean 441 / 436 ms). n320's is bimodal (p50 64 / 67 ms, mean 187 / 202 ms, p95 591 /
597 ms): a set either fits between the spinners' time slices or waits for them. The ratio is
6.9× / 6.3× by median and 2.4× / 2.2× by mean, not the 4.3 the ladder assumes. The up rule needs
n320 sets of at most 33 ms (7 Hz × 4.3), which never came. That is the right call here, since n640
would have run at about 2.3 Hz.

**The 5 Hz arithmetic holds only at a steady rate.** On a steady detector the arrival gap p95 is
about two set times: 0.200 s at 10.8 sets/s on an unloaded replay of one sequence, 0.167 s at
12.0 sets/s in the live run below. That matches "frame waits for the next set + the set itself".
But the 5 Hz bar counted only the sensor-to-arrival delay, not the rest of the way to the
operator's screen. With the live run's glass-to-glass p95 (170 ms), detection age p95 reaches
400 ms at a set time near 115 ms, about 9 Hz, not 200 ms (5 Hz). Under the hog the slow tail of set
times decides the p95: 1.03 s at a mean of 4.9–5.3 sets/s, 1.23–1.25 s at 2.3. A trigger on the
mean rate does not bound detection age there.

## Live run: the camera at the thermal plateau

The served configuration (n640 v3, degradation ladder on, one viewer) ran on the camera for 26 min
(2026-12-14, 08:18–08:44 UTC), filming the QR clock on the desktop's screen from about 50 cm. The
1 Hz SoC temperature, the ARM clock and the firmware throttle flags were logged throughout, and the
shown record was on. Readings are over minutes 20–25 unless said otherwise. The operator page was
sampled headless over minutes 14–19 (WebRTC `getStats` of the one viewer), and the QR capture ran
over minutes 20–22. The record over minutes 20–25 is on v3's record run as
`live-camera-min20-25-rerun`. All numbers are (M).

| Requirement | Target | Live run | |
|---|---|---|---|
| glass-to-glass p95 | ≤ 250 ms | 170 ms (p50 143, max 193; 970 of 1,200 screenshots read, 81 %) | met |
| detection age p95 | ≤ 400 ms | 337 ms = 170 + arrival gap p95 167 ms (a conservative bound) | met on a near-empty scene (< 0.01 tracks/frame); busy scene unproven |
| time-to-track p95 | ≤ 1 s | 5.91 s = replay 5.74 s + 0.170 (p50 0.41 s = 0.27 + 0.143), over the 57.6 % of objects ever tracked | not met |
| video | ≥ 15 frames/s | 30.0 into the encoder; 30.0 decoded at the operator (min 27.8 per second) | met |
| tracker input | ≥ 10 Hz | 12.0 track sets/s, L0 throughout | met on a near-empty scene (< 0.01 tracks/frame); busy scene unproven |
| stream, 1280×720 | ≤ 3 Mbit/s | 1.93 Mbit/s mean, 2.06 p95, 2.18 max (1-s RTP payload at the viewer) | met |
| thermal plateau | 20 min, cooler on | 75.1 → 76.1 °C over minutes 15–20, 75.7 → 75.3 over 20–25 (mean 76.0, max 77.7) | reached |
| power | reported | not measured: no meter | gap |

The ARM clock read 2.4 GHz in sysfs. Every throttle-flag sample read 0xe0000: the sticky
"has occurred" bits left by the throttled run below (no reboot between), with no current bit set.
The firmware's measured ARM clock was 2.4 GHz on 1,559 of 1,561 samples and 2.3 GHz on 2. Time-to-track misses because of the replay figure: the 5 % of tracked objects that
take longest to be tracked wait over 5 s, whatever the latency.

**A throttled run, for comparison.** An earlier run the same morning had the Pi mounted upside down
to face the screen. It sat at 85.0 °C mean (max 87.0) from the start, with the fan running. The
firmware throttled on every sample of the window: its measured ARM clock was 1.5 GHz for 70 % of
the window (mean 1.7 GHz), while sysfs still read 2.4 GHz. Inference rose from 78 to 89–97 ms and
the tracker fell to 9.99 sets/s, missing 10 Hz. Glass-to-glass p95 was 178 ms, detection age p95
381 ms (arrival gap 203 ms), and the stream 1.76 Mbit/s. The rerun, back in the usual orientation,
reached its plateau about 9 °C cooler, so the mount caused the throttling. Throttling costs the
detector about 17 % and takes detection age to within 19 ms of its bar.

Glass-to-glass is read as in [QR clock](#qr-clock): the filmed QR held 50 ms, ±30 ms per reading.
The rerun's 20-s pre-check read 82.5 % (33 of 40), the first run's 83.5 % (167 of 200).

**Detection age** adds the record's arrival gap to glass-to-glass: from the frame behind the drawn
boxes to the frame they are drawn on, both stamped on arrival, then that frame to the screen. The
scene was a screen with almost nothing drawn (under 0.01 tracks per frame; 1.8 in the throttled
run), lighter work than a busy replay, so the detector rate is a best case for this temperature.

### Latency pieces, measured before the application

Earlier camera-path and encoder sessions (2026-12-12/13, scratch scripts, not rerun) timed the
pieces glass-to-glass is made of, at 1280×720 and 30 frames/s with the same libx264 settings and a
stand-in for the video process. All (M); desktop Chrome over Wi-Fi.

| piece | reading |
|---|---|
| sensor timestamp → frame in Python (`rpicam-vid --flush`) | 24.3 ms p50 (25.4 p95) alone; 29.7 (34.3) beside the detector |
| libx264, 1 thread, unpaced | 8.0 ms a frame |
| frame drawn → received by Chrome, MPEG-TS ingest | 54 ms p50 |
| frame drawn → shown in Chrome, MPEG-TS ingest, 1 s IDR interval | 75 ms p50, 93 p95 |
| the same with RTSP ingest | 41 ms p50, 96 p95 |
| viewer join (page open → first frame), 1 s / 0.5 s IDR interval | 708 / 382 ms p50, 1,047 / 707 p95 |
| MediaMTX on core 0 | 0.6 % with no viewer, 2.8–3.2 % with one WebRTC viewer |
| Wi-Fi, Pi → desktop, TCP over 20 s | 109 Mbit/s mean, lowest 1-s window 90; RTT 6–9 ms |

MPEG-TS ingest holds each frame until the next one starts, one frame period (33 ms) more than RTSP.

### Reproducing these runs

On the Pi, with the session set up as in [edge.md](../edge.md#every-session) and `mlops-cv-edge`
stopped:

```bash
setsid nohup python3 -m mlops_cv.tuning.edge_tracking.session --log-only --out /data/<run> \
  > /data/<run>.log 2>&1 < /dev/null &                          # 1 Hz temperature + ARM clock
python3 -m mlops_cv.tuning.edge_tracking.hog --spinners 3 &      # the failure only
EDGE__DEGRADATION__ON=false EDGE__SHOWN_RECORD=/data/<run>/hog3-degradation-off.jsonl \
  python3 -m mlops_cv.edge.track_view --replay <sequence>        # the failure, one sequence
EDGE__SHOWN_RECORD=/data/<run>/live.jsonl python3 -m mlops_cv.edge.track_view   # the live run
```

On the desktop: the `qr_clock` capture and analyse below from minute 20, then

```bash
uv run mlflow artifacts log-artifact --run-id <record-run> --local-file <name>.jsonl --artifact-path edge/pi5/shown
uv run python -m mlops_cv.optimize.edge_gate --model-version 3
```

Scratch scripts, not in the repo, did the rest: chaining the 17 replay files in one process (black
lead-in, clock jump, hog from the first real frame), the per-set times behind the 4.3× check, the
firmware throttle flags and measured ARM clock (a `/dev/vcio` mailbox read, as
`vcgencmd get_throttled` does), the operator's frames and bitrate (WebRTC `getStats`), and the
minute 20–25 cut of the live record. The gate scored that cut, giving the same rate and arrival gap.

## CPU hog

```bash
setsid nohup python3 -m mlops_cv.tuning.edge_tracking.hog --spinners 3 > /data/hog.log 2>&1 < /dev/null &
kill <pid>   # the PID it prints; its spinners stop with it
```

The process pins itself to cores 1–3 (`os.sched_setaffinity`) and starts `--spinners` busy
processes, which inherit the pinning. Raise the count until n640 falls below the ladder's 5 Hz.

## QR clock

The page `qr_clock.html` shows the desktop's time (ms) as two QRs beside the Pi's WHEP video. The
small clock QR, top left, is redrawn every display frame. The large target QR, bottom left, holds
each time for `--hold` ms (default 50), and the Pi's camera films it alone. In one screenshot, the
clock QR is now and the newest QR inside the video is when the camera saw the target, so their
difference, less half the hold, is glass-to-glass (±30 ms each: a 50-ms hold lasts until the first display frame after it,
about 54.5 ms at 165 Hz). No clock sync is needed, the
screenshot's own delay cancels, and the monitor's lag counts once.

The hold is measured. An unheld QR changes several times within one camera exposure, which blends
its modules grey: 0 of 8 screenshots read. Held 50 ms at error correction M, 82 % read: the frames
whose exposure spans a change still blend. Error correction H decodes those as one of the two
times: 92 % read (30-s checks, camera at about 50 cm).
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
screenshots are only counted. So are differences, less half the hold, below 0 or above 2,000 ms (8× the 250 ms bar): a
misread QR or a frozen video, not latency. The read rate counts only differences kept. Below 80 %
the result says `repeat` and `analyse` exits 1: repeat the capture.

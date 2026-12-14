# Edge tracking on the Raspberry Pi 5: architecture

Labels: (M) measured, (D) documented, (A) assumed. Detailed numbers and their runs:
[tuning/edge-tracking.md](../../tuning/edge-tracking.md) (T below). The application:
[edge.md](../../edge.md) (E). Decisions: [ADR-001](adr/0001-edge-serving-configuration.md),
[ADR-002](adr/0002-boxes-drawn-into-frames.md), [ADR-003](adr/0003-two-processes-split-by-core.md).
Live numbers are from the run at the thermal plateau (T, "Live run"), served line yolo26n@640
(version 3) as `ncnn-fp16-640`.

## 1. Problem and system boundary

An operator on the ground watches one browser view from a small drone's on-board computer, a
Raspberry Pi 5 (8 GB) with an IMX219 camera. They need persons, vehicles and two-three-wheelers
marked with track ids that stay stable while the camera moves, on video fresh enough to act on.

They get one page from the Pi (`:8090`): 1280×720 H.264 at 30 frames/s (M) over WebRTC, with each
track's box, class and id drawn into the frames, and a status line (degradation level, model
line, detector rate, inference ms, frame age, temperature, counts per class, link state). The
picture reaches the screen 170 ms after the light reaches the sensor and the boxes are at most
337 ms old, both p95 (M, T).

**Inside:** the Pi 5, its camera, the edge image, and the application on `/data` (E). **Outside:**
the autopilot and flight controller (no track data leaves the device for them), any desktop relay
in the live path (it would hide the encoding cost), the radio hardware, and training: continuous
training, the registry and the gates run on the desktop, and the device is never on the promotion
path (E).

## 2. Requirements and assumptions

| Requirement | Target | Measured | Verdict |
|---|---|---|---|
| Speed gain, NCNN ÷ PyTorch frame-to-tracks rate, whole test split on the Pi | ≥ 2× per cell | 4.01× / 3.52× / 3.82× / 3.41× (n320 / n640 / s320 / s640) (M, T) | met |
| Tracking accuracy kept, Δ HOTA and Δ IDF1 vs own baseline | ≥ −2.0 points | Δ HOTA −0.27 to +0.05, Δ IDF1 −0.39 to +0.16 (M, T) | met |
| Glass-to-glass latency, p95, live | ≤ 250 ms | 170 ms ±30 ms (p50 143) (M, T) | met |
| Detection age, p95, live | ≤ 400 ms | 337 ms, a conservative bound (M, T) | met on a near-empty scene |
| Video rate at the operator | ≥ 15 frames/s | 30.0 decoded (min 27.8 per second) (M, T) | met |
| Tracker input rate | ≥ 10 Hz | 11.98 Hz (M, T) | met on a near-empty scene |
| Time-to-track, p95 | ≤ 1 s | 5.91 s (p50 0.41 s) (M, T) | **not met** |
| Stream, H.264 1280×720, one viewer | ≤ 3 Mbit/s | 1.93 mean, 2.18 max (M, T) | met |
| Endurance: all of the above at the thermal plateau | after 20 min, cooler on | 76.0 °C mean, max 77.7, flat within 1 °C (M, T) | met |
| Power | reported | not measured: no meter | gap |

The live scene was a screen with under 0.01 tracks per frame (M, T): a busy scene is unproven. On
one busy replay sequence the live application ran at 9.8–11.3 track sets/s (M, E), so
10 Hz is marginal there. Time-to-track is the replay figure plus glass-to-glass p95 (5.74 + 0.170
s, M): its p95 is set by objects the detector cannot yet see when ground truth first marks them,
and barely moves with detector rate across the four cells (5.33–6.69 s, M, T).

**Accuracy by class** (served line on the Pi, M, T): HOTA person 20.6, vehicle 49.0,
two-three-wheeler 22.1 (35.8 combined); IDF1 22.7 / 61.3 / 25.1 (42.0). Its detector's test
mAP50-95 is 10.6 / 39.3 / 9.3 (19.7 overall) and 11.6 on small objects (M, T). Medium and large
buckets are not recorded.

**Assumptions log.**

| id | Assumption | Status |
|---|---|---|
| A1 | The Wi-Fi LAN carries the stream with margin, ≥ 20 Mbit/s | held: 90–109 Mbit/s Pi → desktop (M, T) |
| A2 | The detector feeds the tracker at ≥ 10 Hz | held on a near-empty scene (11.98 Hz, M); 9.99 Hz throttled (M); busy scene open |
| A3 | Encoding 1280×720 fits in under one core | held: `ffmpeg` 42 % of core 0, core 0 64 % in all (M, E) |
| A4 | 250 ms glass-to-glass is reachable through x264, MediaMTX and a browser | held: 170 ms p95 (M) |
| A5 | 20 min reaches the thermal plateau | held: flat within 1 °C over minutes 15–25 (M) |
| A6 | PyTorch runs on the Pi | held: CPU torch in a `/data` venv, 1.5 GB (M, T) |
| A7 | 2.0 points is wider than run-to-run noise | held: reruns gave byte-identical tracks; rate spread 0.43 % (M, T) |
| A8 | Every cell is a new candidate | held: one champion per model line, v2–v5 (M, H02 result) |
| — | VisDrone-VID sequences are 30 frames/s | unchecked: replay timestamps are index ÷ 30 (A, E) |
| ADR-001 A1 | Tracker thresholds tuned at 30 Hz hold at ~10 Hz | open |
| ADR-001 A2 | The room stays cool enough | open: 77.7 °C max upright; 87.0 °C and throttled mounted upside down (M) |
| ADR-001 A3 | The 1920×1080 centre crop helps small objects on real footage | open |
| ADR-001 A4 | n640 keeps ≥ 10 Hz with the whole application | as A2 |
| ADR-002 A1 | ~200 ms box lag is acceptable to an operator | open (live arrival gap p95 167 ms, M) |
| ADR-002 A2 | Core 0 has headroom for the overlay with many tracks | held: 65 % mean, 73 % max with ~30 boxes (M) |
| ADR-003 A1 | The slot copy fits in core 0's spare share | held: 64 % mean with the encoder (M) |
| ADR-003 A2 | A lock held by a killed process costs only that slot | by construction; respawn back in 2.55 s (M, E) |

## 3. Context and containers (C4 L1, L2)

```mermaid
flowchart LR
  op(["Operator<br/>desktop browser"])
  subgraph sys["Edge tracking system"]
    pi["Raspberry Pi 5 + IMX219<br/>edge image, app on /data"]
  end
  scene(["Scene under the drone"])
  desk["Desktop: MLflow registry,<br/>continuous training, edge-gate"]
  ap["Autopilot / flight controller"]
  scene -->|light| pi
  pi -->|"WebRTC video + SSE status, Wi-Fi"| op
  desk -.->|"champions, pulled once (--pull-only)"| pi
  pi -.->|"tracks dumps, shown records (measurement only)"| desk
  pi ~~~ ap
  classDef out stroke-dasharray: 5 5
  class ap,desk out
```

Dashed: outside the live path. The autopilot gets nothing (out of scope).

```mermaid
flowchart LR
  cam["rpicam-vid<br/>1280×720 I420, 30 fps"]
  subgraph c0["core 0"]
    vid["video process (Python)<br/>frame source · overlay · page + SSE :8090<br/>shown record (optional)"]
    ff["ffmpeg libx264<br/>1 thread, IDR every 1 s, 2 Mbit/s"]
    mtx["MediaMTX unit<br/>WHEP :8889"]
  end
  subgraph c13["cores 1–3"]
    trk["tracking process (Python)<br/>ncnn n640 + n320, 3 threads · ByteTrack"]
  end
  data[("/data: code, models,<br/>replay files")]
  br["operator's browser<br/>page + WHEP player"]
  cam -->|pipe| vid
  data -->|replay| vid
  vid -->|newest-frame slot, shared memory| trk
  trk -->|newest tracks, pipe| vid
  vid -->|raw frames with boxes| ff -->|MPEG-TS, Unix socket| mtx
  mtx -->|WebRTC| br
  vid -->|page + SSE| br
```

`mlops-cv-edge.service` starts the video process at boot; the video process spawns and respawns
the tracking process; systemd restarts the rest (E).

## 4. Estimates

**Bandwidth.** Raw 1280×720 I420 is 1,382,400 B a frame (D, the format), 41.5 MB/s at 30
frames/s: about 332 Mbit/s. The stream carries 1.93 Mbit/s (M), 1/172 of that, under the 3 Mbit/s
ceiling, on a Wi-Fi link that measured 90–109 Mbit/s (M).

**Storage.** Nothing is recorded on the device in service. `/data` (27.4 GiB, M, filling the card)
holds the code, two NCNN models, the raw test sequences (2.2 GB, M) and the replay files (9.2 GB,
M); the PyTorch venv (1.5 GB, M) is for measurement only. The rootfs holds 591 MiB in a 1019 MiB
partition (M). The shown record, when switched on, writes about 1.1 KB a frame (1.1 MB per 1,000
frames, M), ≈ 2.9 GB a day at 30 frames/s: it stays off unless a run names it.

**Compute (ρ = busy share of the cores a path owns, M, camera, E).**
- Core 0, video path: ρ = 0.64 mean, 0.71 max (`ffmpeg` 0.42, `rpicam-vid` 0.10, video process
  0.08, MediaMTX 0.03); 0.65 / 0.73 on a replay with ~30 boxes drawn.
- Cores 1–3, tracking path: one track set takes 1000 / 11.98 = 83.5 ms (M) against a 33.3 ms frame
  period, so tracking every frame would need ρ = 2.5. The path takes the newest frame instead and
  runs free at ρ ≈ 0.92 (274 % of three cores, M), tracking one frame in 2.5.

## 5. Latency budget and ρ

| Stage | Time, p50 (p95) | ρ, its core(s) | Source |
|---|---|---|---|
| camera: sensor stamp → frame in Python | 29.7 (34.3) ms beside the detector | `rpicam-vid` 0.10 of core 0 | M, T "Latency pieces" |
| slot: wait for the tracking path | up to one track set; inside the arrival gap below | copy in the video process | M, E |
| detector: preprocess + inference + NMS | 4.3 + ~76 + 0.7 ms | 0.92 of cores 1–3, with the tracker | M, E, H07 result |
| tracker | 0.3 ms empty scene; 2.7–3.7 ms busy replay | (above) | M, E, H07 result |
| overlay | ~1 ms with 25 boxes | video process 0.08 of core 0 | M, ADR-002 |
| encoder | 8.0 ms a frame (1 thread, unpaced) | `ffmpeg` 0.42 of core 0 | M, T |
| MediaMTX | holds one frame on MPEG-TS ingest (+33 ms vs RTSP) | 0.03 of core 0 | M, T |
| link + browser | drawn → received 54 ms; drawn → shown 75 (93) ms, encoder and MediaMTX included | Wi-Fi 1.93 of 90 Mbit/s | M, T, ADR-002 |
| **glass-to-glass** | **143 (170) ms**; the ≈ 40 ms beyond the pieces above (by difference) is exposure and the screen | | M, T |
| arrival gap: drawn frame's arrival − shown frame's arrival | (167) ms ≈ 2 set times | | M, T |
| **detection age** = glass-to-glass p95 + arrival gap p95 | **(337) ms** | | M, T |

**The bottleneck is the tracking path.** It sets detection age (two set times of 83.5 ms against
the 170 ms the video adds) and the 10 Hz margin (11.98 Hz, 20 %), and its cores are the only ones
near saturation. Keeping detection age ≤ 400 ms needs a set time ≤ ~115 ms, about 9 Hz (M, T). In
glass-to-glass the largest piece is delivery (75 ms p50); RTSP ingest would cut one frame,
33 ms (M, T).

## 6. ×10 load, ×10 worse link

- **×10 objects in view.** Tracker and overlay scale with boxes (A, linear): the tracker from
  ~3 ms to ~30 ms takes a set to ~110 ms, about 9 Hz, under the 10 Hz floor and at the detection
  age edge. The overlay from ~1 to ~10 ms adds ~0.3 to core 0, near 1.0 at its max. **The tracking
  rate breaks first**; core 0 follows.
- **×10 viewers.** Each WebRTC viewer costs MediaMTX ~2.5 % of core 0 (M, T): +0.25 takes core 0
  to ~0.9 mean and over 0.95 at its max (A, linear). 10 × 1.93 = 19 Mbit/s still fits the Wi-Fi.
  **Core 0 breaks first**, as stutter: nothing detects it (§7).
- **×10 compute contention on cores 1–3** is the reproduced failure (§7): 3 busy loops cut the
  detector to 2.3 sets/s and detection age to 1.4 s.
- **×10 worse link.** 9–11 Mbit/s still carries the stream over 4×; one-way delay ×10 adds
  ~30–40 ms (A, from 6–9 ms RTT, M, T). Loss breaks first: at ~2 % bursty loss 8.9 % of frames
  arrived damaged with a 1 s IDR interval (M, [streaming.md](../../streaming.md)), and each freezes the picture
  until the next IDR frame (≤ 1 s); MediaMTX cannot ask the encoder for one. Against a real radio
  sized at A1's 20 Mbit/s, ×10 worse is 2 Mbit/s, the stream's own rate: delay grows and the page
  shows "link degraded". The device does not adapt (no bitrate ladder).

## 7. Failures

| Failure | Detected by | Degradation level / action | Operator sees | Back (M where measured) |
|---|---|---|---|---|
| Detector overloaded or hot | served line < 5 Hz for 3 s (A) | **L1**: fallback line n320, tracker kept | "reduced detector" | n320's set time × 4.3 predicts n640 ≥ 7 Hz for 10 s (A); down 3.2–6.4 s, up 10.1–15.4 s after the load stops (M, E) |
| Tracking process dies | process exit | **L2**: video without boxes, respawn after 1 s (A) | "tracking down" | 2.55 s (M, E) |
| Camera lost | `rpicam-vid` exits or no frame for 0.5 s (A) | **L3**: "CAMERA LOST" frame at 30 frames/s, restart every 2 s (A) | that frame | killed 0.43–0.45 s, stalled 0.86–0.89 s (M, E) |
| Video process or `ffmpeg` dies | exit | systemd restart | video stops, page reconnects | ~1 s (A) + join 0.7–1.2 s p95 (M, ADR-002) |
| MediaMTX dies | unit exit | systemd restart | same | same |
| Link degraded | browser: < 15 frames/s for 2 s | none on the device | freezes to the next IDR frame, "link degraded" | link recovers |
| Link down | browser: no status for 2 s | none on the device | frozen frame, "connection lost", reconnects | reconnect + join |
| Core 0 overloaded | not detected | none (0.29–0.36 headroom, M) | stutter | — |
| Power cut or reboot | — | boot | nothing | stream back 8.3 s after boot (M, E) |

**Reproduced failure** (M, T): the whole test split replayed live with 3 busy loops on cores 1–3,
two runs each way.

| | degradation off | degradation on |
|---|---|---|
| HOTA / IDF1, % | 10.81 / 7.10, 10.76 / 6.86 | 9.86 / 6.60, 10.04 / 6.62 |
| detector sets/s | 2.26, 2.29 | 5.30, 4.90 |
| detection age p95 | 1.42, 1.40 s | 1.20, 1.20 s |
| time-to-track p50 | 2.28, 2.00 s | 1.67, 1.70 s |
| video into the encoder | 30.0 frames/s | 30.0 frames/s |

The video never stalled. L1 doubled the detector rate and cut time-to-track p50, but cost 0.7–1.0
HOTA points: the fallback's faster boxes did not make up for its weaker detector. The two inferred
thresholds failed their check: the bar for detection age is ~9 Hz, not 5, and n320 ran 6.3–6.9×
faster than n640 by median and 2.2–2.4× by mean, not 4.3× (M, T).

**What this leaves optimistic.** The hog loads only cores 1–3: real heat throttles every core,
the encoder's too. Three loops is the load where n320 still outruns n640 (with four or six it does
not, M, E). The replay frames come from disk, not the camera. Camera loss and tracking-process
death were killed and stopped processes, not an unplugged cable. Link failures were not
reproduced. **Deployment lesson:** the first live run had the Pi mounted upside down; it sat at
85 °C, the firmware held the ARM clock at 1.5 GHz for 70 % of the window, and the tracker fell to
9.99 Hz (M, T). Orientation and airflow are part of the design.

## 8. Node cost

| Item | Price |
|---|---|
| Raspberry Pi 5, 8 GB | $175 (D, product brief, November 2026) |
| Camera Module 2 (IMX219) | ~$25 (A, list price) |
| Active Cooler | ~$5 (A, list price) |
| 32 GB microSD card | ~$10 (A) |
| **CAPEX per node** | **~$215** (A) |

Power was not measured (no meter). Assuming ~7 W sustained (A: three cores near saturation, core 0
at 0.64, camera and fan) gives 7 W × 730 h ≈ 5.1 kWh a month; the 5 V / 5 A input bounds it at
25 W (D), 18 kWh a month. On a drone this comes from the flight battery; on a bench at an assumed
€0.30/kWh it is ~€1.5–5.5 a month (A).

## 9. Decisions and open questions

- **ADR-001:** serve yolo26n@640 as NCNN FP16, free-running, with yolo26n@320 as the fallback
  line: the only 640 line that meets 10 Hz live.
- **ADR-002:** draw boxes into the frames before encoding, each track's last box, no forward
  prediction; browser-drawn boxes over Python-free video (Way A+) is the upgrade.
- **ADR-003:** two processes split by core (video on 0, tracking on 1–3), because ncnn holds the
  GIL for a whole forward.

**Open.**
- **Degradation thresholds** (needs triage): neither 5 Hz nor 4.3× holds (§7). New down and up bars
  measured on the Pi, perhaps a measured n320 rate instead of a ratio, and whether L1 is worth its
  HOTA cost at all.
- **Time-to-track** misses 1 s at p95 by 4.9 s: a detector question (objects it cannot yet see),
  not a latency one.
- **A busy live scene**: the tracker rate and detection age were met on a near-empty scene only.
- **Power**: needs a meter.
- **Thermal margin**: 76.0 °C mean (max 77.7) upright against the 80 °C throttle onset (D, T) in an unrecorded
  room; a hotter room or an enclosure may throttle.
- **Accuracy matrix** by object size beyond small; ADR-001 A1 and A3, ADR-002 A1.
- **A real radio link**: bitrate ladder, tracks beside the video, on-board recording (recorded,
  not built).

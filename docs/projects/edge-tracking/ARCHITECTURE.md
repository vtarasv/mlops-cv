# Edge tracking on the Raspberry Pi 5: architecture

Labels: (M) measured, (D) documented, (A) assumed. Sources: T =
[tuning/edge-tracking.md](../../tuning/edge-tracking.md) (every measurement and its run), E =
[edge.md](../../edge.md) (the application), [ADR-001](adr/0001-edge-serving-configuration.md),
[ADR-002](adr/0002-boxes-drawn-into-frames.md), [ADR-003](adr/0003-two-processes-split-by-core.md).
Live numbers: the camera run at the thermal plateau (T), yolo26n@640 v3 as `ncnn-fp16-640`.

## 1. Problem and system boundary

An operator on the ground watches one browser view from a small drone's on-board computer, a
Raspberry Pi 5 (8 GB) with an IMX219 camera. They need persons, vehicles and two-three-wheelers
marked with track ids that stay stable while the camera moves, on video fresh enough to act on.

They open one page on the Pi: 1280×720 H.264 video at 30 frames/s (M) over WebRTC, played with
WHEP (WebRTC-HTTP Egress Protocol), boxes, classes and track ids drawn into the frames, and a
status line over SSE (server-sent events). The picture is 170 ms behind the scene and the boxes
at most 337 ms old, both p95 (M, T).

**Inside:** the Pi 5, its camera, the edge image and the application on `/data` (E). **Outside:**
the autopilot and flight controller (no track data leaves the device), a desktop relay (it would
hide the encoding cost), the radio hardware, and training, which runs on the desktop (E).

## 2. Requirements and assumptions

Targets are (A), set before any measurement.

| Requirement | Target (A) | Measured | Verdict |
|---|---|---|---|
| Speed gain, NCNN ÷ PyTorch frame-to-tracks rate | ≥ 2× per model line | 3.41–4.01× (M, T) | met |
| Δ HOTA, Δ IDF1 vs PyTorch | ≥ −2.0 points | ≥ −0.27, ≥ −0.39 (M, T) | met |
| Glass-to-glass latency, p95 | ≤ 250 ms | 170 ms ±30 (p50 143) (M, T) | met |
| Detection age, p95 | ≤ 400 ms | 337 ms, an upper bound (M, T) | met, near-empty scene |
| Video rate at the operator | ≥ 15 frames/s | 30.0 decoded (min 27.8) (M, T) | met |
| Tracker input rate | ≥ 10 Hz | 11.98 Hz (M, T) | met, near-empty scene |
| Time-to-track, p95 | ≤ 1 s | 5.91 s (p50 0.41) (M, T) | **not met** |
| Video bitrate, 1280×720, one viewer | ≤ 3 Mbit/s | 1.93 mean, 2.18 max (M, T) | met |
| All at the thermal plateau | after 20 min | 76.0 °C mean, 77.7 max (M, T) | met |
| Power | reported | not measured: no meter | gap |

The live scene had under 0.01 tracks per frame (M, T); a busy replay ran 9.8–11.3 track sets/s
(M, E). Time-to-track p95 (replay 5.74 s + glass-to-glass) is set by objects the detector cannot
yet see; it barely moves across the four model lines (5.33–6.69 s, M, T).

**Accuracy by class** of the served line: HOTA 20.6 person, 49.0 vehicle, 22.1
two-three-wheeler (M, [T](../../tuning/edge-tracking.md#replay-comparison-pytorch--ncnn-on-the-pi-5)).
Object size is recorded only as mAP50-95 on small objects (11.6, M, T).

**Assumptions log.**

| id | Assumption | Status |
|---|---|---|
| A1 | Wi-Fi carries the video with margin, ≥ 20 Mbit/s | held: 90–109 Mbit/s (M, T) |
| A2 | The detector feeds the tracker at ≥ 10 Hz | held on a near-empty scene (11.98 Hz, M); 9.99 Hz throttled (M, T); busy live scene open |
| A3 | 1280×720 encodes in under one core | held: `ffmpeg` 42 % of core 0 (M, E) |
| A4–A8 | 250 ms reachable; 20-min plateau; PyTorch on the Pi; 2.0 points > noise; a champion per model line | held (M, T) |
| — | VisDrone-VID is 30 frames/s | unchecked: replay stamps are index ÷ 30 (A, E) |
| ADR-001 A1–A4, ADR-002 A1 | tracker thresholds, room, crop, 10 Hz live; box lag | A1, A3 and ADR-002 A1 open; A2, A4 partly; see ADRs |
| ADR-002 A2 | core 0 headroom with many boxes | partly: ~30 boxes on replay (no `rpicam-vid`) at 65 % / 73 %; camera with a busy scene not measured |
| ADR-003 A1, A2 | slot copy fits core 0; a killed lock holder costs one slot | held, see ADR |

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

Dashed: outside the live path.

```mermaid
flowchart LR
  subgraph c0["core 0"]
    cam["rpicam-vid<br/>1280×720 I420, 30 fps"]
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

systemd starts the video process and MediaMTX at boot and restarts them; the video process
respawns the tracking process and restarts `ffmpeg` (E).

## 4. Estimates

**Bandwidth.** Raw 1280×720 I420 at 30 frames/s is 1,382,400 B × 30 ≈ 332 Mbit/s (D, the
format). The video carries 1.93 Mbit/s (M, T), 1/172 of it, on 90–109 Mbit/s Wi-Fi (M, T).

**Storage.** Nothing is recorded in service. `/data` (27.4 GiB, M, E) holds the code, two NCNN
models, the raw test sequences (2.2 GB) and the replay files (9.2 GB, both M, E). The shown record
writes about 1.1 KB a frame (M, E), ≈ 2.9 GB a day, so it is on only when a run names it.

**Compute** (ρ = busy share of the cores a path owns; camera with the encoder, empty scene, M, E).
- Core 0, video path: ρ = 0.64 mean, 0.71 max (`ffmpeg` 0.42, `rpicam-vid` 0.10, video process
  0.08, MediaMTX 0.03).
- Cores 1–3, tracking path: a track set takes 83.5 ms (1000 / 11.98, live run, M, T), so tracking
  every 33.3 ms frame would need ρ = 2.5. It takes the newest frame instead and runs free at
  ρ = 0.91 (274 % of three cores, core 0's run, M, E).

## 5. Latency budget and ρ

(M, T) unless labelled; detector and tracker (M, E), overlay (M, ADR-002).

| Stage | Time, p50 (p95) | ρ, its core(s) |
|---|---|---|
| camera: sensor stamp → frame in Python | 29.7 (34.3) ms beside the detector | `rpicam-vid` 0.10 of core 0 |
| slot: copy into shared memory | ≈ 0 (A); the wait for the tracking path is in the arrival gap | in the video process |
| detector: preprocess + inference + NMS | 4.3 + ~76 + 0.7 ms | 0.91 of cores 1–3, with the tracker |
| tracker | 0.3 ms empty scene; 2.7–3.7 ms busy replay | (above) |
| overlay | ~1 ms to draw, plus colour conversion | video process 0.08 of core 0 |
| encoder | 8.0 ms a frame (1 thread, unpaced) | `ffmpeg` 0.42 of core 0 |
| MediaMTX | holds one frame (33 ms) on MPEG-TS ingest | 0.03 of core 0 |
| link | drawn → received 54 ms (encoder and MediaMTX included); RTT 6–9 ms | Wi-Fi, 1.93 of 90 Mbit/s |
| browser | received → shown ≈ 21 ms (by difference); drawn → shown 75 (93) ms | desktop |
| **glass-to-glass** | **143 (170) ms**; ≈ 40 ms beyond the pieces (by difference): exposure and the screen | |
| arrival gap: shown frame − frame behind its boxes | (167) ms ≈ two set times | |
| **detection age** = glass-to-glass p95 + arrival gap p95 | **(337) ms** | |

**The bottleneck is the tracking path.** It sets detection age (two set times, 167 ms) and the
10 Hz margin (20 %), and its cores are the only ones near saturation. Detection age ≤ 400 ms needs
a set time ≤ ~115 ms, about 9 Hz (M, T). In glass-to-glass the largest piece is delivery; RTSP
ingest cuts ~34 ms at p50, with p95 unchanged (93 vs 96 ms, M, T).

## 6. ×10 load, ×10 worse link

- **×10 objects in view.** From the busy-replay set time (9.8–11.3 sets/s, 88–102 ms, M, E), a
  tracker ×10 adds ~27 ms (A, linear): 115–129 ms, 7.7–8.7 Hz, and detection age ≈ 170 + 2 × 129 ≈
  430 ms. **Past the 10 Hz floor and the 400 ms bar: the tracking path breaks first**; core 0's
  overlay (~10 ms a frame, A) follows.
- **×10 viewers.** ~2.5 % of core 0 each (M, T) takes the empty-scene core 0 to ~0.9 mean, over 0.95 max (A,
  linear); 19 Mbit/s fits the Wi-Fi. **Core 0 breaks first**, as undetected stutter.
- **CPU contention on cores 1–3.** Three busy loops (the reproduced failure, §7) drop the detector
  to 2.3 sets/s and raise detection age to 1.4 s (M, T).
- **×10 worse link.** 9–11 Mbit/s still carries the video over 4×; one-way delay adds ~30–40 ms
  (A). Loss (unmeasured on this path) freezes the picture until the next IDR frame (≤ 1 s, D). A
  radio sized at A1's 20 Mbit/s, ×10 worse, is the video's own 2 Mbit/s: delay grows, the page
  shows "link degraded", and the device does not adapt.

## 7. Failures

Triggers and periods are configured in `EDGE__DEGRADATION__*` (D, Settings, E).

| Failure | Detected by | Degradation level / action | Operator sees | Back (M) |
|---|---|---|---|---|
| Detector overloaded or hot | served line < 5 Hz for 3 s | **L1**: fallback line n320, tracker kept | "reduced detector" | when n320's set time × 4.3 predicts n640 ≥ 7 Hz for 10 s; down in 3.2–6.4 s, up 10.1–15.4 s after the load (E) |
| Tracking process dies | process exit | **L2**: video without boxes, respawn after 1 s | "tracking down" | 2.55 s (E) |
| Camera lost | `rpicam-vid` exits or no frame for 0.5 s | **L3**: "CAMERA LOST" frame at 30 frames/s, restart every 2 s | that frame | killed 0.43–0.45 s, stalled 0.86–0.89 s (E) |
| `ffmpeg` dies | exit | video process restarts it, at most once a second | video stops, page reconnects | restart + join 0.7–1.05 s p95 (T) |
| Video process or MediaMTX dies | exit | systemd restart (`RestartSec=3`, D) | same | ≥ 3 s + join |
| Link degraded / down | browser: < 15 frames/s / no status for 2 s | none on the device | "link degraded" / "connection lost" | link back + join |
| Core 0 overloaded | not detected | none (0.29–0.36 headroom, empty scene, M) | stutter | — |
| Power cut or reboot | — | boot | nothing | video up 8.3 s after boot (E) |

**Reproduced failure** (M, [T](../../tuning/edge-tracking.md#reproduced-failure-a-cpu-hog-degradation-off-and-on)):
the test split replayed live with three busy loops on cores 1–3, ladder off vs on. The video held
30 frames/s; the ladder doubled the detector rate (2.3 → 4.9–5.3 sets/s) and cut detection age p95
from 1.40–1.42 to 1.20 s, but cost 0.7–1.0 HOTA points. Neither inferred threshold held: ~9 Hz is
needed, not 5, and n320 ran 6.3–6.9× faster than n640 by median, 2.2–2.4× by mean, not 4.3×.

**Left optimistic:** the loops spare core 0 (heat throttles every core); frames came from disk;
camera loss was a killed process, not a cable; link failures were not reproduced. Mounted upside
down, the Pi sat at 85.0 °C mean (87.0 max) and tracked at 9.99 Hz (M, T): mounting matters.

## 8. Node cost

| Item | Price |
|---|---|
| Raspberry Pi 5, 8 GB | $175 (D, [product brief, November 2026](https://pip-assets.raspberrypi.com/categories/892-raspberry-pi-5/documents/RP-008348-DS-10-raspberry-pi-5-product-brief.pdf)) |
| Camera Module 2 | ~$25 (A) |
| Active Cooler | ~$5 (A) |
| 32 GB microSD card | ~$10 (A) |
| **CAPEX per node** | **~$215** (A) |

Power was not measured. At ~7 W sustained (A), a month (730 h) is ≈ 5.1 kWh; the
5 V / 5 A input bounds it at 25 W (D), 18 kWh. At $0.30/kWh (A) that is $1.5–5.5 a month.

## 9. Decisions and open questions

- **ADR-001:** serve yolo26n@640 as NCNN FP16, free-running; yolo26n@320 is the fallback line.
- **ADR-002:** draw each track's last box into the frames; browser-drawn boxes (Way A+) is the
  upgrade.
- **ADR-003:** two processes split by core, because ncnn holds the GIL for a whole forward.

**Open.**
- **Degradation thresholds:** neither 5 Hz nor 4.3× holds (§7); remeasure, and decide whether L1
  is worth its HOTA cost.
- **Time-to-track** misses 1 s at p95 by 4.9 s: a detector question, not a latency one.
- **A busy live scene:** tracker rate, detection age and core 0 were measured near-empty.
- **Power:** needs a meter.
- **Thermal margin:** 77.7 °C max upright against the 80 °C throttle onset (D, T), room
  unrecorded.
- **Accuracy by class × object size** beyond small objects; ADR-001 A1 and A3, ADR-002 A1.
- **A real radio link:** bitrate ladder, tracks beside the video (not built).

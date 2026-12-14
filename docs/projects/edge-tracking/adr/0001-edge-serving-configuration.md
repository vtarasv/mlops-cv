# ADR-001. The edge device serves yolo26n at 640, NCNN FP16, free-running

Date: 2026-12-13   Status: accepted

Labels: (M) measured, (D) documented, (A) assumed.

## Context

The Raspberry Pi 5 tracks objects in a 1280×720, 30 fps camera feed on its CPU. Requirements:
tracks at ≥ 10 Hz, ≥ 2× the frame-to-tracks rate of the PyTorch baseline, HOTA/IDF1 within 2.0 of
it. Three cores run the tracking path. Core 0 runs the video path, 71 % busy with the real camera
(M).

## Options

Each option is a model line, served as NCNN FP16 with 3 threads. HOTA is on the VisDrone-VID
test split.

| Model line | Detector rate (M) | HOTA at 30 / 10 / 5 Hz (M) | Test mAP50-95 (M) |
|---|---|---|---|
| yolo26n@320 | 47.5 Hz | 25.3 / 23.2 / 20.2 | 10.1 |
| yolo26n@640 | 11.1 Hz; 10.47 Hz beside the camera path | 36.4 / 33.3 / 28.8 | 19.7 |
| yolo26s@320 | 20.0 Hz | 29.6 / 27.2 / 23.3 | 14.2 |
| yolo26s@640 | 4.6 Hz | 40.0 / 37.3 / 32.4 | 23.4 |

1. **yolo26s@640.** The most accurate line, but at 4.6 Hz it misses 10 Hz. At 5 Hz it scores
   below n@640 at 10 Hz, before counting stale boxes.
2. **yolo26n@640.** The only 640 line that meets 10 Hz live, with a margin of about 2 % once the
   tracker's ~2 ms is added (M).
3. **A 320 line.** Plenty of spare rate, but test mAP falls by half. Person and
   two-three-wheeler drop to 2–6 points at n@320 (M).
4. **INT8 for any line.** 0.93–1.17× the speed of FP16 and −1.5 to −2.3 HOTA (M).

## Decision

Option 2: yolo26n@640, NCNN FP16 (`ncnn-fp16-640`).
- The detector runs free on the newest frame, with no rate cap.
- The tracker thresholds stay as chosen at 30 Hz.
- The camera runs the IMX219's 1920×1080 centre-crop mode, set explicitly
  (`rpicam-vid --mode 1920:1080:10`).

The tracking path's rate is the operating point. If it measures slightly under 10 Hz end to end,
the 10 Hz floor gives way, not the line: n@640 at 7.5 Hz (31.5 HOTA, M) still beats s@320 at
15 Hz (28.3, M).

## Consequences

- \+ It is 3.41–4.01× faster than the PyTorch baseline, with ΔHOTA ≥ −0.27 for every line as
  served (M, whole test split on the Pi), so the 2× and −2.0 requirements hold.
- \+ The centre crop gives aerial targets, which are always far and small, about 1.7× more pixels
  than the full-view mode (D: sensor modes).
- − The crop sees about 59 % × 44 % of the sensor's field of view (D). The full-view binned mode
  (1640×1232) is the alternative when coverage matters more than range. In a real deployment, the
  lens sets the field of view.
- − The margin over 10 Hz is thin. Slow frames (10–20 % slower on 6–27 % of frames, M) and heat
  can push the rate under 10 Hz.
- − True FP32 is never served. It stays a row in the reported chain (PyTorch → NCNN FP32 → FP16)
  to separate the runtime's gain from the precision gain.
- `make edge-gate` records HOTA, IDF1, the frame-to-tracks rate and time-to-track without
  gating. The PyTorch comparison is repeated only when the served line changes.

## Assumptions

- A1. Thresholds chosen at 30 Hz on desktop detections stay right at about 10 Hz (A). Check:
  re-tune at the live rate and compare HOTA.
- A2. The room stays cool enough. The peak was 83 °C in a 20-minute run at an unrecorded room
  temperature (M). Check: a long run with the room temperature logged. Live: 77.7 °C max
  upright; mounted upside down, 85.0 °C mean (max 87.0) and throttled to 9.99 Hz (M). Room still unrecorded.
- A3. The crop helps small objects on real footage (A). The test split cannot show this. Check:
  record the same scene in both modes and compare the tracks.
- A4. n@640 keeps ≥ 10 Hz with the full application running (A). Check: the live run's
  frame-to-tracks rate. Live: 11.98 Hz at the thermal plateau on a near-empty scene (M); 9.8–11.3
  on a busy replay sequence (M). A busy live scene is unchecked.

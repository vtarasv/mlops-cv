# ADR-003. The live application is two processes, split by core

Date: 2026-12-13   Status: accepted

Labels: (M) measured, (D) documented, (A) assumed.

## Context

The Pi 5 has four cores (D). The video path reads 30 frames/s (D) from the camera or a replay
file and must never wait. The tracking path runs the detector and the tracker on the newest frame
at about 10 Hz (the requirement). Both are Python. ncnn's Python `forward` holds the GIL for the
whole forward: a second Python thread saw gaps of 51 ms p50 / 78 ms p99, one forward each (M,
desktop, n640 FP16). A frame lasts 33 ms.

## Options

1. **One process, two threads.** Every forward stalls the video thread for longer than a frame.
   `cv2.setNumThreads` is process-wide, so the video path's one OpenCV thread (22 % → 9 % of a
   core for the same work, M) and preprocessing's three can't both hold.
2. **Two processes, split by core.** The video process on core 0, the tracking process on cores
   1–3 with ncnn's 3 threads set before the model loads. In this split n640 runs at 11.3 Hz
   beside the encoder, against 7.8 Hz for the default 4 threads sharing all cores (M).

## Decision

Option 2. The video process pins itself to core 0 (`EDGE__VIDEO_CORES`), spawns the tracking
process and pins it to cores 1–3 (`EDGE__TRACKING_CORES`) at once, so its imports and model load
stay off core 0. Each process pins every one of its threads: threads started on import keep the
old mask otherwise.

- **Frames cross in one shared-memory slot** holding the newest frame, its index and stamp.
  The video process overwrites it every frame; the tracking process copies out the newest one
  when its previous frame is done. Older frames are dropped. A lock orders the bytes; the video
  process never waits on it and skips that frame's write instead.
- **The slot carries raw I420**, as the camera and replay files deliver it: half the bytes of
  BGR on core 0. The tracking process converts I420 → RGB on its own cores, timed in
  preprocessing.
- **Tracks come back over a pipe.** The video process keeps the newest set.
- **The video process respawns the tracking process** 1 s after it dies, with a fresh slot and
  pipe. Everything else is restarted by systemd (`mlops-cv-edge.service`).

## Consequences

- \+ A forward never stalls the video path: video and inference share no interpreter.
- \+ The tracking process can crash and come back while the video keeps running.
- − Core 0 copies every frame into the slot (1.4 MB at 1280×720).
- − A respawn reloads the model and starts a fresh tracker: track ids restart.
- − Live preprocessing converts from I420, the bench from BGR, so their preprocess timings differ
  slightly; inference, NMS and tracker are the same code. Live frames are I420 (chroma at a
  quarter of the pixels) and replay frames are resized from the JPEGs, so live detections can
  differ from the bench's on the same sequence.

## Assumptions

- A1. The slot copy fits in core 0's spare 29 % (A). Checked without the encoder: core 0 runs
  `rpicam-vid`, the reader and the slot copy at 16 % mean (M, 4 min, camera). With the encoder,
  overlay and page: 64 % mean, 71 % max (M, 5 min, camera).
- A2. A lock held by a process killed mid-copy costs only that slot (A, by construction): the
  respawn builds a new one, and the tracking process waits on the lock with a timeout, so it
  sees a killed video process and exits.

# ADR-002. Boxes are drawn into the video frames on the Pi

Date: 2026-12-13   Status: accepted

Labels: (M) measured, (D) documented, (A) assumed.

## Context

The operator watches one WebRTC stream from the Pi 5 and needs boxes and track ids on it. The
video path (core 0: frame reader, overlay, conversion, libx264, MediaMTX) never waits for the
tracking path (cores 1–3, ~10 Hz). The usual advice is to draw the overlay at the viewer, so the
video does not depend on the CV. Here, the model already runs in its own process: if that process
dies, the video continues without boxes.

## Options

1. **Draw into the frames before ffmpeg.** Costs ~1 ms per frame on core 0 (3 %, M). Core 0 is
   71 % busy with the real camera (M). Each frame and its boxes leave the Pi together, so nothing
   needs to match them up afterwards.
2. **Draw in the browser, on a canvas over the video, with track rows sent over SSE.** Each frame's
   timestamp must survive libx264, MediaMTX and WebRTC. MPEG-TS ingest drops absolute timestamps
   (D). RTSP ingest plus `requestVideoFrameCallback`'s `rtpTimestamp` might carry them (A,
   untested in this stack, Firefox support unchecked). Without matching, the newest tracks are
   drawn over whatever frame is on screen: boxes about 200 ms old over video delayed 75–93 ms
   (M, frame drawn → shown).

## Decision

Option 1. It works today with no untested link in the chain. The model's process boundary
already gives the "video without CV" level the browser option was meant to give.

## Consequences

- \+ Exact: the boxes on a frame are the ones the video process drew, and it logs which frames
  showed which tracks, so replay scores what the operator saw.
- \+ Any viewer and any recording shows the same picture.
- − The overlay can't be turned off per viewer, and recordings carry the boxes.
- − Boxes pass through libx264 at 2 Mbit/s and blur slightly. They are pixels, so there are no
  interactive tracks (clicking or hovering a track, or a track list).
- − When the link stalls, the boxes freeze with the video. Tracks sent separately could have kept
  updating.
- − Python stays in the video path. A failure of the video process stops the video until systemd
  restarts it (`RestartSec=3`, D) and the viewer rejoins (0.7–1.05 s p95, M).

**Upgrade path (Way A+):** one libcamera program sends the ISP's main stream to the encoder and a
small raw stream to the detector, and the browser draws the boxes. The video then has no Python in
its path and frees about 20–30 % of core 0 (M: reader 20 %). It needs option 2's frame matching to
be proven first.

## Assumptions

- A1. ~200 ms box lag is acceptable to an operator watching a moving aerial camera (A). Check:
  replay scored as seen. Predicting boxes forward with the tracker's velocity is the untested fix.
- A2. Core 0 keeps enough headroom for the overlay with many tracks (A). Partly checked: up to
  ~30 boxes on a replay sequence (no `rpicam-vid`, ~10 % of core 0 on the camera) at 65 % mean,
  73 % max (M). The camera with a busy scene is not measured.

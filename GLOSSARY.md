# Aerial object detection

A continuously trained detector for objects in drone video: it learns from VisDrone-VID, serves
the current best model over HTTP and a live stream, and watches whether live footage still looks
like what that model learned from. Alongside, it measures auto-labelers that label drone imagery
without being trained on it.

## Language

### Data

**Raw dataset**:
A VisDrone benchmark as downloaded, annotated in its ten raw categories: VisDrone-VID (drone
video already cut into numbered frames).
_Avoid_: source data, VisDrone (unqualified)

**Sequence**:
One continuous drone recording in VisDrone-VID, stored as numbered frames, or one link session
on the stream. It is the unit that is split, keyed, replayed and baselined.
_Avoid_: video, scene, clip (except for a demo clip)

**Frame**:
One still image of a sequence, addressed by its sequence and frame index.
_Avoid_: image (when the position in a sequence matters)

**Raw category**:
One of VisDrone's ten original object labels, such as pedestrian, van or awning-tricycle.
_Avoid_: class (that word is reserved for merged classes)

**Merged class**:
One of the three classes the detector predicts: `person`, `vehicle`, `two-three-wheeler`. Each
raw category maps to exactly one merged class or is dropped. The classes are imbalanced, and
`two-three-wheeler` is the rare one.
_Avoid_: category, label

**Ignored region**:
An area VisDrone marks as too crowded or too low-resolution to score. Its boxes are dropped, not
painted out.
_Avoid_: masked region

**Subset**:
The training-ready dataset built from the raw dataset by keeping every n-th frame of every
sequence and merging classes. Training, evaluation, profiling and optimization all read it.
_Avoid_: dataset (unqualified), small dataset

**Frame stride**:
The n in "keep every n-th frame". It thins out the near-duplicate consecutive frames of a video.
_Avoid_: sampling rate, step

**Split**:
One of `train`, `val`, `test`. `val` selects the best weights; `test` is held out and read only
by evaluation and optimization.
_Avoid_: fold, test-dev (the raw name of the test split)

**Manifest**:
The subset's row-per-frame inventory. Its hash is the subset's identity.

**Demo clip**:
One of three fixed test sequences, picked so that each features a different merged class. They
keep qualitative comparisons stable across experiments.
_Avoid_: demo video (that is the rendered output)

**Demo store**:
The full-frame-rate copy of the demo clips, with ground truth, kept inside the subset. After
ingestion it is the only source of footage for demo videos and the stream.
_Avoid_: demo data, raw frames

### Dataset pipelines

**Ingestion**:
The pipeline that turns VisDrone-VID into the subset and its demo store. It is the only step on
the detector's path that reads a raw dataset; labeling trials read it directly for the ignored
regions and the full clips.
_Avoid_: conversion, preprocessing

**Profiling**:
The pipeline that measures the subset (frame quality, box statistics, near-duplicates) and
produces the dataset profile and drift baseline.
_Avoid_: data validation (a separate pass/fail check)

**Dataset profile**:
The measured description of one subset: per-split and per-class distributions plus flagged frames.
_Avoid_: stats, quality report (that is just the flagged-frame part)

**Provenance stamp**:
The identity of a profile: the manifest hash plus the profiling parameters. A matching stamp
means the profile is current.
_Avoid_: checksum, cache key

**Data version**:
A dataset profile published to tracking under its provenance stamp. A training run names the
data version it learned from.
_Avoid_: dataset version, snapshot

**Drift baseline**:
Each training sequence's mean brightness, contrast and blur. Together these rows define what
"normal" footage looks like for a model.
_Avoid_: reference distribution, training stats

### Model lifecycle

**Continuous training**:
The scheduled or data-triggered loop that ensures the subset exists, profiles it, trains a
challenger, gates it, and optimizes and promotes it on a win.
_Avoid_: retraining, CT pipeline (as a synonym for the whole loop)

**New-data event**:
The signal that labeled data has been admitted to the dataset. It is the only data-driven
trigger for continuous training.
_Avoid_: data-changed webhook

**Model version**:
One registered set of trained weights, linked to the training run that produced it.
_Avoid_: model (when a specific version is meant), checkpoint

**Training run**:
The tracking run that produced a model version. Its test metrics and its record runs live there
too.
_Avoid_: experiment (in tracking, an experiment holds many runs)

**Model line**:
One model size at one input size within one deployment target, such as yolo26n at 640 on the edge.
Model versions are compared only within their line, and each line has its own champion.
_Avoid_: cell, candidate, edge candidate, configuration

**Champion**:
The model version that a model line's champion alias currently points at. A deployment target
serves and monitors the champions of the lines its serving configuration names. Each deployment
target has its own registered model, holding all its lines.
_Avoid_: production model, best model, latest model

**Challenger**:
A freshly trained model version under evaluation against its model line's champion.
_Avoid_: candidate, new model

**Gate**:
The pass/fail decision on a challenger: every gate floor must hold *and* the challenger must
beat its own model line's champion on the primary metric by the minimum improvement.
_Avoid_: quality check, validation

**Gate floor**:
An absolute lower bound on one test metric that a challenger must meet.
_Avoid_: threshold, minimum

**Primary metric**:
Test mAP50-95: the single number the champion/challenger comparison uses.
_Avoid_: score, accuracy

**Bootstrap win**:
A gate outcome when the challenger's model line has no champion yet: only the gate floors apply.
_Avoid_: first promotion, default pass

**Promotion**:
Pointing a model line's champion alias at a challenger of that line that passed the gate and is
servable.
_Avoid_: deploy, release

**Servable**:
A model version that has its deployment target's served variant published, at the imgsz it was
trained at. Only a servable model version can be promoted.
_Avoid_: deployable, ready

**Rollout**:
A service picking up a new champion. This happens only on restart, because every service
resolves the champion once at startup.
_Avoid_: hot reload, redeploy

**Serving configuration**:
What a deployment target serves: the model line it serves (plus any fallback line), the served
variant, and on the edge device the tracker settings and the detector rate. Changing it is a
setting and a restart, never a promotion.
_Avoid_: deployment, setup, profile

**Record run**:
A child of a training run that collects everything one later activity learned about that model
version. There is one record run per activity (optimization, drift monitoring).
_Avoid_: ledger, evidence run, sub-run

### Evaluation

**Demo video**:
A demo clip rendered with ground truth and the model's detections overlaid, for side-by-side
visual comparison.
_Avoid_: demo, visualization

**Error-analysis crop**:
A crop of one low-confidence true positive or one high-confidence false positive. Its job is to
show where the model is unsure or confidently wrong.
_Avoid_: failure sample, hard example

### Tuning

**Tuning grid**:
The fixed, staged list of trials, or of labeling trials. Each stage varies one or two factors
and carries its winner into the next.
_Avoid_: sweep, search space, hyperparameter search

**Trial**:
One training run of one tuning-grid point. It is compared on val and never registered as a
model version.
_Avoid_: experiment (that holds many runs), training run (that produces a model version)

**Zero-shot baseline**:
A COCO-pretrained model scored without training, its COCO classes mapped onto the merged
classes. It shows what fine-tuning adds.
_Avoid_: out-of-the-box model, pretrained baseline

**Third-party baseline**:
A VisDrone-trained checkpoint from outside this repo, scored on this repo's test split, its
classes mapped onto the merged classes. It shows how the tuned recipe compares with community
training on other VisDrone data.
_Avoid_: published model, VisDrone baseline (a published result is a number, not a model scored here)

**Noise floor**:
The spread of val mAP50-95 across seeds of one trial setup. The win margin is set above it.
_Avoid_: variance, seed noise

**Win margin**:
How far a trial must beat its stage's winner so far on val mAP50-95 to count as a win. It sits
above the noise floor, which is measured on one val sample with the data order held fixed. A
labeling trial has no noise floor; its win margin is on mAP50-95 too, or on HOTA for a tracker.
_Avoid_: threshold, tolerance

**Confirmation stage**:
The last stage of the tuning grid. It tries the settings found on one model size on the other
sizes, and each size keeps them only if they beat its own winner so far by the win margin.
_Avoid_: transfer stage, validation stage

**Production default**:
The model size, imgsz and detection head a deployment target trains and serves unless told
otherwise. The model is trained at the imgsz it is served at.
_Avoid_: production model, default model

**Detection head**:
Which of YOLO26's two heads produces the boxes: **one-to-one** (end2end, no NMS) or
**one-to-many** (NMS after). Evaluation scores the head that is served.
_Avoid_: end2end mode, NMS mode

**Evaluation-only arm**:
A different way of scoring a trial's weights, such as sliced inference or the other detection
head. It is recorded beside the trial and never picks a winner.
_Avoid_: variant (that is a serving variant), ablation

### Optimization and serving

**Serving variant**:
One way of running the same weights: a specific runtime, numeric precision and input resolution.
_Avoid_: rung, export, flavour

**Variant ladder**:
The ordered set of serving variants. Each step changes one factor, so each step's cost or gain
can be read on its own.
_Avoid_: benchmark matrix

**Deployment target**:
A platform a serving variant is built for: the GPU **server**, or the Raspberry Pi 5 **edge**
device.
_Avoid_: backend, host

**Device label**:
The name an edge device's readings are logged under, such as `pi5`. It names the hardware, not
the OS image it runs, so a reflashed device keeps its label.
_Avoid_: device name, hostname

**Edge image**:
The OS image the edge device boots, built for it rather than installed onto a stock OS.
_Avoid_: firmware, distro, rootfs

**Published graph**:
A model version's portable ONNX graph as published by optimization. Both the detection service
and the inference consumer serve the champion's.
_Avoid_: ONNX model, portable graph, exported model

**Engine fingerprint**:
A record of the hardware and compiler a compiled engine was built for. Anything that loads the
engine must match its own hardware against the fingerprint first.
_Avoid_: engine metadata

**Detection service**:
The HTTP service that answers one image with the champion's detections.
_Avoid_: API, inference server, model server

**Detection**:
One predicted box: a merged class, a confidence and a resolution-independent position.
_Avoid_: prediction, box (unqualified)

**Confidence floor**:
The minimum confidence for a detection to be reported. It has the same default on HTTP and on
the stream.
_Avoid_: confidence threshold, conf cutoff, operating point

**Max-F1 confidence**:
The confidence at which a model's class-mean F1 on a split peaks; the logged precision and recall
are read there. A candidate for the confidence floor, not the floor itself.
_Avoid_: operating point, optimal threshold, tuned floor

### Streaming

**Producer**:
The process that publishes frames onto the stream, from the demo store or a video link,
optionally with a synthetic shift.
_Avoid_: camera, publisher

**Video link**:
A drone's or UGV's live encoded video feed, received on the ground.
_Avoid_: stream (that is the bus), feed (unqualified)

**Link session**:
One unbroken reception of a video link; a gap starts a new one. It is that link's sequence.
_Avoid_: connection

**Inference consumer**:
The stream reader that runs the published graph on each frame and emits a detection event.
_Avoid_: GPU worker, detector

**Anomaly consumer**:
The stream reader that applies the anomaly rule to detection events and emits alerts.
_Avoid_: alerter, watcher

**Frame address**:
A frame's identity on the stream: its sequence plus its frame index. Duplicates from replays
share it.
_Avoid_: message id, offset

**Frame time**:
The time the producer published a frame. Windows on the stream run on frame time, not
processing time.
_Avoid_: wall-clock, event time

**Detection event**:
The stream's answer for one frame: its detections and which model version produced them.
_Avoid_: result, inference output

**Anomaly rule**:
An alert condition on detection events: the windowed mean count of one merged class within one
sequence crossing a set level.
_Avoid_: alert rule, threshold rule

**Alert**:
The message the anomaly consumer emits when an anomaly episode opens.
_Avoid_: anomaly, notification

**Episode**:
A stretch during which a condition holds. It fires once when the condition begins and re-arms
only after the condition clears. Both the anomaly rule and drift monitoring work in episodes.
_Avoid_: incident, event

**Synthetic shift**:
A photometric distortion the producer can apply on purpose to exercise drift monitoring.
**Malignant** shifts (defocus) break the champion's detections; **benign** shifts (brightness)
leave them intact.
_Avoid_: corruption, augmentation, simulated drift

### Drift monitoring

**Drift monitor**:
The model-free process that judges whether live frames still look like the champion's drift
baseline.
_Avoid_: drift detector, data monitor

**Window**:
A fixed, non-overlapping batch of sampled frames that the drift monitor judges as one unit.
_Avoid_: batch, bucket

**Drift score**:
How far a window's mean of one statistic sits from the drift baseline's spread of training
sequence means, measured in that spread's standard deviations.
_Avoid_: z-score, distance, drift value

**Bar**:
The drift score that counts as drifted for one statistic: the farthest any training sequence
itself reaches, times a margin. It is derived at startup and never configured.
_Avoid_: threshold, limit, cutoff

**Drifted window**:
A window in which any single statistic's drift score exceeds its bar.
_Avoid_: anomalous window, alarm

**Episode evidence**:
The record of a drift episode's opening window: the crossing scores, the frames the window
covered, and its evidence frames. It is stored on the champion's drift record run.
_Avoid_: drift report, incident log

**Evidence frames**:
A few of an episode's opening-window frames kept as images, so the footage outlives the stream.
_Avoid_: snapshots, thumbnails

**Prediction health**:
Detection-rate, confidence and class-share readings shown next to drift scores. They give
context for a drift alarm but never trigger one.
_Avoid_: model drift, output drift

### Auto-labeling

**Auto-labeler**:
A chain of pretrained, text-prompted models that labels frames it was never trained on with
boxes: an open-vocabulary detector, then a box filter. A tracker may link its boxes into tracks.
_Also_: auto-labeling pipeline

**Box filter**:
The auto-labeler's step after the open-vocabulary detector. It drops detections that are too
small, too large, too unsure or duplicated.
_Avoid_: post-processing, NMS (that is one of its rules)

**Auto-label**:
One object as the auto-labeler reports it: a merged class, a confidence and a box, and with a
tracker a track.
_Avoid_: detection (that is the detector's output), pseudo-label

**Key frame**:
A frame on which a video tracker's detector runs and objects not yet tracked start being tracked.

**Track**:
One object followed through a sequence under one id, from the frame where it starts to the frame
where it ends. Its auto-labels share that id.
_Avoid_: tracklet, trajectory

**Key-frame interval**:
The N in "every N-th frame is a key frame". It has nothing to do with frame stride, which thins
the subset.
_Avoid_: frame stride, detection stride

**Labeling config**:
The tuned settings of the auto-labeler for one raw dataset: the detector, its prompts and
thresholds, the box filter, and the tracker's settings. A box below its confidence floor starts
no track and refreshes none; every tracked box is an auto-label. The winning one is
`AutolabelSettings`' defaults.
_Avoid_: per-dataset parameters

**Labeling trial**:
One labeling config run on a subset split, or on the full clips behind it, and scored against
that split's ground truth under VisDrone's ignored-region rule. Nothing is trained.
_Avoid_: trial (that is a training run of the detector's tuning)

**Annotation editor**:
The self-hosted browser app where auto-labels are viewed against ground truth, and later
corrected.
_Avoid_: viewer, labeling tool

### Edge tracking

**Frame source**:
Where the edge device's frames come from: the live camera, or a sequence replayed from disk at its
own frame rate. Both feed the same pipeline.
_Avoid_: producer (that publishes onto the stream), input, feed

**Replay file**:
One test sequence stored as the camera would deliver it: raw frames at the camera's frame size,
with a record of the frame rate and the resize from the source frames. Read by the replay frame
source.
_Avoid_: clip (that is a demo clip), recording

**Tracks dump**:
Every frame of the test sequences, tracked on the device as fast as it can, with each frame's
tracks, logged on the model version's record run for the desktop to score.
_Avoid_: tracks file, tracking output

**Shown record**:
One line per frame the operator was shown: when it arrived, which processed frame's tracks were
drawn on it, those tracks, the model line that made them, and the degradation level. Scored as
the operator saw it.
_Avoid_: per-frame log, overlay dump

**Video path**:
The part of the edge pipeline that turns each frame from the frame source into the video the
operator watches. It never waits for the tracking path.
_Avoid_: stream (that is the bus), display pipeline

**Tracking path**:
The part of the edge pipeline that runs the detector and the tracker on the newest frame and
passes its tracks to the video path. Frames that arrive while it is busy are skipped.
_Avoid_: inference loop, detector thread

**Overlay**:
The newest tracks drawn over the video: each track's box, class and id. Drawn either into the
frames before encoding or by the browser over the playing video.
_Avoid_: annotation, HUD

**Operator page**:
The web page the operator opens on the edge device: the video, the overlay and the pipeline's
live figures.
_Avoid_: dashboard, viewer, UI

**IDR frame**:
An encoded frame a decoder can start from without any earlier frame. A viewer that joins the
video waits for the next one.
_Avoid_: keyframe, key frame (that is the auto-labeler's detector frame), I-frame

**IDR interval**:
The time between two IDR frames in the encoded video.
_Avoid_: key-frame interval (that is the auto-labeler's), GOP size

**Degradation ladder**:
The ordered degradation levels the edge device steps through as compute, the camera or the link
fail. Each level states what still works, a trigger down and a condition up.
_Avoid_: ladder (alone; that is the variant ladder), fallback modes

**Degradation level**:
One step of the degradation ladder: L0 normal, L1 reduced detector, L2 tracking down, L3 camera
lost.
_Avoid_: mode, rung, state

**Frame-to-tracks rate**:
How many frames per second the edge device turns into tracks, counted from a frame entering the
pipeline to its tracks leaving the tracker. It is the speed two pipelines are compared on.
_Avoid_: inference FPS, model FPS (those time the detector alone)

**Glass-to-glass latency**:
The time from the camera sensor's exposure of a frame to that frame's pixels on the operator's
screen.
_Avoid_: stream delay, lag

**Detection age**:
How old the frame behind the newest drawn boxes is when the operator sees them, counted from its
exposure. It exceeds glass-to-glass latency because the video does not wait for the detector.
_Avoid_: box delay, inference latency

**Time-to-track**:
The time from an object first being visible in the video to a box with its track id being drawn
on it.
_Avoid_: acquisition time, confirmation delay

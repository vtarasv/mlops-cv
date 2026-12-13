# ADR-002. Each model line has its own champion

Date: 2026-12-13   Status: accepted

Labels: (M) measured, (D) documented, (A) assumed.

## Context

Until now each deployment target had one champion alias. The gate promoted a challenger only if it
beat that champion on test mAP50-95. The edge champion was yolo26n@1280 (25.8, M). The line the
edge must serve, yolo26n@640 (19.7, M), can never beat it on mAP, because mAP does not count the
Pi's 10 Hz requirement. So no gate rule could promote n@640 without also letting worse models
through in other cases.

## Options

1. **A promotion override that skips the champion comparison, with a reason tag.** It works once,
   but a challenger from any other line can still replace the champion: one manual CT trigger at
   1280 would put a model on the Pi that misses 10 Hz.
2. **The gate fails a challenger from a different line.** This stops accidents, but a target is
   still left with one champion, so a fallback line can't keep its own.
3. **One champion per model line (model size + imgsz).** Versions are compared only within their
   line.

## Decision

Option 3, on both targets.
- Each line gets its own alias, `champion-<model>-<imgsz>`, in the target's registered model.
  `tracking/champion.py` builds the alias name.
- The gate reads the challenger's line from its training run and compares it only with that
  line's champion. A line with no champion yet gives a bootstrap win.
- The serving configuration in settings names the line each target serves, plus any fallback
  line. A CT run trains every line it names.

## Consequences

- \+ A comparison is never made across lines. Switching the served line is a setting change and a
  restart, never a promotion.
- \+ A fallback line (for example, n@320 for the degradation ladder) keeps a fresh champion of its
  own. It costs about 6 minutes per CT run (M).
- − The existing aliases move: the server to `champion-yolo26m-1280`, and edge v1 to
  `champion-yolo26n-1280`. The gate is re-run on edge v2–v5 so that each line gets its champion.
- − Anything that resolves a champion must name its line: serving, the consumers, the monitor and
  the Pi.

## Assumptions

- A1. MLflow accepts the alias names (A). Check: the alias golden test against a real registry.

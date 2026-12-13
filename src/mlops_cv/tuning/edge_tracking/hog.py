"""CPU hog for the reproduced failure: busy-looping processes pinned to cores 1-3.

Core 0 stays free for MediaMTX and the video process. Stop it by its PID (SIGTERM or Ctrl-C);
the spinners stop with it.

    python3 -m mlops_cv.tuning.edge_tracking.hog --spinners 3
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import signal
import sys

CORES = {1, 2, 3}


def spin() -> None:
    while True:
        pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Busy-loop on cores 1-3 until stopped.")
    p.add_argument("--spinners", type=int, default=3, help="busy processes, shared over cores 1-3")
    args = p.parse_args(argv)

    os.sched_setaffinity(0, CORES)  # the spinners inherit it
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # exit runs multiprocessing's cleanup
    spinners = [multiprocessing.Process(target=spin, daemon=True) for _ in range(args.spinners)]
    for s in spinners:
        s.start()
    print(f"hog {os.getpid()}: {args.spinners} spinners on cores {sorted(CORES)}", flush=True)
    for s in spinners:
        s.join()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU hog for the reproduced failure: busy-looping processes pinned to cores 1-3."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import signal
import sys

from mlops_cv.startup import StartupError, exits_on_startup_error

CORES = {1, 2, 3}  # core 0 runs MediaMTX and the video process


def spin() -> None:
    while True:
        pass


@exits_on_startup_error
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spinners", type=int, default=3, help="busy processes, shared over cores 1-3")
    args = p.parse_args(argv)

    try:
        os.sched_setaffinity(0, CORES)  # the spinners inherit it
    except OSError as exc:
        raise StartupError(f"cannot pin to cores {sorted(CORES)}: run it on the Pi 5") from exc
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

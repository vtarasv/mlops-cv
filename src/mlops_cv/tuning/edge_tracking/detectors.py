"""The harness's two detectors for `edge.tracker`: the PyTorch baseline and NCNN in true FP32."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mlops_cv.edge.runtime import NcnnDetector


class TorchDetector:
    """ultralytics ``best.pt`` in eager FP32 on the CPU, its one-to-many head's raw output."""

    def __init__(self, weights: Path, imgsz: int, num_threads: int) -> None:
        import cv2
        import torch
        from ultralytics.nn.tasks import load_checkpoint

        torch.set_num_threads(num_threads)
        cv2.setNumThreads(num_threads)  # ultralytics' import sets OpenCV's to 0
        model: Any
        model, _ = load_checkpoint(weights, device=torch.device("cpu"), fuse=False)
        model.end2end = False  # before fuse, as the predictor does: fusing drops one-to-many
        self.model = model.fuse(verbose=False).float().eval()
        self.imgsz = imgsz
        self._torch = torch

    def forward(self, tensor: np.ndarray) -> np.ndarray:
        """``(1, 3, imgsz, imgsz)`` -> ``(4 + nc, anchors)``, the NCNN graph's ``out0`` layout."""
        with self._torch.inference_mode():
            return self.model(self._torch.from_numpy(tensor))[0][0].numpy()


class TrueFp32Detector(NcnnDetector):
    """`NcnnDetector` with ncnn's three FP16 options off, so it stores and computes in FP32."""

    def __init__(self, model_dir: Path, imgsz: int, num_threads: int) -> None:
        import ncnn

        self.imgsz = imgsz
        self.net = ncnn.Net()  # type: ignore[attr-defined]
        opt = self.net.opt
        opt.use_vulkan_compute = False
        opt.num_threads = num_threads  # before loading, as in NcnnDetector
        opt.use_fp16_storage = opt.use_fp16_packed = opt.use_fp16_arithmetic = False
        param = next(model_dir.glob("*.param"))
        self.net.load_param(str(param))
        self.net.load_model(str(param.with_suffix(".bin")))
        self._input = self.net.input_names()[0]
        (self._output,) = self.net.output_names()
        self._mat = ncnn.Mat  # type: ignore[attr-defined]

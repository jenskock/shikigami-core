"""Detectors on the low-res stream. Output is resolution-independent (normalized boxes).

- ``YuNetDetector``: OpenCV ``FaceDetectorYN`` (YuNet ONNX) — robust faces + 5 landmarks
  (the landmarks feed face recognition later). Needs ``make setup-vision``.
- ``HaarDetector``: the old OpenCV Haar cascades — fallback for faces, and cat faces
  when the object detector is off.
- ``NanoDetDetector``: NanoDet-Plus (OpenCV Zoo, COCO, 80 classes) — people, pets and
  household things. Heavier than YuNet, so ``perception.objects`` runs it in its own,
  slower thread. Needs ``make setup-vision``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

YUNET_FILE = "face_detection_yunet_2023mar.onnx"
NANODET_FILE = "object_detection_nanodet_2022nov.onnx"

# COCO class names in model order (NanoDet-Plus, OpenCV Zoo).
COCO_LABELS = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)  # fmt: skip


@dataclass(frozen=True)
class Detection:
    """A box in normalized frame coords (0..1, origin top-left)."""

    label: str
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    landmarks: tuple[tuple[float, float], ...] | None = None  # normalized (x, y) points

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def area(self) -> float:
        return self.w * self.h


class Detector(Protocol):
    name: str

    def detect(self, bgr: Any) -> list[Detection]: ...


class YuNetDetector:
    name = "yunet"

    def __init__(self, model_path: str | Path, score: float = 0.7) -> None:
        import cv2

        self._cv2 = cv2
        self._model = str(model_path)
        self._score = score
        self._size: tuple[int, int] | None = None
        self._net = cv2.FaceDetectorYN.create(self._model, "", (320, 240), score, 0.3, 50)

    def detect(self, bgr: Any) -> list[Detection]:
        h, w = bgr.shape[:2]
        if self._size != (w, h):
            self._net.setInputSize((w, h))
            self._size = (w, h)
        _, faces = self._net.detect(bgr)
        if faces is None:
            return []
        out: list[Detection] = []
        for f in faces:
            x, y, bw, bh = (float(v) for v in f[:4])
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(w), x + bw), min(float(h), y + bh)
            if x1 <= x0 or y1 <= y0:
                continue
            lms = tuple((float(f[4 + 2 * i]) / w, float(f[5 + 2 * i]) / h) for i in range(5))
            out.append(
                Detection(
                    "face",
                    x0 / w,
                    y0 / h,
                    (x1 - x0) / w,
                    (y1 - y0) / h,
                    score=float(f[14]),
                    landmarks=lms,
                )
            )
        return out


class NanoDetDetector:
    """NanoDet-Plus m-416 via ``cv2.dnn``. Letterboxes to 416x416, decodes the GFL
    distance bins per stride (8/16/32, scores already sigmoid), class-aware NMS."""

    name = "nanodet"
    SIZE = 416
    STRIDES = (8, 16, 32)
    REG_BINS = 8
    MEAN = (103.53, 116.28, 123.675)  # BGR
    STD = (57.375, 57.12, 58.395)

    def __init__(
        self,
        model_path: str | Path,
        score: float = 0.5,
        labels: tuple[str, ...] | None = None,  # None = all COCO classes
        nms: float = 0.6,
    ) -> None:
        import cv2
        import numpy as np

        self._cv2, self._np = cv2, np
        self._net = cv2.dnn.readNet(str(model_path))
        self._outs = self._net.getUnconnectedOutLayersNames()
        self._score = score
        self._nms = nms
        self._allowed = None if not labels else {COCO_LABELS.index(n) for n in labels}
        self._mean = np.array(self.MEAN, np.float32)
        self._std = np.array(self.STD, np.float32)
        self._bins = np.arange(self.REG_BINS, dtype=np.float32)
        self._grids = []
        for stride in self.STRIDES:
            g = self.SIZE // stride
            ys, xs = np.mgrid[0:g, 0:g]
            self._grids.append((xs.ravel() * stride, ys.ravel() * stride))

    def detect(self, bgr: Any) -> list[Detection]:
        cv2, np = self._cv2, self._np
        h, w = bgr.shape[:2]
        r = self.SIZE / max(h, w)
        nw, nh = max(1, round(w * r)), max(1, round(h * r))
        canvas = np.zeros((self.SIZE, self.SIZE, 3), np.float32)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = (canvas - self._mean) / self._std
        self._net.setInput(cv2.dnn.blobFromImage(canvas))
        outs = self._net.forward(self._outs)
        boxes, scores, ids = [], [], []
        for i, stride in enumerate(self.STRIDES):
            cls, reg = outs[2 * i][0], outs[2 * i + 1][0]
            cid, sc = cls.argmax(1), cls.max(1)
            keep = sc >= self._score
            if self._allowed is not None:
                keep &= np.isin(cid, list(self._allowed))
            if not keep.any():
                continue
            d = reg[keep].reshape(-1, 4, self.REG_BINS)
            d = np.exp(d - d.max(-1, keepdims=True))
            dist = (d / d.sum(-1, keepdims=True)) @ self._bins * stride
            cx, cy = self._grids[i][0][keep], self._grids[i][1][keep]
            x0, y0 = cx - dist[:, 0], cy - dist[:, 1]
            boxes.append(np.stack([x0, y0, dist[:, 0] + dist[:, 2], dist[:, 1] + dist[:, 3]], 1))
            scores.append(sc[keep])
            ids.append(cid[keep])
        if not boxes:
            return []
        b, s, c = np.concatenate(boxes), np.concatenate(scores), np.concatenate(ids)
        keep_idx = cv2.dnn.NMSBoxesBatched(
            b.tolist(), s.tolist(), c.tolist(), self._score, self._nms
        )
        out: list[Detection] = []
        for k in np.array(keep_idx, dtype=int).ravel():
            x0, y0, bw, bh = (float(v) / r for v in b[k])
            x1, y1 = min(float(w), x0 + bw), min(float(h), y0 + bh)
            x0, y0 = max(0.0, x0), max(0.0, y0)
            if x1 <= x0 or y1 <= y0:
                continue
            out.append(
                Detection(
                    COCO_LABELS[int(c[k])],
                    x0 / w,
                    y0 / h,
                    (x1 - x0) / w,
                    (y1 - y0) / h,
                    score=float(s[k]),
                )
            )
        return out


def build_object_detector(
    cfg, models_root: Path, log: logging.Logger | None = None
) -> NanoDetDetector | None:
    """From ``PerceptionConfig``; None when off or the model is missing."""
    log = log or logging.getLogger("shikigami.perception")
    if not cfg.objects:
        return None
    model = models_root / cfg.models_dir / NANODET_FILE
    if not model.is_file():
        log.warning("object model missing (%s) — run `make setup-vision`", model)
        return None
    unknown = [n for n in cfg.objects_labels if n not in COCO_LABELS]
    if unknown:
        log.warning("perception.objects_labels: not COCO classes, ignored: %s", unknown)
    labels = tuple(n for n in cfg.objects_labels if n in COCO_LABELS) or None
    try:
        return NanoDetDetector(model, score=cfg.objects_score, labels=labels)
    except Exception as exc:
        log.warning("NanoDet failed to load (%s) — no object detection", exc)
        return None


class HaarDetector:
    name = "haar"

    def __init__(self, labels: tuple[str, ...] = ("face", "cat")) -> None:
        from .face import FaceDetector

        self._inner = FaceDetector(labels)
        self.labels = labels

    def detect(self, bgr: Any) -> list[Detection]:
        h, w = bgr.shape[:2]
        return [
            Detection(label, x / w, y / h, bw / w, bh / h)
            for label, x, y, bw, bh in self._inner.detect_all(bgr)
        ]


class CompositeDetector:
    def __init__(self, parts: list[Detector]) -> None:
        self.parts = parts
        self.name = "+".join(p.name for p in parts) or "none"

    def detect(self, bgr: Any) -> list[Detection]:
        out: list[Detection] = []
        for p in self.parts:
            out.extend(p.detect(bgr))
        return out


def build_detector(
    cfg, models_root: Path, log: logging.Logger | None = None, haar_cats: bool | None = None
) -> CompositeDetector:
    """From ``PerceptionConfig``. YuNet if requested and present, else Haar faces.

    ``haar_cats``: Haar cat faces; default ``cfg.cats``. Pass False when the object
    detector runs, which finds whole cats far more reliably."""
    log = log or logging.getLogger("shikigami.perception")
    parts: list[Detector] = []
    haar_labels: list[str] = []
    if cfg.face_detector == "yunet":
        model = models_root / cfg.models_dir / YUNET_FILE
        if model.is_file():
            try:
                parts.append(YuNetDetector(model, score=cfg.face_score))
            except Exception as exc:
                log.warning("YuNet failed to load (%s) — falling back to Haar faces", exc)
                haar_labels.append("face")
        else:
            log.warning("YuNet model missing (%s) — run `make setup-vision`; using Haar", model)
            haar_labels.append("face")
    else:
        haar_labels.append("face")
    if cfg.cats if haar_cats is None else haar_cats:
        haar_labels.append("cat")
    if haar_labels:
        parts.append(HaarDetector(tuple(haar_labels)))
    return CompositeDetector(parts)

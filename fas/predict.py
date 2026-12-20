"""Face detection, scoring and session decision with a trained checkpoint (used by demo.py and infer.py)."""
import os
import shutil
import tempfile

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import roi as R
from .data import build_transforms
from .sources import IMAGE_EXT
from .train import load_checkpoint

ROI_LABELS = {"face": "Khuôn mặt", "eyes": "Vùng mắt", "mouth": "Vùng miệng", "jaw": "Cằm / cổ"}
MAX_FACES = 3
# Smaller faces (eyes closer than this, in pixels) are too blurry to judge reliably.
MIN_EYE_DIST_DECIDE = 80
UNSURE_BAND = 0.10
CAMERA_SIZE = (1280, 720)
SESSION_FRAMES = 8
SESSION_FARS = (0.01, 0.05)
# ROI conflict: the whole face looks fake but every region looks real, or the reverse.
CONFLICT_HIGH, CONFLICT_LOW = 0.9, 0.2
CONFLICT_SHARE = 0.5


def roi_conflict(roi):
    others = [v for k, v in roi.items() if k != "face"]
    if "face" not in roi or not others:
        return False
    f = roi["face"]
    return bool((f > CONFLICT_HIGH and max(others) < CONFLICT_LOW) or (f < CONFLICT_LOW and min(others) > CONFLICT_HIGH))


def eye_distance(landmarks):
    return float(np.linalg.norm(landmarks[0] - landmarks[1]))


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


class FaceTracker:
    class Track:
        def __init__(self, tid, box, now):
            self.id, self.box, self.last_seen = tid, box, now
            self.scores, self.rois = [], []
            self.last_scored = 0.0

    def __init__(self, min_iou=0.3, forget_s=1.0):
        self.min_iou, self.forget_s = min_iou, forget_s
        self.tracks, self._next = {}, 1

    def update(self, faces, now):
        free, out = set(self.tracks), []
        for face in faces:
            best = max(free, key=lambda t: iou(face[0], self.tracks[t].box), default=None)
            if best is None or iou(face[0], self.tracks[best].box) < self.min_iou:
                best, self._next = self._next, self._next + 1
                self.tracks[best] = self.Track(best, face[0], now)
            else:
                free.discard(best)
            self.tracks[best].box, self.tracks[best].last_seen = face[0], now
            out.append((best, face))
        for t in [t for t, tr in self.tracks.items() if now - tr.last_seen > self.forget_s]:
            del self.tracks[t]
        return out


def imread(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)


class VideoSource:
    def __init__(self, src, camera_size=CAMERA_SIZE):
        self._tmp = None
        if isinstance(src, str) and not src.isascii():
            self._tmp = tempfile.mkdtemp()
            dst = os.path.join(self._tmp, "clip" + os.path.splitext(src)[1])
            shutil.copyfile(src, dst)
            src = dst
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and os.name == "nt" \
            else cv2.VideoCapture(src)
        if isinstance(src, int) and camera_size:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_size[1])
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self):
        self.cap.release()
        if self._tmp:
            shutil.rmtree(self._tmp, ignore_errors=True)


def read_frames(path, k):
    if path.lower().endswith(IMAGE_EXT):
        img = imread(path)
        return [] if img is None else [img]
    if path.isascii():
        return R.sample_video_frames(path, k)
    with tempfile.TemporaryDirectory() as d:  # OpenCV cannot open non-ASCII paths on Windows
        tmp = os.path.join(d, "clip" + os.path.splitext(path)[1])
        shutil.copyfile(path, tmp)
        return R.sample_video_frames(tmp, k)


class SpoofDetector:
    def __init__(self, ckpt, score="fused", op="eer", threshold=None, device=None, far=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.cfg, thresholds = load_checkpoint(ckpt, self.device)
        self.score = score if len(self.cfg.rois) > 1 else "fused"
        self.far = far
        self.session = thresholds.get("fused", {}).get(f"session_far{far:g}") if far else None
        if far and self.session is None:
            raise ValueError(f"no session rule for FAR {far:g} in {ckpt}; run tools/calibrate.py")
        if threshold is None:
            if op not in thresholds.get(self.score, {}):
                raise ValueError(f"no calibrated '{self.score}/{op}' threshold in {ckpt}; "
                                 f"run tools/calibrate.py or pass a threshold")
            threshold = thresholds[self.score][op]
        self.threshold, self.op = float(threshold), op
        self.tf = build_transforms(self.cfg.rois, self.cfg.face_size, train=False)
        run_dir = os.path.dirname(os.path.abspath(ckpt))
        self.detector = R.load_detector(os.path.dirname(run_dir))
        self.test_report = self._test_report(run_dir)
        self.session_report = self._session_report(run_dir)

    def _session_report(self, run_dir):
        path = os.path.join(run_dir, "session.csv")
        if self.session is None or not os.path.exists(path):
            return None
        m = pd.read_csv(path)
        m = m[(m.split == "test") & (m.domain == "all") & np.isclose(m.far_target, self.far)]
        return None if m.empty else m.iloc[0].to_dict()

    def _test_report(self, run_dir):
        path = os.path.join(run_dir, "metrics_all.csv")
        if not os.path.exists(path):
            return None
        m = pd.read_csv(path)
        m = m[(m.split == "test") & (m.score == self.score) & (m.op == self.op)]
        if "domain" in m:
            m = m[m.domain == "all"]
        out = {}
        for _, r in m.iterrows():
            n = r.n_live + r.n_spoof
            out[r.level] = {"accuracy": 1 - (r.APCER * r.n_spoof + r.BPCER * r.n_live) / n,
                            "balanced_accuracy": 1 - r.ACER, "APCER": r.APCER, "BPCER": r.BPCER,
                            "AUC": r.AUC, "n_live": int(r.n_live), "n_spoof": int(r.n_spoof)}
        return out

    def find_face(self, frame):
        faces = self.find_faces(frame, 1)
        return faces[0] if faces else None

    def find_faces(self, frame, max_faces=MAX_FACES):
        return [(box, pts, eye_distance(pts) >= MIN_EYE_DIST_DECIDE)
                for box, pts, _ in R.detect_faces(self.detector, frame)[:max_faces]]

    @torch.no_grad()
    def score_faces(self, frames, landmarks):
        batch = {r: [] for r in self.cfg.rois}
        for frame, pts in zip(frames, landmarks):
            crops = R.crop_rois(frame, pts)
            for r in self.cfg.rois:
                batch[r].append(self.tf[r](Image.fromarray(cv2.cvtColor(crops[r], cv2.COLOR_BGR2RGB))))
        out = self.model({r: torch.stack(v).to(self.device) for r, v in batch.items()})
        fused = torch.sigmoid(out["spoof"].float()).cpu().numpy()
        rois = torch.sigmoid(out["roi"].float()).cpu().numpy()
        p = fused if self.score == "fused" else rois.mean(axis=1)
        roi_probs = [dict(zip(self.cfg.rois, r)) for r in rois] if len(self.cfg.rois) > 1 else [{}] * len(p)
        return p, roi_probs

    def score_media(self, frames):
        found = [(f, face[1]) for f in frames if (face := self.find_face(f)) is not None and face[2]]
        if not found:
            return None
        return self.score_faces(*zip(*found))

    def is_spoof(self, p):
        return p >= self.threshold

    def decide(self, p):
        if p >= self.threshold + UNSURE_BAND:
            return "spoof"
        if p < self.threshold - UNSURE_BAND:
            return "live"
        return "unsure"

    def decide_session(self, scores, rois, n_needed=SESSION_FRAMES):
        """Verdict from the scored frames: live if a share >= q of them is below t; "unsure" if most frames conflict."""
        t, q = self.session["t"], self.session["q"]
        conflict = [roi_conflict(r) for r in rois] if rois else [False] * len(scores)
        live = sum(1 for p, c in zip(scores, conflict) if p < t and not c)
        n, nc = len(scores), sum(conflict)
        need = int(np.ceil(q * n - 1e-9))
        info = {"n": n, "live": live, "need": need, "conflicts": nc, "t": t, "q": q}
        if n < n_needed:
            return None, info
        if live >= need:
            return "live", info
        return ("unsure" if nc >= CONFLICT_SHARE * n else "spoof"), info

    def certainty(self, p):
        t = self.threshold
        return float((p - t) / (1 - t) if p >= t else (t - p) / t)

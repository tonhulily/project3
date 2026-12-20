"""Prepare the Zalo AI 2022 liveness data: same ROI crops as `prepare`, videos grouped by person."""
import os
import urllib.request
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from . import roi as R
from .prepare import _meta, _save
from .sources import ATTACK_TO_ID

DOMAIN = "zalo"
REPO = "zalo-ai-2022-liveness"
SFACE_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_recognition_sface/face_recognition_sface_2021dec.onnx")
SAME_PERSON = 0.30
_det = _rec = None


def load_recognizer(cache_dir="."):
    path = os.path.join(cache_dir, os.path.basename(SFACE_URL))
    if not os.path.exists(path):
        urllib.request.urlretrieve(SFACE_URL, path)
    return cv2.FaceRecognizerSF.create(path, "")


def _init(cache_dir):
    global _det, _rec
    cv2.setNumThreads(1)
    _det, _rec = R.load_detector(cache_dir), load_recognizer(cache_dir)


def _video(job):
    path, fname, live, k, out_dir = job
    try:
        frames = R.sample_video_frames(path, k)
    except Exception as e:
        print(f"skip {fname}: {e!r}")
        return [], None
    attack = "live" if live else "zalo_spoof"
    meta = _meta(DOMAIN, REPO, fname, attack, None, "video", f"{REPO}/{fname}")
    meta["label"], meta["attack_id"] = int(not live), ATTACK_TO_ID["live"] if live else -1
    rows, emb = [], []
    for j, frame in enumerate(frames):
        face = R.detect_largest_face(_det, frame)
        if face is None or not R.large_enough(face[1]):
            continue
        rois = R.crop_rois(frame, face[1])
        if rois is None:
            continue
        sid = f"{meta['video_id']}_{j:02d}"
        _save(out_dir, sid, rois)
        rows.append({**meta, "sample_id": sid, "frame": j})
        box, pts, score = face
        raw = np.concatenate([box, pts.reshape(-1), [score]]).astype(np.float32)[None]
        e = _rec.feature(_rec.alignCrop(frame, raw)).reshape(-1)
        emb.append(e / (np.linalg.norm(e) + 1e-9))
    return rows, (np.mean(emb, 0) if emb else None)


def group_people(emb, threshold=SAME_PERSON):
    """Cluster videos by face embedding, because the dataset has no person ids."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return fcluster(linkage(pdist(x, "cosine"), "average"), 1 - threshold, "distance") - 1


def prepare_zalo(root, out_dir, frames=8, workers=4, cache_dir="/tmp", threshold=SAME_PERSON):
    os.makedirs(os.path.join(out_dir, "rois"), exist_ok=True)
    lab = pd.read_csv(os.path.join(root, "label.csv"))
    jobs = [(os.path.join(root, "videos", r.fname), r.fname, int(r.liveness_score) == 1, frames, out_dir)
            for r in lab.itertuples()]
    load_recognizer(cache_dir), R.load_detector(cache_dir)
    with Pool(workers, initializer=_init, initargs=(cache_dir,)) as pool:
        res = pool.map(_video, jobs, chunksize=4)
    keep = [(rows, e) for rows, e in res if rows and e is not None]
    print(f"{len(keep)}/{len(jobs)} videos with a usable face ({len(jobs) - len(keep)} skipped)")
    people = group_people(np.stack([e for _, e in keep]), threshold)
    out = []
    for (rows, _), p in zip(keep, people):
        out += [{**r, "subject": f"zalo:person{p}"} for r in rows]
    return out

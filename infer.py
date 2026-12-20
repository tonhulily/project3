"""Score an image or a video from the command line.

    python infer.py --input clip.mp4 --ckpt results/<run>/best.pt
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))

import numpy as np  # noqa: E402

from fas.predict import SpoofDetector, read_frames  # noqa: E402

DEFAULT_CKPT = os.path.join(ROOT, "results", "multiroi_split2", "best.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--score", choices=("fused", "roi_mean"), default="fused")
    ap.add_argument("--op", choices=("eer", "apcer1", "apcer5"), default="eer")
    ap.add_argument("--threshold", type=float, help="overrides the calibrated threshold")
    a = ap.parse_args()

    det = SpoofDetector(a.ckpt, a.score, a.op, a.threshold)
    res = det.score_media(read_frames(a.input, a.frames))
    if res is None:
        print(json.dumps({"input": a.input, "error": "no face detected"}))
        return
    p, rois = res
    prob = float(np.mean(p))
    out = {"input": a.input, "score": det.score, "operating_point": a.op if a.threshold is None else "manual",
           "spoof_prob": round(prob, 4), "threshold": round(det.threshold, 4),
           "decision": det.decide(prob), "frames_scored": len(p)}
    if rois[0]:
        out["roi_spoof_prob"] = {r: round(float(np.mean([x[r] for x in rois])), 4) for r in rois[0]}
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

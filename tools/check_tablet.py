"""Compare the exported tablet model (fp32 and simulated fp16) with PyTorch on test images/videos.

    python tools/check_tablet.py
"""
import copy
import json
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))

from fas import roi as R  # noqa: E402
from fas.data import build_transforms  # noqa: E402
from fas.predict import SpoofDetector, read_frames  # noqa: E402
from fas.prepare import download  # noqa: E402
from tools.export_mobile import Encoder, Head, position_embedding  # noqa: E402

ASSETS = os.path.join(ROOT, "android_tablet", "app", "src", "main", "assets")
CFG = json.load(open(os.path.join(ASSETS, "model_config.json"), encoding="utf-8"))


def media():
    te = pd.read_csv(os.path.join(ROOT, "results", "multiroi_split2", "test_predictions.csv"))
    te = te[te.repo != "UniqueData/anti-spoofing_Real"]
    per = te.groupby(["repo", "path", "attack", "kind"]).size().reset_index()
    pick = pd.concat([per[(per.attack == a) & (per.kind == k)].head(1) for a in per.attack.unique() for k in ("video", "image")])
    pick = pd.concat([pick, per[(per.attack == "live") & (per.kind == "video")].head(3)]).drop_duplicates("path")
    d = os.path.join(ROOT, ".tmp_mobile")
    return [(r.attack, r.kind, p) for r in pick.itertuples() if (p := download(r.repo, r.path, d))]


def main():
    so = ort.SessionOptions()
    so.log_severity_level = 3
    enc_sess = {k: ort.InferenceSession(os.path.join(ASSETS, f), so) for k, f in CFG["encoders"].items()}
    head_sess = ort.InferenceSession(os.path.join(ASSETS, "head.onnx"), so)
    pos = {r: np.fromfile(os.path.join(ASSETS, f"pos_{r}.bin"), "<f4").reshape(1, -1, 768) for r in CFG["rois"]}

    det = SpoofDetector(os.path.join(ROOT, CFG["checkpoint"]), far=CFG["session"]["far_target"])
    enc16 = Encoder(copy.deepcopy(det.model)).eval().half()
    head32 = Head(det.model).eval()
    pos16 = {r: torch.from_numpy(pos[r]).half() for r in CFG["rois"]}
    tf = build_transforms(det.cfg.rois, det.cfg.face_size, train=False)
    mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    rule = CFG["session"]
    assert (rule["t"], rule["q"]) == (det.session["t"], det.session["q"]), "config and checkpoint rules differ"

    def decide(scores, rois):
        return det.decide_session(scores, rois, n_needed=1)[0] if scores else "no face"

    def probs(out):
        return dict(zip(CFG["rois"], map(float, out)))

    rows, frame_b, frame_c = [], [], []
    for attack, kind, path in media():
        a, b, c = [], [], []
        ra, rb, rc = [], [], []
        for frame in read_frames(path, 8):
            face = det.find_face(frame)
            if face is None or not face[2]:
                continue
            crops = R.crop_rois(frame, face[1])
            x = {r: tf[r](cv2.cvtColor(crops[r], cv2.COLOR_BGR2RGB)) for r in det.cfg.rois}
            with torch.no_grad():
                out = det.model({r: v[None] for r, v in x.items()})
                a.append(float(torch.sigmoid(out["spoof"])[0]))
                ra.append(probs(torch.sigmoid(out["roi"])[0]))
            raw = {r: (v * std + mean)[None] for r, v in x.items()}
            tok = np.stack([enc_sess[f"{v.shape[2]}x{v.shape[3]}"].run(None, {"x": v.numpy(), "pos": pos[r]})[0][0]
                            for r, v in raw.items()])[None]
            sb, qb = head_sess.run(["spoof", "rois"], {"tokens": tok})
            b.append(float(sb[0]))
            rb.append(probs(qb[0]))
            with torch.no_grad():
                t16 = torch.stack([enc16(v.half(), pos16[r]).float() for r, v in raw.items()], 1)
                sc, qc = head32(t16)
                c.append(float(sc[0]))
                rc.append(probs(qc[0]))
            frame_b.append(abs(b[-1] - a[-1]))
            frame_c.append(abs(c[-1] - a[-1]))
        m = [np.mean(v) if v else np.nan for v in (a, b, c)]
        da, db, dc = decide(a, ra), decide(b, rb), decide(c, rc)
        rows.append(dict(kind=kind, attack=attack, file=os.path.basename(path)[:22], frames=len(a),
                         A_torch=m[0], B_static=m[1], C_fp16=m[2], verdict=da, same_B=db == da,
                         same_C=dc == da))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(f"\n== tablet graphs, session rule t={rule['t']:.3f}, q={rule['q']} ==")
    print(t.round(4).to_string(index=False))
    print(f"|B_static - A_torch| per frame: median {np.median(frame_b):.2e}, max {np.max(frame_b):.2e}")
    print(f"|C_fp16   - A_torch| per frame: median {np.median(frame_c):.4f}, p95 {np.quantile(frame_c, .95):.4f}, "
          f"max {np.max(frame_c):.4f}")
    print(f"same decision as PyTorch: B {t.same_B.sum()}/{len(t)}, C {t.same_C.sum()}/{len(t)}")


if __name__ == "__main__":
    main()

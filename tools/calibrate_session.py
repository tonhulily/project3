"""Check and calibrate the session rule on videos recorded with your own camera.

    python tools/calibrate_session.py REC --ckpt results/<run>/best.pt

REC holds live/<person>/*.mp4 and attack/<kind>/*.mp4.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))

from fas import metrics as M  # noqa: E402
from fas.predict import SpoofDetector, read_frames  # noqa: E402

VIDEO = (".mp4", ".mov", ".avi", ".mkv", ".webm")


def score(rec, det, frames, cache):
    if os.path.exists(cache):
        return pd.read_csv(cache)
    rows = []
    for label, cls in ((0, "live"), (1, "attack")):
        for path in sorted(glob.glob(os.path.join(rec, cls, "**", "*"), recursive=True)):
            if not path.lower().endswith(VIDEO):
                continue
            group = os.path.relpath(os.path.dirname(path), os.path.join(rec, cls)).replace(os.sep, "/")
            used = 0
            for j, f in enumerate(read_frames(path, frames)):
                face = det.find_face(f)
                if face is None or not face[2]:
                    continue
                p, _ = det.score_faces([f], [face[1]])
                rows.append(dict(video_id=os.path.relpath(path, rec), group=f"{cls}/{group}", label=label,
                                 frame=j, score=float(p[0])))
                used += 1
            print(f"{cls}/{group}/{os.path.basename(path)}: {used}/{frames} frames scored", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(cache, index=False)
    return d


def show(name, r):
    print(f"{name}: FAR {r['attack_accepted']}/{r['n_attack']} = {r['FAR']:.1%}, "
          f"FRR {r['live_rejected']}/{r['n_live']} = {r['FRR']:.1%}, "
          f"attack frames scored live {r['attack_frames_live']:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--far", type=float, default=0.01)
    ap.add_argument("--frames", type=int, default=10, help="frames per check, as in the app")
    a = ap.parse_args()
    det = SpoofDetector(a.ckpt)
    d = score(a.rec, det, a.frames, os.path.join(a.rec, "session_scores.csv"))
    print(f"\n{d.video_id.nunique()} videos with a usable face: "
          f"{d[d.label == 0].video_id.nunique()} live, {d[d.label == 1].video_id.nunique()} attack")

    sess = os.path.join(os.path.dirname(a.ckpt), "session.csv")
    if os.path.exists(sess):
        s = pd.read_csv(sess)
        s = s[(s.far_target == 0.01) & (s.split == "val") & (s.domain == "all")]
        if len(s):
            rule = dict(t=float(s.t.iloc[0]), q=float(s.q.iloc[0]))
            show(f"training rule (t={rule['t']:.3f}, q={rule['q']:.1f})", M.apply_session_rule(d, rule))

    rng = np.random.default_rng(0)
    groups = d.group.unique()
    fold = dict(zip(groups, rng.permutation(len(groups)) % 2))
    res = []
    for k in (0, 1):
        fit, held = d[d.group.map(fold) != k], d[d.group.map(fold) == k]
        rule = M.session_rule(fit, a.far)
        if rule is None or held.label.nunique() < 2:
            continue
        res.append(M.apply_session_rule(held, rule))
    if res:
        tot = {k: sum(r[k] for r in res) for k in ("attack_accepted", "n_attack", "live_rejected", "n_live")}
        lo, hi = (0.0, 1 - 0.025 ** (1 / tot["n_attack"])) if tot["attack_accepted"] == 0 else (np.nan, np.nan)
        print(f"cross-validated (rule picked on the other half): FAR {tot['attack_accepted']}/{tot['n_attack']}, "
              f"FRR {tot['live_rejected']}/{tot['n_live']}"
              + (f"; 95 % upper bound of FAR {hi:.1%}" if tot["attack_accepted"] == 0 else ""))
    rule = M.session_rule(d, a.far)
    if rule is None:
        print(f"no rule reaches FAR <= {a.far:.0%} on these recordings")
        return
    show(f"rule for the app (t={rule['t']:.3f}, q={rule['q']:.1f}, picked on all recordings)",
         M.apply_session_rule(d, rule))
    rule.update(frames=a.frames, ckpt=os.path.relpath(a.ckpt, ROOT), far_target=a.far)
    with open(os.path.join(a.rec, "session_rule.json"), "w") as f:
        json.dump(rule, f, indent=2)
    print(f"-> {os.path.join(a.rec, 'session_rule.json')}: the app accepts a check as live when at least "
          f"{int(np.ceil(rule['q'] * a.frames))} of {a.frames} frames score below {rule['t']:.3f}")


if __name__ == "__main__":
    main()

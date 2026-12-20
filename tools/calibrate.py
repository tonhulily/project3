"""Recompute thresholds and metrics of finished runs from their saved predictions (no GPU).

    python tools/calibrate.py [results]
"""
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fas.train import calibrate  # noqa: E402


def main(root, prefix=""):
    for run in sorted(os.listdir(root)):
        if prefix and not run.startswith(prefix):
            continue
        d = os.path.join(root, run)
        if not os.path.exists(os.path.join(d, "val_predictions.csv")):
            continue
        dfs = {}
        for split in ("val", "test"):
            df = pd.read_csv(os.path.join(d, f"{split}_predictions.csv"))
            rois = [c for c in df.columns if c.startswith("score_")]
            df["roi_mean"] = df[rois].mean(axis=1) if len(rois) > 1 else df["score"]
            df.to_csv(os.path.join(d, f"{split}_predictions.csv"), index=False)
            dfs[split] = df
        thr, _ = calibrate(d, dfs["val"], dfs["test"])
        ck = torch.load(os.path.join(d, "best.pt"), map_location="cpu", weights_only=False)
        ck["thresholds"] = thr
        torch.save(ck, os.path.join(d, "best.pt"))
        print(run, {sc: {op: (round(t, 3) if isinstance(t, float) else t) for op, t in v.items()} for sc, v in thr.items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results", sys.argv[2] if len(sys.argv) > 2 else "")

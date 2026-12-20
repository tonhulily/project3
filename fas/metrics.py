"""ISO/IEC 30107-3 metrics and decision thresholds. Scores are P(spoof); label 1 = attack, 0 = live."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def eer(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    i = np.nanargmin(np.abs(fpr - (1 - tpr)))
    return float((fpr[i] + 1 - tpr[i]) / 2), float(thr[i])


def thresholds(y, s):
    y, s = np.asarray(y), np.asarray(s)
    a = s[y == 1]
    return {"eer": eer(y, s)[1], "apcer1": float(np.quantile(a, 0.01)), "apcer5": float(np.quantile(a, 0.05))}


def bpcer_at_apcer(y, s, apcer):
    thr = np.quantile(s[y == 1], apcer)
    return float(np.mean(s[y == 0] >= thr))


def report(y, s, attacks, thr):
    y, s, attacks = np.asarray(y), np.asarray(s), np.asarray(attacks)
    pred = s >= thr
    out = {"n_live": int((y == 0).sum()), "n_spoof": int((y == 1).sum()), "threshold": float(thr)}
    out["BPCER"] = float(pred[y == 0].mean()) if out["n_live"] else float("nan")
    out["APCER"] = float((~pred[y == 1]).mean()) if out["n_spoof"] else float("nan")
    per = {a: float((~pred[attacks == a]).mean()) for a in sorted(set(attacks[y == 1]))}
    out["APCER_per_attack"] = per
    out["APCER_worst"] = max(per.values()) if per else float("nan")
    out["ACER"] = (out["APCER"] + out["BPCER"]) / 2
    out["ACER_worst"] = (out["APCER_worst"] + out["BPCER"]) / 2
    if out["n_live"] and out["n_spoof"]:
        out["AUC"] = float(roc_auc_score(y, s))
        out["EER"] = eer(y, s)[0]
        for a in (0.01, 0.05):
            out[f"BPCER@APCER={a:.0%}"] = bpcer_at_apcer(y, s, a)
    return out


def video_level(df, score_col="score"):
    return df.groupby("video_id").agg(label=("label", "first"), attack=("attack", "first"),
                                      score=(score_col, "mean")).reset_index()


def session_rule(df, far, score_col="score"):
    """Choose (t, q) so that at most `far` of the attack videos are accepted and the fewest live ones rejected.

    A video is live when at least a share q of its frames score below t.
    """
    v_id = df.video_id.values
    y = df.groupby("video_id").label.first()
    s = df[score_col].values
    cand = np.unique(np.quantile(s, np.linspace(0, 1, 401)))
    qs = np.round(np.arange(0.1, 1.0001, 0.1), 2)
    best = None
    codes, uniq = pd.factorize(v_id)
    yv = y.loc[uniq].values
    n = np.bincount(codes)
    for t in cand:
        frac = np.bincount(codes, weights=(s < t).astype(float)) / n
        for q in qs:
            acc = frac >= q - 1e-9
            fa, fr = acc[yv == 1].mean(), 1 - acc[yv == 0].mean()
            if fa <= far + 1e-12:
                key = (fr, t, -q)  # fewest live rejected, then the stricter rule
                if best is None or key < best[0]:
                    best = (key, dict(t=float(t), q=float(q), FAR=float(fa), FRR=float(fr)))
    if best is None:
        return None
    return {**best[1], "n_attack": int((yv == 1).sum()), "n_live": int((yv == 0).sum())}


def apply_session_rule(df, rule, score_col="score"):
    g = df.assign(live=df[score_col] < rule["t"]).groupby("video_id").agg(label=("label", "first"),
                                                                        frac=("live", "mean"))
    acc = g.frac >= rule["q"] - 1e-9
    att, liv = g[g.label == 1], g[g.label == 0]
    return {"FAR": float(acc[att.index].mean()) if len(att) else float("nan"),
            "FRR": float(1 - acc[liv.index].mean()) if len(liv) else float("nan"),
            "attack_frames_live": float((df[df.label == 1][score_col] < rule["t"]).mean()) if len(att) else float("nan"),
            "n_attack": int(len(att)), "n_live": int(len(liv)),
            "attack_accepted": int(acc[att.index].sum()), "live_rejected": int((~acc[liv.index]).sum())}

"""Fine-tuning loop, checkpointing, threshold calibration and evaluation."""
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss
from torch.utils.data import DataLoader

from . import metrics as M
from .data import ROIDataset, balanced_sampler, make_splits
from .model import BACKBONE, MultiROIFAS
from .sources import ATTACKS, HF_SOURCES, subject_of

SCORES = {"fused": "score", "roi_mean": "roi_mean"}


@dataclass
class Config:
    data_dir: str
    out_dir: str
    rois: tuple = ("face", "eyes", "mouth", "jaw")
    face_size: int = 224
    backbone: str = BACKBONE
    train_blocks: int = 1
    fusion_layers: int = 2
    roi_drop: float = 0.15
    epochs: int = 30
    samples_per_epoch: int = 8192
    batch_size: int = 32
    backbone_lr: float = 5e-6
    head_lr: float = 5e-5
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    focal_gamma: float = 2.0
    w_attack: float = 0.3
    w_roi: float = 0.2
    celeba_share: float = 0.3
    zalo_share: float = 0.0
    holdout_attack: str = None
    patience: int = 8
    seed: int = 42
    num_workers: int = 4


def focal_bce(logit, y, gamma):
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    p = torch.sigmoid(logit)
    pt = p * y + (1 - p) * (1 - y)
    return ((1 - pt) ** gamma * ce).mean()


def loss_fn(out, y, att, cfg):
    loss = focal_bce(out["spoof"], y, cfg.focal_gamma)
    if (att >= 0).any():
        loss = loss + cfg.w_attack * F.cross_entropy(out["attack"], att, ignore_index=-1)
    if out["roi"].shape[1] > 1:
        loss = loss + cfg.w_roi * focal_bce(out["roi"], y[:, None].expand_as(out["roi"]), cfg.focal_gamma)
    return loss


def to_device(x, device):
    return {k: v.to(device, non_blocking=True) for k, v in x.items()}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    scores, roi_scores = [], []
    for x, _, _ in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(to_device(x, device))
        scores.append(torch.sigmoid(out["spoof"].float()).cpu())
        roi_scores.append(torch.sigmoid(out["roi"].float()).cpu())
    return torch.cat(scores).numpy(), torch.cat(roi_scores).numpy()


def build_model(cfg, pretrained=True):
    return MultiROIFAS(cfg.rois, len(ATTACKS), cfg.backbone, cfg.train_blocks, cfg.fusion_layers,
                       cfg.roi_drop, pretrained)


def load_manifest(cfg):
    m = pd.read_csv(os.path.join(cfg.data_dir, "manifest.csv"))
    hf = m.repo.isin(HF_SOURCES)
    m.loc[hf, "subject"] = [subject_of(r, p, a) for r, p, a in zip(m.repo[hf], m.path[hf], m.attack[hf])]
    m["split"] = make_splits(m, cfg.seed, holdout_attack=cfg.holdout_attack)
    return m


def evaluate_split(model, df, cfg, device):
    loader = DataLoader(ROIDataset(df, cfg.data_dir, cfg.rois, cfg.face_size), cfg.batch_size * 2,
                        num_workers=cfg.num_workers, pin_memory=True)
    s, rs = predict(model, loader, device)
    roi_mean = rs.mean(1) if len(cfg.rois) > 1 else s
    return df.assign(score=s, **{f"score_{r}": rs[:, i] for i, r in enumerate(cfg.rois)}, roi_mean=roi_mean)


def run(cfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m = load_manifest(cfg)
    m.to_csv(os.path.join(cfg.out_dir, "splits.csv"), index=False)
    train = m[m.split == "train"].reset_index(drop=True)
    val = m[(m.split == "val") & (m.domain != "celeba")]
    print(m.groupby(["split", "domain", "attack"]).size().unstack(0).fillna(0).astype(int))

    model = build_model(cfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_train / 1e6:.1f}M")
    loader = DataLoader(ROIDataset(train, cfg.data_dir, cfg.rois, cfg.face_size, train=True), cfg.batch_size,
                        sampler=balanced_sampler(train, cfg.samples_per_epoch, cfg.celeba_share, cfg.zalo_share),
                        num_workers=cfg.num_workers, pin_memory=True, drop_last=True, persistent_workers=cfg.num_workers > 0)
    opt = torch.optim.AdamW(model.param_groups(cfg.backbone_lr, cfg.head_lr, cfg.weight_decay))
    total = cfg.epochs * len(loader)
    warm = min(cfg.warmup_epochs * len(loader), total - 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / (total - warm))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    history, best, bad = [], float("inf"), 0
    for epoch in range(cfg.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for x, y, att in loader:
            x, y, att = to_device(x, device), y.to(device), att.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x)
            loss = loss_fn({k: v.float() for k, v in out.items()}, y, att, cfg)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()

        vdf = evaluate_split(model, val, cfg, device)
        thr = M.eer(vdf.label, vdf.score)[1]
        r = M.report(vdf.label, vdf.score, vdf.attack, thr)
        rv = M.video_level(vdf)
        # Val AUC saturates within a few epochs, so checkpoints are ranked by log-loss.
        bce = log_loss(vdf.label, vdf.score.clip(1e-6, 1 - 1e-6), labels=[0, 1])
        row = dict(epoch=epoch + 1, loss=run_loss / len(loader), val_bce=bce, val_auc=r.get("AUC"),
                   val_eer=r.get("EER"), val_acer=r["ACER"], val_apcer_worst=r["APCER_worst"],
                   val_video_auc=M.report(rv.label, rv.score, rv.attack, thr).get("AUC"),
                   minutes=(time.time() - t0) / 60)
        history.append(row)
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        pd.DataFrame(history).to_csv(os.path.join(cfg.out_dir, "history.csv"), index=False)

        if bce < best:
            best, bad = bce, 0
            torch.save({"state": model.trainable_state_dict(), "cfg": asdict(cfg), "threshold": thr,
                        "attacks": ATTACKS, "epoch": epoch + 1}, os.path.join(cfg.out_dir, "best.pt"))
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"early stop at epoch {epoch + 1}")
                break
    return final_eval(cfg, m, device)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**{**ck["cfg"], "rois": tuple(ck["cfg"]["rois"])})
    model = build_model(cfg)
    model.load_state_dict(ck["state"], strict=False)
    return model.to(device).eval(), cfg, ck.get("thresholds") or {"fused": {"eer": ck["threshold"]}}


SESSION_FAR = (0.01, 0.05)


def calibrate(out_dir, val, test):
    thr = {sc: M.thresholds(val.label, val[col]) for sc, col in SCORES.items()}
    rows, results = [], {}
    for sc, col in SCORES.items():
        for op, t in thr[sc].items():
            for split, full in (("val", val), ("test", test)):
                for dom, df in [("all", full), *full.groupby("domain")] if full.domain.nunique() > 1 else [("all", full)]:
                    v = M.video_level(df, col)
                    for lvl, (y, s, a) in {"frame": (df.label, df[col], df.attack),
                                           "video": (v.label, v.score, v.attack)}.items():
                        r = M.report(y, s, a, t)
                        if (sc, op, dom) == ("fused", "eer", "all"):
                            results.setdefault(split, {})[lvl] = r
                        rows.append({"score": sc, "op": op, "split": split, "level": lvl, "domain": dom,
                                     **{k: x for k, x in r.items() if k != "APCER_per_attack"},
                                     **{f"APCER_{k}": x for k, x in r["APCER_per_attack"].items()}})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "metrics_all.csv"), index=False)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    sess = []
    for far in SESSION_FAR:
        rule = M.session_rule(val, far)
        thr["fused"][f"session_far{far:g}"] = rule
        if rule is None:
            continue
        for split, full in (("val", val), ("test", test)):
            for dom, df in [("all", full), *full.groupby("domain")]:
                sess.append({"far_target": far, "t": rule["t"], "q": rule["q"], "split": split, "domain": dom,
                             **M.apply_session_rule(df, rule)})
    pd.DataFrame(sess).to_csv(os.path.join(out_dir, "session.csv"), index=False)
    return thr, results


def final_eval(cfg, m, device):
    path = os.path.join(cfg.out_dir, "best.pt")
    model, _, _ = load_checkpoint(path, device)
    dfs = {}
    for split in ("val", "test"):
        dfs[split] = evaluate_split(model, m[(m.split == split) & (m.domain != "celeba")], cfg, device)
        dfs[split].to_csv(os.path.join(cfg.out_dir, f"{split}_predictions.csv"), index=False)
    thr, results = calibrate(cfg.out_dir, dfs["val"], dfs["test"])
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck["thresholds"] = thr
    torch.save(ck, path)
    return results

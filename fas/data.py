"""Subject-disjoint splits, balanced sampling and the multi-ROI dataset."""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

from .roi import ROIS

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def make_splits(m, seed=42, val=0.15, test=0.15, holdout_attack=None):
    """Split by subject group; groups containing `holdout_attack` all go to test (leave-one-attack-out)."""
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=m.index)
    targets = {"train": 1 - val - test, "val": val, "test": test}
    _assign_groups(m[m.domain == "axon"], rng, holdout_attack, targets, split)
    celeba = m[m.domain == "celeba"]
    for subject in celeba.subject.unique():
        split[celeba.index[celeba.subject == subject]] = "val" if rng.random() < 0.1 else "train"
    zalo = m[m.domain == "zalo"]
    if len(zalo):
        _assign_groups(zalo, np.random.default_rng(seed + 1000), None, targets, split)
    return split


def _assign_groups(part, rng, holdout_attack, targets, split):
    groups = part.groupby("subject").attack.agg(lambda s: s.value_counts().index[0]).to_frame("attack")
    groups["n"] = part.groupby("subject").size()
    groups["r"] = rng.random(len(groups))
    held = set(part[part.attack == holdout_attack].subject) if holdout_attack else set()
    free = groups[~groups.index.isin(held)]
    totals, n_groups = free.groupby("attack").n.sum(), free.groupby("attack").size()
    samples = {s: {} for s in targets}
    count = {s: {} for s in targets}
    for subject, g in groups.sort_values("r").iterrows():
        a = g.attack
        if subject in held:
            s = "test"
        elif not count["train"].get(a):
            s = "train"
        elif n_groups[a] >= 3 and not count["test"].get(a):
            s = "test"
        elif n_groups[a] >= 3 and not count["val"].get(a):
            s = "val"
        else:
            s = max(targets, key=lambda k: targets[k] * totals[a] - samples[k].get(a, 0))
        samples[s][a] = samples[s].get(a, 0) + g.n
        count[s][a] = count[s].get(a, 0) + 1
        split[part.index[part.subject == subject]] = s


def balanced_sampler(df, num_samples, celeba_share=0.3, zalo_share=0.0):
    shares = {"axon": 1 - celeba_share - zalo_share, "celeba": celeba_share, "zalo": zalo_share}
    shares = {d: s for d, s in shares.items() if (df.domain == d).any()}
    total = sum(shares.values())
    w = np.zeros(len(df))
    for (dom, label), g in df.groupby(["domain", "label"]):
        p = shares[dom] / total * 0.5
        for _, ga in g.groupby("attack"):
            w[df.index.get_indexer(ga.index)] = p / g.attack.nunique() / len(ga)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples, replacement=True)


class RandomBlackBorder(torch.nn.Module):
    """Adds black edges to every class, so the model cannot learn "black border => spoof"."""

    def __init__(self, p=0.4, max_frac=0.45):
        super().__init__()
        self.p, self.max_frac = p, max_frac

    def forward(self, img):
        if torch.rand(()) > self.p:
            return img
        img = img.clone()
        h, w = img.shape[-2:]
        for side in torch.randperm(4)[: int(torch.randint(1, 3, ()))].tolist():
            f = float(torch.empty(()).uniform_(0.05, self.max_frac))
            if side == 0:
                img[..., : int(h * f), :] = 0
            elif side == 1:
                img[..., h - int(h * f):, :] = 0
            elif side == 2:
                img[..., : int(w * f)] = 0
            else:
                img[..., w - int(w * f):] = 0
        return img


def roi_size(name, face_size):
    w, h = ROIS[name][1]
    return (face_size, face_size) if name == "face" else (h, w)


def build_transforms(rois, face_size, train):
    out = {}
    for name in rois:
        h, w = roi_size(name, face_size)
        if train:
            ops = [T.RandomResizedCrop((h, w), scale=(0.8, 1.0), ratio=(0.9 * w / h, 1.1 * w / h), antialias=True),
                   T.RandomHorizontalFlip(),
                   RandomBlackBorder(),
                   T.ColorJitter(0.2, 0.2, 0.1, 0.02),
                   T.RandomApply([T.GaussianBlur(3, (0.1, 1.0))], p=0.1)]
            if hasattr(T, "JPEG"):
                ops.append(T.RandomApply([T.JPEG((60, 100))], p=0.3))
        else:
            ops = [T.Resize((h, w), antialias=True)]
        out[name] = T.Compose([T.ToImage(), *ops, T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    return out


class ROIDataset(Dataset):
    def __init__(self, df, root, rois, face_size=224, train=False):
        self.df = df.reset_index(drop=True)
        self.root, self.rois = root, tuple(rois)
        self.tf = build_transforms(self.rois, face_size, train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = {n: self.tf[n](Image.open(os.path.join(self.root, "rois", f"{r.sample_id}_{n}.jpg")).convert("RGB"))
             for n in self.rois}
        return x, torch.tensor(r.label, dtype=torch.float32), torch.tensor(r.attack_id, dtype=torch.long)

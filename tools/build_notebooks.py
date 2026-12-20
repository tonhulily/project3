"""Generate the Kaggle notebooks with the `fas` package embedded.

    python tools/build_notebooks.py
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def embed(modules):
    cells = [code("import os\nos.makedirs('fas', exist_ok=True)")]
    for name in ["__init__", *modules]:
        cells.append(code(f"%%writefile fas/{name}.py\n" + (ROOT / "fas" / f"{name}.py").read_text("utf-8")))
    return cells


HF_TOKEN = """\
# Optional: add a Kaggle secret HF_TOKEN for faster, rate-limit-free Hugging Face downloads.
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass"""

PREPARE = [
    md("""# 01 · Data preparation: public 2D/3D mask attacks + bona fide → aligned multi-ROI crops

**Kaggle settings:** Accelerator *None* (CPU is enough) · Internet *On* · Persistence off.

**Estimated time: 1–1.5 h** (≈19 GB download ≈ 10–20 min; frame decode + YuNet + ROI warp ≈ 40–60 min on 4 CPUs; CelebA-Spoof subset ≈ 5 min).

What it does
1. Lists 15 Hugging Face repos (AxonData iBeta L1/L2/L3 samples, latex, silicone, resin, cloth, 2D/3D paper masks, replay; live selfie/video sets), labels each file, drops exact duplicates by LFS sha256 (≈584 files).
2. Downloads repo by repo and verifies each file's sha256 (a few AxonData files have a wrong size in their LFS pointer, or are served with another file's bytes; the latter are skipped and listed at the end). Samples `FRAMES_LIVE` frames per live video and `FRAMES_ATTACK` per attack video (live is scarce, so it gets more frames).
3. Detects the face (OpenCV YuNet, 5 landmarks), aligns it, and warps 4 ROIs straight from the full-resolution frame: `face` 448², `eyes` 448×224, `mouth` 224², `jaw` 448×224.
4. Adds a balanced CelebA-Spoof subset (live diversity + 2D attacks).
5. Writes `/kaggle/working/fas_data.zip` (`manifest.csv`, `sources.csv`, `rois/*.jpg`).

**Next:** *Save Version* → open notebook 02 → *Add Input* → this notebook's output.

Licences: most AxonData samples are CC-BY-NC-4.0, ud-biometrics is CC-BY-ND-4.0, UniqueData is CC-BY-NC-ND-4.0 — research use only."""),
    *embed(["sources", "roi", "prepare"]),
    code(HF_TOKEN),
    code("""import shutil, pandas as pd
from fas.prepare import list_sources, prepare_hf, prepare_archives, prepare_celeba

OUT, TMP = "/tmp/fas_data", "/tmp/fas_dl"
FRAMES_LIVE, FRAMES_ATTACK = 24, 8
CELEBA_PER_CLASS = 4000  # 0 to skip CelebA-Spoof
WORKERS = os.cpu_count()
os.makedirs(f"{OUT}/rois", exist_ok=True); os.makedirs(TMP, exist_ok=True)

files = list_sources()
files.to_csv(f"{OUT}/sources.csv", index=False)
print(f"{len(files)} files, {files['size'].sum() / 1e9:.1f} GB")
files.groupby(["attack", "kind"]).agg(files=("path", "size"), subjects=("subject", "nunique"))"""),
    code("""def save(rows):
    pd.DataFrame(rows).to_csv(f"{OUT}/manifest.csv", index=False)

rows = prepare_hf(files, OUT, TMP, FRAMES_LIVE, FRAMES_ATTACK, WORKERS); save(rows)
rows += prepare_archives(OUT, TMP, FRAMES_LIVE, FRAMES_ATTACK, WORKERS); save(rows)
if CELEBA_PER_CLASS:
    try:
        rows += prepare_celeba(OUT, TMP, CELEBA_PER_CLASS); save(rows)
    except Exception as e:
        print("CelebA-Spoof skipped:", repr(e))
manifest = pd.read_csv(f"{OUT}/manifest.csv")
used = set(manifest.path)
print("source files without samples (download/decode/detection failed):",
      [f"{r.repo}/{r.path}" for r in files.itertuples() if r.path not in used])
manifest.groupby(["domain", "attack"]).agg(samples=("sample_id", "size"), videos=("video_id", "nunique"),
                                           subjects=("subject", "nunique"))"""),
    code("""# Visual check: one random sample per attack type (face | eyes | mouth | jaw)
import cv2, numpy as np, matplotlib.pyplot as plt
picks = manifest.groupby("attack").sample(1, random_state=0)
fig, axes = plt.subplots(len(picks), 4, figsize=(14, 2.6 * len(picks)))
for row, (_, r) in zip(axes, picks.iterrows()):
    for ax, roi in zip(row, ["face", "eyes", "mouth", "jaw"]):
        ax.imshow(cv2.imread(f"{OUT}/rois/{r.sample_id}_{roi}.jpg")[..., ::-1]); ax.axis("off")
    row[0].set_title(r.attack, loc="left")
plt.tight_layout()"""),
    code("""shutil.make_archive("/kaggle/working/fas_data", "zip", OUT)
print(f"{os.path.getsize('/kaggle/working/fas_data.zip') / 1e9:.2f} GB written")"""),
]

TRAIN = [
    md("""# 02 · Fine-tune DINOv2-with-registers: face-only baseline (paper) vs multi-ROI (face + eyes + mouth + jaw)

**Kaggle settings:** Accelerator *GPU T4* (one GPU is used) or *P100* · Internet *On* (downloads timm weights) · *Add Input* → output of notebook 01 (`fas_data.zip`).

**Measured time on T4 (first run):** face-only ≈20 min per run, multi-ROI ≈1.2–1.9 h per run.
| Section | Runs | time |
|---|---|---|
| 1 | baseline + multi-ROI on 3 subject splits | ≈6 h |
| 2 | leave-one-attack-out × 3 masks: face-only, then multi-ROI | ≈1 h + ≈2 h each multi-ROI run |

A run starts only if the time left covers the longest measured run of its kind + 30 min, so the session never
hits the 12 h limit and `results.zip` is always written (expect ≈2 of the 3 multi-ROI leave-out runs to fit).

P100 is ≈1.5× slower. Everything lands in `/kaggle/working/results/<run>/`: `best.pt` (trainable weights,
config, calibrated thresholds), `metrics.json`, `metrics_all.csv`, `history.csv`, `val_predictions.csv`,
`test_predictions.csv`, `splits.csv`.

Protocol: subject-disjoint train/val/test (70/15/15 per attack type, by person or physical mask, seeded random
assignment); checkpoint chosen on val log-loss (val AUC saturates); two scores (fusion head, mean of the
per-ROI heads) and three operating points calibrated on val frames (EER, APCER 1%, APCER 5%), applied unchanged
to test. Training recipe follows the paper (last block trainable, AdamW, LR 5e-6 backbone / 5e-5 head, cosine, focal γ=2)."""),
    code("!pip -q install 'timm>=1.0.0'"),
    *embed(["sources", "roi", "data", "model", "metrics", "train"]),
    code("""import glob, json, zipfile, pandas as pd, torch
DATA = "/tmp/fas_data"
if not os.path.exists(f"{DATA}/manifest.csv"):
    zips = glob.glob("/kaggle/input/**/fas_data.zip", recursive=True)
    if zips:
        zipfile.ZipFile(zips[0]).extractall(DATA)
    else:
        found = glob.glob("/kaggle/input/**/manifest.csv", recursive=True)
        assert found, "Add the output of notebook 01 (fas_data.zip) as an input"
        DATA = os.path.dirname(found[0])
assert len(os.listdir(f"{DATA}/rois")) > 0, f"no ROI crops in {DATA}/rois"
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only - enable a GPU")
pd.read_csv(f"{DATA}/manifest.csv").groupby(["domain", "attack"]).size()"""),
    code("""import time
from fas.train import Config, run
RESULTS = "/kaggle/working/results"
T0, SESSION_H, MARGIN_H = time.time(), 12.0, 0.5
HOURS = {}
FIRST_RUN_H = {"baseline": 0.4, "multiroi": 2.0}

def show(name, res):
    rows = {f"{s}/{lvl}": {k: v for k, v in res[s][lvl].items() if not isinstance(v, dict)}
            for s in res for lvl in res[s]}
    print(name); display(pd.DataFrame(rows).T.round(4))
    display(pd.DataFrame({f"{s}/{lvl}": res[s][lvl]["APCER_per_attack"] for s in res for lvl in res[s]}).round(4))

def train(name, **kw):
    t = time.time()
    res = run(Config(DATA, f"{RESULTS}/{name}", **kw))
    HOURS[name] = (time.time() - t) / 3600
    print(f"{name}: {HOURS[name]:.2f} h")
    show(name, res)
    return res

def need_h(kind):
    k = "baseline" if "baseline" in kind else "multiroi"
    return max([h for n, h in HOURS.items() if ("baseline" in n) == (k == "baseline")] or [FIRST_RUN_H[k]])

def enough_time(what, kind):
    left = SESSION_H - (time.time() - T0) / 3600
    ok = left >= need_h(kind) + MARGIN_H
    if not ok:
        print(f"skip {what}: needs ~{need_h(kind):.1f} h + {MARGIN_H} h margin, {left:.1f} h left")
    return ok"""),
    md("""## 1. Baseline (paper: face only) vs multi-ROI on 3 different subject splits
Every split seed gives a genuinely different train/val/test assignment of people and physical masks, so the
comparison is not decided by one lucky split. Both models see exactly the same split for a given seed."""),
    code("""MODELS = {"baseline_face": dict(rois=("face",), fusion_layers=0),
          "multiroi": dict()}
SPLITS = [42, 1, 2]
for seed in SPLITS:
    for model, kw in MODELS.items():
        if enough_time(f"{model} split {seed}", model):
            train(f"{model}_split{seed}", seed=seed, **kw)"""),
    code("""# Test summary: mean / std over the splits
def collect(names):
    rows = [pd.read_csv(f"{RESULTS}/{n}/metrics_all.csv").assign(run=n) for n in names
            if os.path.exists(f"{RESULTS}/{n}/metrics_all.csv")]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

COLS = ["AUC", "EER", "APCER", "BPCER", "ACER", "ACER_worst"]
t = collect([f"{m}_split{s}" for m in MODELS for s in SPLITS])
t = t[t.split == "test"].assign(model=t.run.str.replace(r"_split\\d+$", "", regex=True))
t.to_csv(f"{RESULTS}/split_summary.csv", index=False)
t.groupby(["level", "model", "score", "op"])[COLS].agg(["mean", "std"]).round(4)"""),
    md("""## 2. Generalisation: leave-one-attack-out (unseen mask material)
Every subject group containing the attack is removed from train/val and tested on, i.e. "does the detector
catch a mask material it has never seen?". Face-only runs go first (≈20 min each), then multi-ROI; the time
guard skips what cannot finish."""),
    code("""HOLDOUT = ["silicone_mask", "latex_mask", "resin_mask"]
for model, kw in MODELS.items():
    for att in HOLDOUT:
        if enough_time(f"leave-out {att} ({model})", model):
            train(f"loao_{model}_{att}", holdout_attack=att, **kw)"""),
    code("""# Results on the held-out attack
from sklearn.metrics import roc_auc_score
rows = []
for model in MODELS:
    for att in HOLDOUT:
        run = f"loao_{model}_{att}"
        if not os.path.exists(f"{RESULTS}/{run}/metrics_all.csv"):
            continue
        p = pd.read_csv(f"{RESULTS}/{run}/test_predictions.csv")
        m = pd.read_csv(f"{RESULTS}/{run}/metrics_all.csv")
        m = m[(m.split == "test") & (m.level == "video")]
        for score, col in (("fused", "score"), ("roi_mean", "roi_mean")):
            v = p[p.label.eq(0) | p.attack.eq(att)].groupby("video_id").agg(label=("label", "first"), s=(col, "mean"))
            r = {"model": model, "held_out": att, "score": score, "video_AUC": roc_auc_score(v.label, v.s)}
            for _, x in m[m.score == score].iterrows():
                r[f"APCER_{x.op}"], r[f"BPCER_{x.op}"] = x[f"APCER_{att}"], x.BPCER
            rows.append(r)
loao = pd.DataFrame(rows)
loao.to_csv(f"{RESULTS}/loao_summary.csv", index=False)
loao.round(4)"""),
    code("""# Package results
import shutil
shutil.make_archive("/kaggle/working/results", "zip", RESULTS)
print("Download /kaggle/working/results.zip and unzip it into project3/results/")"""),
    code("""# Learning curves and per-ROI scores on test
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for path in sorted(glob.glob(f"{RESULTS}/*/history.csv")):
    h, name = pd.read_csv(path), os.path.basename(os.path.dirname(path))
    ax[0].plot(h.epoch, h.loss, label=name); ax[1].plot(h.epoch, h.val_bce, label=name)
ax[0].set_title("train loss"); ax[1].set_title("val log-loss (checkpoint selection)"); ax[1].legend(fontsize=7)
t = pd.read_csv(f"{RESULTS}/multiroi_split42/test_predictions.csv")
t.groupby("attack")[[c for c in t.columns if c.startswith("score")]].mean().round(3)"""),
]


PREPARE_ZALO = [
    md("""# 03 · Zalo AI 2022 liveness → multi-ROI crops (extra replay / print attacks and live people)

**Kaggle settings:** Accelerator *None* (CPU) · Internet *On* (downloads the YuNet and SFace models) ·
*Add Input* → dataset **`hlly34/liveness-detection-zalo-2022`**.

**Estimated time: 15–25 min.**

What it does
1. Reads `train/label.csv` (the only labelled split; `liveness_score` 1 = live, 0 = spoof) and samples 8 frames
   per video over its middle 90 %.
2. Same pipeline as notebook 01: YuNet 5 landmarks → aligned `face`, `eyes`, `mouth`, `jaw` crops from the full frame.
3. The data has no person ids and one person appears in several videos (live and spoof). Every video gets a
   face embedding (OpenCV SFace) and the videos are clustered (average linkage, similarity ≥ 0.30), so
   notebook 04 can split by person.
4. Writes `/kaggle/working/zalo_data.zip` (`manifest.csv`, `rois/*.jpg`).

**Next:** *Save Version* (Save & Run All) → in notebook 04 *Add Input* → this notebook's output.

Licence: check the terms of the Zalo AI Challenge data (Kaggle mirror by a third party) before publishing results."""),
    *embed(["sources", "roi", "prepare", "zalo"]),
    code("""import glob, shutil, pandas as pd
from fas.zalo import prepare_zalo
found = [p for p in glob.glob("/kaggle/input/**/label.csv", recursive=True)
         if os.path.isdir(os.path.join(os.path.dirname(p), "videos"))]
assert found, "Add the dataset hlly34/liveness-detection-zalo-2022 as an input"
ROOT = os.path.dirname(found[0])
OUT = "/tmp/zalo_data"
print(ROOT, len(os.listdir(f"{ROOT}/videos")), "videos")
rows = prepare_zalo(ROOT, OUT, frames=8, workers=os.cpu_count(), cache_dir="/tmp")
manifest = pd.DataFrame(rows)
manifest.to_csv(f"{OUT}/manifest.csv", index=False)
people = manifest.groupby("subject").video_id.nunique()
print(f"{manifest.video_id.nunique()} videos, {len(manifest)} samples, {len(people)} person groups "
      f"(largest {people.max()} videos)")
manifest.groupby("attack").agg(samples=("sample_id", "size"), videos=("video_id", "nunique"),
                               people=("subject", "nunique"))"""),
    code("""# Visual check: 3 live and 3 spoof samples (face | eyes | mouth | jaw)
import cv2, matplotlib.pyplot as plt
picks = manifest.groupby("attack").sample(3, random_state=0)
fig, axes = plt.subplots(len(picks), 4, figsize=(12, 2.4 * len(picks)))
for row, (_, r) in zip(axes, picks.iterrows()):
    for ax, roi in zip(row, ["face", "eyes", "mouth", "jaw"]):
        ax.imshow(cv2.imread(f"{OUT}/rois/{r.sample_id}_{roi}.jpg")[..., ::-1]); ax.axis("off")
    row[0].set_title(r.attack, loc="left")
plt.tight_layout()"""),
    code("""shutil.make_archive("/kaggle/working/zalo_data", "zip", OUT)
print(f"{os.path.getsize('/kaggle/working/zalo_data.zip') / 1e9:.2f} GB written")"""),
]

TRAIN_ZALO = [
    md("""# 04 · Fine-tune run 3: AxonData + CelebA-Spoof + Zalo AI 2022, FAR-controlled session decision

**Kaggle settings:** Accelerator *GPU T4* · Internet *On* · *Add Input* → **two** inputs: the output of
notebook 01 (`fas_data`) and the output of notebook 03 (`zalo_data`).

Why: the run-2 model is close to chance on Zalo videos (frame AUC 0.56, almost every face scored > 0.9) and
accepts phone replays on a webcam. Run 3 adds Zalo (many print/replay attacks, many live people) and calibrates a
session rule for a target FAR.

| Runs (per split, in this order) | time on T4 (estimate) |
|---|---|
| `r3_baseline_face`: face only, last block trained (paper) | ≈0.5 h |
| `r3_multiroi`: 4 ROIs, last block trained (run-2 recipe) | ≈1.5–2 h |
| `r3_multiroi_tb4`: 4 ROIs, last **4** blocks trained (more room to adapt to new cameras) | ≈2–2.5 h |

Split 42 first, then split 1 and 2 while time is left (a run starts only if it can finish with a 30 min margin,
so `results.zip` is always written). AxonData/CelebA splits are exactly those of run 2; Zalo is split by person
group 70/15/15.

Batches: AxonData 40 %, Zalo 40 %, CelebA-Spoof 20 %. Checkpoint = lowest val log-loss (AxonData + Zalo val).

New outputs per run: `metrics_all.csv` has a `domain` column (`all`, `axon`, `zalo`) and `session.csv` holds the
session rule picked on val for FAR 1 % and 5 %: a video (= one check) is accepted as live only if at least a
share `q` of its frames score below `t`."""),
    code("!pip -q install 'timm>=1.0.0'"),
    *embed(["sources", "roi", "data", "model", "metrics", "train"]),
    code("""import glob, json, shutil, zipfile, pandas as pd, torch
# Merge the two inputs into one data folder
DATA = "/tmp/fas3"
os.makedirs(f"{DATA}/rois", exist_ok=True)

def find(name):
    zips = glob.glob(f"/kaggle/input/**/{name}.zip", recursive=True)
    if zips:
        out = f"/tmp/{name}"
        if not os.path.exists(f"{out}/manifest.csv"):
            zipfile.ZipFile(zips[0]).extractall(out)
        return out
    for p in glob.glob("/kaggle/input/**/manifest.csv", recursive=True):
        is_zalo = "zalo" in set(pd.read_csv(p, usecols=["domain"]).domain)
        if is_zalo == (name == "zalo_data") and os.path.isdir(os.path.join(os.path.dirname(p), "rois")):
            return os.path.dirname(p)
    raise FileNotFoundError(f"input {name} not found: add the output of notebook {'03' if name == 'zalo_data' else '01'}")

parts = []
for name in ("fas_data", "zalo_data"):
    src = find(name)
    print(name, "->", src)
    parts.append(pd.read_csv(f"{src}/manifest.csv"))
    shutil.copytree(f"{src}/rois", f"{DATA}/rois", dirs_exist_ok=True)
pd.concat(parts, ignore_index=True).to_csv(f"{DATA}/manifest.csv", index=False)
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only - enable a GPU")
pd.read_csv(f"{DATA}/manifest.csv").groupby(["domain", "attack"]).agg(samples=("sample_id", "size"),
                                                                       videos=("video_id", "nunique"))"""),
    code("""import time
from fas.train import Config, run
RESULTS = "/kaggle/working/results"
T0, SESSION_H, MARGIN_H = time.time(), 12.0, 0.5
HOURS = {}
FIRST_RUN_H = {"baseline": 0.6, "multiroi": 2.0, "tb4": 2.6}
COMMON = dict(celeba_share=0.2, zalo_share=0.4)

def kind(name):
    return "tb4" if "tb4" in name else "baseline" if "baseline" in name else "multiroi"

def enough_time(name):
    left = SESSION_H - (time.time() - T0) / 3600
    need = max([h for n, h in HOURS.items() if kind(n) == kind(name)] or [FIRST_RUN_H[kind(name)]])
    if left < need + MARGIN_H:
        print(f"skip {name}: needs ~{need:.1f} h + {MARGIN_H} h margin, {left:.1f} h left")
        return False
    return True

def train(name, **kw):
    t = time.time()
    res = run(Config(DATA, f"{RESULTS}/{name}", **COMMON, **kw))
    HOURS[name] = (time.time() - t) / 3600
    m = pd.read_csv(f"{RESULTS}/{name}/metrics_all.csv")
    m = m[(m.split == "test") & (m.score == "fused") & (m.op == "eer")]
    print(f"{name}: {HOURS[name]:.2f} h")
    display(m[["domain", "level", "AUC", "EER", "APCER", "BPCER", "ACER"]].round(4))
    display(pd.read_csv(f"{RESULTS}/{name}/session.csv").query("split == 'test'").round(4))
    return res"""),
    md("""## 1. Train (split 42, then 1 and 2 while time is left)
If a `tb4` run stops with *CUDA out of memory*, add `batch_size=16` to its entry below."""),
    code("""MODELS = {"r3_baseline_face": dict(rois=("face",), fusion_layers=0),
          "r3_multiroi": dict(),
          "r3_multiroi_tb4": dict(train_blocks=4)}
for seed in [42, 1, 2]:
    for model, kw in MODELS.items():
        name = f"{model}_split{seed}"
        if enough_time(name):
            train(name, seed=seed, **kw)"""),
    code("""# Package results
shutil.make_archive("/kaggle/working/results", "zip", RESULTS)
print("Download /kaggle/working/results.zip and unzip it into project3/results/")"""),
    md("""## 2. Summary (test, fused head)
EER operating point per data source, and the session rule picked on val (FAR target 1 % / 5 %)."""),
    code("""rows, sess = [], []
for path in sorted(glob.glob(f"{RESULTS}/r3_*/metrics_all.csv")):
    run_name = os.path.basename(os.path.dirname(path))
    m = pd.read_csv(path).assign(run=run_name)
    rows.append(m[(m.split == "test") & (m.score == "fused") & (m.op == "eer")])
    sess.append(pd.read_csv(f"{os.path.dirname(path)}/session.csv").assign(run=run_name))
t = pd.concat(rows)
t["model"] = t.run.str.replace(r"_split\\d+$", "", regex=True)
display(t.groupby(["domain", "level", "model"])[["AUC", "EER", "APCER", "BPCER", "ACER"]].agg(["mean", "std"]).round(4))
s = pd.concat(sess)
s["model"] = s.run.str.replace(r"_split\\d+$", "", regex=True)
display(s[s.split == "test"].groupby(["far_target", "domain", "model"])[["FAR", "FRR", "attack_frames_live"]]
        .agg(["mean", "max"]).round(4))"""),
]


def _run4_cells():
    cells = list(TRAIN_ZALO)
    cells[0] = md("""# 05 · Run 4: finish split 2 of the 4-block model, then try 6 trainable blocks

**Kaggle settings:** same as notebook 04: Accelerator *GPU T4* · Internet *On* · *Add Input* → the output of
notebook 01 (`fas_data`) **and** the output of notebook 03 (`zalo_data`).

Why: in run 3, training the last 4 blocks (`r3_multiroi_tb4`) beat 1 block on AxonData and Zalo, but its split 2
was cut by the 12 h limit. This notebook runs, in order (each only if it can finish with a 30 min margin):

| Run | measured / estimated time on T4 |
|---|---|
| `r3_multiroi_tb4_split2` | ≈2 h (run 3: 1.4–1.8 h training + evaluation) |
| `r3_multiroi_tb6_split42`, `_split1`, `_split2`: last **6** blocks trained | ≈2.5–3 h each (estimate) |

Same data, splits, batch mix (AxonData 40 %, Zalo 40 %, CelebA 20 %), learning rates and checkpoint rule as
run 3, so the results add straight to `results/r3_*`. Every run also writes `session.csv` (the session rule
picked on val for FAR 1 % / 5 %; the sign bug of run 3 is fixed in this code).""")
    i = next(k for k, c in enumerate(cells) if c.cell_type == "code" and "FIRST_RUN_H" in c.source)
    cells[i] = code(cells[i].source
                    .replace('FIRST_RUN_H = {"baseline": 0.6, "multiroi": 2.0, "tb4": 2.6}',
                             'FIRST_RUN_H = {"baseline": 0.6, "multiroi": 2.0, "tb4": 2.3, "tb6": 3.0}')
                    .replace('return "tb4" if "tb4" in name else',
                             'return "tb6" if "tb6" in name else "tb4" if "tb4" in name else'))
    j = next(k for k, c in enumerate(cells) if c.cell_type == "code" and c.source.startswith("MODELS = {"))
    cells[j - 1] = md("""## 1. Train
If a run stops with *CUDA out of memory*, add `batch_size=16` to its entry below.""")
    cells[j] = code("""RUNS = [("r3_multiroi_tb4_split2", dict(train_blocks=4, seed=2)),
        ("r3_multiroi_tb6_split42", dict(train_blocks=6, seed=42)),
        ("r3_multiroi_tb6_split1", dict(train_blocks=6, seed=1)),
        ("r3_multiroi_tb6_split2", dict(train_blocks=6, seed=2))]
for name, kw in RUNS:
    if enough_time(name):
        train(name, **kw)""")
    return cells


TRAIN_RUN4 = _run4_cells()


def write(cells, name):
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}})
    path = ROOT / "notebooks" / name
    path.parent.mkdir(exist_ok=True)
    nbf.write(nb, path)
    print("wrote", path)


if __name__ == "__main__":
    write(PREPARE, "01_prepare_data.ipynb")
    write(TRAIN, "02_finetune.ipynb")
    write(PREPARE_ZALO, "03_prepare_zalo.ipynb")
    write(TRAIN_ZALO, "04_finetune_zalo.ipynb")
    write(TRAIN_RUN4, "05_finetune_run4.ipynb")

"""Export a checkpoint to ONNX (encoder, head, position embeddings, config). Used by export_tablet.py."""
import argparse
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))

import onnx  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from timm.layers import resample_abs_pos_embed  # noqa: E402

from fas import roi as R  # noqa: E402
from fas.data import MEAN, STD, roi_size  # noqa: E402
from fas.predict import (CONFLICT_HIGH, CONFLICT_LOW, CONFLICT_SHARE, MIN_EYE_DIST_DECIDE, SESSION_FARS,  # noqa: E402
                         SESSION_FRAMES, UNSURE_BAND)
from fas.train import load_checkpoint  # noqa: E402

CKPT = "results/multiroi_split2/best.pt"
torch.backends.mha.set_fastpath_enabled(False)  # the fused TransformerEncoderLayer path has no ONNX export


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.vit, self.proj = model.vit, model.proj
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x, pos):
        vit = self.vit
        t = vit.patch_embed((x - self.mean) / self.std).flatten(1, 2)
        prefix = [tok.expand(1, -1, -1) for tok in (vit.cls_token, vit.reg_token) if tok is not None]
        if vit.no_embed_class:
            t = torch.cat(prefix + [t + pos], 1)
        else:
            t = torch.cat(prefix + [t], 1) + pos
        t = vit.norm_pre(t)
        for blk in vit.blocks:
            t = blk(t)
        t = vit.norm(t)
        return self.proj(torch.cat([t[:, 0], t[:, vit.num_prefix_tokens:].mean(1)], -1))


class Head(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, tokens):
        m = self.m
        tok = tokens + m.roi_embed
        z = m.fusion(torch.cat([m.fuse_token.expand(1, -1, -1), tok], 1))[:, 0]
        z = m.norm(z)
        return torch.sigmoid(m.head_spoof(z).squeeze(-1)), torch.sigmoid(m.head_roi(tok).squeeze(-1))


def position_embedding(vit, h, w):
    grid = (h // vit.patch_embed.patch_size[0], w // vit.patch_embed.patch_size[1])
    with torch.no_grad():
        return resample_abs_pos_embed(vit.pos_embed, new_size=grid, old_size=vit.patch_embed.grid_size,
                                      num_prefix_tokens=0 if vit.no_embed_class else vit.num_prefix_tokens)


def dynamic_yunet(src, dst):
    m = onnx.load(src)
    dims = m.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "h", "w"
    for o in m.graph.output:
        o.type.tensor_type.shape.dim[1].dim_param = "n"
    onnx.save(m, dst)


def quantize_encoder(src, dst):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    q = MatMulNBitsQuantizer(onnx.load(src), bits=8, block_size=32, is_symmetric=True)
    q.process()
    q.model.save_model_to_file(dst, use_external_data_format=False)


def session_config(thresholds, run_dir, far):
    rule = thresholds["fused"].get(f"session_far{far:g}")
    if rule is None:
        return None
    s = pd.read_csv(os.path.join(run_dir, "session.csv"))
    s = s[(s.split == "test") & (s.domain == "all") & ((s.far_target - far).abs() < 1e-9)].iloc[0]
    return {"far_target": far, "t": float(rule["t"]), "q": float(rule["q"]), "frames": SESSION_FRAMES,
            "conflict_high": CONFLICT_HIGH, "conflict_low": CONFLICT_LOW, "conflict_share": CONFLICT_SHARE,
            "test": {"far": round(float(s.FAR), 4), "frr": round(float(s.FRR), 4),
                     "attack_accepted": int(s.attack_accepted), "n_attack": int(s.n_attack),
                     "live_rejected": int(s.live_rejected), "n_live": int(s.n_live)}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT, help="checkpoint, relative to the project folder")
    ap.add_argument("--far", type=float, choices=SESSION_FARS, default=SESSION_FARS[0],
                    help="target FAR of the session rule written to the config (run 3/4 checkpoints)")
    ap.add_argument("--out", default=os.path.join(ROOT, "android", "app", "src", "main", "assets"))
    ap.add_argument("--work", default=os.path.join(ROOT, "mobile_models"), help="intermediate graphs")
    ap.add_argument("--encoder-8bit", action="store_true",
                    help="ship the 8-bit weight-only encoder (4x smaller; fast on arm64 builds of ONNX Runtime, "
                         "but extremely slow on 32-bit ARM phones, which lack MatMulNBits kernels)")
    a = ap.parse_args(argv)
    for d in (a.out, a.work):
        os.makedirs(d, exist_ok=True)
    for f in os.listdir(a.out):
        if f.endswith((".onnx", ".bin")):
            os.remove(os.path.join(a.out, f))

    model, cfg, thresholds = load_checkpoint(os.path.join(ROOT, a.ckpt), "cpu")
    rois = list(cfg.rois)
    enc, head = Encoder(model).eval(), Head(model).eval()
    sizes = {r: roi_size(r, cfg.face_size) for r in rois}
    pos = {r: position_embedding(model.vit, *sizes[r]) for r in rois}

    x = {r: torch.rand(1, 3, *sizes[r]) for r in rois}
    with torch.no_grad():
        ref = model({r: (v - enc.mean) / enc.std for r, v in x.items()})
        tokens = torch.stack([enc(x[r], pos[r]) for r in rois], 1)
        p, pr = head(tokens)
    assert torch.allclose(p, torch.sigmoid(ref["spoof"]), atol=1e-5), (p, torch.sigmoid(ref["spoof"]))
    assert torch.allclose(pr, torch.sigmoid(ref["roi"]), atol=1e-5)

    enc32 = os.path.join(a.work, "encoder_fp32.onnx")
    with torch.no_grad():
        torch.onnx.export(enc, (x["face"], pos["face"]), enc32, input_names=["x", "pos"], output_names=["token"],
                          dynamic_axes={"x": {2: "h", 3: "w"}, "pos": {1: "n"}}, opset_version=17, dynamo=False)
        torch.onnx.export(head, (tokens,), os.path.join(a.out, "head.onnx"), input_names=["tokens"],
                          output_names=["spoof", "rois"], opset_version=17, dynamo=False)
    if a.encoder_8bit:
        quantize_encoder(enc32, os.path.join(a.out, "encoder.onnx"))
    else:
        shutil.copy(enc32, os.path.join(a.out, "encoder.onnx"))
    for r in rois:
        pos[r][0].numpy().astype("<f4").tofile(os.path.join(a.out, f"pos_{r}.bin"))

    R.load_detector(os.path.join(ROOT, "results"))
    dynamic_yunet(os.path.join(ROOT, "results", os.path.basename(R.YUNET_URL)), os.path.join(a.out, "yunet.onnx"))
    m = pd.read_csv(os.path.join(ROOT, os.path.dirname(a.ckpt), "metrics_all.csv"))
    m = m[(m.split == "test") & (m.score == "fused") & (m.op == "eer")]
    if "domain" in m:
        m = m[m.domain == "all"]
    test = {r.level: {"accuracy": round(1 - (r.APCER * r.n_spoof + r.BPCER * r.n_live) / (r.n_live + r.n_spoof), 4),
                      "apcer": round(r.APCER, 4), "bpcer": round(r.BPCER, 4)} for _, r in m.iterrows()}
    config = {
        "checkpoint": a.ckpt,
        "rois": rois,
        "input_sizes": {r: list(sizes[r]) for r in rois},
        "pos_tokens": {r: int(pos[r].shape[1]) for r in rois},
        "threshold": thresholds["fused"]["eer"],
        "test": test,
        "detector": {"file": "yunet.onnx", "input": 640, "score_threshold": R.MIN_SCORE, "nms_iou": 0.3,
                     "min_eye_distance": R.MIN_EYE_DIST, "max_side": R.DETECT_MAX_SIDE,
                     "decide_min_eye_distance": MIN_EYE_DIST_DECIDE},
        "unsure_band": UNSURE_BAND,
        "template": R.TEMPLATE.tolist(),
        "roi_rects": {k: {"rect": list(v[0]), "crop": list(v[1])} for k, v in R.ROIS.items()},
        "max_faces": 3,
        "capture_frames": 4,
        "capture_gap_ms": 300,
        "capture_timeout_ms": 6000,
    }
    session = session_config(thresholds, os.path.join(ROOT, os.path.dirname(a.ckpt)), a.far)
    if session:
        config["session"] = session
    with open(os.path.join(a.out, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    for f in sorted(os.listdir(a.out)):
        print(f"{f:22s} {os.path.getsize(os.path.join(a.out, f)) / 1e6:8.2f} MB")


if __name__ == "__main__":
    main()

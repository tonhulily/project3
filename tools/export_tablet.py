"""Export the final model for the Android tablet app.

    python tools/export_tablet.py [--ckpt results/<run>/best.pt] [--far 0.01]

The Qualcomm NPU only compiles fixed shapes, so there is one encoder graph per ROI size, sharing one weights file.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from onnx import numpy_helper  # noqa: E402

from fas.data import roi_size  # noqa: E402
from fas.train import load_checkpoint  # noqa: E402
from fas.predict import SESSION_FARS  # noqa: E402
from tools import export_mobile  # noqa: E402
from tools.export_mobile import Encoder, Head, position_embedding  # noqa: E402

CKPT = "results/r3_multiroi_tb4_split42/best.pt"
WEIGHTS = "encoder_weights.bin"
MIN_EXTERNAL = 1024


def tensor_key(t):
    raw = numpy_helper.to_array(t).tobytes()
    return (t.data_type, tuple(t.dims), hashlib.sha1(raw).hexdigest()), raw


def share_weights(paths, out_dir):
    offsets, blob = {}, open(os.path.join(out_dir, WEIGHTS), "wb")
    pos = 0
    for p in paths:
        m = onnx.load(p)
        for t in m.graph.initializer:
            key, raw = tensor_key(t)
            if len(raw) < MIN_EXTERNAL:
                continue
            if key not in offsets:
                pad = (-pos) % 64
                blob.write(b"\0" * pad)
                pos += pad
                blob.write(raw)
                offsets[key] = (pos, len(raw))
                pos += len(raw)
            off, n = offsets[key]
            t.ClearField("raw_data")
            for f in ("float_data", "int32_data", "int64_data", "double_data"):
                t.ClearField(f)
            t.data_location = onnx.TensorProto.EXTERNAL
            del t.external_data[:]
            for k, v in (("location", WEIGHTS), ("offset", str(off)), ("length", str(n))):
                e = t.external_data.add()
                e.key, e.value = k, v
        onnx.save(m, os.path.join(out_dir, os.path.basename(p)))
    blob.close()
    return pos


def fp16_round(x):
    return x.astype(np.float16).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "android_tablet", "app", "src", "main", "assets"))
    ap.add_argument("--work", default=os.path.join(ROOT, "mobile_models", "tablet"))
    ap.add_argument("--ckpt", default=CKPT, help="checkpoint, relative to the project folder")
    ap.add_argument("--far", type=float, choices=SESSION_FARS, default=SESSION_FARS[0])
    a = ap.parse_args()
    for d in (a.out, a.work):
        os.makedirs(d, exist_ok=True)
    common = os.path.join(a.work, "common")
    export_mobile.main(["--ckpt", a.ckpt, "--far", str(a.far), "--out", common, "--work", a.work])
    with open(os.path.join(common, "model_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    if "session" not in config:
        raise SystemExit(f"{a.ckpt} has no session rule; the tablet app needs one (run tools/calibrate.py)")
    for f in os.listdir(a.out):
        if f.endswith((".onnx", ".bin", ".json")):
            os.remove(os.path.join(a.out, f))

    model, cfg, _ = load_checkpoint(os.path.join(ROOT, a.ckpt), "cpu")
    rois = list(cfg.rois)
    enc, head = Encoder(model).eval(), Head(model).eval()
    sizes = {r: roi_size(r, cfg.face_size) for r in rois}
    pos = {r: position_embedding(model.vit, *sizes[r]) for r in rois}

    shapes = sorted({sizes[r] for r in rois})
    files = {}
    for h, w in shapes:
        r = next(k for k in rois if sizes[k] == (h, w))
        path = os.path.join(a.work, f"encoder_{h}x{w}.onnx")
        with torch.no_grad():
            torch.onnx.export(enc, (torch.rand(1, 3, h, w), pos[r]), path, input_names=["x", "pos"],
                              output_names=["token"], opset_version=17, dynamo=False)
        files[f"{h}x{w}"] = path
        print(f"exported {os.path.basename(path)}")
    total = share_weights(list(files.values()), a.out)
    print(f"{WEIGHTS}: {total / 1e6:.1f} MB shared by {len(files)} graphs")

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = {k: ort.InferenceSession(os.path.join(a.out, os.path.basename(p)), so, providers=["CPUExecutionProvider"])
            for k, p in files.items()}
    torch.manual_seed(0)
    worst_tok, worst_p32, worst_p16 = 0.0, 0.0, 0.0
    for trial in range(3):
        x = {r: torch.nn.functional.interpolate(torch.rand(1, 3, sizes[r][0] // 14, sizes[r][1] // 14),
                                                size=sizes[r], mode="bilinear").clamp(0, 1) for r in rois}
        with torch.no_grad():
            ref = torch.stack([enc(x[r], pos[r]) for r in rois], 1)
            p_ref = head(ref)[0].item()
        tok32 = np.stack([sess[f"{sizes[r][0]}x{sizes[r][1]}"].run(None, {"x": x[r].numpy(), "pos": pos[r].numpy()})[0]
                          for r in rois], 1)
        worst_tok = max(worst_tok, float(np.abs(tok32 - ref.numpy()).max()))
        with torch.no_grad():
            p32 = head(torch.from_numpy(tok32))[0].item()
            tok16 = np.stack([fp16_round(sess[f"{sizes[r][0]}x{sizes[r][1]}"].run(
                None, {"x": fp16_round(x[r].numpy()), "pos": fp16_round(pos[r].numpy())})[0]) for r in rois], 1)
            p16 = head(torch.from_numpy(tok16))[0].item()
        worst_p32, worst_p16 = max(worst_p32, abs(p32 - p_ref)), max(worst_p16, abs(p16 - p_ref))
        print(f"trial {trial}: P(spoof) PyTorch {p_ref:.4f} · ONNX fp32 {p32:.4f} · fp16 inputs {p16:.4f}")
    print(f"max |token diff| {worst_tok:.2e}, max |dP| fp32 {worst_p32:.2e}, fp16 inputs {worst_p16:.2e}")
    assert worst_tok < 1e-3 and worst_p32 < 1e-4, "fixed-shape encoders do not match PyTorch"

    for f in ["head.onnx", "yunet.onnx"] + [f"pos_{r}.bin" for r in rois]:
        shutil.copy(os.path.join(common, f), os.path.join(a.out, f))
    config["encoders"] = {k: os.path.basename(p) for k, p in files.items()}
    config["encoder_weights"] = WEIGHTS
    with open(os.path.join(a.out, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    for f in sorted(os.listdir(a.out)):
        print(f"{f:24s} {os.path.getsize(os.path.join(a.out, f)) / 1e6:8.2f} MB")


if __name__ == "__main__":
    main()

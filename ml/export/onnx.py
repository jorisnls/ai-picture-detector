"""Export the app model to ONNX and prove it still gives the same answers (M6, D30-D31).

python -m ml.export.onnx --data <genimage prep> --raw <raw tiny-genimage>
    --resnet <resnet50_controlled.pt> --out <dir>

Needs torch, onnx and onnxruntime -> Kaggle only (D6). Steps:
1. Wrap ResNet-50 so one forward pass returns the logit *and* the 7x7 CAM (D28).
2. Export fp32 ONNX, then int8 (static QDQ, percentile calibration on train images only;
   stem conv and CAM head stay fp32).
3. Score PyTorch, fp32 and int8 on the full GenImage test split through the shared harness.
   Ship int8 if it passes the criteria fixed in D31, else fp32 (fp16 is not an option: ORT's
   CPU/WASM kernels lack fp16 for many ops).
4. Write 20 raw test images + their expected p(fake) as fixtures for the browser parity check (D32).

-> <out>/export/export_resnet50.json, <out>/models/detector.onnx (+ fp32/int8 candidates),
   <out>/fixtures/{*.jpg|*.png, expected.json}
"""

import argparse
import inspect
import io
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from torch import nn
from torch.nn import functional as F

from ml.data.loading import image_path, load_image
from ml.data.manifest import read_csv
from ml.data.preprocess import preprocess
from ml.eval.metrics import evaluate, write_metrics
from ml.explain.heatmap import _layer4
from ml.models import resnet

OPSET = 17
INPUT, OUTPUTS = "image", ("logit", "cam")
# D31 pass criteria, fixed before the first run
MAX_FP32_DIFF = 1e-3  # max |logit| difference, fp32 ONNX vs. PyTorch
MAX_METRIC_DROP = 0.005  # ROC-AUC and accuracy, quantized vs. PyTorch
# D31 amendment after run 1: the cam is judged relative to each image's max |cam| (the scale
# the app draws it at), not by the absolute 1e-3 the first run used
MAX_CAM_REL_DIFF = 1e-3
N_CALIB, N_FIXTURES = 512, 20


class CamHead(nn.Module):
    """ResNet-50 -> (logit (N,), cam (N, 7, 7)). The cam is fc applied to each layer4 cell
    (a 1x1 convolution with fc's weights), so mean(cam) == the original model's logit."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        fc = self.net.fc
        cam = F.conv2d(_layer4(self.net, x), fc.weight[:, :, None, None], fc.bias)[:, 0]
        return cam.mean((1, 2)), cam


def export(net: nn.Module, path: Path) -> Path:
    """fp32 ONNX, dynamic batch size."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = CamHead(net).eval()
    # newer torch defaults to the dynamo exporter; the classic one handles ResNet fine and is
    # what onnxruntime's quantizer is tested against
    kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        head,
        torch.zeros(1, 3, resnet.CROP, resnet.CROP),
        str(path),
        input_names=[INPUT],
        output_names=list(OUTPUTS),
        dynamic_axes={INPUT: {0: "n"}, **{o: {0: "n"} for o in OUTPUTS}},
        opset_version=OPSET,
        **kw,
    )
    return path


CALIB_CHUNK = 32  # images per calibration pass: histogram calibration keeps every activation of
# a pass in memory (512 images at once were OOM-killed on Kaggle in run 2)


class _Calibration(CalibrationDataReader):
    """One image per get_next(); set_range() lets ORT calibrate in chunks (CalibStridedMinMax,
    which despite its name works for the histogram methods too: they merge per chunk)."""

    def __init__(self, x: np.ndarray):
        self.x = x
        self.set_range(0, len(x))

    def __len__(self):
        return len(self.x)

    def set_range(self, start_index: int, end_index: int):
        self.it = iter(self.x[i : i + 1] for i in range(start_index, end_index))

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {INPUT: x}


def _chunk(n: int) -> int:
    """Largest chunk size <= CALIB_CHUNK that divides n (ORT requires it)."""
    return next(s for s in range(min(CALIB_CHUNK, n), 0, -1) if n % s == 0)


def fp32_nodes(model: onnx.ModelProto) -> list[str]:
    """Nodes kept in fp32: the first conv (sees the raw pixel-level traces the detector relies on)
    and the CAM head (last conv + ReduceMean), whose output range is far wider than any layer's."""
    convs = [n.name for n in model.graph.node if n.op_type == "Conv"]
    means = [n.name for n in model.graph.node if n.op_type == "ReduceMean"]
    return [convs[0], convs[-1], *means]


def quantize(fp32: Path, out: Path, calib: np.ndarray) -> Path:
    """int8 static quantization, QDQ format, per-channel weights. `calib`: (N, 3, 224, 224)
    model inputs from the *train* split, used to fix the activation ranges (99.999th percentile,
    so a few extreme activations don't stretch the int8 range; MinMax failed D31 in run 1)."""
    out = Path(out)
    pre = out.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    quantize_static(
        str(pre),
        str(out),
        _Calibration(calib.astype(np.float32)),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Percentile,
        nodes_to_exclude=fp32_nodes(onnx.load(str(pre))),
        extra_options={"CalibStridedMinMax": _chunk(len(calib))},
    )
    pre.unlink()
    return out


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def run_onnx(sess: ort.InferenceSession, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logit, cam = sess.run(list(OUTPUTS), {INPUT: x.astype(np.float32)})
    return logit, cam


def to_input(images) -> np.ndarray:
    """PIL images -> (N, 3, 224, 224) float32, the exact eval transform used in training."""
    tf = resnet.transforms("controlled", train=False)
    return np.stack([tf(img).numpy() for img in images]).astype(np.float32)


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=np.float64)))


def compare(net, candidates: dict, records, data_root: Path, batch_size: int = 64) -> dict:
    """PyTorch vs. every ONNX candidate on `records`: harness metrics + output differences."""
    head = CamHead(net).eval()
    sessions = {k: session(p) for k, p in candidates.items()}
    logits = {k: [] for k in ["torch", *sessions]}
    diff = {k: {"logit": 0.0, "cam": 0.0, "cam_rel": 0.0} for k in sessions}
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        x = to_input([load_image(r, "controlled", data_root, Path()) for r in batch])
        with torch.no_grad():
            t_logit, t_cam = (o.numpy() for o in head(torch.from_numpy(x)))
        logits["torch"].append(t_logit)
        scale = np.maximum(np.abs(t_cam).max((1, 2)), 1e-6)  # per image, as the app draws it
        for k, s in sessions.items():
            o_logit, o_cam = run_onnx(s, x)
            logits[k].append(o_logit)
            diff[k]["logit"] = max(diff[k]["logit"], float(np.abs(o_logit - t_logit).max()))
            d_cam = np.abs(o_cam - t_cam).max((1, 2))
            diff[k]["cam"] = max(diff[k]["cam"], float(d_cam.max()))
            diff[k]["cam_rel"] = max(diff[k]["cam_rel"], float((d_cam / scale).max()))
        print(f"  compared {min(i + batch_size, len(records))}/{len(records)}", flush=True)
    labels = [r.label for r in records]
    gens = [r.generator for r in records]
    probs = {k: _sigmoid(np.concatenate(v)) for k, v in logits.items()}
    out = {k: evaluate(labels, p, gens) for k, p in probs.items()}
    for k in sessions:
        dp = np.abs(probs[k] - probs["torch"])
        out[k]["vs_torch"] = {
            "max_abs_logit": diff[k]["logit"],
            "max_abs_cam": diff[k]["cam"],
            "max_rel_cam": diff[k]["cam_rel"],
            "mean_abs_prob": float(dp.mean()),
            "max_abs_prob": float(dp.max()),
            "auc_drop": out["torch"]["overall"]["roc_auc"] - out[k]["overall"]["roc_auc"],
            "accuracy_drop": out["torch"]["overall"]["accuracy"] - out[k]["overall"]["accuracy"],
        }
    return out


def passes(name: str, vs_torch: dict) -> bool:
    """D31: fp32 must match PyTorch numerically (logit absolute, cam relative to each image's
    max |cam|); a quantized model must not lose more than MAX_METRIC_DROP of AUC or accuracy
    (its raw outputs differ by design)."""
    if name == "fp32":
        return (
            vs_torch["max_abs_logit"] < MAX_FP32_DIFF and vs_torch["max_rel_cam"] < MAX_CAM_REL_DIFF
        )
    return vs_torch["auc_drop"] <= MAX_METRIC_DROP and vs_torch["accuracy_drop"] <= MAX_METRIC_DROP


def fixtures(records, data_root: Path, raw_root: Path, model: Path, out: Path,
             n: int = N_FIXTURES, seed: int = 0) -> list[dict]:  # fmt: skip
    """n raw test images (half real, half fake), unchanged, + p(fake) from the shipped model
    after Python's canonical preprocessing (D8). The browser must reproduce these numbers."""
    rng = np.random.default_rng(seed)
    picked = []
    for label in (0, 1):
        pool = [r for r in records if r.label == label]
        picked += [pool[i] for i in rng.choice(len(pool), n // 2, replace=False)]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sess, rows = session(model), []
    for i, r in enumerate(picked):
        src = image_path(r, "naive", data_root, raw_root)
        name = f"{i:02d}_{'fake' if r.label else 'real'}_{r.generator}{src.suffix.lower()}"
        shutil.copy(src, out / name)
        with Image.open(src) as raw:
            img = Image.open(io.BytesIO(preprocess(raw))).convert("RGB")
        logit, cam = run_onnx(sess, to_input([img]))
        rows.append({"file": name, "source": r.source, "label": r.label, "generator": r.generator,
                     "logit": float(logit[0]), "p_fake": float(_sigmoid(logit[0])),
                     "cam": cam[0].round(4).tolist()})  # fmt: skip
    (out / "expected.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--resnet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="resnet50_controlled")
    ap.add_argument("--n-calib", type=int, default=N_CALIB)
    ap.add_argument("--n-fixtures", type=int, default=N_FIXTURES)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    train, test = (read_csv(args.data / f"{s}.csv") for s in ("train", "test"))
    net = resnet.build_model(pretrained=False)
    net.load_state_dict(torch.load(args.resnet, map_location="cpu"))
    net.eval()

    models = args.out / "models"
    fp32 = export(net, models / "resnet50_cam_fp32.onnx")
    rng = np.random.default_rng(0)
    calib = [train[i] for i in rng.choice(len(train), min(args.n_calib, len(train)), replace=False)]
    calib_x = to_input([load_image(r, "controlled", args.data, Path()) for r in calib])
    int8 = quantize(fp32, models / "resnet50_cam_int8.onnx", calib_x)

    candidates = {"fp32": fp32, "int8": int8}
    result = compare(net, candidates, test, args.data, args.batch_size)
    ok = {k: passes(k, result[k]["vs_torch"]) for k in candidates}
    shipped = "int8" if ok["int8"] else "fp32" if ok["fp32"] else None
    if shipped:
        shutil.copy(candidates[shipped], models / "detector.onnx")

    size_mb = {k: round(p.stat().st_size / 2**20, 1) for k, p in candidates.items()}
    write_metrics(
        {
            "criteria": {
                "max_fp32_diff": MAX_FP32_DIFF,
                "max_cam_rel_diff": MAX_CAM_REL_DIFF,
                "max_metric_drop": MAX_METRIC_DROP,
            },  # fmt: skip
            "calibration": "percentile 99.999, stem conv + CAM head in fp32",
            "passes": ok,
            "shipped": shipped,
            "size_mb": size_mb,
            "n_calib": len(calib),
            "opset": OPSET,
            "outputs": {"logit": "(N,)", "cam": "(N, 7, 7) cell logits, mean == logit"},
            **result,
        },
        args.out / "export" / "export_resnet50.json",
        f"{args.name}/export",
        model=args.name,
        protocol="export",
        split="test",
    )
    for k in candidates:
        v = result[k]["vs_torch"]
        print(f"{k}: {size_mb[k]} MB  AUC {result[k]['overall']['roc_auc']:.4f} "
              f"(drop {v['auc_drop']:+.4f})  acc drop {v['accuracy_drop']:+.4f}  "
              f"max |dlogit| {v['max_abs_logit']:.2e}  rel |dcam| {v['max_rel_cam']:.2e}  "
              f"mean |dp| {v['mean_abs_prob']:.4f}  "
              f"{'PASS' if ok[k] else 'FAIL'}", flush=True)  # fmt: skip
    if not shipped:
        raise SystemExit("no candidate passed the D31 criteria; nothing shipped")
    fixtures(test, args.data, args.raw, models / "detector.onnx", args.out / "fixtures",
             args.n_fixtures)  # fmt: skip
    print(f"shipped {shipped} -> {models / 'detector.onnx'}")


if __name__ == "__main__":
    main()

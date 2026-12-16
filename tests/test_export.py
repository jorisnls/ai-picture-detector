"""ONNX export: skipped locally (no torch/onnxruntime, D6), run by the Kaggle notebook."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from ml.data.loading import image_path, load_image  # noqa: E402
from ml.export import onnx as ex  # noqa: E402
from ml.models import resnet  # noqa: E402


def _net():
    torch.manual_seed(0)
    return resnet.build_model(pretrained=False).eval()


def test_cam_mean_is_the_model_logit():
    net = _net()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logit, cam = ex.CamHead(net)(x)
        ref = net(x)[:, 0]
    assert cam.shape == (2, 7, 7) and logit.shape == (2,)
    assert torch.allclose(logit, ref, atol=1e-4)
    assert torch.allclose(cam.mean((1, 2)), logit)


def test_onnx_matches_torch_and_quantize_keeps_shapes(tmp_path):
    net = _net()
    x = np.random.default_rng(0).normal(size=(3, 3, 224, 224)).astype(np.float32)
    fp32 = ex.export(net, tmp_path / "m.onnx")
    logit, cam = ex.run_onnx(ex.session(fp32), x)
    with torch.no_grad():
        t_logit, t_cam = ex.CamHead(net)(torch.from_numpy(x))
    assert np.abs(logit - t_logit.numpy()).max() < ex.MAX_FP32_DIFF
    rel = np.abs(cam - t_cam.numpy()).max((1, 2)) / np.abs(t_cam.numpy()).max((1, 2))
    assert rel.max() < ex.MAX_CAM_REL_DIFF
    int8 = ex.quantize(fp32, tmp_path / "q.onnx", x)
    q_logit, q_cam = ex.run_onnx(ex.session(int8), x)
    assert q_logit.shape == (3,) and q_cam.shape == (3, 7, 7)
    assert int8.stat().st_size < fp32.stat().st_size / 2
    kept = ex.fp32_nodes(onnx.load(str(fp32)))
    assert len(kept) == 3 and "ReduceMean" in kept[-1]


def test_calibration_chunks_divide_the_image_count():
    assert [ex._chunk(n) for n in (512, 4, 3, 100, 31)] == [32, 4, 3, 25, 31]
    reader = ex._Calibration(np.zeros((6, 3, 2, 2), np.float32))
    reader.set_range(2, 4)
    assert len(reader) == 6 and reader.get_next() is not None
    assert reader.get_next() is not None and reader.get_next() is None


def test_passes_judges_fp32_cam_relative_to_its_scale():
    ok = {"max_abs_logit": 6e-5, "max_abs_cam": 1.2e-3, "max_rel_cam": 5e-5}
    assert ex.passes("fp32", ok)
    assert not ex.passes("fp32", {**ok, "max_rel_cam": 2e-3})
    assert not ex.passes("fp32", {**ok, "max_abs_logit": 2e-3})
    assert not ex.passes("int8", {"auc_drop": 0.18, "accuracy_drop": 0.2})


def test_main_end_to_end(prepared, tmp_path):
    raw, data, records = prepared
    ckpt = tmp_path / "r.pt"
    torch.save(_net().state_dict(), ckpt)
    out = tmp_path / "out"
    ex.main(["--data", str(data), "--raw", str(raw), "--resnet", str(ckpt), "--out", str(out),
             "--n-calib", "4", "--n-fixtures", "4", "--batch-size", "8"])  # fmt: skip
    m = json.loads((out / "export" / "export_resnet50.json").read_text())
    assert m["passes"]["fp32"] and m["shipped"] in ("int8", "fp32")
    assert {"torch", "fp32", "int8"} <= m.keys() and "per_generator" in m["torch"]
    assert (out / "models" / "detector.onnx").exists()
    rows = json.loads((out / "fixtures" / "expected.json").read_text())
    assert len(rows) == 4 and sorted(r["label"] for r in rows) == [0, 0, 1, 1]
    assert all((out / "fixtures" / r["file"]).exists() for r in rows)
    # Python's preprocessing of the raw fixture must equal the prepared (controlled) file
    sess = ex.session(out / "models" / "detector.onnx")
    by_source = {r.source: r for r in records if r.split == "test"}
    for row in rows:
        rec = by_source[row["source"]]
        assert (out / "fixtures" / row["file"]).read_bytes() == image_path(
            rec, "naive", data, raw
        ).read_bytes()
        logit, _ = ex.run_onnx(sess, ex.to_input([load_image(rec, "controlled", data, raw)]))
        assert abs(float(logit[0]) - row["logit"]) < 1e-5

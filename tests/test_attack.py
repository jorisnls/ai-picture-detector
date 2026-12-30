"""Attacks: skipped locally (no torch, D6), run by the Kaggle notebook."""

import io
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from PIL import Image  # noqa: E402

from ml.data import unseen  # noqa: E402
from ml.data.manifest import read_csv  # noqa: E402
from ml.eval.metrics import write_predictions  # noqa: E402
from ml.models import attack, resnet, robustness  # noqa: E402

LABELS = np.array([1, 1, 0, 0])
CPU = torch.device("cpu")


@pytest.fixture
def linear():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.AvgPool2d(32), torch.nn.Flatten(), torch.nn.Linear(147, 1))


@pytest.fixture
def x():
    return np.random.default_rng(0).integers(0, 256, (4, 256, 256, 3), dtype=np.uint8)


def test_scores_equal_the_eval_transform(x):
    torch.manual_seed(0)
    net = resnet.build_model(pretrained=False).eval()
    seen = attack.app_view(x)
    tf = resnet.transforms("controlled", train=False)
    with torch.no_grad():
        want = net(torch.stack([tf(Image.fromarray(s)) for s in seen])).squeeze(1).numpy()
    np.testing.assert_allclose(attack.score(net, x, CPU), want, atol=1e-4)


@pytest.mark.parametrize("eps", [1, 4])
def test_attacks_stay_in_budget_survive_png_and_move_the_right_way(linear, x, eps):
    want = np.where(LABELS == 1, -1, 1)
    clean = attack.score(linear, x, CPU)
    gain = {}
    for name, adv in {
        "fgsm": attack.fgsm(linear, x, LABELS, eps, CPU),
        "pgd": attack.pgd(linear, x, LABELS, eps, CPU),
        "noise": attack.noise(x, eps),
    }.items():
        assert adv.dtype == np.uint8 and np.abs(adv.astype(int) - x.astype(int)).max() <= eps
        buf = io.BytesIO()
        Image.fromarray(adv[0]).save(buf, format="PNG")
        assert (np.asarray(Image.open(buf)) == adv[0]).all()
        gain[name] = want * (attack.score(linear, adv, CPU) - clean)
    assert (gain["fgsm"] > 0).all()
    assert (gain["pgd"] >= gain["fgsm"] - 1e-3).all()
    assert (gain["fgsm"] > gain["noise"]).all()


def test_entrypoint(prepared, synthbuster_tree, tmp_path):
    raw, data, _ = prepared
    un, out = tmp_path / "unseen", tmp_path / "out"
    unseen.build(*synthbuster_tree, un, openfake=False, workers=1)
    torch.manual_seed(0)
    net = resnet.build_model(pretrained=False)
    torch.save(net.state_dict(), tmp_path / "m.pt")
    ref = []
    for csv, root in ((data / "test.csv", data), (un / "unseen.csv", un)):
        records = read_csv(csv)
        probs = resnet.predict(net, records, "controlled", root, root, num_workers=0, device="cpu")
        ref.append(tmp_path / csv.name)
        write_predictions([str(root / r.path) for r in records], [r.label for r in records],
                          [r.generator for r in records], probs, ref[-1])  # fmt: skip
    args = ["--data", data, "--unseen", un, "--genimage-raw", raw, "--synthbuster",
            synthbuster_tree[0], "--raise-dir", synthbuster_tree[1], "--work", tmp_path / "w",
            "--resnet", tmp_path / "m.pt", "--surrogate", tmp_path / "m.pt", "--reference", *ref,
            "--threshold", "0.5", "--n-attack", "2", "--num-workers", "0",
            "--out", out]  # fmt: skip
    robustness.main([str(a) for a in args])
    r = json.loads((out / "robustness_resnet50_v2.json").read_text())
    a = json.loads((out / "attack_resnet50_v2.json").read_text())
    assert r["reference_check"]["images_with_other_pixels"] == 0 and len(r["conditions"]) == 12
    assert set(a["attacks"]["pgd"]) == {"1", "2", "4", "8"} and a["n"] == 4
    rows = json.loads((out / "fixtures" / "expected.json").read_text())
    assert rows and all((out / "fixtures" / f["file"]).exists() for f in rows)

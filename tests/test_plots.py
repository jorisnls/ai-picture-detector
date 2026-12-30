import json

import numpy as np

from ml.eval import plots
from ml.eval.metrics import evaluate, write_metrics
from ml.eval.protocol import cross_generator, run_logo

LABELS = [0, 1] * 4
GENS = ["adm"] * 4 + ["biggan"] * 4


def _run(tmp_path, name, probs):
    path = tmp_path / f"{name}.json"
    write_metrics(evaluate(LABELS, probs, GENS), path, name)
    return path


def test_plots_for_one_and_two_experiments(tmp_path):
    a = _run(tmp_path, "naive", [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.6, 0.4])
    b = _run(tmp_path, "controlled", [0.4, 0.6] * 4)
    for files in ([a], [a, b]):
        out = tmp_path / f"plots{len(files)}"
        written = plots.main([*map(str, files), "--out", str(out)])
        assert {p.name for p in written} == {"per_generator_accuracy.png", "reliability.png"}
        assert all(p.stat().st_size > 1000 for p in written)


def test_logo_plot(tmp_path, logo_records):
    summary_dir = tmp_path / "dummy"
    run_logo(logo_records, lambda tr, va, te: [0.7 if r.label else 0.3 for r in te], summary_dir,
             "dummy")  # fmt: skip
    written = plots.main([str(summary_dir / "logo_summary.json"), "--out", str(tmp_path / "p")])
    assert [p.name for p in written] == ["logo_dummy.png"]
    assert written[0].stat().st_size > 1000


def test_shortcut_plot(tmp_path):
    files = []
    for tr in ("naive", "controlled"):
        for te in ("naive", "controlled"):
            path = tmp_path / f"{tr}_{te}.json"
            write_metrics(evaluate(LABELS, [0.3, 0.7] * 4, GENS), path, f"r_{tr}__{te}",
                          train_pipeline=tr, test_pipeline=te)  # fmt: skip
            files.append(str(path))
    written = plots.main([*files, "--out", str(tmp_path / "p")])
    assert "shortcut.png" in {p.name for p in written}


def test_logo_compare_and_cross_generator_plots(tmp_path, logo_records):
    files = []
    for name, p in (("model_a", 0.7), ("model_b", 0.6)):
        run_logo(logo_records, lambda tr, va, te, p=p: [p if r.label else 0.3 for r in te],
                 tmp_path / name, name)  # fmt: skip
        files.append(str(tmp_path / name / "logo_summary.json"))
    cross_generator(logo_records, lambda tr, va, te: [0.7 if r.label else 0.3 for r in te],
                    tmp_path / "cross", "model_a")  # fmt: skip
    files.append(str(tmp_path / "cross" / "cross_generator_summary.json"))
    written = plots.main([*files, "--out", str(tmp_path / "p")])
    names = {p.name for p in written}
    assert {"logo_compare.png", "cross_model_a.png"} <= names
    assert all(p.stat().st_size > 1000 for p in written)


def test_unseen_plot(tmp_path):
    labels = [0, 0, 1, 1, 1, 1, 0, 1, 1]
    gens = ["raise", "raise", "dalle3", "dalle3", "sdxl", "sdxl", "docci", "flux", "flux"]
    pools = ["sb"] * 6 + ["of"] * 3
    files = []
    for name in ("model_a", "model_b"):
        path = tmp_path / f"{name}.json"
        m = evaluate(labels, [0.2, 0.6, 0.7, 0.4, 0.9, 0.8, 0.3, 0.6, 0.2], gens, pools=pools)
        groups = {"sb": ["dalle3", "raise", "sdxl"], "of": ["docci", "flux"]}
        write_metrics(m, path, f"{name}/unseen", protocol="unseen", pools=groups,
                      real_groups=["docci", "raise"])  # fmt: skip
        files.append(str(path))
    written = plots.main([*files, "--out", str(tmp_path / "p")])
    assert [p.name for p in written] == ["unseen.png"]
    order = plots.unseen_order(json.loads((tmp_path / "model_a.json").read_text()))
    assert [g for g, _ in order["sb"]] == ["sdxl", "dalle3", "raise"]  # reals last
    assert order["of"][-1] == ("docci", "real_recall")


def test_robustness_and_attack_plots(tmp_path):
    pools = ["genimage"] * 4 + ["openfake"] * 4
    conditions = {c: evaluate(LABELS, [0.3, 0.7] * 4, pools) for c in ("untouched", "JPEG 75")}
    write_metrics({"threshold": 0.5, "conditions": conditions}, tmp_path / "r.json", "r",
                  protocol="robustness")  # fmt: skip
    one = {"fake_missed": 0.5, "real_accused": 0.2}
    attacks = {a: {"1": one, "2": one} for a in plots.ATTACK_NAMES}
    write_metrics({"eps": [1, 2], "attacks": attacks}, tmp_path / "a.json", "a", protocol="attack")
    files = [str(tmp_path / "r.json"), str(tmp_path / "a.json")]
    written = plots.main([*files, "--out", str(tmp_path / "p")])
    assert [p.name for p in written] == ["robustness.png", "attack.png"]


def test_attack_examples_plot(tmp_path):
    img = np.full((256, 256, 3), 100, np.uint8)
    plots.attack_examples([(img, img + 4, 0.9, 0.1, 1)], 4, tmp_path / "e.png")
    assert (tmp_path / "e.png").stat().st_size > 1000

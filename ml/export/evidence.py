"""Every number the web page shows, collected from results/ into one JSON (M6, D30).

python -m ml.export.evidence  [--results results] [--out web/src/evidence.json]

The page hard-codes no metric: it reads this file, and this file is built only from metrics
JSONs written by the shared harness. When the model changes (M9), rerun this and the page follows.
tests/test_evidence.py fails if the committed file is out of date.
"""

import argparse
import json
from pathlib import Path

MODEL = "resnet50_v2"
FILES = {
    "test": f"v2/test_{MODEL}.json",
    "unseen": f"v2/unseen_{MODEL}.json",
    "explain": f"v2/explain/explain_{MODEL}.json",
    "export": "v2/export/export_resnet50.json",  # optional until the export notebook has run
    "robustness": f"v2/robustness/robustness_{MODEL}.json",
    "attack": f"v2/robustness/attack_{MODEL}.json",
    "data": "v2/openfake_train_summary.json",
}
REAL_GROUPS = {"docci": "DOCCI (varied photos, 2023)", "raise": "RAISE (camera RAW photos)"}


def _load(results: Path, key: str) -> dict | None:
    p = results / FILES[key]
    return json.loads(p.read_text()) if p.exists() else None


def histogram(reliability: dict) -> dict:
    """Reliability bins -> real and fake counts per p(fake) bin (count x share fake)."""
    real, fake = [], []
    for n, f in zip(reliability["count"], reliability["frac_fake"], strict=True):
        f = 0.0 if f is None else f
        fake.append(round(n * f))
        real.append(n - round(n * f))
    return {"edges": reliability["edges"], "real": real, "fake": fake}


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def robustness(damage: dict, attack: dict) -> dict:
    """What the page says about re-saved images (D38) and about attacks (D39)."""
    at = {c: m["per_generator"] for c, m in damage["conditions"].items()}
    eps = attack["eps"][0]
    worst = attack["attacks"]["pgd"][str(eps)]
    return {
        "caught": {
            p: {c: _r(at[c][p]["fake_recall"]) for c in ("untouched", "upload")}
            for p in ("genimage", "openfake")
        },
        "tiny_real_recall": _r(at["shrunk to 25 %"]["genimage"]["real_recall"]),
        "attack": {
            "eps": eps,
            "fake_missed": _r(worst["fake_missed"]),
            "real_accused": _r(worst["real_accused"]),
        },
    }


def collect(results: Path) -> dict:
    test, unseen, explain, data = (_load(results, k) for k in ("test", "unseen", "explain", "data"))
    export = _load(results, "export")
    shipped = export["shipped"] if export else None
    # the histogram comes from the model the page actually runs, when it has been exported
    rel = export[shipped]["reliability"] if shipped else test["reliability"]

    pools = unseen["pools"]
    gens = unseen["per_generator"]
    unseen_pools = {}
    for pool, members in pools.items():
        fakes = [g for g in members if g not in REAL_GROUPS]
        aucs = [gens[g]["roc_auc"] for g in fakes]
        unseen_pools[pool] = {
            "mean_auc": _r(sum(aucs) / len(aucs)),
            "mean_fake_recall": _r(sum(gens[g]["fake_recall"] for g in fakes) / len(fakes)),
            "generators": [
                {"name": g, "auc": _r(v["roc_auc"]), "fake_recall": _r(v["fake_recall"])}
                for g, v in sorted(((g, gens[g]) for g in fakes), key=lambda x: -x[1]["roc_auc"])
            ],
        }
    s = explain["splice"]
    return {
        "model": MODEL,
        "threshold": test["threshold"],  # at or above: "Leans AI-generated" (D36)
        "data": {
            "train": test["n_train"],
            "openfake_generators": sum("fake" in c for c in data["counts"]["train"].values()),
        },
        "sources": {k: f"results/{FILES[k]}" for k in FILES if _load(results, k) is not None},
        "test": {
            "n": test["overall"]["n"],
            "accuracy": _r(test["overall"]["accuracy"]),
            "roc_auc": _r(test["overall"]["roc_auc"]),
            "ece": _r(test["overall"]["ece"]),
            "per_generator": {
                g: {"accuracy": _r(v["accuracy"]), "roc_auc": _r(v["roc_auc"])}
                for g, v in sorted(test["per_generator"].items())
            },
        },
        "histogram": {**histogram(rel), "model": shipped or "pytorch"},
        "unseen": {
            "pools": unseen_pools,
            "real_photos": {
                g: {"label": REAL_GROUPS[g], "real_recall": _r(gens[g]["real_recall"])}
                for g in REAL_GROUPS
            },
        },
        "heatmap": {
            "pointing_game": _r(s["pointing_game"]["one_pass"]),
            "random_backbone": _r(s["pointing_game"]["random_backbone"]),
            "n": s["n"],
        },
        "robustness": robustness(_load(results, "robustness"), _load(results, "attack")),
        "export": None
        if not export
        else {
            "shipped": shipped,
            "size_mb": export["size_mb"][shipped],
            "auc_drop": _r(export[shipped]["vs_torch"]["auc_drop"], 4),
        },
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("web/src/evidence.json"))
    args = ap.parse_args(argv)
    args.out.write_text(json.dumps(collect(args.results), indent=1) + "\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

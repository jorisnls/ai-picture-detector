"""Entrypoint: may the retrained model replace the live one? (ship rule fixed in D36)

python -m ml.eval.ship --results results/v2

Reads the metrics JSONs of the final model, prints one line per check, writes ship_rule.json.
Export and browser parity have their own limits (D31, D32) and are checked at those steps.
"""

import argparse
import json
from pathlib import Path

from ml.eval.metrics import write_metrics

NAME = "resnet50_v2"


def checks(test: dict, unseen: dict, explain: dict) -> dict:
    """name -> {value, needed, ok}"""
    gens = unseen["per_generator"]
    fakes = [g for g in unseen["pools"]["openfake"] if g not in unseen["real_groups"]]
    new_auc = sum(gens[g]["roc_auc"] for g in fakes) / len(fakes)
    pointing = explain["splice"]["pointing_game"]
    needed = {
        "mean_auc_2025_26_generators": (new_auc, 0.70),
        "docci_reals_kept": (gens["docci"]["real_recall"], 0.85),
        "raise_reals_kept": (gens["raise"]["real_recall"], 0.80),
        "genimage_test_auc": (test["overall"]["roc_auc"], 0.95),
        "heatmap_pointing_game": (pointing["one_pass"], 0.60),
    }
    out = {k: {"value": v, "needed": n, "ok": v >= n} for k, (v, n) in needed.items()}
    rand = pointing["random_backbone"]
    out["heatmap_beats_random_backbone"] = {
        "value": pointing["one_pass"], "needed": rand, "ok": pointing["one_pass"] > rand,
    }  # fmt: skip
    return out


def main(argv=None) -> bool:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args(argv)
    files = (f"test_{NAME}", f"unseen_{NAME}", f"explain/explain_{NAME}")
    result = checks(*(json.loads((args.results / f"{f}.json").read_text()) for f in files))
    ship = all(c["ok"] for c in result.values())
    for k, c in result.items():
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {k}: {c['value']:.3f} (needed {c['needed']:.3f})")
    print("SHIP" if ship else "KEEP THE CURRENT MODEL")
    write_metrics({"checks": result, "ship": ship}, args.results / "ship_rule.json",
                  f"{NAME}/ship_rule")  # fmt: skip
    return ship


if __name__ == "__main__":
    main()

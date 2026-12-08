"""Entrypoint: predictions CSV -> metrics JSON.

python -m ml.eval.evaluate --predictions preds.csv --name resnet50_controlled [--out results]
"""

import argparse
from pathlib import Path

from ml.eval.metrics import THRESHOLD, evaluate, read_predictions, write_metrics


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    args = ap.parse_args(argv)

    p = read_predictions(args.predictions)
    metrics = evaluate(p["labels"], p["probs"], p["generators"], args.threshold)
    out = args.out / f"{args.name}.json"
    write_metrics(metrics, out, args.name, predictions=args.predictions.name)
    o = metrics["overall"]
    auc = "n/a" if o["roc_auc"] is None else f"{o['roc_auc']:.3f}"
    print(f"{args.name}: acc {o['accuracy']:.3f}  auc {auc}  ece {o['ece']:.3f}  -> {out}")


if __name__ == "__main__":
    main()

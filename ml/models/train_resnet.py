"""Entrypoint: ResNet-50 baseline + shortcut experiment (M3).

python -m ml.models.train_resnet --data <prep output> --raw <tiny-genimage root> --out <dir>
    [--logo]

Default: train one model per pipeline (naive, controlled), score each on both test pipelines
-> 4 metrics JSONs resnet50_<train>__test_<test>.json (D16).
--logo: controlled pipeline through leave-one-generator-out -> <out>/logo_resnet50/ (D17).
"""

import argparse
from pathlib import Path

import torch

from ml.data.loading import MODES
from ml.data.manifest import SPLITS, read_csv
from ml.data.prepare import DEFAULT_SLUG
from ml.eval.metrics import write_metrics, write_predictions
from ml.eval.protocol import evaluate_records, run_logo
from ml.models.resnet import DEFAULTS, make_fit_predict, predict, train


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="ml.data.prepare output dir")
    ap.add_argument("--raw", type=Path, required=True, help="raw tiny-genimage root")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--logo", action="store_true")
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args(argv)

    records = [r for s in SPLITS for r in read_csv(args.data / f"{s}.csv")]
    roots = {"data_root": args.data, "raw_root": args.raw}
    hp = {**DEFAULTS, "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr}
    info = {"model": "resnet50", "pretrained": "IMAGENET1K_V2", "raw_slug": DEFAULT_SLUG, **hp}
    run_kw = {**hp, "num_workers": args.num_workers}

    if args.logo:
        fit_predict = make_fit_predict("controlled", **roots, **run_kw)
        out = args.out / "logo_resnet50"
        run_logo(records, fit_predict, out, "resnet50_controlled", pipeline="controlled", **info)
        print(f"LOGO done -> {out}")
        return

    by_split = {s: [r for r in records if r.split == s] for s in SPLITS}
    for train_mode in MODES:
        model = train(by_split["train"], by_split["val"], train_mode, **roots, **run_kw)
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), args.out / f"resnet50_{train_mode}.pt")
        for test_mode in MODES:
            test = by_split["test"]
            probs = predict(model, test, test_mode, **roots, num_workers=args.num_workers)
            name = f"resnet50_{train_mode}__test_{test_mode}"
            write_predictions([r.path for r in test], [r.label for r in test],
                              [r.generator for r in test], probs,
                              args.out / "predictions" / f"{name}.csv")  # fmt: skip
            m = evaluate_records(test, probs)
            write_metrics(m, args.out / f"{name}.json", name, train_pipeline=train_mode,
                          test_pipeline=test_mode, **info)  # fmt: skip
            o = m["overall"]
            print(f"{name}: acc {o['accuracy']:.3f}  auc {o['roc_auc']:.3f}  "
                  f"fake_recall {o['fake_recall']:.3f}  real_recall {o['real_recall']:.3f}  "
                  f"ece {o['ece']:.3f}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()

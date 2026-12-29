"""Entrypoint: retrain the ResNet-50 on GenImage + OpenFake (M9, D34-D36).

python -m ml.models.train_v2 --genimage <prep output> --openfake <openfake_train output>
    --unseen <unseen output> --out <dir>

1. Dev comparison: train without the dev generators, with and without random degradation, and
   score them on the dev generators. The better variant wins (tie: the degraded one).
2. Retrain the winner on everything, dev generators included.
3. Set the verdict threshold on validation reals.
4. Score once on the GenImage test split and the unseen set. Nothing above looks at either.
-> dev_{plain,degraded}.json, resnet50_v2.pt and, for the final model, val_, test_, unseen_ and
   unseen_formats_resnet50_v2.json (at the threshold) + unseen_t050_resnet50_v2.json (at 0.5,
   comparable with M4)
"""

import argparse
import random
from dataclasses import replace
from pathlib import Path

import torch

from ml.data.manifest import FAKE, REAL, Record, read_csv
from ml.data.openfake_train import REAL_SOURCES
from ml.eval.metrics import evaluate, threshold_for_false_alarms, write_metrics, write_predictions
from ml.eval.protocol import evaluate_records
from ml.models.resnet import DEFAULTS, predict, train
from ml.models.score_unseen import write_unseen

NAME = "resnet50_v2"
DEV_GROUPS = ("gpt-image-1", "midjourney-6", "imagen-4.0", "hidream-i1-full", "flux.2-")
TIE = 0.01  # dev AUC difference below which the degraded variant is preferred
MAX_FALSE_ALARMS = 0.05


def dev_group(generator: str) -> str | None:
    """Dev group of a generator, None if it isn't one. The Flux.2 models count as one group."""
    for g in DEV_GROUPS:
        if generator == g or (g.endswith("-") and generator.startswith(g)):
            return g.rstrip("-")
    return None


def dev_split(train_records, val_records, seed: int = 0):
    """-> (train and val without the dev generators, dev set).

    Train loses as many OpenFake reals as it loses fakes, so it stays balanced. The dev set is
    every dev fake plus the OpenFake validation reals (never trained on)."""
    dev_fakes = [r for r in train_records + val_records if dev_group(r.generator)]
    train_kept = [r for r in train_records if not dev_group(r.generator)]
    n_drop = len(train_records) - len(train_kept)
    reals = [r for r in train_kept if r.label == REAL and r.generator in REAL_SOURCES]
    dropped = {r.path for r in random.Random(seed).sample(reals, min(n_drop, len(reals)))}
    train_kept = [r for r in train_kept if r.path not in dropped]
    val_kept = [r for r in val_records if not dev_group(r.generator)]
    val_reals = [r for r in val_records if r.label == REAL and r.generator in REAL_SOURCES]
    dev = [replace(r, generator=dev_group(r.generator)) for r in dev_fakes] + val_reals
    return train_kept, val_kept, dev


def score_dev(dev, probs) -> dict:
    labels, gens = [r.label for r in dev], [r.generator for r in dev]
    m = evaluate(labels, probs, gens, pools=["dev"] * len(dev))
    aucs = [v["roc_auc"] for v in m["per_generator"].values() if v["roc_auc"] is not None]
    return {"mean_dev_auc": sum(aucs) / len(aucs), **m}


def pick_variant(plain_auc: float, degraded_auc: float) -> str:
    return "plain" if plain_auc - degraded_auc >= TIE else "degraded"


def real_source(r: Record) -> str:
    """GenImage reals carry the name of their generator subset (D9); they are all ImageNet."""
    return r.generator if r.generator in (*REAL_SOURCES, "docci", "raise") else "imagenet"


def by_format(records, probs, threshold: float) -> dict:
    """Scores per label, source and original file format: does the old format still matter?"""
    groups = [f"{'fake' if r.label == FAKE else real_source(r)}:{r.orig_format}" for r in records]
    return evaluate([r.label for r in records], probs, groups, threshold)


def _absolute(root: Path) -> dict[str, list[Record]]:
    """Manifests of one source with absolute image paths, so sources can be mixed."""
    root = Path(root).resolve()
    out = {}
    for s in ("train", "val", "test"):
        if (root / f"{s}.csv").exists():
            out[s] = [replace(r, path=str(root / r.path)) for r in read_csv(root / f"{s}.csv")]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--genimage", type=Path, required=True)
    ap.add_argument("--openfake", type=Path, required=True)
    ap.add_argument("--unseen", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    ap.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    genimage, openfake = _absolute(args.genimage), _absolute(args.openfake)
    train_records = genimage["train"] + openfake["train"]
    val_records = genimage["val"] + openfake["val"]
    hp = {**DEFAULTS, "epochs": args.epochs, "batch_size": args.batch_size}
    info = {"model": "resnet50", "pretrained": "IMAGENET1K_V2",
            "train_data": ["genimage", "openfake core/train"], **hp}  # fmt: skip

    def fit(tr, va, degraded):
        return train(tr, va, "controlled", "/", "/", **hp,
                     num_workers=args.num_workers, degraded=degraded)  # fmt: skip

    def score(model, records, root="/"):
        return predict(model, records, "controlled", root, root, num_workers=args.num_workers)

    # 1. dev comparison
    dev_train, dev_val, dev = dev_split(train_records, val_records)
    print(f"dev comparison: {len(dev_train)} train images, {len(dev)} dev images", flush=True)
    aucs = {}
    for variant in ("plain", "degraded"):
        model = fit(dev_train, dev_val, variant == "degraded")
        m = score_dev(dev, score(model, dev))
        aucs[variant] = m["mean_dev_auc"]
        write_metrics(m, args.out / f"dev_{variant}.json", f"{NAME}_{variant}/dev",
                      protocol="dev", n_train=len(dev_train), **info)  # fmt: skip
        print(f"dev {variant}: mean AUC {aucs[variant]:.3f}", flush=True)
        del model
    variant = pick_variant(aucs["plain"], aucs["degraded"])
    print(f"-> {variant}", flush=True)

    # 2. final model
    model = fit(train_records, val_records, variant == "degraded")
    torch.save(model.state_dict(), args.out / f"{NAME}.pt")
    info |= {"variant": variant, "dev_auc": aucs, "n_train": len(train_records)}

    # 3. threshold from validation reals
    val_probs = score(model, val_records)
    reals = {}
    for r, p in zip(val_records, val_probs, strict=True):
        if r.label == REAL:
            reals.setdefault(real_source(r), []).append(p)
    threshold = threshold_for_false_alarms(reals, MAX_FALSE_ALARMS)
    info |= {"max_false_alarms": MAX_FALSE_ALARMS}
    print(f"threshold {threshold:.2f}", flush=True)
    write_metrics(by_format(val_records, val_probs, threshold), args.out / f"val_{NAME}.json",
                  f"{NAME}/val", protocol="val_by_format", **info)  # fmt: skip

    # 4. the one look at the test sets
    test = genimage["test"]
    probs = score(model, test)
    write_predictions([r.path for r in test], [r.label for r in test],
                      [r.generator for r in test], probs,
                      args.out / "predictions" / f"test_{NAME}.csv")  # fmt: skip
    m = evaluate_records(test, probs, threshold)
    write_metrics(m, args.out / f"test_{NAME}.json", NAME, protocol="test", **info)
    o = m["overall"]
    print(f"GenImage test: acc {o['accuracy']:.3f}  auc {o['roc_auc']:.3f}", flush=True)

    unseen = read_csv(args.unseen / "unseen.csv")
    probs = score(model, unseen, args.unseen)
    write_unseen(NAME, unseen, probs, args.out, threshold, **info)
    write_unseen(f"t050_{NAME}", unseen, probs, args.out, **info)
    write_metrics(by_format(unseen, probs, threshold),
                  args.out / f"unseen_formats_{NAME}.json", f"{NAME}/unseen_formats",
                  protocol="unseen_by_format", **info)  # fmt: skip
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

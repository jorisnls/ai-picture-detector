"""Entrypoint: CLIP embeddings + linear probe (M4).

python -m ml.models.train_clip --data <prep output> --out <dir> --backbone vit-b16|vit-l14

1. Extract embeddings for every record (cached in <out>/embeddings/<backbone>.npz)
2. Probe trained on all train generators -> clip_<backbone>.json + predictions CSV
3. Leave-one-generator-out             -> logo_clip_<backbone>/
4. Cross-generator matrix              -> cross_clip_<backbone>/
"""

import argparse
from pathlib import Path

from ml.data.manifest import SPLITS, read_csv
from ml.eval.metrics import write_metrics, write_predictions
from ml.eval.protocol import cross_generator, evaluate_records, run_logo
from ml.models import clip, probe


def main(argv=None, config=None) -> None:
    """`config`: tiny CLIPVisionConfig for tests (random weights, no download)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="ml.data.prepare output dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backbone", choices=sorted(clip.BACKBONES), required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args(argv)

    records = [r for s in SPLITS for r in read_csv(args.data / f"{s}.csv")]
    cache = args.out / "embeddings" / f"{args.backbone}.npz"
    if not cache.exists():
        encoder = clip.load_encoder(args.backbone, config)
        X = clip.extract(records, encoder, args.data, args.batch_size, args.num_workers)
        clip.save(cache, records, X)
    embeddings = clip.load(cache)
    print(f"{len(embeddings)} embeddings, dim {next(iter(embeddings.values())).shape[0]}")

    name = f"clip_{args.backbone}"
    info = {"model": name, "backbone": args.backbone, "hf_id": clip.BACKBONES[args.backbone],
            "crop": clip.CROP, "probe": "standardize + logistic regression", "C": probe.C,
            "pipeline": "controlled"}  # fmt: skip
    fit_predict = probe.make_fit_predict(embeddings)

    by_split = {s: [r for r in records if r.split == s] for s in SPLITS}
    test = by_split["test"]
    probs = fit_predict(by_split["train"], by_split["val"], test)
    write_predictions([r.path for r in test], [r.label for r in test],
                      [r.generator for r in test], probs,
                      args.out / "predictions" / f"{name}.csv")  # fmt: skip
    o = write_metrics(evaluate_records(test, probs), args.out / f"{name}.json", name, **info)
    o = o["overall"]
    print(f"{name}: acc {o['accuracy']:.3f}  auc {o['roc_auc']:.3f}  "
          f"fake_recall {o['fake_recall']:.3f}  ece {o['ece']:.3f}", flush=True)  # fmt: skip

    logo = run_logo(records, fit_predict, args.out / f"logo_{name}", name, **info)
    print(f"LOGO mean held-out acc {logo['mean_held_out']['accuracy']:.3f}  "
          f"seen {logo['mean_seen']['accuracy']:.3f}", flush=True)  # fmt: skip
    cross_generator(records, fit_predict, args.out / f"cross_{name}", name, **info)
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

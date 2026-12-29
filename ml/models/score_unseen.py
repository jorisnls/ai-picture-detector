"""Entrypoint: score the frozen models on the unseen-generator test set (M4 phase B).

python -m ml.models.score_unseen --data <genimage prep> --unseen <ml.data.unseen output>
    --clip-cache <dir with embeddings/<backbone>.npz> --resnet <resnet50_controlled.pt> --out <dir>

Nothing is trained on unseen data. CLIP probes are refit on the GenImage train split exactly as
in train_clip (deterministic); ResNet is the M3 controlled checkpoint.
-> unseen_<model>.json per model (pooled-reals scoring, D25) + predictions CSV.
"""

import argparse
from pathlib import Path

import torch

from ml.data.manifest import read_csv
from ml.data.unseen import pool
from ml.eval.metrics import THRESHOLD, evaluate, scores, write_metrics, write_predictions
from ml.models import clip, probe, resnet


def write_unseen(name, records, probs, out: Path, threshold=THRESHOLD, **info) -> dict:
    labels, gens = [r.label for r in records], [r.generator for r in records]
    write_predictions([r.path for r in records], labels, gens, probs,
                      out / "predictions" / f"unseen_{name}.csv")  # fmt: skip
    pools = [pool(r) for r in records]
    m = evaluate(labels, probs, gens, threshold, pools)
    reals = sorted({r.generator for r in records if r.label == 0})
    # pool -> its generators; reverse order puts synthbuster (older generators) first in charts
    groups = {
        p: sorted({g for g, q in zip(gens, pools, strict=True) if q == p})
        for p in sorted(set(pools), reverse=True)
    }
    write_metrics(m, out / f"unseen_{name}.json", f"{name}/unseen", protocol="unseen",
                  pools=groups, real_groups=reals, **info)  # fmt: skip
    o = m["overall"]
    print(f"unseen {name}: auc {o['roc_auc']:.3f}  fake_recall {o['fake_recall']:.3f}  "
          f"real_recall {o['real_recall']:.3f}", flush=True)  # fmt: skip
    return m


def fit_probe(backbone: str, train, clip_cache: Path):
    """Refit the GenImage probe from the cached embeddings, exactly as train_clip does
    (deterministic, so it is the same probe). -> (probe, cached embeddings)."""
    cached = clip.load(Path(clip_cache) / "embeddings" / f"{backbone}.npz")
    return probe.fit(probe.stack(cached, train), [r.label for r in train]), cached


def score_clip(backbone, train, test, records, args, config=None) -> None:
    p, cached = fit_probe(backbone, train, args.clip_cache)
    acc = scores([r.label for r in test], probe.predict(p, probe.stack(cached, test)))["accuracy"]
    print(f"clip_{backbone}: GenImage test acc {acc:.3f} (sanity: matches results/clip/)")
    cache = args.out / "embeddings" / f"unseen_{backbone}.npz"
    if not cache.exists():
        encoder = clip.load_encoder(backbone, config)
        X = clip.extract(records, encoder, args.unseen, args.batch_size, args.num_workers)
        clip.save(cache, records, X)
    emb = clip.load(cache)
    write_unseen(f"clip_{backbone}", records, probe.predict(p, probe.stack(emb, records)),
                 args.out, model=f"clip_{backbone}", backbone=backbone,
                 hf_id=clip.BACKBONES[backbone], genimage_test_accuracy=acc)  # fmt: skip


def score_resnet(records, args) -> None:
    model = resnet.build_model(pretrained=False)
    model.load_state_dict(torch.load(args.resnet, map_location="cpu"))
    probs = resnet.predict(model, records, "controlled", args.unseen, args.unseen,
                           num_workers=args.num_workers)  # fmt: skip
    write_unseen("resnet50_controlled", records, probs, args.out, model="resnet50",
                 checkpoint=args.resnet.name)  # fmt: skip


def main(argv=None, config=None) -> None:
    """`config`: tiny CLIPVisionConfig for tests (random weights, no download)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--unseen", type=Path, required=True)
    ap.add_argument("--clip-cache", type=Path, required=True)
    ap.add_argument("--resnet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backbones", nargs="+", default=sorted(clip.BACKBONES))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args(argv)

    train, test = (read_csv(args.data / f"{s}.csv") for s in ("train", "test"))
    records = read_csv(args.unseen / "unseen.csv")
    score_resnet(records, args)
    for backbone in args.backbones:
        score_clip(backbone, train, test, records, args, config)
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

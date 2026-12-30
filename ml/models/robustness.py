"""Entrypoint: how the live model copes with everyday damage and with attacks (M7, D38-D39).

python -m ml.models.robustness --data <genimage prep> --unseen <unseen output>
    --genimage-raw <dir> --synthbuster <dir> --raise-dir <dir> --work <scratch dir>
    --resnet <resnet50_v2.pt> --surrogate <resnet50_controlled.pt>
    --reference <test predictions csv> <unseen predictions csv> --threshold 0.82 --out <dir>

Nothing is trained or tuned. Stops if the untouched originals don't give exactly the stored
prepared pixels, or if those don't reproduce the reference predictions. -> robustness_<name>.json, attack_<name>.json, attack_examples.png,
predictions/*.csv, fixtures/{*.png, expected.json} (attacked images for the browser check)
"""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.data import perturb
from ml.data.manifest import read_csv
from ml.data.originals import balanced, locate, pool_name, sample, with_raise_files
from ml.data.preprocess import crop
from ml.eval.metrics import (
    attack_success,
    evaluate,
    read_predictions,
    write_metrics,
    write_predictions,
)
from ml.eval.plots import attack_examples
from ml.models import attack, resnet

NAME = "resnet50_v2"
MAX_REFERENCE_DIFF = 0.01
N_ATTACK = 500  # per label
EPS = (1, 2, 4, 8)
EPS_SHOWN = 4  # re-save test, example figure and browser fixtures
RESAVES = {"JPEG 75": lambda im: perturb.jpeg(im, 75),
           "shrunk to 50 %": lambda im: perturb.shrink(im, 0.5)}  # fmt: skip


class Damaged(Dataset):
    """One original -> (n_conditions, 256, 256, 3): what the model sees under every condition."""

    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as img:
            img = img.convert("RGB")
        return np.stack([attack.app_view_pil(fn(img)) for fn in perturb.CONDITIONS.values()])


class PixelDiff(Dataset):
    """Largest pixel difference between an untouched original after the app's preprocessing and
    the prepared image the original run scored."""

    def __init__(self, files, prepared):
        self.files, self.prepared = files, prepared

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as img, Image.open(self.prepared[i]) as ref:
            ours, theirs = attack.app_view_pil(img), np.asarray(ref.convert("RGB"))
        return int(np.abs(ours.astype(int) - theirs.astype(int)).max())


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=np.float64)))


def _load(path: Path, device):
    model = resnet.build_model(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval().requires_grad_(False)


def score_damage(model, files, device, num_workers: int) -> np.ndarray:
    """p(fake), shape (n_images, n_conditions)."""
    loader = DataLoader(Damaged(files), batch_size=8, num_workers=num_workers)
    out = []
    for i, x in enumerate(loader):
        n, c = x.shape[:2]
        out.append(attack.score_seen(model, x.flatten(0, 1).numpy(), device).reshape(n, c))
        if i % 25 == 0:
            print(f"  damaged {i * 8}/{len(files)}", flush=True)
    return _sigmoid(np.concatenate(out))


def _key(path: str) -> str:
    return path[path.rindex("images/") :]  # train_v2 stored absolute paths for GenImage


def check_reference(model, records, files, roots, csvs, num_workers: int) -> dict:
    """Same pixels, and same scores when computed the way the original run did (half precision on
    the GPU). Everything after this check uses full precision, like the app."""
    prepared = [
        replace(r, path=str(Path(roots[pool_name(r) != "genimage"]).resolve() / r.path))
        for r in records
    ]
    probs = resnet.predict(model, prepared, "controlled", "/", "/", num_workers=num_workers)
    ref = {}
    for f in csvs:
        p = read_predictions(f)
        ref |= dict(zip(map(_key, p["paths"]), p["probs"], strict=True))
    diffs = [abs(ref[_key(r.path)] - p) for r, p in zip(records, probs, strict=True)]
    loader = DataLoader(PixelDiff(files, [r.path for r in prepared]), batch_size=16,
                        num_workers=num_workers)  # fmt: skip
    pixels = torch.cat(list(loader)).numpy()
    out = {"max_prob_diff": max(diffs), "images_with_other_pixels": int((pixels > 0).sum()),
           "max_pixel_diff": int(pixels.max())}  # fmt: skip
    print(f"reference check: {out}", flush=True)
    if out["max_prob_diff"] > MAX_REFERENCE_DIFF or out["images_with_other_pixels"]:
        worst = records[int(np.argmax(pixels if pixels.any() else diffs))]
        raise SystemExit(f"untouched originals don't match the original run, worst: {worst.source}")
    return out


def _success(labels, pools, clean, attacked, threshold) -> dict:
    out = attack_success(labels, clean, attacked, threshold)
    out["per_pool"] = {
        p: attack_success(labels[pools == p], clean[pools == p], attacked[pools == p], threshold)
        for p in sorted(set(pools))
    }
    return out


def run_attacks(model, surrogate, x, labels, pools, threshold, device):
    """-> (metrics, {attack: {eps: probs}}, clean probs, attacked images and
    their logits at EPS_SHOWN)."""
    makers = {
        "noise": lambda e: attack.noise(x, e),
        "fgsm": lambda e: attack.fgsm(model, x, labels, e, device),
        "pgd_ignoring_jpeg": lambda e: attack.pgd(model, x, labels, e, device, False),
        "pgd": lambda e: attack.pgd(model, x, labels, e, device),
        "pgd_other_model": lambda e: attack.pgd(surrogate, x, labels, e, device),
    }
    clean = _sigmoid(attack.score(model, x, device))
    result, probs, shown = {}, {}, None
    for name, make in makers.items():
        result[name], probs[name] = {}, {}
        for e in EPS:
            adv = make(e)
            moved = int(np.abs(adv.astype(int) - x.astype(int)).max())
            if moved > e:
                raise AssertionError(f"{name}: moved a pixel by {moved}, allowed {e}")
            logits = attack.score(model, adv, device)
            p = _sigmoid(logits)
            probs[name][e] = p
            s = result[name][str(e)] = _success(labels, pools, clean, p, threshold)
            print(f"  {name} eps {e}: fakes missed {s['fake_missed']}, "
                  f"reals accused {s['real_accused']}", flush=True)  # fmt: skip
            if name == "pgd" and e == EPS_SHOWN:
                shown, shown_logits = adv, logits
    resaved = {}
    for how, fn in RESAVES.items():
        resaved[how] = {}
        for which, images in (("attacked", shown), ("not_attacked", x)):  # control: re-save only
            seen = np.stack([attack.app_view_pil(fn(Image.fromarray(im))) for im in images])
            p = _sigmoid(attack.score_seen(model, seen, device))
            resaved[how][which] = _success(labels, pools, clean, p, threshold)
    return {"attacks": result, "resaved": resaved}, probs, clean, shown, shown_logits


def write_fixtures(records, adv, clean, logits, out: Path, n: int = 10) -> None:
    """n attacked PNGs (half fake), picked at random and not by success (D39)."""
    out.mkdir(parents=True, exist_ok=True)
    labels, rng, rows = np.array([r.label for r in records]), np.random.default_rng(0), []
    for label in (0, 1):
        ids = np.flatnonzero(labels == label)
        for i in rng.choice(ids, min(n // 2, len(ids)), replace=False):
            r = records[i]
            file = f"{len(rows):02d}_{'fake' if label else 'real'}_{r.generator}.png"
            Image.fromarray(adv[i]).save(out / file)
            rows.append({"file": file, "source": r.source, "label": label,
                         "generator": r.generator, "p_before": float(clean[i]),
                         "p_fake": float(_sigmoid(logits[i])),
                         "logit": float(logits[i])})  # fmt: skip
    (out / "expected.json").write_text(json.dumps(rows, indent=1) + "\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("data", "unseen", "genimage-raw", "synthbuster", "raise-dir", "work", "resnet",
              "surrogate", "out"):  # fmt: skip
        ap.add_argument(f"--{a}", type=Path, required=True)
    ap.add_argument("--reference", type=Path, nargs="+", required=True)
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--n-attack", type=int, default=N_ATTACK)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = read_csv(args.data / "test.csv") + read_csv(args.unseen / "unseen.csv")
    records, raise_files = with_raise_files(records, args.raise_dir)
    records = sample(records)
    files = locate(records, args.genimage_raw, args.synthbuster, raise_files, args.work)
    labels, pools = [r.label for r in records], [pool_name(r) for r in records]
    paths = [r.path for r in records]
    n_by = Counter(f"{p}/{'fake' if y else 'real'}" for p, y in zip(pools, labels, strict=True))
    counts = dict(sorted(n_by.items()))
    print(f"{len(records)} originals: {counts}", flush=True)

    # 1. everyday damage
    model = _load(args.resnet, device)
    check = check_reference(
        model, records, files, (args.data, args.unseen), args.reference, args.num_workers
    )
    probs = score_damage(model, files, device, args.num_workers)
    conditions = {}
    for k, name in enumerate(perturb.CONDITIONS):
        conditions[name] = m = evaluate(labels, probs[:, k], pools, args.threshold)
        write_predictions(paths, labels, pools, probs[:, k],
                          args.out / "predictions" / f"damage_{k:02d}.csv")  # fmt: skip
        o = m["overall"]
        print(f"{name}: caught {o['fake_recall']:.3f}  kept {o['real_recall']:.3f}  "
              f"auc {o['roc_auc']:.3f}", flush=True)  # fmt: skip
    write_metrics({"threshold": args.threshold, "conditions": conditions},
                  args.out / f"robustness_{NAME}.json", f"{NAME}/robustness", model=NAME,
                  protocol="robustness", counts=counts, reference_check=check)  # fmt: skip

    # 2. attacks
    chosen = balanced(records, args.n_attack)
    file_of = dict(zip(paths, files, strict=True))
    x = np.stack([np.asarray(crop(Image.open(file_of[r.path]))) for r in chosen])
    y, p = np.array([r.label for r in chosen]), np.array([pool_name(r) for r in chosen])
    surrogate = _load(args.surrogate, device)
    result, adv_probs, clean, adv, adv_logits = run_attacks(
        model, surrogate, x, y, p, args.threshold, device
    )
    write_metrics({"threshold": args.threshold, "eps": list(EPS), "eps_shown": EPS_SHOWN,
                   "pgd_steps": attack.PGD_STEPS, "n": len(chosen), **result},
                  args.out / f"attack_{NAME}.json", f"{NAME}/attack", model=NAME,
                  protocol="attack", other_model=args.surrogate.name)  # fmt: skip
    for name, by_eps in {"clean": {0: clean}, **adv_probs}.items():
        for e, q in by_eps.items():
            write_predictions([r.path for r in chosen], y, p, q,
                              args.out / "predictions" / f"attack_{name}_{e}.csv")  # fmt: skip

    shown = adv_probs["pgd"][EPS_SHOWN]
    write_fixtures(chosen, adv, clean, adv_logits, args.out / "fixtures")
    right = (clean >= args.threshold) == (y == 1)
    ids = [i for lab in (1, 0) for i in np.flatnonzero((y == lab) & right & (p == "genimage"))[:2]]
    if ids:
        attack_examples([(x[i], adv[i], clean[i], shown[i], int(y[i])) for i in ids], EPS_SHOWN,
                        args.out / "attack_examples.png")  # fmt: skip
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

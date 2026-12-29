"""Entrypoint: heatmaps + sanity checks for every app candidate (M5, D28-D29).

python -m ml.explain.run --data <genimage prep> --clip-cache <dir with embeddings/<backbone>.npz>
    --resnet <resnet50_controlled.pt> --out <dir>

GenImage test split only, fixed seed. Per model:
- splice test: real photos with a 96 px region pasted from a fake -> does the map point at it?
- agreement of the one-pass map with the occlusion reference (spliced + plain images)
- model randomization: one-pass map from a randomly initialized backbone, same head
-> explain/explain_<model>.json (shared harness) + plots/explain/heatmaps_<model>.png
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from ml.data.loading import load_image
from ml.data.manifest import read_csv
from ml.eval.metrics import write_metrics
from ml.explain import heatmap, maps, sanity
from ml.explain.plots import heatmap_grid
from ml.models import clip, probe, resnet
from ml.models.score_unseen import fit_probe

N_GRID = 4  # examples per row group in the figure


def sample(test, n_splice: int, n_plain: int, data_root: Path, seed: int = 0) -> dict:
    """Fixed images for every model: spliced reals (+ their hosts), plain reals and fakes."""
    rng = np.random.default_rng(seed)
    reals = [r for r in test if r.label == 0]
    fakes = [r for r in test if r.label == 1]
    hosts = [reals[i] for i in rng.choice(len(reals), n_splice, replace=False)]
    donors = [fakes[i] for i in rng.choice(len(fakes), n_splice, replace=False)]
    boxes = [sanity.random_box(rng) for _ in hosts]
    half = n_plain // 2
    plain = [reals[i] for i in rng.choice(len(reals), half, replace=False)]
    plain += [fakes[i] for i in rng.choice(len(fakes), n_plain - half, replace=False)]

    def load(r):
        return load_image(r, "controlled", data_root, Path())

    host_imgs = [load(r) for r in hosts]
    spliced = [
        sanity.splice(h, load(d), yx) for h, d, yx in zip(host_imgs, donors, boxes, strict=True)
    ]
    return {
        "hosts": host_imgs,
        "spliced": spliced,
        "donors": [d.generator for d in donors],
        "masks": [sanity.box_mask(yx) for yx in boxes],
        "plain": [load(r) for r in plain],
        "plain_records": plain,
    }


def _occlusion(model, x, batch_size) -> np.ndarray:
    return np.stack([maps.occlusion(model.logits, xi, batch_size=batch_size) for xi in x])


def _one_pass(model, x) -> np.ndarray:
    return maps.cell_logits(model.cells(x), model.w, model.b)


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def explain(model, rand, d: dict, batch_size: int = 64) -> tuple[dict, dict]:
    """-> (metrics, maps for the figure)."""
    xs, xh, xp = (heatmap.to_input(d[k], model) for k in ("spliced", "hosts", "plain"))
    fast_s, fast_p = _one_pass(model, xs), _one_pass(model, xp)
    print(f"  {model.name}: occlusion on {len(xs) + len(xp)} images", flush=True)
    occ_s, occ_p = _occlusion(model, xs, batch_size), _occlusion(model, xp, batch_size)
    rand_s, rand_p = _one_pass(rand, xs), _one_pass(rand, xp)
    lg_s, lg_h, lg_p = model.logits(xs), model.logits(xh), model.logits(xp)
    masks = d["masks"]

    def pointing(ms):
        return float(np.mean([sanity.pointing_game(m, k) for m, k in zip(ms, masks, strict=True)]))

    def contrast(ms):
        return sanity.summary([sanity.contrast(m, k) for m, k in zip(ms, masks, strict=True)])

    def rho(a, b):
        return sanity.summary([sanity.spearman(u, v) for u, v in zip(a, b, strict=True)])

    metrics = {
        "map_grid": int(fast_s.shape[1]),
        "splice": {
            "n": len(xs),
            "box_px": sanity.BOX,
            "random_baseline": sanity.BOX**2 / maps.CROP**2,
            "pointing_game": {
                "one_pass": pointing(fast_s),
                "occlusion": pointing(occ_s),
                "random_backbone": pointing(rand_s),
            },  # fmt: skip
            "contrast": {
                "one_pass": contrast(fast_s),
                "occlusion": contrast(occ_s),
                "random_backbone": contrast(rand_s),
            },  # fmt: skip
            "p_fake_host_mean": float(_sigmoid(lg_h).mean()),
            "p_fake_spliced_mean": float(_sigmoid(lg_s).mean()),
            "called_fake_host": float((lg_h >= 0).mean()),
            "called_fake_spliced": float((lg_s >= 0).mean()),
        },
        "agreement_with_occlusion": {"spliced": rho(fast_s, occ_s), "plain": rho(fast_p, occ_p)},
        "randomization": {"spliced": rho(fast_s, rand_s), "plain": rho(fast_p, rand_p)},
        # ResNet: 0 up to float error (exact decomposition). CLIP: how far patches are from CLS.
        "map_mean_vs_logit_abs_diff": float(np.abs(fast_p.mean(axis=(1, 2)) - lg_p).mean()),
    }
    figure = {
        "spliced": (fast_s, occ_s, _sigmoid(lg_s)),
        "plain": (fast_p, occ_p, _sigmoid(lg_p)),
    }
    return metrics, figure


def _crop(img) -> np.ndarray:
    a = np.asarray(img)
    o = sanity.OFFSET
    return a[o : o + maps.CROP, o : o + maps.CROP]


def figure_groups(d: dict, fig: dict) -> list[tuple[str, list[dict]]]:
    """4 reals, 4 fakes from different generators, 4 spliced reals."""
    recs = d["plain_records"]
    reals = [i for i, r in enumerate(recs) if r.label == 0][:N_GRID]
    fakes, seen = [], set()
    for i, r in enumerate(recs):
        if r.label == 1 and r.generator not in seen and len(fakes) < N_GRID:
            fakes.append(i)
            seen.add(r.generator)

    def item(kind, i, caption, mask=None):
        one, occ, p = fig[kind]
        img = d["spliced" if kind == "spliced" else "plain"][i]
        return {"img": _crop(img), "one_pass": one[i], "occlusion": occ[i], "p": float(p[i]),
                "caption": caption, "mask": mask}  # fmt: skip

    n_s = min(N_GRID, len(d["spliced"]))
    return [
        ("real", [item("plain", i, recs[i].generator) for i in reals]),
        ("fake", [item("plain", i, recs[i].generator) for i in fakes]),
        ("spliced", [item("spliced", i, f"+{d['donors'][i]}", d["masks"][i]) for i in range(n_s)]),
    ]


def _models(args, train, config=None):
    """Yield (model, randomized model, info) one at a time, so only one sits on the GPU."""
    net = resnet.build_model(pretrained=False)
    net.load_state_dict(torch.load(args.resnet, map_location="cpu"))
    m = heatmap.resnet_model(net, args.name)
    yield m, heatmap.randomized(m, net), {"model": "resnet50", "checkpoint": args.resnet.name}
    for backbone in args.backbones:
        p, _ = fit_probe(backbone, train, args.clip_cache)
        w, b = probe.as_linear(p)
        enc = clip.load_encoder(backbone, config)
        m = heatmap.clip_model(enc, w, b, f"clip_{backbone}")
        info = {
            "model": f"clip_{backbone}",
            "backbone": backbone,
            "hf_id": clip.BACKBONES[backbone],
        }
        yield m, heatmap.randomized(m, enc), info


def main(argv=None, config=None) -> None:
    """`config`: tiny CLIPVisionConfig for tests (random weights, no download)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--clip-cache", type=Path, help="only needed with --backbones")
    ap.add_argument("--resnet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="resnet50_controlled", help="name of the ResNet checkpoint")
    ap.add_argument("--backbones", nargs="*", default=sorted(clip.BACKBONES))
    ap.add_argument("--n-splice", type=int, default=200)
    ap.add_argument("--n-plain", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    train, test = (read_csv(args.data / f"{s}.csv") for s in ("train", "test"))
    d = sample(test, args.n_splice, args.n_plain, args.data)
    for model, rand, info in _models(args, train, config):
        metrics, fig = explain(model, rand, d, args.batch_size)
        write_metrics(metrics, args.out / "explain" / f"explain_{model.name}.json",
                      f"{model.name}/explain", protocol="explain", **info)  # fmt: skip
        heatmap_grid(figure_groups(d, fig), args.out / "plots" / "explain" /
                     f"heatmaps_{model.name}.png", f"Where {model.name} sees 'fake'")  # fmt: skip
        s = metrics["splice"]
        print(
            f"{model.name}: pointing game one-pass {s['pointing_game']['one_pass']:.2f} "
            f"occlusion {s['pointing_game']['occlusion']:.2f} (random {s['random_baseline']:.2f})  "
            f"agreement rho {metrics['agreement_with_occlusion']['plain']['mean']:.2f}  "
            f"randomization rho {metrics['randomization']['plain']['mean']:.2f}",
            flush=True,
        )
        del model, rand
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

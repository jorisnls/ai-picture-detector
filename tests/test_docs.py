"""README and model card may only state numbers that results/ backs up, and links that exist."""

import json
import re
from pathlib import Path

import pytest

from ml.export import evidence

ROOT = Path(__file__).resolve().parents[1]
DOCS = {name: (ROOT / name).read_text() for name in ("README.md", "MODEL_CARD.md")}


def _json(path):
    return json.loads((ROOT / "results" / path).read_text())


def _pct(x, nd=0):
    return f"{x * 100:.{nd}f} %"


def _expected():
    """(document, sentence fragment or table row built from results/)."""
    e = evidence.collect(ROOT / "results")
    test = _json("v2/test_resnet50_v2.json")
    out = _json("v2/unseen_resnet50_v2.json")
    formats = _json("v2/unseen_formats_resnet50_v2.json")["per_generator"]
    damage = _json("v2/robustness/robustness_resnet50_v2.json")["conditions"]
    attacks = _json("v2/robustness/attack_resnet50_v2.json")["attacks"]
    old = _json("unseen/unseen_resnet50_controlled.json")
    naive, naive_fair = (
        _json(f"resnet50/resnet50_naive__test_{t}.json")["overall"]["fake_recall"]
        for t in ("naive", "controlled")
    )
    new = e["unseen"]["pools"]["openfake"]
    syn = e["unseen"]["pools"]["synthbuster"]
    old_auc = [old["per_generator"][g["name"]]["roc_auc"] for g in new["generators"]]
    flagged = {k: 1 - out["per_generator"][k]["real_recall"] for k in ("docci", "raise")}
    caught = {g["name"]: g["fake_recall"] for p in (new, syn) for g in p["generators"]}
    up = e["robustness"]["caught"]
    pgd, other, noise = (attacks[k]["1"] for k in ("pgd", "pgd_other_model", "noise"))
    tiny = _pct(1 - e["robustness"]["tiny_real_recall"])
    train = f"{e['data']['train']:,}"
    line = _pct(e["threshold"])

    r, m = "README.md", "MODEL_CARD.md"
    yield r, f"**{_pct(e['test']['accuracy'])}** correct, AUC {e['test']['roc_auc']:.3f}"
    yield r, f"**{_pct(new['mean_fake_recall'])}** caught, AUC {new['mean_auc']:.2f}"
    yield r, f"**{_pct(flagged['docci'])}** (DOCCI), **{_pct(flagged['raise'])}** (RAISE)"
    for name, k in (("GenImage", "genimage"), ("2025–26 generators", "openfake")):
        yield r, f"{name} {_pct(up[k]['untouched'])} → **{_pct(up[k]['upload'])}**"
    yield r, f"**{_pct(pgd['fake_missed'])}** of those caught before"
    yield r, f'"AI-generated" only from {line}'
    yield r, f"caught {_pct(naive)} of AI images on its own test"
    yield r, f"saved as JPEG too, it caught {_pct(naive_fair)}"
    yield r, f"(mean AUC {sum(old_auc) / len(old_auc):.2f})"
    yield r, f"raised that to {new['mean_auc']:.2f}"
    yield r, f"({e['data']['openfake_generators']} newer generators"
    yield r, f"{_pct(caught['illustrious'])} of Illustrious images are caught"
    yield r, f"only {_pct(caught['flux.2-klein-9b'])} of Flux.2 Klein's"
    yield r, f"hit the pasted piece {_pct(e['heatmap']['pointing_game'])} of the time"
    yield r, f"scrambled weights managed {_pct(e['heatmap']['random_backbone'])}"
    yield r, f"got {_pct(pgd['fake_missed'])} of the caught AI images through"
    yield r, f"got {_pct(pgd['real_accused'])} of the correctly judged real photos accused"
    yield r, f"flipped {_pct(noise['fake_missed'])} and {_pct(noise['real_accused'])}"
    yield r, f"{tiny} of GenImage's real photos were called AI-generated"
    yield r, f"fine-tuned on {train} images"

    yield m, f"{train} images, half real"
    yield m, f"| {line} and above | Leans AI-generated |"
    yield m, f"fakes from {e['data']['openfake_generators']} mostly newer generators"
    o = test["overall"]
    yield m, f"{_pct(o['accuracy'], 1)} correct, AUC {o['roc_auc']:.3f}"
    yield m, f"{_pct(o['fake_recall'], 1)} of AI images caught"
    yield m, f"{_pct(o['real_recall'], 1)} of real photos kept"
    names = {"adm": "ADM", "biggan": "BigGAN", "glide": "GLIDE", "midjourney": "Midjourney",
             "sdv5": "Stable Diffusion 1.5", "vqdm": "VQDM", "wukong": "Wukong"}  # fmt: skip
    for g, v in test["per_generator"].items():
        yield m, f"| {names[g]} | {_pct(v['accuracy'], 1)} | {v['roc_auc']:.3f} |"
    yield m, f"### Outside test sets ({out['overall']['n']:,} images)"
    for pool, real in ((new, "docci"), (syn, "raise")):
        row = f"| {pool['mean_auc']:.3f} | {_pct(pool['mean_fake_recall'], 1)} | "
        yield m, row + f"{_pct(flagged[real], 1)} ({real.upper()}) |"
    for label, g in (("DALL·E 2", "dalle2"), ("Firefly", "firefly"),
                     ("Flux.2 Klein", "flux.2-klein-9b"),
                     ("Recraft v3", "recraft-v3")):  # fmt: skip
        yield m, f"{label} ({_pct(caught[g])}"
    for label, c in (("Original", "untouched"), ("Screenshot", "screenshot"),
                     ("Upload (at most 1080 px, JPEG 75)", "upload")):  # fmt: skip
        gen, new_gen = (damage[c]["per_generator"][p]["fake_recall"]
                        for p in ("genimage", "openfake"))  # fmt: skip
        yield m, f"| {label} | {_pct(gen, 1)} | {_pct(new_gen, 1)} |"
    yield m, f"gets {_pct(pgd['fake_missed'])} of caught AI images through"
    yield m, f"{_pct(pgd['real_accused'])} of correctly judged real photos accused"
    yield m, f"{_pct(other['fake_missed'])} and {_pct(other['real_accused'])}"
    yield m, f"(ECE) is {o['ece']:.3f}"
    yield m, f"**{out['overall']['ece']:.3f}**"
    share = out["overall"]["n_fake"] / out["overall"]["n"]
    yield m, f"{_pct(share)} of those images are AI-generated"
    jpeg, png = (formats[f"fake:{f}"]["fake_recall"] for f in ("JPEG", "PNG"))
    yield m, f"{_pct(jpeg)} of JPEG fakes are caught outside, against {_pct(png)} of PNG fakes"
    yield m, f"a quarter of their width, {tiny} are flagged"


def test_documented_numbers_match_results():
    flat = {name: " ".join(text.split()) for name, text in DOCS.items()}
    missing = [(doc, text) for doc, text in _expected() if text not in flat[doc]]
    assert not missing, missing


@pytest.mark.parametrize("name", DOCS)
def test_local_links_exist(name):
    targets = re.findall(r"\]\(([^)\s]+)\)", DOCS[name])
    local = [t.split("#")[0] for t in targets if not t.startswith("http")]
    assert local and not [t for t in local if t and not (ROOT / t).exists()]

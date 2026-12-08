import json

from PIL import Image

from ml.data.manifest import read_csv
from ml.data.prepare import prepare
from ml.data.preprocess import SIZE


def test_prepare_end_to_end(genimage_tree, tmp_path):
    out = tmp_path / "out"
    summary = prepare(genimage_tree, out, workers=2)

    assert summary["cross_split_duplicates"] == 0
    assert summary["n_dropped_duplicates"] >= 2  # planted cross-subset dup + ambiguous file
    assert json.loads((out / "data_summary.json").read_text())["n_final"] == summary["n_final"]

    total = 0
    for split_name in ("train", "val", "test"):
        recs = read_csv(out / f"{split_name}.csv")
        assert recs and all(r.split == split_name for r in recs)
        total += len(recs)
        for r in recs:
            with Image.open(out / r.path) as img:
                assert img.format == "JPEG" and img.size == (SIZE, SIZE)
    assert total == summary["n_final"]

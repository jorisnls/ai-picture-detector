import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_no_source_file_is_gitignored():
    """A broad .gitignore pattern once hid ml/data/ from the repo, breaking Kaggle imports."""
    files = [str(p.relative_to(ROOT)) for d in ("ml", "tests") for p in (ROOT / d).rglob("*.py")]
    ignored = subprocess.run(
        ["git", "check-ignore", *files], cwd=ROOT, capture_output=True, text=True
    ).stdout.split()
    assert not ignored, f"source files ignored by .gitignore: {ignored}"

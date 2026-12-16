# AI Image Detector

Drop an image and get the probability that it is AI-generated, a map of where the model looked, and how far to trust
the answer. Runs entirely in your browser; nothing is uploaded.

**Live:** https://jorisnls.github.io/ai-picture-detector/

Work in progress. See [PLAN.md](PLAN.md); decisions in [docs/decisions.md](docs/decisions.md).

## Dev setup

```sh
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest && .venv/bin/ruff check .
```

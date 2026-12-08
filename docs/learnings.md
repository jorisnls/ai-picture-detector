# Learnings

Plain-English explanations of each part, written so the owner can defend it in an interview.

## M0 — Setup
- **Why a Python package?** Notebooks are hard to test and version. All logic lives in `ml/`; a Kaggle notebook
  just clones the repo, runs `pip install -e .`, and calls a function. The same code is tested locally on tiny inputs.
- **pytest** runs the tests (`.venv/bin/pytest`). **ruff** checks style and common bugs (`.venv/bin/ruff check .`).
- **Kaggle CLI** lets us list/push datasets and notebooks from the terminal. The API token lives in `~/.kaggle/`
  and is git-ignored — it's a secret.

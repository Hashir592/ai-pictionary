# Instructions for AI agents

This repository is a finished project. To run it, follow the "For an AI agent" section in `README.md`:

- Start the demo: `python run.py --no-open` (creates `.venv`, installs `requirements.txt`, serves http://127.0.0.1:5000).
- Check it works: `GET /info` returns 100 categories; `python run.py --test` runs 11 tests that must all pass.
- Do not retrain: the trained weights are already in `models/`. Training is on Kaggle (GPU) and optional.
- Never commit `.venv/` or any Kaggle/GitHub sign-in files.

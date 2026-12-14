# AI Pictionary

Draw something with your mouse and a neural network guesses what it is **while you are still drawing**.
Deep Learning semester project (AI335, Track B: sequence learning on Quick, Draw! stroke data).
Everything is in this repository: code, trained models, results, notebooks, report and a demo.

## One-click start

1. Click the green **Code** button on GitHub, then **Download ZIP**, and unzip it.
2. Start it:

| Your computer | What to do |
|---|---|
| Windows | double-click **`run_demo.bat`** |
| macOS / Linux | open a terminal in the folder and run `bash run_demo.sh` |
| Any computer | `python run.py` |

The first start installs PyTorch, NumPy and Flask into a private `.venv` folder (a few minutes,
needs internet). After that it starts in seconds and opens **http://127.0.0.1:5000** in your browser.
You need Python 3.10 or newer ([python.org](https://www.python.org/downloads/); tick "Add python.exe to PATH").
No GPU is needed, the demo runs on the CPU. Press `Ctrl+C` in the window to stop it.

On the page:
- **Draw** any of the 100 things listed at the bottom. Two models guess live, with probability bars.
- **Play: draw a word** gives you a word and 20 seconds.
- **Watch an example** replays a real test drawing (the safe choice during a presentation).
- The **Improved model** is trained on half-finished drawings too, so it guesses earlier than the **Normal model**.

## For an AI agent (copy-paste instructions)

> Run the project in this folder. From the repository root run `python run.py --no-open`
> (it creates `.venv`, installs `requirements.txt`, and starts a Flask server on port 5000;
> keep it running in the background). Wait until it prints "AI Pictionary is running", then check
> `GET http://127.0.0.1:5000/info` returns JSON with 100 `categories`, and open
> `http://127.0.0.1:5000` in a browser. To verify the code run `python run.py --test`
> (11 tests, all must pass). Do not retrain anything: the trained weights are already in `models/`.

Useful facts for agents:
- Python 3.10+, CPU only, ~1 GB of disk for the libraries. Port can be changed with `--port 5001`.
- `POST /predict` with `{"strokes": [[[x1, x2, ...], [y1, y2, ...]], ...]}` (Quick, Draw! format, one
  `[xs, ys]` pair per stroke) returns the top-5 guesses of both models.
- `GET /example` returns a real test drawing with its label. `GET /info` lists categories and model sizes.
- Training needs a GPU and takes hours, so it was done on Kaggle (see "Train again" below). It is optional.

## Results (test set, 75,000 drawings never seen in training)

| Model | Parameters | Test accuracy | Top-3 |
|---|---|---|---|
| LSTM (baseline) | 82,020 | 83.25% | 94.65% |
| **BiLSTM** (chosen) | 1,231,972 | **90.31%** | 97.78% |
| Transformer | 1,233,508 | 90.23% | 97.74% |

- **Improvement:** training on randomly cut-off drawings lifts accuracy on half-finished drawings
  from 32% to 62% (25% drawn: 7% to 31%, 75% drawn: 73% to 83%) with no real loss on finished ones (90.3%).
- **Optimizers** (10 epochs, BiLSTM): SGD 86.0%, SGD + momentum 89.4%, Adam 89.7%.
- **CPU vs GPU:** the same 20 training steps took 219 s on CPU and 2.0 s on a Kaggle T4 for the BiLSTM
  (107x faster), and 118 s vs 3.2 s for the Transformer (37x faster).
- 100 categories, 5,000 drawings each (500,000 total), split 70 / 15 / 15 with a fixed seed.

## How it works (short)

1. A drawing is a list of strokes (lists of x and y points). `src/strokes.py` simplifies it,
   re-scales it to 0-255, and turns it into at most 128 points with 5 numbers each
   (x, y, dx, dy, pen-lifted). Training and the demo use the same code, so they always agree.
2. `src/model.py` has three models: a small LSTM (baseline), a bidirectional LSTM and a Transformer encoder.
3. The notebook trains them on Kaggle, compares optimizers, CPU vs GPU, errors, and the "cut-off" improvement.
4. `app/server.py` loads the saved weights (`models/`) and answers `/predict` for the drawing page in `app/static/`.

## What is in this repository

| Path | What it is |
|---|---|
| `run.py`, `run_demo.bat`, `run_demo.sh` | One-click start (set up, then run the demo) |
| `app/` | The demo: `server.py` (Flask) and the drawing page (`static/`) |
| `src/strokes.py`, `src/model.py` | Drawing-to-numbers code and the three models |
| `models/` | Trained weights (`normal.pt`, `improved.pt`, plus `lstm.pt`, `bilstm.pt`, `transformer.pt`) and the category list |
| `notebook/ai_pictionary.ipynb` | All experiments, run on Kaggle (GPU + internet). `ai_pictionary.py` is the same as plain Python |
| `notebook/lr_check.ipynb` | Small follow-up to the optimizer experiment (higher learning rates) |
| `results/` | Plots, tables and logs from the real Kaggle run |
| `results/kaggle/executed_notebook.html` | The whole project in one page: all the code **and** all its results (open in a browser). Press Ctrl+F and type `KEY POINT` to jump to the important code |
| `report/AI_Pictionary_Report.pdf` / `.docx` | The project report (17 pages; cover has blank lines for names) |
| `report/Viva_Complete_Guide.pdf` / `.docx` | Study guide for the viva (23 pages): overview, dataset, models, optimizers, results, code questions, step-by-step presentation plan |
| `submission/AI_Pictionary_code.zip` | The code-only zip prepared for upload to the lab |
| `tests/` | Automatic checks (`python run.py --test`) |
| `tools/` | Helper scripts: build the notebooks, test the page in a browser, draw diagrams, rebuild the report, run Kaggle |

## Train again on Kaggle (optional)

1. On kaggle.com create a notebook and use **File > Import Notebook** with `notebook/ai_pictionary.ipynb`.
2. In the right-hand panel set **Accelerator: GPU T4** and turn **Internet** on (needs a phone-verified account).
3. Press **Save Version > Save & Run All**. The full run took 4 hours 37 minutes.
4. Download the output files and copy `normal.pt`, `improved.pt`, `labels.json` and `demo_checks.json` into `models/`.

`tools/kaggle_run.py` does the same from the command line with the Kaggle CLI (`pip install kaggle`,
`kaggle auth login`; set the `KAGGLE_USER` environment variable to your Kaggle username first).
If you edit `src/` or `notebook/*.py`, rebuild the notebooks with `python tools/build_notebook.py`
(needs `pip install nbformat`). Comments in the code that start with `KEY POINT` mark the places that matter most
(settings, data, models, optimizers, training loop, improvement); search for them with Ctrl+F.

## Data and credits

[Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) by Google, licensed CC BY 4.0.
The notebook downloads the drawings itself; nothing has to be downloaded by hand to run the demo.

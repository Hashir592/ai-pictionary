"""Build report/AI_Pictionary_Report.docx (and .pdf) from the real results.

    python tools/build_report.py

Every number comes from results/results.json (written by the Kaggle notebook).
The written discussion of those numbers is in tools/report_discussion.py.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

from docx_helpers import Writer, BLUE

ROOT = Path(__file__).resolve().parent.parent
PROJECT_URL = "https://github.com/googlecreativelab/quickdraw-dataset"


def source_of(file, name):
    """The text of one function or class from a source file (so the report shows the real code)."""
    text = (ROOT / file).read_text(encoding="utf-8")
    match = re.search(rf"^(def|class) {name}\b.*?(?=\n\n\n|\Z)", text, re.M | re.S)
    return match.group(0)


def percent(value):
    return f"{value:.2f}%"


def build(results_folder, out_folder, make_pdf=True):
    from report_discussion import discussion

    r = json.loads((results_folder / "results.json").read_text())
    d = discussion(r)
    figures = results_folder
    diagrams = ROOT / "results" / "diagrams"
    screenshots = results_folder / "screenshots"
    kaggle = results_folder / "kaggle"

    env, config, data, split = r["environment"], r["config"], r["data"], r["split"]
    comparison = {row["model"]: row for row in r["comparison"]}
    best = r["errors"]["best_model"]
    improvement = r["improvement"]["table"]
    classes = config["categories"]
    batch = config["batch_size"]

    w = Writer()
    w.page_numbers()

    def say(text):
        for part in text.splitlines():
            w.text(part)

    def kaggle_shots(section):
        for shot, caption, width in d["kaggle_shots"].get(section, []):
            w.figure(kaggle / shot, caption, width_cm=width)

    # ---------------------------------------------------------------- cover
    for _ in range(3):
        w.text()
    w.text("AI335 Deep Learning: Semester Project", size=14, align="center", colour=BLUE)
    w.text("AI Pictionary", bold=True, size=34, align="center", colour=BLUE, space_after=2)
    w.text("Recognising a drawing while it is still being drawn", size=14, align="center")
    w.text("Track B: Sequence Learning (LSTM, BiLSTM and Transformer)", size=12, align="center")
    for _ in range(2):
        w.text()
    w.table(["Group member", "Registration number"], [["", ""], ["", ""], ["", ""]], widths=[8, 6], size=14)
    w.text()
    for line in ["Section: ______________", "Instructor: ______________", "Submission date: ______________"]:
        w.text(line, size=12, align="center")
    w.page_break()

    # ---------------------------------------------------------------- summary
    w.text("Contents", bold=True, size=15, colour=BLUE)
    w.contents()
    w.text()
    w.text("Summary", bold=True, size=15, colour=BLUE)
    say(d["summary"])
    w.table(["Model", "Trainable parameters", "Test accuracy", "Top-3 accuracy", "Macro F1"],
            [[name, f"{row['trainable_parameters']:,}", percent(row["test_accuracy"]), percent(row["test_top3"]),
              percent(row["macro_f1"])] for name, row in comparison.items()],
            caption=f"Headline results on the test set ({split['test']:,} drawings, {classes} categories)")
    w.page_break()

    # ---------------------------------------------------------------- 1 problem
    w.heading("1. Problem")
    w.text("In the game Pictionary one person draws and the others guess **before the drawing is finished**. "
           "We built a system that does the guessing. A drawing is not treated as a picture. It is treated as a "
           "**sequence of pen points in the order they were drawn**, which is a sequence learning problem.")
    w.bullets([
        "**Input:** the strokes drawn so far (a variable-length sequence of points).",
        f"**Output:** a probability for each of {classes} categories (multi-class classification).",
        "**Goal:** high accuracy on finished drawings and useful guesses on half-finished ones.",
    ])
    w.figure(diagrams / "pipeline.png", "From mouse movement to a guess", width_cm=16.5)

    # ---------------------------------------------------------------- 2 dataset
    w.heading("2. Dataset")
    w.table(["Item", "Description"], [
        ["Name and source", "Quick, Draw! dataset by Google (licence CC BY 4.0)"],
        ["Access link", f"{PROJECT_URL}\nFiles used: storage.googleapis.com/quickdraw_dataset/full/simplified/<category>.ndjson"],
        ["Problem and target", "Predict the category of a hand drawing from its stroke sequence"],
        ["Samples and classes", f"{data['total_drawings']:,} drawings, {classes} categories "
                                f"(the full dataset has about 50 million drawings in 345 categories)"],
        ["Input format", f"Each drawing: up to 128 points, each point (x, y, dx, dy, pen_up). Tensor shape 128 x 5"],
        ["Class distribution", f"Balanced: exactly {config['per_class']:,} drawings per category (Figure 3)"],
        ["Preprocessing and augmentation", "Section 3. Augmentation (random cut-off) is used only in the improvement"],
        ["Split", f"70 / 15 / 15 per category: {split['train']:,} training, {split['validation']:,} validation, "
                  f"{split['test']:,} test"],
        ["Limitations", "No player identity (one person may appear in both training and test); only drawings that "
                        "Google's game recognised are used; drawings were made in 20 seconds and vary a lot in "
                        "quality; some category names look alike"],
    ], caption="Dataset documentation", widths=[4, 12.8], size=9)
    w.figure(figures / "data_samples.png", "Real samples: each row is one category", width_cm=9)
    w.figure(figures / "data_distributions.png", "Points per drawing, strokes per drawing and drawings per category")
    w.text(f"A typical drawing has {data['median_points']:.0f} points (median) in {data['median_strokes']:.0f} "
           f"strokes. Only {data['percent_longer_than_limit']:.2f}% of drawings are longer than our limit of 128 "
           f"points, so very little information is lost by cutting them.")

    # ---------------------------------------------------------------- 3 preprocessing
    w.heading("3. Preprocessing and data split")
    w.text("The Quick, Draw! files are already simplified by Google. Drawings made in our demo are raw mouse "
           "points, so we apply the same four steps to them (file src/strokes.py):")
    w.bullets([
        "Move the drawing to the top-left corner.",
        "Scale it so that its largest side is 255.",
        "Place one point every 1 unit along each line (resampling).",
        "Remove points that add no shape (Ramer-Douglas-Peucker algorithm, epsilon 2).",
    ], style="List Number")
    w.text("We checked our code against Google's own output on 48 raw drawings: 42 came out exactly the same and "
           "the average difference in shape was 0.032 on a 255 scale. Training and the demo import the same "
           "files, so they cannot drift apart.")
    w.table(["Feature", "Meaning", "Range"], [
        ["x, y", "Position of the point", "0 to 1"],
        ["dx, dy", "Movement from the previous point (direction of the pen)", "-1 to 1"],
        ["pen_up", "1 on the last point of a stroke", "0 or 1"],
    ], caption="The 5 numbers given to the models for every point", widths=[3, 10, 3])
    w.text(f"Shorter drawings are padded with zeros and the padding is ignored by all models (packed sequences "
           f"for the LSTMs, a padding mask for the Transformer). The split uses a fixed random seed "
           f"({config['seed']}), is done separately inside each category, and the three parts share no drawing "
           f"(checked in the code). All models use exactly the same split. The test set is used only to report "
           f"final numbers; every choice (learning rate, best epoch, best model) uses the validation set.")
    w.table(["Training and computing budget", ""], [
        ["Hardware", f"Kaggle: {env['GPU']} GPU, {env['CPU']} ({env['CPU cores']} cores)"],
        ["Software", f"Python {env['Python']}, PyTorch {env['PyTorch']}, CUDA {env['CUDA']}, NumPy {env['NumPy']}, "
                     f"scikit-learn {env['scikit-learn']}"],
        ["Batch size / loss", f"{batch} / cross-entropy, gradient clipping at 1.0"],
        ["Epochs", f"{config['epochs']} per model ({config['optimizer_epochs']} per optimizer in Experiment 2)"],
        ["Total GPU time", d["gpu_time"]],
    ], caption="Budget used for all experiments", widths=[4, 12.8], size=9)

    # ---------------------------------------------------------------- 4 experiment 1
    baseline = r["baseline"]
    lstm = comparison["LSTM"]
    w.heading("4. Experiment 1: Baseline model")
    w.text("The baseline is a **small LSTM**: one layer with 128 hidden units reads the points from first to "
           "last, and a linear layer turns its final memory into category scores. It was trained with Adam "
           "(learning rate 0.002, cosine schedule).")
    w.figure(diagrams / "lstm.png", "Baseline architecture", width_cm=15)
    w.table(["Trainable parameters", "Validation accuracy", "Test accuracy", "Test top-3", "Random guessing"],
            [[f"{lstm['trainable_parameters']:,}", percent(lstm["val_accuracy"]), percent(baseline["accuracy"]),
              percent(baseline["top3"]), percent(100 / classes)]], caption="Baseline results")
    kaggle_shots("baseline")
    say(d["baseline"])
    w.text("**Challenges seen in the data:**")
    w.bullets([
        "People draw the same object in very different ways, and in a different stroke order.",
        "Many drawings are quick and rough; some categories share the same basic shapes (circles, boxes).",
        "Sequences have different lengths, so padding must be hidden from the models.",
        "500,000 sequences are too much for a laptop, so a GPU is needed.",
    ])

    # ---------------------------------------------------------------- 5 experiment 2
    o = r["optimizers"]
    w.heading("5. Experiment 2: SGD, SGD with momentum and Adam")
    w.text(f"Same model (BiLSTM), same split, same batch size ({batch}) and same starting weights. Only the "
           f"optimizer and learning rate change. Because the three optimizers work on different scales, each "
           f"one first got a short 1-epoch search and kept the learning rate with the lowest validation loss.")
    w.text("**Settings:** plain SGD has momentum 0; SGD with momentum uses 0.9; Adam uses PyTorch's defaults "
           "(0.9, 0.999). No learning-rate schedule is used in this experiment; gradient clipping and everything "
           "else are identical.")
    w.table(["Optimizer", "Learning rate tried", "Validation loss", "Validation accuracy"],
            [[row["optimizer"], row["learning_rate"], f"{row['val_loss']:.3f}", percent(row["val_accuracy"])]
             for row in o["search"]], caption="Learning-rate search (1 epoch each)", size=9)
    w.table(["Optimizer", "Learning rate", "Batch size", "Epochs", "Train loss", "Val. loss", "Val. accuracy",
             "Epochs to 50%"],
            [[row["optimizer"], row["learning_rate"], row["batch_size"], row["epochs"], row["final_train_loss"],
              row["final_val_loss"], percent(row["final_val_accuracy"]), row["epochs_to_50_percent"]]
             for row in o["table"]], caption="Optimizer configuration and final results", size=8.5)
    kaggle_shots("optimizers")
    w.figure(figures / "optimizers.png", "Training loss, validation loss and validation accuracy per optimizer")
    say(d["optimizers"])

    check = json.loads((results_folder / "lr_check.json").read_text())
    w.heading("5.1 Follow-up: were the learning rates high enough?", 2)
    w.text("Every optimizer did best with the **largest** learning rate we had tried, so we ran a second small "
           "notebook (notebook/lr_check.ipynb: same data, split, model and seed) with one step higher.")
    first_rate = {row["optimizer"]: row["learning_rate"] for row in o["table"]}
    first_final = {row["optimizer"]: row["final_val_accuracy"] for row in o["table"]}
    rows = []
    for name, history in check["histories"].items():
        higher = next(row for row in check["rows"]
                      if row["optimizer"] == name and row["learning_rate"] != first_rate[name])
        chosen = next(row for row in o["search"]
                      if row["optimizer"] == name and row["learning_rate"] == first_rate[name])
        rows.append([name, first_rate[name], percent(chosen["val_accuracy"]), percent(first_final[name]),
                     higher["learning_rate"], percent(higher["val_accuracy"]), percent(history[-1]["val_accuracy"])])
    w.table(["Optimizer", "First rate", "after 1 epoch", "after 10", "Higher rate", "after 1 epoch", "after 10"],
            rows, caption="Validation accuracy with the first and the higher learning rate", size=8.5)
    w.figure(figures / "lr_check.png", "Validation accuracy per epoch with both learning rates")
    say(d["lr_check"])

    # ---------------------------------------------------------------- 6 experiment 3
    speed = r["speed"]
    w.heading("6. Experiment 3: CPU and GPU")
    w.text(f"The same model, input (128 x 5), batch size and number of training steps were timed on both devices "
           f"of the same Kaggle machine. 3 warm-up steps are not counted, and the GPU is synchronised before the "
           f"clock stops. **CPU:** {env['CPU']} (PyTorch used {speed['cpu_threads']} threads). "
           f"**GPU:** {env['GPU']}. **Software:** PyTorch {env['PyTorch']}, CUDA {env['CUDA']}.")
    w.table(["Model", "Batch size", "Steps", "CPU time (s)", "GPU time (s)", "Speedup (CPU / GPU)"],
            [[row["model"], row["batch_size"], row["steps"], row["cpu_seconds"], row["gpu_seconds"],
              f"{row['speedup']}x"] for row in speed["rows"]], caption="Training time, CPU against GPU")
    w.figure(figures / "cpu_gpu.png", "Time for the same training steps", width_cm=9)
    w.text("**Proof that the GPU was really used.** While the models trained, nvidia-smi was asked every 2 "
           "seconds how busy the GPU was.")
    w.figure(figures / "gpu_usage.png", "GPU utilisation and memory recorded during training")
    usage = r["gpu_usage"]
    w.table(["Model", "Mean GPU utilisation", "Maximum", "Peak memory used by PyTorch (MB)"],
            [[name, f"{u['mean_percent']:.0f}%", f"{u['max_percent']:.0f}%", f"{u['peak_memory_mb']:.0f}"]
             for name, u in usage.items()], caption="GPU use during training")
    kaggle_shots("speed")
    say(d["speed"])

    # ---------------------------------------------------------------- 7 experiment 4
    bilstm, transformer = comparison["BiLSTM"], comparison["Transformer"]
    w.heading("7. Experiment 4: Comparing the architectures")
    w.heading("7.1 How the models work", 2)
    w.text("**LSTM (Long Short-Term Memory)** reads one point at a time and keeps two states: a hidden state and "
           "a cell state (long-term memory). Three gates control the memory: the **forget gate** decides what to "
           "erase, the **input gate** what new information to store, and the **output gate** what to pass on. "
           "The gates let gradients survive over long sequences, which a plain RNN cannot do.")
    w.text("**BiLSTM** runs one LSTM forwards and a second one backwards, so every point knows what came before "
           "and after it. We stack 2 such layers (192 units per direction) and average the outputs of all points "
           "instead of using only the last one.")
    w.figure(diagrams / "bilstm.png", "BiLSTM architecture", width_cm=13)
    w.text("**Transformer encoder** (the modern architecture) has no step-by-step memory. Its parts are:")
    w.bullets([
        "**Input projection:** the 5 numbers of each point become a vector of 192 numbers.",
        "**Position embedding:** a learned vector per position, because attention alone ignores order.",
        "**Multi-head self-attention (4 heads):** every point compares itself with every other point, "
        "Attention(Q, K, V) = softmax(QKᵀ / √d) V, and takes a weighted mix of them.",
        "**Feed-forward network:** two linear layers (192 → 384 → 192, GELU) applied to each point.",
        "**Residual connections and layer normalisation:** keep deep training stable.",
        "**Padding mask and average pooling:** padding is ignored; the points are averaged and classified.",
    ])
    w.figure(diagrams / "transformer.png", "Our Transformer", width_cm=13)
    w.figure(diagrams / "encoder_block.png", "Inside one encoder layer (used 4 times)", width_cm=12)
    w.table(["", "LSTM / BiLSTM", "Transformer"], [
        ["How it reads", "One point after another", "All points at the same time"],
        ["Link between far points", "Through memory carried over many steps", "Direct (attention)"],
        ["Order of points", "Built into the recurrence", "Must be added with position embeddings"],
        ["Work per drawing (n points, width d)", "about n × d², grows with n", "about n² × d + n × d²"],
        ["Parallel on a GPU", "Limited (step t needs step t-1)", "Very good"],
    ], caption="Principal architectural differences", widths=[4.5, 6, 6])

    w.heading("7.2 Results", 2)
    w.text(f"All three used the same split, batch size, Adam optimizer, cosine schedule and {config['epochs']} "
           f"epochs. Learning rates: LSTM 0.002, BiLSTM 0.002, Transformer 0.001. The BiLSTM and Transformer were "
           f"made almost the same size on purpose, so the comparison is fair.")
    w.text("**Differences between the models:** the input and preprocessing are identical. Only the learning rate "
           "and dropout differ (LSTM none, BiLSTM 0.2, Transformer 0.1).")
    w.table(["Model", "Total / trainable parameters", "Val. acc.", "Test acc.", "Top-3", "Macro F1",
             "Seconds per epoch (GPU)", "ms per drawing (CPU)"],
            [[name, f"{row['total_parameters']:,} / {row['trainable_parameters']:,}", f"{row['val_accuracy']:.2f}",
              f"{row['test_accuracy']:.2f}", f"{row['test_top3']:.2f}", f"{row['macro_f1']:.2f}",
              row["seconds_per_epoch"], row["cpu_ms_per_drawing"]] for name, row in comparison.items()],
            caption="Architecture comparison", size=8.5,
            bold_row=list(comparison).index(best))
    kaggle_shots("comparison")
    w.figure(figures / "learning_curves.png", "Training and validation curves of the three models")
    curves_figure = w.figures
    say(d["comparison"])

    # ---------------------------------------------------------------- 8 experiment 5
    w.heading("8. Experiment 5: Generalisation and errors")
    w.text(f"Overfitting shows as training accuracy far above validation accuracy (or validation loss going up). "
           f"Underfitting shows as both staying low. **The training and validation loss curves of all three models "
           f"are in Figure {curves_figure}** (top row: loss, bottom row: accuracy). The training accuracy below is "
           f"measured in test mode (dropout off), so the three columns can be compared directly.")
    w.table(["Model", "Train accuracy", "Validation accuracy", "Test accuracy", "Train minus test"],
            [[row["model"], percent(row["train_accuracy"]), percent(row["val_accuracy"]),
              percent(row["test_accuracy"]), f"{row['train_minus_test']:+.2f} points"] for row in r["generalisation"]],
            caption="Generalisation gap")
    say(d["generalisation"])
    w.figure(figures / "confusion_matrix.png", f"Confusion matrix of the {best} on the test set", width_cm=8)
    w.table(["True category", "Guessed as", "Times", "Share of that category"],
            [[row["true"], row["guessed_as"], row["times"], f"{row['percent_of_true']}%"]
             for row in r["errors"]["confused_pairs"][:8]], caption="Most common mistakes")
    w.table(["Hardest category", "Accuracy", "Easiest category", "Accuracy"],
            [[row["hardest"], f"{row['accuracy']}%", row["easiest"], f"{row['accuracy ']}%"]
             for row in r["errors"]["extremes"][:6]], caption="Hardest and easiest categories")
    w.figure(figures / "predictions.png", "Correct and wrong predictions with the model's confidence")
    say(d["errors"])

    # ---------------------------------------------------------------- 9 improvement
    w.heading("9. Proposed improvement: learning from half-finished drawings")
    w.text("**Problem.** In Pictionary the guess should come early. A model trained only on finished drawings has "
           "never seen an unfinished one.")
    w.text(f"**Change.** During training, half of the drawings in every batch are cut off at a random place "
           f"(15% to 100% of the points) and re-scaled, exactly as the demo would see an unfinished drawing. "
           f"Everything else stays the same: {best} architecture, data split, optimizer and number of epochs.")
    w.code(source_of("src/model.py", "cut_drawings"))
    w.table(["Part of drawing visible", "Before", "After", "Change", "Top-3 before", "Top-3 after"],
            [[row["drawn"], percent(row["before_accuracy"]), percent(row["after_accuracy"]),
              f"{row['change']:+.2f}", percent(row["before_top3"]), percent(row["after_top3"])]
             for row in improvement], caption="Test accuracy before and after the improvement")
    kaggle_shots("improvement")
    w.figure(figures / "improvement.png", "Accuracy while the drawing is being made", width_cm=11)
    w.figure(figures / "step_by_step.png", "Three test drawings, guessed after 25, 50, 75 and 100%", width_cm=14.5)
    say(d["improvement"])

    # ---------------------------------------------------------------- 10 demo
    w.heading("10. Working demo")
    w.text("The demo is a web page that runs on a normal laptop without a GPU (double-click run_demo.bat). The "
           "user draws with the mouse and both models guess live. It also has a 20-second **draw this word** "
           "game, a replay of a real test drawing, and a small view of what the model actually receives. "
           "Automatic tests check that the demo gives the same probabilities as the Kaggle notebook on 200 test "
           "drawings.")
    for shot, caption, width in d["demo_shots"]:
        w.figure(screenshots / shot, caption, width_cm=width)
    say(d["demo"])

    # ---------------------------------------------------------------- 11 limitations
    w.heading("11. Limitations")
    w.bullets([
        f"Only {classes} categories; anything else is forced into one of them (there is no 'unknown' answer).",
        "Only drawings that Google's game recognised are used, so accuracy on messy drawings will be lower.",
        "We took the first recognised drawings of each file, not a random sample of the whole file.",
        "There is no player identity, so the same person may appear in training and test.",
        "Drawings in the demo are made with a mouse or touchpad, which differs from the original players.",
        "Each setting was trained once with one random seed, so very small differences may be chance.",
        "In Experiment 4 the learning rates were not searched separately for each architecture.",
    ])
    w.heading("12. Conclusion")
    say(d["conclusion"])

    w.heading("13. Key code")
    w.text("The complete code is in the submitted folder. Turning a drawing into numbers:")
    w.code(source_of("src/model.py", "make_features"))
    w.text("The Transformer used for sequence classification:")
    w.code(source_of("src/model.py", "StrokeTransformer"))

    w.heading("14. References")
    w.bullets([
        f"Google Creative Lab. The Quick, Draw! Dataset. {PROJECT_URL}",
        "Ha, D. and Eck, D. (2017). A neural representation of sketch drawings. arXiv:1704.03477.",
        "Xu, P. et al. (2020). Deep learning for free-hand sketch: a survey. arXiv:2001.02600.",
        "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural Computation 9(8).",
        "Schuster, M. and Paliwal, K. (1997). Bidirectional recurrent neural networks. IEEE Trans. Signal Processing 45(11).",
        "Vaswani, A. et al. (2017). Attention is all you need. NeurIPS.",
        "Sutskever, I. et al. (2013). On the importance of initialization and momentum in deep learning. ICML.",
        "Kingma, D. and Ba, J. (2015). Adam: a method for stochastic optimization. ICLR.",
        "Douglas, D. and Peucker, T. (1973). Algorithms for the reduction of the number of points required to "
        "represent a digitized line. The Canadian Cartographer 10(2).",
        "Paszke, A. et al. (2019). PyTorch: an imperative style, high-performance deep learning library. NeurIPS.",
    ], style="List Number 2")

    out_folder.mkdir(parents=True, exist_ok=True)
    docx = (out_folder / "AI_Pictionary_Report.docx").resolve()
    w.save(docx)
    print("saved", docx)
    if make_pdf:
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(ROOT / "tools" / "export_pdf.ps1"), "-Docx", str(docx),
                        "-Pdf", str(docx.with_suffix(".pdf"))], check=True, timeout=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "report")
    parser.add_argument("--no-pdf", action="store_true")
    arguments = parser.parse_args()
    build(arguments.results, arguments.out, not arguments.no_pdf)

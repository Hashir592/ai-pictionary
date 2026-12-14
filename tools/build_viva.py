"""Build report/Viva_Guide.docx (and .pdf): short answers to study before the viva.

    python tools/build_viva.py
"""

import argparse
import json
import subprocess
from pathlib import Path

from docx_helpers import Writer, BLUE

ROOT = Path(__file__).resolve().parent.parent


def build(results_folder, out_folder, make_pdf=True):
    r = json.loads((results_folder / "results.json").read_text())
    comparison = {row["model"]: row for row in r["comparison"]}
    best = r["errors"]["best_model"]
    optimizers = {row["optimizer"]: row for row in r["optimizers"]["table"]}
    speed = {row["model"]: row for row in r["speed"]["rows"]}
    improvement = {row["drawn"]: row for row in r["improvement"]["table"]}
    classes = r["config"]["categories"]

    w = Writer()
    w.page_numbers()

    def qa(question, answer):
        w.text(f"**{question}**", space_after=1).paragraph_format.keep_with_next = True
        w.text(answer, space_after=7)

    w.text("AI Pictionary: Viva Guide", bold=True, size=20, colour=BLUE)
    w.text("Study aid only. Not part of the submission.", italic=True)

    w.heading("The project in 30 seconds")
    w.text(f"\"We play Pictionary with a neural network. The network reads the **pen strokes in the order they are "
           f"drawn** and guesses one of {classes} objects while you are still drawing. We compared an LSTM, a "
           f"BiLSTM and a Transformer on 500,000 drawings from Google's Quick, Draw!, and improved the best one "
           f"by also training it on half-finished drawings.\"")

    w.heading("Numbers to remember")
    w.table(["What", "Value"], [
        ["Data", f"{r['data']['total_drawings']:,} drawings, {classes} classes, split 70/15/15"],
        ["Input", "128 points x 5 numbers (x, y, dx, dy, pen_up)"],
    ] + [[f"{name} test accuracy / parameters",
          f"{row['test_accuracy']:.2f}% / {row['trainable_parameters']:,}"] for name, row in comparison.items()] + [
        ["Optimizers (validation accuracy)",
         ", ".join(f"{name} {row['final_val_accuracy']:.1f}%" for name, row in optimizers.items())],
        ["GPU speedup", ", ".join(f"{name} {row['speedup']}x" for name, row in speed.items())],
        ["Improvement at 25% / 50% drawn",
         f"{improvement['25%']['before_accuracy']:.1f} to {improvement['25%']['after_accuracy']:.1f}%, "
         f"{improvement['50%']['before_accuracy']:.1f} to {improvement['50%']['after_accuracy']:.1f}%"],
        ["Improvement at 100% drawn",
         f"{improvement['100%']['before_accuracy']:.1f} to {improvement['100%']['after_accuracy']:.1f}%"],
        ["Random guessing", f"{100 / classes:.0f}%"],
    ], widths=[6, 10.5])

    w.heading("Data and preprocessing")
    qa("Why use strokes and not the picture?",
       "The order of drawing is information a picture throws away, and it makes this a sequence problem (Track B). "
       "It also lets us guess in the middle of a drawing.")
    qa("What are the 5 input numbers?",
       "x and y position, dx and dy (movement since the previous point), and pen_up (1 at the end of a stroke).")
    qa("What does simplification do?",
       "Moves the drawing to the corner, scales it to 255, puts a point every 1 unit, then Ramer-Douglas-Peucker "
       "removes points that do not change the shape. The demo does the same to mouse drawings.")
    qa("Drawings have different lengths. How do you handle that?",
       "We pad to 128 points. The LSTMs use packed sequences, and the Transformer uses a padding mask, so padding "
       "is never read.")
    qa("Why train, validation AND test?",
       "Training updates the weights, validation is used to choose (learning rate, best epoch, best model), and "
       "test is used only once at the end, so the reported number is honest.")
    qa("Is there any data leakage?",
       "The three parts share no drawing. A possible weak point: the data has no player ID, so one person could "
       "appear in both training and test.")

    w.heading("RNN, LSTM, GRU")
    qa("What is an RNN and what is its problem?",
       "It reads a sequence step by step and passes a hidden state forward. Over long sequences the gradient is "
       "multiplied many times and vanishes or explodes, so it forgets early information.")
    qa("How does an LSTM solve this?",
       "It adds a cell state (long-term memory) that is changed by adding and by gating, not by repeated "
       "multiplication. Forget gate: what to erase. Input gate: what to store. Output gate: what to show.")
    qa("LSTM equations?",
       "f = sigmoid(W_f [h, x]), i = sigmoid(W_i [h, x]), o = sigmoid(W_o [h, x]), c~ = tanh(W_c [h, x]), "
       "c = f * c_old + i * c~, h = o * tanh(c).")
    qa("What is a GRU?",
       "A lighter version with two gates (update and reset) and no separate cell state. Fewer parameters, often "
       "similar accuracy. We did not use it.")
    qa("What does 'bidirectional' mean?",
       "One LSTM reads start to end and another end to start; their outputs are joined, so each point knows its "
       "past and its future. For a half-finished drawing the 'future' is simply the part drawn so far.")
    qa("Why gradient clipping?",
       "It limits the size of the gradient (to 1.0) so one bad batch cannot make training jump or explode.")

    w.heading("Transformer and attention")
    qa("Explain self-attention simply.",
       "Every point makes a query, a key and a value. The query is compared with all keys to get weights "
       "(softmax of QK/sqrt(d)), and the output is the weighted sum of values. So each point can directly use "
       "any other point.")
    qa("Why divide by sqrt(d)?",
       "Large dot products push softmax to almost 0 or 1, where gradients are tiny. Dividing keeps them moderate.")
    qa("Why several heads?",
       "Each head can look for a different relation (for example nearby points, or the start of the same stroke). "
       "We use 4 heads of size 48.")
    qa("Why position embeddings?",
       "Attention alone does not know the order of points. We add a learned vector for each position.")
    qa("What else is inside an encoder layer?",
       "A feed-forward network on each point, residual (skip) connections and layer normalisation. We use 4 layers.")
    qa("Why only the encoder?", "We classify a sequence; we do not generate one, so no decoder is needed.")
    qa("LSTM vs Transformer in one line?",
       "LSTM reads one step at a time with a memory; the Transformer sees all steps at once and runs in parallel, "
       "but its cost grows with the square of the length.")

    w.heading("Training, optimizers, hardware")
    qa("Loss function?", "Cross-entropy: it punishes giving low probability to the correct class.")
    qa("SGD vs momentum vs Adam?",
       "SGD steps along the current gradient. Momentum keeps a running average of past gradients, so it moves "
       "faster in consistent directions and shakes less. Adam also gives every weight its own step size using "
       "running averages of the gradient and of its square.")
    qa("Why a different learning rate for each optimizer?",
       "Their step sizes are on different scales (momentum 0.9 makes steps about 10 times bigger), so one shared "
       "value would be unfair. We searched each one.")
    qa("Did you check even higher learning rates?",
       "Yes, in a second small notebook. SGD improved at 3.0, momentum improved a little at 1.0, but Adam at 0.01 "
       "looked best after one epoch and then collapsed. Lesson: a 1-epoch search likes rates that are too high, "
       "so the full curve must be checked for stability.")
    qa("What is the cosine schedule?",
       "The learning rate starts high and falls smoothly to zero, so the last epochs fine-tune.")
    qa("Why is the GPU faster?",
       "Training is mostly large matrix multiplications. A GPU has thousands of small cores and very fast memory "
       "and does them in parallel; the CPU has only a few cores.")
    qa("How did you prove the GPU was used?",
       "We recorded nvidia-smi utilisation and memory every 2 seconds while training, and saved a snapshot.")
    qa("Why warm-up steps and synchronize when timing?",
       "The first steps include one-time setup. GPU commands run in the background, so we wait for them to finish "
       "before stopping the clock.")

    w.heading("Evaluation and improvement")
    qa("What are accuracy, top-3 and macro F1?",
       "Accuracy: share of correct first guesses. Top-3: the right answer is among 3 guesses. Macro F1: the F1 "
       "score (balance of precision and recall) averaged over classes equally.")
    qa("How do you detect overfitting and underfitting?",
       "Overfitting: training much better than validation, or validation loss rising. Underfitting: both poor.")
    qa("What did you do against overfitting?",
       "A large dataset, dropout, keeping the weights of the best validation epoch, and the cut-off augmentation.")
    qa("What exactly is your improvement?",
       "Half of the drawings in each training batch are cut at a random place (15% to 100%) and re-scaled. The "
       "model learns to recognise unfinished drawings. Everything else is unchanged, so the difference comes from "
       "this change only. It is the function cut_drawings in src/model.py.")
    qa("Why re-scale after cutting?",
       "The demo scales whatever is on the screen to 255. Without re-scaling, training would not look like real use.")
    qa("What are the limits of your system?",
       f"Only {classes} classes, no 'unknown' answer, trained on recognised drawings only, one seed per setting.")
    qa("What would you do next?",
       "All 345 classes, a convolution in front of the Transformer, an 'I am not sure yet' answer, several seeds.")

    w.heading("Where things are in the code")
    w.table(["Topic", "File / function"], [
        ["Simplifying a drawing", "src/strokes.py: simplify_drawing, resample, rdp"],
        ["The 5 features", "src/model.py: make_features"],
        ["The 3 models", "src/model.py: SmallLSTM, BiLSTM, StrokeTransformer"],
        ["Improvement", "src/model.py: cut_drawings"],
        ["Training loop", "notebook: train_model"],
        ["All experiments", "notebook/ai_pictionary.ipynb"],
        ["Demo", "app/server.py and app/static/index.html"],
    ], widths=[5, 11.5])

    w.heading("Demo in front of the teacher (about 2 minutes)")
    w.bullets([
        "Double-click run_demo.bat before the viva, so it is already open.",
        "Click 'Watch an example' once: shows the guesses changing as a real drawing appears.",
        "Draw something simple, slowly, for example a house, a star, a fish or an apple.",
        "Point at the two columns: the improved model usually settles on the answer earlier.",
        "Press 'Play: draw a word' and let ma'am draw.",
        "Be honest if it guesses wrong: show the top 5 and explain which categories look alike.",
    ], style="List Number")
    w.heading("Split the speaking (group of 3)")
    w.bullets([
        "**Member 1:** problem, dataset, preprocessing, demo.",
        "**Member 2:** LSTM, BiLSTM, Transformer, comparison.",
        "**Member 3:** optimizers, CPU vs GPU, errors, improvement.",
    ])

    out_folder.mkdir(parents=True, exist_ok=True)
    docx = (out_folder / "Viva_Guide.docx").resolve()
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

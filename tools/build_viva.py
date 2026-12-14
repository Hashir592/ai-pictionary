"""Build report/Viva_Complete_Guide.docx (and .pdf): everything to study before the viva.

    python tools/build_viva.py

Numbers come from results/results.json and results/lr_check.json, and the code boxes are copied
from the real source files, so the guide always matches the project.
"""

import argparse
import json
import subprocess
import textwrap
from pathlib import Path

from docx.shared import Cm, Pt
from docx.oxml import OxmlElement
from docx_helpers import Writer, BLUE, GREY, shade

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = "notebook/ai_pictionary.py"


def snippet(path, start, end=None):
    """Copy lines from the real source file: from the first line containing `start` to the line containing `end`."""
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    first = next(i for i, line in enumerate(lines) if start in line)
    last = first
    if end:
        last = next(i for i in range(first, len(lines)) if end in lines[i])
    return textwrap.dedent("\n".join(lines[first:last + 1]))


def build(results_folder, out_folder, make_pdf=True):
    r = json.loads((results_folder / "results.json").read_text())
    lr = json.loads((results_folder / "lr_check.json").read_text()) if (results_folder / "lr_check.json").exists() else None
    comparison = {row["model"]: row for row in r["comparison"]}
    optimizers = {row["optimizer"]: row for row in r["optimizers"]["table"]}
    speed = {row["model"]: row for row in r["speed"]["rows"]}
    improvement = {row["drawn"]: row for row in r["improvement"]["table"]}
    gap = {row["model"]: row for row in r["generalisation"]}
    classes = r["config"]["categories"]
    split = r["split"]
    steps = split["train"] // r["config"]["batch_size"]
    pairs = r["errors"]["confused_pairs"]
    extremes = r["errors"]["extremes"]
    lstm, bilstm, trans = comparison["LSTM"], comparison["BiLSTM"], comparison["Transformer"]

    w = Writer(size=10.5)
    w.page_numbers()

    # ------------------------------------------------------------------ small helpers
    def qa(question, answer):
        w.text(f"**Q. {question}**", space_after=1).paragraph_format.keep_with_next = True
        w.text(answer, space_after=7)

    def numbered(items):
        for number, item in enumerate(items, 1):
            paragraph = w.text(f"{number}.  {item}", space_after=1)
            paragraph.paragraph_format.left_indent = Cm(0.9)
            paragraph.paragraph_format.first_line_indent = Cm(-0.6)

    def say(text):
        """A shaded box with something you can say out loud."""
        table = w.doc.add_table(rows=1, cols=1)
        table.style = "Table Grid"
        cell = table.rows[0].cells[0]
        shade(cell, "EAF3E4")
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(0)
        for number, part in enumerate(("**Say it like this:** " + text).split("**")):
            run = paragraph.add_run(part)
            run.bold = number % 2 == 1
            run.font.size = Pt(10)
        w.doc.add_paragraph().paragraph_format.space_after = Pt(0)

    def code(source, caption):
        w.text(f"**{caption}**", space_after=1).paragraph_format.keep_with_next = True
        w.code(source, size=7.5)
        w.doc.tables[-1].rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))   # never split a code box

    def figure(name, caption, width):
        w.figure(ROOT / "results" / name, caption, width)

    # ------------------------------------------------------------------ title
    w.text("AI Pictionary", bold=True, size=26, colour=BLUE, space_after=0)
    w.text("The complete viva guide (A to Z)", bold=True, size=16, colour=BLUE, space_after=2)
    w.text("For you only. Not part of the submission. Written in very simple English.", italic=True, colour=GREY)

    w.heading("How to use this guide")
    w.bullets([
        "**Read parts 1 to 3 first.** They give the big picture and the questions that were really asked before.",
        "**Parts 4 to 10 explain everything** (data, models, training, results, demo) with the questions "
        "ma'am can ask and a short answer for each.",
        "**Parts 11 to 14 are for the code viva.** They tell you where each thing is in the code, show the "
        "important pieces of code, and explain them line by line.",
        "**Part 16 is the step-by-step plan** for the day: which file to open, what to say, in which order.",
        f"In the code, every important place has a comment that starts with **KEY POINT**. Press Ctrl+F and type "
        f"KEY POINT to jump between them.",
        "If you do not know an answer, say what you do know, and say it calmly. A short true answer is better "
        "than a long wrong one.",
    ])
    w.text("**Contents**", space_after=2)
    w.contents()
    w.page_break()

    # ================================================================== 1 overview
    w.heading("1. The project in simple words")
    w.text("**What did we make?** A program that plays Pictionary. You draw with the mouse, and a neural network "
           "guesses what you are drawing **while you are still drawing**. It knows 100 everyday things "
           "(cat, house, pizza, guitar and so on).")
    w.text("**How does it see the drawing?** It does **not** look at a picture. It reads the **pen strokes in the "
           "order you drew them**: a list of points (x, y) one after another. This is called a **sequence**. "
           "Deep learning models for sequences (LSTM, Transformer) are exactly what our course topic (Track B, "
           "sequence learning) is about.")
    w.text("**Why is this a good project?**")
    w.bullets([
        "The data is free, big and already labelled (Google's Quick, Draw!, 500,000 drawings used).",
        "It is a real sequence problem: the order of the strokes is information.",
        "It lets us do all the experiments the guide asks for (optimizers, CPU vs GPU, model comparison, errors).",
        "It has a live demo that anyone can understand in 10 seconds.",
        "It has our own improvement that is easy to explain and shows a big result.",
    ])
    w.text("**What did we do, step by step?**")
    numbered([
        "Downloaded 100 categories x 5,000 drawings = 500,000 drawings from Google's Quick, Draw!.",
        "Turned each drawing into 128 points with 5 numbers each.",
        "Split the data: 70% to learn from, 15% to choose settings, 15% for the final test.",
        "Trained three models: **LSTM** (small baseline), **BiLSTM** and **Transformer**. Compared them.",
        "Compared three **optimizers**: SGD, SGD with momentum, Adam.",
        "Measured **CPU against GPU** speed on Kaggle.",
        "Looked at the **mistakes**: which categories get mixed up, and why.",
        "Made an **improvement**: also trained the best model on half-finished drawings.",
        "Built a **demo** you can run on a normal laptop, and tested the code with 11 automatic tests.",
    ])
    say(f"We built an AI that guesses what you are drawing while you draw. It reads the pen strokes as a sequence. "
        f"We trained three models, an LSTM, a BiLSTM and a Transformer, on 500,000 drawings from Google's Quick, "
        f"Draw!. The best, the BiLSTM, gets {bilstm['test_accuracy']:.1f}% on drawings it has never seen. Then we "
        f"improved it so that it also works on half-finished drawings.")
    figure("diagrams/pipeline.png", "The whole pipeline, from the dataset to the demo.", 16.5)

    # ================================================================== 2 numbers
    w.heading("2. Numbers to remember")
    w.table(["What", "Value"], [
        ["Dataset", "Google Quick, Draw! (CC BY 4.0), simplified files"],
        ["Size used", f"{r['data']['total_drawings']:,} drawings = {classes} categories x 5,000"],
        ["Split (same for all models)", f"train {split['train']:,} / validation {split['validation']:,} / test {split['test']:,} (70 / 15 / 15)"],
        ["Input to the models", "128 points x 5 numbers (x, y, dx, dy, pen_up)"],
        ["Random guessing would give", f"{100 / classes:.0f}%"],
        ["LSTM (baseline)", f"{lstm['trainable_parameters']:,} parameters, test {lstm['test_accuracy']:.2f}%, top-3 {lstm['test_top3']:.2f}%"],
        ["BiLSTM (chosen)", f"{bilstm['trainable_parameters']:,} parameters, test {bilstm['test_accuracy']:.2f}%, top-3 {bilstm['test_top3']:.2f}%"],
        ["Transformer", f"{trans['trainable_parameters']:,} parameters, test {trans['test_accuracy']:.2f}%, top-3 {trans['test_top3']:.2f}%"],
        ["Optimizers (10 epochs, validation)", ", ".join(f"{n} {row['final_val_accuracy']:.1f}%" for n, row in optimizers.items())],
        ["Chosen learning rates", ", ".join(f"{n} {row['learning_rate']}" for n, row in optimizers.items())],
        ["Batch size / epochs / seed", f"{r['config']['batch_size']} / {r['config']['epochs']} / {r['config']['seed']}"],
        ["GPU speed-up (20 training steps)", ", ".join(f"{n} {row['speedup']}x ({row['cpu_seconds']:.0f} s CPU, {row['gpu_seconds']:.1f} s GPU)" for n, row in speed.items())],
        ["Improvement: 25% drawn", f"{improvement['25%']['before_accuracy']:.1f}% to {improvement['25%']['after_accuracy']:.1f}%"],
        ["Improvement: 50% drawn", f"{improvement['50%']['before_accuracy']:.1f}% to {improvement['50%']['after_accuracy']:.1f}%"],
        ["Improvement: 75% drawn", f"{improvement['75%']['before_accuracy']:.1f}% to {improvement['75%']['after_accuracy']:.1f}%"],
        ["Improvement: 100% drawn", f"{improvement['100%']['before_accuracy']:.1f}% to {improvement['100%']['after_accuracy']:.1f}% (no real loss)"],
        ["Hardware used", f"Kaggle: {r['environment']['GPU']} GPU and {r['environment']['CPU']}"],
        ["Total training time", "4 hours 37 minutes for the full notebook"],
    ], widths=[5.6, 10.9], size=9.5)

    # ================================================================== 3 asked before
    w.heading("3. Questions that were really asked in earlier vivas")
    w.text("These are the questions your seniors were asked (originally in Urdu/English mix). The answers are ready.",
           italic=True, colour=GREY)
    qa("Dataset kahan se liya? (Where did you get the dataset?)",
       "From Google's **Quick, Draw!** dataset. It is public, free and licensed CC BY 4.0. Google collected it from "
       "an online game where people draw an object in 20 seconds. Our notebook downloads the files by itself from "
       "Google's storage (storage.googleapis.com/quickdraw_dataset), one file per category. Nothing was typed or "
       "labelled by us.")
    qa("Kia kam kar rahe hain? (What are you doing?)",
       "We are teaching a neural network to recognise hand-drawn doodles from the pen strokes, and to do it early, "
       "while the drawing is still half finished. Input: strokes. Output: one of 100 object names.")
    qa("Results dikhaein. (Show the results.)",
       "Open the notebook page and press Ctrl+F, type **Results on the test set**. You will see the comparison "
       f"table: LSTM {lstm['test_accuracy']:.1f}%, BiLSTM {bilstm['test_accuracy']:.1f}%, Transformer "
       f"{trans['test_accuracy']:.1f}%. Then Ctrl+F **Improvement: learn from half-finished** to show the "
       "before/after table and graph. Finally show the live demo.")
    qa("Overview project ka. (Give an overview of the project.)",
       "Use the box in Part 1. Short version: data, preprocessing, three models, three optimizers, CPU vs GPU, "
       "error analysis, our improvement, live demo.")
    qa("Dataset ke baare mein bohat sawal. (Many questions about the dataset.)",
       "See **Part 4**. It has more than 25 dataset questions with answers: where it comes from, how it looks, "
       "how big it is, how it was cleaned, how it was split, and why.")
    qa("Models konsy use kiye? (Which models did you use?)",
       "Three: an **LSTM** (small baseline), a **BiLSTM** (two layers, reads forwards and backwards) and a "
       "**Transformer encoder** (self-attention).")
    qa("Wo models kia karte hain? (What do those models do?)",
       "All three do the same job: they read the list of points and output 100 scores, one per category. The "
       "highest score is the guess. They differ in **how they read**: the LSTM reads one point at a time and "
       "keeps a memory; the BiLSTM does this in both directions; the Transformer lets every point look at every "
       "other point at once (attention). See Part 6.")
    qa("Ek se zyada models q use kiye? (Why more than one model?)",
       "1) To **compare** and find the best one, which the project guide asks for. 2) The small LSTM is a "
       "**baseline**: without it we could not say whether the bigger models are really better. 3) Each model has "
       "different strengths, and comparing them teaches us why one works better. Result: the baseline got "
       f"{lstm['test_accuracy']:.1f}%, the bigger models got about 90%.")
    qa("Optimizers konsy use kiye? (Which optimizers did you use?)",
       "Three: **SGD**, **SGD with momentum** and **Adam**. We compared them on the same model with the same data.")
    qa("Konsa optimizer kia karta hai? (What does each optimizer do?)",
       "An optimizer decides **how the weights change after each batch**. SGD moves the weights a small step "
       "against the gradient. Momentum remembers the previous steps, so it moves faster in a steady direction. Adam "
       "also remembers the past and gives each weight its own step size. Details in Part 7.")
    qa("Ek se zyada optimizers q? (Why more than one optimizer?)",
       "The guide asks us to compare them. It also shows that the optimizer changes how fast and how well a model "
       f"learns: after 10 epochs SGD reached {optimizers['SGD']['final_val_accuracy']:.1f}%, momentum "
       f"{optimizers['SGD + momentum']['final_val_accuracy']:.1f}%, Adam {optimizers['Adam']['final_val_accuracy']:.1f}%.")

    # ================================================================== 4 dataset
    w.heading("4. The dataset, A to Z")
    figure("data_samples.png", "Sample drawings from the dataset (one category per row). Real players drew these in 20 seconds.", 15)
    qa("What is Quick, Draw!?",
       "An online game by Google (2016). The game asks a player to draw an object in 20 seconds while a neural "
       "network tries to guess it. Google released the drawings as an open dataset.")
    qa("How big is the full dataset?",
       "About 50 million drawings in 345 categories. We used a part: 100 categories x 5,000 drawings = 500,000.")
    qa("Why did you choose this dataset?",
       "It is free, big, already labelled, needs no manual cleaning, and the drawings are stored as stroke "
       "sequences, which is exactly what a sequence-learning (Track B) project needs. It also allows a live demo.")
    qa("What is the licence?", "Creative Commons CC BY 4.0: free to use if we give credit to Google. We do, in the report and README.")
    qa("What does one record look like?",
       "One line of text (JSON) per drawing: the word, whether the game recognised it, and the drawing. The drawing "
       "is a list of strokes. Each stroke is two lists: all x values and all y values.")
    w.code('{"word": "house", "recognized": true,\n'
           ' "drawing": [ [[10, 120, 120, 10, 10], [80, 80, 200, 200, 80]],   # stroke 1 = [x list, y list]\n'
           '              [[10, 65, 120],          [80, 20, 80]] ]}           # stroke 2 (the roof)', size=8)
    qa("What are the x and y numbers?", "Positions on a 256 x 256 canvas, from 0 to 255. (0,0) is the top-left corner.")
    qa("What does 'simplified' mean?",
       "Google also released raw drawings. The simplified files are already cleaned: the drawing is moved to the "
       "top-left, scaled so its largest side is 255, points are placed evenly along each line, and points that do "
       "not change the shape are removed (Ramer-Douglas-Peucker). That makes the data small and uniform.")
    qa("What is the 'recognized' field and why do you filter on it?",
       "It says whether Google's own AI recognised the drawing in the game. We keep only recognised drawings. That "
       "removes most scribbles, empty drawings and wrong objects. It is our only cleaning step.")
    qa("Which 100 categories did you use? How did you choose?",
       "100 everyday objects (animals, food, vehicles, tools, shapes such as star and moon). The full list is in "
       "the Settings cell of the notebook (variable CATEGORIES). Some of them look alike, such as cup and coffee "
       "cup or bird and duck, which makes the problem harder and the error analysis interesting.")
    qa("Why only 100 categories and 5,000 each?",
       "Time and balance. Training on all 345 categories and all 50 million drawings would take days. With 100 x "
       "5,000 the full notebook still took 4 hours 37 minutes on a GPU. Every category has the same number of "
       "drawings, so the data is **balanced** and plain accuracy is a fair measure.")
    qa("Which 5,000 drawings did you take from each file?",
       "The first 5,000 recognised drawings in each category file. This is a fixed choice, so the experiment can be repeated.")
    qa("Is the data balanced?", "Yes, exactly 5,000 per category. Random guessing gives 1%.")
    qa("How long are the drawings?",
       f"Median {r['data']['median_points']:.0f} points and {r['data']['median_strokes']:.0f} strokes. Only "
       f"{r['data']['percent_longer_than_limit']:.2f}% of drawings have more than 128 points.")
    qa("Why 128 points as the maximum?",
       "Almost every drawing fits (99.6%), and a short fixed length makes training faster. Longer drawings are "
       "cut at 128, shorter ones are padded with zeros.")
    qa("What is padding and how do you stop the model from reading it?",
       "Padding means filling the empty places with zeros so every drawing has the same length (128). The "
       "LSTMs use 'packed sequences' which skip the padding. The Transformer gets a mask that hides it.")
    qa("What are the 5 input numbers for every point?",
       "x and y (position divided by 255, so about 0 to 1), dx and dy (how far the pen moved since the previous "
       "point), and pen_up (1 on the last point of a stroke, otherwise 0). dx and dy tell the model the "
       "direction and speed of drawing.")
    qa("Why do you use strokes and not the picture?",
       "The picture loses the order of drawing. The order tells a lot (people usually draw a circle first for "
       "a face). Strokes also let us guess **before** the drawing is finished, which a finished picture cannot.")
    qa("How did you split the data?",
       f"Inside every category, 70% training, 15% validation, 15% test: {split['train']:,} / {split['validation']:,} / "
       f"{split['test']:,} drawings. Random with a fixed seed (42), so it is repeatable. All models use exactly "
       "the same split.")
    qa("Why three parts (train, validation, test)?",
       "**Training** data changes the weights. **Validation** data is used to make choices (learning rate, which "
       "epoch to keep, which model is best). **Test** data is used only at the end, for the honest final number. "
       "If we chose settings with the test data, the final number would be too optimistic.")
    qa("Is there data leakage?",
       "The three parts share no drawing (the code checks this with an assert). One honest weak point: the files "
       "have no player ID, so the same person may have drawn in training and in test.")
    qa("Did you use data augmentation?",
       "Only in our improvement: during training, half of the drawings are cut off at a random place. For the "
       "normal models there is no augmentation.")
    qa("How is the data normalised?",
       "Every drawing is scaled so its largest side is 255. Then x and y are divided by 255. So all inputs are small numbers.")
    qa("How long does it take to download?",
       "A few minutes on Kaggle. The notebook downloads the 100 files in parallel (8 at a time) and stops reading "
       "each file after 5,000 recognised drawings. If a download fails it retries.")
    qa("Where in the code is the data loaded?",
       "Notebook, Experiment 1, the function download_category. Press Ctrl+F and type KEY POINT (where the dataset comes from).")

    # ================================================================== 5 preprocessing
    w.heading("5. Preprocessing: from mouse to numbers")
    w.text("Both the notebook (training) and the demo use the **same file, strokes.py**. So the model always sees "
           "the same kind of numbers.")
    w.table(["Step", "What happens", "Why"], [
        ["1. Move", "Drawing is shifted to the top-left corner", "Position on the screen should not matter"],
        ["2. Scale", "Largest side becomes 255", "Big and small drawings look the same"],
        ["3. Resample", "A point every 1 unit along each line", "Slow and fast drawers give the same line"],
        ["4. Simplify (RDP)", "Remove points that do not change the shape (epsilon = 2)", "Fewer points = faster and cleaner"],
        ["5. Pack", "Max 128 points, padded with zeros; pen_up = 1 at the end of each stroke", "Same length for every drawing"],
        ["6. Features", "x, y, dx, dy, pen_up for every point", "What the model actually reads"],
    ], widths=[2.8, 7.5, 6.2])
    qa("What is Ramer-Douglas-Peucker?",
       "A way to simplify a line. It keeps the two ends, finds the point farthest from the straight line between "
       "them, and keeps it only if it is farther than epsilon (2 units). It repeats this for each part. Straight "
       "pieces end up with just two points.")
    qa("Why do you simplify mouse drawings in the demo?",
       "The training data is in Google's simplified format. A mouse gives hundreds of raw points. If we sent "
       "them as they are, the model would see something different from what it learned on.")

    # ================================================================== 6 models
    w.heading("6. The models: what they are and why")
    w.text("**The big idea:** a model gets the 128 x 5 numbers and returns 100 scores. The biggest score is the guess. "
           "The three models are three different ways to read the same sequence.")
    w.table(["", "LSTM (baseline)", "BiLSTM (chosen)", "Transformer"], [
        ["Reads", "forwards, one point at a time", "forwards and backwards", "all points at once"],
        ["Layers", "1", "2", "4 encoder layers"],
        ["Size inside", "hidden = 128", "hidden = 192 (x2 directions)", "width = 192, 4 heads"],
        ["Parameters", f"{lstm['trainable_parameters']:,}", f"{bilstm['trainable_parameters']:,}", f"{trans['trainable_parameters']:,}"],
        ["Activations", "sigmoid and tanh (inside the LSTM)", "sigmoid and tanh (inside the LSTM)", "GELU (feed-forward), softmax (attention)"],
        ["Dropout", "none", "0.2", "0.1"],
        ["Final step", "last memory -> Linear", "average of all outputs -> Linear", "average -> LayerNorm -> Linear"],
        ["Test accuracy", f"{lstm['test_accuracy']:.2f}%", f"{bilstm['test_accuracy']:.2f}%", f"{trans['test_accuracy']:.2f}%"],
        ["Time per epoch (T4 GPU)", f"{lstm['seconds_per_epoch']:.0f} s", f"{bilstm['seconds_per_epoch']:.0f} s", f"{trans['seconds_per_epoch']:.0f} s"],
    ], widths=[3.3, 4.2, 4.5, 4.5], size=9)
    figure("diagrams/bilstm.png", "The BiLSTM model.", 13)
    figure("diagrams/transformer.png", "The Transformer model.", 13)
    w.heading("Basics you must know", level=2)
    qa("What is an RNN and what is its problem?",
       "A Recurrent Neural Network reads a sequence one step at a time and passes a 'memory' (hidden state) to the "
       "next step. The problem: on long sequences the training signal (gradient) is multiplied many times and "
       "either disappears or explodes, so the network forgets the early part.")
    qa("What is an LSTM and how does it fix this?",
       "LSTM means Long Short-Term Memory. It has a separate long-term memory (the cell state) that it changes "
       "with gates instead of repeated multiplication. Simple picture: a notebook. The **forget gate** erases "
       "old notes, the **input gate** writes new notes, the **output gate** decides what to read out.")
    qa("Write the LSTM equations.",
       "f = sigmoid(W_f [h, x]),  i = sigmoid(W_i [h, x]),  o = sigmoid(W_o [h, x]),  c~ = tanh(W_c [h, x]),  "
       "c = f * c_old + i * c~,  h = o * tanh(c). (h = hidden state, c = cell state, x = current input.)")
    qa("Which activation functions does an LSTM use?",
       "Sigmoid (0 to 1) for the three gates, because a gate is like a valve that is open or closed. Tanh (-1 to 1) "
       "for the new content and the output. They are built into PyTorch's nn.LSTM, so you cannot change them with "
       "one word in our code.")
    qa("What does 'bidirectional' mean?",
       "One LSTM reads the points from start to end and another from end to start. Their outputs are joined, so "
       "every point knows what came before **and** after it. That is why the BiLSTM has about 15 times more "
       "parameters than our one-layer LSTM.")
    qa("What is a GRU? Did you use it?",
       "A lighter LSTM with two gates and no separate cell state. We did not use it. LSTM is the classic choice "
       "and what the guide expects.")
    qa("Explain self-attention in simple words.",
       "Every point asks a question (query) and every point offers a label (key) and some content (value). We "
       "compare the question with all labels, turn the scores into percentages (softmax), and take a weighted "
       "mix of the contents. So each point can directly use any other point, near or far. Formula: "
       "softmax(Q K^T / sqrt(d)) V.")
    qa("Why divide by sqrt(d)?",
       "Without it the dot products get big, softmax becomes almost 0 or 1, and the gradients become tiny. "
       "Dividing keeps the numbers moderate.")
    qa("Why several attention heads?",
       "Each head can learn to look for a different relation, for example neighbouring points or the start of "
       "the same stroke. We use 4 heads (48 numbers each, 4 x 48 = 192).")
    qa("Why do you need position embeddings?",
       "Attention by itself does not know the order of the points. We add a learned vector for each position "
       "(1st point, 2nd point, ...) so the model knows the order.")
    qa("What else is inside a Transformer encoder layer?",
       "After attention: a small feed-forward network (with GELU) applied to each point, residual (skip) "
       "connections and layer normalisation. We stack 4 such layers.")
    qa("Why only the encoder, not the decoder?",
       "We classify a sequence, we do not generate one. The encoder is enough.")
    qa("LSTM versus Transformer in one sentence?",
       "The LSTM reads step by step with a memory; the Transformer sees all steps at once and can run in "
       "parallel, but its cost grows with the square of the length.")
    w.heading("Why these choices", level=2)
    qa("Why is the LSTM the baseline?",
       "It is the simplest sequence model. A baseline is the number to beat. Without it, 90% would mean nothing.")
    qa("Why did the BiLSTM win and not the Transformer?",
       f"On validation data the BiLSTM was best ({bilstm['val_accuracy']:.2f}% against {trans['val_accuracy']:.2f}%), "
       "so we chose it. But it is almost a tie. Honest reasons the Transformer did not win clearly: the "
       "drawings are short (median 41 points), the dataset is not huge, and Transformers usually need more data "
       "and tuning to beat LSTMs. The Transformer is faster to guess on a CPU "
       f"({trans['cpu_ms_per_drawing']:.1f} ms against {bilstm['cpu_ms_per_drawing']:.1f} ms per drawing).")
    qa("How did you choose the model for the demo?",
       "By the highest **validation** accuracy, never by test accuracy. In the code: Ctrl+F "
       "KEY POINT (which model we choose).")
    qa("Why mean pooling (average over all points) and not just the last point?",
       "The average uses information from all points. For a BiLSTM the last position only sees the start in one "
       "direction, so averaging is more reliable.")
    qa("How many parameters does the LSTM have? Show the calculation.",
       "An LSTM has 4 blocks of weights (3 gates and the new content). Each block: hidden x (input + hidden) "
       "weights plus 2 bias vectors. So 4 x (128 x (5 + 128) + 2 x 128) = 69,120. The final Linear layer: 128 x 100 "
       f"+ 100 = 12,900. Total 69,120 + 12,900 = **{lstm['trainable_parameters']:,}**. Correct!")
    qa("What is a parameter?", "A number inside the model that training can change (a weight or a bias). More parameters = a bigger model that can learn more, but needs more data and time.")

    # ================================================================== 7 training
    w.heading("7. Training: loss, optimizers and settings")
    w.heading("What happens in one training step", level=2)
    numbered([
        "Take a **batch** of 512 drawings.",
        "**Forward pass:** the model guesses (100 scores for each drawing).",
        "**Loss:** a number that says how wrong the guesses are (cross-entropy).",
        "**Backward pass (backpropagation):** find out how each weight should change to reduce the loss (the gradient).",
        "**Optimizer step:** change the weights a little in that direction.",
        f"Repeat for all {steps} batches = **1 epoch**. We train for 20 epochs = {steps * 20:,} weight updates.",
    ])
    w.heading("The optimizers", level=2)
    w.table(["Optimizer", "What it does", "Learning rate used", f"Val. accuracy after 10 epochs"], [
        ["SGD", "Steps straight against the gradient of the current batch. Simple, but slow and zig-zags.",
         f"{optimizers['SGD']['learning_rate']}", f"{optimizers['SGD']['final_val_accuracy']:.2f}%"],
        ["SGD + momentum (0.9)", "Keeps a running average of past gradients, like a rolling ball. Faster in a steady direction, less zig-zag.",
         f"{optimizers['SGD + momentum']['learning_rate']}", f"{optimizers['SGD + momentum']['final_val_accuracy']:.2f}%"],
        ["Adam", "Momentum plus a separate step size for every weight (from running averages of the gradient and of its square). Needs little tuning.",
         f"{optimizers['Adam']['learning_rate']}", f"{optimizers['Adam']['final_val_accuracy']:.2f}%"],
    ], widths=[3.0, 8.0, 2.6, 2.9], size=9)
    qa("Which optimizer was best and why?",
       f"Adam ({optimizers['Adam']['final_val_accuracy']:.1f}%), a little ahead of momentum "
       f"({optimizers['SGD + momentum']['final_val_accuracy']:.1f}%), and clearly ahead of plain SGD "
       f"({optimizers['SGD']['final_val_accuracy']:.1f}%). It also learned fastest: it passed 50% accuracy after "
       f"{optimizers['Adam']['epochs_to_50_percent']} epoch, momentum after {optimizers['SGD + momentum']['epochs_to_50_percent']}, SGD after {optimizers['SGD']['epochs_to_50_percent']}.")
    qa("Which optimizer did you use for the final models?",
       "Adam, with a cosine learning-rate schedule: 0.002 for LSTM and BiLSTM, 0.001 for the Transformer. "
       "Transformers are usually trained with a smaller learning rate.")
    qa("How did you pick the learning rate for each optimizer?",
       "A short search: train 1 epoch with 3 learning rates for each optimizer and keep the one with the lowest "
       "validation loss. The same model, same data, same starting weights, so the comparison is fair.")
    qa("Why a different learning rate for each optimizer?",
       "Their step sizes are on different scales. Momentum 0.9 makes steps about 10 times bigger, and Adam works "
       "with much smaller numbers. One shared value would be unfair to some of them.")
    if lr:
        qa("Did you check even higher learning rates?",
           "Yes. All three best values were at the top of our search range, so we ran a second notebook "
           "(lr_check). SGD with 3.0 and momentum with 1.0 improved a little (88.7% and 89.8% after 10 epochs). "
           "Adam with 0.01 looked best after one epoch (78.7%), reached 84.5% later, but then **collapsed to 3%** "
           "before the 10 epochs ended. "
           "Lesson: a one-epoch search likes learning rates that are too high. We must look at the whole curve.")
    qa("What is the learning rate?", "The size of the step the optimizer takes. Too small: learning is very slow. Too large: training jumps around or breaks (as Adam at 0.01 did).")
    qa("What is the cosine schedule?", "The learning rate starts high and falls smoothly to zero following a cosine curve. Early on it learns fast; at the end it makes small, careful changes.")
    qa("What is the loss function and why that one?",
       "Cross-entropy. It is the standard loss for choosing one category out of many. It is small when the model "
       "gives a high probability to the correct category and large when it does not. PyTorch's CrossEntropyLoss "
       "applies the softmax by itself, so our models output raw scores.")
    qa("What is softmax?", "It turns the 100 raw scores into 100 percentages that add up to 100%. The demo's probability bars are softmax outputs.")
    qa("What is gradient clipping and why do you use it?", "If the gradient is larger than 1.0, it is shrunk to 1.0. One strange batch cannot throw the weights far away. It keeps training stable, especially for LSTMs.")
    qa("What is dropout?", "During training a fraction of the numbers (0.2 = 20%) is randomly switched off at each step. The model cannot depend on any single number, so it overfits less. It is switched off when we test (model.eval()).")
    qa("What is a batch? Why 512?", "A batch is the group of drawings used for one weight update. 512 gives a stable gradient and uses the GPU well. Bigger batches are faster per epoch but make fewer updates and need more memory.")
    qa("What is an epoch?", f"One full pass over all {split['train']:,} training drawings. We train for 20 epochs for the model comparison and 10 for the optimizer comparison.")
    qa("How do you keep the best model?",
       "After every epoch we check validation accuracy. If it is the best so far, we copy the weights. At the end "
       "we load the best weights back. So we never keep a worse, later epoch.")
    qa("Why the same seed for every model?", "Same seed = same starting weights and same data order, so any difference in the result comes from the thing we changed, not from luck.")

    # ================================================================== 8 experiments
    w.heading("8. The experiments and their results")
    w.text("The notebook has five experiments and one improvement, in this order. For each: what we did, what we "
           "found, and what to say.")
    w.heading("Experiment 1: dataset and baseline", level=2)
    w.text("We explored the data (sample drawings, points per drawing, strokes per drawing, balanced categories), "
           f"showed the preprocessing, split the data and trained the baseline LSTM. **Result:** {lstm['test_accuracy']:.2f}% "
           f"test accuracy (top-3 {lstm['test_top3']:.2f}%), against 1% for random guessing.")
    w.heading("Experiment 2: optimizers", level=2)
    w.text("Same BiLSTM, same data, only the optimizer changes. See the table in Part 7. **Result:** "
           "Adam > momentum > SGD, and Adam is also the fastest to reach 50%.")
    w.heading("Experiment 3: CPU against GPU", level=2)
    w.text("See Part 9.")
    w.heading("Experiment 4: comparing the architectures", level=2)
    w.table(["Model", "Parameters", "Val. acc.", "Test acc.", "Top-3", "Macro F1", "Time / epoch", "CPU ms / drawing"], [
        [n, f"{row['trainable_parameters']:,}", f"{row['val_accuracy']:.2f}", f"{row['test_accuracy']:.2f}", f"{row['test_top3']:.2f}",
         f"{row['macro_f1']:.2f}", f"{row['seconds_per_epoch']:.0f} s", f"{row['cpu_ms_per_drawing']:.1f}"]
        for n, row in comparison.items()], widths=[2.4, 2.4, 1.7, 1.8, 1.6, 1.9, 2.3, 2.4], size=9, bold_row=1)
    w.text("**What to say:** the BiLSTM and the Transformer are about 7 points better than the small LSTM and almost "
           "equal to each other. We chose the BiLSTM by validation accuracy. The Transformer is faster for one guess "
           "on a CPU, but slower to train.")
    qa("What are accuracy, top-3 and macro F1?",
       "**Accuracy:** share of drawings where the first guess is right. **Top-3:** the right answer is among the "
       "first 3 guesses. **Macro F1:** F1 (a balance of precision and recall) calculated for each category and "
       "averaged, so every category counts equally.")
    qa("What are precision and recall?", "Precision: of the drawings the model called 'cat', how many really were cats. Recall: of all real cats, how many the model found.")
    w.heading("Experiment 5: generalisation and errors", level=2)
    w.table(["Model", "Train acc.", "Validation acc.", "Test acc.", "Train minus test"], [
        [n, f"{row['train_accuracy']:.2f}%", f"{row['val_accuracy']:.2f}%", f"{row['test_accuracy']:.2f}%", f"{row['train_minus_test']:.2f}"]
        for n, row in gap.items()], widths=[3.2, 3.0, 3.6, 3.0, 3.7], size=9)
    qa("Is your model overfitting?",
       f"A little. The BiLSTM gets {gap['BiLSTM']['train_accuracy']:.1f}% on training drawings and "
       f"{gap['BiLSTM']['test_accuracy']:.1f}% on test drawings: a gap of {gap['BiLSTM']['train_minus_test']:.1f} points. "
       "The small LSTM has a gap of only 3 points but is underfitting a bit (83%). The bigger models learn more "
       "and still do best on unseen data, so the gap is acceptable. We used dropout and kept the best validation "
       "epoch to limit it.")
    qa("How do you see overfitting and underfitting?",
       "Overfitting: training accuracy keeps rising but validation accuracy stops or loss goes up (a gap). "
       "Underfitting: both are low. We plot training against validation curves for every model (learning_curves.png).")
    qa("Which categories are confused most?",
       "Pairs that really look alike: " + "; ".join(
           f"{p['true']} as {p['guessed_as']} ({p['percent_of_true']}%)" for p in pairs[:5]) +
       ". Even humans would struggle with some of these.")
    qa("Which categories are easiest and hardest?",
       f"Hardest: {extremes[0]['hardest']} ({extremes[0]['accuracy']}%), {extremes[1]['hardest']} "
       f"({extremes[1]['accuracy']}%), {extremes[2]['hardest']} ({extremes[2]['accuracy']}%). Easiest: "
       f"{extremes[0]['easiest']} ({extremes[0]['accuracy ']}%), {extremes[1]['easiest']} ({extremes[1]['accuracy ']}%), "
       f"{extremes[2]['easiest']} ({extremes[2]['accuracy ']}%). Easy ones have a clear, unique shape.")
    qa("What is a confusion matrix?",
       "A table with the true category in the rows and the predicted category in the columns. A bright diagonal "
       "means mostly correct. Bright spots off the diagonal are the mistakes.")
    w.heading("The improvement: learning from half-finished drawings", level=2)
    w.text("**The problem:** the models were trained only on finished drawings. In the demo, the model must guess "
           "while you are still drawing, and then it is weak (it has never seen an unfinished drawing).")
    w.text("**Our fix:** during training, half of the drawings in every batch are **cut off at a random place** "
           "(keeping 15% to 100% of the points) and re-scaled. Same model, same optimizer, same data, same epochs. "
           "Only this one change.")
    w.table(["Part of the drawing visible", "Before", "After", "Change"], [
        [k, f"{v['before_accuracy']:.2f}%", f"{v['after_accuracy']:.2f}%", f"{v['change']:+.2f}"] for k, v in improvement.items()
    ], widths=[5.0, 3.5, 3.5, 3.5], size=9.5)
    figure("improvement.png", "Test accuracy while the drawing is being made, before and after the improvement.", 11)
    qa("Why re-scale after cutting?",
       "The demo scales whatever is on the screen to fit 255. If we did not do the same in training, the model "
       "would be trained on something different from real use.")
    qa("Did the improvement hurt finished drawings?", f"No. At 100% drawn: {improvement['100%']['before_accuracy']:.2f}% before, {improvement['100%']['after_accuracy']:.2f}% after. Practically the same.")
    qa("Is the improvement just luck?",
       "The gain is huge (+30 points at 50%), far bigger than normal differences between runs. Honest limit: we "
       "trained one run per setting, not several seeds.")
    qa("What are the limits of your project?",
       f"Only {classes} categories; the model always picks one of them (no 'I do not know'); trained on "
       "recognised drawings only; one run per setting; mouse drawings differ a bit from the phone and finger "
       "drawings in the dataset.")
    qa("What would you do next?", "All 345 categories, several seeds, a CNN in front of the Transformer, and an 'I am not sure yet' answer for early guesses.")

    # ================================================================== 9 cpu gpu
    w.heading("9. CPU against GPU")
    w.table(["Model", "Steps", "CPU time", "GPU time", "Speed-up"], [
        [n, f"{row['steps']} (batch {row['batch_size']})", f"{row['cpu_seconds']:.1f} s", f"{row['gpu_seconds']:.2f} s", f"{row['speedup']}x"]
        for n, row in speed.items()], widths=[3.2, 3.8, 3.0, 3.0, 3.5], size=9.5)
    w.text(f"Hardware: {r['environment']['GPU']} GPU against an {r['environment']['CPU']} with "
           f"{r['environment']['CPU cores']} cores (PyTorch used {r['speed']['cpu_threads']} threads). Same model, same "
           "input size, same batch size, same number of steps.")
    qa("Why is the GPU so much faster?",
       "Training is mostly huge matrix multiplications. A GPU has thousands of small cores that do them in "
       "parallel and has very fast memory. A CPU has a few strong cores that work one after another.")
    qa("Why is the speed-up bigger for the BiLSTM (107x) than for the Transformer (37x)?",
       "On the CPU the LSTM is very slow because it must go point by point (it cannot be parallel over time). "
       "NVIDIA's cuDNN library has special fast LSTM code for the GPU. The Transformer is already parallel, so it "
       "is not as slow on the CPU, and the gap is smaller.")
    qa("How did you prove the GPU was used?",
       "A small thread asked nvidia-smi every 2 seconds during training: GPU utilisation was about 98% for the "
       "BiLSTM and 100% for the Transformer; memory use peaked at 1.1 GB and 3.3 GB. We saved a screenshot of "
       "nvidia-smi and a graph.")
    qa("Why 'warm-up' steps and torch.cuda.synchronize() when timing?",
       "The first steps include one-time setup, so we do 3 untimed steps first. GPU commands run in the "
       "background, so before stopping the clock we wait until the GPU has really finished.")
    qa("Can the demo run without a GPU?", f"Yes. Guessing one drawing is small work: about {bilstm['cpu_ms_per_drawing']:.0f} ms on a CPU. Only training needs a GPU.")
    qa("Why did you train on Kaggle?", "Kaggle gives free GPUs (30 hours a week). Our laptop has no NVIDIA GPU, and the CPU would have needed many days.")

    # ================================================================== 10 demo
    w.heading("10. The demo")
    w.text("A small web page on your own computer. You draw with the mouse and see two sets of guesses: the **normal "
           "model** (trained on finished drawings) and the **improved model** (also trained on half-finished drawings).")
    w.table(["Part", "What it does"], [
        ["app/static/index.html", "The drawing page (canvas, probability bars, game, example replay)"],
        ["app/server.py", "A small Flask server. It loads the two trained models once and answers /predict"],
        ["src/strokes.py", "Simplifies the mouse drawing exactly like Google's data (shared with training)"],
        ["src/model.py", "The model classes (shared with training)"],
        ["models/*.pt", "The trained weights from Kaggle (normal.pt, improved.pt, and the others)"],
    ], widths=[4.5, 12.0])
    w.text("**What happens when you draw:** while you draw, the page sends the strokes to the server about 4 times a second -> the "
           "server simplifies them -> turns them into 128 x 5 numbers -> both models give 100 scores -> softmax -> "
           "the top 5 are sent back and shown as bars.")
    qa("Does the demo give the same answers as the notebook?",
       "Yes. We checked 200 test drawings: the probabilities differ by at most 0.000005. Our automatic tests also "
       "check this.")
    qa("What are the 11 tests?", "Automatic checks of the preprocessing (simplify, pack, features), the cut-off function, the models (output shape, padding is ignored), the server (answers, bad input is refused) and that the demo matches the notebook.")
    qa("What is 'What the AI actually sees'?", "The small picture on the right: the simplified points the model really receives, not your original drawing.")
    qa("How does 'Play: draw a word' work?", "It gives a random word from the 100 categories and 20 seconds. If the model guesses the word, you win.")
    qa("What if it guesses wrong in front of the teacher?", "Stay calm. Show the top 5, say which categories look alike, and click 'Watch an example' to show a real drawing it gets right. Mouse drawings are harder than the dataset's.")
    qa("Which framework did you use for the demo?", "Flask (Python) for the server, and plain HTML and JavaScript for the page. PyTorch runs the models on the CPU.")

    # ================================================================== 11 where is what
    w.heading("11. The code: where is what?")
    w.text("There are **two places** with code. The notebook runs on Kaggle and does all the training. The demo uses "
           "the trained weights. The model and preprocessing code is shared by both.")
    w.table(["File", "What is inside"], [
        ["notebook/ai_pictionary.ipynb (and .py)", "The main notebook: settings, data, training, all experiments, saving the models"],
        ["src/strokes.py", "Drawing -> numbers (simplify, resample, RDP, pack)"],
        ["src/model.py", "make_features, cut_drawings (the improvement), the three models, build_model, count_parameters"],
        ["app/server.py", "The demo server (Predictor class, /predict, /info, /example)"],
        ["app/static/index.html", "The drawing page"],
        ["models/", "Trained weights (.pt) and labels.json (the 100 categories)"],
        ["results/", "Plots, tables, logs from the real Kaggle run"],
        ["tests/test_all.py", "The 11 automatic tests"],
        ["run.py, run_demo.bat", "One-click start of the demo"],
    ], widths=[6.0, 10.5])
    w.heading("'Where is ...?' Use Ctrl+F", level=2)
    w.text("Open the notebook page (results/kaggle/executed_notebook.html) and press Ctrl+F. Type the words in the "
           "right column.")
    w.table(["Ma'am asks: where is ...", "Ctrl+F this", "Which file / cell"], [
        ["the settings (batch size, epochs, learning rates)", "KEY POINT (settings)", "notebook, Settings cell"],
        ["the dataset loading / where data comes from", "KEY POINT (where the dataset comes from)", "notebook, Experiment 1"],
        ["the cleaning (recognised only)", "KEY POINT (cleaning)", "notebook, download_category"],
        ["the train / validation / test split", "KEY POINT (train / validation / test split)", "notebook, Experiment 1"],
        ["the 5 input features", "KEY POINT (the 5 input features)", "model.py, make_features"],
        ["preprocessing of drawings", "KEY POINT (preprocessing)", "strokes.py, simplify_drawing"],
        ["the models", "KEY POINT (parameters)", "model.py, the three classes"],
        ["where you choose a model", "KEY POINT (choosing a model)", "model.py, MODELS and build_model"],
        ["the activation function", "KEY POINT (activation function)", "model.py, StrokeTransformer"],
        ["the number of parameters", "KEY POINT (number of parameters)", "model.py, count_parameters"],
        ["the loss function", "KEY POINT (loss function)", "notebook, training functions"],
        ["the training loop", "KEY POINT (the training loop)", "notebook, train_model"],
        ["forward, backward, optimizer step", "KEY POINT (one training step)", "notebook, train_model"],
        ["the optimizers", "KEY POINT (the three optimizers)", "notebook, make_optimizer (Experiment 2)"],
        ["the learning-rate schedule", "KEY POINT (learning-rate schedule)", "notebook, train_model"],
        ["where the best model is kept", "KEY POINT (best model)", "notebook, train_model"],
        ["training the baseline", "KEY POINT (training the baseline)", "notebook, Experiment 1"],
        ["CPU vs GPU timing", "KEY POINT (CPU vs GPU timing)", "notebook, Experiment 3"],
        ["CPU or GPU selection", "KEY POINT (CPU or GPU)", "notebook, imports cell"],
        ["training the BiLSTM / Transformer", "KEY POINT (comparing the models)", "notebook, Experiment 4"],
        ["which model was chosen", "KEY POINT (which model we choose)", "notebook, Experiment 5"],
        ["overfitting curves", "KEY POINT (overfitting check)", "notebook, Experiment 5"],
        ["the confusion matrix", "KEY POINT (error analysis)", "notebook, Experiment 5"],
        ["our improvement", "KEY POINT (our improvement)", "model.py cut_drawings, notebook train_model and Improvement"],
        ["saving the model for the demo", "KEY POINT (saving for the demo)", "notebook, last cell"],
        ["how the demo loads the model", "KEY POINT (the demo's brain)", "app/server.py (open it in an editor)"],
        ["live guessing in the demo", "KEY POINT (live guessing)", "app/server.py"],
    ], widths=[6.4, 6.0, 4.1], size=9)
    w.text("The notebook page already contains **src/strokes.py** and **src/model.py** (cells 'Drawing -> numbers' and "
           "'The models'). Only app/server.py is separate: if you are asked about it, open it in a text editor.",
           italic=True)

    # ================================================================== 12 code chunks
    w.heading("12. The important code, piece by piece")
    w.text("These are the real pieces of code from the project. Learn what each one does. You do **not** need to "
           "remember the exact words.")

    code(snippet(NOTEBOOK, "PER_CLASS = 5000", "BENCH_STEPS = 20"), "12.1 The settings (notebook, Settings cell)")
    w.text("These numbers control the experiment: 5,000 drawings per category, the seed, the batch size, epochs, and "
           "the learning rates tried for each optimizer. **To change an experiment you change a number here.**")

    code(snippet(NOTEBOOK, "for line in response:", "break"), "12.2 Reading the data (notebook, download_category)")
    w.text("Reads the Google file line by line. Skips drawings that were not recognised. Turns each drawing into the "
           "fixed 128-point array with pack(). Stops when it has 5,000 drawings.")

    code(snippet(NOTEBOOK, "split_rng = np.random", "test_ids.extend(ids[b:])"), "12.3 Train / validation / test split (notebook)")
    w.text("For every category: shuffle the drawings, the first 70% go to training (a), the next 15% to validation "
           "(a to b), the last 15% to test. Doing it inside every category keeps all three parts balanced.")

    code(snippet("src/model.py", "def make_features", "return features * real_point_mask"), "12.4 The 5 input features (src/model.py)")
    w.text("x and y are divided by 255. dx and dy are the difference to the previous point. pen_up is copied from "
           "the data. The last line sets the padding positions to zero.")

    code(snippet("src/model.py", "class BiLSTM", "return self.classifier(self.dropout(average))"), "12.5 The BiLSTM (src/model.py)")
    w.text("**__init__** builds the layers: a 2-layer bidirectional LSTM and a final Linear layer from 384 numbers "
           "(192 x 2 directions) to 100 scores. **forward** is what happens to the data: features -> packed "
           "sequence (skips padding) -> LSTM -> average over all real points -> dropout -> 100 scores. "
           "hidden, layers and dropout are the knobs.")

    code(snippet("src/model.py", "class StrokeTransformer", "return self.classifier(self.norm(average))"), "12.6 The Transformer (src/model.py)")
    w.text("embed: 5 numbers -> a vector of 192. position: a learned vector per position. The encoder: 4 layers of "
           "self-attention (4 heads) and feed-forward with the GELU activation. The mask hides padding. Then "
           "average -> LayerNorm -> Linear -> 100 scores.")

    code(snippet(NOTEBOOK, "# KEY POINT (one training step)", "optimizer.step()"), "12.7 One training step (notebook, train_model)")
    w.text("This is the heart of deep learning training. **1.** forward: the model guesses. **2.** loss: how wrong. "
           "**zero_grad:** clear old gradients (otherwise they add up). **3.** backward: compute gradients. "
           "Then clip them to size 1.0. **4.** step: the optimizer changes the weights.")

    code(snippet(NOTEBOOK, "def make_optimizer", "return torch.optim.Adam(parameters, lr=lr)"), "12.8 The three optimizers (notebook)")
    w.text("A plain function: give it a name and a learning rate, get an optimizer. SGD is plain. SGD with "
           "momentum=0.9 remembers past steps. Everything else is Adam.")

    code(snippet("src/model.py", "def cut_drawings", "return result * mask, new_lengths"), "12.9 Our improvement: cutting drawings (src/model.py)")
    w.text("Keeps the first part of every drawing (new_lengths), finds the smallest and largest x and y of what is "
           "left (low, high), and scales it so the largest side is 255 again. The last visible point is marked as a "
           "pen lift. The result looks like a real unfinished drawing.")

    code(snippet(NOTEBOOK, "if augment:", "cut_drawings(batch_points, batch_lengths, fraction)"), "12.10 Where the improvement is used (notebook, train_model)")
    w.text("When augment is on: each drawing gets a random fraction between 0.15 and 1.0. With 50% chance the fraction "
           "is set back to 1.0 (the whole drawing). So half of the drawings are cut, half are whole. The normal "
           "models run with augment=False.")

    code(snippet(NOTEBOOK, "def evaluate", "    }"), "12.11 Evaluation (notebook)")
    w.text("Gets the scores of a model on some data, then calculates the loss, the accuracy (argmax of the scores "
           "equals the true label) and the top-3 accuracy.")

    code(snippet(NOTEBOOK, "# KEY POINT (which model we choose)", "best_model = models[best_name]"), "12.12 Choosing the best model (notebook)")
    w.text("Looks at the comparison table and takes the model with the highest **validation** accuracy. The test set is not used for choosing.")

    code(snippet(NOTEBOOK, "def time_training", "return time.time() - start"), "12.13 CPU vs GPU timing (notebook, Experiment 3)")
    w.text("Same model and data are moved to the CPU or the GPU. Three warm-up steps, then the clock starts, 20 "
           "training steps run, and synchronize() waits for the GPU to finish before the time is read.")

    code(snippet("app/server.py", "    def predict(self, raw_strokes", "        return answer"), "12.14 The demo's prediction (app/server.py)")
    w.text("Raw mouse strokes -> simplify_drawing (the same code as training) -> both models give probabilities -> "
           "the 5 best categories with percentages are returned to the page.")

    # ================================================================== 13 change things
    w.heading("13. 'What if I change ...?' (changing the code)")
    w.text("Ma'am may ask where you would change something and what would happen. **You do not need to run "
           "it** (training takes hours). Point to the line and explain the effect.")
    w.table(["Change", "Where (Ctrl+F)", "What to change", "What happens"], [
        ["Activation function", "KEY POINT (activation function)", 'activation="gelu" -> "relu"',
         "The Transformer's feed-forward layer uses ReLU. Small effect. The LSTM gates (sigmoid, tanh) are fixed inside nn.LSTM."],
        ["Model size", "KEY POINT (parameters)", "hidden, layers, width, heads",
         "Bigger = more parameters, can learn more, but slower, needs more data, may overfit."],
        ["Dropout", "KEY POINT (parameters)", "dropout=0.2",
         "More dropout = less overfitting but may underfit. 0 = no dropout."],
        ["Learning rate", "KEY POINT (learning rates) / (comparing the models)", "LR_CHOICES, LEARNING_RATES, lr=",
         "Too small = slow learning. Too large = unstable (Adam 0.01 collapsed)."],
        ["Optimizer", "KEY POINT (the three optimizers)", "torch.optim.Adam -> SGD (or others)",
         "Changes how weights are updated. SGD needs a bigger learning rate and learns slower."],
        ["Batch size", "KEY POINT (batch size)", "BATCH_SIZE = 512",
         "Smaller = more updates per epoch, noisier, slower on a GPU. Larger = faster but needs more memory."],
        ["Number of epochs", "KEY POINT (epochs)", "EPOCHS = 20",
         "More = more learning but longer and may overfit. The best validation epoch is kept anyway."],
        ["Categories / data size", "KEY POINT (settings)", "CATEGORIES, PER_CLASS",
         "More categories = harder problem and longer training. More drawings per category = usually better."],
        ["Loss function", "KEY POINT (loss function)", "nn.CrossEntropyLoss()",
         "For choosing one of many classes this is the right choice. Others (like MSE) are for numbers."],
        ["Learning-rate schedule", "KEY POINT (learning-rate schedule)", "cosine=True / False",
         "False = constant learning rate (the optimizer experiments use this)."],
        ["Improvement strength", "KEY POINT (our improvement)", "0.85 + 0.15 and < 0.5 in train_model",
         "0.15 = shortest piece kept (15%). 0.5 = half of the drawings are cut. Change them to change the mix."],
        ["Max points", "KEY POINT (input size)", "MAX_POINTS in model.py AND strokes.py",
         "Must be the same in both. Larger keeps more of long drawings but is slower."],
        ["Quick test run", "KEY POINT (settings)", "QUICK = True",
         "Tiny run (10 categories, 2 epochs) only to check the code works."],
    ], widths=[2.6, 3.9, 4.0, 6.0], size=8.5)
    w.text("**Important:** after changing a model or training setting, the models must be **trained again** on Kaggle. "
           "The saved weights in models/ only fit the old settings. A different model shape cannot load old weights.",
           italic=True)

    # ================================================================== 14 general code questions
    w.heading("14. General code questions")
    qa("Where do you train the model?", "In the function train_model in the notebook (Ctrl+F KEY POINT (the training loop)). It is called for each model with a model, an optimizer and the number of epochs.")
    qa("Where do you choose the model?", "Two places. First, new_model(name) builds a model by name (it calls build_model in model.py). Second, after training, best_name picks the one with the highest validation accuracy.")
    qa("Where are the parameters of the model set?", "In the __init__ of each class in model.py: hidden size, layers, dropout, width, heads. The training numbers (batch size, epochs, learning rates) are in the Settings cell.")
    qa("How do you count parameters?", "count_parameters in model.py adds up p.numel() (the number of values) for every parameter of the model.")
    qa("What does model.train() and model.eval() do?", "train() switches dropout on. eval() switches it off, for testing and for the demo.")
    qa("What does torch.no_grad() do?", "It stops PyTorch from storing the information needed for gradients. Used when we only predict (evaluation, demo): it saves memory and time.")
    qa("What does optimizer.zero_grad() do?", "Clears the gradients of the last batch. PyTorch adds gradients up, so without it the old ones would mix with the new ones.")
    qa("What does loss.backward() do?", "Backpropagation: it calculates the gradient of the loss for every weight.")
    qa("What does optimizer.step() do?", "Changes every weight a little using its gradient. This is where the model learns.")
    qa("What does argmax do?", "Returns the position of the biggest number. scores.argmax(1) gives the category with the highest score for each drawing.")
    qa("What does .to(device) do?", "Moves the model or data to the GPU (cuda) or CPU. The model and the data must be on the same device.")
    qa("What is a tensor?", "PyTorch's array of numbers (like NumPy) that can live on the GPU and keeps track of gradients.")
    qa("What is pack_padded_sequence?", "It tells the LSTM the real length of each drawing so it skips the zero padding. Without it, the LSTM would also read the padding and the guess would be worse.")
    qa("What is nn.Linear?", "A fully connected layer: output = input x weights + bias. We use it at the end to turn the memory into 100 scores.")
    qa("What is state_dict() and torch.save()?", "state_dict() is the dictionary of all weights of a model. torch.save writes it to a .pt file. The demo loads it with load_state_dict.")
    qa("Why weights_only=True in torch.load?", "A safety option: it loads only numbers, never runs code hidden in a file.")
    qa("What is seed_everything?", "Sets the random seed (42) in Python, NumPy and PyTorch so the results can be repeated.")
    qa("What is batch_first=True?", "Tells the LSTM that the data is shaped (batch, points, features) with the batch first.")
    qa("How many batches are in one epoch?", f"{split['train']:,} training drawings divided by 512 = {steps} batches (steps).")
    qa("How do you test the code?", "11 automatic unit tests (python run.py --test), plus a browser test of the drawing page. All passed.")
    qa("How can someone run your project?", "Download the repository, double-click run_demo.bat (or run python run.py). It installs what is needed and opens the demo. No GPU and no account needed.")

    # ================================================================== 15 tricky
    w.heading("15. Tricky questions and honest answers")
    qa("Your accuracy is 90%, not 100%. Why?",
       "Doodles drawn in 20 seconds are messy, and some categories look alike (cup and coffee cup, bird and duck). "
       "Some drawings are bad. For comparison, random guessing gives 1%, and the correct answer is in the top 3 "
       "in 98% of the cases.")
    qa("Why is the Transformer not better than the LSTM?",
       "Our sequences are short (median 41 points) and the dataset is moderate. LSTMs are strong here. Transformers "
       "usually win with much more data and longer sequences. They tied, and we report it honestly.")
    qa("Can your model recognise something outside the 100 categories?",
       "No. It always picks one of the 100. It cannot say 'I do not know'. This is a limit, and a possible next step.")
    qa("Is your result reliable? You ran each model once.",
       "We used one fixed seed per setting because of the GPU time limit. The big differences (LSTM against "
       "BiLSTM, before against after the improvement) are far larger than normal run-to-run changes. Small "
       "differences (BiLSTM against Transformer) should not be over-read.")
    qa("Why did Adam collapse at 0.01 in your extra test?",
       "Too large a step makes the weights jump, and the loss explodes. It looked good after one epoch only "
       "because early learning likes big steps. That is why we always check the full curve.")
    qa("What did you do yourself and what did you take from libraries?",
       "We wrote the preprocessing, the model classes, the training loop, the experiments, the cut-off improvement "
       "and the demo. We used PyTorch for the building blocks (nn.LSTM, the Transformer encoder layer, the optimizers) "
       "and scikit-learn for the confusion matrix and F1.")
    qa("Why is it good that the improvement needs no new data?",
       "It only changes how we show the existing data during training. No extra labelling, no extra cost, and the "
       "model and the demo stay the same size.")
    qa("How is this related to our course?",
       "It uses sequence models (LSTM, BiLSTM, Transformer), backpropagation, optimizers, regularisation (dropout, "
       "early model selection), evaluation and GPU training: all course topics.")

    # ================================================================== 16 presentation
    w.heading("16. Step by step: how to present")
    w.heading("Before the viva (10 minutes before)", level=2)
    w.bullets([
        "Plug in the laptop. Close other programs.",
        "Double-click **run_demo.bat**. The demo opens in your browser (tab 1). Draw a house to check it works.",
        "In the **same browser**, open a new tab and open the file **results/kaggle/executed_notebook.html** "
        "(press Ctrl+O, or drag the file into the browser). This is **tab 2: your main file**.",
        "Set the zoom of tab 2 to about 110% (Ctrl and +) so the text is easy to read. Scroll to the top.",
        "Optional: open app/server.py in a text editor (Notepad is fine). Only needed if she asks about the demo code.",
        "**That is all. Two tabs: the notebook page and the demo.** You do not need to open anything else.",
    ])
    w.heading("Why one file is enough", level=2)
    w.text("The notebook page is the whole project in one place: all the code (with the KEY POINT comments), "
           "including model.py and strokes.py, **and** all the results (tables and graphs) from the real Kaggle run. "
           "You can scroll from top to bottom, and use Ctrl+F to jump to any part. The page works without internet.")
    w.heading("The order and what to say (about 12 to 15 minutes)", level=2)
    w.table(["Step", "Where (tab 2: Ctrl+F)", "What to say", "Time"], [
        ["1. Overview", "Top of the page", "Use the box in Part 1. Name the problem, the data and the three models in one minute.", "1 min"],
        ["2. Dataset", "Experiment 1: Dataset and baseline", "Quick, Draw! by Google, 100 categories x 5,000, recognised only. Scroll to the sample drawings and the three small graphs (points per drawing, strokes, balanced).", "2 min"],
        ["3. Numbers", "Preprocessing example and data split", "Each point = 5 numbers. Split 70 / 15 / 15, same for all models.", "1 min"],
        ["4. Models", "The models", "Scroll through the three classes. LSTM reads in order, BiLSTM in both directions, Transformer sees all points at once (attention). Mention the parameter counts.", "2 min"],
        ["5. Training", "Training and evaluation functions", "Point at train_model: forward, loss, backward, optimizer step. Mention Adam, batch 512, 20 epochs.", "1 min"],
        ["6. Optimizers", "Experiment 2: SGD vs SGD with momentum vs Adam", "Show make_optimizer and the comparison table and graph. Adam is best and fastest.", "1.5 min"],
        ["7. CPU vs GPU", "Experiment 3: CPU vs GPU", "Show the table (107x and 37x) and the GPU-usage graph and nvidia-smi.", "1 min"],
        ["8. Models compared", "Results on the test set", "Show the comparison table. BiLSTM chosen by validation accuracy.", "1 min"],
        ["9. Errors", "Experiment 5: Generalisation and errors", "Learning curves, confusion matrix, the confused pairs (cup / coffee cup).", "1.5 min"],
        ["10. Improvement", "Improvement: learn from half-finished", "Explain the problem and the cut-off fix. Show the before/after table and the graph (32% to 62% at half).", "1.5 min"],
        ["11. Demo", "Switch to tab 1", "Draw slowly, point at both columns. Normal against improved. Then Play or Watch an example.", "2 min"],
        ["12. Finish", "-", "Limits (100 categories, no 'unknown'), next steps, thank you.", "0.5 min"],
    ], widths=[2.3, 4.2, 8.0, 2.0], size=8.5)
    w.text("**Opening line:** 'Our project is AI Pictionary. A neural network guesses what you draw, while you "
           "are still drawing.'")
    w.text("**Closing line:** 'The BiLSTM reached about 90% on 100 categories. Our improvement lifts half-finished "
           "drawings from 32% to 62%, and the whole project runs on a normal laptop.'")
    w.heading("If she asks to see the code", level=2)
    w.bullets([
        "Stay on tab 2 and press **Ctrl+F**, then type the words from Part 11 (for example KEY POINT (the training loop)).",
        "For the demo code, open app/server.py (ready in a text editor) and point at the Predictor class.",
        "If you are asked to change something, **point at the line and explain** (Part 13). Do not retrain.",
    ])
    w.heading("If she says: do not open it like this, open it in VS Code", level=2)
    w.bullets([
        "Before the viva: open VS Code, click **File > Open Folder** and choose the project folder (AI_Pictionary). "
        "Then the left side (Explorer) shows every file.",
        "**Main file: notebook/ai_pictionary.ipynb.** It is the whole project code in one file, in the same order as "
        "the experiments, and it already contains the model code (model.py) and the preprocessing code (strokes.py) as cells. "
        "Press **Ctrl+F** and type KEY POINT to jump to the important places (Part 11).",
        "The same code as a plain Python file is **notebook/ai_pictionary.py** (easier to read, cells are separated by # %%). "
        "Use it if the notebook view is slow. In that file the models are not copied: open **src/model.py** and **src/strokes.py** for them.",
        "For the demo code open **app/server.py**.",
        "Press **Ctrl+P**, type a file name (for example model.py) and press Enter: it opens the file at once, so you never "
        "have to search in the Explorer.",
        "The code files do not show the results (VS Code does not run them). For results, switch to the notebook page "
        "(results/kaggle/executed_notebook.html) or the report PDF (report/AI_Pictionary_Report.pdf).",
        "Do not press Run in VS Code: training needs a GPU and hours. Only read and explain the code.",
    ])
    w.heading("Splitting the talk (group of 3)", level=2)
    w.bullets([
        "**Member 1:** overview, dataset, preprocessing, demo.",
        "**Member 2:** the three models, model comparison.",
        "**Member 3:** optimizers, CPU vs GPU, errors, improvement.",
    ])
    w.text("Everybody should still know the whole project: any member can be asked anything.", italic=True)

    # ================================================================== 17 checklist
    w.heading("17. Last-minute checklist and problems")
    w.bullets([
        "Laptop charged and plugged in. Demo started once and working.",
        "Notebook page open in tab 2 and scrolled to the top.",
        "You can say in one sentence: problem, data, models, best result, improvement.",
        "You know the numbers in Part 2.",
        "If the demo does not start: close the black window, double-click run_demo.bat again, wait for 'AI Pictionary is running'.",
        "If the demo is slow to open the first time: wait, the libraries load once.",
        "If it guesses wrongly: show the top 5, click 'Watch an example', explain similar categories.",
        "If you forget something: say 'I will check that in the notebook', press Ctrl+F, and find it.",
        "If you do not know: say what you know, do not invent numbers.",
    ])

    # ================================================================== 18 glossary
    w.heading("18. Small dictionary")
    w.table(["Word", "Simple meaning"], [
        ["Sequence", "Things in an order (our drawing points)"],
        ["Stroke", "One line drawn without lifting the pen"],
        ["Feature", "One number that describes an input (x, y, dx, dy, pen_up)"],
        ["Padding", "Zeros added to make all drawings the same length"],
        ["Model", "The program with many adjustable numbers that learns the task"],
        ["Parameter / weight", "One adjustable number inside the model"],
        ["Training", "Changing the weights so the guesses get better"],
        ["Epoch", "One full pass over the training data"],
        ["Batch", "A group of drawings used for one weight update"],
        ["Loss", "A number telling how wrong the model is (smaller is better)"],
        ["Gradient", "The direction in which a weight should change to reduce the loss"],
        ["Backpropagation", "Calculating the gradients, from the end of the model to the start"],
        ["Optimizer", "The rule that changes the weights using the gradients"],
        ["Learning rate", "The size of each weight change"],
        ["Overfitting", "Good on training data, worse on new data (the model memorised)"],
        ["Underfitting", "Bad on both (the model is too simple or trained too little)"],
        ["Dropout", "Randomly switching off numbers during training to prevent overfitting"],
        ["Validation set", "Data used to choose settings and the best model"],
        ["Test set", "Data used once at the end for the honest result"],
        ["Baseline", "A simple model whose result we try to beat"],
        ["Softmax", "Turns scores into percentages that add up to 100%"],
        ["Top-3 accuracy", "The right answer is among the first 3 guesses"],
        ["Attention", "Every point looks at all other points and decides which matter"],
        ["Hidden state / cell state", "The memory of an LSTM"],
        ["GPU", "Graphics card; does many calculations in parallel, ideal for deep learning"],
        ["Kaggle", "A website that gives free GPUs and notebooks"],
        ["Flask", "A small Python tool to make a web server (used for the demo)"],
    ], widths=[4.5, 12.0], size=9.5)

    out_folder.mkdir(parents=True, exist_ok=True)
    docx = (out_folder / "Viva_Complete_Guide.docx").resolve()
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

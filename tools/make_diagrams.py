"""Draw the block diagrams used in the report (saved in results/diagrams)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "results" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, GREEN, ORANGE, GREY = "#dbe4ff", "#d3f9d8", "#ffe8cc", "#f1f3f5"


def box(axis, x, y, width, height, text, colour, size=9.5):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.12",
                                  linewidth=1.1, edgecolor="#343a40", facecolor=colour))
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=size)


def arrow(axis, start, end, **options):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, linewidth=1.1,
                                   color="#343a40", **options))


def canvas(width, height, size):
    figure, axis = plt.subplots(figsize=size)
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    return figure, axis


def save(figure, name):
    figure.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print("saved", name)


def row_of_boxes(name, items, width=2.2, gap=0.4, height=1.15, size=(10, 1.5)):
    total = len(items) * width + (len(items) - 1) * gap
    figure, axis = canvas(total, height, size)
    for number, (text, colour) in enumerate(items):
        x = number * (width + gap)
        box(axis, x + 0.03, 0.03, width - 0.06, height - 0.06, text, colour)
        if number:
            arrow(axis, (x - gap, height / 2), (x, height / 2))
    save(figure, name)


row_of_boxes("pipeline.png", [
    ("Mouse or\ngame strokes", GREY),
    ("Simplify\nscale to 255\nremove extra points", ORANGE),
    ("Sequence of\nup to 128 points\n(x, y, dx, dy, pen)", ORANGE),
    ("Neural network\nLSTM / BiLSTM /\nTransformer", BLUE),
    ("100 scores\n(softmax)\ntop 5 guesses", GREEN),
])

row_of_boxes("lstm.png", [
    ("Input\n128 x 5", GREY),
    ("LSTM\n1 layer\n128 units", BLUE),
    ("Memory after\nthe last point\n(128)", ORANGE),
    ("Linear layer\n128 to 100", GREEN),
])

row_of_boxes("bilstm.png", [
    ("Input\n128 x 5", GREY),
    ("BiLSTM layer 1\n192 forward +\n192 backward", BLUE),
    ("BiLSTM layer 2\n192 forward +\n192 backward", BLUE),
    ("Average over\nreal points\n(384) + dropout", ORANGE),
    ("Linear layer\n384 to 100", GREEN),
])

row_of_boxes("transformer.png", [
    ("Input\n128 x 5", GREY),
    ("Linear 5 to 192\n+ position\nembedding", ORANGE),
    ("4 encoder blocks:\n4-head attention\n+ feed-forward", BLUE),
    ("Average over\nreal points\n+ LayerNorm", ORANGE),
    ("Linear layer\n192 to 100", GREEN),
])

# inside one Transformer encoder block
figure, axis = canvas(10, 2.6, (10, 2.4))
steps = [("Input\n(points x 192)", GREY), ("LayerNorm", ORANGE), ("Multi-head\nself-attention", BLUE),
         ("add input\n(residual)", GREEN), ("LayerNorm", ORANGE), ("Feed-forward\n192-384-192", BLUE),
         ("add\n(residual)", GREEN)]
for number, (text, colour) in enumerate(steps):
    x = number * 1.45
    box(axis, x + 0.02, 0.5, 1.15, 1.0, text, colour, size=9)
    if number:
        arrow(axis, (x - 0.28, 1.0), (x + 0.01, 1.0))


def shortcut(from_x, to_x):
    """A residual connection: goes over the blocks and joins the 'add' box from above."""
    axis.plot([from_x, from_x, to_x], [1.52, 2.05, 2.05], color="#343a40", linewidth=1.1)
    arrow(axis, (to_x, 2.05), (to_x, 1.52))


shortcut(0.6, 3 * 1.45 + 0.6)
shortcut(3 * 1.45 + 1.0, 6 * 1.45 + 0.6)
axis.text(2.8, 2.17, "skip connection", ha="center", fontsize=8.5)
axis.text(7.5, 2.17, "skip connection", ha="center", fontsize=8.5)
save(figure, "encoder_block.png")

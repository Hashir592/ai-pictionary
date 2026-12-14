"""Put the current (commented) code into results/kaggle/executed_notebook.html.

The HTML is the saved copy of the notebook run on Kaggle, with all its outputs. When only comments are
added to the code, the results stay valid, so we replace the code of every cell and keep the outputs.

    python tools/refresh_executed_html.py        (needs: pip install nbformat pygments ipython_pygments_lexers)
"""

import base64
import re
from pathlib import Path

import nbformat
from ipython_pygments_lexers import IPython3Lexer
from pygments import highlight
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / "results" / "kaggle" / "executed_notebook.html"
BLOCK = re.compile(r'<div class=" highlight hl-ipython3"><pre>.*?</pre></div>', re.S)

notebook = nbformat.read(ROOT / "notebook" / "ai_pictionary.ipynb", 4)
code_cells = [cell.source for cell in notebook.cells if cell.cell_type == "code"]

page = HTML.read_text(encoding="utf-8")
blocks = list(BLOCK.finditer(page))
assert len(blocks) == len(code_cells), f"{len(blocks)} code blocks in the HTML but {len(code_cells)} code cells"

pieces, last = [], 0
for match, source in zip(blocks, code_cells):
    new = highlight(source, IPython3Lexer(), HtmlFormatter(cssclass=" highlight hl-ipython3", wrapcode=False)).strip()
    new = new.replace('<div class=" highlight hl-ipython3 ">', '<div class=" highlight hl-ipython3">', 1)
    pieces += [page[last:match.start()], new]
    last = match.end()
pieces.append(page[last:])
page = "".join(pieces)

# Make the page fully self-contained. The saved Kaggle page loads scripts and style sheets from kaggle.com
# (the page viewer, jQuery, MathJax). Those files change or disappear, and they stopped the page from
# scrolling when it was opened with an internet connection. The notebook only needs plain HTML.
page = re.sub(r"<script\b[^>]*>.*?</script>", "", page, flags=re.S)
page = re.sub(r"<link\b[^>]*>", "", page)
page = page.replace("</head>", "<style>html, body { height: auto !important; overflow: visible !important; }</style>\n</head>", 1)

# The plots were saved next to the Kaggle page as separate files (__results___files/...) that we do not have.
# The notebook saved every plot it showed as results/<name>.png, in the same order, so embed those instead.
PLOTS = ["data_samples", "data_distributions", "optimizers", "cpu_gpu", "gpu_usage",
         "learning_curves", "confusion_matrix", "predictions", "improvement", "step_by_step"]
tags = re.findall(r'<img src="__results___files/[^"]*"', page)
assert len(tags) == len(PLOTS), f"{len(tags)} pictures in the page but {len(PLOTS)} plots known"
for tag, name in zip(tags, PLOTS):
    data = base64.b64encode((ROOT / "results" / f"{name}.png").read_bytes()).decode()
    page = page.replace(tag, f'<img src="data:image/png;base64,{data}"', 1)

HTML.write_text(page, encoding="utf-8")
print(f"updated the code of {len(code_cells)} cells in {HTML}")

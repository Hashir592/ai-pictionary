"""Put the current (commented) code into results/kaggle/executed_notebook.html.

The HTML is the saved copy of the notebook run on Kaggle, with all its outputs. When only comments are
added to the code, the results stay valid, so we replace the code of every cell and keep the outputs.

    python tools/refresh_executed_html.py        (needs: pip install nbformat pygments ipython_pygments_lexers)
"""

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
HTML.write_text("".join(pieces), encoding="utf-8")
print(f"updated the code of {len(code_cells)} cells in {HTML}")

"""Build notebook/ai_pictionary.ipynb from notebook/ai_pictionary.py.

`# %%` starts a code cell, `# %% [markdown]` a text cell and
`# %% [include path]` a code cell with the content of that file, so the notebook
and the demo app always share the same code.

Usage:  python tools/build_notebook.py [--quick] [--out folder]
"""

import argparse
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent


def build(quick=False, lr_check=False):
    source = (ROOT / "notebook" / "ai_pictionary.py").read_text(encoding="utf-8")
    if lr_check:   # setup, data and training functions of the main notebook + the extra check
        source = source.split("# %% [markdown]\n# ## GPU usage monitor")[0]
        source += (ROOT / "notebook" / "lr_check.py").read_text(encoding="utf-8")
    cells = []
    for block in re.split(r"(?m)^(?=# %%)", source):
        if not block.startswith("# %%"):
            continue
        header, _, body = block.partition("\n")
        body = body.strip("\n")
        include = re.match(r"# %% \[include (.+)\]", header)
        if "[markdown]" in header:
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.split("\n"))
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif include:
            code = (ROOT / include.group(1)).read_text(encoding="utf-8").rstrip()
            cells.append(nbformat.v4.new_code_cell(code))
        else:
            if quick:
                body = body.replace("QUICK = False", "QUICK = True")
            cells.append(nbformat.v4.new_code_cell(body))
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number:03d}"
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    notebook.metadata["language_info"] = {"name": "python"}
    return notebook


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--lr-check", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "notebook"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("lr_check.ipynb" if args.lr_check else "ai_pictionary.ipynb")
    nbformat.write(build(args.quick, args.lr_check), path)
    print("wrote", path)

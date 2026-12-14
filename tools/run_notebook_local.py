"""Run a notebook on this computer, cell by cell, and save it with its outputs.

Usage:  python tools/run_notebook_local.py NOTEBOOK
Used with the --quick notebook to check the code before spending GPU hours.
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

path = Path(sys.argv[1]).resolve()
notebook = nbformat.read(path, as_version=4)
client = NotebookClient(notebook, timeout=1800, kernel_name="python3",
                        resources={"metadata": {"path": str(path.parent)}})
try:
    client.execute()
    print("ALL CELLS RAN")
    status = 0
except CellExecutionError as error:
    print(str(error)[-4000:])
    status = 1
nbformat.write(notebook, path.with_name(path.stem + "_executed.ipynb"))
sys.exit(status)

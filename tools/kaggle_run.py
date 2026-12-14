"""Send a notebook to Kaggle, wait for it to finish, and download the results.

Usage:
  python tools/kaggle_run.py push  NOTEBOOK SLUG     start a private GPU run
  python tools/kaggle_run.py wait  SLUG              wait until it finishes
  python tools/kaggle_run.py get   SLUG FOLDER       download output files and log

Needs `kaggle auth login` to have been done once.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

KAGGLE = str(Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle"))
USER = os.environ.get("KAGGLE_USER", "hashircxf")


def kaggle(*arguments):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    done = subprocess.run([KAGGLE, *arguments], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env)
    return done.returncode, (done.stdout + done.stderr).strip()


def push(notebook, slug, hours=None):
    with tempfile.TemporaryDirectory() as folder:
        shutil.copy(notebook, Path(folder) / "notebook.ipynb")
        metadata = {
            "id": f"{USER}/{slug}",
            "title": slug.replace("-", " "),
            "code_file": "notebook.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_internet": "true",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        # No fixed accelerator type: asking for one by name left a test run stuck in the queue.
        (Path(folder) / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
        # A time limit is optional: long limits seemed to keep runs waiting in the queue.
        limit = ["-t", str(int(float(hours) * 3600))] if hours else []
        code, text = kaggle("kernels", "push", "-p", folder, *limit)
        print(text)
        return code


def wait(slug, every=60):
    start, failures = time.time(), 0
    while True:
        code, text = kaggle("kernels", "status", f"{USER}/{slug}")
        lower = text.lower()
        minutes = (time.time() - start) / 60
        if code != 0:
            failures += 1
            # The CLI renews its sign-in only 30 minutes after it expires, so be patient.
            if failures >= 45:
                print("cannot read status:", text)
                return 2
        else:
            failures = 0
            if "complete" in lower:
                print(f"COMPLETE after {minutes:.1f} min of waiting: {text}")
                return 0
            if "error" in lower or "cancel" in lower:
                print(f"FAILED after {minutes:.1f} min of waiting: {text}")
                return 1
        time.sleep(every)


def get(slug, folder):
    Path(folder).mkdir(parents=True, exist_ok=True)
    code, text = kaggle("kernels", "output", f"{USER}/{slug}", "-p", folder, "-o")
    print(text)
    return code


if __name__ == "__main__":
    action, *rest = sys.argv[1:]
    sys.exit({"push": push, "wait": wait, "get": get}[action](*rest))

"""One-click launcher for AI Pictionary (Windows, macOS, Linux).

    python run.py              set everything up (first time only) and start the demo
    python run.py --no-open    same, but do not open a browser tab (for servers and agents)
    python run.py --test       set everything up and run the automatic tests
"""

import argparse
import os
import platform
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def libraries_installed():
    """True when the three libraries the demo needs can be imported."""
    check = subprocess.run([str(PYTHON), "-c", "import torch, numpy, flask"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return check.returncode == 0


def set_up():
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed. Install it from python.org and try again.")
    if not PYTHON.exists():
        print("First time setup: creating the .venv folder...")
        venv.EnvBuilder(with_pip=True).create(VENV)
    if not libraries_installed():
        print("Installing PyTorch, NumPy and Flask. This takes a few minutes the first time...")
        command = [str(PYTHON), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")]
        if platform.system() == "Linux":
            # The demo only needs the CPU build; the default Linux wheel is several GB larger.
            command += ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]
        if subprocess.call(command) != 0:
            sys.exit("Installing the libraries failed. Check the internet connection, "
                     "delete the .venv folder and run this again.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--test", action="store_true", help="run the automatic tests instead of the demo")
    args = parser.parse_args()

    set_up()
    if args.test:
        sys.exit(subprocess.call([str(PYTHON), "-m", "unittest", "discover", "tests", "-v"], cwd=ROOT))

    command = [str(PYTHON), str(ROOT / "app" / "server.py"), "--port", str(args.port)]
    if not args.no_open:
        command.append("--open")
    try:
        sys.exit(subprocess.call(command, cwd=ROOT))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

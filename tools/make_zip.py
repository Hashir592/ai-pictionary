"""Pack the runnable project into submission/AI_Pictionary_code.zip (for the lab GCR)."""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "submission" / "AI_Pictionary_code.zip"
SKIP_FOLDERS = {".git", ".venv", "__pycache__", "submission", "report", "outputs", ".claude"}
# only used to write the report on our own computer
SKIP_FILES = {"build_report.py", "report_discussion.py", "build_viva.py", "docx_helpers.py", "export_pdf.ps1",
              "kaggle_run.py", "make_zip.py", "all_categories.txt", "plot_lr_check.py"}

OUT.parent.mkdir(exist_ok=True)
count = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if not path.is_file() or SKIP_FOLDERS & set(relative.parts) or path.name in SKIP_FILES:
            continue
        archive.write(path, Path("AI_Pictionary") / relative)
        count += 1
print(f"{OUT}: {count} files, {OUT.stat().st_size / 1e6:.1f} MB")

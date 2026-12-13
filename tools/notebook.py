"""Build a notebook that runs project commands on a Colab or Kaggle GPU.

    python tools/notebook.py --platform kaggle --name lab3-part1-baseline "python -m pytest -q" "python -m part1.sanity_check" "python -m part1.baseline_parent"
    python tools/notebook.py --platform colab  --name lab3-part1-baseline "python -m pytest -q" "python -m part1.sanity_check" "python -m part1.baseline_parent"

Writes build/notebooks/<name>-<platform>.ipynb. The notebook unpacks the same
code bundle as tools/kaggle_run.py, installs the same packages, runs the
commands one after another (stopping at the first failure) and packs
results/ into results.zip.

Colab:  File > Upload notebook; Runtime > Change runtime type > T4 GPU; Run all.
        results.zip is downloaded at the end.
Kaggle: File > Import Notebook; Settings: Accelerator GPU T4, Internet on; Run All.
        results.zip appears in the Output panel (/kaggle/working).
"""

import argparse
import json
from pathlib import Path

from kaggle_run import HUMAN_EVAL_DIR, SETUP_COMMAND, make_bundle

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build" / "notebooks"

WORK_DIRS = {"colab": "/content", "kaggle": "/kaggle/working"}

INSTRUCTIONS = {
    "colab": (
        "Runtime > Change runtime type > **T4 GPU**, then Runtime > Run all.\n"
        "At the end `results.zip` is downloaded: unpack it into `results/` of the repository."
    ),
    "kaggle": (
        "Settings: Accelerator **GPU T4**, Internet **on**; then Run All.\n"
        "At the end `results.zip` is in the Output panel (`/kaggle/working`): "
        "download it and unpack it into `results/` of the repository."
    ),
}


def markdown_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code_cell(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def build_notebook(name, commands, platform):
    work_dir = WORK_DIRS[platform]
    repo = f"{work_dir}/repo"

    unpack = (
        "import base64, io, zipfile\n"
        f'BUNDLE = "{make_bundle()}"\n'
        f'zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall("{repo}")\n'
        f'print("code unpacked to {repo}")'
    )
    setup = "\n".join([
        "%%bash",
        "set -e",
        f"cd {repo}",
        SETUP_COMMAND.replace(" && ", "\n"),
        'echo "setup done"',
    ])
    # results.zip is written when the cell ends, also when a command failed (trap ... EXIT)
    pack = f'pack() {{ (cd results && python -m zipfile -c {work_dir}/results.zip .) && echo "wrote {work_dir}/results.zip"; }}'
    run_all = "\n".join([
        "%%bash",
        "set -e",
        f"cd {repo}",
        f"export PYTHONPATH={repo}:{repo}/{HUMAN_EVAL_DIR} PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false USE_TF=0",
        "mkdir -p results",
        pack,
        "trap pack EXIT",
        *[f'echo ">>> {command}" && {command}' for command in commands],
    ])

    cells = [
        markdown_cell(f"# {name}\n\n{INSTRUCTIONS[platform]}"),
        code_cell("!nvidia-smi"),
        code_cell(unpack),
        code_cell(setup),
        code_cell(run_all),
    ]
    if platform == "colab":
        cells.append(code_cell('from google.colab import files\nfiles.download("/content/results.zip")'))
    metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
    if platform == "colab":
        metadata["accelerator"] = "GPU"
        metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    return {"nbformat": 4, "nbformat_minor": 4, "metadata": metadata, "cells": cells}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("commands", nargs="+")
    parser.add_argument("--name", required=True)
    parser.add_argument("--platform", choices=["colab", "kaggle"], required=True)
    args = parser.parse_args()

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    path = BUILD_DIR / f"{args.name}-{args.platform}.ipynb"
    path.write_text(json.dumps(build_notebook(args.name, args.commands, args.platform), indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

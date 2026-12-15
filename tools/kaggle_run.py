"""Run project commands on a Kaggle GPU (T4) through the Kaggle CLI.

    python tools/kaggle_run.py push   --slug lab3-baseline "python -m part1.sanity_check" "python -m part1.baseline_parent"
    python tools/kaggle_run.py status --slug lab3-baseline
    python tools/kaggle_run.py wait   --slug lab3-baseline    # blocks until the kernel finishes
    python tools/kaggle_run.py pull   --slug lab3-baseline    # results/ and the kernel log -> this repository

Part 2 reads the trained weights from a private Kaggle dataset, mounted under /kaggle/input:
    python tools/kaggle_run.py push --slug lab3-part2-eval --dataset <user>/<dataset> \
        "python -m part2.evaluation.collect --weights-root /kaggle/input" ...

The kernel is one Python script. The project code (part1/, tests/, data/,
config.yaml, pyproject.toml, predictions.md and the *summary.json files of
results/) is packed into it as a base64 zip and unpacked
into /kaggle/working/repo. There the setup command and then the given
commands run one after another; the run stops at the first failing command.
Everything the commands write to results/ is the kernel output.
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build" / "kaggle"
BUNDLE_DIRS = ["part1", "part2", "tests", "data"]
BUNDLE_FILES = ["pyproject.toml", "config.yaml", "predictions.md"]

# Kaggle and Colab ship a newer transformers; Fast-dLLM v2 needs 4.53.1.
# The HumanEval harness executes model code, so it is set up only on the GPU machine.
# It is cloned, not pip-installed: its setup.py imports pkg_resources, which new
# setuptools no longer has, so `pip install` fails. The scripts find it through
# PYTHONPATH (HUMAN_EVAL_DIR, relative to the repository).
HUMAN_EVAL_COMMIT = "b9453e8f1865df0a0057a1383767caa400acfbcf"
HUMAN_EVAL_DIR = "external/human-eval"
SETUP_COMMAND = (
    "pip install -q transformers==4.53.1 peft==0.22.0 einops pytest"
    f" && rm -rf {HUMAN_EVAL_DIR}"
    f" && git clone -q https://github.com/openai/human-eval.git {HUMAN_EVAL_DIR}"
    f" && git -C {HUMAN_EVAL_DIR} checkout -q {HUMAN_EVAL_COMMIT}"
)

RUNNER_TEMPLATE = '''\
import base64, io, os, subprocess, sys, time, zipfile

BUNDLE = "{bundle}"
COMMANDS = {commands}
REPO = "/kaggle/working/repo"

zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall(REPO)
python_path = REPO + ":" + os.path.join(REPO, "{human_eval_dir}")
# USE_TF=0: transformers must not import the TensorFlow of the image
env = dict(os.environ, PYTHONPATH=python_path, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", USE_TF="0")
subprocess.run("nvidia-smi", shell=True)

for command in COMMANDS:
    start = time.time()
    print(f"[kaggle] >>> {{command}}", flush=True)
    done = subprocess.run(["bash", "-c", command], cwd=REPO, env=env)
    minutes = (time.time() - start) / 60
    print(f"[kaggle] <<< exit code {{done.returncode}} after {{minutes:.1f}} min", flush=True)
    if done.returncode != 0:
        sys.exit(done.returncode)
'''


def kaggle_command():
    """The kaggle CLI from PATH, or next to the current Python."""
    found = shutil.which("kaggle")
    if found:
        return found
    return str(Path(sys.executable).parent / "kaggle")


def kaggle_user():
    """The username from the Kaggle credentials file (only this field is read)."""
    folder = Path.home() / ".kaggle"
    for name in ["kaggle.json", "credentials.json"]:
        path = folder / name
        if path.exists():
            return json.loads(path.read_text())["username"]
    raise SystemExit("no ~/.kaggle/kaggle.json or ~/.kaggle/credentials.json")


def make_bundle(dirs=None):
    """Zip the project code and data, return it as a base64 string."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for folder in dirs or BUNDLE_DIRS:
            for path in sorted((ROOT / folder).rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".ipynb":
                    archive.write(path, path.relative_to(ROOT))
        for name in BUNDLE_FILES:
            archive.write(ROOT / name, name)
        # summaries of finished runs: the sweep skips them, the speed run reads them
        for path in sorted((ROOT / "results").rglob("*summary.json")):
            archive.write(path, path.relative_to(ROOT))
    return base64.b64encode(buffer.getvalue()).decode()


def push(slug, commands, accelerator, datasets=(), bundle_dirs=None):
    kernel_dir = BUILD_DIR / slug
    if kernel_dir.exists():
        shutil.rmtree(kernel_dir)
    kernel_dir.mkdir(parents=True)

    all_commands = [SETUP_COMMAND] + commands
    runner = RUNNER_TEMPLATE.format(
        bundle=make_bundle(bundle_dirs), commands=json.dumps(all_commands), human_eval_dir=HUMAN_EVAL_DIR
    )
    (kernel_dir / "run.py").write_text(runner)

    metadata = {
        "id": f"{kaggle_user()}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,  # pip install and model downloads from Hugging Face
        "dataset_sources": list(datasets),
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [],
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1))

    subprocess.run(
        [kaggle_command(), "kernels", "push", "-p", str(kernel_dir), "--accelerator", accelerator],
        check=True,
    )


def get_status(slug):
    result = subprocess.run(
        [kaggle_command(), "kernels", "status", f"{kaggle_user()}/{slug}"],
        capture_output=True,
        text=True,
    )
    return (result.stdout + result.stderr).strip()


def wait(slug, every_seconds):
    start = time.time()
    while True:
        status = get_status(slug).lower()
        is_running = "running" in status or "queued" in status
        is_done = "complete" in status or "error" in status or "cancel" in status
        if is_done and not is_running:
            print(f"[{(time.time() - start) / 60:.1f} min] {status}")
            return
        time.sleep(every_seconds)


def pull(slug):
    """Download the kernel output; copy repo/results/ into results/ and the log into results/logs/."""
    output_dir = BUILD_DIR / slug / "output"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    # Only results/ and the log: the whole output also holds the human-eval clone
    # with its .git and __pycache__ files, hundreds of files that Kaggle serves slowly.
    # Kaggle drops the connection now and then; files already here are skipped on retry.
    command = [
        kaggle_command(), "kernels", "output", f"{kaggle_user()}/{slug}", "-p", str(output_dir),
        "--file-pattern", r".*(results/.*|\.log)$",
    ]
    for attempt in range(5):
        done = subprocess.run(command)
        if done.returncode == 0 and list(output_dir.glob("*.log")):
            break
        print(f"download attempt {attempt + 1} incomplete, retrying")

    results_dir = output_dir / "repo" / "results"
    if results_dir.exists():
        shutil.copytree(results_dir, ROOT / "results", dirs_exist_ok=True)
        print(f"copied {results_dir} -> {ROOT / 'results'}")

    for log in output_dir.glob("*.log"):
        destination = ROOT / "results" / "logs" / f"{slug}.log"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(log, destination)
        print(f"copied {log.name} -> {destination}")


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="action", required=True)

    push_parser = subparsers.add_parser("push")
    push_parser.add_argument("commands", nargs="+")
    push_parser.add_argument("--slug", required=True)
    push_parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    push_parser.add_argument("--dataset", action="append", default=[], help="<user>/<dataset> to mount, repeatable")
    push_parser.add_argument("--bundle-dirs", nargs="+", default=None,
                             help="folders to pack (default: all); Kaggle refuses a kernel of a few MB, so Part 2 "
                                  "leaves data/ out and reads data/part2 from its dataset")

    for action in ["status", "wait", "pull"]:
        action_parser = subparsers.add_parser(action)
        action_parser.add_argument("--slug", required=True)
        if action == "wait":
            action_parser.add_argument("--every", type=int, default=60)

    args = parser.parse_args()
    if args.action == "push":
        push(args.slug, args.commands, args.accelerator, args.dataset, args.bundle_dirs)
    elif args.action == "status":
        print(get_status(args.slug))
    elif args.action == "wait":
        wait(args.slug, args.every)
    elif args.action == "pull":
        pull(args.slug)


if __name__ == "__main__":
    main()

"""Paths and checkpoint helpers that work on Kaggle, Colab and a local machine."""

import argparse
import os
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def platform() -> str:
    if pathlib.Path("/kaggle/working").is_dir():
        return "kaggle"
    if pathlib.Path("/content").is_dir():
        return "colab"
    return "local"


def work_dir() -> pathlib.Path:
    """Folder that survives the session. `ANU_WORK` overrides it."""
    if override := os.environ.get("ANU_WORK"):
        path = pathlib.Path(override)
    elif platform() == "kaggle":
        path = pathlib.Path("/kaggle/working")
    elif platform() == "colab":
        drive = pathlib.Path("/content/drive/MyDrive")
        if not drive.is_dir():
            raise RuntimeError("Mount Google Drive first, or checkpoints are lost on disconnect")
        path = drive / "tvw"
    else:
        path = REPO_ROOT / "artefacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def add_run_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """The options every training script takes."""
    parser.add_argument("--limit", type=int, help="use only this many images")
    parser.add_argument("--resume", type=pathlib.Path, help="path to a last checkpoint")
    return parser


def atomic_save(path: pathlib.Path, write) -> None:
    """Call `write(temp_path)`, then rename, so a killed session leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    write(temp)
    temp.replace(path)


def record_commit(folder: pathlib.Path) -> str:
    """Write the code version of this run next to its outputs."""
    sha = os.environ.get("ANU_COMMIT") or subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    (folder / "RUN_COMMIT").write_text(sha + "\n")
    return sha

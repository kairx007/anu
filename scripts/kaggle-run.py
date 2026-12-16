#!/usr/bin/env python3
"""Run a script from ml/scripts on Kaggle and download what it produces.

The committed contents of ml/ are packed into the uploaded file, so Kaggle needs no GitHub token.
One-time login: uvx --with six kaggle==2.2.5 auth login

    scripts/kaggle-run.py 00_dummy_job.py
    scripts/kaggle-run.py 04_train_student.py --gpu --input tvw-data-prepare -- --limit 5000
"""

import argparse
import base64
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
KAGGLE = ["uvx", "--with", "six", "kaggle==2.2.5"]
FASTESTDET = "https://github.com/dog-qiuqiu/FastestDet"


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def build_kernel(script: str, script_args: list[str]) -> str:
    """Return the Python file that Kaggle runs: unpack ml/, install, run the script."""
    commit = git("rev-parse", "HEAD").decode().strip()
    submodule = git("ls-tree", "HEAD", "ml/third_party/FastestDet").split()[2].decode()
    bundle = base64.b64encode(git("archive", "--format=tar.gz", "HEAD", "ml")).decode()
    return f'''import base64, io, os, subprocess, sys, tarfile

SRC = "/tmp/anu"  # outside the saved output
os.makedirs(SRC, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{bundle}"))).extractall(SRC)
det = SRC + "/ml/third_party/FastestDet"
subprocess.run(["git", "clone", "-q", "{FASTESTDET}", det], check=True)
subprocess.run(["git", "-C", det, "checkout", "-q", "{submodule}"], check=True)
if {script!r} != "00_dummy_job.py":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    SRC + "/ml/requirements/train.txt"], check=True)
subprocess.run([sys.executable, SRC + "/ml/scripts/{script}", *{script_args!r}],
               env={{**os.environ, "ANU_COMMIT": "{commit}"}}, check=True)
'''


def kaggle(*args: str) -> str:
    done = subprocess.run([*KAGGLE, *args], check=False, capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{done.stdout}{done.stderr}")
    return done.stdout


def username() -> str:
    found = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not found or found[1] == "None":
        sys.exit("Not logged in. Run: " + " ".join(KAGGLE) + " auth login")
    return found[1]


def main() -> None:
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("script", help="file name in ml/scripts")
    parser.add_argument("--gpu", action="store_true", help="use GPU T4 x2")
    parser.add_argument("--input", action="append", default=[],
                        help="notebook whose output to attach (repeatable)")
    parser.add_argument("--files", help="download only output files matching this regex")
    args = parser.parse_args(argv[:cut])

    if not (ROOT / "ml/scripts" / args.script).is_file():
        sys.exit(f"ml/scripts/{args.script} does not exist")
    if git("status", "--porcelain", "ml"):
        sys.exit("Commit your changes under ml/ first: only committed code is uploaded.")

    owner = username()
    slug = "tvw-" + re.sub(r"^\d+\w?_|\.py$", "", args.script).replace("_", "-")
    with tempfile.TemporaryDirectory() as folder:
        pathlib.Path(folder, "run.py").write_text(build_kernel(args.script, argv[cut + 1:]))
        pathlib.Path(folder, "kernel-metadata.json").write_text(json.dumps({
            "id": f"{owner}/{slug}", "title": slug, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": args.gpu, "enable_internet": True,
            "kernel_sources": [f"{owner}/{name}" for name in args.input],
        }))
        push = ["kernels", "push", "-p", folder]
        if args.gpu:
            push += ["--accelerator", "NvidiaTeslaT4"]
        print(kaggle(*push), end="")

    # The run continues on Kaggle even if this script is stopped.
    while True:
        time.sleep(30)
        status = kaggle("kernels", "status", f"{owner}/{slug}").strip()
        print(status, flush=True)
        if re.search(r"complete|error|cancel", status, re.IGNORECASE):
            break
    out = ROOT / "artefacts" / slug
    only = ["--file-pattern", args.files] if args.files else []
    kaggle("kernels", "output", f"{owner}/{slug}", "-p", str(out), "-o", *only)
    print(f"outputs in {out}")
    if not re.search("complete", status, re.IGNORECASE):
        sys.exit(1)


if __name__ == "__main__":
    main()

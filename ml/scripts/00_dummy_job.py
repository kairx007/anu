"""A fake training run: checks that a commit run survives and that resume works.

One "epoch" is a one-minute sleep. Use --limit to run fewer epochs.
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from tinyvision import cloud


def main(argv=None) -> None:
    parser = cloud.add_run_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=60, help="length of one epoch")
    args = parser.parse_args(argv)

    out = cloud.work_dir()
    cloud.record_commit(out)
    done = json.loads(args.resume.read_text())["epoch"] if args.resume else 0
    for epoch in range(done + 1, min(args.epochs, args.limit or args.epochs) + 1):
        time.sleep(args.seconds)
        cloud.atomic_save(out / "last.json", lambda p, n=epoch: p.write_text(json.dumps({"epoch": n})))
        print(f"epoch {epoch} saved on {cloud.platform()}", flush=True)


if __name__ == "__main__":
    main()

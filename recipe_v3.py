"""Полный цикл обучения с локальным кэшем промежуточных результатов."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TREES = ("context_gpu41", "context_lgb19", "context_list31", "context_cat43")
PAIR = ("pair_list31", "pair_lgb19")
FULL = ("full_list31", "full_gpu41", "full_lgb19")
WEIGHTS = {TREES: 1, PAIR: 1, FULL: 1, ("net_sem",): 3}


def run(script, *args):
    print(script, *args, flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / script), *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate", action="store_true", help="Переобучение на двух временных разбиениях"
    )
    args = parser.parse_args()
    split = ["--split", "3", "2"] if args.validate else ["--split", "5"]
    run("prepare_v3.py")
    run("context_v3.py")
    run("download_models.py")
    run("semantic_v3.py")
    run("train_v3.py", *split, "--models", "gpu", "lgb", "list", "cat")
    extra = ["--extra", "prior", "context", "e5", "mm"]
    run("train_v3.py", *split, *extra, "--tag", "pair", "--models", "list", "lgb")
    run("train_v3.py", *split, *extra, "ru", "--tag", "full", "--models", "list", "gpu", "lgb")
    run("neural_v3.py", *split, "--tag", "net_sem", "--seeds", "3")
    run("submission_v3.py", *(["--validate"] if args.validate else []))


if __name__ == "__main__":
    main()

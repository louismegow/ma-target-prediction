"""Run the pipeline stages in order, each notebook in a fresh kernel (nbconvert --execute --inplace).

    python run_all.py                 # stages 03-07 (from the committed data/processed files)
    python run_all.py --from 02       # also rebuild the SEC tables (needs the raw SEC bulk files)
    python run_all.py --only 05b 07   # selected stages

Stages that need inputs which are not in the repo are skipped with a message: 02 needs the SEC bulk files in
data/raw/, 04 and 06 need the licensed Datastream export (data/raw/licensed/, see data/raw/README.md).

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
RAW = ROOT / "data" / "raw"

STAGES = {
    "02": ("02_extract_sec.ipynb", RAW / "submissions"),
    "03": ("03_build_us_panel.ipynb", None),
    "04": ("04_build_ch_panel.ipynb", RAW / "licensed" / "ch_datastream_2026-12-09.xlsx"),
    "05": ("05_model_us.ipynb", None),
    "05b": ("05b_evaluate_us.ipynb", None),
    "06": ("06_transfer_ch.ipynb", RAW / "licensed" / "ch_datastream_2026-12-09.xlsx"),
    "07": ("07_figures_tables.ipynb", None),
}


def run(stage):
    nb, needs = STAGES[stage]
    if needs is not None and not needs.exists():
        print(f"[{stage}] skipped: {needs.relative_to(ROOT)} not found (see data/raw/README.md)")
        return None
    t = time.time()
    print(f"[{stage}] {nb} ...", flush=True)
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3", nb],
                   cwd=CODE, check=True)
    print(f"[{stage}] done in {time.time() - t:.0f} s", flush=True)
    return time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="03", choices=list(STAGES))
    ap.add_argument("--only", nargs="+", choices=list(STAGES))
    args = ap.parse_args()
    keys = list(STAGES)
    todo = args.only or keys[keys.index(args.start):]
    # The notebooks are rewritten in place as they run, so later stages would see a "dirty" tree. Record the
    # state of the code once, before anything runs, and hand it to every stage (read by matk.utils.git_sha).
    sys.path.insert(0, str(CODE))
    from matk import utils
    os.environ["MATK_RUN_GIT_SHA"] = utils.git_sha() or ""
    print(f"code at {os.environ['MATK_RUN_GIT_SHA']}")
    t0 = time.time()
    for s in todo:
        run(s)
    print(f"all done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

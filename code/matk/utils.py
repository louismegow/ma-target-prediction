"""Logging, run metadata and timing.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import json
import logging
import math
import platform
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata

from . import config

PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "joblib", "matplotlib")


def get_logger(stage, log_file=None):
    """Console logger; with log_file, also appends to that file (for long background runs)."""
    log = logging.getLogger(stage)
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s", "%H:%M:%S")
    if not log.handlers:  # re-running a notebook cell would otherwise duplicate output
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(fmt)
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    if log_file and not any(isinstance(h, logging.FileHandler) for h in log.handlers):
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def git_sha():
    """HEAD commit; '+dirty' when tracked files differ from it (the code that ran is not exactly that commit).

    Under run_all.py the value is taken once, before the first stage, because executing the notebooks in place
    changes them during the run."""
    if os.environ.get("MATK_RUN_GIT_SHA"):
        return os.environ["MATK_RUN_GIT_SHA"]
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "code", "tests", "requirements.txt"],
                               cwd=config.ROOT).returncode != 0
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def write_run_meta(stage, rows=None, seconds=None, **extra):
    """Save run details to results/run_meta/<stage>.json (used for the runtime table)."""
    meta = {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "rows": rows or {},
        "seconds": None if seconds is None else round(seconds, 1),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {p: _version(p) for p in PACKAGES},
        **extra,
    }
    config.RUN_META.mkdir(parents=True, exist_ok=True)
    (config.RUN_META / f"{stage}.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    return meta


@contextmanager
def timer(log=None, label="block"):
    out = {}
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - t0
        if log:
            log.info("%s: %.1f s", label, out["seconds"])


def wilson(k, n, z=1.96):
    """Wilson score 95% interval for k successes out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)

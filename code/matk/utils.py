"""Logging, run metadata and timing.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import json
import logging
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata

from . import config

PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "matplotlib", "statsmodels")


def get_logger(stage):
    log = logging.getLogger(stage)
    if not log.handlers:  # re-running a notebook cell would otherwise duplicate output
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s", "%H:%M:%S"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log


def git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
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

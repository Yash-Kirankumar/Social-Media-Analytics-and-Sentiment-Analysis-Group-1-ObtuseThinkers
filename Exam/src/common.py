"""
common.py - shared helpers for every step of the pipeline.

Why this file exists
--------------------
Chapter 1 and 2 of the course insist that an analysis is only worth something if
somebody else can re-run it and get the same numbers. Three things make that
possible and all three live here:

  1. ONE config file   -> no magic numbers hidden inside scripts
  2. ONE random seed   -> identical splits, identical simulations, identical figures
  3. ONE pseudonymiser -> account names never reach disk, and the mapping is stable
     across all ten scripts (u0042 is the same person in Chapter 2 and Chapter 5)
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import secrets
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
GEPHI = OUT / "gephi"

for _p in (RAW, INTERIM, PROCESSED, FIG, TAB, GEPHI):
    _p.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def load_config(path: Path | str | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


CFG = load_config()


def set_seed(seed: int | None = None) -> int:
    """Fix every random source we use. Called at the top of every script."""
    seed = CFG["project"]["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is only installed for the transformer steps
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass
    return seed


# --------------------------------------------------------------------------- #
# Pseudonymisation  (GDPR Art. 5(1)(c) data minimisation + Chapter 1 ethics)
# --------------------------------------------------------------------------- #
# We never store a handle such as "@someone@mastodon.social". Instead we keep a
# salted hash of it. The salt is generated once, stored OUTSIDE the repository
# (data/.pseudonym_salt, git-ignored) and is required to link a pseudonym back to
# a real account. Without the salt file the published dataset cannot be reversed,
# even by someone who guesses handles, because they cannot recompute the hash.
# --------------------------------------------------------------------------- #
def _salt_path() -> Path:
    return ROOT / CFG["ethics"]["salt_file"]


def get_salt() -> str:
    p = _salt_path()
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(secrets.token_hex(32), encoding="utf-8")
        p.chmod(0o600)
    return p.read_text(encoding="utf-8").strip()


class Pseudonymiser:
    """Stable, salted, order-independent pseudonyms: handle -> 'u0001'."""

    def __init__(self, prefix: str | None = None):
        self.prefix = prefix or CFG["ethics"]["pseudonym_prefix"]
        self.salt = get_salt()
        self._cache: dict[str, str] = {}

    def _digest(self, handle: str) -> str:
        h = hashlib.sha256((self.salt + "|" + handle.lower()).encode("utf-8"))
        return h.hexdigest()

    def __call__(self, handle: str | None) -> str | None:
        if handle is None or handle == "":
            return None
        if handle not in self._cache:
            # 8 hex chars = 4.3 billion buckets; collisions are negligible here
            self._cache[handle] = f"{self.prefix}{self._digest(handle)[:8]}"
        return self._cache[handle]


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"  {msg}", flush=True)


def banner(title: str) -> None:
    print("\n" + "=" * 78, flush=True)
    print(f"  {title}", flush=True)
    print("=" * 78, flush=True)


def save_table(df, name: str, float_fmt: str = "%.3f") -> Path:
    """Every number in the report comes from a CSV written by this function."""
    path = TAB / f"{name}.csv"
    df.to_csv(path, index=False, float_format=float_fmt)
    log(f"table -> {path.relative_to(ROOT)}")
    return path


def save_json(obj, name: str) -> Path:
    path = TAB / f"{name}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    log(f"json  -> {path.relative_to(ROOT)}")
    return path


def save_fig(fig, name: str, svg: bool = False) -> Path:
    path = FIG / f"{name}.png"
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    if svg:
        fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", facecolor="white")
    log(f"figure-> {path.relative_to(ROOT)}")
    return path


def require(path: Path, produced_by: str) -> Path:
    if not Path(path).exists():
        sys.exit(
            f"\nMissing input: {path}\n"
            f"Run `python {produced_by}` first (or `python run_all.py`).\n"
        )
    return Path(path)


# A single, consistent colour scheme for every figure in the deck.
PALETTE = {
    "negative": "#c0392b",
    "neutral": "#7f8c8d",
    "positive": "#27ae60",
    "against": "#c0392b",
    "none": "#7f8c8d",
    "favour": "#27ae60",
    "accent": "#2c3e50",
    "accent2": "#e67e22",
    "grid": "#dfe4e8",
}

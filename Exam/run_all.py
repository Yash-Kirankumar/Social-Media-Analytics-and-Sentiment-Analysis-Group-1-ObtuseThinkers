#!/usr/bin/env python
"""
run_all.py - reproduce the entire study, top to bottom.

    python run_all.py                 # everything except re-collecting data
    python run_all.py --collect       # include the Mastodon collection
    python run_all.py --from 7        # resume from step 7
    python run_all.py --only 9 10     # run selected steps

Steps 2-11 are deterministic: the same inputs and the same seed give the same
numbers and the same figures. Step 1 is not, and cannot be - it reads a live
public timeline, so re-running it a day later collects a different window. That
is the one irreproducible part of this project and it is stated in the report.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = str(ROOT / ".venv" / "bin" / "python")
if not Path(PY).exists():
    PY = sys.executable

STEPS = [
    (1,  "s01_collect.py",          "Collect public Mastodon posts      (Ch 1)"),
    (2,  "s02_build_dataset.py",    "Build posts / events / edges       (Ch 1)"),
    (3,  "s03_profile.py",          "Data profile and quality KPIs      (Ch 1)"),
    (4,  "s04_preprocess.py",       "Preprocessing, three text views    (Ch 2)"),
    (5,  "s05_sentiment_models.py", "VADER + transformers inference     (Ch 2-3)"),
    (6,  "s06_gold_set.py",         "Gold annotation sheet + guide      (Ch 3)"),
    (7,  "s07_evaluate.py",         "Evaluate every model on gold       (Ch 2-3)"),
    (8,  "s08_stance_llm.py",       "Zero-shot stance + kappa check     (Ch 3)"),
    (9,  "s09_network.py",          "Centralities, communities, homophily (Ch 4)"),
    (10, "s10_diffusion.py",        "Cascades + IC/LT simulation        (Ch 5)"),
    (11, "s11_gephi_export.py",     "GEXF + SVG network figure          (Ch 6)"),
    (12, "s12_report.py",           "Build the report (PDF + Markdown)"),
    (13, "s13_slides.py",           "Slide content + speaker notes"),
    (14, "s14_deck.py",             "Deck on the SRH template    (Part A)"),
    (15, "make_notebook.py",        "Build the walkthrough notebook"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true", help="also run step 1")
    ap.add_argument("--from", dest="start", type=int, default=None)
    ap.add_argument("--only", nargs="*", type=int, default=None)
    args = ap.parse_args()

    todo = [s for s in STEPS if s[0] != 1 or args.collect]
    if args.start:
        todo = [s for s in todo if s[0] >= args.start]
    if args.only:
        todo = [s for s in STEPS if s[0] in args.only]

    print("\n" + "=" * 78)
    print("  SOCIAL MEDIA ANALYTICS - full pipeline")
    print("=" * 78)
    for n, f, d in todo:
        print(f"   {n:>2}. {d}")
    print()

    t_all = time.time()
    for n, fname, desc in todo:
        t0 = time.time()
        print("\n" + "#" * 78)
        print(f"#  STEP {n}  ·  {desc}")
        print("#" * 78, flush=True)
        # PYTHONHASHSEED must be set BEFORE the interpreter starts: it controls
        # the iteration order of sets of strings, and several steps iterate
        # sets of node ids. Setting it inside the script is too late. Without
        # this, Louvain can return a very slightly different partition on each
        # run and the modularity moves in the fourth decimal.
        env = dict(os.environ, PYTHONHASHSEED="0")
        r = subprocess.run([PY, str(ROOT / "src" / fname)], cwd=ROOT, env=env)
        if r.returncode != 0:
            sys.exit(f"\nStep {n} ({fname}) failed with exit code {r.returncode}.")
        print(f"[step {n} finished in {time.time() - t0:.1f}s]")

    print("\n" + "=" * 78)
    print(f"  ALL DONE in {(time.time() - t_all)/60:.1f} min")
    print("  tables  -> outputs/tables/")
    print("  figures -> outputs/figures/")
    print("  gephi   -> outputs/gephi/")
    print("=" * 78)


if __name__ == "__main__":
    main()

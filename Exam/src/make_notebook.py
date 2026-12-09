"""
Builds notebooks/SMA_Project_Walkthrough.ipynb

The notebook is a READER for the results, not a second implementation. It loads
the tables and figures that the pipeline wrote and presents them chapter by
chapter, in the order of the presentation. That keeps one source of truth: if a
number changes in the pipeline, the notebook changes with it, and there is no
chance of a slide quoting a figure that the code no longer produces.
"""
from __future__ import annotations

import json
from pathlib import Path

from common import ROOT

NB = ROOT / "notebooks" / "SMA_Project_Walkthrough.ipynb"


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": src.strip("\n").splitlines(keepends=True)}


def code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src.strip("\n").splitlines(keepends=True)}


HEAD = '''
import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, SVG, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
TAB, FIG = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
pd.set_option("display.max_colwidth", 90); pd.set_option("display.width", 200)

def table(name, n=None):
    df = pd.read_csv(TAB / f"{name}.csv")
    return df.head(n) if n else df

def facts(name):
    return json.loads((TAB / f"{name}.json").read_text())

def fig(name, svg=False):
    p = FIG / (name + (".svg" if svg else ".png"))
    display(SVG(filename=str(p)) if svg else Image(filename=str(p)))

print("outputs found:", len(list(TAB.glob('*.csv'))), "tables,",
      len(list(FIG.glob('*.png'))), "figures")
'''


def build() -> None:
    cells = [
        md("""
# Generative AI on Mastodon — Social Media Analytics group exam project

**Course:** Social Media Analytics and Sentiment Analysis · Prof. Dr. Mehrdad Jalali
· SRH University of Applied Sciences Heidelberg

---

### The question we answer

> **What do people on Mastodon say about generative AI, how do they feel about
> it, which communities do they form — and how far do their posts actually
> spread?**

**For whom:** a university working group that has to communicate a new
generative-AI policy. They need to know what tone to expect, which concerns to
address first, which accounts would carry a message across the whole
conversation, and how far such a message realistically travels.

### How to use this notebook

Every cell reads a file that the pipeline wrote. Nothing is recomputed here, so
the numbers below are exactly the numbers in the report and on the slides.
Re-run the study with:

```bash
python run_all.py --collect
```
"""),
        code(HEAD),

        md("## Chapter 1 — Dataset, problem statement and ethics"),
        code('display(Markdown(table("ch1_profile_card").to_markdown(index=False)))'),
        code('fig("ch1_profile_overview")'),
        code('fig("ch1_quality")'),
        md("### What the collection actually did, and what it deliberately did not store"),
        code('m = facts("ch1_collection_manifest"); print(json.dumps(m["ethics"], indent=2))\n'
             'print("\\nstatuses written:", m["statuses_written"])\n'
             'print("per-tag counts :", m["per_tag_timeline_counts"])'),
        code('display(table("ch1_missing_values"))\ndisplay(table("ch1_languages"))'),

        md("""## Chapter 2 — Preprocessing and the classical baseline

### The cleaning log — every row we dropped, and why"""),
        code('display(table("ch2_cleaning_log"))'),
        md("""### One real post through a standard cleaning pipeline

This is the Chapter 2 slide rebuilt on our own data. Watch the VADER score move
as each "harmless" cleaning step deletes a piece of the signal."""),
        code('display(table("ch2_pipeline_demo"))'),
        md("### What the classifier learned — inspect the weights before trusting them"),
        code('display(table("ch2_top_features", 24))'),

        md("""## Chapters 2 & 3 — Did the transformer beat the baseline?

Every setting below is scored on the **same gold test set**, with the same
metric. The error bars are bootstrap 95% confidence intervals: differences
smaller than the bars are noise."""),
        code('display(table("ch23_model_comparison"))'),
        code('fig("ch23_model_comparison")'),
        code('fig("ch2_confusion_matrices")'),
        md("### macro-F1 per language — an average can hide a model that fails on German"),
        code('display(table("ch3_macro_f1_per_language"))'),
        md("### Error analysis — metrics say *how often*, errors say *why*"),
        code('e = table("ch2_error_analysis")\ndisplay(e["error_type"].value_counts().to_frame("n"))\ndisplay(e.head(12))'),

        md("""## Chapter 3 — Stance, and validating the model against humans

Sentiment is not stance. A post can be furious in tone and still be *in favour
of* generative AI."""),
        code('display(table("ch3_stance_wording_sensitivity"))'),
        code('fig("ch3_stance_wording")'),
        code('fig("ch3_stance_vs_sentiment")'),
        md("### The validation numbers (Cohen's κ)"),
        code('v = facts("ch3_stance_validation")\nfor k, val in v.items(): print(f"{k:<34} {val}")'),
        code('display(table("ch3_stance_disagreements", 15))'),

        md("""## Chapter 4 — Influence, communities and homophily"""),
        code('s = facts("ch4_network_stats")\nfor k in ["nodes","directed_edges","density_directed","components",\n'
             '          "giant_component_nodes","avg_clustering_undirected","reciprocity",\n'
             '          "diameter_giant","avg_shortest_path_giant","modularity_main",\n'
             '          "communities_main","cross_community_tie_share"]:\n'
             '    if k in s: print(f"{k:<30} {s[k]}")'),
        code('fig("ch4_centralities")'),
        md("### The top accounts — and the ones that rank very differently"),
        code('display(table("ch4_top_users"))'),
        md("### Communities, named from their **content** — never from the colour on the picture"),
        code('display(table("ch4_communities"))'),
        code('fig("ch4_communities")'),
        md("### Homophily — do people interact with people like them?"),
        code('display(table("ch4_homophily"))\ndisplay(table("ch4_tone_inside_vs_between"))'),
        code('display(table("ch4_louvain_resolutions"))\ndisplay(table("ch4_link_prediction"))'),

        md("""## Chapter 5 — Information diffusion

Real reply cascades first, then simulation. Exposure is invisible — every
number here counts **adoptions**, not people who saw something."""),
        code('d = facts("ch5_diffusion")\nfor k in ["cascades_found","truncated_replies","largest_cascade_size",\n'
             '          "median_half_life_hours","shape_counts","sim_nodes","sim_edges",\n'
             '          "runs_per_setting","informed_vs_random_gain_pct"]:\n'
             '    if k in d: print(f"{k:<30} {d[k]}")'),
        code('display(table("ch5_cascade_examples"))\ndisplay(table("ch5_cascade_shapes"))'),
        code('fig("ch5_cascades")'),
        md("### Who should post first? Seed strategies compared over thousands of runs"),
        code('ic = table("ch5_independent_cascade")\ndisplay(ic.pivot(index="strategy", columns="p", values="mean_reach").round(1))'),
        code('fig("ch5_simulation")'),
        code('print("\\n".join("· " + c for c in d["caveats"]))'),

        md("""## Chapter 6 — The network figure

Node size = PageRank · colour = community · labels are pseudonyms by
construction. The filter is stated in the caption, because filtering is a
presentation choice that has to be declared."""),
        code('fig("ch6_network_communities", svg=True)'),
        code('fig("ch6_network_stance", svg=True)'),
        code('print(json.dumps(facts("ch6_gephi_export"), indent=2))'),

        md("""## Limitations — what we could not fix or prove"""),
        code('for c in facts("ch4_network_stats")["limitations"]: print("·", c)\nprint()\n'
             'for c in facts("ch5_diffusion")["caveats"]: print("·", c)'),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    NB.parent.mkdir(parents=True, exist_ok=True)
    NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"notebook -> {NB.relative_to(ROOT)}  ({len(cells)} cells)")


if __name__ == "__main__":
    build()

# Generative AI on Mastodon — Social Media Analytics group exam project

**Course:** Social Media Analytics and Sentiment Analysis
**Lecturer:** Prof. Dr. Mehrdad Jalali · SRH University of Applied Sciences Heidelberg

---

## The question

> **What do people on Mastodon say about generative AI, how do they feel about
> it, which communities do they form — and how far do their posts actually
> spread?**

**For whom.** A university working group preparing a generative-AI policy for
teaching and assessment. Before writing the policy they need three things this
study supplies: what tone to expect when it is announced, which concerns
dominate and must be answered first, and which accounts would carry a message
across the whole conversation instead of into one corner of it.

---

## What is in here

| Path | What it is |
|---|---|
| `config.yaml` | Every analytical decision in one file. Change it, re-run, get new numbers. |
| `src/s01` … `s14` | The pipeline, one script per step, each one heavily commented with *why*. |
| `run_all.py` | Reproduces the whole study end to end. |
| `EXPLANATION.md` | **Start here.** The full walkthrough: every step, the theory behind it, and why we chose it. |
| `report/SMA_Report.pdf` | The report, generated from the results. |
| `slides/SMA_Presentation.pptx` | **The deck**, built on the official SRH template: 16 slides to present plus 5 backup slides, speaker notes on every one. |
| `slides/SLIDES_CONTENT.md` | The written source for the talk — the same content as Markdown, easier to edit and argue about than a .pptx. |
| `assets/srh_template.pptx` | The SRH theme, master and 28 layouts, emptied of the lecturer's slides. See `assets/README.md`. |
| `notebooks/` | A walkthrough notebook that displays every result. |
| `docs/labelling_guide.md` | The annotation guide for the human gold set. |
| `docs/gephi_workshop.md` | Step-by-step Gephi procedure and the Python-vs-Gephi comparison table. |
| `prompts/stance_prompt.txt` | The LLM classification prompt (shipped for disclosure). |
| `outputs/tables/` | Every number in the report, as CSV/JSON. |
| `outputs/figures/` | Every figure, PNG + SVG. |
| `outputs/gephi/` | `network_full.gexf` and `network_figure.gexf`, with Python values as node attributes. |
| `data/` | Raw snapshot (pseudonymised), interim tables, and the processed modelling set. |

---

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Reproduce everything from the shipped snapshot (deterministic):

```bash
python run_all.py
```

Collect a fresh window from Mastodon as well (not deterministic — it reads a
live timeline):

```bash
python run_all.py --collect
```

Run one step, or resume:

```bash
python run_all.py --only 9 10
python run_all.py --from 7
```

---

## The pipeline

| Step | Script | Chapter | What it does |
|---|---|---|---|
| 1 | `s01_collect.py` | 1 | Public Mastodon posts, pseudonymised **at collection**. |
| 2 | `s02_build_dataset.py` | 1 | posts / events / edges / users. |
| 3 | `s03_profile.py` | 1 | Data profile card and quality KPIs. |
| 4 | `s04_preprocess.py` | 2 | One raw column, three text views, a cleaning log. |
| 5 | `s05_sentiment_models.py` | 2–3 | VADER + three transformers. |
| 6 | `s06_gold_set.py` | 3 | Gold annotation sheet + labelling guide. |
| 7 | `s07_evaluate.py` | 2–3 | Every model on one gold test set, with bootstrap CIs. |
| 8 | `s08_stance_llm.py` | 3 | Zero-shot stance, wording experiment, Cohen's κ. |
| 9 | `s09_network.py` | 4 | Centralities, communities, homophily, link prediction. |
| 10 | `s10_diffusion.py` | 5 | Real cascades + Independent Cascade / Linear Threshold. |
| 11 | `s11_gephi_export.py` | 6 | GEXF exports and the SVG network figure. |
| 12 | `s12_report.py` | — | Builds the report PDF from the results. |
| 13 | `s13_slides.py` | — | Builds the slide content and speaker notes from the results. |
| 14 | `s14_deck.py` | — | Builds `SMA_Presentation.pptx` on the SRH template. |
| 15 | `make_notebook.py` | — | Builds the walkthrough notebook. |

---

## Ethics in one paragraph

Public does not mean free to use. Only public, non-sensitive posts are stored.
Every account id becomes a salted SHA-256 pseudonym **before anything is written
to disk** — including inside the post body, because Mastodon embeds real handles
in the HTML. Links are reduced to their domain. Display names, avatars, bios,
profile links and post URLs are never stored. The salt lives in
`data/.pseudonym_salt`, which is git-ignored, so the shipped dataset cannot be
reversed by anyone who does not hold it. No special-category attribute (GDPR
Art. 9) is inferred anywhere.

---

## Before you submit — the one manual step

The gold set is the test set for every model in the report. Two people must
label it:

1. Annotator A fills `annotator_a_*` in `data/processed/gold_annotation_sheet.csv`.
2. Annotator B fills `annotator_b_*` in `data/processed/gold_sheet_annotator_b.csv`
   (same posts, shuffled, no draft column — to keep the two independent).
3. Copy B's answers into the main sheet, matching on `post_id`.
4. Fill `adjudicated_*` only for the rows where A and B disagree.
5. Set `gold.mode: human` in `config.yaml`.
6. `python run_all.py --from 7`

Until that is done, every κ in the outputs is **model-versus-model** agreement
and is labelled as such in every table. See `docs/labelling_guide.md`.

Also fill in before submission:

* the **group number** on slide 1 of the deck (`Group __`) — either in
  PowerPoint, or by editing the line in `src/s14_deck.py` and re-running step 14;
* the five **speaker names**: they are the `A = (...)` tuple at the top of
  `src/s14_deck.py`, so changing them there re-labels the agenda slide and every
  speaker note at once;
* the **GitHub URL** in the report appendix, section F;
* the **"who did what"** paragraph in report section 7.3.

## The deck

`slides/SMA_Presentation.pptx` is built by step 14 on `assets/srh_template.pptx`
— the real SRH theme, master and 28 layouts, with the lecturer's slides removed.
No font is overridden and no colour is invented: the orange is the template's
`accent1`, the bullets are the master's own em dash, the logo is the master's
own vector mark.

16 slides are presented (title, agenda, chapters 1–6, conclusion; about 14:55
of the 15 minutes, split across five speakers) and 5 are backup for the question
round. Every slide carries speaker notes with the timing, the script and the
questions we expect.

Why a script and not a hand-made file: the last line of the conclusion claims
that every number regenerates from `run_all.py`. A hand-made deck would stop
being true the first time anyone re-ran the pipeline. This one re-reads
`outputs/` and refuses to build if a result is missing.

## Packaging the submission

```bash
./make_submission_zip.sh 7
```

Use the script rather than zipping the folder by hand. `data/.pseudonym_salt`
is the one file that could reverse our pseudonyms back to real accounts; the
script excludes it and then checks the finished archive to make sure it is not
in there.

---

## Reproducibility

One seed (`project.seed` in `config.yaml`) fixes Python, NumPy and torch, the
train/test split, Louvain, the layout and every simulation. Steps 2–15 are
deterministic — we verified it by running them twice and diffing the outputs.

Two details make that true, and both were bugs we had to find:

* `run_all.py` sets `PYTHONHASHSEED=0` for every child process. Several steps
  iterate **sets of node ids**, and the iteration order of a set of strings
  depends on the hash seed. Setting it inside the script is too late — the
  interpreter has already started. Without this, Louvain returned a slightly
  different partition on each run and modularity moved in the third decimal.
  If you run a step directly rather than through `run_all.py`, set it yourself:

  ```bash
  PYTHONHASHSEED=0 python src/s09_network.py
  ```

* "The largest connected component" is chosen with an explicit tie-break
  (`(len(c), min(c))`), because `max(components, key=len)` is ambiguous when two
  components tie and then depends on set order.

Step 1 is not deterministic and cannot be: it reads a live public timeline, so
re-running it a day later collects a different window. That is why the
pseudonymised raw snapshot ships with the project.

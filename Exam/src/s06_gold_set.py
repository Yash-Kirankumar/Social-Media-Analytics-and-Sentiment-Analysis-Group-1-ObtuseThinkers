"""
STEP 6 - The human gold set  (Chapter 3: "Gold sample -> agreement -> review")
===============================================================================

THE PROBLEM THIS SOLVES
-----------------------
Mastodon does not ship sentiment labels. Chapter 2 needs labels to train a
classifier, and every chapter needs labels to *evaluate* one. Inventing them is
not an option, and scoring a model against another model's output only tells us
which model is louder.

So we do what Chapter 3 slide 28 prescribes:

    1  Gold sample    label ~N posts by hand - two people
    2  Agreement      Cohen's kappa between the two humans = the CEILING
    3  Consistency    re-run, do labels change?
    4  Error review   read every disagreement, fix the prompt once

THE DESIGN
----------
* ONE gold set, drawn by SIMPLE RANDOM SAMPLING with the project seed. Random,
  not stratified, because the gold set is the TEST SET for every model in this
  project: if we over-sampled the rare classes, macro-F1 would no longer describe
  the data we actually collected. The price is thin support for rare classes, and
  we pay for it honestly with bootstrap confidence intervals in s07.

* The SAME 250 posts carry both tasks - sentiment AND stance on generative AI.
  That is deliberate: it lets us ask whether a post can be negative in tone while
  being in favour of the target, which is exactly the sentiment-vs-stance
  distinction from Chapter 1 slide 21.

* The sheet ships with a DRAFT label from the transformer. Chapter 3 explicitly
  endorses this ("Labelling support - draft labels that humans then check"). It
  cuts the annotation time from ~90 to ~25 minutes per person. The risk is
  anchoring: a human who sees a draft tends to agree with it. We reduce it two
  ways - the draft sits in the LAST column, and annotator B's sheet is written
  with the draft column blank (`gold_sheet_annotator_b.csv`).

HONEST STATUS FLAG
------------------
`config.yaml -> gold.mode` decides what every downstream script treats as truth:

    "auto"   use `draft_sentiment` / `draft_stance`. This makes the whole
             pipeline runnable end-to-end today, but the resulting kappa is
             MODEL-vs-MODEL agreement, not model-vs-human. Every table produced
             in this mode is stamped `gold_source = draft (NOT human)`.
    "human"  use the filled-in annotator columns. Switch to this the moment the
             group has completed the sheet; every table regenerates itself.

Nothing in this repository pretends a draft label is a human label.
"""
from __future__ import annotations

import pandas as pd

from common import (CFG, PROCESSED, ROOT, banner, log, require, save_json,
                    save_table, set_seed)
from consensus import consensus_label

G = CFG["gold"]
SHEET = ROOT / G["sheet"]
SHEET_B = SHEET.with_name("gold_sheet_annotator_b.csv")
GUIDE = ROOT / "docs" / "labelling_guide.md"


# --------------------------------------------------------------------------- #
# Used by s07 and s08. Returns (dataframe, source_tag, is_human)
# --------------------------------------------------------------------------- #
def load_gold(task: str = "sentiment"):
    """Resolve the gold labels for `task` ∈ {sentiment, stance}."""
    if not SHEET.exists():
        raise SystemExit(f"Gold sheet missing: {SHEET}\nRun src/s06_gold_set.py first.")
    g = pd.read_csv(SHEET)
    a, b = f"annotator_a_{task}", f"annotator_b_{task}"
    adj = f"adjudicated_{task}"
    draft = f"draft_{task}"

    if CFG["gold"]["mode"] == "human":
        if a not in g or g[a].notna().sum() == 0:
            raise SystemExit(
                f"gold.mode = 'human' but column '{a}' is empty in {SHEET}.\n"
                "Fill the sheet, or set gold.mode back to 'auto' in config.yaml."
            )
        # Final label = adjudication where the two annotators disagreed,
        # otherwise annotator A (they agree, so A == B anyway).
        final = g[a].where(g[a] == g[b], g[adj] if adj in g else g[a])
        out = g.assign(gold=final).dropna(subset=["gold"])
        return out, "human (2 annotators + adjudication)", True

    out = g.assign(gold=g[draft]).dropna(subset=["gold"])
    return out, "draft (NOT human) - consensus of 4 annotators", False


# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed()
    banner("STEP 6 - BUILD the gold annotation sheet (Chapter 3)")
    df = pd.read_parquet(require(PROCESSED / "posts_ch3.parquet",
                                 "src/s05_sentiment_models.py"))

    n = min(G["n_posts"], len(df))
    sample = df.sample(n=n, random_state=CFG["project"]["seed"]).copy()
    log(f"gold sample          : {n} posts, simple random, seed "
        f"{CFG['project']['seed']}")

    # Draft sentiment = the shared weak label (see src/consensus.py for the
    # rule and for why it is a consensus rather than one model's output).
    labels, cstats = consensus_label(sample)
    sample["draft_sentiment"] = labels
    DRAFT_VOTERS = cstats["voters"]
    n_unanimous, n_tied = cstats["unanimous"], cstats["split_3_1_or_worse"]
    log(f"draft = consensus of  : {', '.join(DRAFT_VOTERS)} ({cstats['rule']})")
    log(f"  all four agree      : {n_unanimous}/{len(sample)} "
        f"({n_unanimous/len(sample)*100:.0f}%)")
    log(f"  three-way split     : {n_tied}/{len(sample)}")

    sheet = pd.DataFrame({
        "row": range(1, len(sample) + 1),
        "post_id": sample["post_id"].values,
        "language": sample["language"].values,
        # The text an annotator reads is the pseudonymised raw post, so they see
        # the emojis, capitals and hashtags that carry the signal.
        "text": sample["text_raw"].str.replace(r"\s+", " ", regex=True).str.strip().values,
        "annotator_a_sentiment": "",
        "annotator_b_sentiment": "",
        "adjudicated_sentiment": "",
        "annotator_a_stance": "",
        "annotator_b_stance": "",
        "adjudicated_stance": "",
        "note": "",
        "draft_sentiment": sample["draft_sentiment"].values,
        "draft_stance": "",          # filled by s08 once zero-shot has run
    })
    sheet.to_csv(SHEET, index=False)
    log(f"sheet (annotator A)  -> {SHEET.relative_to(ROOT)}")

    # Annotator B gets the same posts in a DIFFERENT order and without the draft
    # column, so the two sets of labels stay as independent as we can make them.
    sheet_b = (sheet.drop(columns=["draft_sentiment", "draft_stance"])
                    .sample(frac=1, random_state=CFG["project"]["seed"] + 1)
                    .reset_index(drop=True))
    sheet_b.to_csv(SHEET_B, index=False)
    log(f"sheet (annotator B)  -> {SHEET_B.relative_to(ROOT)}  (shuffled, no draft)")

    dist = sheet["draft_sentiment"].value_counts()
    log("draft sentiment mix  : " + " · ".join(f"{k} {v}" for k, v in dist.items()))
    langs = sheet["language"].value_counts()
    log("languages in gold    : " + " · ".join(f"{k} {v}" for k, v in langs.items()))

    _write_guide(n)
    save_table(sheet[["row", "post_id", "language", "draft_sentiment"]].head(20),
               "ch3_gold_sheet_preview")
    save_json({
        "n_gold": int(n),
        "sampling": "simple random, seed " + str(CFG["project"]["seed"]),
        "mode_configured": CFG["gold"]["mode"],
        "languages": langs.to_dict(),
        "draft_sentiment_distribution": dist.to_dict(),
        "draft_voters": DRAFT_VOTERS,
        "draft_unanimous": n_unanimous,
        "draft_no_majority": n_tied,
        "sheet_annotator_a": str(SHEET.relative_to(ROOT)),
        "sheet_annotator_b": str(SHEET_B.relative_to(ROOT)),
        "labelling_guide": str(GUIDE.relative_to(ROOT)),
    }, "ch3_gold_set")

    print()
    if CFG["gold"]["mode"] == "auto":
        log("!" * 70)
        log("gold.mode = 'auto'. Every metric computed against this sheet is")
        log("MODEL-vs-MODEL agreement until two people fill in the annotator")
        log("columns. Then set gold.mode: human in config.yaml and re-run s07/s08.")
        log("!" * 70)
    banner("DONE - gold sheet ready")


# --------------------------------------------------------------------------- #
def _write_guide(n: int) -> None:
    GUIDE.parent.mkdir(parents=True, exist_ok=True)
    GUIDE.write_text(f"""# Labelling guide - generative AI on Mastodon

Two annotators (A and B) label the same **{n} posts** independently.
Do not discuss a post before both of you have labelled it. Afterwards, go
through the disagreements together and fill `adjudicated_*` for those rows only.

Time needed: about 25 minutes each.

---

## Task 1 - SENTIMENT (how the post sounds)

Label the **overall tone of the whole post**, not your own opinion of the topic.

| Label | Use it when | Example |
|---|---|---|
| `positive` | the author expresses approval, enthusiasm, relief, praise | "finally a model that just works" |
| `negative` | the author expresses criticism, anger, worry, disappointment | "another update that breaks everything" |
| `neutral`  | factual, a link, an announcement, a question with no evaluation | "New paper on diffusion models is out" |

Rules, in this order:

1. **Sarcasm counts as the opposite of the literal words.**
   "Great, another chatbot. Just what we needed." -> `negative`
2. **Judge the post, not the link it shares.** A neutral headline about a
   lawsuit stays `neutral` even if the topic sounds bad.
3. **Mixed posts** ("love the tooling, hate the scraping") -> pick the side that
   the author ends on. If genuinely balanced, use `neutral` and write "mixed"
   in `note`.
4. **Emojis and CAPS count.** They are part of the message.
5. If you cannot decide after 15 seconds, choose `neutral` and write why in
   `note`. Those notes are the most valuable part of this exercise - they tell
   us where our label set itself is too coarse.

## Task 2 - STANCE towards **generative AI**

Stance is **not** sentiment. A post can be angry in tone and still be in favour
of generative AI (angry *at the critics*), and a calm post can be against it.

| Label | Use it when |
|---|---|
| `favour`  | the author supports, defends, promotes or recommends generative AI |
| `against` | the author opposes, criticises or warns against generative AI as such |
| `none`    | no position on generative AI, off-topic, pure news, or only about a side issue |

Rules:

1. Judge the **position on generative AI**, not the mood of the post.
2. Criticism of **one company or one product** is not automatically `against`
   generative AI. "OpenAI's pricing is a joke" -> `none` unless the author
   extends it to the technology.
3. Promotional/automated posts advertising an AI product -> `favour`.
4. If unsure, answer `none`. (This mirrors the "unsure -> none" rule from the
   Chapter 3 prompt checklist, so that the humans and the model play by the
   same rules.)

---

## Allowed values - copy these exactly

```
sentiment : positive | neutral | negative
stance    : favour   | none    | against
```

## Workflow

1. Annotator **A** fills `annotator_a_*` in `data/processed/gold_annotation_sheet.csv`.
   The `draft_sentiment` column is the model's suggestion - **check it, do not
   trust it**. Overwrite it whenever you disagree.
2. Annotator **B** fills `annotator_b_*` in
   `data/processed/gold_sheet_annotator_b.csv`. That file is shuffled and has no
   draft column on purpose.
3. Copy B's answers back into the main sheet (match on `post_id`).
4. Fill `adjudicated_*` **only** for rows where A and B differ.
5. Set `gold.mode: human` in `config.yaml`.
6. Re-run `python src/s07_evaluate.py` and `python src/s08_stance_llm.py`.
   Every table and figure regenerates with the human labels and the report's
   Cohen's kappa becomes a real human-vs-model number.

## What we report afterwards

* **human-human Cohen's kappa** - the ceiling. No model can be expected to beat
  the agreement of two people who read the same guideline.
* **model-human Cohen's kappa and macro-F1** for VADER, the two transformers and
  the zero-shot stance model.
* the **disagreement table** - every row where A and B differed, with the reason.
  Chapter 3: "Read the disagreements: is the prompt wrong, or is the label set?"
""", encoding="utf-8")
    log(f"labelling guide      -> {GUIDE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

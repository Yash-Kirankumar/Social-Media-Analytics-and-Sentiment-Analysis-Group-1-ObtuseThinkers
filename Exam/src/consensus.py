"""
One definition of "the sentiment of a post", used everywhere.

Why this file exists
--------------------
Our first design trained the classical classifier on labels from one
transformer and then tested it against a gold set built from a different rule.
That is a silent inconsistency: the model was taught one definition of
"negative" and marked against another, and the resulting macro-F1 measured the
mismatch as much as the model.

So the weak label is defined ONCE, here, and both the training pool (s07) and
the draft gold sheet (s06) use it.

The rule
-------
Four annotators from two different families vote:

    VADER     lexicon + social-media rules      (Chapter 2 slide 22)
    AFINN     integer word scores -5 … +5       (Chapter 2 slide 21)
    RoBERTa   English transformer, Twitter-pretrained
    XLM-R     multilingual transformer

Their labels are mapped to -1 / 0 / +1 and averaged, and the mean is
thresholded at +/- 0.375.

Why a mean and not a plain majority. The first version took a strict majority
and sent every tie to `neutral`. That looked conservative and was in fact
wrong: a 2-negative / 2-neutral split is evidence of negativity, not of
neutrality, and the rule was throwing 39% of the gold set into `neutral`
for no good reason. Averaging treats "two say negative, two say nothing" as
mildly negative, while still calling a genuine 2-positive / 2-negative split
`neutral`, which is what a mixed post deserves.

The threshold of 0.375 means a label needs a net lead of two votes out of four.
At 0.25 a single dissenting voter would flip the label; at 0.5 only unanimity
among three of four would count. 0.375 is the one value between those that
behaves sensibly on both edge cases, and it is in config-free code here so the
choice is visible rather than buried.

What it is not
--------------
It is not ground truth, and in `auto` mode two of the four voters are models we
go on to evaluate, so their scores are upper bounds. Every table that uses it
says so. The human gold set in `docs/labelling_guide.md` is what replaces it.
"""
from __future__ import annotations

import pandas as pd

VOTERS = ["vader", "afinn", "roberta", "xlmr"]


def afinn_labels(texts) -> list[str]:
    from afinn import Afinn

    af = Afinn()
    out = []
    for t in texts:
        sc = af.score(str(t))
        out.append("positive" if sc >= 1 else "negative" if sc <= -1 else "neutral")
    return out


def vote_table(df: pd.DataFrame) -> pd.DataFrame:
    """The four annotators' labels, one column each."""
    return pd.DataFrame({
        "vader": df["vader_label"].values,
        "afinn": afinn_labels(df["text_transformer"].fillna("")),
        "roberta": df["rob_label"].values,
        "xlmr": df["xlm_label"].values,
    }, index=df.index)


POLARITY = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}
THRESHOLD = 0.375

# Two defensible rules. We ship both ON PURPOSE: s07 reports how much the model
# ranking moves when you swap one for the other, and the answer (a lot) is the
# argument for why the human gold set is not optional.
RULES = ("mean_polarity", "majority_tie_neutral")


def _apply_rule(votes: pd.DataFrame, rule: str) -> pd.Series:
    if rule == "mean_polarity":
        mean = votes.apply(lambda c: c.map(POLARITY)).mean(axis=1)
        return pd.Series(
            ["positive" if m >= THRESHOLD else "negative" if m <= -THRESHOLD
             else "neutral" for m in mean], index=votes.index)
    if rule == "majority_tie_neutral":
        def pick(row):
            c = row.value_counts()
            return c.index[0] if c.iloc[0] > len(row) / 2 else "neutral"
        return votes.apply(pick, axis=1)
    raise ValueError(rule)


def consensus_label(df: pd.DataFrame, rule: str = "mean_polarity"):
    """Combine the four voters into one weak label. Returns (labels, stats)."""
    votes = vote_table(df)
    labels = _apply_rule(votes, rule)
    mean = votes.apply(lambda c: c.map(POLARITY)).mean(axis=1)
    stats = {
        "voters": VOTERS,
        "rule": (f"mean polarity, threshold +/-{THRESHOLD}"
                 if rule == "mean_polarity" else "strict majority, ties -> neutral"),
        "rule_id": rule,
        "n": int(len(votes)),
        "unanimous": int((votes.nunique(axis=1) == 1).sum()),
        "split_3_1_or_worse": int((votes.nunique(axis=1) >= 3).sum()),
        "distribution": labels.value_counts().to_dict(),
        "mean_abs_polarity": round(float(mean.abs().mean()), 3),
    }
    return labels, stats


def agreement_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Cohen's kappa between the four annotators.

    This needs no gold labels at all, and it is the most honest thing we can say
    about sentiment on this data before a human has looked at it: how much do
    four reasonable annotators actually agree? Chapter 3 uses kappa to compare a
    model with humans; the same statistic between models tells us how much of
    "the sentiment" is a property of the post and how much is a property of the
    tool.
    """
    from sklearn.metrics import cohen_kappa_score

    votes = vote_table(df)
    rows = []
    for i, a in enumerate(VOTERS):
        for b in VOTERS[i + 1:]:
            rows.append({
                "annotator_a": a, "annotator_b": b,
                "cohens_kappa": round(float(cohen_kappa_score(votes[a], votes[b])), 3),
                "observed_agreement": round(float((votes[a] == votes[b]).mean()), 3),
                "same_family": (a in ("vader", "afinn")) == (b in ("vader", "afinn")),
            })
    return pd.DataFrame(rows).sort_values("cohens_kappa", ascending=False)

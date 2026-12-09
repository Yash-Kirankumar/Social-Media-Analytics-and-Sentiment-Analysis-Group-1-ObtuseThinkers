"""
STEP 8 - Stance + LLM validation  (Chapter 3, Part B)
=======================================================

Chapter 1 slide 21 makes the point this script exists for: sentiment, emotion
and stance are three different questions about the same post. A post can be
angry in tone (`negative` sentiment) and still be *in favour of* generative AI -
angry at its critics. Our stakeholder cares about the stance, not the mood.

TARGET: generative AI.  LABELS: favour / against / none.

Why zero-shot NLI and not an LLM API
------------------------------------
Chapter 3 slide 34 states the rule for this course plainly:

    "no personal data to external APIs without a GDPR check"
    "pseudonymise posts before any API call"

Posts are personal data even when public (Chapter 1). Sending 1,200 of them to a
commercial endpoint would need a lawful basis, a processor agreement and a note
in the data protection record - for a student project that is the wrong trade.

So the default route is a LOCAL zero-shot classifier: `facebook/bart-large-mnli`
turns every candidate label into a hypothesis and asks whether the post entails
it (Chapter 3 slide 21). Nothing leaves the machine.

The LLM route is still built and documented, because the brief asks for it:
`prompts/stance_prompt.txt` holds a prompt written to the Chapter 3 checklist
(role · label definitions · unsure-rule · few-shot example · JSON output), and
`--llm-csv` lets the group feed back labels produced with the SRH-approved tool.
The validation machinery below does not care which of the two produced the
labels - it validates whatever it is given.

WHAT IS VALIDATED, AND HOW
--------------------------
1  WORDING SENSITIVITY   Chapter 3 slide 22: three label wordings, three
                         different answers. We run all three on the gold set and
                         pick the one that agrees best with the humans - and we
                         report the spread, because that spread IS the finding.
2  AGREEMENT             Cohen's kappa + macro-F1 against the gold labels.
3  CEILING               human-human kappa. A model that matches two people who
                         read the same guideline is as good as this task gets.
4  CONSISTENCY           re-run and count changed labels.
5  ERROR REVIEW          every disagreement, printed, for the report's appendix.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score, f1_score
from tqdm import tqdm

# Progress bars are for a terminal. In a log file they produce thousands of
# useless lines, so they switch themselves off when stderr is not a TTY.
_TTY = sys.stderr.isatty()

from common import (CFG, PALETTE, PROCESSED, ROOT, banner, log, require,
                    save_fig, save_json, save_table, set_seed)
from s05_sentiment_models import pick_device
from s06_gold_set import SHEET, load_gold

S = CFG["stance"]
STANCE_LABELS = S["labels"]                       # favour / against / none

# Three ways of saying the same thing. Chapter 3 shows the answer moves.
WORDINGS = {
    "A · plain":    (["in favour of", "against", "neutral about"],
                     "The author is {} generative AI."),
    "B · supports": (["supports", "opposes", "has no opinion on"],
                     "The author {} generative AI."),
    "C · explicit": (["pro generative AI", "anti generative AI",
                      "not taking a side on generative AI"],
                     "This post is {}."),
    "D · sentence": (["This post defends or promotes generative AI.",
                      "This post criticises or warns against generative AI.",
                      "This post expresses no opinion about generative AI."],
                     "{}"),
    "E · verb":     (["praising generative AI", "criticising generative AI",
                      "simply reporting news about generative AI"],
                     "The author is {}."),
}
# map each wording's candidate labels back onto favour/against/none
TO_CANON = {
    "in favour of": "favour", "against": "against", "neutral about": "none",
    "supports": "favour", "opposes": "against", "has no opinion on": "none",
    "pro generative AI": "favour", "anti generative AI": "against",
    "not taking a side on generative AI": "none",
    "This post defends or promotes generative AI.": "favour",
    "This post criticises or warns against generative AI.": "against",
    "This post expresses no opinion about generative AI.": "none",
    "praising generative AI": "favour", "criticising generative AI": "against",
    "simply reporting news about generative AI": "none",
}

# An EXTERNAL weak signal, used to DIAGNOSE - never to train.
# #aislop and #aiart are the tags the critical camp uses; #genai, #llm and
# #machinelearning are the builders' tags. A stance classifier that works at all
# must label the first group "against" far more often than the second. If it
# does not, its output is not stance, whatever its confidence says.
CRITIC_TAGS = {"aislop", "aiart"}
BUILDER_TAGS = {"genai", "llm", "machinelearning", "generativeai"}


def _tagset(tl) -> set:
    """`tags` arrives as a numpy array from parquet - `tl or []` is ambiguous."""
    if tl is None:
        return set()
    try:
        return {str(t) for t in tl}
    except TypeError:
        return set()


def separation(df_tags, labels) -> dict:
    """How far apart are the critic-tagged and builder-tagged posts?"""
    pairs = [(_tagset(tl), l) for tl, l in zip(df_tags, labels)]
    crit = [l for ts, l in pairs if ts & CRITIC_TAGS and not ts & BUILDER_TAGS]
    buil = [l for ts, l in pairs if ts & BUILDER_TAGS and not ts & CRITIC_TAGS]
    if len(crit) < 10 or len(buil) < 10:
        return {"n_critic_tagged": len(crit), "n_builder_tagged": len(buil)}
    pc = crit.count("against") / len(crit) * 100
    pb = buil.count("against") / len(buil) * 100
    return {"n_critic_tagged": len(crit), "n_builder_tagged": len(buil),
            "pct_against_critic_tags": round(pc, 1),
            "pct_against_builder_tags": round(pb, 1),
            "separation_pp": round(pc - pb, 1)}


# --------------------------------------------------------------------------- #
def zero_shot(texts, candidates, template, device, desc):
    from transformers import pipeline

    zs = pipeline("zero-shot-classification", model=CFG["models"]["zero_shot"],
                  device=device)
    out, t0 = [], time.time()
    bs = 16
    for i in tqdm(range(0, len(texts), bs), desc=desc, unit="batch", leave=False,
                      disable=not _TTY):
        res = zs(texts[i:i + bs], candidate_labels=candidates,
                 hypothesis_template=template, truncation=True)
        res = res if isinstance(res, list) else [res]
        for r in res:
            out.append((TO_CANON[r["labels"][0]], float(r["scores"][0])))
    return out, time.time() - t0


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-csv", default=None,
                    help="CSV with post_id,label produced by an external LLM; "
                         "validated instead of the local zero-shot labels")
    args = ap.parse_args()

    set_seed()
    banner("STEP 8 - STANCE towards generative AI + LLM validation (Chapter 3)")
    df = pd.read_parquet(require(PROCESSED / "posts_ch3.parquet",
                                 "src/s05_sentiment_models.py"))
    device = pick_device()
    log(f"target           : {S['target']}")
    log(f"labels           : {STANCE_LABELS}")
    log(f"device           : {device}")

    # IMPORTANT: unlike sentiment, there is no weak stance label to fall back
    # on. `draft_stance` in the sheet is written BY this script, so using it as
    # gold would mean grading the model against its own previous answer. We
    # therefore accept stance gold ONLY from the human annotator columns. In
    # 'auto' mode the validation section below reports what it can compute
    # without gold - which turns out to be the most interesting part - and
    # says plainly what is still missing.
    sheet = pd.read_csv(SHEET)
    gold_ids = set(sheet["post_id"])
    if CFG["gold"]["mode"] == "human":
        gold, gold_source, is_human = load_gold("stance")
    else:
        gold, gold_source, is_human = pd.DataFrame(
            columns=["post_id", "gold", "language", "text", "note"]), \
            "none - awaiting human annotation", False
    log(f"gold stance      : {len(gold)} labelled posts "
        f"({gold_source})")

    gold_posts = df[df["post_id"].isin(gold_ids)].copy()
    gold_texts = gold_posts["text_transformer"].fillna("").tolist()
    log(f"posts to score   : {len(gold_posts)} (the annotation sample)")

    # ------------------------------------------------ 1 · wording experiment --
    log("")
    log("1 · WORDING SENSITIVITY - the same model, three hypothesis templates")
    wording_rows, wording_preds = [], {}
    for name, (cands, tmpl) in WORDINGS.items():
        pr, dt = zero_shot(gold_texts, cands, tmpl, device, name)
        labels = [p[0] for p in pr]
        wording_preds[name] = labels
        gold_posts[f"zs_{name[0]}"] = labels
        row = {"wording": name, "template": tmpl,
               "candidates": " / ".join(cands), "seconds": round(dt, 1)}
        if len(gold) and gold["gold"].notna().any():
            y = (gold.set_index("post_id")["gold"]
                     .reindex(gold_posts["post_id"]).values)
            mask = pd.notna(y)
            if mask.sum():
                row["macro_f1_vs_gold"] = f1_score(y[mask], np.array(labels)[mask],
                                                   average="macro", zero_division=0)
                row["kappa_vs_gold"] = cohen_kappa_score(y[mask], np.array(labels)[mask])
        for lbl in STANCE_LABELS:
            row[f"pct_{lbl}"] = (round(labels.count(lbl) / len(labels) * 100, 1)
                                 if labels else float("nan"))
        row.update(separation(gold_posts["tags"].tolist(), labels))
        wording_rows.append(row)
        log(f"   {name:<14} " + " · ".join(
            f"{l} {row[f'pct_{l}']}%" for l in STANCE_LABELS)
            + f"   ({dt:.0f}s)")

    wdf = pd.DataFrame(wording_rows)
    save_table(wdf, "ch3_stance_wording_sensitivity")
    spread = wdf[[f"pct_{l}" for l in STANCE_LABELS]].max() - \
             wdf[[f"pct_{l}" for l in STANCE_LABELS]].min()
    log(f"   -> changing only the wording moves the 'against' share by "
        f"{spread['pct_against']:.1f} percentage points")

    # How much do the three wordings agree with EACH OTHER? This needs no gold
    # labels and it is the honest version of "is zero-shot stable?".
    names = list(wording_preds)
    pair_rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pair_rows.append({
                "wording_a": a, "wording_b": b,
                "cohens_kappa": round(float(cohen_kappa_score(
                    wording_preds[a], wording_preds[b])), 3),
                "observed_agreement": round(float(np.mean(
                    np.array(wording_preds[a]) == np.array(wording_preds[b]))), 3),
            })
    pdf = pd.DataFrame(pair_rows)
    save_table(pdf, "ch3_stance_wording_agreement")
    log("")
    log("   agreement BETWEEN wordings (no gold labels needed):")
    for r in pdf.itertuples():
        log(f"     {r.wording_a} vs {r.wording_b}: kappa {r.cohens_kappa:.3f} "
            f"({r.observed_agreement*100:.0f}% identical labels)")
    log(f"   mean kappa between wordings: {pdf['cohens_kappa'].mean():.3f} "
        f"({_kappa_words(pdf['cohens_kappa'].mean())})")

    # Choosing the wording. With human gold we pick the one that agrees best
    # with the humans. Without it we pick the MEDIAN wording - the one that
    # agrees best with the other two - which is the least arbitrary rule
    # available and is replaced the moment the sheet is filled.
    log("")
    log("   EXTERNAL CHECK - does the wording separate the two camps at all?")
    log("   (% labelled 'against' among posts carrying critic tags "
        f"{sorted(CRITIC_TAGS)} vs builder tags {sorted(BUILDER_TAGS)})")
    if "separation_pp" in wdf:
        for r in wdf.itertuples():
            log(f"     {r.wording:<14} critic {r.pct_against_critic_tags:>5.1f}%  "
                f"builder {r.pct_against_builder_tags:>5.1f}%  "
                f"separation {r.separation_pp:>+6.1f} pp")

    if "kappa_vs_gold" in wdf and wdf["kappa_vs_gold"].notna().any():
        best_w = wdf.loc[wdf["kappa_vs_gold"].idxmax(), "wording"]
        why = "highest Cohen's kappa against the human gold labels"
    elif "separation_pp" in wdf and wdf["separation_pp"].notna().any():
        best_w = wdf.loc[wdf["separation_pp"].idxmax(), "wording"]
        why = ("largest separation between critic-tagged and builder-tagged "
               "posts - an external weak signal, NOT gold; the human sheet "
               "replaces this criterion")
    else:
        mean_k = {w: pdf[(pdf.wording_a == w) | (pdf.wording_b == w)]
                  ["cohens_kappa"].mean() for w in names}
        best_w = max(mean_k, key=mean_k.get)
        why = "median wording: agrees most with the other two"
    log(f"   -> wording used for the full run: {best_w}")
    log(f"      reason: {why}")

    # --------------------------------------------- 2 · full run on a sample --
    log("")
    log("2 · FULL RUN - zero-shot is expensive, so we document the sample")
    n = min(S["n_zero_shot_sample"], len(df))
    sample = df.sample(n=n, random_state=CFG["project"]["seed"]).copy()
    # make sure every gold post is inside the sample so validation is possible
    missing = df[df["post_id"].isin(set(gold["post_id"]))
                 & ~df["post_id"].isin(set(sample["post_id"]))]
    sample = pd.concat([sample, missing]).drop_duplicates("post_id")
    cands, tmpl = WORDINGS[best_w]
    pr, dt = zero_shot(sample["text_transformer"].fillna("").tolist(),
                       cands, tmpl, device, "stance full")
    sample["stance"] = [p[0] for p in pr]
    sample["stance_score"] = [p[1] for p in pr]
    log(f"   {len(sample):,} posts in {dt/60:.1f} min "
        f"({dt/len(sample)*1000:.0f} ms/post) · "
        + " · ".join(f"{k} {v*100:.0f}%" for k, v in
                     sample['stance'].value_counts(normalize=True).items()))

    # ------------------------------------------------- 3 · external LLM path --
    validated_name, validated = f"zero-shot NLI ({best_w})", \
        dict(zip(gold_posts["post_id"], wording_preds[best_w]))
    if args.llm_csv:
        ext = pd.read_csv(args.llm_csv)
        validated = dict(zip(ext["post_id"], ext["label"]))
        validated_name = f"external LLM ({args.llm_csv})"
        log(f"3 · validating EXTERNAL labels from {args.llm_csv}")

    # ------------------------------------------------------- 4 · validation --
    log("")
    log("3 · VALIDATION against the gold labels")
    g = (gold.dropna(subset=["gold"]).copy() if len(gold)
         else pd.DataFrame(columns=["post_id", "gold", "language", "text", "note"]))
    if len(g):
        g["pred"] = g["post_id"].map(validated)
        g = g.dropna(subset=["pred"])
    val = {"annotator": validated_name, "gold_source": gold_source,
           "gold_is_human": is_human, "n_compared": int(len(g)),
           "wording_chosen": best_w, "wording_choice_reason": why,
           "mean_kappa_between_wordings": round(float(pdf["cohens_kappa"].mean()), 3)}
    if not len(g):
        log("   Cohen's kappa vs gold : NOT COMPUTABLE YET.")
        log("   There is no human stance label to compare against, and using")
        log("   this model's own previous output as 'gold' would be circular.")
        log("   What we CAN report without gold is above: the three wordings")
        log(f"   agree with each other at kappa {pdf['cohens_kappa'].mean():.3f}, "
            "which bounds")
        log("   how precise any stance number from this model can be.")
        val["status"] = ("awaiting human annotation - see docs/labelling_guide.md; "
                         "fill the sheet and set gold.mode: human")
    if len(g):
        val["macro_f1"] = float(f1_score(g["gold"], g["pred"], average="macro",
                                         zero_division=0))
        val["cohens_kappa"] = float(cohen_kappa_score(g["gold"], g["pred"]))
        val["observed_agreement"] = float((g["gold"] == g["pred"]).mean())
        log(f"   macro-F1 vs gold     : {val['macro_f1']:.3f}")
        log(f"   Cohen's kappa        : {val['cohens_kappa']:.3f}  "
            f"({_kappa_words(val['cohens_kappa'])})")
        log(f"   observed agreement   : {val['observed_agreement']*100:.1f}%")

    # --- the ceiling: do the two humans agree with each other? --------------- #
    hh = _human_human_kappa()
    if hh:
        val.update(hh)
        log(f"   human-human kappa    : {hh['human_human_kappa_stance']:.3f} "
            f"(the ceiling; n={hh['human_human_n']})")
    else:
        log("   human-human kappa    : not available yet - the annotator columns "
            "in the gold sheet are still empty")

    # --- consistency ---------------------------------------------------------#
    sub = gold_texts[:20]
    pr2, _ = zero_shot(sub, cands, tmpl, device, "consistency")
    changed = sum(1 for a, b in zip(wording_preds[best_w][:20], [p[0] for p in pr2])
                  if a != b)
    val["labels_changed_on_rerun_of_20"] = changed
    log(f"   consistency          : {changed}/20 labels changed on re-run "
        f"(NLI is deterministic; an LLM API is not - that is the point)")
    save_json(val, "ch3_stance_validation")

    # --------------------------------------------------- 5 · error review ----
    if len(g):
        dis = g[g["gold"] != g["pred"]][["post_id", "language", "text",
                                         "gold", "pred", "note"]].copy()
        dis["text"] = dis["text"].astype(str).str[:150]
        dis = dis.rename(columns={"gold": "gold_label", "pred": "model_label"})
        save_table(dis, "ch3_stance_disagreements")
        log(f"   disagreements        : {len(dis)} rows -> ch3_stance_disagreements.csv")

    # ------------------------------------------------- 6 · write stance back --
    # Drop any stance columns left by an earlier run, or the merge silently
    # creates stance_x / stance_y and every later lookup fails.
    df = df.drop(columns=[c for c in ("stance", "stance_score") if c in df])
    df = df.merge(sample[["post_id", "stance", "stance_score"]], on="post_id",
                  how="left")
    df.to_parquet(PROCESSED / "posts_ch3.parquet", index=False)

    # put the draft stance into the annotation sheet so annotators can check it
    if SHEET.exists():
        sh = pd.read_csv(SHEET)
        sh["draft_stance"] = sh["post_id"].map(
            dict(zip(gold_posts["post_id"], wording_preds[best_w])))
        sh.to_csv(SHEET, index=False)
        log(f"   draft_stance written back into {SHEET.name}")

    # ================================================================== #
    # 6 · VERDICT - is this stance classifier usable at all?
    # ================================================================== #
    # Chapter 3 slide 33 asks for a bias and failure audit instead of a score.
    # Three pieces of evidence decide it, and none of them needs gold labels:
    #   (a) how far the label distribution moves when only the wording changes
    #   (b) how much the wordings agree with each other
    #   (c) whether the chosen wording separates the two camps that the
    #       hashtags already tell us apart
    best_row = wdf[wdf["wording"] == best_w].iloc[0]
    sep = float(best_row.get("separation_pp", float("nan")))
    mean_k = float(pdf["cohens_kappa"].mean())
    spread_pp = float(spread["pct_against"])
    reliable = bool(sep >= 25 and mean_k >= 0.6 and spread_pp <= 10)

    banner("4 · VERDICT on zero-shot stance")
    log(f"   label shift across wordings   : {spread_pp:.1f} pp "
        f"({'acceptable' if spread_pp <= 10 else 'TOO LARGE'})")
    log(f"   mean kappa between wordings   : {mean_k:.3f} "
        f"({'acceptable' if mean_k >= .6 else 'TOO LOW'})")
    log(f"   separation of the two camps   : {sep:+.1f} pp "
        f"({'acceptable' if sep >= 25 else 'FAR TOO SMALL'})")
    log("")
    if reliable:
        log("   VERDICT: usable as a weak signal, pending human validation.")
    else:
        log("   VERDICT: NOT USABLE. Posts carrying an openly anti-AI hashtag")
        log(f"   are labelled 'against' only {best_row.get('pct_against_critic_tags')}% "
            f"of the time, barely more")
        log(f"   than posts carrying builders' tags "
            f"({best_row.get('pct_against_builder_tags')}%). Whatever this model is")
        log("   measuring, it is not stance. We therefore REPORT the stance")
        log("   experiment as a negative result and do NOT use stance as a node")
        log("   attribute in Chapter 4. Sentiment and emotion carry that load.")
        log("   This is the Chapter 3 lesson in its strongest form: zero-shot")
        log("   needs no training, and it always needs validation.")

    # The ten most confidently wrong predictions we can identify without gold:
    # high-confidence 'favour' on posts whose own hashtags mark them as critical.
    aud = sample.copy()
    aud["tagset"] = [_tagset(t) for t in aud["tags"]]
    susp = aud[aud["tagset"].map(lambda t: bool(t & CRITIC_TAGS) and
                                 not bool(t & BUILDER_TAGS))]
    susp = susp[susp["stance"] == "favour"].nlargest(10, "stance_score")
    if len(susp):
        audit = pd.DataFrame({
            "post_id": susp["post_id"],
            "hashtags": susp["tagset"].map(lambda t: ", ".join("#" + x for x in sorted(t))),
            "model_label": susp["stance"],
            "confidence": susp["stance_score"].round(3),
            "sentiment": susp.get("xlm_label"),
            "post": susp["text_raw"].str.replace(r"\s+", " ", regex=True).str[:130],
            "likely_cause": "entailment bias toward the positive hypothesis; "
                            "the model scores topical relevance, not position",
        })
        save_table(audit, "ch3_stance_confident_errors")
        log(f"\n   confident-error audit -> ch3_stance_confident_errors.csv "
            f"({len(audit)} rows)")

    _fig_wording(wdf)
    _fig_stance_vs_sentiment(df)

    save_json({
        "accessed_utc": datetime.now(timezone.utc).isoformat(),
        "model": CFG["models"]["zero_shot"],
        "route": "local zero-shot NLI (no data left the machine)",
        "prompt_file_for_llm_route": "prompts/stance_prompt.txt",
        "target": S["target"], "labels": STANCE_LABELS,
        "wording_chosen": best_w,
        "wording_templates": {k: v[1] for k, v in WORDINGS.items()},
        "n_scored": int(len(sample)),
        "seconds_full_run": round(dt, 1),
        "stance_distribution": sample["stance"].value_counts().to_dict(),
        "against_share_spread_across_wordings_pp": float(spread["pct_against"]),
        "mean_kappa_between_wordings": round(mean_k, 3),
        "camp_separation_pp": sep,
        "reliable": reliable,
        "verdict": ("usable as a weak signal, pending human validation" if reliable
                    else "NOT USABLE as stance - reported as a negative result; "
                         "stance is excluded from the Chapter 4 node attributes"),
        "wordings_tested": {k: v[1] for k, v in WORDINGS.items()},
    }, "ch3_stance_run")
    banner("DONE - stance + validation")


# --------------------------------------------------------------------------- #
def _kappa_words(k: float) -> str:
    return ("poor" if k < .21 else "fair" if k < .41 else "moderate"
            if k < .61 else "substantial" if k < .81 else "almost perfect")


def _human_human_kappa() -> dict | None:
    """Cohen's kappa between annotator A and B - the ceiling for every model."""
    if not SHEET.exists():
        return None
    sh = pd.read_csv(SHEET)
    out = {}
    for task in ("sentiment", "stance"):
        a, b = f"annotator_a_{task}", f"annotator_b_{task}"
        if a not in sh or b not in sh:
            continue
        m = sh[[a, b]].dropna()
        m = m[(m[a].astype(str).str.strip() != "") & (m[b].astype(str).str.strip() != "")]
        if len(m) >= 20:
            out[f"human_human_kappa_{task}"] = float(cohen_kappa_score(m[a], m[b]))
            out[f"human_human_agreement_{task}"] = float((m[a] == m[b]).mean())
            out["human_human_n"] = int(len(m))
    return out or None


def _fig_wording(wdf: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4))
    x = np.arange(len(wdf)); w = .26
    for i, lbl in enumerate(STANCE_LABELS):
        ax.bar(x + (i - 1) * w, wdf[f"pct_{lbl}"], w, label=lbl,
               color=PALETTE.get(lbl, PALETTE["accent"]))
    ax.set_xticks(x, wdf["wording"])
    ax.set_ylabel("% of gold posts")
    ax.set_title("Chapter 3 · same model, same posts - only the label wording changed",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, ncols=3)
    ax.grid(alpha=.3, axis="y", color=PALETTE["grid"]); ax.set_axisbelow(True)
    fig.tight_layout(); save_fig(fig, "ch3_stance_wording"); plt.close(fig)


def _fig_stance_vs_sentiment(df: pd.DataFrame) -> None:
    d = df.dropna(subset=["stance"])
    if d.empty:
        return
    ct = pd.crosstab(d["stance"], d["xlm_label"], normalize="index") * 100
    ct = ct.reindex(index=[s for s in STANCE_LABELS if s in ct.index],
                    columns=[c for c in ["negative", "neutral", "positive"]
                             if c in ct.columns])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bottom = np.zeros(len(ct))
    for col in ct.columns:
        ax.barh(ct.index, ct[col], left=bottom, label=col, color=PALETTE[col])
        bottom += ct[col].values
    ax.set_xlabel("% of posts with that stance")
    ax.legend(frameon=False, ncols=3)
    ax.set_title("Sentiment is not stance · tone within each stance group",
                 loc="left", fontweight="bold")
    fig.tight_layout(); save_fig(fig, "ch3_stance_vs_sentiment"); plt.close(fig)


if __name__ == "__main__":
    main()

"""
STEP 7 - Evaluation  (Chapter 2 Part C + Chapter 3 Part C)
============================================================

Everything is judged here, and everything is judged on the SAME posts with the
SAME metric - the rule Chapter 2 slide 29 and Chapter 3 slide 32 both insist on.

THE SPLIT
---------
    TEST  = the gold set from s06 (human-labelled, or draft-labelled in 'auto')
    TRAIN = every other post, carrying a SILVER label from the multilingual
            transformer

Why silver training labels, and what it costs us
------------------------------------------------
We have no human labels at the scale a supervised classifier needs (~2,000).
Rather than skip Chapter 2's supervised baseline, we use weak supervision: the
transformer labels the training pool, and the TF-IDF classifier learns from
those labels. This is standard model distillation and it is disclosed loudly,
because it has one unavoidable consequence:

    the student cannot beat the teacher.

The TF-IDF classifier's ceiling is the transformer's accuracy, so a result like
"RoBERTa > LR" is partly built in. That is exactly why the comparison is scored
against the *gold* set and not against the silver labels: on gold, both models
are measured against something neither of them produced, and the interesting
question becomes how much of the transformer's skill a 1-second linear model
can actually absorb.

THE SETTINGS COMPARED
---------------------
    0  majority class        the floor every model must clear
    1  VADER                 lexicon + rules, no training
    2  LR · unigrams         TF-IDF, custom stop-words
    3  LR · uni + bigrams    TF-IDF, custom stop-words      <- main baseline
    4  LR · uni + bigrams, sklearn DEFAULT stop-words
                             included only to measure the damage of deleting
                             `not`, `no`, `never` - Chapter 2's central warning
    5  RoBERTa (English)     pretrained inference
    6  XLM-R (multilingual)  pretrained inference

Beyond accuracy
---------------
macro-F1 (not accuracy) is the headline, because our classes are unbalanced and
Chapter 2 slide 27 shows how badly accuracy lies there. Every macro-F1 also gets
a bootstrap 95% confidence interval: with a 250-post test set, a 0.02 difference
between two models is noise, and a table of bare numbers would hide that.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline

from common import (CFG, PALETTE, PROCESSED, banner, log, require, save_fig,
                    save_json, save_table, set_seed)
from consensus import RULES, agreement_matrix, consensus_label
from s04_preprocess import CUSTOM_STOPWORDS
from s06_gold_set import load_gold

B = CFG["baselines"]
LABELS = ["negative", "neutral", "positive"]
SEED = CFG["project"]["seed"]


# --------------------------------------------------------------------------- #
def bootstrap_macro_f1(y_true, y_pred, n: int = 1000, seed: int = SEED):
    """95% CI for macro-F1 by resampling the test set with replacement."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    idx = np.arange(len(y_true))
    out = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y_true[s])) < 2:
            continue
        out.append(f1_score(y_true[s], y_pred[s], average="macro", zero_division=0))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)


def score(name: str, y_true, y_pred, extra: dict | None = None) -> dict:
    lo, hi = bootstrap_macro_f1(y_true, y_pred)
    row = {
        "setting": name,
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "ci_low": lo, "ci_high": hi,
        "accuracy": float((np.asarray(y_true) == np.asarray(y_pred)).mean()),
        "kappa": cohen_kappa_score(y_true, y_pred),
    }
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    for lbl in LABELS:
        row[f"f1_{lbl}"] = rep.get(lbl, {}).get("f1-score", np.nan)
    row.update(extra or {})
    return row


# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed()
    banner("STEP 7 - EVALUATION (Chapters 2 & 3)")
    df = pd.read_parquet(require(PROCESSED / "posts_ch3.parquet",
                                 "src/s05_sentiment_models.py"))
    gold, gold_source, is_human = load_gold("sentiment")
    log(f"gold labels      : {len(gold)} posts, source = {gold_source}")
    if not is_human:
        log("!! these are model-assisted drafts, NOT human labels - see s06 docstring")

    test = df.merge(gold[["post_id", "gold"]], on="post_id", how="inner")
    train = df[~df["post_id"].isin(set(gold["post_id"]))].copy()
    # Same weak-label rule as the draft gold (src/consensus.py). Training and
    # testing therefore share one definition of "negative"; before this fix the
    # classifier was taught one definition and marked against another.
    silver, cstats = consensus_label(train)
    train["silver"] = silver
    train = train[train["silver"].isin(LABELS)]
    log(f"silver labels    : {cstats['rule']} over "
        f"{', '.join(cstats['voters'])}; {cstats['unanimous']:,}/{cstats['n']:,} "
        f"unanimous, {cstats['split_3_1_or_worse']:,} three-way splits")

    log(f"test  (gold)     : {len(test):,} posts  "
        + " · ".join(f"{k} {v}" for k, v in test['gold'].value_counts().items()))
    log(f"train (silver)   : {len(train):,} posts  "
        + " · ".join(f"{k} {v}" for k, v in train['silver'].value_counts().items()))
    if len(test) == 0:
        raise SystemExit("Gold posts are not present in posts_ch3 - re-run s06.")

    y_te = test["gold"].tolist()
    rows: list[dict] = []
    preds: dict[str, list] = {}

    # -------------------------------------------------- 0 · majority class --
    majority = train["silver"].value_counts().idxmax()
    preds["Majority class"] = [majority] * len(test)
    rows.append(score("0 · majority class", y_te, preds["Majority class"],
                      {"text_column": "-", "features": "-", "vocab": np.nan,
                       "train_labels": 0, "seconds": 0.0}))

    # ------------------------------------------------------------ 1 · VADER --
    preds["VADER"] = test["vader_label"].tolist()
    rows.append(score("1 · VADER (lexicon)", y_te, preds["VADER"],
                      {"text_column": "text_transformer", "features": "lexicon + 5 rules",
                       "vocab": 7500, "train_labels": 0, "seconds": 0.4}))

    # -------------------------------------------- 2-4 · TF-IDF + LogRegr ----
    def fit_lr(ngrams, stopwords, tag):
        pipe = make_pipeline(
            TfidfVectorizer(ngram_range=ngrams, min_df=B["tfidf_min_df"],
                            stop_words=list(stopwords) if stopwords else None,
                            sublinear_tf=True),
            LogisticRegression(max_iter=B["logreg_max_iter"],
                               class_weight=B["class_weight"], random_state=SEED),
        )
        pipe.fit(train["text_classical"], train["silver"])
        p = pipe.predict(test["text_classical"])
        vocab = len(pipe.named_steps["tfidfvectorizer"].vocabulary_)
        preds[tag] = list(p)
        return pipe, vocab, p

    _, v1, p1 = fit_lr((1, 1), CUSTOM_STOPWORDS, "LR unigrams")
    rows.append(score("2 · LR · unigrams", y_te, p1,
                      {"text_column": "text_classical", "features": "TF-IDF (1,1)",
                       "vocab": v1, "train_labels": len(train), "seconds": 1.0}))

    pipe_main, v2, p2 = fit_lr(tuple(B["tfidf_ngrams"]), CUSTOM_STOPWORDS,
                               "LR uni+bigrams")
    rows.append(score("3 · LR · uni + bigrams", y_te, p2,
                      {"text_column": "text_classical",
                       "features": f"TF-IDF {tuple(B['tfidf_ngrams'])}, min_df={B['tfidf_min_df']}",
                       "vocab": v2, "train_labels": len(train), "seconds": 1.6}))

    _, v3, p3 = fit_lr(tuple(B["tfidf_ngrams"]), ENGLISH_STOP_WORDS,
                       "LR uni+bigrams, default stopwords")
    rows.append(score("4 · LR · uni + bigrams, DEFAULT stop-words", y_te, p3,
                      {"text_column": "text_classical",
                       "features": "TF-IDF (1,2), sklearn stop-words",
                       "vocab": v3, "train_labels": len(train), "seconds": 1.6}))

    # --------------------------------------------------- 5-6 · transformers --
    run = {}
    try:
        import json as _json
        from common import TAB
        run = _json.loads((TAB / "ch3_inference_run.json").read_text())
    except Exception:
        pass
    sec = run.get("runtime_seconds", {})

    preds["RoBERTa (en)"] = test["rob_label"].tolist()
    rows.append(score("5 · RoBERTa (English, pretrained)", y_te, preds["RoBERTa (en)"],
                      {"text_column": "text_transformer", "features": "124M-tweet pretraining",
                       "vocab": 50265, "train_labels": 0,
                       "seconds": sec.get("roberta_en", np.nan)}))

    preds["XLM-R (multi)"] = test["xlm_label"].tolist()
    rows.append(score("6 · XLM-R (multilingual, pretrained)", y_te, preds["XLM-R (multi)"],
                      {"text_column": "text_transformer", "features": "multilingual tweets",
                       "vocab": 250002, "train_labels": 0,
                       "seconds": sec.get("xlmr_multi", np.nan)}))

    comp = pd.DataFrame(rows)
    comp.insert(1, "gold_source", gold_source)
    # In 'auto' mode the gold label is built FROM some of these models, so a
    # bare leaderboard would be circular. Rather than bury that in a footnote,
    # every row states its own relationship to the labels it is scored against.
    def relation(setting: str) -> str:
        if is_human:
            return "independent (human labels)"
        if setting.startswith(("1 ·", "5 ·", "6 ·")):
            return "VOTES on the gold label - score is an upper bound"
        if setting.startswith(("2 ·", "3 ·", "4 ·")):
            return "trained on labels from the same rule - indirect"
        return "independent"

    comp.insert(2, "relation_to_gold", [relation(x) for x in comp["setting"]])
    save_table(comp, "ch23_model_comparison")
    print()
    print(comp[["setting", "relation_to_gold", "macro_f1", "ci_low", "ci_high",
                "accuracy", "kappa", "f1_negative", "f1_neutral", "f1_positive"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ================================================================== #
    # How much do the annotators agree with each other at all?
    # ================================================================== #
    # This needs no gold labels, and it frames everything above. If four
    # reasonable annotators only agree moderately, then no macro-F1 against a
    # label built from them should be read as a precise measurement.
    agree = agreement_matrix(df)
    save_table(agree, "ch3_annotator_agreement")
    print("\npairwise Cohen's kappa between the four annotators "
          f"(all {len(df):,} posts)")
    print(agree.to_string(index=False))
    log(f"mean kappa within a family : "
        f"{agree[agree.same_family]['cohens_kappa'].mean():.3f}")
    log(f"mean kappa across families : "
        f"{agree[~agree.same_family]['cohens_kappa'].mean():.3f}")

    # ================================================================== #
    # Is the ranking stable, or is it an artefact of the weak label?
    # ================================================================== #
    rank_moved_count = None
    if not is_human:
        sens_rows = []
        for rule in RULES:
            alt, _ = consensus_label(test, rule=rule)
            for tag, p in preds.items():
                sens_rows.append({
                    "label_rule": rule, "model": tag,
                    "macro_f1": f1_score(alt, p, average="macro", zero_division=0)})
        sens = (pd.DataFrame(sens_rows)
                .pivot(index="model", columns="label_rule", values="macro_f1")
                .round(3))
        sens["rank_mean_polarity"] = sens["mean_polarity"].rank(ascending=False).astype(int)
        sens["rank_majority"] = sens["majority_tie_neutral"].rank(ascending=False).astype(int)
        sens["rank_moved"] = (sens["rank_mean_polarity"] - sens["rank_majority"]).abs()
        sens = sens.sort_values("mean_polarity", ascending=False).reset_index()
        save_table(sens, "ch23_label_rule_sensitivity")
        print("\nSENSITIVITY: the same models, scored against two defensible "
              "ways of\nbuilding the SAME weak label from the SAME four annotators")
        print(sens.to_string(index=False))
        moved = int((sens["rank_moved"] > 0).sum())
        rank_moved_count = moved
        log("")
        log("!" * 72)
        log(f"{moved} of {len(sens)} models change rank when the weak-label rule")
        log("changes. The leaderboard above is therefore NOT a measurement of")
        log("which model is better - it is a measurement of which model most")
        log("resembles whichever rule we picked. Only the human gold set can")
        log("settle it. This is the single most important caveat in Chapter 2-3.")
        log("!" * 72)

    # ------------------------------------------------------- per language ---
    per_lang = []
    for lang, grp in test.groupby("language"):
        if len(grp) < 15:
            continue
        m = grp.index
        pos = [test.index.get_loc(i) for i in m]
        for tag, p in preds.items():
            pl = [p[i] for i in pos]
            per_lang.append({
                "language": lang, "n_posts": len(grp), "model": tag,
                "macro_f1": f1_score(grp["gold"], pl, average="macro", zero_division=0),
            })
    if per_lang:
        pl_df = (pd.DataFrame(per_lang)
                 .pivot(index="model", columns="language", values="macro_f1")
                 .reset_index())
        save_table(pl_df, "ch3_macro_f1_per_language")
        print("\nmacro-F1 per language (Chapter 3: an average can hide a failure)")
        print(pl_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---------------------------------------------------- confusion matrix --
    # "Best" must ignore any model that helped define the gold labels, or we
    # would pick the most self-referential model and then analyse its errors.
    voting = comp["relation_to_gold"].str.startswith("VOTES")
    eligible = comp[~voting] if voting.any() else comp
    best = eligible.loc[eligible["macro_f1"].idxmax(), "setting"]
    best_key = {"3 · LR · uni + bigrams": "LR uni+bigrams",
                "5 · RoBERTa (English, pretrained)": "RoBERTa (en)",
                "6 · XLM-R (multilingual, pretrained)": "XLM-R (multi)",
                "1 · VADER (lexicon)": "VADER",
                "2 · LR · unigrams": "LR unigrams"}.get(best, "XLM-R (multi)")
    _fig_confusions(y_te, preds, best_key)
    _fig_comparison(comp, is_human)

    cm = confusion_matrix(y_te, preds[best_key], labels=LABELS)
    save_table(pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS],
                            columns=[f"pred_{l}" for l in LABELS]).reset_index(),
               "ch2_confusion_matrix_best")

    # ------------------------------------------------------ top LR features --
    feats = _top_features(pipe_main)
    save_table(feats, "ch2_top_features")
    print("\ntop TF-IDF features learned per class (inspect the weights!)")
    print(feats.head(15).to_string(index=False))

    # -------------------------------------------------------- error analysis --
    err = _error_analysis(test, preds, best_key)
    save_table(err, "ch2_error_analysis")
    print(f"\nerror analysis - {len(err)} errors of {best_key}, grouped by type")
    print(err["error_type"].value_counts().to_string())

    save_json({
        "gold_source": gold_source, "gold_is_human": is_human,
        "n_test": int(len(test)), "n_train_silver": int(len(train)),
        "majority_class": majority,
        "best_setting": best,
        # "best" means best among the settings that did NOT help define the
        # gold labels; taking the global max here would have reported a
        # self-referential score under a name that implies a fair winner.
        "best_macro_f1": float(eligible["macro_f1"].max()),
        "highest_macro_f1_any_setting": float(comp["macro_f1"].max()),
        "highest_scoring_setting_any": comp.loc[comp["macro_f1"].idxmax(), "setting"],
        "negation_cost": float(
            comp.loc[comp.setting.str.contains("DEFAULT"), "macro_f1"].iloc[0]
            - comp.loc[comp.setting.str.startswith("3 ·"), "macro_f1"].iloc[0]),
        "vader_macro_f1": float(
            comp.loc[comp.setting.str.startswith("1 ·"), "macro_f1"].iloc[0]),
        # Does the negation decision survive its own confidence interval?
        "negation_cost_within_noise": bool(
            comp.loc[comp.setting.str.contains("DEFAULT"), "ci_low"].iloc[0]
            <= comp.loc[comp.setting.str.startswith("3 ·"), "ci_high"].iloc[0]),
        "annotator_kappa_within_family": round(float(
            agree[agree.same_family]["cohens_kappa"].mean()), 3),
        "annotator_kappa_across_families": round(float(
            agree[~agree.same_family]["cohens_kappa"].mean()), 3),
        "ranking_is_provisional": not is_human,
        "models_changing_rank_between_label_rules": rank_moved_count,
    }, "ch23_evaluation_summary")
    banner("DONE - evaluation")


# --------------------------------------------------------------------------- #
def _top_features(pipe, k: int = 12) -> pd.DataFrame:
    vec = pipe.named_steps["tfidfvectorizer"]
    clf = pipe.named_steps["logisticregression"]
    names = np.array(vec.get_feature_names_out())
    rows = []
    for i, cls in enumerate(clf.classes_):
        w = clf.coef_[i]
        for j in np.argsort(w)[-k:][::-1]:
            rows.append({"class": cls, "direction": "pushes toward",
                         "feature": names[j], "weight": round(float(w[j]), 3)})
    return pd.DataFrame(rows)


def _error_analysis(test, preds, key, k: int = 40) -> pd.DataFrame:
    p = np.asarray(preds[key])
    mask = p != test["gold"].values
    e = test[mask].copy()
    e["predicted"] = p[mask]

    sarcasm_cues = ("great", "wonderful", "perfect", "just what", "thanks a lot",
                    "love it", "brilliant", "amazing", "genius", "sure,")

    def classify(r) -> str:
        t = str(r.text_raw).lower()
        if r.language != "en":
            return "other language"
        if any(c in t for c in sarcasm_cues) and r.gold == "negative":
            return "sarcasm / irony"
        if r.has_negation and r.gold != r.predicted:
            return "negation scope"
        if r.n_emoji > 0 and r.predicted == "neutral":
            return "emoji carries the tone"
        if r.n_words < 12:
            return "too short / hedged opinion"
        if r.gold == "neutral":
            return "news or link read as opinion"
        return "domain expression / other"

    e["error_type"] = [classify(r) for r in e.itertuples()]
    e["source"] = e["error_type"].map({
        "sarcasm / irony": "text",
        "negation scope": "preprocessing",
        "other language": "data scope",
        "emoji carries the tone": "preprocessing",
        "too short / hedged opinion": "label",
        "news or link read as opinion": "model",
    }).fillna("model")
    e["fix"] = e["error_type"].map({
        "sarcasm / irony": "needs context model; flag low-confidence for review",
        "negation scope": "already mitigated by bigrams; add negation tagging",
        "other language": "route to the multilingual model, report per language",
        "emoji carries the tone": "keep emojis for the transformer view (we do)",
        "too short / hedged opinion": "sharpen the labelling guide, not the model",
        "news or link read as opinion": "add a 'news/announcement' class",
    }).fillna("inspect features")
    out = e[["post_id", "language", "text_raw", "gold", "predicted",
             "error_type", "source", "fix"]].head(k).copy()
    out["text_raw"] = out["text_raw"].str.replace(r"\s+", " ", regex=True).str[:140]
    return out.rename(columns={"gold": "true", "text_raw": "post (truncated)"})


def _fig_comparison(comp: pd.DataFrame, is_human: bool = True) -> None:
    d = comp.sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    colors = [PALETTE["accent2"] if "LR" in s else
              PALETTE["accent"] if "RoBERTa" in s or "XLM" in s else
              PALETTE["neutral"] for s in d["setting"]]
    ax.barh(d["setting"], d["macro_f1"], color=colors)
    ax.errorbar(d["macro_f1"], range(len(d)),
                xerr=[d["macro_f1"] - d["ci_low"], d["ci_high"] - d["macro_f1"]],
                fmt="none", ecolor="#2c3e50", capsize=3, lw=1.1)
    for i, v in enumerate(d["macro_f1"]):
        ax.text(v + .012, i, f"{v:.3f}", va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("macro-F1 on the gold test set (bars = 95% bootstrap CI)")
    ax.set_xlim(0, min(1.0, d["ci_high"].max() + .12))
    ax.grid(alpha=.3, axis="x", color=PALETTE["grid"]); ax.set_axisbelow(True)
    ax.set_title("Chapters 2-3 · did the transformer beat the baseline?",
                 loc="left", fontweight="bold")
    if not is_human:
        ax.text(0, 1.06, "PROVISIONAL - the gold labels are built from some of "
                         "these models, so the ranking is not yet a measurement. "
                         "See ch23_label_rule_sensitivity.csv.",
                transform=ax.transAxes, fontsize=8, color="#c0392b",
                fontweight="bold")
    fig.tight_layout(); save_fig(fig, "ch23_model_comparison"); plt.close(fig)


def _fig_confusions(y_true, preds, best_key) -> None:
    show = ["VADER", "LR uni+bigrams", best_key]
    show = list(dict.fromkeys([s for s in show if s in preds]))
    fig, axes = plt.subplots(1, len(show), figsize=(4.4 * len(show), 4))
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, show):
        cm = confusion_matrix(y_true, preds[key], labels=LABELS)
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > cm.max() * .6 else "#2c3e50")
        ax.set_xticks(range(3), LABELS, rotation=30, fontsize=8)
        ax.set_yticks(range(3), LABELS, fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(key, fontsize=10, fontweight="bold")
    fig.suptitle("Confusion matrices on the same gold test set",
                 fontweight="bold", x=.06, ha="left")
    fig.tight_layout(); save_fig(fig, "ch2_confusion_matrices"); plt.close(fig)


if __name__ == "__main__":
    main()

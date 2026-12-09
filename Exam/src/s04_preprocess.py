"""
STEP 4 - Preprocessing  (Chapter 2, Part A: "one auditable pipeline, three views")
===================================================================================

Chapter 2 opens with a warning we took literally:

    "Cleaning is not neutral - every deletion is a decision."

The lecture's own worked example shows a sarcastic complaint turning from VADER
-0.15 into +0.62 after a standard cleaning pipeline, because the cleaning threw
away the hashtag #fail, the emoji and the capitals. So this script does NOT have
one `clean()` function. It has:

    text_raw          never edited; everything else can be rebuilt from it
    text_classical    for TF-IDF + Logistic Regression  (a bag of words)
    text_transformer  for VADER and the transformers    (context preserved)
    features          counts extracted BEFORE anything is deleted

and it writes a CLEANING LOG: how many rows each filter removed, and why.

Why three views and not one
---------------------------
They want different things from the same post:

  TF-IDF counts tokens, so an emoji is useless to it unless we turn it into a
  word; "GREAT" and "great" must become the same token or the vocabulary splits.

  VADER and transformers *read* the post. VADER has explicit rules for capitals,
  "!!!" and emoticons, and a transformer learned emojis from millions of posts.
  Lowercasing and stripping punctuation for them destroys signal for free.

  The network does not read the text at all - it needs the mentions, which the
  other two views replace with a placeholder.

The negation decision
---------------------
scikit-learn's built-in English stop-word list contains `not`, `no`, `never`,
`without` and `cannot`. Using it would turn "the model is not good" into
"model good". We therefore build a CUSTOM stop-word list: the standard list
minus every negation, plus German function words minus German negations. The
lab asks us to quantify what that choice is worth, and s05 does exactly that by
scoring the default list as a fourth setting.
"""
from __future__ import annotations

import re
import unicodedata

import emoji as emoji_lib
import ftfy
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from common import (CFG, INTERIM, PROCESSED, banner, log, require, save_json,
                    save_table, set_seed)

P = CFG["preprocessing"]

# --------------------------------------------------------------------------- #
# Word lists
# --------------------------------------------------------------------------- #
NEGATIONS_EN = {
    "not", "no", "nor", "never", "none", "nothing", "nobody", "nowhere",
    "without", "cannot", "cant", "dont", "doesnt", "isnt", "arent", "wasnt",
    "werent", "wont", "shouldnt", "couldnt", "wouldnt", "hardly", "barely",
    "scarcely", "neither", "nope", "aint", "havent", "hasnt", "hadnt",
}
NEGATIONS_DE = {
    "nicht", "kein", "keine", "keinen", "keiner", "keines", "nie", "niemals",
    "niemand", "nichts", "ohne", "weder", "nein",
}
# A short, deliberately conservative German function-word list. We keep it small
# because every word removed is a decision we would have to defend.
STOP_DE = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem",
    "eines", "und", "oder", "aber", "ist", "sind", "war", "waren", "sein",
    "haben", "hat", "hatte", "wird", "werden", "wurde", "ich", "du", "er",
    "sie", "es", "wir", "ihr", "mein", "dein", "sich", "auf", "mit", "von",
    "zu", "im", "in", "an", "am", "fuer", "für", "auch", "noch", "schon",
    "als", "wie", "wenn", "dass", "dann", "man", "so", "nur", "bei", "aus",
}
CUSTOM_STOPWORDS = (set(ENGLISH_STOP_WORDS) | STOP_DE) - NEGATIONS_EN - NEGATIONS_DE
NEGATION_RE = re.compile(
    r"\b(" + "|".join(sorted(NEGATIONS_EN | NEGATIONS_DE, key=len, reverse=True))
    + r"|n't)\b", re.IGNORECASE)

URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"@[\w]+")
HASHTAG_RE = re.compile(r"#(\w+)")
ELONG_RE = re.compile(r"(.)\1{" + str(P["elongation_max_repeat"]) + r",}")
CAPS_WORD_RE = re.compile(r"\b[A-ZÄÖÜ]{2,}\b")
PUNCT_RE = re.compile(r"[^\w\s]")


def split_camel(tag: str) -> str:
    """#GenerativeAI -> 'generative ai'   ·   #aislop -> 'aislop'."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", tag)
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    return s.lower().strip()


# --------------------------------------------------------------------------- #
# Feature extraction  - BEFORE any deletion (Chapter 2, pipeline step 3)
# --------------------------------------------------------------------------- #
def extract_features(t: str) -> dict:
    return {
        "n_chars": len(t),
        "n_words": len(t.split()),
        "n_emoji": emoji_lib.emoji_count(t),
        "n_exclam": t.count("!"),
        "n_question": t.count("?"),
        "n_caps_words": len(CAPS_WORD_RE.findall(t)),
        "n_hashtags": len(HASHTAG_RE.findall(t)),
        "n_mentions": len(MENTION_RE.findall(t)),
        "n_urls": len(URL_RE.findall(t)),
        "elongated": int(bool(ELONG_RE.search(t))),
        "has_negation": int(bool(NEGATION_RE.search(t))),
    }


# --------------------------------------------------------------------------- #
# Step 2 - normalise safely (things that are noise under every question)
# --------------------------------------------------------------------------- #
def normalise(t: str) -> str:
    t = ftfy.fix_text(t)                       # "itâ€™s" -> "it's"  (mojibake)
    t = unicodedata.normalize("NFKC", t)       # one code point per character
    t = t.replace("​", "").replace("­", "")   # zero-width, soft hyphen
    t = re.sub(r"[ \t ]+", " ", t)
    return t.strip()


# --------------------------------------------------------------------------- #
# View A - for TF-IDF + Logistic Regression
# --------------------------------------------------------------------------- #
def to_classical(t: str) -> str:
    t = URL_RE.sub(" URLTOKEN ", t)
    t = MENTION_RE.sub(" USERTOKEN ", t)
    t = HASHTAG_RE.sub(lambda m: " " + split_camel(m.group(1)) + " ", t)
    t = emoji_lib.demojize(t, delimiters=(" ", " "))     # 🙄 -> face_with_rolling_eyes
    t = ELONG_RE.sub(r"\1" * P["elongation_max_repeat"], t)   # "sooo" -> "soo"
    t = t.lower()
    t = PUNCT_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


# --------------------------------------------------------------------------- #
# View B - for VADER and the transformers
# --------------------------------------------------------------------------- #
def to_transformer(t: str) -> str:
    """Model-card convention for the CardiffNLP Twitter models: @user and http."""
    t = MENTION_RE.sub("@user", t)
    t = URL_RE.sub("http", t)
    return re.sub(r"\s+", " ", t).strip()


# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed()
    banner("STEP 4 - PREPROCESSING (Chapter 2)")
    posts = pd.read_parquet(require(INTERIM / "posts.parquet", "src/s02_build_dataset.py"))
    n0 = len(posts)
    cleaning_log: list[dict] = []

    def note(step: str, kept: int, reason: str) -> None:
        removed = cleaning_log[-1]["rows_after"] - kept if cleaning_log else n0 - kept
        cleaning_log.append({"step": step, "rows_after": kept,
                             "rows_removed": removed, "reason": reason})
        log(f"{step:<34} {kept:>7,} rows  (-{removed:,})  {reason}")

    note("0 · collected posts", n0, "unique posts from step 2")

    # --- normalise ---------------------------------------------------------- #
    posts["text_norm"] = posts["text_raw"].fillna("").map(normalise)

    # --- spoiler text (content warnings) ------------------------------------ #
    # A content warning is part of what the author said, so we prepend it rather
    # than drop it - otherwise "CW: AI slop" would vanish from a critical post.
    cw = posts["spoiler_text"].fillna("").str.strip()
    posts["text_norm"] = (cw + ". " + posts["text_norm"]).where(cw != "", posts["text_norm"])

    # --- filter 1: near-empty ------------------------------------------------ #
    posts = posts[posts["text_norm"].str.len() >= P["min_chars"]]
    note("1 · drop near-empty posts", len(posts),
         f"< {P['min_chars']} chars: link-only or hashtag-only posts")

    # --- features BEFORE cleaning -------------------------------------------- #
    feats = pd.DataFrame([extract_features(t) for t in posts["text_norm"]],
                         index=posts.index)
    posts = pd.concat([posts, feats], axis=1)

    # --- the three views ------------------------------------------------------ #
    posts["text_classical"] = posts["text_norm"].map(to_classical)
    posts["text_transformer"] = posts["text_norm"].map(to_transformer)

    # --- filter 2: deduplicate BEFORE any split (leakage trap, Chapter 2) ----- #
    # Exact duplicates of the *cleaned* text: a retweet-style cross-post would
    # otherwise land in train and test at the same time and inflate every score.
    before = len(posts)
    dup_mask = posts.duplicated(P["dedup_on"], keep="first")
    posts["is_duplicate_text"] = dup_mask
    dupes = posts[dup_mask]
    posts = posts[~dup_mask]
    note("2 · deduplicate text", len(posts),
         f"identical {P['dedup_on']}; {before - len(posts):,} copies removed")

    # --- filter 3: declared language scope ------------------------------------ #
    scope = P["language_scope"]
    posts["in_language_scope"] = posts["language"].isin(scope)
    modelling = posts[posts["in_language_scope"]].copy()
    note("3 · apply language scope", len(modelling),
         f"keep {scope}; VADER and the English models cannot read the rest")

    # --- filter 4: classical view must not be empty --------------------------- #
    modelling = modelling[modelling["text_classical"].str.split().str.len() >= 3]
    note("4 · >= 3 tokens after cleaning", len(modelling),
         "a 2-word bag of words cannot support TF-IDF")

    save_table(pd.DataFrame(cleaning_log), "ch2_cleaning_log")

    # ------------------------------------------------------------------------ #
    # The Chapter 2 slide, rebuilt on OUR data: one real post, step by step,
    # with the VADER score after every deletion. This is the single most
    # convincing artefact of Chapter 2, because it shows the damage numerically.
    # ------------------------------------------------------------------------ #
    demo = _pipeline_demo(modelling)
    if demo is not None:
        save_table(demo, "ch2_pipeline_demo")
        print()
        print(demo.to_string(index=False, max_colwidth=68))

    # ------------------------------------------------------------- persist ---
    PROCESSED.mkdir(parents=True, exist_ok=True)
    posts.to_parquet(PROCESSED / "posts_all.parquet", index=False)
    modelling.to_parquet(PROCESSED / "posts_ch2.parquet", index=False)
    dupes[["post_id", "user_id", "created_at", "text_raw"]].to_parquet(
        PROCESSED / "removed_duplicates.parquet", index=False)

    save_json({
        "rows_in": n0,
        "rows_all_views": int(len(posts)),
        "rows_modelling_set": int(len(modelling)),
        "language_scope": scope,
        "custom_stopwords": len(CUSTOM_STOPWORDS),
        "sklearn_default_stopwords": len(ENGLISH_STOP_WORDS),
        "negations_protected": sorted(NEGATIONS_EN | NEGATIONS_DE),
        "share_with_negation": round(float(modelling["has_negation"].mean()), 3),
        "share_with_emoji": round(float((modelling["n_emoji"] > 0).mean()), 3),
        "share_with_caps_word": round(float((modelling["n_caps_words"] > 0).mean()), 3),
        "mean_hashtags": round(float(modelling["n_hashtags"].mean()), 2),
    }, "ch2_preprocessing_summary")

    log(f"custom stop-word list : {len(CUSTOM_STOPWORDS)} words "
        f"(sklearn default: {len(ENGLISH_STOP_WORDS)}; we protect "
        f"{len(NEGATIONS_EN | NEGATIONS_DE)} negations)")
    log(f"posts with a negation : {modelling['has_negation'].mean()*100:.1f}%")
    log(f"posts with an emoji   : {(modelling['n_emoji']>0).mean()*100:.1f}%")
    log(f"posts with a CAPS word: {(modelling['n_caps_words']>0).mean()*100:.1f}%")
    banner(f"DONE - modelling set: {len(modelling):,} posts -> posts_ch2.parquet")


# --------------------------------------------------------------------------- #
def _pipeline_demo(df: pd.DataFrame):
    """Pick a real post that has an emoji, caps, a hashtag and a mention, then
    show what each cleaning step does to it and to its VADER compound score."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError:
        return None
    v = SentimentIntensityAnalyzer()

    # Search for the post that makes the point BEST, instead of taking the first
    # one that happens to qualify. "Best" = the largest change in the VADER score
    # between the raw post and the fully cleaned one, among posts that actually
    # contain the elements the lecture warns about. This is a presentation
    # choice and it is stated as such: it is the clearest example in our data,
    # not the typical one. The distribution of the drift across ALL posts is
    # reported underneath, which is the honest counterpart.
    cand = df[(df["language"] == "en") & (df["n_chars"].between(60, 300))
              & (df["n_hashtags"] > 0)
              & ((df["n_emoji"] > 0) | (df["n_caps_words"] > 0))]
    if cand.empty:
        cand = df[(df["language"] == "en") & (df["n_chars"].between(60, 300))]
    if cand.empty:
        return None

    def wreck(text: str) -> float:
        """VADER score after a textbook 'standard' cleaning pipeline."""
        x = URL_RE.sub(" ", text)
        x = MENTION_RE.sub(" ", x)
        x = HASHTAG_RE.sub(" ", x)
        x = emoji_lib.replace_emoji(x, "")
        x = PUNCT_RE.sub(" ", x.lower())
        x = " ".join(w for w in x.split() if w not in ENGLISH_STOP_WORDS)
        return v.polarity_scores(x)["compound"]

    pool = cand.head(4000)
    raw_s = np.array([v.polarity_scores(t)["compound"] for t in pool["text_norm"]])
    cln_s = np.array([wreck(t) for t in pool["text_norm"]])
    drift = cln_s - raw_s
    _report_drift(raw_s, cln_s)

    t = pool.iloc[int(np.argmax(np.abs(drift)))]["text_norm"][:240]

    steps: list[tuple[str, str]] = [("0 · raw post", t)]
    s = URL_RE.sub(" ", t);            steps.append(("1 · remove URLs", s))
    s = MENTION_RE.sub(" ", s);        steps.append(("2 · remove mentions", s))
    s = HASHTAG_RE.sub(" ", s);        steps.append(("3 · remove hashtags", s))
    s = emoji_lib.replace_emoji(s, ""); steps.append(("4 · remove emojis", s))
    s = s.lower();                     steps.append(("5 · lowercase", s))
    s = PUNCT_RE.sub(" ", s);          steps.append(("6 · remove punctuation", s))
    s = " ".join(w for w in s.split() if w not in ENGLISH_STOP_WORDS)
    steps.append(("7 · default stop-words", s))

    rows = []
    for name, text in steps:
        text = re.sub(r"\s+", " ", text).strip()
        rows.append({"step": name,
                     "text after the step": text[:110],
                     "VADER": round(v.polarity_scores(text)["compound"], 3)})
    out = pd.DataFrame(rows)
    out["drift vs raw"] = (out["VADER"] - out["VADER"].iloc[0]).round(3)
    return out


def _report_drift(raw_s, cln_s) -> None:
    """How often does 'standard' cleaning change the answer, not just the score?

    The single worked example is memorable; this is the number behind it.
    """
    def lab(c):
        return np.where(c >= .05, "positive", np.where(c <= -.05, "negative", "neutral"))

    flipped = (lab(raw_s) != lab(cln_s))
    sign_flip = ((raw_s < -.05) & (cln_s > .05)) | ((raw_s > .05) & (cln_s < -.05))
    stats = pd.DataFrame([{
        "posts_tested": len(raw_s),
        "mean_abs_score_change": round(float(np.abs(cln_s - raw_s).mean()), 3),
        "pct_label_changed": round(float(flipped.mean() * 100), 1),
        "pct_flipped_pos_neg": round(float(sign_flip.mean() * 100), 1),
    }])
    save_table(stats, "ch2_cleaning_damage")
    log(f"standard cleaning changes the VADER LABEL on "
        f"{stats['pct_label_changed'].iloc[0]}% of posts "
        f"({stats['pct_flipped_pos_neg'].iloc[0]}% flip between positive and negative)")

if __name__ == "__main__":
    main()

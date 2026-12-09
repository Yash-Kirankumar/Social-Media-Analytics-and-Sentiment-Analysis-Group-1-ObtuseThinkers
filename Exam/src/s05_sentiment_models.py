"""
STEP 5 - Run the sentiment / emotion models  (Chapters 2 & 3, inference)
=========================================================================

This script only *produces predictions*. It judges nothing: all evaluation
happens in s07, against the human gold set, so that every model is scored on
exactly the same posts with exactly the same metric (Chapter 3: "same split,
same labels, same metric").

Four models run here
--------------------
1. VADER                 lexicon + 5 rules, English, runs on text_transformer
                         (NOT on the cleaned text - it needs capitals, "!!!"
                         and emoticons to work, Chapter 2 slide 22)
2. twitter-roberta-base-sentiment-latest
                         English, pretrained on ~124M tweets. The closest thing
                         to "a model that already knows social media English".
3. twitter-xlm-roberta-base-sentiment
                         multilingual. Chapter 3 lists three strategies for
                         mixed-language data; this is strategy 2 ("one model for
                         all languages"), chosen because our German posts are
                         short and machine translation would lose exactly the
                         slang and sarcasm we care about.
4. emotion-english-distilroberta-base
                         7 emotions. Sentiment says "negative"; emotion says
                         whether that negative is anger, fear or sadness - and
                         those three call for completely different responses
                         from our stakeholder.

Why both an English and a multilingual sentiment model?
-------------------------------------------------------
Because the lecture says to report macro-F1 *per language*: "an average can hide
a model that fails on German". Running both lets us show that explicitly instead
of asserting it.

Cost and reproducibility
------------------------
Model names are pinned in config.yaml, the access date is recorded in the output
JSON, torch is seeded, and inference is deterministic (no sampling). Runtime is
printed per model so the report can state compute cost next to the gain, which
Chapter 3 asks for.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone

import pandas as pd
import torch
from tqdm import tqdm

# Progress bars are for a terminal. In a log file they produce thousands of
# useless lines, so they switch themselves off when stderr is not a TTY.
_TTY = sys.stderr.isatty()

from common import (CFG, PROCESSED, banner, log, require, save_json, set_seed)

M = CFG["models"]


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"          # Apple Silicon GPU
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# --------------------------------------------------------------------------- #
def vader_labels(texts: list[str]) -> tuple[list[str], list[float]]:
    """VADER with the thresholds from the lecture: >= .05 pos, <= -.05 neg."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    an = SentimentIntensityAnalyzer()
    labels, scores = [], []
    for t in texts:
        c = an.polarity_scores(t)["compound"]
        scores.append(c)
        labels.append("positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral")
    return labels, scores


def run_classifier(name: str, texts: list[str], device: str,
                   desc: str) -> tuple[list[str], list[float], float]:
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              pipeline)

    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name)
    pipe = pipeline("text-classification", model=mdl, tokenizer=tok,
                    device=device, truncation=True, max_length=M["max_length"])
    t0 = time.time()
    labels, scores = [], []
    bs = M["batch_size"]
    for i in tqdm(range(0, len(texts), bs), desc=desc, unit="batch", leave=False,
                      disable=not _TTY):
        out = pipe(texts[i:i + bs], batch_size=bs)
        labels += [o["label"].lower() for o in out]
        scores += [float(o["score"]) for o in out]
    return labels, scores, time.time() - t0


# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed()
    banner("STEP 5 - SENTIMENT / EMOTION INFERENCE (Chapters 2 & 3)")
    df = pd.read_parquet(require(PROCESSED / "posts_ch2.parquet", "src/s04_preprocess.py"))
    device = pick_device()
    log(f"posts to score : {len(df):,}")
    log(f"device         : {device}")

    texts = df["text_transformer"].fillna("").tolist()
    timings: dict[str, float] = {}

    # ---------------------------------------------------------------- VADER --
    t0 = time.time()
    df["vader_label"], df["vader_compound"] = vader_labels(texts)
    timings["vader"] = time.time() - t0
    log(f"VADER            {timings['vader']:6.1f}s  "
        + " · ".join(f"{k} {v*100:.0f}%" for k, v in
                     df['vader_label'].value_counts(normalize=True).items()))

    # ------------------------------------------------- RoBERTa (English) ----
    lab, sc, dt = run_classifier(M["sentiment_en"], texts, device, "roberta-en")
    df["rob_label"], df["rob_score"] = lab, sc
    timings["roberta_en"] = dt
    log(f"RoBERTa (en)     {dt:6.1f}s  "
        + " · ".join(f"{k} {v*100:.0f}%" for k, v in
                     df['rob_label'].value_counts(normalize=True).items()))

    # ------------------------------------------------ XLM-R (multilingual) --
    lab, sc, dt = run_classifier(M["sentiment_multi"], texts, device, "xlm-r-multi")
    df["xlm_label"], df["xlm_score"] = lab, sc
    timings["xlmr_multi"] = dt
    log(f"XLM-R (multi)    {dt:6.1f}s  "
        + " · ".join(f"{k} {v*100:.0f}%" for k, v in
                     df['xlm_label'].value_counts(normalize=True).items()))

    # ------------------------------------------------------------- emotion --
    lab, sc, dt = run_classifier(M["emotion_en"], texts, device, "emotion")
    df["emotion_label"], df["emotion_score"] = lab, sc
    timings["emotion"] = dt
    log(f"Emotion          {dt:6.1f}s  "
        + " · ".join(f"{k} {v*100:.0f}%" for k, v in
                     df['emotion_label'].value_counts(normalize=True).head(5).items()))

    # Agreement between the two sentiment transformers is a cheap, honest signal
    # of how stable "the" sentiment of a post really is.
    agree = float((df["rob_label"] == df["xlm_label"]).mean())
    log(f"RoBERTa vs XLM-R agree on {agree*100:.1f}% of posts")

    df.to_parquet(PROCESSED / "posts_ch3.parquet", index=False)
    save_json({
        "accessed_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "n_posts": int(len(df)),
        "models": {k: M[k] for k in
                   ("sentiment_en", "sentiment_multi", "emotion_en")},
        "runtime_seconds": {k: round(v, 1) for k, v in timings.items()},
        "seconds_per_1000_posts": {
            k: round(v / len(df) * 1000, 1) for k, v in timings.items()},
        "label_distribution": {
            "vader": df["vader_label"].value_counts().to_dict(),
            "roberta_en": df["rob_label"].value_counts().to_dict(),
            "xlmr_multi": df["xlm_label"].value_counts().to_dict(),
            "emotion": df["emotion_label"].value_counts().to_dict(),
        },
        "roberta_xlmr_agreement": round(agree, 3),
    }, "ch3_inference_run")
    banner("DONE - predictions -> data/processed/posts_ch3.parquet")


if __name__ == "__main__":
    main()

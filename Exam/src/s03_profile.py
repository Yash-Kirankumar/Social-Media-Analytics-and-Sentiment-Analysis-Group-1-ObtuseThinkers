"""
STEP 3 - Data profile  (Chapter 1, Lab 1.1: "Inspect before you model")
========================================================================

Chapter 1 ends with one instruction: profile the dataset before you touch a
model. This script produces the eleven-field profile card from Lab 1.1 plus the
figures we put on slide 3 of the presentation.

The point is not to print numbers. It is to find the problems that will bite us
later, while they are still cheap to fix:

  * duplicates        -> bots, cross-posts and copy-paste campaigns (Chapter 2)
  * language mix      -> VADER will score German posts 0.00 (Chapter 2 & 3)
  * missing values    -> is it an error, or is it by design? (`parent_post_id`
                         is missing for every post that simply is not a reply)
  * engagement skew   -> a handful of posts carry most of the boosts
  * bot accounts      -> they inflate degree and PageRank (Chapter 4)
  * time coverage     -> a single short window means temporal bias (Chapter 1)

Every number printed here is written to outputs/tables/ so the report can cite
it instead of re-typing it.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import (CFG, INTERIM, PALETTE, banner, log, require, save_fig,
                    save_json, save_table, set_seed)

pd.set_option("display.width", 160)


def main() -> None:
    set_seed()
    banner("STEP 3 - DATA PROFILE (Chapter 1)")
    posts = pd.read_parquet(require(INTERIM / "posts.parquet", "src/s02_build_dataset.py"))
    users = pd.read_parquet(INTERIM / "users.parquet")
    edges = pd.read_csv(INTERIM / "edges.csv")

    posts["text_len"] = posts["text_raw"].str.len()
    posts["n_words"] = posts["text_raw"].str.split().str.len()
    posts["day"] = posts["created_at"].dt.floor("D")
    posts["engagement"] = (posts["favourites_count"].fillna(0)
                           + posts["reblogs_count"].fillna(0)
                           + posts["replies_count"].fillna(0))

    # ------------------------------------------------------------ 1. size ---
    n_posts, n_cols = posts.shape
    log(f"size                 : {n_posts:,} posts x {n_cols} columns")
    log(f"accounts             : {len(users):,}")
    log(f"time range (UTC)     : {posts['created_at'].min()}  ->  {posts['created_at'].max()}")
    span_h = (posts["created_at"].max() - posts["created_at"].min()).total_seconds() / 3600
    log(f"span                 : {span_h:.1f} hours ({span_h/24:.1f} days)")

    # --------------------------------------------------------- 2. missing ---
    miss = (posts.isna().sum().sort_values(ascending=False))
    miss = miss[miss > 0]
    miss_tbl = pd.DataFrame({
        "column": miss.index,
        "n_missing": miss.values,
        "pct": (miss.values / n_posts * 100).round(1),
    })
    # Chapter 1 insists: interpret missingness, do not just count it.
    reasons = {
        "parent_post_id": "by design - the post is not a reply",
        "parent_user_id": "by design - the post is not a reply",
        "card_domain": "by design - the post contains no link preview",
        "language": "real gap - Mastodon could not detect a language",
        "author_followers": "real gap - remote account not fully resolved",
        "author_following": "real gap - remote account not fully resolved",
        "author_statuses": "real gap - remote account not fully resolved",
        "author_created_at": "real gap - remote account not fully resolved",
    }
    miss_tbl["interpretation"] = miss_tbl["column"].map(reasons).fillna("to investigate")
    save_table(miss_tbl, "ch1_missing_values")
    log("missing values (top 5):")
    for r in miss_tbl.head(5).itertuples():
        log(f"   {r.column:<22} {r.n_missing:>6} ({r.pct:>4.1f}%)  {r.interpretation}")

    # ------------------------------------------------------ 3. duplicates ---
    dup_exact = int(posts.duplicated("text_raw", keep=False).sum())
    norm = posts["text_raw"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    dup_norm = int(norm.duplicated(keep=False).sum())
    dup_groups = (posts.assign(_n=norm).groupby("_n")["post_id"].size()
                       .sort_values(ascending=False))
    dup_groups = dup_groups[dup_groups > 1]
    # Who produces duplicates? If one account repeats the same text, that is a
    # bot or a campaign. If many accounts repeat it, that is a cross-post/quote.
    dup_authors = (posts.assign(_n=norm)[norm.duplicated(keep=False)]
                        .groupby("_n")["user_id"].nunique())
    one_author = int((dup_authors == 1).sum())
    log(f"duplicate texts      : {dup_exact:,} rows exact, {dup_norm:,} after normalising")
    log(f"  duplicate groups   : {len(dup_groups):,}  "
        f"({one_author} repeated by a single account -> bot / campaign)")

    # -------------------------------------------------------- 4. languages ---
    lang = (posts["language"].fillna("unknown").value_counts(normalize=True) * 100).round(1)
    lang_tbl = lang.reset_index()
    lang_tbl.columns = ["language", "pct_of_posts"]
    lang_tbl["n_posts"] = posts["language"].fillna("unknown").value_counts().values
    save_table(lang_tbl, "ch1_languages")
    log("languages            : " + " · ".join(f"{k} {v}%" for k, v in lang.head(6).items()))
    in_scope = CFG["preprocessing"]["language_scope"]
    pct_scope = float(posts["language"].isin(in_scope).mean() * 100)
    log(f"declared scope {in_scope} covers {pct_scope:.1f}% of posts")

    # ------------------------------------------------------------- 5. text ---
    log(f"text length (chars)  : median {posts['text_len'].median():.0f}, "
        f"p90 {posts['text_len'].quantile(.9):.0f}, max {posts['text_len'].max():.0f}")
    log(f"text length (words)  : median {posts['n_words'].median():.0f}")
    short = int((posts["text_len"] < CFG["preprocessing"]["min_chars"]).sum())
    log(f"near-empty posts     : {short:,} shorter than "
        f"{CFG['preprocessing']['min_chars']} characters")

    # ------------------------------------------------------- 6. engagement ---
    eng = posts["engagement"]
    top1 = float(eng.sort_values(ascending=False).head(max(1, len(eng)//100)).sum() / max(eng.sum(), 1) * 100)
    log(f"engagement           : median {eng.median():.0f}, mean {eng.mean():.1f}, "
        f"max {eng.max():.0f}")
    log(f"  the top 1% of posts carry {top1:.0f}% of all engagement")

    # ------------------------------------------------------------- 7. bots ---
    bot_posts = float(posts["author_is_bot"].mean() * 100)
    log(f"bot-flagged accounts : {int(users['is_bot'].sum()):,} "
        f"({users['is_bot'].mean()*100:.1f}% of accounts), "
        f"{bot_posts:.1f}% of all posts")

    # ---------------------------------------------------------- 8. network ---
    log(f"edges                : {len(edges):,} weighted "
        f"({int((edges['type']=='reply').sum()):,} reply, "
        f"{int((edges['type']=='mention').sum()):,} mention)")

    # --------------------------------------------------------- PROFILE CARD --
    card = pd.DataFrame([
        ("Dataset & source",
         f"Mastodon ({CFG['collection']['instance']}), public hashtag timelines "
         f"+ reply trees; {len(CFG['collection']['tags'])} hashtags"),
        ("Licence / terms",
         "Public API, no authentication, AGPL platform; public posts only"),
        ("Size (posts x columns)", f"{n_posts:,} x {n_cols}"),
        ("Accounts", f"{len(users):,}"),
        ("Time range (UTC)",
         f"{posts['created_at'].min():%Y-%m-%d %H:%M} -> "
         f"{posts['created_at'].max():%Y-%m-%d %H:%M}  ({span_h/24:.1f} days)"),
        ("Missing values (top 2)",
         " · ".join(f"{r.column} {r.n_missing} ({r.interpretation.split(' - ')[0]})"
                    for r in miss_tbl.head(2).itertuples())),
        ("Duplicates",
         f"{dup_norm:,} rows in {len(dup_groups):,} groups; "
         f"{one_author} groups come from one account (bot/campaign)"),
        ("Languages",
         " · ".join(f"{k} {v}%" for k, v in lang.head(5).items())),
        ("Median text length", f"{posts['text_len'].median():.0f} characters "
                               f"/ {posts['n_words'].median():.0f} words"),
        ("Engagement",
         f"median {eng.median():.0f}, top 1% of posts hold {top1:.0f}% of it"),
        ("Automation", f"{bot_posts:.1f}% of posts from bot-flagged accounts"),
        ("Network", f"{len(edges):,} weighted edges between {len(users):,} accounts"),
        ("One ethics risk",
         "Public != free to use. Posts are personal data (GDPR). Mitigation: "
         "salted pseudonyms, no handles/avatars/bios stored, aggregates only."),
        ("One bias risk",
         "Platform + API bias: one instance's federated view of ten hashtags over "
         f"{span_h/24:.1f} days. Mastodon users are not 'the public'."),
        ("Research question",
         "What do people on Mastodon say about generative AI, how do they feel, "
         "which communities form, and how far do their posts spread?"),
    ], columns=["Field", "Finding"])
    save_table(card, "ch1_profile_card")
    print()
    print(card.to_string(index=False, max_colwidth=96))

    # ------------------------------------------------------------- FIGURES --
    _fig_overview(posts, lang)
    _fig_quality(posts, miss_tbl, dup_groups)

    save_json({
        "n_posts": int(n_posts), "n_accounts": int(len(users)),
        "span_days": round(span_h / 24, 2),
        "median_text_len": float(posts["text_len"].median()),
        "pct_in_language_scope": round(pct_scope, 1),
        "duplicate_rows_normalised": dup_norm,
        "duplicate_groups": int(len(dup_groups)),
        "duplicate_groups_single_author": one_author,
        "pct_posts_from_bots": round(bot_posts, 1),
        "top1pct_engagement_share": round(top1, 1),
    }, "ch1_profile_metrics")
    banner("DONE - Chapter 1 profile")


# --------------------------------------------------------------------------- #
def _fig_overview(posts: pd.DataFrame, lang: pd.Series) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))

    per_day = posts.groupby(posts["created_at"].dt.floor("6h")).size()
    ax[0, 0].plot(per_day.index, per_day.values, color=PALETTE["accent"], lw=1.8)
    ax[0, 0].fill_between(per_day.index, per_day.values, alpha=.15, color=PALETTE["accent"])
    ax[0, 0].set_title("Posts per 6 hours", loc="left", fontweight="bold")
    ax[0, 0].tick_params(axis="x", rotation=30, labelsize=8)

    ax[0, 1].hist(posts["text_len"].clip(upper=1200), bins=45,
                  color=PALETTE["accent2"], edgecolor="white")
    ax[0, 1].axvline(posts["text_len"].median(), color=PALETTE["negative"],
                     ls="--", label=f"median {posts['text_len'].median():.0f}")
    ax[0, 1].set_title("Text length (characters, clipped at 1200)",
                       loc="left", fontweight="bold")
    ax[0, 1].legend(fontsize=8)

    top = lang.head(8)[::-1]
    ax[1, 0].barh(top.index, top.values, color=PALETTE["accent"])
    ax[1, 0].set_title("Language mix (% of posts)", loc="left", fontweight="bold")
    for i, v in enumerate(top.values):
        ax[1, 0].text(v + .4, i, f"{v}%", va="center", fontsize=8)

    eng = posts["engagement"].clip(upper=60)
    ax[1, 1].hist(eng, bins=40, color=PALETTE["positive"], edgecolor="white")
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_title("Engagement per post (log count, clipped at 60)",
                       loc="left", fontweight="bold")

    for a in ax.ravel():
        a.grid(alpha=.3, color=PALETTE["grid"])
        a.set_axisbelow(True)
    fig.suptitle("Chapter 1 - data profile of the Mastodon generative-AI dataset",
                 fontsize=13, fontweight="bold", x=.09, ha="left")
    fig.tight_layout()
    save_fig(fig, "ch1_profile_overview")
    plt.close(fig)


def _fig_quality(posts, miss_tbl, dup_groups) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))

    m = miss_tbl.head(8)[::-1]
    ax[0].barh(m["column"], m["pct"], color=PALETTE["neutral"])
    ax[0].set_title("Missing values (% of posts)", loc="left", fontweight="bold")
    ax[0].tick_params(labelsize=8)

    sizes = dup_groups.head(15)[::-1]
    if len(sizes):
        ax[1].barh(range(len(sizes)), sizes.values, color=PALETTE["negative"])
        ax[1].set_yticks(range(len(sizes)))
        ax[1].set_yticklabels([f"group {i+1}" for i in range(len(sizes))][::-1], fontsize=7)
    ax[1].set_title("Largest duplicate-text groups", loc="left", fontweight="bold")

    counts = posts["author_is_bot"].map({True: "bot-flagged", False: "human"}).value_counts()
    ax[2].bar(counts.index, counts.values,
              color=[PALETTE["negative"] if k == "bot-flagged" else PALETTE["positive"]
                     for k in counts.index])
    for i, v in enumerate(counts.values):
        ax[2].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax[2].set_title("Posts by account type", loc="left", fontweight="bold")

    for a in ax:
        a.grid(alpha=.3, axis="x", color=PALETTE["grid"])
        a.set_axisbelow(True)
    fig.suptitle("Chapter 1 - the three quality problems we have to deal with",
                 fontsize=12, fontweight="bold", x=.06, ha="left")
    fig.tight_layout()
    save_fig(fig, "ch1_quality")
    plt.close(fig)


if __name__ == "__main__":
    main()

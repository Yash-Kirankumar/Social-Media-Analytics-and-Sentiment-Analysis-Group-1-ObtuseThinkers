"""
STEP 2 - Build the tidy dataset  (Chapter 1: "one row = one post")
===================================================================

Turns the raw collection (`data/raw/statuses.jsonl`) into the four tables that
every later chapter reads:

    data/interim/posts.parquet      one row per unique POST   (Chapters 1-3)
    data/interim/events.parquet     one row per EVENT         (Chapter 5)
    data/interim/edges.csv          weighted directed edges   (Chapters 4-5)
    data/interim/users.parquet      one row per ACCOUNT       (Chapters 4-5)

Three decisions are made here, and each one is a decision a marker can argue
with - so each one is written down.

DECISION 1 - post vs. event
---------------------------
The same post can reach us several times: through three different hashtags, and
again as a reply inside somebody's thread. For *text* analysis that is one post
and must be counted once, otherwise the sentiment distribution is simply wrong.
For *diffusion* analysis every arrival is its own event with its own timestamp.
So we build both tables instead of forcing one table to do both jobs.

DECISION 2 - a reply is not a mention
-------------------------------------
Mastodon automatically prepends a mention of the parent author to every reply.
If we built mention edges naively, every reply would produce *two* edges between
the same pair - a reply edge and a phantom mention edge - and the weight of the
mention network would roughly double for conversational users. We therefore drop
the parent author from the mention list of a reply. This single line is the
difference between a believable mention network and an inflated one.

DECISION 3 - self-loops are removed
-----------------------------------
People reply to their own threads constantly (that is how a long post is written
on Mastodon). A self-loop adds degree without adding a relationship, so it is
dropped - and counted, because the count itself is a finding: it tells us how
much of the "conversation" is actually one person talking to themselves.
"""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from common import (CFG, INTERIM, RAW, banner, log, require, save_json,
                    save_table, set_seed)

C = CFG["collection"]


def load_raw() -> pd.DataFrame:
    path = require(RAW / "statuses.jsonl", "src/s01_collect.py")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    log(f"raw records read: {len(df):,}")
    return df


def main() -> None:
    set_seed()
    banner("STEP 2 - BUILD the tidy dataset")
    raw = load_raw()

    # ---------------------------------------------------------------- times --
    # Chapter 5, mistake #2: "ignoring time zones -> convert all times to UTC".
    # Mastodon serves ISO-8601 with a Z suffix; we make that explicit and keep
    # everything tz-aware so no later groupby can silently shift an hour.
    for col in ("created_at", "event_created_at", "author_created_at"):
        raw[col] = pd.to_datetime(raw[col], utc=True, errors="coerce", format="ISO8601")

    # ------------------------------------------------- analysis time window --
    # Reply trees reach back to the oldest ancestor of a thread, so a handful of
    # posts are years old. Mixing a 2023 post into a December 2026 "trend" would
    # be meaningless, and the tags themselves cover very different spans. We clip
    # everything to one declared window ending at the most recent post.
    win_days = C.get("analysis_window_days")
    if win_days:
        t_end = raw["created_at"].max()
        t_start = t_end - pd.Timedelta(days=win_days)
        before = len(raw)
        raw = raw[raw["created_at"] >= t_start].copy()
        log(f"analysis window         : {win_days} days, "
            f"{t_start:%Y-%m-%d %H:%M} -> {t_end:%Y-%m-%d %H:%M} UTC")
        log(f"  dropped outside window: {before - len(raw):,} statuses")

    # --------------------------------------------------------------- events --
    # Every arrival of every status, boosts included. Used only by Chapter 5.
    events = raw[[
        "event_id", "post_id", "actor_id", "user_id", "event_created_at",
        "is_boost", "is_reply", "parent_post_id", "parent_user_id", "source_tag",
        "source_kind",
    ]].drop_duplicates("event_id").reset_index(drop=True)

    # ---------------------------------------------------------------- posts --
    # One row per unique post. We keep the FIRST record of each post but remember
    # how many hashtags surfaced it, because "found under many tags" is itself a
    # signal (broad topics) and a quality flag (tag-stuffing spam).
    tags_per_post = raw.groupby("post_id")["source_tag"].nunique()
    raw_sorted = raw.sort_values(["post_id", "created_at"])
    posts = raw_sorted.drop_duplicates("post_id", keep="first").copy()
    posts = posts[~posts["is_boost"]].copy()          # a boost carries no new text
    posts["n_source_tags"] = posts["post_id"].map(tags_per_post)
    posts = posts.drop(columns=["event_id", "actor_id", "event_created_at", "is_boost"])
    posts = posts.reset_index(drop=True)
    log(f"unique posts            : {len(posts):,}")
    log(f"  of which replies      : {int(posts['is_reply'].sum()):,}")
    log(f"boost events (Ch.5)     : {int(events['is_boost'].sum()):,}")

    # ---------------------------------------------------------------- edges --
    edges: list[dict] = []
    known_posts = set(posts["post_id"])
    post_author = dict(zip(posts["post_id"], posts["user_id"]))

    n_self_reply = n_self_mention = 0
    n_dangling = 0

    for r in posts.itertuples(index=False):
        src = r.user_id

        # --- reply edges: A replies to B ------------------------------------ #
        if r.is_reply and r.parent_user_id:
            if r.parent_user_id == src:
                n_self_reply += 1
            else:
                edges.append({"source": src, "target": r.parent_user_id,
                              "type": "reply", "ts": r.created_at})
            if r.parent_post_id not in known_posts:
                n_dangling += 1

        # --- mention edges: A mentions B (minus the automatic reply mention) - #
        for m in (r.mentions or []):
            if r.is_reply and m == r.parent_user_id:
                continue                               # DECISION 2
            if m == src:
                n_self_mention += 1
                continue                               # DECISION 3
            edges.append({"source": src, "target": m,
                          "type": "mention", "ts": r.created_at})

    edf = pd.DataFrame(edges)
    if edf.empty:
        raise SystemExit("No edges were built - check the collection step.")

    weighted = (edf.groupby(["source", "target", "type"])
                   .agg(weight=("ts", "size"),
                        first_ts=("ts", "min"), last_ts=("ts", "max"))
                   .reset_index())
    log(f"edge events             : {len(edf):,}")
    log(f"unique weighted edges   : {len(weighted):,}")
    log(f"  reply  : {int((weighted['type'] == 'reply').sum()):,}")
    log(f"  mention: {int((weighted['type'] == 'mention').sum()):,}")
    log(f"self-replies removed    : {n_self_reply:,}  (people continuing own thread)")
    log(f"self-mentions removed   : {n_self_mention:,}")
    log(f"replies whose parent post is outside our sample: {n_dangling:,}")

    # ---------------------------------------------------------------- users --
    users = (posts.groupby("user_id")
                  .agg(n_posts=("post_id", "size"),
                       n_replies=("is_reply", "sum"),
                       is_bot=("author_is_bot", "max"),
                       followers=("author_followers", "max"),
                       following=("author_following", "max"),
                       statuses_total=("author_statuses", "max"),
                       account_created=("author_created_at", "min"),
                       first_post=("created_at", "min"),
                       last_post=("created_at", "max"),
                       total_boosts=("reblogs_count", "sum"),
                       total_favs=("favourites_count", "sum"))
                  .reset_index())
    # dominant language per account (ties -> the alphabetically first, documented)
    dom = (posts.dropna(subset=["language"])
                .groupby(["user_id", "language"]).size()
                .reset_index(name="n")
                .sort_values(["user_id", "n", "language"], ascending=[True, False, True])
                .drop_duplicates("user_id")[["user_id", "language"]]
                .rename(columns={"language": "main_language"}))
    users = users.merge(dom, on="user_id", how="left")
    log(f"accounts                : {len(users):,}")
    log(f"  flagged as bots by Mastodon: {int(users['is_bot'].sum()):,}")

    # --------------------------------------------------------------- persist --
    posts.to_parquet(INTERIM / "posts.parquet", index=False)
    events.to_parquet(INTERIM / "events.parquet", index=False)
    users.to_parquet(INTERIM / "users.parquet", index=False)
    weighted.to_csv(INTERIM / "edges.csv", index=False)
    for p in ("posts", "events", "users"):
        log(f"-> data/interim/{p}.parquet")
    log("-> data/interim/edges.csv")

    summary = {
        "raw_records": int(len(raw)),
        "unique_posts": int(len(posts)),
        "replies": int(posts["is_reply"].sum()),
        "boost_events": int(events["is_boost"].sum()),
        "accounts": int(len(users)),
        "bot_flagged_accounts": int(users["is_bot"].sum()),
        "edge_events": int(len(edf)),
        "weighted_edges": int(len(weighted)),
        "reply_edges": int((weighted["type"] == "reply").sum()),
        "mention_edges": int((weighted["type"] == "mention").sum()),
        "self_replies_removed": n_self_reply,
        "self_mentions_removed": n_self_mention,
        "replies_with_parent_outside_sample": n_dangling,
        "time_range_utc": [str(posts["created_at"].min()), str(posts["created_at"].max())],
        "languages": Counter(posts["language"].fillna("unknown")).most_common(12),
        "analysis_window_days": win_days,
        "per_tag_coverage": _tag_coverage(raw, win_days),
    }
    save_json(summary, "ch1_dataset_summary")
    if summary["per_tag_coverage"]:
        save_table(pd.DataFrame(summary["per_tag_coverage"]), "ch1_tag_coverage")
        n_trunc = sum(1 for r in summary["per_tag_coverage"]
                      if r["coverage"].startswith("truncated"))
        log(f"hashtag coverage        : {len(summary['per_tag_coverage']) - n_trunc} "
            f"complete, {n_trunc} truncated by the paging budget")
    banner("DONE - tidy dataset built")


def _tag_coverage(raw: pd.DataFrame, win_days) -> list[dict]:
    """How far back does each hashtag actually reach inside the window?

    A tag is 'complete' when our paging budget did NOT run out before the window
    started - i.e. we hold every post that carried that tag in the window. A busy
    tag is 'truncated': we hold only its most recent slice, so the early part of
    the window under-represents it. This is API bias (Chapter 1) and the table
    is the evidence for it.
    """
    tl = raw[raw["source_kind"] == "timeline"]
    if tl.empty:
        return []
    t_end = raw["created_at"].max()
    t_start = t_end - pd.Timedelta(days=win_days) if win_days else raw["created_at"].min()
    out = []
    for tag, g in tl.groupby("source_tag"):
        oldest = g["created_at"].min()
        reaches = (t_end - oldest).total_seconds() / 86400
        out.append({
            "hashtag": tag,
            "posts_in_window": int(len(g)),
            "oldest_post_utc": str(oldest)[:16],
            "days_reached_back": round(reaches, 1),
            "coverage": "complete" if oldest <= t_start + pd.Timedelta(hours=6)
                        else "truncated (paging budget reached)",
        })
    return sorted(out, key=lambda r: -r["days_reached_back"])

if __name__ == "__main__":
    main()

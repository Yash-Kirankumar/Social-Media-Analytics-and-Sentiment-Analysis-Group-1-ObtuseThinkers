"""
STEP 1 - Data collection  (Chapter 1: "From platform to dataset")
=================================================================

What this script does
---------------------
Collects public posts about generative AI from Mastodon and writes them to
`data/raw/statuses.jsonl`, one JSON object per line.

Why Mastodon
------------
The brief allows "public APIs (Reddit, Mastodon, Bluesky) or open datasets".
Mastodon was chosen for four concrete reasons:

  1. LICENCE / TERMS - Mastodon is AGPL-licensed open-source software. The REST
     endpoints used here are public, documented, and explicitly meant to be read
     without authentication. We are not circumventing a paywall or a login.
  2. REPLY STRUCTURE - every status carries `in_reply_to_id` and
     `in_reply_to_account_id`, and `/statuses/:id/context` returns the full reply
     tree. Chapter 5 needs exactly this: a parent pointer per event. Without it a
     cascade tree has to be *guessed* from timestamps, which the lecture calls out
     as "inferred paths as facts".
  3. REAL QUALITY PROBLEMS - the timeline is full of automated news accounts,
     cross-posted duplicates, link-only posts and five+ languages. The brief asks
     for "real quality problems"; we did not have to manufacture any.
  4. MULTILINGUAL - Mastodon is strong in Germany and the EU, so the data is
     genuinely code-switched. That lets us show the Chapter 3 language strategies
     on real posts instead of talking about them.

Rejected alternatives: Reddit's unauthenticated JSON API now answers HTTP 403;
Bluesky's public AppView was unreachable from our network. Both are documented
here so the choice is auditable rather than arbitrary.

PRIVACY BY DESIGN - read this before anything else
--------------------------------------------------
This script never writes an account handle to disk. Minimisation happens at the
moment of collection, not as a clean-up afterwards:

  * only `visibility == "public"` posts are kept
  * posts the author flagged `sensitive` are dropped entirely
  * every account id becomes a salted-SHA256 pseudonym (u + 8 hex chars)
  * display names, avatars, biographies and profile links are never stored
  * the salt lives in `data/.pseudonym_salt`, which is git-ignored

Consequence: the dataset that ships with this project cannot be reversed to real
accounts by anyone who does not hold the salt file - including us, once it is
deleted. That is what GDPR Art. 4(5) means by pseudonymisation, and it is why the
`data/` folder is safe to hand in.

Collection strategy (two passes)
--------------------------------
PASS A - breadth. Page backwards through the public timeline of each hashtag in
`config.yaml`. This gives the volume, the time range and the language mix, but it
is dominated by broadcast posts: few of them are conversations.

PASS B - depth. Take the posts from pass A that actually have replies, richest
first, and pull their reply tree with `/context`. This is what turns a pile of
posts into a *network* (Chapter 4) and into *cascades with parent pointers*
(Chapter 5). The call budget is capped in config so the run stays polite.

Usage
-----
    python src/s01_collect.py              # normal run
    python src/s01_collect.py --resume     # keep what is already on disk
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html import unescape

from common import CFG, RAW, Pseudonymiser, banner, log, save_json, set_seed

C = CFG["collection"]
E = CFG["ethics"]
BASE = C["instance"].rstrip("/")
HEADERS = {"User-Agent": C["user_agent"], "Accept": "application/json"}

OUT_PATH = RAW / "statuses.jsonl"
MANIFEST = RAW / "collection_manifest.json"


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def api_get(path: str, params: dict | None = None, retries: int = 3):
    """GET a Mastodon endpoint. Polite: one call at a time, backs off on 429."""
    url = f"{BASE}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=40) as fh:
                return json.load(fh)
        except urllib.error.HTTPError as exc:
            if exc.code == 429:                       # rate limited -> wait
                wait = 30 * (attempt + 1)
                log(f"HTTP 429, sleeping {wait}s")
                time.sleep(wait)
                continue
            if exc.code in (404, 401, 403):           # gone / private -> skip
                return None
            time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None



# --------------------------------------------------------------------------- #
# Text sanitisation - runs BEFORE anything is written to disk
# --------------------------------------------------------------------------- #
# Mastodon returns the post body as HTML, and that HTML embeds real handles:
#     <span class="h-card"><a href="https://chaos.social/@someone"
#          class="u-url mention">@<span>someone</span></a></span>
# If we stored the HTML as-is, our "no handle ever reaches disk" claim would be
# false. So the body is converted to plain text here, and while we do that:
#   * every mentioned handle is replaced by that account's pseudonym
#   * every URL is reduced to its scheme + domain, so a link can never carry a
#     profile path, a tracking parameter or a username in its query string
#   * <br> and </p> become newlines so sentence structure survives
# Emojis, capitals and punctuation are deliberately LEFT ALONE: Chapter 2 shows
# that deleting them here would destroy the sentiment signal before we even start.
# --------------------------------------------------------------------------- #
_TAG_RE = re.compile(r"<[^>]+>")
# Two patterns: full URLs, and the bare "domain.tld/path" form that is left over
# once Mastodon's <span class="invisible">https://</span> wrapper is stripped.
_URL_RE = re.compile(r"""https?://[^\s<>"']+""")
_BARE_URL_RE = re.compile(          # (?<!...) stops it re-matching an already
    r"""(?<![/\w.@])((?:[a-z0-9-]+\.)+[a-z]{2,})(/[^\s<>"']*)""",  # shortened URL
    re.IGNORECASE,
)


def _shorten_url(match: "re.Match") -> str:
    dom = _domain(match.group(0))
    return f"https://{dom}/..." if dom else "https://link/..."


def _shorten_bare(match: "re.Match") -> str:
    return f"https://{match.group(1).lower()}/..."


def html_to_text(html: str, handle_map: dict[str, str]) -> str:
    """HTML body -> plain text with pseudonymised handles and domain-only URLs."""
    if not html:
        return ""
    txt = html
    txt = re.sub(r"(?i)<br\s*/?>", "\n", txt)
    txt = re.sub(r"(?i)</p\s*>", "\n\n", txt)
    txt = _TAG_RE.sub("", txt)                       # drop remaining markup
    txt = unescape(txt)                              # &amp; -> &  (Chapter 2)

    # Replace handles longest-first so "@alice@example.org" is matched before
    # the bare "@alice" that is a prefix of it.
    for handle in sorted(handle_map, key=len, reverse=True):
        if not handle:
            continue
        txt = re.sub(rf"@{re.escape(handle)}\b", f"@{handle_map[handle]}",
                     txt, flags=re.IGNORECASE)

    txt = _URL_RE.sub(_shorten_url, txt)             # keep the domain, drop the path
    txt = _BARE_URL_RE.sub(_shorten_bare, txt)       # ... and the scheme-less form
    txt = scrub_identifiers(txt)                     # catch-all, see below
    txt = re.sub(r"[ \t\u00a0]+", " ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()


# --------------------------------------------------------------------------- #
# Catch-all scrubber
# --------------------------------------------------------------------------- #
# The handle map above only covers accounts Mastodon RESOLVED into mention
# entities. People also type handles as plain text - "@arstechnica", a handle on
# another platform, or a mention the instance failed to resolve. Those carry no
# account id, so they can never become a network edge, but they do still name
# somebody. They are therefore replaced with a neutral @user token: no
# analytical loss, and the claim "no handle reaches disk" stays true.
#
# E-mail addresses get the same treatment, one step earlier, so that scrubbing
# "@domain" cannot leave a dangling local part behind.
# Order matters: the full "@name@instance" form is scrubbed first, otherwise the
# e-mail pattern would eat "name@instance" and leave a dangling "@" behind.
_FEDI_HANDLE_RE = re.compile(r"@[A-Za-z0-9_]{2,}@[A-Za-z0-9_.-]+\.[A-Za-z]{2,}")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PSEUDONYM_RE = re.compile(r"^u[0-9a-f]{8}$")
_BARE_HANDLE_RE = re.compile(r"@([A-Za-z0-9_]{2,})")


def _scrub_bare(m: "re.Match") -> str:
    return m.group(0) if _PSEUDONYM_RE.match(m.group(1)) else "@user"


def scrub_identifiers(text: str) -> str:
    """Replace e-mail addresses and any surviving handle with neutral tokens."""
    text = _FEDI_HANDLE_RE.sub("@user", text)
    text = _EMAIL_RE.sub("[EMAIL]", text)
    return _BARE_HANDLE_RE.sub(_scrub_bare, text)

# --------------------------------------------------------------------------- #
# Minimisation: the ONLY place where an API object becomes a stored record
# --------------------------------------------------------------------------- #
def minimise(status: dict, pseudo: Pseudonymiser, source_tag: str, source_kind: str):
    """Keep the ~20 fields the six chapters actually need. Drop everything else."""
    if status is None:
        return None
    if E["public_only"] and status.get("visibility") != "public":
        return None
    if E["drop_sensitive_flagged"] and status.get("sensitive"):
        return None

    # A boost ("reblog") carries no new text. Chapter 2 says: keep it for
    # diffusion, do not count its text twice. We therefore record the boost as an
    # event pointing at the original, and store the ORIGINAL's text once.
    is_boost = status.get("reblog") is not None
    core = status["reblog"] if is_boost else status

    acct = status.get("account") or {}
    core_acct = core.get("account") or {}

    # handle -> pseudonym, for every account named in this post
    handle_map: dict[str, str] = {}
    for m in core.get("mentions", []):
        ps = pseudo(f"acct:{m['id']}")
        for key in (m.get("acct"), m.get("username")):
            if key:
                handle_map[key] = ps
    if core_acct.get("acct"):
        handle_map[core_acct["acct"]] = pseudo(f"acct:{core_acct['id']}")

    return {
        # --- identity (all pseudonymised) ---------------------------------- #
        "post_id": pseudo(f"status:{core['id']}"),
        "event_id": pseudo(f"status:{status['id']}"),
        "user_id": pseudo(f"acct:{core_acct.get('id')}"),
        "actor_id": pseudo(f"acct:{acct.get('id')}"),      # who boosted/posted
        "parent_post_id": pseudo(f"status:{core['in_reply_to_id']}")
        if core.get("in_reply_to_id")
        else None,
        "parent_user_id": pseudo(f"acct:{core['in_reply_to_account_id']}")
        if core.get("in_reply_to_account_id")
        else None,
        # --- content -------------------------------------------------------- #
        "text_raw": html_to_text(core.get("content", ""), handle_map),
        "spoiler_text": html_to_text(core.get("spoiler_text", ""), handle_map),
        "language": core.get("language"),
        # --- metadata ------------------------------------------------------- #
        "created_at": core.get("created_at"),
        "event_created_at": status.get("created_at"),
        "is_boost": is_boost,
        "is_reply": core.get("in_reply_to_id") is not None,
        # --- engagement ------------------------------------------------------ #
        "replies_count": core.get("replies_count", 0),
        "reblogs_count": core.get("reblogs_count", 0),
        "favourites_count": core.get("favourites_count", 0),
        # --- network raw material -------------------------------------------- #
        "mentions": [pseudo(f"acct:{m['id']}") for m in core.get("mentions", [])],
        "tags": [t["name"].lower() for t in core.get("tags", [])],
        "n_media": len(core.get("media_attachments") or []),
        "card_domain": _domain(((core.get("card") or {}).get("url")) or ""),
        # --- account context (no names, no bios, no avatars) ------------------ #
        "author_is_bot": bool(core_acct.get("bot")),
        "author_followers": core_acct.get("followers_count"),
        "author_following": core_acct.get("following_count"),
        "author_statuses": core_acct.get("statuses_count"),
        "author_created_at": core_acct.get("created_at"),
        # --- provenance -------------------------------------------------------#
        "source_tag": source_tag,
        "source_kind": source_kind,            # "timeline" or "context"
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }


def _domain(url: str) -> str | None:
    try:
        host = urllib.parse.urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else (host or None)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Pass A - breadth
# --------------------------------------------------------------------------- #
def collect_timelines(pseudo, seen: set, writer) -> dict:
    stats = {}
    for tag in C["tags"]:
        kept = 0
        max_id = None
        for page in range(C["pages_per_tag"]):
            params = {"limit": 40}
            if max_id:
                params["max_id"] = max_id
            batch = api_get(f"/api/v1/timelines/tag/{tag}", params)
            if not batch:
                break
            max_id = batch[-1]["id"]
            for st in batch:
                rec = minimise(st, pseudo, tag, "timeline")
                if rec is None or rec["event_id"] in seen:
                    continue
                seen.add(rec["event_id"])
                writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept += 1
            time.sleep(C["sleep_seconds"])
        stats[tag] = kept
        log(f"#{tag:<20} {kept:>5} new statuses")
    return stats


# --------------------------------------------------------------------------- #
# Pass B - depth
# --------------------------------------------------------------------------- #
def collect_contexts(pseudo, seen: set, writer, candidates: list) -> int:
    """`candidates` = (replies_count, raw_status_id, tag), richest thread first."""
    candidates.sort(key=lambda x: -x[0])
    budget = C["max_context_calls"]
    added = 0
    for i, (n_rep, raw_id, tag) in enumerate(candidates[:budget]):
        ctx = api_get(f"/api/v1/statuses/{raw_id}/context")
        time.sleep(C["sleep_seconds"])
        if not ctx:
            continue
        for st in (ctx.get("ancestors") or []) + (ctx.get("descendants") or []):
            rec = minimise(st, pseudo, tag, "context")
            if rec is None or rec["event_id"] in seen:
                continue
            seen.add(rec["event_id"])
            writer.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added += 1
        if (i + 1) % 100 == 0:
            log(f"context {i + 1}/{min(budget, len(candidates))} -> +{added} replies")
    return added


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true",
                    help="append to an existing statuses.jsonl instead of overwriting")
    args = ap.parse_args()

    set_seed()
    banner("STEP 1 - COLLECT public Mastodon posts about generative AI")
    log(f"instance        : {BASE}")
    log(f"hashtags        : {', '.join('#' + t for t in C['tags'])}")
    log(f"pages per tag   : {C['pages_per_tag']} x 40 statuses")
    log("ethics          : public only, no sensitive-flagged, salted pseudonyms")

    pseudo = Pseudonymiser()
    seen: set[str] = set()
    mode = "a" if (args.resume and OUT_PATH.exists()) else "w"
    if mode == "a":
        with open(OUT_PATH, encoding="utf-8") as fh:
            for line in fh:
                try:
                    seen.add(json.loads(line)["event_id"])
                except Exception:
                    pass
        log(f"resuming with {len(seen)} statuses already on disk")

    t0 = time.time()
    with open(OUT_PATH, mode, encoding="utf-8") as writer:
        banner("PASS A - breadth: public hashtag timelines")
        per_tag = collect_timelines(pseudo, seen, writer)

        # Re-read what we just wrote to find the threads worth expanding. We need
        # the RAW ids for the /context call, so we re-walk the timelines cheaply
        # using the one page we cached -> instead, collect candidates inline.
        banner("PASS B - depth: reply trees of the busiest threads")
        candidates = _candidate_threads()
        log(f"{len(candidates)} threads have at least one reply; "
            f"expanding up to {C['max_context_calls']}")
        n_replies = collect_contexts(pseudo, seen, writer, candidates)
        log(f"+{n_replies} reply statuses added")

    manifest = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "instance": BASE,
        "endpoints": ["/api/v1/timelines/tag/:tag", "/api/v1/statuses/:id/context"],
        "authentication": "none (public endpoints)",
        "hashtags": C["tags"],
        "pages_per_tag": C["pages_per_tag"],
        "statuses_per_page": 40,
        "context_call_budget": C["max_context_calls"],
        "statuses_written": len(seen),
        "per_tag_timeline_counts": per_tag,
        "context_statuses_added": n_replies,
        "runtime_seconds": round(time.time() - t0, 1),
        "ethics": {
            "public_only": E["public_only"],
            "sensitive_flagged_dropped": E["drop_sensitive_flagged"],
            "pseudonymisation": "salted SHA-256, 8 hex chars, salt not in repo",
            "fields_deliberately_not_stored": [
                "display_name", "username", "acct", "avatar", "header",
                "profile note/bio", "profile fields", "status URL", "status URI",
                "raw content HTML", "full link paths (domain kept, path dropped)",
                "unresolved handles typed as plain text (replaced with @user)",
                "e-mail addresses (replaced with [EMAIL])",
            ],
        },
    }
    save_json(manifest, "ch1_collection_manifest")
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    banner(f"DONE - {len(seen)} statuses -> {OUT_PATH}")


# --------------------------------------------------------------------------- #
_CANDIDATE_CACHE: list = []


def _candidate_threads() -> list:
    """Collected during pass A by `collect_timelines` via the module-level cache."""
    return _CANDIDATE_CACHE


# monkey-free approach: wrap minimise so pass A records thread candidates
_orig_minimise = minimise


def minimise(status, pseudo, source_tag, source_kind):      # noqa: F811
    rec = _orig_minimise(status, pseudo, source_tag, source_kind)
    if (
        rec is not None
        and source_kind == "timeline"
        and status.get("replies_count", 0) > 0
        and not status.get("reblog")
    ):
        _CANDIDATE_CACHE.append((status["replies_count"], status["id"], source_tag))
    return rec


if __name__ == "__main__":
    main()

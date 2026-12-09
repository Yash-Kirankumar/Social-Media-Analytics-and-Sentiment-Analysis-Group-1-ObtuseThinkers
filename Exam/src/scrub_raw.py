"""
Applies s01's catch-all identifier scrubber to an existing raw snapshot.

Why this file exists: the scrubber was added to s01_collect.py after a privacy
audit found 278 handles that Mastodon had NOT resolved into mention entities
and that the handle map therefore missed. Re-collecting would produce a
different time window, so instead the fixed function is applied to the snapshot
we already have. The operation is idempotent - running it twice changes nothing
- and it only ever replaces identifiers with neutral tokens.
"""
from __future__ import annotations

import json
import shutil

from common import RAW, banner, log
from s01_collect import scrub_identifiers


def main() -> None:
    banner("SCRUB - apply the catch-all identifier scrubber to the raw snapshot")
    src = RAW / "statuses.jsonl"
    bak = RAW / "statuses.pre_scrub.jsonl"
    tmp = RAW / "statuses.scrubbed.jsonl"

    if not bak.exists():
        shutil.copy2(src, bak)
        log(f"backup -> {bak.name}")

    changed = n = 0
    with open(bak, encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            hit = False
            for fld in ("text_raw", "spoiler_text"):
                before = r.get(fld) or ""
                after = scrub_identifiers(before)
                if after != before:
                    r[fld] = after
                    hit = True
            changed += hit
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    tmp.replace(src)
    bak.unlink()                       # the backup still holds handles - delete it
    log(f"records processed : {n:,}")
    log(f"records changed   : {changed:,}")
    log("backup deleted (it still contained unscrubbed handles)")
    banner("DONE")


if __name__ == "__main__":
    main()

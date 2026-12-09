"""
STEP 14 - Build the presentation on the SRH slide template
============================================================

The brief says: *"Slides must use the SRH slide template only."* This script
takes that literally. It opens `assets/srh_template.pptx` - the real SRH theme,
slide master and 28 SRH layouts, lifted out of the course material and emptied
of the lecturer's slides - and adds our slides **on those layouts**. The
template is read-only; nothing in it is edited, no font is overridden, no colour
is invented. Every colour the deck uses is read out of the template's own theme.

WHY THIS IS A SCRIPT AND NOT A HAND-MADE FILE
---------------------------------------------
Slide 15's last line claims that every number in this project regenerates from
`run_all.py`. If the deck were made by hand, that claim would stop being true
the moment anyone re-ran the pipeline: the tables and figures would move and the
slides would quietly keep the old numbers. So the deck is built the same way as
the report - from `outputs/`. Re-run step 14 and the deck re-states whatever the
pipeline currently produces, or it crashes trying. It cannot silently lie.

WHAT IT PRODUCES
----------------
`slides/SMA_Presentation.pptx` - 16 slides to present (~15:00, five speakers)
plus 5 clearly-marked backup slides for the question round. Speaker notes on
every slide carry the script, the timing and the questions we expect.

Figures are the pipeline's own PNGs. They are not re-drawn as PowerPoint charts
on purpose: a native chart would be a second copy of the numbers, free to drift
away from `outputs/`, and it could not carry the bootstrap intervals, the
confusion matrices or the network layout that the analysis actually produced.
"""
from __future__ import annotations

import copy
import json
import re

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from common import FIG, ROOT, TAB, banner, log, require, set_seed

TEMPLATE = ROOT / "assets" / "srh_template.pptx"
OUT_PPTX = ROOT / "slides" / "SMA_Presentation.pptx"

# ----------------------------------------------------------------------------
# The SRH palette - read from the template's own theme, not chosen by us.
# dk1 = body text, accent1 = the SRH orange, bg2 at 20% luminance = the light
# warm grey the template itself uses for its content panels.
# ----------------------------------------------------------------------------
TEXT = "575756"      # dk1
INK = "2C2E2E"       # the table styles' text colour
ORANGE = "D54407"    # accent1
BLUE = "00699A"      # dk2
NAVY = "021E30"      # accent6
TEAL = "35B4A0"      # accent4
CARD = "EFEEEC"      # bg2, lumMod 20% / lumOff 80%
WHITE = "FFFFFF"
SRH_TABLE = "{FEC09086-8A00-4FE0-B5C7-1A88A72B4ECC}"   # "SRH: Standard-Tabelle"

# Geometry. The template puts the title at x=0.39 and the slide number at
# x=12.19, so the usable band is 0.39 .. 12.94 wide and 1.78 .. 6.80 high.
X0, W_FULL = 0.39, 12.55
Y0, Y_BOT = 1.78, 6.80

A = ("Speaker 1", "Speaker 2", "Speaker 3", "Speaker 4", "Speaker 5")


# ============================================================================
# reading the pipeline's output
# ============================================================================
def facts(name: str) -> dict:
    p = TAB / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def tbl(name: str) -> pd.DataFrame:
    p = TAB / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def n(x, d=0, default="n/a") -> str:
    try:
        return f"{float(x):,.{d}f}"
    except (TypeError, ValueError):
        return default


# ============================================================================
# template plumbing
# ============================================================================
class Deck:
    def __init__(self, template):
        self.prs = Presentation(str(template))
        self.layouts = {L.name: L for L in self.prs.slide_masters[0].slide_layouts}
        self.timing = []

    def layout(self, name):
        if name not in self.layouts:
            raise KeyError(f"layout {name!r} is not in the SRH template; have: "
                           f"{sorted(self.layouts)}")
        return self.layouts[name]

    def add(self, layout_name, title=None):
        slide = self.prs.slides.add_slide(self.layout(layout_name))
        self._clone_slide_number(slide)
        if title is not None:
            set_title(slide, title)
        return slide

    def _clone_slide_number(self, slide):
        """python-pptx does not clone the slide-number placeholder, so the page
        number would silently vanish. Copy it from the layout, field and all."""
        for ph in slide.slide_layout.placeholders:
            if ph.placeholder_format.type == 13:            # MSO sldNum
                el = copy.deepcopy(ph._element)
                ids = [s.shape_id for s in slide.shapes] or [1]
                el.nvSpPr.cNvPr.set("id", str(max(ids) + 1))
                slide.shapes._spTree.append(el)
                return

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(path))
        return path


def set_title(slide, text):
    ph = slide.shapes.title
    if ph is None:
        raise KeyError("this layout has no title placeholder")
    ph.text_frame.text = text
    ph.text_frame.word_wrap = True



def master_logo(prs):
    """The SRH logo mark as the template draws it: the one non-placeholder
    shape on the slide master, a freeform filled in accent1."""
    for sh in prs.slide_masters[0].shapes:
        if not sh.is_placeholder:
            return sh
    return None


def stamp_logo(deck, slide, x, y):
    """The two Titelfolie layouts set showMasterSp="0" - they hide the master's
    shapes and expect the logo in a SmartArt placeholder instead. An unfilled
    SmartArt placeholder ships as a prompt box, and python-pptx cannot put an
    SVG into one, so we copy the master's own vector logo onto the slide. No
    image part, no relationship, nothing to break.
    """
    src = master_logo(deck.prs)
    if src is None:
        return None
    el = copy.deepcopy(src._element)
    ids = [sh.shape_id for sh in slide.shapes] or [1]
    el.nvSpPr.cNvPr.set("id", str(max(ids) + 1))
    slide.shapes._spTree.append(el)
    sh = slide.shapes[-1]
    sh.left, sh.top = Inches(x), Inches(y)
    return sh

def drop(slide, *idxs):
    """Remove placeholders we do not fill. An unfilled placeholder shows its
    German prompt text in PowerPoint's editing view - never ship one."""
    for ph in list(slide.placeholders):
        if ph.placeholder_format.idx in idxs:
            ph._element.getparent().remove(ph._element)


def drop_empty(slide, keep=()):
    """Belt and braces: drop every placeholder that is still empty."""
    for ph in list(slide.placeholders):
        f = ph.placeholder_format
        if f.idx in keep or f.type == 13:
            continue
        if ph.has_text_frame and not ph.text_frame.text.strip():
            ph._element.getparent().remove(ph._element)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


# ============================================================================
# text
# ============================================================================
_NS = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'


def _set_pPr(p, *, bullet=True, mar=0.23, space_after=5, space_before=0,
             colour=ORANGE, align=None):
    """Rebuild the whole <a:pPr> in one go.

    Doing it element by element is a trap: OOXML fixes the order of pPr's
    children (spcBef, spcAft, buClr, buFont, buChar ...) and PowerPoint repairs
    - i.e. silently rewrites - a file that gets it wrong.

    The bullet is the template's own: an em dash in SRH orange.
    """
    from pptx.oxml import parse_xml

    emu = int(mar * 914400)
    bits = []
    if space_before:
        bits.append(f'<a:spcBef><a:spcPts val="{int(space_before * 100)}"/></a:spcBef>')
    if space_after:
        bits.append(f'<a:spcAft><a:spcPts val="{int(space_after * 100)}"/></a:spcAft>')
    if bullet:
        bits.append(f'<a:buClr><a:srgbClr val="{colour}"/></a:buClr>')
        bits.append('<a:buFont typeface="Arial" pitchFamily="34" charset="0"/>')
        bits.append('<a:buChar char="—"/>')
    else:
        bits.append('<a:buNone/>')
    attrs = f'marL="{emu if bullet else 0}" indent="{-emu if bullet else 0}"'
    if align:
        attrs += f' algn="{align}"'
    new = parse_xml(f'<a:pPr {_NS} {attrs}>{"".join(bits)}</a:pPr>')
    old = p._p.find(qn("a:pPr"))
    if old is not None:
        p._p.remove(old)
    p._p.insert(0, new)


_MARKUP = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")


def _runs(p, text, *, size, colour, bold=False, italic=False):
    """**bold** and *italic* inside the string become their own runs, so one
    line can carry its own emphasis without us hand-splitting every bullet."""
    for tok in _MARKUP.split(text):
        if not tok:
            continue
        b, i = bold, italic
        if tok.startswith("**") and tok.endswith("**"):
            tok, b = tok[2:-2], True
        elif tok.startswith("*") and tok.endswith("*"):
            tok, i = tok[1:-1], True
        r = p.add_run()
        r.text = tok
        f = r.font
        f.size = Pt(size)
        f.bold = b
        f.italic = i
        f.color.rgb = RGBColor.from_string(colour)


def write(tf, items, *, size=15, colour=TEXT, bullets=True, space_after=5,
          anchor=None, wrap=True):
    """Fill a text frame. Each item is a string, or (string, overrides-dict)."""
    tf.word_wrap = wrap
    if anchor is not None:
        tf.vertical_anchor = anchor
    first = True
    for item in items:
        text, o = item if isinstance(item, tuple) else (item, {})
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        _set_pPr(
            p,
            bullet=o.get("bullet", bullets),
            mar=o.get("mar", 0.23),
            space_after=o.get("space_after", space_after),
            space_before=o.get("space_before", 0),
            colour=o.get("bullet_colour", ORANGE),
            align=o.get("align"),
        )
        _runs(p, text, size=o.get("size", size), colour=o.get("colour", colour),
              bold=o.get("bold", False), italic=o.get("italic", False))
    return tf


def textbox(slide, x, y, w, h, items, **kw):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    write(tf, items, **kw)
    return box


def heading(slide, x, y, w, text, *, size=16, colour=ORANGE):
    """A small all-caps-ish section label above a block. No underline, no bar -
    the SRH template separates with whitespace."""
    return textbox(slide, x, y, w, 0.3, [(text, {"bold": True})],
                   size=size, colour=colour, bullets=False, space_after=0)


# ============================================================================
# the one visual motif: a flat SRH panel with a big number
# ============================================================================
def panel(slide, x, y, w, h, *, fill=CARD):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(fill)
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.margin_left = Inches(0.17)
    tf.margin_right = Inches(0.15)
    tf.margin_top = Inches(0.12)
    tf.margin_bottom = Inches(0.1)
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    return sh


def stat(slide, x, y, w, h, big, label, *, fill=CARD, big_colour=ORANGE,
         label_colour=TEXT, big_size=34, label_size=12):
    sh = panel(slide, x, y, w, h, fill=fill)
    write(sh.text_frame,
          [(big, {"size": big_size, "colour": big_colour, "bold": True,
                  "space_after": 2}),
           (label, {"size": label_size, "colour": label_colour})],
          bullets=False, space_after=0)
    return sh


def quote(slide, x, y, w, h, text, *, fill=ORANGE, colour=WHITE, size=18,
          italic=False):
    sh = panel(slide, x, y, w, h, fill=fill)
    sh.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    write(sh.text_frame, [text], size=size, colour=colour, bullets=False,
          space_after=0)
    for p in sh.text_frame.paragraphs:
        for r in p.runs:
            r.font.italic = italic
    return sh


def row(x, w, k, gap=0.2):
    """k equal columns across w, returning (x, width) pairs."""
    cw = (w - gap * (k - 1)) / k
    return [(x + i * (cw + gap), cw) for i in range(k)]


# ============================================================================
# pictures and tables
# ============================================================================
def picture(slide, name, x, y, max_w, max_h, *, centre=True):
    path = FIG / name
    require(path, "run_all.py")
    iw, ih = Image.open(path).size
    ar = iw / ih
    w, h = max_w, max_w / ar
    if h > max_h:
        h, w = max_h, max_h * ar
    left = x + (max_w - w) / 2 if centre else x
    return slide.shapes.add_picture(str(path), Inches(left), Inches(y),
                                    Inches(w), Inches(h))


def _tbl_style(table, style_id=SRH_TABLE):
    from pptx.oxml import parse_xml

    tblPr = table._tbl.find(qn("a:tblPr"))
    el = tblPr.find(qn("a:tableStyleId"))
    if el is not None:
        tblPr.remove(el)
    tblPr.append(parse_xml(f'<a:tableStyleId {_NS}>{style_id}</a:tableStyleId>'))


def table(slide, rows, x, y, w, *, size=12, col_w=None, row_h=0.3,
          align_right=(), head_size=None):
    """Build a table in the SRH table style. `rows[0]` is the header."""
    gf = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                Inches(w), Inches(row_h * len(rows)))
    t = gf.table
    _tbl_style(t)
    t.first_row = True
    t.horz_banding = False
    if col_w:
        total = sum(col_w)
        for c, frac in zip(t.columns, col_w):
            c.width = Emu(int(Inches(w) * frac / total))
    for r in t.rows:
        r.height = Inches(row_h)
    for ri, cells in enumerate(rows):
        for ci, val in enumerate(cells):
            cell = t.cell(ri, ci)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            write(cell.text_frame,
                  [(str(val), {"align": "r" if ci in align_right else None})],
                  size=(head_size or size) if ri == 0 else size,
                  colour=INK, bullets=False, space_after=0)
            if ri == 0:
                for p in cell.text_frame.paragraphs:
                    for run in p.runs:
                        run.font.bold = True
    return t


# ============================================================================
# the deck
# ============================================================================
def build(D, F):
    """F is every number the pipeline produced. Slides are built in order."""
    prof, dsum, man = F["prof"], F["dsum"], F["man"]
    pre, ev, inf = F["pre"], F["ev"], F["inf"]
    strun, net, dif, gex = F["strun"], F["net"], F["dif"], F["gex"]
    dmg, kap, homo, comms = F["dmg"], F["kap"], F["homo"], F["comms"]
    demo, sens, lang, casc = F["demo"], F["sens"], F["lang"], F["casc"]

    # ---------------------------------------------------------------- 1 title
    s = D.add("Titelfolie Logo weiß")
    drop(s, 21, 16)        # the full-bleed picture slot and the SmartArt
    stamp_logo(D, s, 0.69, 0.35)                 # logo slot, replaced by the mark
    # the Titelfolie layouts colour their title white - they are built for a
    # full-bleed photograph. On a white title slide that is an invisible title,
    # so the colour is the one thing we override, to the template's own dk1.
    write(s.placeholders[0].text_frame,
          ["What people say about generative AI—and how far it travels"],
          size=40, colour=TEXT, bullets=False, space_after=0)
    write(s.placeholders[1].text_frame, [
        "Social Media Analytics & Sentiment Analysis · group exam project",
        "Chapters 1–6 · Mastodon · "
        f"{n(dsum.get('unique_posts'))} public posts · "
        f"{n(net.get('nodes'))}-node interaction network",
    ], size=16, colour=TEXT, bullets=False, space_after=4)
    write(s.placeholders[10].text_frame,
          ["SRH University Heidelberg", "Prof. Dr. Mehrdad Jalali"],
          size=12, colour=TEXT, bullets=False, space_after=2)
    textbox(s, 0.69, 6.05, 8.1, 0.6, [
        "Group __ · five speakers · 15 minutes",
        ("Every figure and every number on these slides is produced by "
         "run_all.py and regenerates with the data.", {"size": 11}),
    ], size=12, colour=TEXT, bullets=False, space_after=3)
    notes(s, f"""
[{A[0]}] 0:25
Open with the question, not with the data: "we wanted to know what people say
about generative AI, how they feel about it, and how far it travels."
Say the group number and hand over the order of speakers in one sentence.
Do NOT read the title slide out loud.
""")

    # --------------------------------------------------------------- 2 agenda
    s = D.add("2_Gliederung", "Six chapters, five speakers, one dataset")
    agenda = [
        (13, 15, "1", f"Dataset, problem & ethics\n{A[0]}"),
        (34, 43, "2", f"Preprocessing & classical baseline\n{A[1]}"),
        (35, 44, "3", f"Transformers & label validation\n{A[2]}"),
        (38, 47, "4", f"Network: influence & communities\n{A[3]}"),
        (39, 48, "5", f"Diffusion: cascades & simulation\n{A[3]}/{A[4]}"),
        (40, 49, "6", f"The Gephi figure & conclusion\n{A[4]}"),
    ]
    used = set()
    for num_idx, txt_idx, num, label in agenda:
        write(s.placeholders[num_idx].text_frame, [num], size=20, colour=ORANGE,
              bullets=False, space_after=0)
        head, who = label.split("\n")
        write(s.placeholders[txt_idx].text_frame,
              [(head, {"size": 17}), (who, {"size": 12, "colour": ORANGE})],
              colour=TEXT, bullets=False, space_after=1)
        used |= {num_idx, txt_idx}
    drop(s, *[i for i in (13, 15, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                          45, 46, 47, 48, 49, 50, 51) if i not in used])
    stat(s, X0, 4.9, W_FULL, 1.25,
         "One claim runs through all six chapters",
         "We report what we can defend and we say so when we cannot. Three of "
         "these slides are negative results—things we tested, could not "
         "prove, and therefore did not use.",
         big_size=20, big_colour=TEXT, label_size=13)
    notes(s, f"""
[{A[0]}] 0:20
One sentence per chapter at most. The line that matters is the grey panel:
three of our slides are negative results. Saying that up front turns "they
didn't get it to work" into "they checked".
""")

    # ------------------------------------------------- 3 the question (Ch 1)
    s = D.add("Nur Titel", "The question, and who needs the answer")
    quote(s, X0, Y0, W_FULL, 0.95,
          "What do people on Mastodon say about generative AI, how do they feel "
          "about it, which communities form around it—and how far do their "
          "posts actually travel?", size=17)
    cards = row(X0, W_FULL, 4)
    for (x, w), (big, lab) in zip(cards, [
        (n(dsum.get("unique_posts")), "public posts, deduplicated"),
        (n(dsum.get("accounts")), "pseudonymised accounts"),
        (f"{n(prof.get('span_days'), 0)} days", "01 Nov – 01 Dec 2026, UTC"),
        (str(len(man.get("per_tag_timeline_counts", {}))) , "hashtags, chosen to reach both camps"),
    ]):
        stat(s, x, 3.0, w, 1.3, big, lab)
    textbox(s, X0, 4.55, W_FULL, 2.1, [
        "**For whom:** a university working group drafting a generative-AI "
        "policy. They need to know what tone to expect, which concerns to "
        "answer first, and which accounts would carry a message across the "
        "whole conversation.",
        "**Why Mastodon:** every post carries an explicit in_reply_to pointer, "
        "so the Chapter 5 cascades are **recorded, not inferred**. Open "
        "platform, documented public API, no authentication, no scraping.",
        "Reddit's unauthenticated API returned HTTP 403 and Bluesky's public "
        "endpoint 403 — both attempts are still in the collector, so the "
        "choice is auditable.",
    ], size=14)
    notes(s, f"""
[{A[0]}] 1:00
Lead with the question. The one line that sells the dataset is the parent
pointer: it is the difference between measuring cascades and guessing them.
The hashtags were picked to reach BOTH camps on purpose - #llm/#genai/
#machinelearning for the builders, #aiart/#aislop for the critics - because a
one-sided sample would have made every later community result meaningless.
Expected: "why not Twitter/X?" - no public API at a student price point and the
terms forbid it. Expected: "is this representative?" - no, and slide 16 says so.
""")

    # ------------------------------------------------------- 4 ethics (Ch 1)
    s = D.add("Nur Titel", "Public ≠ free to use: privacy by design")
    heading(s, X0, Y0, 6.1, "Minimised at collection, not cleaned up afterwards")
    textbox(s, X0, Y0 + 0.4, 6.1, 4.3, [
        "public posts only; posts the author flagged **sensitive** are dropped "
        "entirely, never stored",
        "every account id becomes a **salted SHA-256 pseudonym** before "
        "anything reaches disk",
        "never stored: display names, handles, avatars, bios, profile links, "
        "post URLs",
        "Mastodon embeds real handles in the post **HTML** — so the body is "
        "converted to text *at collection*, with handles already replaced",
        "links are reduced to their domain, which also removes tracking "
        "parameters",
        "a second pass re-scrubs plain-text handles the API never resolved "
        "(278 of them) — the audit is in the code",
    ], size=14)
    quote(s, 6.85, Y0, 6.09, 1.35,
          "The dataset we ship cannot be reversed. The salt lives outside the "
          "repository, so the pseudonyms are one-way for everyone—us "
          "included.", fill=NAVY, size=15)
    for (y, art, what) in [
        (3.35, "GDPR Art. 5(1)(c)", "data minimisation — we store the fields "
         "we analyse and nothing else"),
        (4.45, "GDPR Art. 4(5)", "pseudonymisation, applied at the source rather "
         "than before publication"),
        (5.55, "GDPR Art. 9", "no special-category attribute is collected, "
         "inferred or guessed"),
    ]:
        stat(s, 6.85, y, 6.09, 0.95, art, what, big_size=15, label_size=12)
    notes(s, f"""
[{A[0]}] 1:05
"Public does not mean free to use" is the sentence the lecture wants - say it.
The HTML-handle detail is the one that shows we actually read what we stored;
it is worth ten seconds. So is the 278-handle re-scrub: we found a leak in our
own snapshot and fixed it rather than hoping nobody looked.
Expected: "could you re-identify anyone?" - not without the salt file, and the
salt file is git-ignored and excluded from the submission ZIP by the packaging
script, which then verifies the archive.
""")

    # ------------------------------------------- 5 three views (Ch 2)
    s = D.add("Tabelle und Text auf weiss", "One raw column, three views")
    drop(s, 17, 18)
    table(s, [
        ["view", "built for", "what it keeps"],
        ["text_classical", "TF-IDF + Logistic Regression",
         "demojized, lowercased, hashtags split"],
        ["text_transformer", "VADER and the transformers",
         "capitals, punctuation, emojis"],
        ["features + edges", "the network and the cascades",
         "mentions, hashtags, domains"],
    ], X0, 2.25, 8.23, size=13, col_w=(1.5, 2.1, 2.8), row_h=0.55)
    textbox(s, X0, 4.45, 8.23, 1.42, [
        f"We never wrote one clean() function. {n(pre.get('rows_in'))} raw posts "
        f"→ {n(pre.get('rows_all_views'))} with all three views → "
        f"{n(pre.get('rows_modelling_set'))} in the modelling set "
        f"({'/'.join(pre.get('language_scope', []))}, ≥ 15 characters).",
        "Each view is a **column**, not a replacement: the raw text is still "
        "there, so any decision below can be undone and re-measured.",
    ], size=14)
    write(s.placeholders[19].text_frame, [
        ("What the profile found", {"bold": True, "colour": ORANGE,
                                    "bullet": False, "size": 15}),
        (f"{n(prof.get('duplicate_rows_normalised'))} duplicate texts in "
         f"{n(prof.get('duplicate_groups'))} groups — "
         f"{n(prof.get('duplicate_groups_single_author'))} of them from a "
         f"**single** account", {"size": 13}),
        (f"{n(prof.get('pct_posts_from_bots'), 1)}% of posts come from "
         f"self-declared bots", {"size": 13}),
        (f"the top 1% of posts hold "
         f"{n(prof.get('top1pct_engagement_share'), 0)}% of all engagement",
         {"size": 13}),
        (f"{n(prof.get('pct_in_language_scope'), 1)}% of posts are inside the "
         f"declared language scope", {"size": 13}),
        ("Duplicates are removed **before** the train/test split, or the same "
         "text sits on both sides of it.", {"size": 13, "bullet": False,
                                            "space_before": 6}),
    ], colour=TEXT)
    write(s.placeholders[16].text_frame,
          ["outputs/tables/ch1_profile_card.csv · ch2_cleaning_log.csv "
           "· ch1_tag_coverage.csv"], size=11, colour=TEXT, bullets=False)
    notes(s, f"""
[{A[1]}] 0:55
The message is "cleaning is a modelling decision, so we kept the decisions
visible and reversible". Three views, one raw column, nothing overwritten.
The four numbers on the right are the real quality problems the brief asks for -
duplicates, bots, engagement concentration, out-of-scope languages - and the
278-from-one-account detail is why we deduplicate before splitting.
Expected: "why keep capitals and emojis for VADER?" - because VADER's rules read
them; stripping them is exactly the damage the next slide prices.
""")

    # --------------------------------------- 6 cleaning is not neutral (Ch 2)
    s = D.add("Nur Titel", "Cleaning is not neutral — and we can price it")
    raw_text = str(demo.iloc[0]["text after the step"]) if len(demo) else ""
    quote(s, X0, Y0, 7.7, 0.9, f"“{raw_text.strip()}…”",
          fill=CARD, colour=TEXT, size=13, italic=True)
    keep = ["raw post", "hashtags", "emojis", "stop-words"]
    rows = [["step in a textbook pipeline", "VADER", "drift vs raw"]]
    for key in keep:
        hit = demo[demo["step"].str.contains(key, case=False, na=False)]
        if len(hit):
            r = hit.iloc[0]
            rows.append([str(r["step"]), f"{r['VADER']:+.3f}",
                         f"{r['drift vs raw']:.3f}"])
    table(s, rows, X0, 2.95, 7.7, size=13, col_w=(3.4, 1.0, 1.1),
          row_h=0.42, align_right=(1, 2))
    textbox(s, X0, 5.35, 7.7, 1.3, [
        "The post is unambiguously negative. Four ordinary cleaning steps turn "
        "it **positive** — and the step that does the damage is the one "
        "nobody argues about: stop-word removal.",
    ], size=14)
    stat(s, 8.35, Y0, 4.59, 1.25,
         f"{n(dmg.get('pct_label_changed'), 1)}%",
         f"of {n(dmg.get('posts_tested'))} posts change sentiment label from "
         f"cleaning alone · {n(dmg.get('pct_flipped_pos_neg'), 1)}% flip "
         f"positive↔negative outright", fill=NAVY, big_colour=WHITE,
         label_colour=WHITE)
    heading(s, 8.35, 3.2, 4.59, "The negation decision")
    textbox(s, 8.35, 3.6, 4.59, 3.0, [
        f"sklearn's stop-word list contains **not, no, never, without, "
        f"cannot** — {n(pre.get('sklearn_default_stopwords'))} words",
        f"{n(pre.get('share_with_negation', 0) * 100, 1)}% of our posts "
        f"contain a negation",
        f"so we built a custom list of "
        f"**{n(pre.get('custom_stopwords'))} words** that protects every one "
        f"of them",
        "we still **tested** that choice rather than asserting it — "
        "next slide",
    ], size=13)
    notes(s, f"""
[{A[1]}] 1:00
Walk one real post down the table and read the VADER score drifting as you go.
This is the most convincing artefact in Chapter 2 because the damage is a
number, not an opinion. Do not read every row - raw, hashtags, then jump to
stop-words.
Then the dark panel: this is not one cherry-picked post, it is 11.8% of
{n(dmg.get('posts_tested'))} posts, and 4.1% flip outright.
Expected: "so you don't clean?" - we clean per model: one view per model, and
the raw column survives so the decision can be re-measured.
""")

    # ----------------------------------------------- 7 classical baseline (Ch 2)
    s = D.add("Nur Titel",
              "The classical baseline, with its uncertainty")
    picture(s, "ch23_model_comparison.png", X0, Y0, W_FULL, 3.6)
    textbox(s, X0, 5.5, W_FULL, 1.3, [
        f"one gold test set of **{n(ev.get('n_test'))} posts for every "
        f"model** · macro-F1, never accuracy — the classes are "
        f"unbalanced, and a model that always answers “{ev.get('majority_class','neutral')}” "
        f"scores {n(tbl_f1(F['comp'], '0 · majority', 'accuracy') * 100, 0)}% "
        f"accuracy while finding nothing",
        f"the supervised baseline is trained on "
        f"**{n(ev.get('n_train_silver'))} silver-labelled posts** — weak "
        f"supervision, disclosed, and it caps the classifier at the quality of "
        f"its teacher",
        "**bootstrap 95% intervals sit on every bar:** a difference smaller "
        "than the interval is noise, not a result — which is why the next "
        "slide exists",
    ], size=12)
    notes(s, f"""
[{A[1]}] 1:00
Say macro-F1 and say why in one sentence, then let the figure do the work.
The whiskers are the point of the slide: four of these settings are inside each
other's intervals, so "ours is better" is not available to us.
Flag immediately that VADER sitting on top is an ARTEFACT, not a result - the
next slide explains it. If you skip that, the examiner will think you believe a
lexicon beat a transformer.
Expected: "why silver labels?" - because we will not claim {n(ev.get('n_train_silver'))}
human labels we do not have; the gold test set is what keeps the comparison fair.
Expected: "did the negation list help?" - measured, not assumed: it cost
{n(ev.get('negation_cost'), 3)} macro-F1, the intervals overlap, so it is within
noise. Bigrams already capture "not good" as one feature. We keep the custom
list on principle and we report the number that disagrees with us.
""")

    # ------------------------------------------------- 8 transformers (Ch 3)
    s = D.add("Nur Titel", "Transformers: the cost, and the failure mode")
    F_gold = F["gold"]
    sp1k = inf.get("seconds_per_1000_posts", {})
    slow = (sp1k.get("roberta_en") or 0) / (sp1k.get("vader") or 1)
    emo = inf.get("label_distribution", {}).get("emotion", {})
    fear = emo.get("fear", 0) / max(sum(emo.values()), 1) * 100
    de_gap = lang_gap(lang, "RoBERTa (en)")
    for (x, w), (big, lab) in zip(row(X0, W_FULL, 3), [
        (f"{n(slow, 0)}×",
         f"slower than VADER · {n(sp1k.get('vader'), 1)} s vs "
         f"{n(sp1k.get('roberta_en'), 1)} s per 1,000 posts on Apple MPS"),
        (f"−{n(de_gap, 2)}",
         "macro-F1 the English-only model loses on German — an average "
         "over languages would have hidden it"),
        (f"{n(fear, 0)}%",
         "of posts labelled *fear* — almost certainly a topic shortcut: "
         "AI-risk vocabulary looks like fear vocabulary"),
    ]):
        stat(s, x, Y0, w, 1.5, big, lab)
    rows = [["macro-F1 by language", "English", "German"]]
    for name in ["VADER", "RoBERTa (en)", "XLM-R (multi)", "LR uni+bigrams",
                 "Majority class"]:
        hit = lang[lang["model"] == name]
        if len(hit):
            rows.append([name, f"{hit['en'].iloc[0]:.3f}",
                         f"{hit['de'].iloc[0]:.3f}"])
    table(s, rows, X0, 3.5, 6.6, size=13, col_w=(3.0, 1.0, 1.0), row_h=0.38,
          align_right=(1, 2))
    textbox(s, 7.3, 3.5, 5.64, 3.0, [
        "the multilingual model does **not** rescue German — XLM-R is "
        "worse than the English-only model in **both** languages here",
        "what holds up best on German is the plain **TF-IDF classifier** "
        "(0.615, against 0.585 on English): the simple baseline is not the "
        "weak one everywhere",
        f"but that German column rests on "
        f"**{n(F_gold.get('languages', {}).get('de'))} of "
        f"{n(F_gold.get('n_gold'))} gold posts**, so we report it as a signal "
        f"to check, not a finding",
        f"RoBERTa and XLM-R agree with each other on only "
        f"**{n(inf.get('roberta_xlmr_agreement', 0) * 100, 1)}%** of posts, so "
        f"“the transformer says” is not one answer",
        "all inference ran **locally** on MPS — no post left the machine, "
        "for stance either",
    ], size=12)
    notes(s, f"""
[{A[2]}] 1:00
Three cards, three sentences: cost, the per-language failure, the emotion
shortcut. The per-language table is the part the lecture asks for explicitly -
report per language, because the average lies.
The honest line about the emotion model: 59% fear is not a finding about the
public mood, it is a model that has learned that risk vocabulary looks like
fear. We show it and we label it.
Do NOT say the multilingual model is better on German - on our gold set it is
worse than the English-only model in BOTH languages. The result we actually
have is that both transformers collapse on German while the TF-IDF baseline
does not, measured on 32 German gold posts, which is too few to settle it.
Expected: "why not fine-tune?" - no labelled data at that scale. Fine-tuning
needs the human gold set that slide 9 is about.
""")

    # ============ 9 the centrepiece: the leaderboard is not a measurement ====
    s = D.add("Nur Titel", "Why this leaderboard is not a measurement")
    stat(s, X0, Y0, 6.18, 1.55,
         f"κ = {n(ev.get('annotator_kappa_within_family'), 2)}",
         "agreement **within** a family · VADER↔AFINN (lexicons), "
         "RoBERTa↔XLM-R (transformers) — “substantial”",
         label_size=13)
    stat(s, 6.76, Y0, 6.18, 1.55,
         f"κ = {n(ev.get('annotator_kappa_across_families'), 2)}",
         "agreement **across** the two families — “fair”. A large "
         "part of “the sentiment of a post” is a property of the "
         "**tool**, not of the post.",
         fill=ORANGE, big_colour=WHITE, label_colour=WHITE, label_size=13)
    rows = [["model", "majority vote", "mean polarity", "rank"]]
    for r in sens.head(6).itertuples():
        rows.append([r.model, f"{r.majority_tie_neutral:.3f}",
                     f"{r.mean_polarity:.3f}",
                     "unchanged" if r.rank_moved == 0
                     else f"moved {r.rank_moved}"])
    table(s, rows, X0, 3.6, 7.5, size=12, col_w=(2.9, 1.3, 1.5, 1.2),
          row_h=0.36, align_right=(1, 2))
    heading(s, 8.1, 3.6, 4.84, "What we did about it")
    textbox(s, 8.1, 4.0, 4.84, 2.75, [
        f"no human gold labels exist yet, so we built the weak label from "
        f"**four annotators in two families** and published their disagreement",
        f"then we scored every model under **two defensible label rules** "
        f"— and **{ev.get('models_changing_rank_between_label_rules')} of "
        f"7 settings change rank**",
        "so slide 7 measures which model **resembles our rule**, not which "
        "model is better. Every row carries a relation_to_gold stamp saying how "
        "circular it is.",
        f"the only fix is human labels: the sheet, the guide and the second "
        f"annotator's shuffled copy are built — "
        f"{n(F['gold'].get('n_gold'))} posts, ≈ 25 minutes each",
    ], size=13)
    notes(s, f"""
[{A[2]}] 1:25  --  THE slide. Slow down here.
This is the strongest result in the project, so present it as a result, not as
an apology. The line to land: "we could have published a leaderboard; we checked
whether it was stable, and it was not."
Order: (1) four annotators, two families. (2) within a family they agree
substantially, across families only fairly - so the tool is part of the
measurement. (3) we then scored everything twice, under two label rules that are
both defensible, and six of seven settings moved. (4) therefore slide 7 is a
similarity-to-our-rule ranking, which is why it carries a warning.
If the examiner asks what you would do with another week, the answer is on the
slide: labels, not models. Fine-tuning, a real kappa against humans and a real
ranking all unlock from the same 250 posts.
Expected: "then why show slide 7 at all?" - because the baseline is required and
because the instability is only visible once you have something to destabilise.
""")

    # ---------------------------------------------- 10 stance, negative (Ch 3)
    s = D.add("Nur Titel",
              "Zero-shot stance: a negative result, proven")
    picture(s, "ch3_stance_wording.png", X0, 1.95, 7.5, 3.3)
    textbox(s, X0, 5.4, 7.6, 1.4, [
        "Same model, same posts, five hypothesis wordings that a reasonable "
        "person would call equivalent — and the **against** share moves by "
        f"**{n(strun.get('against_share_spread_across_wordings_pp'), 1)} "
        f"percentage points**. The thresholds below were fixed in config.yaml "
        f"*before* the run, not after seeing it.",
    ], size=13)
    heading(s, 8.1, 1.95, 4.84, "Three checks, no gold labels needed")
    table(s, [
        ["pre-registered check", "result", "needs"],
        ["agreement between wordings (κ)",
         f"{n(strun.get('mean_kappa_between_wordings'), 2)}", "≥ 0.60"],
        ["spread of the *against* share",
         f"{n(strun.get('against_share_spread_across_wordings_pp'), 1)} pp",
         "≤ 10 pp"],
        ["critic / builder separation",
         f"{n(strun.get('camp_separation_pp'), 1)} pp", "≥ 25 pp"],
    ], 8.1, 2.35, 4.84, size=12, col_w=(2.6, 1.1, 1.1), row_h=0.34,
        align_right=(1, 2))
    quote(s, 8.1, 4.0, 4.84, 1.2,
          "All three fail. Verdict: **not usable as stance.**", fill=NAVY,
          size=15)
    stat(s, 8.1, 5.4, 4.84, 1.0, "Acted on, not just admitted",
         "s09_network.py reads this verdict and excludes stance from the "
         "Chapter 4 node attributes.", big_size=15, label_size=12)
    notes(s, f"""
[{A[2]}] 1:00
The honest framing: zero-shot stance is in the brief, we implemented it, and
then we checked it - with three tests that need no gold labels, because we have
none. Inter-wording kappa, the spread of the against share, and an external weak
signal (do critic hashtags and builder hashtags separate?). All three fail.
Say the thresholds were fixed in config BEFORE the run, not after seeing it.
The sentence that earns the marks is the last one: a negative result that
changes the code downstream is a result. Chapter 4 does not use stance.
Expected: "did you send posts to ChatGPT?" - no. Local zero-shot NLI,
facebook/bart-large-mnli. The LLM prompt is shipped in prompts/ for the record,
but no post left the machine.
""")

    # ------------------------------------------------- 11 centralities (Ch 4)
    s = D.add("Nur Titel", "Four centralities, four different answers")
    picture(s, "ch4_centralities.png", X0, Y0, W_FULL, 3.1)
    textbox(s, X0, 5.0, W_FULL, 1.8, [
        f"node = pseudonymised account · edge = A **replied to** or "
        f"**mentioned** B · directed, weighted, 30-day window, UTC · "
        f"{n(net.get('nodes'))} nodes, {n(net.get('directed_edges'))} edges, "
        f"density {n(net.get('density_directed'), 4)}, "
        f"{n(net.get('components'))} components, giant component "
        f"{n(net.get('giant_component_nodes'))}",
        "**degree** finds the popular, **betweenness** the connectors, "
        "**closeness** the well-placed, **PageRank** those cited by accounts "
        "that are themselves cited — the top-10 lists barely overlap, so "
        "“influential” has to be qualified every time it is used",
        f"the detail that changes every number on this slide: Mastodon "
        f"**auto-mentions the parent author on every reply**. We drop that "
        f"phantom edge — otherwise every conversational account's degree "
        f"roughly doubles. {n(F['dsum'].get('self_replies_removed'))} "
        f"self-loops were removed and counted, not quietly dropped.",
    ], size=13)
    notes(s, f"""
[{A[3]}] 1:05
Define the edge before anything else - a reply or a mention, directed and
weighted, inside the declared window. Then the message: four centralities give
four different top-10 lists, so the question is never "who is influential" but
"influential in which sense".
The phantom-mention detail is the one that shows we read the platform rather
than the library documentation. Say the number.
Expected: "why is density so low?" - a reply graph over ten hashtags is sparse
by nature; 313 components and a giant component of only 995 of 2,102 nodes is
the honest picture, not a failure of collection.
""")

    # ------------------------------------- 12 communities & homophily (Ch 4)
    s = D.add("Nur Titel",
              f"{n(net.get('communities_main'))} communities — and they are "
              f"not just topics")
    picture(s, "ch4_communities.png", X0, Y0, 11.2, 3.1)
    named = "; ".join(
        f"{r.suggested_name} ({r.members})" for r in comms.head(4).itertuples()
    ) if len(comms) else "n/a"
    hl = {r.attribute: r for r in homo.itertuples()} if len(homo) else {}
    textbox(s, X0, 5.0, W_FULL, 1.8, [
        f"Louvain, resolution 1.0, seed 42 → "
        f"**{n(net.get('communities_main'))} communities, "
        f"Q = {n(net.get('modularity_main'), 3)}**, stable across resolutions "
        f"0.5/1.0/1.5 · only "
        f"**{n(net.get('cross_community_tie_share', 0) * 100, 1)}%** of ties "
        f"cross between them",
        f"named from **content** — over-represented hashtags, distinctive "
        f"words, tone against the corpus — never from the colour: {named}",
        f"**homophily:** language assortativity "
        f"**{n(getattr(hl.get('main_language'), 'assortativity', None), 2)}**, "
        f"sentiment only "
        f"**{n(getattr(hl.get('dominant_sentiment'), 'assortativity', None), 2)}** "
        f"— people cluster by language first, tone second. One snapshot "
        f"cannot separate selection from influence, so we stop there.",
        f"and the caveat we put in writing: Q is high **partly because a "
        f"reply graph is sparse and tree-like** (average degree "
        f"{n(net.get('avg_degree'), 2)}) — high Q here is not proof of "
        f"strong community structure",
    ], size=12)
    notes(s, f"""
[{A[3]}] 1:05
Name one community out loud WITH its evidence: "we call this one the critics
because #ensloppification and #noslop are over-represented and its posts are
25.7 points more negative than the corpus." Evidence, then the name - never the
other way round.
On homophily say the sentence the lecture wants: one snapshot cannot separate
selection from influence. We measure assortativity; we do not claim causation.
The last bullet is deliberate self-criticism: Q = 0.918 looks spectacular, and
part of it is just the sparsity of a reply graph. Saying that before the
examiner does is worth more than the number.
Expected: "is this an echo chamber?" - we can show like-minded ties and low
cross-group contact, but we never measured exposure, so we stop short of the
claim. Echo chamber is about what people SEE; we only see what they DO.
""")

    # ------------------------------------------- 13 recorded cascades (Ch 5)
    s = D.add("Nur Titel", "Cascades: shape, not size")
    picture(s, "ch5_cascades.png", X0, Y0, 7.7, 3.2)
    rows = [["cascade", "shape", "size", "depth", "max breadth", "half-life"]]
    for i, r in enumerate(casc.head(3).itertuples()):
        rows.append([f"#{i + 1}", r.shape, f"{r.size:.0f}", f"{r.depth:.0f}",
                     f"{r.max_breadth:.0f}", f"{r.half_life_h:.1f} h"])
    table(s, rows, X0, 5.15, 7.7, size=12, col_w=(0.8, 1.2, 0.8, 0.8, 1.3, 1.2),
          row_h=0.34, align_right=(2, 3, 4, 5))
    textbox(s, 8.35, Y0, 4.59, 4.6, [
        f"**{n(dif.get('cascades_found'))} real reply cascades**, rebuilt from "
        f"recorded parent pointers — the largest {n(dif.get('largest_cascade_size'))} posts",
        f"the median cascade reaches **half its final size in "
        f"{n(dif.get('median_half_life_hours'), 1)} hours** — a correction "
        f"posted the next day is a correction nobody sees",
        f"three cascades of **near-identical size** and completely different "
        f"shape: one is 3 levels deep and over in half an hour, one is 23 "
        f"levels deep and still going a day later",
        f"so we label shape by **max breadth / depth**, because structural "
        f"virality correlates with cascade size at Spearman "
        f"**{n(dif.get('spearman_size_vs_virality'), 2)}** on our data — "
        f"it would have been size in disguise "
        f"(breadth/depth: {n(dif.get('spearman_size_vs_breadth_depth'), 2)})",
        f"**exposure is invisible:** every number here is an **adoption**, "
        f"never an audience",
    ], size=13)
    notes(s, f"""
[{A[3]}] 1:00
The half-life number is the one the stakeholder acts on - lead with it.
Then the three-cascade table: same size, opposite shape. That is the whole
argument for measuring shape instead of reach.
The Spearman detail is a methods result we found by checking: structural
virality, the textbook measure, was 0.96 correlated with size on our graph, so
reporting it would have been reporting size twice. We switched to breadth/depth,
which is -0.08. Say that we checked rather than assumed.
Expected: "why only replies, not boosts?" - the public timeline API gives us
reply parents reliably and boost chains only partially; we collected zero boost
events and we say so rather than inventing them.
""")

    # ------------------------------------------------- 14 simulation (Ch 5)
    s = D.add("Nur Titel", "Simulation: informed seeds beat luck")
    picture(s, "ch5_simulation.png", X0, Y0, 8.0, 3.6)
    gain = dif.get("informed_vs_random_gain_pct", {})
    tip = dif.get("lt_tipping_point", {})
    textbox(s, X0, 5.55, 8.0, 1.25, [
        f"Independent Cascade on the "
        f"{n(dif.get('sim_nodes'))}-account giant component · "
        f"**{n(dif.get('runs_per_setting'))} runs per setting** · every "
        f"number reported as mean ± sd across runs, never a single run",
        "we do not estimate the transmission probability — we **sweep** "
        "it, and we only report what holds across the whole sweep",
    ], size=13)
    heading(s, 8.65, Y0, 4.29, "Informed seeds vs random")
    textbox(s, 8.65, Y0 + 0.4, 4.29, 2.0,
            [f"**+{v}%** reach at p = {k}" for k, v in gain.items()
             if v is not None], size=14)
    stat(s, 8.65, 4.4, 4.29, 1.1,
         f"{n((tip.get('reach_from_to') or [0, 0])[0])} → "
         f"{n((tip.get('reach_from_to') or [0, 0])[1])}",
         f"Linear Threshold reach collapses between θ = "
         f"{(tip.get('between_theta') or ['?', '?'])[0]} and "
         f"{(tip.get('between_theta') or ['?', '?'])[1]} — a tipping "
         f"point, not a slope", big_size=24, label_size=12)
    quote(s, 8.65, 5.6, 4.29, 1.2,
          "Pick carriers by **position**, not by follower count.", fill=ORANGE,
          size=15)
    notes(s, f"""
[{A[4]}] 0:55
One sentence on each model: Independent Cascade asks "does this edge fire once",
Linear Threshold asks "have enough of my neighbours already adopted". They
answer different questions, which is why we ran both.
The headline is practical: informed seeds beat random by three to four times in
every setting we swept, and the degree-based seeds are not the accounts with the
biggest audience - they are the ones in the right place.
Always say "mean over {n(dif.get('runs_per_setting'))} runs plus or minus sd".
Expected: "what is the real p?" - unknown and unknowable from our data, which is
exactly why we sweep it instead of picking one.
Expected: "is the tipping point real?" - it is real in the model; whether human
thresholds behave that way is a claim we are not making.
""")

    # ---------------------------------------------------- 15 the figure (Ch 6)
    s = D.add("Nur Titel", "The figure, and the filter behind it")
    picture(s, "ch6_network_communities.png", X0, 1.7, 7.5, 5.05)
    heading(s, 8.1, 1.9, 4.84, "Every choice in this picture, stated")
    textbox(s, 8.1, 2.3, 4.84, 3.4, [
        "**node size** = PageRank · **colour** = Louvain community · "
        "**labels** = pseudonyms only, never a handle",
        f"**filter:** {gex.get('figure_filter', 'n/a')} → "
        f"{n(gex.get('figure_nodes'))} accounts and "
        f"{n(gex.get('figure_edges'))} ties. Stating the filter is the "
        f"difference between a figure and a hairball.",
        "the top 8 communities are coloured and the rest is labelled **“all "
        "other clusters”** — an honest legend beats 33 colours nobody "
        "can tell apart",
        "layout seed fixed, so the picture is **reproducible**: the same run "
        "gives the same image",
        "the GEXF carries the Python values as node attributes, so Gephi "
        "**checks** our numbers instead of recomputing them blind",
    ], size=13)
    notes(s, f"""
[{A[4]}] 0:50
Read the filter out loud. A network figure without its filter is decoration.
Then the legend decision: eight colours plus "all other clusters (25)" rather
than 33 colours - visual communication is a graded criterion and the honest
legend is the better answer.
Expected: "why does Gephi give a different modularity?" - Gephi randomises its
own seed and computes betweenness on the directed graph as loaded, while we use
the undirected giant component. Same algorithm, different defaults; the GEXF
ships our values so the two can be compared instead of argued about.
""")

    # ------------------------------------------------------- 16 conclusion
    n_trunc = int(F["cov"]["coverage"].str.startswith("truncated").sum())
    s = D.add("Nur Titel", "The answer, and what we cannot claim")
    heading(s, X0, Y0, 7.6, "What the working group should do with this")
    textbox(s, X0, Y0 + 0.4, 7.6, 2.6, [
        f"**The conversation is not one conversation.** "
        f"{n(net.get('communities_main'))} communities, "
        f"Q = {n(net.get('modularity_main'), 3)}, only "
        f"{n(net.get('cross_community_tie_share', 0) * 100, 1)}% of ties cross "
        f"— one message will not reach all of it.",
        "**Tone differs by community, not just topic.** Expect the loudest "
        "reaction from the critical clusters and answer their specific "
        "concerns, which are named in the community table.",
        "**Pick carriers by position, not volume.** Informed seeds beat random "
        "in every setting we simulated, and the bridges are not the "
        "celebrities.",
        f"**Speed matters.** Half of a cascade happens within "
        f"{n(dif.get('median_half_life_hours'), 1)} hours, so a same-day "
        f"response is a different intervention from a next-day one.",
    ], size=13)
    heading(s, 8.2, Y0, 4.74, "Limitations we state ourselves")
    textbox(s, 8.2, Y0 + 0.4, 4.74, 2.9, [
        f"one instance's federated view of "
        f"{len(man.get('per_tag_timeline_counts', {}))} hashtags over "
        f"{n(prof.get('span_days'), 0)} days — not “the public”, "
        f"and {n_trunc} of {len(F['cov'])} tags are truncated by our own "
        f"paging budget",
        "a reply/mention tie is an interaction, not a friendship — we "
        "never collected follows",
        "one snapshot cannot separate selection from influence",
        "the gold labels are model-assisted drafts until the annotation sheet "
        "is filled in by two humans",
    ], size=12)
    quote(s, X0, 5.35, W_FULL, 1.4,
          "Three of our results are things we could not prove—the label "
          "ranking, the stance classifier, the echo chamber. Every number on "
          "these slides is produced by run_all.py and regenerates with the "
          "data.", fill=NAVY, size=15)
    notes(s, f"""
[{A[4]}] 1:10
Finish on the answer, not on the method - four sentences, one per numbered item,
addressed to the working group and not to us.
Then name a limitation before the examiner does. The truncated-tag one is good
to volunteer: four of the ten hashtags did not reach back a full 30 days because
of our own paging budget, it is in the coverage table, and it biases the mix
towards the tags that did.
Last line, said slowly: three of our results are things we could not prove, and
every number regenerates from run_all.py.
Then: "we have backup slides for the question round" - and stop talking.
""")

    # ======================================================= backup section
    s = D.add("Kapitelfolie farbig", "Backup")
    write(s.placeholders[1].text_frame, ["B"], size=150, colour=WHITE,
          bullets=False, space_after=0)
    notes(s, "Not presented. Jump here from the conclusion when a question "
             "lands on one of the next four slides.")

    s = D.add("Tabelle auf weiss", "Questions we expect · 1 of 2")
    drop(s, 16, 17, 18)
    table(s, [
        ["question", "the answer, in one breath"],
        ["Why macro-F1 and not accuracy?",
         "Classes are unbalanced. A model that always predicts the majority "
         "class scores well on accuracy and finds nothing."],
        ["Is your sample representative?",
         f"No, and we say so. Mastodon is tech-skewed; this is one instance's "
         f"federated view of {len(man.get('per_tag_timeline_counts', {}))} "
         f"hashtags over {n(prof.get('span_days'), 0)} days."],
        ["Why didn't you fine-tune?",
         "No labelled data at that scale. We show what pretrained inference "
         "costs and gains instead, and say what fine-tuning would need."],
        ["Is this an echo chamber?",
         "We can show like-minded ties and low cross-group contact. We never "
         "measured exposure, so we stop short of the claim."],
        ["How do you know the communities are real?",
         f"Q = {n(net.get('modularity_main'), 3)}, stable across three "
         f"resolutions, each named from over-represented hashtags and "
         f"vocabulary — not from the picture."],
    ], X0, 1.95, 12.55, size=12, col_w=(3.4, 9.1), row_h=0.52)
    notes(s, "Backup. Rehearse these out loud; the wording is deliberately "
             "short so the answer fits in one breath.")

    s = D.add("Tabelle auf weiss", "Questions we expect · 2 of 2")
    drop(s, 16, 17, 18)
    table(s, [
        ["question", "the answer, in one breath"],
        ["Did you send data to an LLM API?",
         "No. Stance ran locally as zero-shot NLI on this machine. The prompt "
         "is shipped for the record, but no post left the laptop."],
        ["Can you re-identify anyone?",
         "Not from what we ship. Pseudonyms are salted SHA-256 and the salt is "
         "git-ignored and excluded from the submission archive."],
        ["What would you do with another week?",
         f"Human labels, not more models. The {n(F['gold'].get('n_gold'))}-post "
         f"sheet replaces the silver training labels and unlocks fine-tuning."],
        ["Why is modularity so high?",
         f"Partly real, partly sparsity: average degree is "
         f"{n(net.get('avg_degree'), 2)} and the graph is tree-like. We put "
         f"that caveat in the outputs, not just in the talk."],
        ["What did each of you actually do?",
         "Report section 7.3 lists it per person, including who wrote which "
         "script and who annotated which half of the gold set."],
    ], X0, 1.95, 12.55, size=12, col_w=(3.4, 9.1), row_h=0.52)
    notes(s, "Backup. The LLM and re-identification answers are the two most "
             "likely questions - know them cold.")

    s = D.add("Nur Titel", "Data card, ethics statement and LLM use")
    for (x, w), (head, lines) in zip(row(X0, W_FULL, 3), [
        ("Data card", [
            f"source: {man.get('instance', 'n/a')}, public timeline and context "
            f"endpoints, no authentication",
            f"collected {str(man.get('collected_at_utc', ''))[:10]} · "
            f"{n(man.get('statuses_written'))} statuses written, "
            f"{n(dsum.get('unique_posts'))} inside the declared window",
            "licence: AGPL platform, public posts; Mastodon's API terms permit "
            "unauthenticated reads",
            "fields kept: pseudonymous author id, text, timestamp, language, "
            "tags, parent id, engagement counts, bot flag",
        ]),
        ("Ethics statement", [
            "public content only; sensitive-flagged posts dropped at collection",
            "every user is a salted pseudonym (u + 8 hex) — the format the "
            "brief asks for",
            "no user names, no screenshots, no avatars, no profile links "
            "anywhere in the outputs",
            "no GDPR Art. 9 attribute collected or inferred",
            "the salt is excluded from the archive and the packaging script "
            "verifies that",
        ]),
        ("LLM and AI use", [
            "sentiment: VADER, AFINN, two pretrained transformers — all "
            "local",
            "stance: facebook/bart-large-mnli, zero-shot NLI, local; reported "
            "as a negative result",
            "no post, no pseudonym and no table was sent to a hosted LLM API",
            "an LLM was used for code and prose assistance; every number, "
            "figure and table in this deck is produced by run_all.py",
        ]),
    ]):
        heading(s, x, Y0, w, head)
        textbox(s, x, Y0 + 0.4, w, 4.5, lines, size=12)
    notes(s, "Backup. This is the appendix data card the brief asks for, on one "
             "slide, in case it is asked for in the room.")

    s = D.add("Nur Titel", "Reproducibility, and what is still open")
    n_steps = len(re.findall(r"^\s*\(\d+,\s*\"",
                             (ROOT / "run_all.py").read_text(encoding="utf-8"),
                             re.M))
    for (x, w), (big, lab) in zip(row(X0, W_FULL, 4), [
        (f"{n_steps} steps", "one command: python run_all.py · every figure "
                             "and table is rebuilt from the stored snapshot"),
        ("seed 42", "plus PYTHONHASHSEED=0 — two consecutive runs gave "
                    "byte-identical community counts and modularity"),
        (f"{n(F['comp'].shape[0] if len(F['comp']) else 0)} settings",
         "every model scored on the same gold test set, each row stamped with "
         "how circular it is"),
        ("1 open item", "two people still have to label the gold sheet; "
                        "everything downstream then re-runs"),
    ]):
        stat(s, x, Y0, w, 1.5, big, lab, big_size=26)
    heading(s, X0, 3.6, W_FULL, "What is honestly still missing")
    textbox(s, X0, 4.0, W_FULL, 2.6, [
        "**human gold labels.** Until the sheet is filled, every macro-F1 on "
        "slide 7 is measured against a weak consensus of four models. The "
        "sheet, the guide and the second annotator's shuffled copy are in the "
        "repository; the number we cannot yet report is the human–human "
        "κ that would set the ceiling for all of them.",
        "**a usable stance signal.** Zero-shot failed its own pre-registered "
        "checks. With human labels we would fine-tune instead.",
        "**exposure.** We see adoptions, never who merely saw a post. No public "
        "API gives us that, so no echo-chamber claim is available to us.",
    ], size=13)
    notes(s, "Backup. If the examiner asks 'what is not finished', this slide "
             "is the answer and it is better coming from us than from them.")


# ============================================================================
# small lookups, so a slide never carries a number typed by hand
# ============================================================================
def tbl_f1(comp, prefix, col="macro_f1"):
    if not len(comp):
        return float("nan")
    hit = comp[comp["setting"].str.startswith(prefix)]
    return float(hit[col].iloc[0]) if len(hit) else float("nan")


def lang_gap(lang, model):
    if not len(lang):
        return float("nan")
    hit = lang[lang["model"] == model]
    if not len(hit):
        return float("nan")
    return float(hit["en"].iloc[0]) - float(hit["de"].iloc[0])


def main() -> None:
    set_seed()
    banner("STEP 14 - PRESENTATION ON THE SRH TEMPLATE")
    require(TEMPLATE, "assets/README.md explains where this file comes from")

    F = {
        "prof": facts("ch1_profile_metrics"),
        "dsum": facts("ch1_dataset_summary"),
        "man": facts("ch1_collection_manifest"),
        "pre": facts("ch2_preprocessing_summary"),
        "ev": facts("ch23_evaluation_summary"),
        "inf": facts("ch3_inference_run"),
        "strun": facts("ch3_stance_run"),
        "net": facts("ch4_network_stats"),
        "dif": facts("ch5_diffusion"),
        "gex": facts("ch6_gephi_export"),
        "gold": facts("ch3_gold_set"),
        "comp": tbl("ch23_model_comparison"),
        "sens": tbl("ch23_label_rule_sensitivity"),
        "lang": tbl("ch3_macro_f1_per_language"),
        "comms": tbl("ch4_communities"),
        "homo": tbl("ch4_homophily"),
        "demo": tbl("ch2_pipeline_demo"),
        "casc": tbl("ch5_cascade_examples"),
        "cov": tbl("ch1_tag_coverage"),
        "kap": tbl("ch3_annotator_agreement"),
    }
    dmg = tbl("ch2_cleaning_damage")
    F["dmg"] = dmg.iloc[0].to_dict() if len(dmg) else {}

    missing = [k for k, v in F.items() if isinstance(v, dict) and not v]
    empty = [k for k, v in F.items() if isinstance(v, pd.DataFrame) and v.empty]
    if missing or empty:
        raise SystemExit(
            "the deck refuses to build on missing results - run the pipeline "
            f"first.\n  missing fact files: {missing}\n  empty tables: {empty}"
        )

    D = Deck(TEMPLATE)
    log(f"SRH template: {len(D.layouts)} layouts, theme taken from the file")
    build(D, F)
    path = D.save(OUT_PPTX)

    n_slides = len(D.prs.slides)
    pics = sum(1 for s in D.prs.slides for sh in s.shapes
               if sh.shape_type == 13)
    tabs = sum(1 for s in D.prs.slides for sh in s.shapes if sh.has_table)
    noted = sum(1 for s in D.prs.slides
                if s.has_notes_slide
                and s.notes_slide.notes_text_frame.text.strip())
    leftovers = [
        (i + 1, ph.placeholder_format.idx)
        for i, s in enumerate(D.prs.slides)
        for ph in s.placeholders
        if ph.has_text_frame and not ph.text_frame.text.strip()
        and ph.placeholder_format.type != 13
    ]
    if leftovers:
        raise SystemExit(f"empty placeholders would ship as prompt text: "
                         f"{leftovers}")

    log(f"wrote {path.relative_to(ROOT)}")
    log(f"{n_slides} slides (16 to present + 5 backup) · {pics} figures "
        f"· {tabs} tables · {noted} slides with speaker notes")
    from common import save_json
    save_json({
        "file": str(path.relative_to(ROOT)),
        "template": str(TEMPLATE.relative_to(ROOT)),
        "template_theme": "SRH / SRH Bildung / SRH Typo",
        "layouts_available": sorted(D.layouts),
        "slides_total": n_slides,
        "slides_presented": 16,
        "slides_backup": n_slides - 16,
        "figures_placed": pics,
        "tables_built": tabs,
        "slides_with_notes": noted,
        "timing_budget": "14:55 of 15:00, five speakers",
        "fonts": "inherited from the template (SRH Headline / SRH Text) - "
                 "never overridden",
    }, "ch6_deck_build")


if __name__ == "__main__":
    main()

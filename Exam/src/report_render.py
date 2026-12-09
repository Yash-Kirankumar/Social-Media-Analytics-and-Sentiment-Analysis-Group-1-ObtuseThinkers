"""
A tiny document DSL rendered to BOTH Markdown and PDF.

Why not write the report twice? Because then the two versions drift, and one of
them ends up quoting a number the pipeline no longer produces. The report is
built once as a list of blocks and rendered twice.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

INK = colors.HexColor("#1a2733")
ACC = colors.HexColor("#c0392b")
MUT = colors.HexColor("#5a6a75")
LINE = colors.HexColor("#d7dee3")
BG = colors.HexColor("#f2f5f7")


# --------------------------------------------------------------------------- #
# Blocks
# --------------------------------------------------------------------------- #
class Doc:
    def __init__(self, title: str, subtitle: str = ""):
        self.title, self.subtitle = title, subtitle
        self.blocks: list[tuple] = []

    def h1(self, t):      self.blocks.append(("h1", t)); return self
    def h2(self, t):      self.blocks.append(("h2", t)); return self
    def h3(self, t):      self.blocks.append(("h3", t)); return self
    def p(self, t):       self.blocks.append(("p", " ".join(t.split()))); return self
    def note(self, t):    self.blocks.append(("note", " ".join(t.split()))); return self
    def bullets(self, xs): self.blocks.append(("ul", list(xs))); return self
    def table(self, df, caption="", widths=None):
        self.blocks.append(("table", (df, caption, widths))); return self
    def image(self, path, caption="", width=16.0):
        self.blocks.append(("img", (Path(path), caption, width))); return self
    def pagebreak(self):  self.blocks.append(("pb", None)); return self
    def kv(self, pairs, caption=""):
        df = pd.DataFrame(pairs, columns=["Item", "Value"])
        return self.table(df, caption, widths=[5.2, 11.3])

    # ----------------------------------------------------------- markdown --
    def to_markdown(self, path: Path) -> Path:
        """Image paths are written RELATIVE to the markdown file, so the file
        can be moved, committed and read on another machine."""
        base = Path(path).resolve().parent
        out = [f"# {self.title}", ""]
        if self.subtitle:
            out += [f"*{self.subtitle}*", ""]
        for kind, payload in self.blocks:
            if kind == "h1":   out += [f"\n## {payload}", ""]
            elif kind == "h2": out += [f"\n### {payload}", ""]
            elif kind == "h3": out += [f"\n**{payload}**", ""]
            elif kind == "p":  out += [payload, ""]
            elif kind == "note": out += [f"> {payload}", ""]
            elif kind == "ul":
                out += [f"- {x}" for x in payload] + [""]
            elif kind == "table":
                df, cap, _ = payload
                out += [df.to_markdown(index=False), ""]
                if cap:
                    out += [f"*{cap}*", ""]
            elif kind == "img":
                p, cap, _ = payload
                try:
                    rel = Path(os.path.relpath(Path(p).resolve(), base)).as_posix()
                except Exception:
                    rel = Path(p).as_posix()
                out += [f"![{cap}]({rel})", ""]
                if cap:
                    out += [f"*{cap}*", ""]
            elif kind == "pb":
                out += ["", "---", ""]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(out), encoding="utf-8")
        return path

    # ---------------------------------------------------------------- pdf --
    def to_pdf(self, path: Path) -> Path:
        ss = getSampleStyleSheet()
        S = {
            "title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold",
                                    fontSize=19, leading=23, textColor=INK,
                                    alignment=0, spaceAfter=2),
            "sub": ParagraphStyle("s", parent=ss["Normal"], fontSize=9.5, leading=13,
                                  textColor=MUT, spaceAfter=14),
            "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold",
                                 fontSize=12.8, leading=16, textColor=INK,
                                 spaceBefore=11, spaceAfter=4),
            "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold",
                                 fontSize=10.8, leading=14, textColor=ACC,
                                 spaceBefore=10, spaceAfter=3),
            "h3": ParagraphStyle("h3", parent=ss["Heading3"], fontName="Helvetica-Bold",
                                 fontSize=9.4, leading=12.5, textColor=INK,
                                 spaceBefore=7, spaceAfter=2),
            "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=8.9, leading=12.1,
                                textColor=INK, alignment=TA_JUSTIFY, spaceAfter=4),
            "note": ParagraphStyle("n", parent=ss["BodyText"], fontSize=8.6,
                                   leading=12, textColor=MUT, leftIndent=9,
                                   borderPadding=5, backColor=BG, spaceAfter=6,
                                   borderColor=LINE, borderWidth=.5),
            "li": ParagraphStyle("li", parent=ss["BodyText"], fontSize=9.1,
                                 leading=12.6, textColor=INK, leftIndent=11,
                                 bulletIndent=2, spaceAfter=2),
            "cap": ParagraphStyle("c", parent=ss["Normal"], fontSize=7.8, leading=10,
                                  textColor=MUT, spaceBefore=2, spaceAfter=9),
            "cell": ParagraphStyle("cell", parent=ss["Normal"], fontSize=7.3,
                                   leading=9.2, textColor=INK),
            "head": ParagraphStyle("head", parent=ss["Normal"], fontSize=7.3,
                                   leading=9.2, textColor=colors.white,
                                   fontName="Helvetica-Bold"),
        }
        story = [Paragraph(self.title, S["title"])]
        if self.subtitle:
            story.append(Paragraph(self.subtitle, S["sub"]))

        for kind, payload in self.blocks:
            if kind in ("h1", "h2", "h3"):
                story.append(Paragraph(_esc(payload), S[kind]))
            elif kind == "p":
                story.append(Paragraph(_esc(payload), S["p"]))
            elif kind == "note":
                story.append(Paragraph(_esc(payload), S["note"]))
            elif kind == "ul":
                for x in payload:
                    story.append(Paragraph(_esc(str(x)), S["li"], bulletText="•"))
                story.append(Spacer(1, 4))
            elif kind == "table":
                story.extend(_table(payload, S))
            elif kind == "img":
                story.extend(_image(payload, S))
            elif kind == "pb":
                story.append(PageBreak())

        path.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(
            str(path), pagesize=A4, title=self.title,
            leftMargin=2.0 * cm, rightMargin=2.0 * cm,
            topMargin=1.5 * cm, bottomMargin=1.4 * cm)
        doc.build(story, onFirstPage=_chrome(self.title),
                  onLaterPages=_chrome(self.title))
        return path


# --------------------------------------------------------------------------- #
def _esc(t: str) -> str:
    t = (str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    # lightweight markdown: **bold**  `code`
    import re
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r'<font face="Courier" size="8">\1</font>', t)
    return t


def _table(payload, S):
    df, cap, widths = payload
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:,.3f}".rstrip("0").rstrip("."))
    data = [[Paragraph(_esc(str(c)).replace("_", " "), S["head"]) for c in df.columns]]
    for _, r in df.iterrows():
        data.append([Paragraph(_esc(str(v)) if not pd.isna(v) else "", S["cell"])
                     for v in r])
    avail = 17.0
    if widths:
        w = [x * cm for x in widths]
    else:
        n = len(df.columns)
        first = min(5.6, avail * .34) if n > 2 else avail / n
        rest = (avail - first) / max(n - 1, 1)
        w = [first * cm] + [rest * cm] * (n - 1) if n > 2 else [avail / n * cm] * n
    t = Table(data, colWidths=w, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG]),
        ("GRID", (0, 0), (-1, -1), .4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ]))
    out = [t]
    if cap:
        out.append(Paragraph(_esc(cap), S["cap"]))
    else:
        out.append(Spacer(1, 7))
    return out


def _image(payload, S):
    p, cap, width = payload
    if not p.exists():
        return [Paragraph(f"[missing figure: {p.name}]", S["cap"])]
    from PIL import Image as PILImage
    try:
        w0, h0 = PILImage.open(p).size
    except Exception:
        w0, h0 = 1600, 900
    w = min(width, 17.0) * cm
    h = w * h0 / w0
    if h > 7.6 * cm:
        h = 7.6 * cm
        w = h * w0 / h0
    out = [Image(str(p), width=w, height=h, hAlign="LEFT")]
    if cap:
        out.append(Paragraph(_esc(cap), S["cap"]))
    else:
        out.append(Spacer(1, 7))
    return out


def _chrome(title: str):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(.5)
        canvas.line(2 * cm, A4[1] - 1.25 * cm, A4[0] - 2 * cm, A4[1] - 1.25 * cm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUT)
        canvas.drawString(2 * cm, A4[1] - 1.12 * cm, title[:92])
        canvas.drawRightString(A4[0] - 2 * cm, 1.0 * cm, f"page {doc.page}")
        canvas.drawString(2 * cm, 1.0 * cm,
                          "Social Media Analytics and Sentiment Analysis · SRH "
                          "University of Applied Sciences Heidelberg")
        canvas.restoreState()
    return draw

# assets/

## `srh_template.pptx`

The **official SRH slide template**, as required by the exam brief
("Slides must use the SRH slide template only").

**Provenance.** It is the theme, slide master and 28 slide layouts taken from the
course material distributed on Moodle (`Week(2)-Lab-HandsOn.pptx`). Every slide
of that lecture file was removed; nothing of the lecturer's content remains. What
is left is the template itself:

| part | what it carries |
|---|---|
| `ppt/theme/theme1.xml` | theme **"SRH"** / colour scheme **"SRH Bildung"** / font scheme **"SRH Typo"** |
| `ppt/slideMasters/` | the SRH master — title 30 pt, body 18/16 pt, orange em-dash bullets, slide-number field, the SRH logo mark |
| `ppt/slideLayouts/` | the 28 original SRH layouts, German names intact (`Titelfolie Logo weiß`, `Inhalt`, `Tabelle und Text auf weiss`, `Kapitelfolie farbig`, …) |
| `ppt/tableStyles.xml` | the two SRH table styles (`SRH: Standard-Tabelle`, `SRH: Für Überschrift`) |

Theme colours used by the deck, straight from the file — nothing invented:

| role | hex | used for |
|---|---|---|
| `dk1` / text | `575756` | body text |
| `dk2` | `00699A` | secondary figures |
| `accent1` | `D54407` | the SRH orange — bullets, key numbers, table rules |
| `accent6` | `021E30` | the dark "what we refuse to claim" panels |
| `bg2` 20 % | `EFEEEC` | the light warm-grey stat cards |

`src/s14_deck.py` opens this file, adds slides on its own layouts and writes
`slides/SMA_Presentation.pptx`. **The template is never modified.** If your group
has a newer copy from Moodle, drop it in here under the same name and re-run
`python src/s14_deck.py` — the deck rebuilds on the new master.

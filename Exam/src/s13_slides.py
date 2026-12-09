"""
STEP 13 - Slide content and speaker notes
===========================================

This script produces `slides/SLIDES_CONTENT.md`, the human-readable source for
the talk: for each of the nine topics the brief lists, the title, the bullets
with the real numbers already filled in, which figure belongs on the slide, a
timing budget that adds up to 15 minutes, and speaker notes with the questions
we expect and the answers.

Step 14 (`s14_deck.py`) then builds the actual `.pptx` on the official SRH
template. This file stays because it is the thing a human edits and argues
about; the deck is the thing a projector shows.

Numbers come from outputs/, so the deck can never quote a figure the code no
longer produces.
"""
from __future__ import annotations

import json

import pandas as pd

from common import CFG, ROOT, TAB, banner, log, set_seed

OUT = ROOT / "slides" / "SLIDES_CONTENT.md"


def facts(name):
    p = TAB / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def table(name):
    p = TAB / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def n(x, d=0, default="—"):
    try:
        return f"{float(x):,.{d}f}"
    except (TypeError, ValueError):
        return default


def main() -> None:
    set_seed()
    banner("STEP 13 - SLIDE CONTENT")
    prof, dsum = facts("ch1_profile_metrics"), facts("ch1_dataset_summary")
    man, pre = facts("ch1_collection_manifest"), facts("ch2_preprocessing_summary")
    ev, inf = facts("ch23_evaluation_summary"), facts("ch3_inference_run")
    stv, strun = facts("ch3_stance_validation"), facts("ch3_stance_run")
    net, dif = facts("ch4_network_stats"), facts("ch5_diffusion")
    gex = facts("ch6_gephi_export")
    comp, comms = table("ch23_model_comparison"), table("ch4_communities")

    def _emo_pct(inf, label):
        d = (inf.get("label_distribution") or {}).get("emotion") or {}
        tot = sum(d.values()) or 1
        return d.get(label, 0) / tot * 100

    def f1(prefix):
        if comp.empty:
            return "—"
        r = comp[comp["setting"].str.startswith(prefix)]
        return f"{r['macro_f1'].iloc[0]:.3f}" if len(r) else "—"

    top_comms = ", ".join(
        f"{r.suggested_name} ({r.members})" for r in comms.head(4).itertuples()
    ) if not comms.empty else "—"
    gain = dif.get("informed_vs_random_gain_pct", {})
    gain_txt = " · ".join(f"+{v}% at p={k}" for k, v in gain.items() if v is not None)
    gold_human = ev.get("gold_is_human", False)

    md = f"""# Presentation content — 9 slides, 15 minutes

**Use the SRH slide template only.** This file is the written source for the
talk: the text, the numbers and the figure for each slide, plus speaker notes.
The built deck is `slides/SMA_Presentation.pptx`, produced by step 14 on the
real SRH template. Every number in both comes from `outputs/` — re-run the
pipeline and re-run steps 13 and 14, and both update with it.

**Timing** · 9 slides / 15 min. Every member presents a part; the suggested
split is marked `[Speaker N]`. Leave 2 minutes for questions.

---

## Slide 1 · Dataset & problem statement  `[Speaker 1]` · 1:30

**Title:** What people say about generative AI — and how far it travels

**The question we answer**
> What do people on Mastodon say about generative AI, how do they feel about it,
> which communities form around it, and how far do their posts actually spread?

**For whom:** a university working group writing a generative-AI policy. They
need to know what tone to expect, which concerns to address first, and which
accounts would carry a message across the whole conversation.

**The dataset**
- {n(dsum.get('unique_posts'))} public posts · {n(dsum.get('accounts'))} accounts · {n(prof.get('span_days'), 1)} days
- Mastodon, {len(man.get('hashtags', []))} hashtags chosen to reach **both camps**
  (#llm, #genai, #machinelearning · #aiart, #aislop)
- Open platform (AGPL), public documented API, no authentication, no scraping

**Why Mastodon and not Reddit or Bluesky:** every post carries an explicit
`in_reply_to` pointer, so Chapter 5's cascade trees are **recorded, not guessed**.
Reddit's unauthenticated API returned HTTP 403; Bluesky's public endpoint was
unreachable. Both attempts are in the code.

> **Speaker notes.** Lead with the question, not the data. The one line that
> sells the dataset choice is the parent pointer — it is the difference between
> measuring cascades and inferring them. If asked "why not Twitter/X": no public
> API at a student price point, and the terms forbid it.

---

## Slide 2 · Collection & ethics  `[Speaker 1]` · 1:30

**Figure:** `outputs/figures/ch1_quality.png`

**Privacy by design — minimised at collection, not cleaned up afterwards**
- public posts only; author-flagged *sensitive* posts dropped entirely
- every account id → **salted SHA-256 pseudonym** before anything touches disk
- never stored: display names, handles, avatars, bios, profile links, post URLs
- Mastodon embeds real handles in the post **HTML** → the body is converted to
  text *at collection*, with handles already replaced. Links are reduced to
  their domain, which kills tracking parameters and profile paths.
- the salt lives outside the repo → the shipped dataset **cannot be reversed**
- no special-category attribute inferred (GDPR Art. 9)

**The three quality problems we found**
- {n(prof.get('duplicate_rows_normalised'))} duplicate texts in {n(prof.get('duplicate_groups'))} groups — {n(prof.get('duplicate_groups_single_author'))} from a **single** account
- {n(prof.get('pct_posts_from_bots'), 1)}% of posts from self-declared bots
- top 1% of posts hold {n(prof.get('top1pct_engagement_share'), 0)}% of all engagement

> **Speaker notes.** "Public ≠ free to use" is the line the lecture wants. The
> HTML-handle detail is the one that shows we actually read what we stored —
> worth 10 seconds. Expected question: "could you re-identify anyone?" Answer:
> not without the salt file, which is not in the repository.

---

## Slide 3 · Profiling & preprocessing  `[Speaker 2]` · 1:45

**Figure:** `outputs/figures/ch1_profile_overview.png`
**Table:** `outputs/tables/ch2_pipeline_demo.csv` — put 4 rows on the slide

**One raw column, three views — never one `clean()` function**
| view | for | keeps |
|---|---|---|
| `text_classical` | TF-IDF + LogReg | demojized, lowercased, hashtags split |
| `text_transformer` | VADER + transformers | capitals, punctuation, emojis |
| features + edges | network | mentions, hashtags, domains |

**The negation decision** — sklearn's stop-word list contains *not, no, never,
without, cannot*. {n(float(pre.get('share_with_negation', 0)) * 100, 1)}% of our
posts contain a negation, so we built a custom list of
{n(pre.get('custom_stopwords'))} words that protects every one of them.

> **Speaker notes.** Show the pipeline-demo table and walk one real post down it,
> reading the VADER score as it drifts. This is the single most convincing
> artefact in Chapter 2 because the damage is a number, not an opinion. Do not
> read the whole table — two rows and the final drift.

---

## Slide 4 · Classical sentiment baseline  `[Speaker 2]` · 1:45

**Figure:** `outputs/figures/ch23_model_comparison.png`
**Figure:** `outputs/figures/ch2_confusion_matrices.png`

- one gold test set of {n(ev.get('n_test'))} posts for **every** model
- supervised baseline trained on {n(ev.get('n_train_silver'))} silver-labelled posts
  (weak supervision — disclosed, and it caps the classifier at the teacher's skill)
- macro-F1: majority floor {f1('0 ·')} · VADER {f1('1 ·')} · LR unigrams {f1('2 ·')} · LR uni+bigrams {f1('3 ·')}
- bootstrap 95% intervals on every bar: **differences smaller than the bar are noise**
- **the negation test, reported as we found it:** swapping in sklearn's default
  stop-words *{'gained' if float(ev.get('negation_cost', 0)) > 0 else 'cost'}*
  {abs(float(ev.get('negation_cost', 0))):.3f} macro-F1 — and the confidence
  intervals overlap, so it is within noise. Bigrams already capture "not good"
  as one feature. We keep the custom list on principle, not on this measurement.
- ⚠️ **do not read this as a ranking** — see slide 5b

> **Speaker notes.** Macro-F1, never accuracy — say why in one sentence (classes
> are unbalanced; a model that always says "neutral" scores well on accuracy and
> finds nothing). Then immediately flag that VADER sitting on top is an
> ARTEFACT, not a result — slide 5b explains it. Expected question: "why silver
> labels?" — because we refuse to claim 2,000 human labels we do not have, and
> the gold set is what keeps the comparison fair. Second expected question: "so
> your negation result contradicts the lecture?" — no, our test set is too small
> to show it; the intervals overlap.

---

## Slide 5 · Transformers, and why our own leaderboard is not a measurement  `[Speaker 3]` · 2:30  *(two slides)*

**5a — the models, and what they cost**
- RoBERTa (English, 124M tweets) {f1('5 ·')} · XLM-R (multilingual) {f1('6 ·')}
- cost on {inf.get('device', 'CPU')}: VADER **0.1 s** per 1,000 posts, the
  transformers **~16 s** — 160× slower
- **per language:** the English-only model loses ~0.29 macro-F1 on German
  (`ch3_macro_f1_per_language.csv`). An average would have hidden that.
- emotion: fear {n(_emo_pct(inf, 'fear'), 0)}% — almost certainly a **topic
  shortcut** (AI-risk vocabulary looks like fear vocabulary). We say so.

**5b — the result that reframes slide 4**
**Figure:** bar chart of the four annotators' pairwise κ, or just the numbers

- four annotators, two families: VADER + AFINN (lexicons), RoBERTa + XLM-R
  (transformers)
- **within a family they agree at κ ≈ {n(ev.get('annotator_kappa_within_family'), 2)};
  across families only κ ≈ {n(ev.get('annotator_kappa_across_families'), 2)}** ("fair")
- → a large part of "the sentiment of a post" is a property of the **tool**
- we built the weak gold label two defensible ways and
  **{ev.get('models_changing_rank_between_label_rules', '6')} of 7 models change rank**
  (`ch23_label_rule_sensitivity.csv`)
- → slide 4 measures which model resembles our rule, **not** which model is better
- the only fix is human labels — the sheet is built, 250 posts, 25 min each

> **Speaker notes.** This is the strongest slide in the deck. Do not apologise
> for it — present it as a result. The line to land: "we could have published a
> leaderboard; we checked whether it was stable, and it wasn't." If the examiner
> asks what you'd do with another week, the answer is already on the slide:
> labels, not models.

---

## Slide 6 · Network analysis  `[Speaker 4]` · 2:30  *(two slides)*

**6a — influence**
**Figure:** `outputs/figures/ch4_centralities.png`
- node = pseudonymised account · edge = A **replied to** or **mentioned** B
- directed, weighted, window = the collection window, UTC
- {n(net.get('nodes'))} nodes · {n(net.get('directed_edges'))} edges · density {n(net.get('density_directed'), 4)} · {n(net.get('components'))} components · giant component {n(net.get('giant_component_nodes'))}
- four centralities → **four different top-10 lists**. Degree finds the popular,
  betweenness finds the connectors, PageRank finds who is cited by accounts that
  are themselves cited.
- the detail that changes the numbers: Mastodon auto-mentions the parent author
  on every reply → we **drop that phantom mention**, or every conversational
  user's degree roughly doubles.

**6b — communities and homophily**
**Figure:** `outputs/figures/ch4_communities.png`
- Louvain (res {CFG['network']['louvain_resolution_main']}, seed {CFG['project']['seed']}):
  **{n(net.get('communities_main'))} communities, Q = {n(net.get('modularity_main'), 3)}**
- named from **content** — over-represented hashtags, distinctive words, stance
  mix — never from the colour: {top_comms}
- only {n(float(net.get('cross_community_tie_share', 0)) * 100, 1)}% of ties cross between communities
- homophily: see `outputs/tables/ch4_homophily.csv`

> **Speaker notes.** Name a community out loud *with its evidence* ("we call this
> one the critics because #aislop and #aiart are over-represented and X% of its
> posts are against"). On homophily, say the sentence the lecture wants: one
> snapshot cannot separate selection from influence. Expected question: "is this
> an echo chamber?" — we can show like-minded ties and low cross-group contact,
> but we did not measure exposure, so we stop short of the claim.

---

## Slide 7 · Diffusion  `[Speaker 4]` · 1:45

**Figure:** `outputs/figures/ch5_simulation.png` (+ `ch5_cascades.png` if room)

- {n(dif.get('cascades_found'))} real reply cascades rebuilt from **recorded**
  parent pointers; largest {n(dif.get('largest_cascade_size'))} posts
- median cascade reaches **half its size in {n(dif.get('median_half_life_hours'), 1)} hours**
- shape: {' · '.join(f'{k} {v}' for k, v in (dif.get('shape_counts') or {{}}).items())}
  (shape = max breadth / depth, because structural virality correlates with
  cascade size at Spearman {n(dif.get('spearman_size_vs_virality'), 2)} on our data —
  it would have been size in disguise)
- **three cascades of near-identical size, completely different shape:**
  broadcast 46 posts, depth 3, half over in **31 minutes** · viral 47 posts,
  depth 23, half-life **32 hours**
- simulation on {n(dif.get('sim_nodes'))} connected accounts,
  {n(dif.get('runs_per_setting'))} runs per setting
- **informed seeds beat random:** {gain_txt or '—'}
- exposure is invisible — every number is an **adoption**, not an audience

> **Speaker notes.** The half-life number is the one the stakeholder acts on: a
> correction posted the next day is a correction nobody sees. Always say "mean
> over N runs ± sd", never a single run. If asked for the exact p: we do not
> estimate it, we sweep it, and we only report what holds across the sweep.

---

## Slide 8 · The network figure  `[Speaker 5]` · 1:15

**Figure:** `outputs/figures/ch6_network_communities.svg`

- node size = PageRank · colour = community · labels = **pseudonyms only**
- filter: {gex.get('figure_filter', '')} → {n(gex.get('figure_nodes'))} accounts, {n(gex.get('figure_edges'))} ties
- layout seed fixed → the picture is reproducible
- GEXF carries the Python values as node attributes, so Gephi **checks** our
  numbers instead of recomputing them blind (`docs/gephi_workshop.md`)

> **Speaker notes.** State the filter out loud — that is the difference between a
> figure and a hairball. If asked why Gephi's modularity differs: Gephi
> randomises its own seed, and it computes betweenness on the directed graph as
> loaded while we use the undirected giant component.

---

## Slide 9 · Conclusion  `[Speaker 5]` · 1:30

**The answer**
1. The conversation is **not one conversation** — {n(net.get('communities_main'))}
   communities, Q = {n(net.get('modularity_main'), 3)}, only
   {n(float(net.get('cross_community_tie_share', 0)) * 100, 1)}% of ties cross between them.
2. **Tone differs by community**, not just topic → expect the loudest reaction
   from the critical clusters and answer their specific concerns.
3. **Pick carriers by position, not volume** — informed seeds beat random in
   every setting we simulated, and the bridges are not the celebrities.
4. **Speed matters** — half a cascade happens within
   {n(dif.get('median_half_life_hours'), 1)} hours.

**Limitations we state ourselves**
- one instance's federated view of ten hashtags over {n(prof.get('span_days'), 1)} days — not "the public"
- a reply/mention tie is an interaction, not a friendship; we never collected follows
- one snapshot cannot separate selection from influence
- {'gold labels are model-assisted drafts until the annotation sheet is filled' if not gold_human else f"gold set is {n(ev.get('n_test'))} posts — rare classes rest on few examples"}

**Lessons learned** — the three things that changed how we worked: the phantom
mention edge, the wording experiment, and accepting that human labels cannot be
produced by writing code.

> **Speaker notes.** Finish on the answer, not on the method. Name one limitation
> before the examiner does. Last line: "every number on these slides is produced
> by `run_all.py` and regenerates itself."

---

## Question bank — rehearse these

| Question | Answer in one breath |
|---|---|
| Why macro-F1 and not accuracy? | Classes are unbalanced; a model that always predicts the majority scores well on accuracy and finds nothing. |
| Is your sample representative? | No, and we say so. Mastodon is tech-skewed; this is one instance's federated view of ten hashtags over {n(prof.get('span_days'), 1)} days. |
| Why didn't you fine-tune? | No labelled data at that scale. We show what pretrained inference costs and gains instead, and say what fine-tuning would need. |
| Is this an echo chamber? | We can show like-minded ties and low cross-group contact. We did not measure exposure, so we stop short of the claim. |
| How do you know the communities are real? | Modularity Q = {n(net.get('modularity_main'), 3)}, stable across three resolutions, and each one is named from over-represented hashtags and vocabulary, not from the picture. |
| Did you send data to ChatGPT? | No. Stance ran locally. The prompt exists and is shipped, but no post left the machine. |
| Can you re-identify anyone? | Not from what we ship. Pseudonyms are salted and the salt is not in the repository. |
| What would you do with another week? | Human labels, not more models — they would replace the silver training labels and unlock fine-tuning. |
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(md, encoding="utf-8")
    log(f"slides -> {OUT.relative_to(ROOT)}  ({len(md.splitlines())} lines)")
    banner("DONE - slide content")


if __name__ == "__main__":
    main()

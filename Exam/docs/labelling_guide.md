# Labelling guide - generative AI on Mastodon

Two annotators (A and B) label the same **250 posts** independently.
Do not discuss a post before both of you have labelled it. Afterwards, go
through the disagreements together and fill `adjudicated_*` for those rows only.

Time needed: about 25 minutes each.

---

## Task 1 - SENTIMENT (how the post sounds)

Label the **overall tone of the whole post**, not your own opinion of the topic.

| Label | Use it when | Example |
|---|---|---|
| `positive` | the author expresses approval, enthusiasm, relief, praise | "finally a model that just works" |
| `negative` | the author expresses criticism, anger, worry, disappointment | "another update that breaks everything" |
| `neutral`  | factual, a link, an announcement, a question with no evaluation | "New paper on diffusion models is out" |

Rules, in this order:

1. **Sarcasm counts as the opposite of the literal words.**
   "Great, another chatbot. Just what we needed." -> `negative`
2. **Judge the post, not the link it shares.** A neutral headline about a
   lawsuit stays `neutral` even if the topic sounds bad.
3. **Mixed posts** ("love the tooling, hate the scraping") -> pick the side that
   the author ends on. If genuinely balanced, use `neutral` and write "mixed"
   in `note`.
4. **Emojis and CAPS count.** They are part of the message.
5. If you cannot decide after 15 seconds, choose `neutral` and write why in
   `note`. Those notes are the most valuable part of this exercise - they tell
   us where our label set itself is too coarse.

## Task 2 - STANCE towards **generative AI**

Stance is **not** sentiment. A post can be angry in tone and still be in favour
of generative AI (angry *at the critics*), and a calm post can be against it.

| Label | Use it when |
|---|---|
| `favour`  | the author supports, defends, promotes or recommends generative AI |
| `against` | the author opposes, criticises or warns against generative AI as such |
| `none`    | no position on generative AI, off-topic, pure news, or only about a side issue |

Rules:

1. Judge the **position on generative AI**, not the mood of the post.
2. Criticism of **one company or one product** is not automatically `against`
   generative AI. "OpenAI's pricing is a joke" -> `none` unless the author
   extends it to the technology.
3. Promotional/automated posts advertising an AI product -> `favour`.
4. If unsure, answer `none`. (This mirrors the "unsure -> none" rule from the
   Chapter 3 prompt checklist, so that the humans and the model play by the
   same rules.)

---

## Allowed values - copy these exactly

```
sentiment : positive | neutral | negative
stance    : favour   | none    | against
```

## Workflow

1. Annotator **A** fills `annotator_a_*` in `data/processed/gold_annotation_sheet.csv`.
   The `draft_sentiment` column is the model's suggestion - **check it, do not
   trust it**. Overwrite it whenever you disagree.
2. Annotator **B** fills `annotator_b_*` in
   `data/processed/gold_sheet_annotator_b.csv`. That file is shuffled and has no
   draft column on purpose.
3. Copy B's answers back into the main sheet (match on `post_id`).
4. Fill `adjudicated_*` **only** for rows where A and B differ.
5. Set `gold.mode: human` in `config.yaml`.
6. Re-run `python src/s07_evaluate.py` and `python src/s08_stance_llm.py`.
   Every table and figure regenerates with the human labels and the report's
   Cohen's kappa becomes a real human-vs-model number.

## What we report afterwards

* **human-human Cohen's kappa** - the ceiling. No model can be expected to beat
  the agreement of two people who read the same guideline.
* **model-human Cohen's kappa and macro-F1** for VADER, the two transformers and
  the zero-shot stance model.
* the **disagreement table** - every row where A and B differed, with the reason.
  Chapter 3: "Read the disagreements: is the prompt wrong, or is the label set?"

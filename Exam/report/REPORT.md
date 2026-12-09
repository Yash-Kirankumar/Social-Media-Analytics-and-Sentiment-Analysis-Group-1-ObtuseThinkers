# What people say about generative AI on Mastodon — and how far it travels

*Social Media Analytics and Sentiment Analysis · Group Exam Project · SRH University of Applied Sciences Heidelberg · Prof. Dr. Mehrdad Jalali*


## 1 · Problem statement, dataset and ethics


### 1.1 The question, and who needs the answer

Generative AI is argued about constantly online, but 'people are divided' is not a finding anyone can act on. This study turns one public conversation into something specific enough to use. We ask four linked questions about the same set of posts: what do people say about generative AI, how do they feel about it, which communities do they form around it, and how far do their posts actually travel?

The intended reader is a university working group preparing a generative-AI policy for teaching and assessment. Before they write a word of that policy they need to know three things our data can supply: what tone to expect when the policy is announced, which concerns dominate and therefore have to be addressed first, and which kinds of accounts would actually carry a message across the whole conversation rather than into one corner of it. Everything below is organised around producing those three answers, with the uncertainty attached.


### 1.2 Dataset

We collected 15,666 unique public posts written by 3,920 accounts from Mastodon, via the public hashtag-timeline and status-context endpoints of https://mastodon.social. The collection ran over 10 hashtags chosen to reach both sides of the debate on purpose: builders' tags such as #llm, #genai and #machinelearning alongside critics' tags such as #aiart and #aislop. The window is 30.0 days, 2026-11-01 22:38 to 2026-12-01 22:27 UTC.

Mastodon was chosen over the alternatives for reasons that matter to the analysis rather than to convenience. It is an open-source, AGPL-licensed network whose read endpoints are public and documented, so no terms of service are strained. Crucially, every status carries an explicit in_reply_to pointer, which means Chapter 5's cascade trees can be reconstructed from recorded parent links instead of being guessed from timestamps — the lecture's 'inferred paths as facts' mistake is one we simply never have to make. Reddit's unauthenticated JSON API answered HTTP 403 and Bluesky's public endpoint was unreachable from our network; both attempts are recorded in the collection script so the choice is auditable.


### 1.3 Data profile

| Field                  | Finding                                                                                                                                |
|:-----------------------|:---------------------------------------------------------------------------------------------------------------------------------------|
| Dataset & source       | Mastodon (https://mastodon.social), public hashtag timelines + reply trees; 10 hashtags                                                |
| Licence / terms        | Public API, no authentication, AGPL platform; public posts only                                                                        |
| Size (posts x columns) | 15,666 x 29                                                                                                                            |
| Accounts               | 3,920                                                                                                                                  |
| Time range (UTC)       | 2026-11-01 22:38 -> 2026-12-01 22:27  (30.0 days)                                                                                      |
| Missing values (top 2) | parent_user_id 12685 (by design) · parent_post_id 12648 (by design)                                                                    |
| Duplicates             | 1,266 rows in 382 groups; 278 groups come from one account (bot/campaign)                                                              |
| Languages              | en 68.1% · de 8.8% · ja 8.3% · fr 3.0% · ru 1.7%                                                                                       |
| Median text length     | 221 characters / 29 words                                                                                                              |
| Engagement             | median 0, top 1% of posts hold 50% of it                                                                                               |
| Automation             | 23.5% of posts from bot-flagged accounts                                                                                               |
| Network                | 2,710 weighted edges between 3,920 accounts                                                                                            |
| One ethics risk        | Public != free to use. Posts are personal data (GDPR). Mitigation: salted pseudonyms, no handles/avatars/bios stored, aggregates only. |
| One bias risk          | Platform + API bias: one instance's federated view of ten hashtags over 30.0 days. Mastodon users are not 'the public'.                |
| Research question      | What do people on Mastodon say about generative AI, how do they feel, which communities form, and how far do their posts spread?       |

*Table 1 · the Lab 1.1 profile card, generated by src/s03_profile.py.*

Three quality problems showed up immediately and shaped everything after. First, duplication: 1,266 posts are textual duplicates in 382 groups, and 278 of those groups come from a single account — automated feeds and cross-posts, not conversation. Second, language: the declared scope of English and German covers 76.9% of posts, so an English-only lexicon is structurally unable to read part of our data. Third, automation: 23.5% of posts come from accounts that declare themselves bots, and engagement is extremely skewed — the top 1% of posts carry 50% of all interactions.

![Figure 1 · volume over time, text length, language mix and the engagement distribution.](../outputs/figures/ch1_profile_overview.png)

*Figure 1 · volume over time, text length, language mix and the engagement distribution.*

![Figure 2 · the three quality problems: missingness, duplicate groups, and the share of automated accounts.](../outputs/figures/ch1_quality.png)

*Figure 2 · the three quality problems: missingness, duplicate groups, and the share of automated accounts.*


### 1.4 Ethics and GDPR

Public does not mean free to use: a public post is still personal data. We therefore minimised at the moment of collection rather than cleaning up afterwards. Only posts with public visibility are stored; posts the author flagged as sensitive are discarded entirely; every account identifier is replaced by a salted SHA-256 pseudonym before anything is written to disk; and display names, usernames, avatars, biographies, profile links and post URLs are never stored at all.

Two details go beyond the brief and are worth stating. Mastodon returns the post body as HTML with real handles embedded in the mention markup, so the body is converted to text at collection time with every handle already replaced by its pseudonym — otherwise the claim 'no handle reaches disk' would be false. And links are reduced to their domain, which removes tracking parameters and any profile path that could carry an identity. The salt lives outside the repository, so the shipped dataset cannot be reversed by anyone who does not hold it. No special-category attribute (GDPR Art. 9) is inferred anywhere in this project.


## 2 · Preprocessing and the classical sentiment baseline


### 2.1 Cleaning is a modelling decision, not a chore

We do not have one clean() function. We have one raw column that is never edited and three views derived from it, because the three consumers want incompatible things. TF-IDF counts tokens, so it needs emojis turned into words and capitals folded away. VADER and the transformers read the post, so they need the capitals, the punctuation and the emojis that VADER has explicit rules for and that a transformer learned from millions of posts. The network does not read the text at all — it needs the mentions that the other two views replace with a placeholder.

The cost of getting this wrong is measurable rather than theoretical. Table 2 takes one real post from our data through a textbook cleaning pipeline and scores it with VADER after every step.

| step                   | text after the step                                                                                            |   VADER |   drift vs raw |
|:-----------------------|:---------------------------------------------------------------------------------------------------------------|--------:|---------------:|
| 0 · raw post           | Another reason why i do not trust these very rich ai companies cause you can see all these people who were mos |  -0.59  |          0     |
| 1 · remove URLs        | Another reason why i do not trust these very rich ai companies cause you can see all these people who were mos |  -0.59  |          0     |
| 2 · remove mentions    | Another reason why i do not trust these very rich ai companies cause you can see all these people who were mos |  -0.59  |          0     |
| 3 · remove hashtags    | Another reason why i do not trust these very rich ai companies cause you can see all these people who were mos |  -0.034 |          0.556 |
| 4 · remove emojis      | Another reason why i do not trust these very rich ai companies cause you can see all these people who were mos |   0.396 |          0.986 |
| 5 · lowercase          | another reason why i do not trust these very rich ai companies cause you can see all these people who were mos |   0.396 |          0.986 |
| 6 · remove punctuation | another reason why i do not trust these very rich ai companies cause you can see all these people who were mos |   0.396 |          0.986 |
| 7 · default stop-words | reason trust rich ai companies cause people likely loyal customers fool ht                                     |   0.796 |          1.386 |

*Table 2 · one real post through a standard cleaning pipeline. Each row deletes something a sentiment model was using.*


### 2.2 The negation decision

scikit-learn's built-in English stop-word list contains not, no, never, without and cannot. Applying it would turn 'the model is not good' into 'model good'. We therefore built a custom list of 358 words — the standard list plus a small set of German function words, minus every negation in either language. 25.2% of our posts contain a negation, so this is not a marginal choice, and section 2.4 measures exactly what it is worth.


### 2.3 The cleaning log

| step                           |   rows_after |   rows_removed | reason                                                               |
|:-------------------------------|-------------:|---------------:|:---------------------------------------------------------------------|
| 0 · collected posts            |        15666 |              0 | unique posts from step 2                                             |
| 1 · drop near-empty posts      |        15499 |            167 | < 15 chars: link-only or hashtag-only posts                          |
| 2 · deduplicate text           |        14682 |            817 | identical text_classical; 817 copies removed                         |
| 3 · apply language scope       |        11575 |           3107 | keep ['en', 'de']; VADER and the English models cannot read the rest |
| 4 · >= 3 tokens after cleaning |        11542 |             33 | a 2-word bag of words cannot support TF-IDF                          |

*Table 3 · every filter, how many rows it removed, and why. Generated by src/s04_preprocess.py.*


### 2.4 Baseline results

Evaluation uses one gold test set of 250 posts for every model in this report — the same posts, the same metric, as the lecture requires. Those labels are model-assisted DRAFT labels (see section 3.3 - the human annotation is the one outstanding step). The supervised classifier is trained on 11,292 remaining posts carrying silver labels from the multilingual transformer. That is weak supervision and we disclose it plainly, because it has one unavoidable consequence: the student cannot beat the teacher, so the TF-IDF classifier's ceiling is the transformer's accuracy. Scoring everything on gold rather than on the silver labels is what keeps the comparison meaningful.

| setting                                    |   macro_f1 |   ci_low |   ci_high |   accuracy |   f1_negative |   f1_neutral |   f1_positive |   vocab |
|:-------------------------------------------|-----------:|---------:|----------:|-----------:|--------------:|-------------:|--------------:|--------:|
| 0 · majority class                         |      0.196 |    0.175 |     0.215 |      0.416 |         0     |        0.588 |         0     |     nan |
| 1 · VADER (lexicon)                        |      0.802 |    0.751 |     0.851 |      0.8   |         0.855 |        0.739 |         0.812 |    7500 |
| 2 · LR · unigrams                          |      0.585 |    0.524 |     0.649 |      0.584 |         0.663 |        0.533 |         0.559 |   17642 |
| 3 · LR · uni + bigrams                     |      0.588 |    0.525 |     0.65  |      0.588 |         0.659 |        0.554 |         0.551 |   40883 |
| 4 · LR · uni + bigrams, DEFAULT stop-words |      0.606 |    0.541 |     0.668 |      0.604 |         0.658 |        0.57  |         0.59  |   42539 |
| 5 · RoBERTa (English, pretrained)          |      0.624 |    0.556 |     0.681 |      0.644 |         0.682 |        0.672 |         0.52  |   50265 |
| 6 · XLM-R (multilingual, pretrained)       |      0.542 |    0.479 |     0.606 |      0.56  |         0.662 |        0.559 |         0.404 |  250002 |

*Table 4 · every setting on the same gold test set. ci_low/ci_high are a bootstrap 95% interval: differences smaller than the interval are noise.*

![Figure 3 · macro-F1 with bootstrap confidence intervals.](../outputs/figures/ch23_model_comparison.png)

*Figure 3 · macro-F1 with bootstrap confidence intervals.*

![Figure 4 · confusion matrices. Look at the matrix before trusting the number.](../outputs/figures/ch2_confusion_matrices.png)

*Figure 4 · confusion matrices. Look at the matrix before trusting the number.*

> A result that went against our expectation, reported as we found it: swapping our custom stop-word list for scikit-learn's default is worth 0.018 macro-F1 - and the two confidence intervals overlap, so the difference is within noise on a 250-post test set. The lecture's warning about deleting 'not', 'no' and 'never' is sound in principle, and our data is simply not large enough to demonstrate it. We keep the custom list because the argument for it does not depend on this measurement.


## 3 · Transformers, stance and validation


### 3.1 Which models, and why

We ran three pretrained models by inference rather than fine-tuning, because we have no large labelled set of our own and the honest alternative to 'fine-tune on 2,000 labels' is 'do not pretend to have 2,000 labels'. For sentiment we used cardiffnlp/twitter-roberta-base-sentiment-latest (English, pretrained on roughly 124M tweets) and cardiffnlp/twitter-xlm-roberta-base-sentiment (multilingual). Running both is the point: the lecture insists on reporting macro-F1 per language because an average hides a model that fails on German, and with two models we can show that instead of asserting it. For emotion we used j-hartmann/emotion-english-distilroberta-base, because 'negative' is not actionable while 'this negativity is anger, not fear' is.

Compute cost on mps: vader 0.1s per 1,000 posts · roberta_en 14.0s per 1,000 posts · xlmr_multi 18.2s per 1,000 posts · emotion 8.5s per 1,000 posts. The two sentiment transformers agree on 75.7% of posts, which is itself a useful measure of how stable 'the' sentiment of a short post really is.

| model                             |    de |    en |
|:----------------------------------|------:|------:|
| LR uni+bigrams                    | 0.615 | 0.585 |
| LR uni+bigrams, default stopwords | 0.556 | 0.605 |
| LR unigrams                       | 0.615 | 0.582 |
| Majority class                    | 0.213 | 0.193 |
| RoBERTa (en)                      | 0.368 | 0.654 |
| VADER                             | 0.803 | 0.806 |
| XLM-R (multi)                     | 0.335 | 0.571 |

*Table 5 · macro-F1 per language on the gold set.*


### 3.2 How much do annotators agree at all?

Before comparing models it is worth asking how well four reasonable annotators agree with each other, because that bounds how precise any of the numbers above can be. Across all scored posts the two lexicons agree with each other at Cohen's kappa 0.602, and the two transformers agree with each other at a similar level - but ACROSS the two families agreement collapses to 0.240, which is 'fair' at best. A large part of what we casually call 'the sentiment of a post' is a property of the tool, not of the post.

| annotator_a   | annotator_b   |   cohens_kappa |   observed_agreement | same_family   |
|:--------------|:--------------|---------------:|---------------------:|:--------------|
| vader         | afinn         |          0.669 |                0.779 | True          |
| roberta       | xlmr          |          0.534 |                0.757 | True          |
| afinn         | xlmr          |          0.262 |                0.514 | False         |
| afinn         | roberta       |          0.24  |                0.501 | False         |
| vader         | xlmr          |          0.237 |                0.47  | False         |
| vader         | roberta       |          0.222 |                0.459 | False         |

*Table 6 · pairwise Cohen's kappa between the four annotators. No gold labels are needed for this.*


### 3.3 The leaderboard is not yet a measurement

The weak label can be built from those same four annotators in more than one defensible way. We built it both ways - a mean of their polarities, and a strict majority with ties going to neutral - and scored every model against both. 6 of 7 models change rank. The ordering in Table 4 therefore measures which model most resembles the rule we happened to pick, not which model is better. We report it with that caveat attached rather than presenting a ranking we cannot defend.

| model                             |   majority_tie_neutral |   mean_polarity |   rank_mean_polarity |   rank_majority |   rank_moved |
|:----------------------------------|-----------------------:|----------------:|---------------------:|----------------:|-------------:|
| VADER                             |                  0.581 |           0.802 |                    1 |               3 |            2 |
| RoBERTa (en)                      |                  0.843 |           0.624 |                    2 |               1 |            1 |
| LR uni+bigrams, default stopwords |                  0.531 |           0.606 |                    3 |               4 |            1 |
| LR uni+bigrams                    |                  0.516 |           0.588 |                    4 |               5 |            1 |
| LR unigrams                       |                  0.515 |           0.585 |                    5 |               6 |            1 |
| XLM-R (multi)                     |                  0.727 |           0.542 |                    6 |               2 |            4 |
| Majority class                    |                  0.27  |           0.196 |                    7 |               7 |            0 |

*Table 7 · the same models, two defensible weak-label rules, and how far each model moves.*

> This is the strongest argument in the report for why the human gold set is not optional. Two reasonable people building the same weak label from the same four annotators would publish different conclusions about which model to deploy.


### 3.4 Stance is not sentiment

Our stakeholder cares about positions, not moods, so we added a stance task with the target 'generative AI' and the labels favour, against and none. A post can be furious in tone and still be in favour of generative AI — furious at its critics. Stance was classified zero-shot with facebook/bart-large-mnli, which turns every candidate label into a hypothesis and asks whether the post entails it.

We deliberately did not send posts to a commercial LLM API. The course rule is explicit — no personal data to external APIs without a GDPR check — and posts are personal data even when public. A local NLI model keeps every post on our own machine. The LLM route is still built and documented: the prompt in prompts/stance_prompt.txt follows the Chapter 3 checklist (role, label definitions, an unsure-to-none rule, a few-shot example, JSON output), and src/s08_stance_llm.py accepts externally produced labels with --llm-csv and validates them with exactly the same machinery.

Zero-shot output is extremely sensitive to how the labels are phrased, which the lecture flags and which we measured rather than assumed. Three wordings of the same question move the share of posts classified 'against' by 22.8 percentage points. We selected the wording that agrees best with the gold labels and report the spread, because the spread is the finding.

![Figure 5 · same model, same posts, three label wordings.](../outputs/figures/ch3_stance_wording.png)

*Figure 5 · same model, same posts, three label wordings.*


### 3.5 Validating the stance labels - a negative result

| Item                           | Value                            |
|:-------------------------------|:---------------------------------|
| Annotator validated            | zero-shot NLI (C · explicit)     |
| Gold label source              | none - awaiting human annotation |
| Posts compared                 | 0                                |
| Labels changed on re-run of 20 | 0                                |

*Table 8 · validating the stance annotator.*


**Verdict: the zero-shot stance classifier does not work here**

Three checks decide it, and none of them needs gold labels. First, the share of posts labelled 'against' moves by 22.8 percentage points across five hypothesis wordings. Second, those wordings agree with each other at only Cohen's kappa 0.433. Third, and decisively, we used the hashtags as an external check: posts carrying an openly critical tag such as #aislop or #aiart should be labelled 'against' far more often than posts carrying builders' tags such as #llm or #genai. The gap is only 11.3 percentage points. Whatever the model is measuring, it is closer to topical relevance than to position.

We therefore report stance as a negative result and exclude it from the Chapter 4 node attributes, rather than launder an unreliable label into an authoritative-looking homophily number. Sentiment and emotion carry that load instead. The ten most confident contradictions are listed in outputs/tables/ch3_stance_confident_errors.csv. This is the Chapter 3 lesson in its strongest form: zero-shot needs no training, and it always needs validation - and sometimes validation says no.

> Honest status. The gold sheet (250 posts, two independent annotator columns, a shuffled second copy and a written labelling guide) is generated and ready, but the human labels are not yet filled in. Until they are, every kappa above is model-versus-model agreement, not model-versus-human, and is labelled as such in every table. Filling the sheet and setting gold.mode: human in config.yaml regenerates this whole section with real human agreement, including the human-human ceiling.


## 4 · Influence, communities and homophily


### 4.1 Network definition

| Item          | Value                                                          |
|:--------------|:---------------------------------------------------------------|
| Nodes         | pseudonymised accounts that posted at least once in the window |
| Edges         | A → B if A replied to a post by B, or mentioned B in a post    |
| Direction     | directed — mentioning is not the same as being mentioned       |
| Weight        | number of interactions between the pair                        |
| Time window   | 2026-11-01 22:38 to 2026-12-01 22:27 UTC                       |
| Nodes / edges | 2,102 / 2,551                                                  |

*Table 7 · the five design decisions every later metric inherits.*

One detail changes the numbers enough to be worth a sentence. Mastodon automatically prepends a mention of the parent author to every reply. Built naively, each reply would therefore produce two edges — a reply edge and a phantom mention edge — and the mention network's weights would roughly double for exactly the most conversational users. We drop the parent author from the mention list of a reply, and we remove self-loops, counting them separately because the count tells us how much of the 'conversation' is one person continuing their own thread.


### 4.2 Whole-network measures

| Item                      | Value   |
|:--------------------------|:--------|
| nodes                     | 2,102   |
| directed edges            | 2,551   |
| density directed          | 0.0006  |
| avg degree                | 2.0409  |
| components                | 313     |
| giant component nodes     | 995     |
| avg clustering undirected | 0.1669  |
| reciprocity               | 0.3183  |
| diameter giant            | 25      |
| avg shortest path giant   | 8.0360  |

*Table 8 · graph-level statistics. Path measures are computed on the giant component, because a distance to an unreachable node is undefined.*


### 4.3 Influence — four centralities, four answers

Degree finds the accounts that receive the most attention, betweenness finds the brokers everything has to pass through, closeness finds who can reach everyone in the fewest steps, and PageRank finds who is pointed at by accounts that are themselves pointed at. They disagree, and the disagreement is the useful part: an account ranked far higher by PageRank than by raw mentions is cited by accounts that matter rather than by many accounts, and an account ranked far higher by betweenness than by degree is a connector rather than a celebrity. Both types are listed in outputs/tables/ch4_top_users.csv and both are more useful to our stakeholder than the loudest account in the data.

![Figure 6 · the four centralities produce four different top-10 lists on the same graph.](../outputs/figures/ch4_centralities.png)

*Figure 6 · the four centralities produce four different top-10 lists on the same graph.*


### 4.4 Communities, named from their content

Louvain at resolution 1.0 gives 33 communities with modularity Q = 0.918; the sensitivity to resolution is reported in outputs/tables/ch4_louvain_resolutions.csv. Every community is named from the content its members actually posted — the hashtags that are over-represented inside it relative to the rest of the graph, its distinctive vocabulary, its stance mix and its language mix — never from the colour it happened to get on the picture.

| suggested_name                       |   members |   posts | top_hashtags                                                                                 |   pct_negative |   neg_vs_corpus_pp | main_language   |
|:-------------------------------------|----------:|--------:|:---------------------------------------------------------------------------------------------|---------------:|-------------------:|:----------------|
| #artificialintelligence              |        81 |     696 | #artificialintelligence, #ai, #steamdeck, #pcgaming, #datascience, #linux                    |           30.9 |                3.4 | en              |
| #kunstlicheintelligenz · de-language |        65 |     205 | #kunstlicheintelligenz, #wissenschaft, #journal, #kiupdate, #sprachverarbeitung, #wirtschaft |           29.8 |                2.3 | de              |
| #ensloppification · critical         |        48 |     105 | #ensloppification, #freesoftware, #noslop, #ct, #dev, #floss                                 |           53.1 |               25.7 | en              |
| #system · critical                   |        43 |      99 | #system, #economy, #society, #meme, #consumer, #future                                       |           44.9 |               17.4 | en              |
| #aislop · upbeat                     |        41 |      54 | #aislop, #ai                                                                                 |           13.7 |              -13.7 | en              |
| #generativeai                        |        41 |     539 | #generativeai, #tech, #retro, #techhistory, #software, #memorylane                           |           15.3 |              -12.2 | en              |
| #aipsychosis · critical              |        41 |      80 | #aipsychosis, #nvidia, #aislop, #technology, #tech, #news                                    |           51.4 |               23.9 | en              |
| #ki · de-language                    |        40 |      99 | #ki, #anthropic, #llm, #aislop, #ai                                                          |           32.7 |                5.2 | de              |

*Table 10 · the largest communities with the evidence used to name them. neg_vs_corpus_pp is how much more negative the community is than the corpus average.*

![Figure 7 · community size and the tone inside each one.](../outputs/figures/ch4_communities.png)

*Figure 7 · community size and the tone inside each one.*


### 4.5 Homophily

| attribute          |   nodes_with_attribute |   edges_considered |   assortativity |   pct_ties_within_same_value |
|:-------------------|-----------------------:|-------------------:|----------------:|-----------------------------:|
| main_language      |                   1658 |               1914 |           0.829 |                         93.1 |
| dominant_sentiment |                   1487 |               1716 |           0.14  |                         49.6 |
| is_bot             |                   1708 |               2045 |           0.083 |                         99   |
| degree (numeric)   |                   2102 |               2551 |          -0.177 |                        nan   |

*Table 10 · attribute assortativity. +1 means ties stay inside a group, 0 means random mixing, −1 means opposites attract.*

Assortativity measures how much like connects with like, and it cannot tell us why. One snapshot cannot separate selection — similar people choose to talk to each other — from influence — people who talk become similar. That separation needs the same accounts observed over time, which we do not have, so we report the number and refuse the causal claim.


## 5 · Information diffusion


### 5.1 Real cascades

We rebuilt 401 genuine reply cascades of three or more posts from recorded parent pointers. The largest reached 47 posts and the median cascade reaches half its eventual size within 0.92 hours. Each cascade is measured with the five metrics from the lecture — size, depth, maximum breadth, duration and half-life — plus structural virality, the average distance between any two users in the tree, which separates broadcast (one account, many direct replies) from viral (chains of person-to-person spread).

One correction to our own method belongs here. Structural virality is the metric the lecture asks for and we report it, but on our data it correlates with cascade size at Spearman 0.96: a four-post cascade is not allowed to be deep, so splitting cascades by raw virality would have been splitting them by size and calling it shape. The shape LABEL therefore uses maximum breadth divided by depth - the lecture's own picture of the two archetypes, broadcast being flat and wide and viral being deep and narrow, expressed as a number a small cascade can still earn. Its correlation with size is -0.08.

Shape distribution: viral 229 · mixed 119 · broadcast 53. 356 replies point at a parent outside our sample; those start truncated trees and are counted separately rather than reported as complete cascades.

| cascade_id   | shape     |   size |   depth |   max_breadth |   breadth_depth_ratio |   duration_h |   half_life_h |   structural_virality |
|:-------------|:----------|-------:|--------:|--------------:|----------------------:|-------------:|--------------:|----------------------:|
| ud593ef0f    | viral     |     47 |      23 |             5 |                  0.22 |        33.52 |         32.19 |                  8.6  |
| u92483d12    | broadcast |     46 |       3 |            36 |                 12    |        32.8  |          0.52 |                  2.41 |
| u09094ce3    | mixed     |     45 |       6 |            15 |                  2.5  |        26.22 |          4.55 |                  4.27 |

*Table 9 · three cascades of almost identical size and completely different shape. The broadcast reaches half its eventual size in minutes; the viral one takes a day and a half.*

![Figure 8 · size against depth, the broadcast-versus-viral spread, and how quickly half a cascade happens.](../outputs/figures/ch5_cascades.png)

*Figure 8 · size against depth, the broadcast-versus-viral spread, and how quickly half a cascade happens.*


### 5.2 Simulation: who should post first?

The question our stakeholder actually has is not how far a post went, but how far a post would go. We simulated Independent Cascade and Linear Threshold on the 995-account giant component, 2,000 runs per setting, comparing four ways of choosing three seed accounts: at random, by degree, by PageRank, and community-aware (the best-connected account in each of the three largest communities).

Across the whole range of activation probabilities, informed seeds beat random seeds by 215.3% at p=0.05 · 340.9% at p=0.1 · 330.2% at p=0.2 · 310.7% at p=0.3. That ordering is the result that holds; the exact reach numbers depend on p, which we sweep rather than estimate.

![Figure 9 · Independent Cascade (mean ± 1 sd over thousands of runs) and the Linear Threshold tipping point.](../outputs/figures/ch5_simulation.png)

*Figure 9 · Independent Cascade (mean ± 1 sd over thousands of runs) and the Linear Threshold tipping point.*


**What these numbers do not say**

- Exposure is invisible. We observe ADOPTIONS (replies), never who merely saw a post - Chapter 5 slide 8. Every reach number is an adoption count, not an audience.
- Boosts are only in the data when they surfaced in a hashtag timeline; Mastodon does not expose the boosters of a post without authentication. Our cascades are therefore REPLY cascades.
- p and theta are not estimated from data; they are swept across a range, and the conclusion is only what holds across the range.
- Order is not cause. A user posting after their contact did is not evidence that the contact caused it (homophily, Chapter 4).


## 6 · Visual communication

The network figure follows the six rules from the lecture: one variable to size (PageRank), one to colour (community), labels only on the handful of accounts we actually discuss, weak edges filtered and the filter declared in the caption, a fixed layout seed, and the numbers printed beside the picture. The filter is giant component, degree >= 2, top 600 by degree, which reduces the drawing to 474 accounts and 752 ties. The unfiltered graph still ships as GEXF, so nothing is hidden — the filter is a presentation choice, not a data choice. All labels are pseudonyms by construction.

![Figure 10 · the conversation, coloured by community. Node size is PageRank.](../outputs/figures/ch6_network_communities.png)

*Figure 10 · the conversation, coloured by community. Node size is PageRank.*

Both GEXF files carry the Python values as node attributes — community, the four centralities, cross-community ties, post count, bot flag, language, dominant sentiment and stance. That is what makes the Gephi step a check rather than a repetition: Gephi recomputes modularity and betweenness with its own implementation and its own seed, and the two sets of numbers can be compared directly. docs/gephi_workshop.md contains the step-by-step procedure and the comparison table, including the three reasons the two tools are expected to disagree slightly.


## 7 · The answer, limitations and reflection


### 7.1 What we can tell the working group

The conversation about generative AI on Mastodon is not one conversation. It separates into 33 communities with modularity Q = 0.918, only 5.1% of ties cross between them, and the communities differ in tone rather than merely in topic. A message announcing a policy will therefore not reach 'the conversation'; it will land in one part of it.

Three practical consequences follow. First, expect the loudest reaction from the critical communities and prepare for the specific concerns named in their distinctive vocabulary, not for generic objections. Second, pick carriers by position rather than by volume: the simulation shows informed seeds consistently outperforming random ones, and the accounts that bridge communities are not the accounts with the most mentions. Third, expect speed: the median cascade reaches half its size within hours, so a correction posted the next day is a correction nobody sees.


### 7.2 Limitations — what we could not fix or prove

- One instance's federated view of ten hashtags - not all of Mastodon, and certainly not 'the public'.
- A reply/mention tie is an INTERACTION, not a friendship or a follow. We never collected the follower graph.
- One snapshot cannot separate selection (similar people connect) from influence (connected people become similar) - Chapter 4 slide 38.
- Betweenness and closeness are computed on the giant component only; nodes outside it have no defined distance.
- Bot-flagged accounts are kept but reported separately; the flag is self-declared on Mastodon, so it under-counts automation.
- The gold labels are model-assisted drafts until the group completes the annotation sheet; the kappa figures are flagged accordingly.
- The supervised baseline is trained on silver labels from a transformer, so it is bounded by that transformer's accuracy. It measures how much of the teacher a cheap linear model can absorb, not what a model trained on human labels would do.
- Step 1 reads a live timeline, so re-running it collects a different window. Steps 2-12 are fully deterministic under the fixed seed; the collection is the one irreproducible part and the raw snapshot is shipped so the rest can be reproduced exactly.


### 7.3 Reflection

The three things that changed our approach as we worked were all methodological rather than technical. The first was discovering that the automatic reply-mention on Mastodon was doubling our edge weights; it was invisible in the totals and only showed up when the most conversational accounts had implausibly high mention degree. The second was the wording experiment on zero-shot stance: we had intended to pick a phrasing and move on, and measuring three instead turned a hidden assumption into a reported number. The third was accepting that we could not produce human gold labels by writing code, which is why the annotation sheet, the guide and the adjudication workflow exist as a deliverable rather than as a paragraph promising that labelling happened.

If we had another week we would spend it on labels rather than on models. A second annotated batch would let us replace the silver training labels for the classical baseline, tighten the bootstrap intervals, and — most valuable — fine-tune a model on our own domain, which Chapter 3 shows is where the real gain over pretrained inference comes from.


**Who did what**

[Fill in before submission: one line per group member, naming the chapter each person owns in the presentation and the part of the analysis they carried. Every member presents a part, so the split here should match the speaking order.]


---


## Appendix


### A · Data card and ethics statement

| Item                    | Value                                                                                                                                                                 |
|:------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Source                  | https://mastodon.social, public endpoints /api/v1/timelines/tag/:tag, /api/v1/statuses/:id/context                                                                    |
| Authentication          | none (public endpoints)                                                                                                                                               |
| Hashtags                | #ai, #artificialintelligence, #generativeai, #genai, #chatgpt, #llm, #openai, #aiart, #aislop, #machinelearning                                                       |
| Collected (UTC)         | 2026-12-01T22:45:13                                                                                                                                                   |
| Statuses written        | 20,326                                                                                                                                                                |
| Unique posts / accounts | 15,666 / 3,920                                                                                                                                                        |
| Licence                 | Mastodon is AGPL-3.0 software; posts are public content collected under the instance's public API                                                                     |
| Legal basis             | research/educational use of public data, minimised and pseudonymised at collection (GDPR Art. 5(1)(c), Art. 4(5))                                                     |
| Pseudonymisation        | salted SHA-256, 8 hex characters; salt stored outside the repository                                                                                                  |
| Not stored              | display_name, username, acct, avatar, header, profile note/bio, profile fields, status URL, status URI, raw content HTML, full link paths (domain kept, path dropped) |
| Special categories      | none inferred or stored (GDPR Art. 9)                                                                                                                                 |
| Re-identification risk  | low: no handles, URLs or display names in any shipped file; network positions are reported in aggregate                                                               |


### B · Cleaning log

| step                           |   rows_after |   rows_removed | reason                                                               |
|:-------------------------------|-------------:|---------------:|:---------------------------------------------------------------------|
| 0 · collected posts            |        15666 |              0 | unique posts from step 2                                             |
| 1 · drop near-empty posts      |        15499 |            167 | < 15 chars: link-only or hashtag-only posts                          |
| 2 · deduplicate text           |        14682 |            817 | identical text_classical; 817 copies removed                         |
| 3 · apply language scope       |        11575 |           3107 | keep ['en', 'de']; VADER and the English models cannot read the rest |
| 4 · >= 3 tokens after cleaning |        11542 |             33 | a 2-word bag of words cannot support TF-IDF                          |


### C · Labelling guide and agreement

The full guide is in docs/labelling_guide.md: label definitions for both tasks, the ordered decision rules, the allowed values, and the A/B/adjudication workflow. Agreement figures are in outputs/tables/ch3_stance_validation.json and section 3.3 above.


### D · Network definition and GEXF

Node and edge definitions are in Table 7. The exported graphs are outputs/gephi/network_full.gexf (complete) and outputs/gephi/network_figure.gexf (the filtered view behind Figure 10), both carrying the Python values as node attributes. Layout for the rendered figure: networkx spring_layout, seed 42, 320 iterations, edge weights used.


### E · AI and LLM use statement

- Stance classification used facebook/bart-large-mnli locally, zero-shot, temperature not applicable (deterministic NLI). Accessed 2026-12-02. No post was sent to any external service.
- Sentiment and emotion used cardiffnlp/twitter-roberta-base-sentiment-latest, cardiffnlp/twitter-xlm-roberta-base-sentiment and j-hartmann/emotion-english-distilroberta-base by local inference. Accessed 2026-12-02.
- The LLM prompt that would be used for the API route is reproduced in full in prompts/stance_prompt.txt; it was written to the Chapter 3 checklist and is included for transparency even though the API route was not used.
- Draft labels in the annotation sheet were produced by the multilingual transformer as labelling support. They are clearly separated from the annotator columns and are overwritten by the humans.
- A large language model was used as a coding and writing assistant while building this project. All analytical decisions, all parameter choices and all interpretations are the group's own, and every number in this report is produced by the committed code.


### F · Reproducing this study

- python -m venv .venv && pip install -r requirements.txt
- python run_all.py --collect   (re-collects a fresh window)
- python run_all.py             (re-runs steps 2-12 on the shipped snapshot)
- Global seed 42; every analytical parameter is in config.yaml.
- Code: [paste your GitHub URL here before submission]

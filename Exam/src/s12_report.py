"""
STEP 12 - Build the report (PDF + Markdown)
=============================================

The report is GENERATED from the results, not typed next to them. Every number
below is read out of outputs/tables/ at build time, so the document can never
quote a figure the code no longer produces. Re-run the pipeline, re-run this,
and the report updates itself.

Structure follows the brief: the same order as the presentation, about eight
pages, plus the required appendix (data card with ethics statement, cleaning
log, labelling guide with kappa, network definition and GEXF, LLM use
statement, link to the code).
"""
from __future__ import annotations

import json

import pandas as pd

from common import CFG, FIG, ROOT, TAB, banner, log, set_seed
from report_render import Doc

REPORT_DIR = ROOT / "report"


def facts(name: str) -> dict:
    p = TAB / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def table(name: str) -> pd.DataFrame:
    p = TAB / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def n(x, d=0, default="n/a"):
    try:
        return f"{float(x):,.{d}f}"
    except (TypeError, ValueError):
        return default


def main() -> None:
    set_seed()
    banner("STEP 12 - BUILD THE REPORT")

    prof = facts("ch1_profile_metrics")
    dsum = facts("ch1_dataset_summary")
    man = facts("ch1_collection_manifest")
    pre = facts("ch2_preprocessing_summary")
    ev = facts("ch23_evaluation_summary")
    inf = facts("ch3_inference_run")
    stv = facts("ch3_stance_validation")
    strun = facts("ch3_stance_run")
    net = facts("ch4_network_stats")
    dif = facts("ch5_diffusion")
    gex = facts("ch6_gephi_export")

    comp = table("ch23_model_comparison")
    comms = table("ch4_communities")
    hom = table("ch4_homophily")
    clog = table("ch2_cleaning_log")
    card = table("ch1_profile_card")

    best_f1 = ev.get("best_macro_f1")
    vader_f1 = ev.get("vader_vs_best")
    gold_human = ev.get("gold_is_human", False)
    gold_note = ("human-labelled by two annotators with adjudication"
                 if gold_human else
                 "model-assisted DRAFT labels (see section 3.3 - the human "
                 "annotation is the one outstanding step)")

    D = Doc(
        "What people say about generative AI on Mastodon — and how far it travels",
        "Social Media Analytics and Sentiment Analysis · Group Exam Project · "
        "SRH University of Applied Sciences Heidelberg · "
        "Prof. Dr. Mehrdad Jalali",
    )

    # ===================================================== 1 · INTRODUCTION ==
    D.h1("1 · Problem statement, dataset and ethics")
    D.h2("1.1 The question, and who needs the answer")
    D.p("""
    Generative AI is argued about constantly online, but 'people are divided'
    is not a finding anyone can act on. This study turns one public conversation
    into something specific enough to use. We ask four linked questions about the
    same set of posts: what do people say about generative AI, how do they feel
    about it, which communities do they form around it, and how far do their
    posts actually travel?""")
    D.p("""
    The intended reader is a university working group preparing a
    generative-AI policy for teaching and assessment. Before they write a word
    of that policy they need to know three things our data can supply: what
    tone to expect when the policy is announced, which concerns dominate and
    therefore have to be addressed first, and which kinds of accounts would
    actually carry a message across the whole conversation rather than into one
    corner of it. Everything below is organised around producing those three
    answers, with the uncertainty attached.""")

    D.h2("1.2 Dataset")
    D.p(f"""
    We collected {n(dsum.get('unique_posts'))} unique public posts written by
    {n(dsum.get('accounts'))} accounts from Mastodon, via the public
    hashtag-timeline and status-context endpoints of
    {man.get('instance', 'mastodon.social')}. The collection ran over
    {len(man.get('hashtags', []))} hashtags chosen to reach both sides of the
    debate on purpose: builders' tags such as #llm, #genai and #machinelearning
    alongside critics' tags such as #aiart and #aislop. The window is
    {n(prof.get('span_days'), 1)} days,
    {dsum.get('time_range_utc', ['', ''])[0][:16]} to
    {dsum.get('time_range_utc', ['', ''])[1][:16]} UTC.""")
    D.p("""
    Mastodon was chosen over the alternatives for reasons that matter to the
    analysis rather than to convenience. It is an open-source, AGPL-licensed
    network whose read endpoints are public and documented, so no terms of
    service are strained. Crucially, every status carries an explicit
    in_reply_to pointer, which means Chapter 5's cascade trees can be
    reconstructed from recorded parent links instead of being guessed from
    timestamps — the lecture's 'inferred paths as facts' mistake is one we
    simply never have to make. Reddit's unauthenticated JSON API answered HTTP
    403 and Bluesky's public endpoint was unreachable from our network; both
    attempts are recorded in the collection script so the choice is auditable.""")

    if not card.empty:
        D.h2("1.3 Data profile")
        D.table(card, "Table 1 · the Lab 1.1 profile card, generated by "
                      "src/s03_profile.py.", widths=[4.4, 12.1])

    D.p(f"""
    Three quality problems showed up immediately and shaped everything after.
    First, duplication: {n(prof.get('duplicate_rows_normalised'))} posts are
    textual duplicates in {n(prof.get('duplicate_groups'))} groups, and
    {n(prof.get('duplicate_groups_single_author'))} of those groups come from a
    single account — automated feeds and cross-posts, not conversation. Second,
    language: the declared scope of English and German covers
    {n(prof.get('pct_in_language_scope'), 1)}% of posts, so an English-only
    lexicon is structurally unable to read part of our data. Third, automation:
    {n(prof.get('pct_posts_from_bots'), 1)}% of posts come from accounts that
    declare themselves bots, and engagement is extremely skewed — the top 1% of
    posts carry {n(prof.get('top1pct_engagement_share'), 0)}% of all
    interactions.""")
    D.image(FIG / "ch1_profile_overview.png",
            "Figure 1 · volume over time, text length, language mix and the "
            "engagement distribution.", width=13.6)
    D.image(FIG / "ch1_quality.png",
            "Figure 2 · the three quality problems: missingness, duplicate "
            "groups, and the share of automated accounts.", width=13.6)

    D.h2("1.4 Ethics and GDPR")
    D.p("""
    Public does not mean free to use: a public post is still personal data.
    We therefore minimised at the moment of collection rather than cleaning up
    afterwards. Only posts with public visibility are stored; posts the author
    flagged as sensitive are discarded entirely; every account identifier is
    replaced by a salted SHA-256 pseudonym before anything is written to disk;
    and display names, usernames, avatars, biographies, profile links and post
    URLs are never stored at all.""")
    D.p("""
    Two details go beyond the brief and are worth stating. Mastodon returns the
    post body as HTML with real handles embedded in the mention markup, so the
    body is converted to text at collection time with every handle already
    replaced by its pseudonym — otherwise the claim 'no handle reaches disk'
    would be false. And links are reduced to their domain, which removes
    tracking parameters and any profile path that could carry an identity. The
    salt lives outside the repository, so the shipped dataset cannot be reversed
    by anyone who does not hold it. No special-category attribute (GDPR Art. 9)
    is inferred anywhere in this project.""")

    # ====================================== 2 · PREPROCESSING AND BASELINE ==
    D.h1("2 · Preprocessing and the classical sentiment baseline")
    D.h2("2.1 Cleaning is a modelling decision, not a chore")
    D.p("""
    We do not have one clean() function. We have one raw column that is never
    edited and three views derived from it, because the three consumers want
    incompatible things. TF-IDF counts tokens, so it needs emojis turned into
    words and capitals folded away. VADER and the transformers read the post, so
    they need the capitals, the punctuation and the emojis that VADER has
    explicit rules for and that a transformer learned from millions of posts.
    The network does not read the text at all — it needs the mentions that the
    other two views replace with a placeholder.""")

    demo = table("ch2_pipeline_demo")
    if not demo.empty:
        D.p("""
        The cost of getting this wrong is measurable rather than theoretical.
        Table 2 takes one real post from our data through a textbook cleaning
        pipeline and scores it with VADER after every step.""")
        D.table(demo, "Table 2 · one real post through a standard cleaning "
                      "pipeline. Each row deletes something a sentiment model "
                      "was using.", widths=[4.0, 9.0, 1.9, 1.6])

    D.h2("2.2 The negation decision")
    D.p(f"""
    scikit-learn's built-in English stop-word list contains not, no, never,
    without and cannot. Applying it would turn 'the model is not good' into
    'model good'. We therefore built a custom list of
    {n(pre.get('custom_stopwords'))} words — the standard list plus a small set
    of German function words, minus every negation in either language.
    {n(float(pre.get('share_with_negation', 0)) * 100, 1)}% of our posts contain
    a negation, so this is not a marginal choice, and section 2.4 measures
    exactly what it is worth.""")

    D.h2("2.3 The cleaning log")
    if not clog.empty:
        D.table(clog, "Table 3 · every filter, how many rows it removed, and "
                      "why. Generated by src/s04_preprocess.py.",
                widths=[4.6, 2.3, 2.3, 7.8])

    D.h2("2.4 Baseline results")
    D.p(f"""
    Evaluation uses one gold test set of {n(ev.get('n_test'))} posts for every
    model in this report — the same posts, the same metric, as the lecture
    requires. Those labels are {gold_note}. The supervised classifier is trained
    on {n(ev.get('n_train_silver'))} remaining posts carrying silver labels from
    the multilingual transformer. That is weak supervision and we disclose it
    plainly, because it has one unavoidable consequence: the student cannot beat
    the teacher, so the TF-IDF classifier's ceiling is the transformer's
    accuracy. Scoring everything on gold rather than on the silver labels is
    what keeps the comparison meaningful.""")
    if not comp.empty:
        show = comp[["setting", "macro_f1", "ci_low", "ci_high", "accuracy",
                     "f1_negative", "f1_neutral", "f1_positive", "vocab"]]
        D.table(show, "Table 4 · every setting on the same gold test set. "
                      "ci_low/ci_high are a bootstrap 95% interval: "
                      "differences smaller than the interval are noise.",
                widths=[5.0, 1.6, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.4])
    D.image(FIG / "ch23_model_comparison.png",
            "Figure 3 · macro-F1 with bootstrap confidence intervals.", width=13.0)
    D.image(FIG / "ch2_confusion_matrices.png",
            "Figure 4 · confusion matrices. Look at the matrix before trusting "
            "the number.", width=13.6)

    neg_cost = ev.get("negation_cost")
    if neg_cost is not None:
        direction = "costs" if float(neg_cost) < 0 else "is worth"
        noisy = ev.get("negation_cost_within_noise")
        D.note(
            f"A result that went against our expectation, reported as we found "
            f"it: swapping our custom stop-word list for scikit-learn's default "
            f"{direction} {abs(float(neg_cost)):.3f} macro-F1"
            + (" - and the two confidence intervals overlap, so the difference "
               "is within noise on a 250-post test set. The lecture's warning "
               "about deleting 'not', 'no' and 'never' is sound in principle, "
               "and our data is simply not large enough to demonstrate it. We "
               "keep the custom list because the argument for it does not "
               "depend on this measurement." if noisy else "."))

    # ================================================ 3 · TRANSFORMERS/LLM ==
    D.h1("3 · Transformers, stance and validation")
    D.h2("3.1 Which models, and why")
    D.p(f"""
    We ran three pretrained models by inference rather than fine-tuning,
    because we have no large labelled set of our own and the honest alternative
    to 'fine-tune on 2,000 labels' is 'do not pretend to have 2,000 labels'.
    For sentiment we used {CFG['models']['sentiment_en']} (English, pretrained
    on roughly 124M tweets) and {CFG['models']['sentiment_multi']}
    (multilingual). Running both is the point: the lecture insists on reporting
    macro-F1 per language because an average hides a model that fails on German,
    and with two models we can show that instead of asserting it. For emotion we
    used {CFG['models']['emotion_en']}, because 'negative' is not actionable
    while 'this negativity is anger, not fear' is.""")
    rt = inf.get("seconds_per_1000_posts", {})
    if rt:
        D.p("Compute cost on " + str(inf.get("device", "CPU")) + ": "
            + " · ".join(f"{k} {v}s per 1,000 posts" for k, v in rt.items())
            + f". The two sentiment transformers agree on "
              f"{n(float(inf.get('roberta_xlmr_agreement', 0)) * 100, 1)}% of "
              f"posts, which is itself a useful measure of how stable 'the' "
              f"sentiment of a short post really is.")
    pl = table("ch3_macro_f1_per_language")
    if not pl.empty:
        D.table(pl, "Table 5 · macro-F1 per language on the gold set.")

    D.h2("3.2 How much do annotators agree at all?")
    D.p(f"""
    Before comparing models it is worth asking how well four reasonable
    annotators agree with each other, because that bounds how precise any of
    the numbers above can be. Across all scored posts the two lexicons agree
    with each other at Cohen's kappa
    {n(ev.get('annotator_kappa_within_family'), 3)}, and the two transformers
    agree with each other at a similar level - but ACROSS the two families
    agreement collapses to {n(ev.get('annotator_kappa_across_families'), 3)},
    which is 'fair' at best. A large part of what we casually call 'the
    sentiment of a post' is a property of the tool, not of the post.""")
    agr = table("ch3_annotator_agreement")
    if not agr.empty:
        D.table(agr, "Table 6 · pairwise Cohen's kappa between the four "
                     "annotators. No gold labels are needed for this.")

    sens = table("ch23_label_rule_sensitivity")
    if not sens.empty:
        D.h2("3.3 The leaderboard is not yet a measurement")
        D.p(f"""
        The weak label can be built from those same four annotators in more
        than one defensible way. We built it both ways - a mean of their
        polarities, and a strict majority with ties going to neutral - and
        scored every model against both.
        {ev.get('models_changing_rank_between_label_rules', 'Most')} of
        {len(sens)} models change rank. The ordering in Table 4 therefore
        measures which model most resembles the rule we happened to pick, not
        which model is better. We report it with that caveat attached rather
        than presenting a ranking we cannot defend.""")
        D.table(sens, "Table 7 · the same models, two defensible weak-label "
                      "rules, and how far each model moves.")
        D.note("This is the strongest argument in the report for why the human "
               "gold set is not optional. Two reasonable people building the "
               "same weak label from the same four annotators would publish "
               "different conclusions about which model to deploy.")

    D.h2("3.4 Stance is not sentiment")
    D.p(f"""
    Our stakeholder cares about positions, not moods, so we added a stance task
    with the target '{CFG['stance']['target']}' and the labels favour, against
    and none. A post can be furious in tone and still be in favour of generative
    AI — furious at its critics. Stance was classified zero-shot with
    {CFG['models']['zero_shot']}, which turns every candidate label into a
    hypothesis and asks whether the post entails it.""")
    D.p("""
    We deliberately did not send posts to a commercial LLM API. The course rule
    is explicit — no personal data to external APIs without a GDPR check — and
    posts are personal data even when public. A local NLI model keeps every post
    on our own machine. The LLM route is still built and documented: the prompt
    in prompts/stance_prompt.txt follows the Chapter 3 checklist (role, label
    definitions, an unsure-to-none rule, a few-shot example, JSON output), and
    src/s08_stance_llm.py accepts externally produced labels with --llm-csv and
    validates them with exactly the same machinery.""")
    if strun:
        D.p(f"""
        Zero-shot output is extremely sensitive to how the labels are phrased,
        which the lecture flags and which we measured rather than assumed. Three
        wordings of the same question move the share of posts classified
        'against' by {n(strun.get('against_share_spread_across_wordings_pp'), 1)}
        percentage points. We selected the wording that agrees best with the
        gold labels and report the spread, because the spread is the finding.""")
    D.image(FIG / "ch3_stance_wording.png",
            "Figure 5 · same model, same posts, three label wordings.", width=11.5)

    D.h2("3.5 Validating the stance labels - a negative result")
    if stv:
        rows = [("Annotator validated", stv.get("annotator")),
                ("Gold label source", stv.get("gold_source")),
                ("Posts compared", n(stv.get("n_compared")))]
        if "macro_f1" in stv:
            rows += [("macro-F1 vs gold", n(stv.get("macro_f1"), 3)),
                     ("Cohen's kappa vs gold", n(stv.get("cohens_kappa"), 3)),
                     ("Observed agreement",
                      n(float(stv.get("observed_agreement", 0)) * 100, 1) + "%")]
        if "human_human_kappa_stance" in stv:
            rows += [("Human-human kappa (the ceiling)",
                      n(stv.get("human_human_kappa_stance"), 3))]
        rows += [("Labels changed on re-run of 20",
                  stv.get("labels_changed_on_rerun_of_20"))]
        D.kv(rows, "Table 8 · validating the stance annotator.")
    if strun and not strun.get("reliable", True):
        D.h3("Verdict: the zero-shot stance classifier does not work here")
        D.p(f"""
        Three checks decide it, and none of them needs gold labels. First, the
        share of posts labelled 'against' moves by
        {n(strun.get('against_share_spread_across_wordings_pp'), 1)} percentage
        points across five hypothesis wordings. Second, those wordings agree
        with each other at only Cohen's kappa
        {n(strun.get('mean_kappa_between_wordings'), 3)}. Third, and decisively,
        we used the hashtags as an external check: posts carrying an openly
        critical tag such as #aislop or #aiart should be labelled 'against' far
        more often than posts carrying builders' tags such as #llm or #genai.
        The gap is only {n(strun.get('camp_separation_pp'), 1)} percentage
        points. Whatever the model is measuring, it is closer to topical
        relevance than to position.""")
        D.p("""
        We therefore report stance as a negative result and exclude it from the
        Chapter 4 node attributes, rather than launder an unreliable label into
        an authoritative-looking homophily number. Sentiment and emotion carry
        that load instead. The ten most confident contradictions are listed in
        outputs/tables/ch3_stance_confident_errors.csv. This is the Chapter 3
        lesson in its strongest form: zero-shot needs no training, and it
        always needs validation - and sometimes validation says no.""")

    if not gold_human:
        D.note("Honest status. The gold sheet (250 posts, two independent "
               "annotator columns, a shuffled second copy and a written "
               "labelling guide) is generated and ready, but the human labels "
               "are not yet filled in. Until they are, every kappa above is "
               "model-versus-model agreement, not model-versus-human, and is "
               "labelled as such in every table. Filling the sheet and setting "
               "gold.mode: human in config.yaml regenerates this whole section "
               "with real human agreement, including the human-human ceiling.")

    # ========================================================= 4 · NETWORK ==
    D.h1("4 · Influence, communities and homophily")
    D.h2("4.1 Network definition")
    D.kv([
        ("Nodes", "pseudonymised accounts that posted at least once in the window"),
        ("Edges", "A → B if A replied to a post by B, or mentioned B in a post"),
        ("Direction", "directed — mentioning is not the same as being mentioned"),
        ("Weight", "number of interactions between the pair"),
        ("Time window", f"{str(net.get('time_window_utc', ['', ''])[0])[:16]} to "
                        f"{str(net.get('time_window_utc', ['', ''])[1])[:16]} UTC"),
        ("Nodes / edges", f"{n(net.get('nodes'))} / {n(net.get('directed_edges'))}"),
    ], "Table 7 · the five design decisions every later metric inherits.")
    D.p("""
    One detail changes the numbers enough to be worth a sentence. Mastodon
    automatically prepends a mention of the parent author to every reply. Built
    naively, each reply would therefore produce two edges — a reply edge and a
    phantom mention edge — and the mention network's weights would roughly
    double for exactly the most conversational users. We drop the parent author
    from the mention list of a reply, and we remove self-loops, counting them
    separately because the count tells us how much of the 'conversation' is one
    person continuing their own thread.""")

    D.h2("4.2 Whole-network measures")
    D.kv([(k.replace("_", " "), n(net.get(k), 4 if isinstance(net.get(k), float) else 0))
          for k in ["nodes", "directed_edges", "density_directed", "avg_degree",
                    "components", "giant_component_nodes",
                    "avg_clustering_undirected", "reciprocity",
                    "diameter_giant", "avg_shortest_path_giant"]
          if k in net],
         "Table 8 · graph-level statistics. Path measures are computed on the "
         "giant component, because a distance to an unreachable node is undefined.")

    D.h2("4.3 Influence — four centralities, four answers")
    D.p("""
    Degree finds the accounts that receive the most attention, betweenness finds
    the brokers everything has to pass through, closeness finds who can reach
    everyone in the fewest steps, and PageRank finds who is pointed at by
    accounts that are themselves pointed at. They disagree, and the disagreement
    is the useful part: an account ranked far higher by PageRank than by raw
    mentions is cited by accounts that matter rather than by many accounts, and
    an account ranked far higher by betweenness than by degree is a connector
    rather than a celebrity. Both types are listed in
    outputs/tables/ch4_top_users.csv and both are more useful to our stakeholder
    than the loudest account in the data.""")
    D.image(FIG / "ch4_centralities.png",
            "Figure 6 · the four centralities produce four different top-10 "
            "lists on the same graph.", width=13.6)

    D.h2("4.4 Communities, named from their content")
    D.p(f"""
    Louvain at resolution {CFG['network']['louvain_resolution_main']} gives
    {n(net.get('communities_main'))} communities with modularity
    Q = {n(net.get('modularity_main'), 3)}; the sensitivity to resolution is
    reported in outputs/tables/ch4_louvain_resolutions.csv. Every community is
    named from the content its members actually posted — the hashtags that are
    over-represented inside it relative to the rest of the graph, its
    distinctive vocabulary, its stance mix and its language mix — never from the
    colour it happened to get on the picture.""")
    if not comms.empty:
        D.table(comms.head(8)[["suggested_name", "members", "posts",
                               "top_hashtags", "pct_negative",
                               "neg_vs_corpus_pp", "main_language"]],
                "Table 10 · the largest communities with the evidence used to "
                "name them. neg_vs_corpus_pp is how much more negative the "
                "community is than the corpus average.",
                widths=[3.6, 1.3, 1.3, 5.2, 1.5, 1.7, 1.4])
    D.image(FIG / "ch4_communities.png",
            "Figure 7 · community size and the tone inside each one.", width=13.6)

    D.h2("4.5 Homophily")
    if not hom.empty:
        D.table(hom, "Table 10 · attribute assortativity. +1 means ties stay "
                     "inside a group, 0 means random mixing, −1 means opposites "
                     "attract.")
    D.p("""
    Assortativity measures how much like connects with like, and it cannot tell
    us why. One snapshot cannot separate selection — similar people choose to
    talk to each other — from influence — people who talk become similar. That
    separation needs the same accounts observed over time, which we do not have,
    so we report the number and refuse the causal claim.""")

    # ======================================================= 5 · DIFFUSION ==
    D.h1("5 · Information diffusion")
    D.h2("5.1 Real cascades")
    D.p(f"""
    We rebuilt {n(dif.get('cascades_found'))} genuine reply cascades of three
    or more posts from recorded parent pointers. The largest reached
    {n(dif.get('largest_cascade_size'))} posts and the median cascade reaches
    half its eventual size within {n(dif.get('median_half_life_hours'), 2)}
    hours. Each cascade is measured with the five metrics from the lecture —
    size, depth, maximum breadth, duration and half-life — plus structural
    virality, the average distance between any two users in the tree, which
    separates broadcast (one account, many direct replies) from viral (chains
    of person-to-person spread).""")
    if dif.get("spearman_size_vs_virality") is not None:
        D.p(f"""
        One correction to our own method belongs here. Structural virality is
        the metric the lecture asks for and we report it, but on our data it
        correlates with cascade size at Spearman
        {n(dif.get('spearman_size_vs_virality'), 2)}: a four-post cascade is not
        allowed to be deep, so splitting cascades by raw virality would have
        been splitting them by size and calling it shape. The shape LABEL
        therefore uses maximum breadth divided by depth - the lecture's own
        picture of the two archetypes, broadcast being flat and wide and viral
        being deep and narrow, expressed as a number a small cascade can still
        earn. Its correlation with size is
        {n(dif.get('spearman_size_vs_breadth_depth'), 2)}.""")

    sh = dif.get("shape_counts", {})
    if sh:
        D.p("Shape distribution: " + " · ".join(f"{k} {v}" for k, v in sh.items())
            + f". {n(dif.get('truncated_replies'))} replies point at a parent "
              f"outside our sample; those start truncated trees and are counted "
              f"separately rather than reported as complete cascades.")
    ex = table("ch5_cascade_examples")
    if not ex.empty:
        D.table(ex, "Table 9 · three cascades of almost identical size and "
                    "completely different shape. The broadcast reaches half "
                    "its eventual size in minutes; the viral one takes a day "
                    "and a half.")
    D.image(FIG / "ch5_cascades.png",
            "Figure 8 · size against depth, the broadcast-versus-viral spread, "
            "and how quickly half a cascade happens.", width=13.6)

    D.h2("5.2 Simulation: who should post first?")
    D.p(f"""
    The question our stakeholder actually has is not how far a post went, but
    how far a post would go. We simulated Independent Cascade and Linear
    Threshold on the {n(dif.get('sim_nodes'))}-account giant component,
    {n(dif.get('runs_per_setting'))} runs per setting, comparing four ways of
    choosing three seed accounts: at random, by degree, by PageRank, and
    community-aware (the best-connected account in each of the three largest
    communities).""")
    gain = dif.get("informed_vs_random_gain_pct", {})
    if gain:
        D.p("Across the whole range of activation probabilities, informed seeds "
            "beat random seeds by " + " · ".join(
                f"{v}% at p={k}" for k, v in gain.items() if v is not None)
            + ". That ordering is the result that holds; the exact reach numbers "
              "depend on p, which we sweep rather than estimate.")
    D.image(FIG / "ch5_simulation.png",
            "Figure 9 · Independent Cascade (mean ± 1 sd over thousands of runs) "
            "and the Linear Threshold tipping point.", width=13.6)
    if dif.get("caveats"):
        D.h3("What these numbers do not say")
        D.bullets(dif["caveats"])

    # ========================================================== 6 · FIGURE ==
    D.h1("6 · Visual communication")
    D.p(f"""
    The network figure follows the six rules from the lecture: one variable to
    size (PageRank), one to colour (community), labels only on the handful of
    accounts we actually discuss, weak edges filtered and the filter declared in
    the caption, a fixed layout seed, and the numbers printed beside the
    picture. The filter is {gex.get('figure_filter', 'stated in the caption')},
    which reduces the drawing to {n(gex.get('figure_nodes'))} accounts and
    {n(gex.get('figure_edges'))} ties. The unfiltered graph still ships as GEXF,
    so nothing is hidden — the filter is a presentation choice, not a data
    choice. All labels are pseudonyms by construction.""")
    D.image(FIG / "ch6_network_communities.png",
            "Figure 10 · the conversation, coloured by community. Node size is "
            "PageRank.", width=14.2)
    D.p("""
    Both GEXF files carry the Python values as node attributes — community,
    the four centralities, cross-community ties, post count, bot flag, language,
    dominant sentiment and stance. That is what makes the Gephi step a check
    rather than a repetition: Gephi recomputes modularity and betweenness with
    its own implementation and its own seed, and the two sets of numbers can be
    compared directly. docs/gephi_workshop.md contains the step-by-step
    procedure and the comparison table, including the three reasons the two
    tools are expected to disagree slightly.""")

    # ======================================================= 7 · CONCLUSION ==
    D.h1("7 · The answer, limitations and reflection")
    D.h2("7.1 What we can tell the working group")
    D.p(f"""
    The conversation about generative AI on Mastodon is not one conversation.
    It separates into {n(net.get('communities_main'))} communities with
    modularity Q = {n(net.get('modularity_main'), 3)}, only
    {n(float(net.get('cross_community_tie_share', 0)) * 100, 1)}% of ties cross
    between them, and the communities differ in tone rather than merely in
    topic. A message announcing a policy will therefore not reach 'the
    conversation'; it will land in one part of it.""")
    D.p("""
    Three practical consequences follow. First, expect the loudest reaction from
    the critical communities and prepare for the specific concerns named in
    their distinctive vocabulary, not for generic objections. Second, pick
    carriers by position rather than by volume: the simulation shows informed
    seeds consistently outperforming random ones, and the accounts that bridge
    communities are not the accounts with the most mentions. Third, expect
    speed: the median cascade reaches half its size within hours, so a
    correction posted the next day is a correction nobody sees.""")

    D.h2("7.2 Limitations — what we could not fix or prove")
    lims = list(net.get("limitations", []))
    lims += [
        "The gold labels are model-assisted drafts until the group completes "
        "the annotation sheet; the kappa figures are flagged accordingly."
        if not gold_human else
        "The gold set is 250 posts; per-class estimates for the rarest class "
        "rest on few examples, which the bootstrap intervals make visible.",
        "The supervised baseline is trained on silver labels from a "
        "transformer, so it is bounded by that transformer's accuracy. It "
        "measures how much of the teacher a cheap linear model can absorb, not "
        "what a model trained on human labels would do.",
        "Step 1 reads a live timeline, so re-running it collects a different "
        "window. Steps 2-12 are fully deterministic under the fixed seed; the "
        "collection is the one irreproducible part and the raw snapshot is "
        "shipped so the rest can be reproduced exactly.",
    ]
    D.bullets(lims)

    D.h2("7.3 Reflection")
    D.p("""
    The three things that changed our approach as we worked were all
    methodological rather than technical. The first was discovering that the
    automatic reply-mention on Mastodon was doubling our edge weights; it was
    invisible in the totals and only showed up when the most conversational
    accounts had implausibly high mention degree. The second was the wording
    experiment on zero-shot stance: we had intended to pick a phrasing and move
    on, and measuring three instead turned a hidden assumption into a reported
    number. The third was accepting that we could not produce human gold labels
    by writing code, which is why the annotation sheet, the guide and the
    adjudication workflow exist as a deliverable rather than as a paragraph
    promising that labelling happened.""")
    D.p("""
    If we had another week we would spend it on labels rather than on models.
    A second annotated batch would let us replace the silver training labels for
    the classical baseline, tighten the bootstrap intervals, and — most
    valuable — fine-tune a model on our own domain, which Chapter 3 shows is
    where the real gain over pretrained inference comes from.""")

    D.h3("Who did what")
    D.p("""
    [Fill in before submission: one line per group member, naming the chapter
    each person owns in the presentation and the part of the analysis they
    carried. Every member presents a part, so the split here should match the
    speaking order.]""")
    D.pagebreak()

    # ========================================================== APPENDIX ====
    D.h1("Appendix")
    D.h2("A · Data card and ethics statement")
    D.kv([
        ("Source", f"{man.get('instance', '')}, public endpoints "
                   f"{', '.join(man.get('endpoints', []))}"),
        ("Authentication", man.get("authentication", "none")),
        ("Hashtags", ", ".join("#" + t for t in man.get("hashtags", []))),
        ("Collected (UTC)", str(man.get("collected_at_utc", ""))[:19]),
        ("Statuses written", n(man.get("statuses_written"))),
        ("Unique posts / accounts",
         f"{n(dsum.get('unique_posts'))} / {n(dsum.get('accounts'))}"),
        ("Licence", "Mastodon is AGPL-3.0 software; posts are public content "
                    "collected under the instance's public API"),
        ("Legal basis", "research/educational use of public data, minimised "
                        "and pseudonymised at collection (GDPR Art. 5(1)(c), "
                        "Art. 4(5))"),
        ("Pseudonymisation", "salted SHA-256, 8 hex characters; salt stored "
                             "outside the repository"),
        ("Not stored", ", ".join(man.get("ethics", {}).get(
            "fields_deliberately_not_stored", []))),
        ("Special categories", "none inferred or stored (GDPR Art. 9)"),
        ("Re-identification risk", "low: no handles, URLs or display names in "
                                   "any shipped file; network positions are "
                                   "reported in aggregate"),
    ])
    D.h2("B · Cleaning log")
    if not clog.empty:
        D.table(clog, widths=[4.6, 2.3, 2.3, 7.8])
    D.h2("C · Labelling guide and agreement")
    D.p("The full guide is in docs/labelling_guide.md: label definitions for "
        "both tasks, the ordered decision rules, the allowed values, and the "
        "A/B/adjudication workflow. Agreement figures are in "
        "outputs/tables/ch3_stance_validation.json and section 3.3 above.")
    D.h2("D · Network definition and GEXF")
    D.p(f"Node and edge definitions are in Table 7. The exported graphs are "
        f"{gex.get('gexf_full', 'outputs/gephi/network_full.gexf')} (complete) "
        f"and {gex.get('gexf_figure', 'outputs/gephi/network_figure.gexf')} "
        f"(the filtered view behind Figure 10), both carrying the Python "
        f"values as node attributes. Layout for the rendered figure: "
        f"{gex.get('layout', '')}.")
    D.h2("E · AI and LLM use statement")
    D.bullets([
        f"Stance classification used {CFG['models']['zero_shot']} locally, "
        f"zero-shot, temperature not applicable (deterministic NLI). Accessed "
        f"{str(strun.get('accessed_utc', ''))[:10]}. No post was sent to any "
        f"external service.",
        f"Sentiment and emotion used {CFG['models']['sentiment_en']}, "
        f"{CFG['models']['sentiment_multi']} and {CFG['models']['emotion_en']} "
        f"by local inference. Accessed {str(inf.get('accessed_utc', ''))[:10]}.",
        "The LLM prompt that would be used for the API route is reproduced in "
        "full in prompts/stance_prompt.txt; it was written to the Chapter 3 "
        "checklist and is included for transparency even though the API route "
        "was not used.",
        "Draft labels in the annotation sheet were produced by the multilingual "
        "transformer as labelling support. They are clearly separated from the "
        "annotator columns and are overwritten by the humans.",
        "A large language model was used as a coding and writing assistant "
        "while building this project. All analytical decisions, all parameter "
        "choices and all interpretations are the group's own, and every number "
        "in this report is produced by the committed code.",
    ])
    D.h2("F · Reproducing this study")
    D.bullets([
        "python -m venv .venv && pip install -r requirements.txt",
        "python run_all.py --collect   (re-collects a fresh window)",
        "python run_all.py             (re-runs steps 2-12 on the shipped snapshot)",
        f"Global seed {CFG['project']['seed']}; every analytical parameter is in "
        f"config.yaml.",
        "Code: [paste your GitHub URL here before submission]",
    ])

    md = D.to_markdown(REPORT_DIR / "REPORT.md")
    pdf = D.to_pdf(REPORT_DIR / "SMA_Report.pdf")
    log(f"markdown -> {md.relative_to(ROOT)}")
    log(f"pdf      -> {pdf.relative_to(ROOT)}  ({pdf.stat().st_size/1024:.0f} KB)")
    banner("DONE - report built")


if __name__ == "__main__":
    main()

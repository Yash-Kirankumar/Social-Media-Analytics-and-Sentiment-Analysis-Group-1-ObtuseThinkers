"""
STEP 9 - Social network analytics I  (Chapter 4)
==================================================

The eight items Chapter 4 slide 55 demands of a project network are the eight
sections of this script.

1  NETWORK TYPE AND QUESTION
   An interaction network of accounts talking about generative AI.
   Question: who holds this conversation together, does it split into groups,
   and do people talk to others who think like them?

2  NODE AND EDGE DEFINITIONS
   node = one pseudonymised account that posted at least once in our window
   edge = A -> B if A replied to a post by B, or A mentioned B in a post
   Replies and mentions are kept as separate edge types *and* combined, because
   they answer different questions (Chapter 4 slide 6): a reply is "who talks
   with whom", a mention is "who gets attention".

3  DIRECTION, WEIGHT, TIME WINDOW
   directed (A mentioning B is not B mentioning A)
   weighted (weight = number of interactions; we also report what happens when
   weight-1 edges are dropped, because that threshold is a choice)
   window  = the collection window, stated in the output JSON, UTC

4  GRAPH-LEVEL STATISTICS      density, components, clustering, diameter, paths
5  INFLUENCE                   in/out-degree, betweenness, closeness, PageRank
6  COMMUNITIES                 Louvain at three resolutions, named from CONTENT
7  HOMOPHILY                   attribute assortativity + cross-community tone
8  LIMITATIONS AND PRIVACY     written into the output, not left to the slides

Two extras from the chapter are included because they are cheap and they make
the analysis argue with itself: link prediction (Adamic-Adar) and node
classification (label spreading), both run on the real graph.
"""
from __future__ import annotations

import re
import warnings
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from common import (CFG, INTERIM, PALETTE, PROCESSED, TAB, banner, log,
                    require, save_fig, save_json, save_table, set_seed)


def _component_key(c):
    """Deterministic 'largest component' selection.

    `max(components, key=len)` is ambiguous when two components tie, and the
    winner then depends on set iteration order, which depends on
    PYTHONHASHSEED. Adding the smallest node id as a tie-break makes the choice
    reproducible across processes.
    """
    return (len(c), min(c))



N = CFG["network"]
SEED = CFG["project"]["seed"]
STOP = set("""the a an and or but if then than that this these those is are was were be been
being to of in on at by for with from as it its it's i you he she they we not no
my your our their me him her them so do does did have has had will would can could
just like about into over out up down re amp via rt dont don't im i'm thats that's
what who how why when where which there here all any some more most other new now
get got make made use used using one two also even still much many lot really very
""".split())


# --------------------------------------------------------------------------- #
def build_graphs(posts: pd.DataFrame):
    """Rebuild edge EVENTS (so every edge carries the sentiment of its post)."""
    ev = []
    for r in posts.itertuples(index=False):
        if r.is_reply and r.parent_user_id and r.parent_user_id != r.user_id:
            ev.append((r.user_id, r.parent_user_id, "reply", r.created_at,
                       getattr(r, "sentiment", None), getattr(r, "stance", None)))
        for m in (r.mentions if isinstance(r.mentions, (list, np.ndarray)) else []):
            if m == r.user_id or (r.is_reply and m == r.parent_user_id):
                continue
            ev.append((r.user_id, m, "mention", r.created_at,
                       getattr(r, "sentiment", None), getattr(r, "stance", None)))
    E = pd.DataFrame(ev, columns=["source", "target", "type", "ts",
                                  "sentiment", "stance"])
    agg = (E.groupby(["source", "target"])
             .agg(weight=("type", "size"),
                  n_reply=("type", lambda s: int((s == "reply").sum())),
                  n_mention=("type", lambda s: int((s == "mention").sum())),
                  n_negative=("sentiment", lambda s: int((s == "negative").sum())),
                  n_scored=("sentiment", lambda s: int(s.notna().sum())),
                  first_ts=("ts", "min"), last_ts=("ts", "max"))
             .reset_index())

    D = nx.from_pandas_edgelist(agg, "source", "target",
                                edge_attr=["weight", "n_reply", "n_mention",
                                           "n_negative", "n_scored"],
                                create_using=nx.DiGraph)
    # Undirected projection for clustering, Louvain, bridges and diameter -
    # exactly what the lecture does on the karate club.
    U = nx.Graph()
    for u, v, d in D.edges(data=True):
        if U.has_edge(u, v):
            U[u][v]["weight"] += d["weight"]
        else:
            U.add_edge(u, v, weight=d["weight"])
    return E, agg, D, U


# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed()
    banner("STEP 9 - SOCIAL NETWORK ANALYTICS I (Chapter 4)")

    posts = pd.read_parquet(require(PROCESSED / "posts_all.parquet",
                                    "src/s04_preprocess.py"))
    scored = pd.read_parquet(PROCESSED / "posts_ch3.parquet")
    keep = ["post_id", "xlm_label", "emotion_label"] + \
           (["stance"] if "stance" in scored.columns else [])
    posts = posts.merge(scored[keep].rename(columns={"xlm_label": "sentiment"}),
                        on="post_id", how="left")
    users = pd.read_parquet(INTERIM / "users.parquet")

    log(f"posts feeding the network : {len(posts):,} "
        f"({posts['sentiment'].notna().mean()*100:.0f}% have a sentiment label)")

    E, agg, D, U = build_graphs(posts)
    log(f"interaction events        : {len(E):,}")
    log(f"nodes / directed edges    : {D.number_of_nodes():,} / {D.number_of_edges():,}")

    # ============================ 4 · GRAPH-LEVEL STATISTICS ================ #
    banner("4 · whole-network measures")
    comps = list(nx.connected_components(U))
    giant_nodes = max(comps, key=_component_key)
    G = U.subgraph(giant_nodes).copy()
    Dg = D.subgraph(giant_nodes).copy()

    stats = {
        "nodes": D.number_of_nodes(),
        "directed_edges": D.number_of_edges(),
        "interaction_events": int(len(E)),
        "reply_edges": int((agg["n_reply"] > 0).sum()),
        "mention_edges": int((agg["n_mention"] > 0).sum()),
        "density_directed": nx.density(D),
        "avg_degree": 2 * U.number_of_edges() / max(U.number_of_nodes(), 1),
        "components": len(comps),
        "giant_component_nodes": len(giant_nodes),
        "giant_component_share": len(giant_nodes) / max(U.number_of_nodes(), 1),
        "avg_clustering_undirected": nx.average_clustering(U),
        "reciprocity": nx.reciprocity(D),
    }
    if len(giant_nodes) > 2:
        stats["diameter_giant"] = nx.diameter(G)
        stats["avg_shortest_path_giant"] = nx.average_shortest_path_length(G)
    for k, v in stats.items():
        log(f"{k:<28} {v:,.4f}" if isinstance(v, float) else f"{k:<28} {v:,}")

    # The weight-1 question, answered instead of assumed.
    U2 = nx.Graph([(u, v, d) for u, v, d in U.edges(data=True) if d["weight"] >= 2])
    stats["edges_if_min_weight_2"] = U2.number_of_edges()
    stats["nodes_if_min_weight_2"] = U2.number_of_nodes()
    log(f"{'if we dropped weight-1 edges':<28} "
        f"{U2.number_of_nodes():,} nodes / {U2.number_of_edges():,} edges remain")

    # Chapter 4 traversal demo on our own graph (BFS levels from the top hub).
    hub = max(Dg.in_degree(weight="weight"), key=lambda x: x[1])[0] if Dg.number_of_nodes() else None
    if hub:
        layers = [len(l) for l in nx.bfs_layers(G, [hub])]
        stats["bfs_layers_from_top_hub"] = layers[:6]
        log(f"{'BFS from the top hub':<28} {layers[:6]} (users per step)")

    # ================================ 5 · INFLUENCE ========================= #
    banner("5 · influence - four centralities, four different answers")
    cen = pd.DataFrame(index=list(D.nodes()))
    cen["in_degree"] = pd.Series(dict(D.in_degree(weight="weight")))
    cen["out_degree"] = pd.Series(dict(D.out_degree(weight="weight")))
    cen["degree_unw"] = pd.Series(dict(U.degree()))
    cen["pagerank"] = pd.Series(nx.pagerank(D, weight="weight", seed=SEED)
                                if "seed" in nx.pagerank.__code__.co_varnames
                                else nx.pagerank(D, weight="weight"))
    # Betweenness and closeness are path measures -> computed on the giant
    # component, because a distance to an unreachable node is undefined.
    bc = nx.betweenness_centrality(G, weight=None, seed=SEED) if len(G) > 2 else {}
    cc = nx.closeness_centrality(G) if len(G) > 2 else {}
    cen["betweenness"] = pd.Series(bc)
    cen["closeness"] = pd.Series(cc)
    cen = cen.fillna(0.0)
    cen.index.name = "user_id"
    cen = cen.reset_index()

    for metric in ("in_degree", "betweenness", "closeness", "pagerank"):
        top = cen.nlargest(5, metric)["user_id"].tolist()
        log(f"top-5 {metric:<12}: {', '.join(top)}")

    # "One user who ranks very differently" - the Lab 4.1 worksheet question,
    # answered automatically: the biggest rank gap between PageRank and degree.
    cen["rank_pr"] = cen["pagerank"].rank(ascending=False)
    cen["rank_deg"] = cen["in_degree"].rank(ascending=False)
    cen["rank_btw"] = cen["betweenness"].rank(ascending=False)
    cen["pr_minus_deg"] = cen["rank_deg"] - cen["rank_pr"]
    cen["btw_minus_deg"] = cen["rank_deg"] - cen["rank_btw"]
    odd = cen[cen["rank_pr"] <= 25].nlargest(3, "pr_minus_deg")
    for r in odd.itertuples():
        log(f"ranks differently    : {r.user_id} - PageRank #{int(r.rank_pr)} but "
            f"in-degree #{int(r.rank_deg)} (mentioned by few, but by important accounts)")
    broker = cen[cen["rank_btw"] <= 25].nlargest(3, "btw_minus_deg")
    for r in broker.itertuples():
        log(f"broker not hub       : {r.user_id} - betweenness #{int(r.rank_btw)} but "
            f"in-degree #{int(r.rank_deg)} (a connector, not a celebrity)")

    # ============================== 6 · COMMUNITIES ========================= #
    banner("6 · communities - Louvain at three resolutions")
    res_rows = []
    comm_by_res = {}
    for res in N["louvain_resolutions"]:
        parts = nx.community.louvain_communities(G, seed=SEED, resolution=res,
                                                 weight="weight")
        q = nx.community.modularity(G, parts, weight="weight")
        comm_by_res[res] = parts
        big = sum(1 for p in parts if len(p) >= 5)
        res_rows.append({"resolution": res, "n_communities": len(parts),
                         "communities_with_5plus": big, "modularity_Q": round(q, 4),
                         "largest": max(len(p) for p in parts)})
        log(f"resolution {res:<4} -> {len(parts):>4} communities "
            f"({big} with 5+ members), Q = {q:.3f}")
    save_table(pd.DataFrame(res_rows), "ch4_louvain_resolutions")

    parts = comm_by_res[N["louvain_resolution_main"]]
    comm_of = {n: i for i, p in enumerate(parts) for n in p}
    cen["community"] = cen["user_id"].map(comm_of)

    # --- name the communities FROM CONTENT, never from the colour ----------- #
    posts["community"] = posts["user_id"].map(comm_of)
    named = _name_communities(posts, parts, comm_of)
    save_table(named, "ch4_communities")
    print()
    print(named.head(10).to_string(index=False, max_colwidth=58))

    # --- bridges and brokers -------------------------------------------------#
    cross = [(u, v) for u, v in G.edges()
             if comm_of.get(u) != comm_of.get(v)]
    bridge_users = Counter()
    for u, v in cross:
        bridge_users[u] += 1
        bridge_users[v] += 1
    cen["cross_community_ties"] = cen["user_id"].map(bridge_users).fillna(0).astype(int)
    log(f"\nties crossing communities : {len(cross):,} of {G.number_of_edges():,} "
        f"({len(cross)/max(G.number_of_edges(),1)*100:.1f}%)")
    for uid, k in bridge_users.most_common(5):
        log(f"bridge user {uid}: {k} cross-community ties, "
            f"betweenness rank #{int(cen.loc[cen.user_id==uid,'rank_btw'].iloc[0])}")
    true_bridges = list(nx.bridges(G)) if len(G) > 2 else []
    log(f"true bridges (removal splits the graph): {len(true_bridges):,} of "
        f"{G.number_of_edges():,} ties "
        f"({len(true_bridges)/max(G.number_of_edges(),1)*100:.0f}%) - a reply "
        f"graph is mostly trees, which is why modularity comes out so high")

    # =============================== 7 · HOMOPHILY ========================== #
    banner("7 · homophily - do people interact with people like them?")
    # Node attributes derived from what each account actually posted.
    udom = (posts.dropna(subset=["sentiment"])
                 .groupby(["user_id", "sentiment"]).size().reset_index(name="n")
                 .sort_values(["user_id", "n"], ascending=[True, False])
                 .drop_duplicates("user_id").set_index("user_id")["sentiment"])
    # Chapter 3 concluded that our zero-shot stance labels are not measuring
    # stance (see outputs/tables/ch3_stance_run.json -> "verdict"). Using them
    # as a node attribute here would launder an unreliable label into a
    # homophily number that looks authoritative. So we check the verdict and,
    # if it says the labels failed, we leave stance out and say why.
    import json as _json
    try:
        _sv = _json.loads((TAB / "ch3_stance_run.json").read_text())
        stance_ok = bool(_sv.get("reliable", False))
        if not stance_ok:
            log(f"stance EXCLUDED from node attributes: {_sv.get('verdict', '')}")
    except Exception:
        stance_ok = "stance" in posts.columns

    ustance = None
    if stance_ok and "stance" in posts.columns and posts["stance"].notna().any():
        ustance = (posts.dropna(subset=["stance"])
                        .groupby(["user_id", "stance"]).size().reset_index(name="n")
                        .sort_values(["user_id", "n"], ascending=[True, False])
                        .drop_duplicates("user_id").set_index("user_id")["stance"])
    ulang = users.set_index("user_id")["main_language"]
    ubot = users.set_index("user_id")["is_bot"]

    attrs = {"main_language": ulang, "dominant_sentiment": udom, "is_bot": ubot}
    if ustance is not None:
        attrs["dominant_stance"] = ustance

    hom_rows = []
    for name, series in attrs.items():
        nx.set_node_attributes(D, series.to_dict(), name)
        sub = D.subgraph([n for n in D.nodes if D.nodes[n].get(name) is not None
                          and not pd.isna(D.nodes[n].get(name))])
        if sub.number_of_edges() < 10:
            continue
        try:
            with warnings.catch_warnings():
                # a near-constant attribute (e.g. is_bot, when almost nobody in
                # the giant component is a bot) makes numpy warn about a 0/0.
                warnings.simplefilter("ignore", RuntimeWarning)
                a = nx.attribute_assortativity_coefficient(sub, name)
        except Exception:
            continue
        if pd.isna(a):
            log(f"{name:<20} assortativity undefined (attribute is near-constant "
                f"inside the network)")
            continue
        same = sum(1 for u, v in sub.edges()
                   if sub.nodes[u][name] == sub.nodes[v][name])
        hom_rows.append({
            "attribute": name,
            "nodes_with_attribute": sub.number_of_nodes(),
            "edges_considered": sub.number_of_edges(),
            "assortativity": round(float(a), 4),
            "pct_ties_within_same_value": round(same / sub.number_of_edges() * 100, 1),
        })
        log(f"{name:<20} assortativity {a:+.3f}   "
            f"{same/sub.number_of_edges()*100:.1f}% of ties stay inside the same group")
    try:
        hom_rows.append({"attribute": "degree (numeric)",
                         "nodes_with_attribute": D.number_of_nodes(),
                         "edges_considered": D.number_of_edges(),
                         "assortativity": round(float(
                             nx.degree_assortativity_coefficient(D)), 4),
                         "pct_ties_within_same_value": np.nan})
        log(f"{'degree':<20} assortativity "
            f"{hom_rows[-1]['assortativity']:+.3f}  "
            f"(negative = hubs talk to small accounts)")
    except Exception:
        pass
    save_table(pd.DataFrame(hom_rows), "ch4_homophily")

    # --- negative tone inside vs. between communities ------------------------ #
    inside = agg.merge(cen[["user_id", "community"]].rename(
        columns={"user_id": "source", "community": "c_src"}), on="source", how="left")
    inside = inside.merge(cen[["user_id", "community"]].rename(
        columns={"user_id": "target", "community": "c_tgt"}), on="target", how="left")
    inside["is_internal"] = inside["c_src"] == inside["c_tgt"]
    tone = (inside[inside["n_scored"] > 0]
            .groupby("is_internal")
            .apply(lambda g: g["n_negative"].sum() / max(g["n_scored"].sum(), 1) * 100,
                   include_groups=False))
    for k, v in tone.items():
        log(f"negative tone on {'INSIDE ' if k else 'BETWEEN'} community edges: {v:.1f}%")
    save_table(tone.reset_index().rename(columns={0: "pct_negative"}),
               "ch4_tone_inside_vs_between")

    # ========================= extras: prediction & labels ================== #
    banner("extras · link prediction and node classification")
    pairs = _top_nonedges(G, k=400)
    if pairs:
        aa = sorted(nx.adamic_adar_index(G, pairs), key=lambda x: -x[2])[:10]
        lp = pd.DataFrame([{
            "user_a": u, "user_b": v, "adamic_adar": round(s, 3),
            "common_neighbours": len(list(nx.common_neighbors(G, u, v))),
            "jaccard": round(next(nx.jaccard_coefficient(G, [(u, v)]))[2], 3),
            "same_community": comm_of.get(u) == comm_of.get(v),
        } for u, v, s in aa])
        save_table(lp, "ch4_link_prediction")
        log(f"top suggested new tie: {lp.iloc[0]['user_a']} - {lp.iloc[0]['user_b']} "
            f"(Adamic-Adar {lp.iloc[0]['adamic_adar']}, "
            f"{lp.iloc[0]['common_neighbours']} shared contacts)")

    acc = _node_classification(G, udom)
    if acc is not None:
        log(f"node classification: predicting a user's dominant sentiment from "
            f"the network alone -> {acc*100:.1f}% correct (held-out 30%)")
        stats["node_classification_accuracy"] = round(float(acc), 3)

    # ================================ persist =============================== #
    cen = cen.merge(users[["user_id", "n_posts", "is_bot", "main_language",
                           "followers"]], on="user_id", how="left")
    cen["dominant_sentiment"] = cen["user_id"].map(udom)
    if ustance is not None:
        cen["dominant_stance"] = cen["user_id"].map(ustance)
    cen["community_name"] = cen["community"].map(
        dict(zip(named["community"], named["suggested_name"])))
    cen.to_parquet(PROCESSED / "node_metrics.parquet", index=False)
    agg.to_csv(PROCESSED / "edges_weighted.csv", index=False)
    save_table(cen.nlargest(20, "pagerank")[
        ["user_id", "community_name", "in_degree", "out_degree", "betweenness",
         "closeness", "pagerank", "cross_community_ties", "is_bot",
         "main_language", "dominant_sentiment"]], "ch4_top_users")

    # bots: the lecture says run with and without the suspects
    bots = set(cen.loc[cen["is_bot"] == True, "user_id"])          # noqa: E712
    if bots:
        Gnb = G.subgraph([n for n in G.nodes if n not in bots])
        stats["bots_removed_nodes"] = len(bots)
        stats["nodes_without_bots"] = Gnb.number_of_nodes()
        stats["edges_without_bots"] = Gnb.number_of_edges()
        if Gnb.number_of_edges() > 10:
            pnb = nx.community.louvain_communities(Gnb, seed=SEED,
                                                   resolution=N["louvain_resolution_main"])
            stats["modularity_without_bots"] = round(
                nx.community.modularity(Gnb, pnb), 4)
        log(f"\nrobustness: removing {len(bots)} bot-flagged accounts leaves "
            f"{Gnb.number_of_nodes():,} nodes / {Gnb.number_of_edges():,} edges")

    q_main = nx.community.modularity(G, parts, weight="weight")
    stats["modularity_main"] = round(q_main, 4)
    # A word of caution that belongs next to the number, not in a footnote:
    # reply graphs are sparse and tree-like, so Q is high almost by
    # construction. Q = 0.9 here does NOT mean nine-tenths of a perfectly
    # separated social world; it means most conversations never touch.
    stats["modularity_note"] = (
        "Q is high partly because a reply/mention graph is sparse and tree-like "
        f"({stats['avg_degree']:.2f} average degree, {len(true_bridges)} true "
        "bridges). High Q here means separate conversations, not necessarily "
        "separate social groups.")
    stats["communities_main"] = len(parts)
    stats["cross_community_tie_share"] = round(
        len(cross) / max(G.number_of_edges(), 1), 4)
    stats["time_window_utc"] = [str(posts["created_at"].min()),
                                str(posts["created_at"].max())]
    stats["limitations"] = [
        "One instance's federated view of ten hashtags - not all of Mastodon, "
        "and certainly not 'the public'.",
        "A reply/mention tie is an INTERACTION, not a friendship or a follow. "
        "We never collected the follower graph.",
        "One snapshot cannot separate selection (similar people connect) from "
        "influence (connected people become similar) - Chapter 4 slide 38.",
        "Betweenness and closeness are computed on the giant component only; "
        "nodes outside it have no defined distance.",
        "Bot-flagged accounts are kept but reported separately; the flag is "
        "self-declared on Mastodon, so it under-counts automation.",
    ]
    stats["privacy"] = (
        "All node ids are salted pseudonyms. No handle, display name, avatar or "
        "post URL exists anywhere in the outputs. No sensitive attribute "
        "(GDPR Art. 9) is inferred or stored. Figures label only the handful of "
        "accounts discussed in the report, and label them by pseudonym."
    )
    save_json(stats, "ch4_network_stats")

    _fig_centralities(cen)
    _fig_communities(named)
    banner("DONE - Chapter 4")


# --------------------------------------------------------------------------- #
def _name_communities(posts, parts, comm_of, min_size: int = 3) -> pd.DataFrame:
    """Name each community from the CONTENT of its members' posts.

    Evidence used, in order: distinctive hashtags (relative frequency against the
    rest of the graph), distinctive words, the stance/sentiment mix and the
    language mix. Chapter 4 slide 55: 'Name every community from its content -
    never from the colour on the picture.'
    """
    rows = []
    all_tags = Counter(t for tl in posts["tags"].dropna() for t in tl)
    total_tags = max(sum(all_tags.values()), 1)
    # graph-wide tone, so "critical" means critical RELATIVE to this corpus
    gs = posts["sentiment"].value_counts(normalize=True) * 100
    global_neg, global_pos = float(gs.get("negative", 0)), float(gs.get("positive", 0))

    for i, members in enumerate(parts):
        sub = posts[posts["user_id"].isin(members)]
        if len(members) < min_size or sub.empty:
            continue
        tags = Counter(t for tl in sub["tags"].dropna() for t in tl)
        tot = max(sum(tags.values()), 1)
        # lift = how over-represented a tag is here compared with the whole graph
        lift = {t: (c / tot) / max(all_tags[t] / total_tags, 1e-9)
                for t, c in tags.items() if c >= 3}
        top_tags = sorted(lift, key=lambda t: -lift[t] * tags[t])[:6]

        words = Counter()
        for txt in sub["text_raw"].dropna().head(600):
            for w in re.findall(r"[a-zA-ZäöüÄÖÜß']{4,}", str(txt).lower()):
                if w not in STOP:
                    words[w] += 1
        top_words = [w for w, _ in words.most_common(8)]

        sent = sub["sentiment"].value_counts(normalize=True) * 100
        langs = sub["language"].value_counts(normalize=True) * 100

        # ---- the mechanical first-draft name -------------------------------
        # Deliberately NOT based on stance: Chapter 3 concluded that our stance
        # labels are unreliable, and a name is a claim. The draft name uses only
        # evidence we trust - the most over-represented hashtag, the language,
        # and the tone relative to the graph average - and the report turns it
        # into a sentence. This is the "name it from the content" rule with the
        # content restricted to what actually survived validation.
        bits = []
        if top_tags:
            bits.append("#" + top_tags[0])
        elif top_words:
            bits.append(top_words[0])
        else:
            bits.append(f"community {i}")
        neg, pos = float(sent.get("negative", 0)), float(sent.get("positive", 0))
        if neg >= global_neg + 10:
            bits.append("critical")
        elif pos >= global_pos + 10:
            bits.append("upbeat")
        if len(langs) and langs.index[0] != "en":
            bits.append(f"{langs.index[0]}-language")
        if float(sub["author_is_bot"].mean()) > .5:
            bits.append("automated feeds")
        name = " · ".join(bits)

        rows.append({
            "community": i, "members": len(members), "posts": len(sub),
            "suggested_name": name,
            "top_hashtags": ", ".join("#" + t for t in top_tags),
            "distinctive_words": ", ".join(top_words),
            "pct_negative": round(float(sent.get("negative", 0)), 1),
            "pct_positive": round(float(sent.get("positive", 0)), 1),
            "neg_vs_corpus_pp": round(neg - global_neg, 1),
            "main_language": langs.index[0] if len(langs) else None,
            "pct_main_language": round(float(langs.iloc[0]), 1) if len(langs) else np.nan,
            "pct_bot_posts": round(float(sub["author_is_bot"].mean() * 100), 1),
        })
    return pd.DataFrame(rows).sort_values("members", ascending=False)


def _top_nonedges(G, k: int = 400):
    """Candidate pairs for link prediction: unconnected nodes that share friends."""
    deg = sorted(G.degree, key=lambda x: -x[1])[:60]
    cands = []
    for i, (u, _) in enumerate(deg):
        for v, _ in deg[i + 1:]:
            if not G.has_edge(u, v) and len(list(nx.common_neighbors(G, u, v))) > 0:
                cands.append((u, v))
    return cands[:k]


def _node_classification(G, labels: pd.Series):
    """Can the network alone predict what a user sounds like? (Chapter 4 s.42)"""
    known = {n: labels[n] for n in G.nodes if n in labels.index
             and isinstance(labels.get(n), str)}
    if len(known) < 40:
        return None
    rng = np.random.default_rng(SEED)
    nodes = np.array(sorted(known))
    rng.shuffle(nodes)
    cut = int(len(nodes) * .7)
    train, test = set(nodes[:cut]), nodes[cut:]
    correct = 0
    for n in test:
        votes = Counter(known[m] for m in G.neighbors(n) if m in train)
        if votes and votes.most_common(1)[0][0] == known[n]:
            correct += 1
    return correct / len(test) if len(test) else None


def _fig_centralities(cen: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for a, metric, title in zip(
            ax, ["in_degree", "betweenness", "closeness", "pagerank"],
            ["In-degree (attention received)", "Betweenness (brokers)",
             "Closeness (fast reach)", "PageRank (prestige)"]):
        top = cen.nlargest(10, metric).iloc[::-1]
        a.barh(top["user_id"], top[metric], color=PALETTE["accent"])
        a.set_title(title, fontsize=10, fontweight="bold", loc="left")
        a.tick_params(labelsize=7)
        a.grid(alpha=.3, axis="x", color=PALETTE["grid"]); a.set_axisbelow(True)
    fig.suptitle("Chapter 4 · four centralities, four different top-10 lists",
                 fontweight="bold", x=.05, ha="left")
    fig.tight_layout(); save_fig(fig, "ch4_centralities"); plt.close(fig)


def _fig_communities(named: pd.DataFrame) -> None:
    if named.empty:
        return
    d = named.head(8).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    lbl = [f"{r.suggested_name} ({r.members})" for r in d.itertuples()]
    ax[0].barh(lbl, d["members"], color=PALETTE["accent"])
    ax[0].set_title("Community size (accounts)", loc="left", fontweight="bold")
    ax[0].tick_params(labelsize=8)

    ax[1].barh(lbl, d["pct_negative"], color=PALETTE["negative"], label="negative")
    ax[1].barh(lbl, d["pct_positive"], left=d["pct_negative"],
               color=PALETTE["positive"], label="positive")
    ax[1].set_title("Tone inside each community (% of its posts)",
                    loc="left", fontweight="bold")
    ax[1].legend(frameon=False, ncols=2, fontsize=8)
    ax[1].tick_params(labelsize=8)
    for a in ax:
        a.grid(alpha=.3, axis="x", color=PALETTE["grid"]); a.set_axisbelow(True)
    fig.tight_layout(); save_fig(fig, "ch4_communities"); plt.close(fig)


if __name__ == "__main__":
    main()

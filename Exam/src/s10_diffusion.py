"""
STEP 10 - Social network analytics II: information diffusion  (Chapter 5)
===========================================================================

Chapter 5 asks two questions about the same network: where did information
actually go (cascades), and where could it go (simulation)? We answer both.

PART A - REAL CASCADES
----------------------
A cascade is "one seed post + every share that follows from it, each share with
one parent" (slide 9). On Mastodon the parent pointer is `in_reply_to_id`, which
we stored as `parent_post_id`. So we can rebuild genuine trees instead of
guessing them from timestamps - the lecture's mistake #5, "inferred paths as
facts", is one we simply do not have to make.

One honesty note that belongs on the slide: a reply whose parent is NOT in our
sample starts a TRUNCATED tree. We count those separately and never report them
as complete cascades.

We measure exactly the five numbers from slide 10 - size, depth, max breadth,
duration, half-life - plus structural virality (Goel et al. 2016), the average
distance between any two users in the cascade. Low = broadcast (one account,
many direct replies). High = viral (person to person, chain after chain).

PART B/C - SIMULATION
---------------------
Independent Cascade: every newly active user gets ONE chance per neighbour and
succeeds with probability p. Random -> we run it thousands of times and report
mean AND spread, never a single run (mistake #7).

Linear Threshold: a user adopts when the share of already-active neighbours
reaches theta. Deterministic for a given theta, and it shows a tipping point
rather than smooth growth.

PART D - SEED STRATEGIES
------------------------
random / highest degree / highest PageRank / community-aware (the top account in
each of the k largest communities). This is the part our stakeholder actually
pays for: if you can only ask three accounts to carry a message, which three?
"""
from __future__ import annotations

import random
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from common import (CFG, PALETTE, PROCESSED, banner, log, require, save_fig,
                    save_json, save_table, set_seed)


def _component_key(c):
    """Deterministic 'largest component' selection.

    `max(components, key=len)` is ambiguous when two components tie, and the
    winner then depends on set iteration order, which depends on
    PYTHONHASHSEED. Adding the smallest node id as a tie-break makes the choice
    reproducible across processes.
    """
    return (len(c), min(c))



DF = CFG["diffusion"]
SEED = CFG["project"]["seed"]


# =========================================================================== #
# PART A - real cascades
# =========================================================================== #
def build_cascades(posts: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    known = set(posts["post_id"])
    parent = {r.post_id: (r.parent_post_id if r.parent_post_id in known else None)
              for r in posts.itertuples(index=False)}
    truncated = {r.post_id for r in posts.itertuples(index=False)
                 if r.is_reply and r.parent_post_id not in known}

    children = defaultdict(list)
    for p, par in parent.items():
        if par:
            children[par].append(p)

    meta = posts.set_index("post_id")[["user_id", "created_at"]].to_dict("index")
    roots = [p for p, par in parent.items() if par is None and children.get(p)]

    rows, trees = [], {}
    for root in roots:
        nodes, stack, depth_of = [], [(root, 0)], {}
        while stack:
            nd, d = stack.pop()
            nodes.append(nd)
            depth_of[nd] = d
            for c in children.get(nd, []):
                stack.append((c, d + 1))
        if len(nodes) < 3:                     # a 2-post exchange is not a cascade
            continue

        times = sorted(meta[n]["created_at"] for n in nodes)
        t0, tN = times[0], times[-1]
        half_idx = (len(times) - 1) // 2
        breadth = pd.Series(list(depth_of.values())).value_counts()

        T = nx.Graph()
        T.add_nodes_from(nodes)
        for nd in nodes:
            for c in children.get(nd, []):
                if c in depth_of:
                    T.add_edge(nd, c)
        sv = nx.average_shortest_path_length(T) if T.number_of_nodes() > 1 else 0.0

        rows.append({
            "cascade_id": root,
            "size": len(nodes),
            "unique_users": len({meta[n]["user_id"] for n in nodes}),
            "depth": max(depth_of.values()),
            "max_breadth": int(breadth.max()),
            "duration_h": round((tN - t0).total_seconds() / 3600, 2),
            "half_life_h": round((times[half_idx] - t0).total_seconds() / 3600, 2),
            "structural_virality": round(float(sv), 2),
            "root_user": meta[root]["user_id"],
            "started_utc": t0,
            "contains_truncated_parent": root in truncated,
        })
        trees[root] = (depth_of, times)

    cas = pd.DataFrame(rows).sort_values("size", ascending=False)
    extra = {"n_truncated_replies": len(truncated), "n_roots": len(roots)}
    if not cas.empty:
        # Structural virality (Goel et al. 2016) is the metric the lecture asks
        # for, and we report it. But on OUR data it correlates with cascade size
        # at Spearman +0.96 - almost all of our cascades are small, and a
        # four-post cascade is not allowed to be deep. Splitting "shape" on raw
        # virality would therefore just be splitting on size and calling it a
        # finding.
        #
        # So the SHAPE LABEL uses a size-robust quantity instead: how wide the
        # tree is at its widest, divided by how deep it goes. That is the
        # lecture's own picture of the two archetypes - broadcast is "flat and
        # wide, everyone one step from the seed", viral is "deep and narrow" -
        # expressed as a number that a small cascade can still earn.
        cas["breadth_depth_ratio"] = (cas["max_breadth"] /
                                      cas["depth"].clip(lower=1)).round(2)
        cas["shape"] = np.where(cas["breadth_depth_ratio"] >= 3.0, "broadcast",
                        np.where(cas["breadth_depth_ratio"] <= 1.0, "viral", "mixed"))
        extra["spearman_size_vs_virality"] = round(float(
            cas["size"].corr(cas["structural_virality"], method="spearman")), 3)
        extra["spearman_size_vs_breadth_depth"] = round(float(
            cas["size"].corr(cas["breadth_depth_ratio"], method="spearman")), 3)
    return cas, extra


# =========================================================================== #
# PART B - Independent Cascade
# =========================================================================== #
def independent_cascade(G, seeds, p, rng) -> int:
    active, frontier = set(seeds), list(seeds)
    while frontier:
        new = []
        for u in frontier:
            for v in G.neighbors(u):
                if v not in active and rng.random() < p:
                    active.add(v)
                    new.append(v)
        frontier = new
    return len(active)


def mean_reach(G, seeds, p, runs, rng):
    xs = [independent_cascade(G, seeds, p, rng) for _ in range(runs)]
    return st.mean(xs), st.pstdev(xs)


# =========================================================================== #
# PART C - Linear Threshold
# =========================================================================== #
def linear_threshold(G, seeds, theta) -> int:
    active = set(seeds)
    changed = True
    while changed:
        changed = False
        for v in G.nodes():
            if v in active:
                continue
            nb = list(G.neighbors(v))
            if nb and sum(1 for n in nb if n in active) / len(nb) >= theta:
                active.add(v)
                changed = True
    return len(active)


# =========================================================================== #
def main() -> None:
    set_seed()
    banner("STEP 10 - INFORMATION DIFFUSION (Chapter 5)")

    posts = pd.read_parquet(require(PROCESSED / "posts_all.parquet",
                                    "src/s04_preprocess.py"))
    cen = pd.read_parquet(require(PROCESSED / "node_metrics.parquet",
                                  "src/s09_network.py"))
    edges = pd.read_csv(PROCESSED / "edges_weighted.csv")

    # ------------------------------------------------------------- PART A ---
    banner("A · real reply cascades rebuilt from parent pointers")
    cas, info = build_cascades(posts)
    log(f"replies whose parent is outside the sample (truncated): "
        f"{info['n_truncated_replies']:,}")
    if cas.empty:
        log("no cascade with 3+ posts in this window - skipping Part A")
    else:
        log(f"cascades with 3+ posts : {len(cas):,}")
        log(f"largest cascade        : {int(cas['size'].max())} posts, "
            f"depth {int(cas.loc[cas['size'].idxmax(),'depth'])}")
        log(f"median size / depth    : {cas['size'].median():.0f} / "
            f"{cas['depth'].median():.0f}")
        log(f"median half-life       : {cas['half_life_h'].median():.2f} h")
        for shape, grp in cas.groupby("shape"):
            log(f"  {shape:<10} {len(grp):>4} cascades · "
                f"median virality {grp['structural_virality'].median():.2f} · "
                f"median depth {grp['depth'].median():.0f}")
        save_table(cas.head(40), "ch5_cascades_top40")
        save_table(cas.groupby("shape").agg(
            n=("size", "size"), median_size=("size", "median"),
            median_depth=("depth", "median"),
            median_breadth=("max_breadth", "median"),
            median_breadth_depth=("breadth_depth_ratio", "median"),
            median_half_life_h=("half_life_h", "median"),
            median_virality=("structural_virality", "median")).reset_index(),
            "ch5_cascade_shapes")

        # One example of each shape, Lab 5.1 style, drawn from the larger
        # cascades so the three are comparable rather than one tree and two
        # exchanges.
        big = cas[cas["size"] >= 8]
        if big["shape"].nunique() < 3:
            big = cas[cas["size"] >= 5]
        ex = (big.sort_values("size", ascending=False)
                 .groupby("shape").head(1)[
                     ["cascade_id", "shape", "size", "depth", "max_breadth",
                      "breadth_depth_ratio", "duration_h", "half_life_h",
                      "structural_virality"]])
        log(f"size vs structural virality : Spearman "
            f"{info.get('spearman_size_vs_virality'):+.2f}  "
            f"-> virality is mostly size on this data")
        log(f"size vs breadth/depth ratio : Spearman "
            f"{info.get('spearman_size_vs_breadth_depth'):+.2f}  "
            f"-> the shape label is far less size-driven")
        save_table(ex, "ch5_cascade_examples")
        print()
        print(ex.to_string(index=False))
        _fig_cascades(cas)

    # ------------------------------------------------- build the sim graph ---
    G = nx.Graph()
    for r in edges.itertuples(index=False):
        if G.has_edge(r.source, r.target):
            G[r.source][r.target]["weight"] += r.weight
        else:
            G.add_edge(r.source, r.target, weight=r.weight)
    giant = max(nx.connected_components(G), key=_component_key)
    G = G.subgraph(giant).copy()
    log(f"\nsimulation graph        : {G.number_of_nodes():,} nodes / "
        f"{G.number_of_edges():,} edges (giant component)")

    cen_g = cen[cen["user_id"].isin(G.nodes)]
    k = DF["n_seeds"]

    strategies: dict[str, list] = {
        "degree": cen_g.nlargest(k, "degree_unw")["user_id"].tolist(),
        "pagerank": cen_g.nlargest(k, "pagerank")["user_id"].tolist(),
        "betweenness": cen_g.nlargest(k, "betweenness")["user_id"].tolist(),
    }
    # community-aware: the single best-connected account in each of the k
    # largest communities - spreads the seeds out instead of stacking them
    if "community" in cen_g and cen_g["community"].notna().any():
        big = (cen_g.dropna(subset=["community"]).groupby("community")["user_id"]
                    .size().nlargest(k).index)
        strategies["community"] = [
            cen_g[cen_g["community"] == c].nlargest(1, "degree_unw")["user_id"].iloc[0]
            for c in big]
    log("seed sets (k = %d):" % k)
    for name, s in strategies.items():
        log(f"  {name:<12} {', '.join(s)}")

    # ------------------------------------------------------------- PART B ---
    banner("B · Independent Cascade - mean reach over many random runs")
    rng = random.Random(SEED)
    runs = DF["n_runs"]
    rows = []
    for p in DF["ic_probabilities"]:
        # random baseline: many different seed sets, fewer runs each
        rnd_nodes = list(G.nodes())
        rvals = []
        for _ in range(max(runs // 20, 50)):
            s = rng.sample(rnd_nodes, k)
            rvals.append(independent_cascade(G, s, p, rng))
        rows.append({"strategy": "random", "p": p,
                     "mean_reach": st.mean(rvals), "sd": st.pstdev(rvals),
                     "pct_of_network": st.mean(rvals) / G.number_of_nodes() * 100})
        for name, seeds in strategies.items():
            m, sd = mean_reach(G, seeds, p, runs, rng)
            rows.append({"strategy": name, "p": p, "mean_reach": m, "sd": sd,
                         "pct_of_network": m / G.number_of_nodes() * 100})
        log(f"p = {p:<5} " + " · ".join(
            f"{r['strategy']} {r['mean_reach']:.1f}" for r in rows if r["p"] == p))

    ic = pd.DataFrame(rows)
    save_table(ic, "ch5_independent_cascade")
    piv = ic.pivot(index="strategy", columns="p", values="mean_reach").round(1)
    print()
    print("mean reach (users) by seed strategy and p")
    print(piv.to_string())
    gain = {}
    for p in DF["ic_probabilities"]:
        r = ic[(ic.p == p) & (ic.strategy == "random")]["mean_reach"].iloc[0]
        b = ic[(ic.p == p) & (ic.strategy != "random")]["mean_reach"].max()
        gain[p] = round((b / r - 1) * 100, 1) if r else None
    log("informed seeds beat random by: " +
        " · ".join(f"p={p}: +{g}%" for p, g in gain.items() if g is not None))

    # ------------------------------------------------------------- PART C ---
    banner("C · Linear Threshold - looking for the tipping point")
    lt_rows = []
    for theta in DF["lt_thresholds"]:
        for name, seeds in list(strategies.items()) + [
                ("random", rng.sample(list(G.nodes()), k))]:
            n = linear_threshold(G, seeds, theta)
            lt_rows.append({"strategy": name, "theta": theta, "reach": n,
                            "pct_of_network": n / G.number_of_nodes() * 100})
        log(f"theta = {theta:<5} " + " · ".join(
            f"{r['strategy']} {r['reach']}" for r in lt_rows if r["theta"] == theta))
    lt = pd.DataFrame(lt_rows)
    save_table(lt, "ch5_linear_threshold")

    best = lt[lt.strategy == "degree"].sort_values("theta")
    drops = [(a.theta, b.theta, a.reach, b.reach)
             for a, b in zip(best.itertuples(), best.iloc[1:].itertuples())
             if a.reach > 0 and b.reach < a.reach * .5]
    if drops:
        a, b, ra, rb = drops[0]
        log(f"tipping point: between theta = {a} and {b} reach drops "
            f"from {ra} to {rb} users")

    # ------------------------------------------------------------- PART D ---
    _fig_diffusion(ic, lt, G.number_of_nodes())

    save_json({
        "cascades_found": int(len(cas)),
        "truncated_replies": info["n_truncated_replies"],
        "largest_cascade_size": int(cas["size"].max()) if not cas.empty else 0,
        "median_half_life_hours": float(cas["half_life_h"].median()) if not cas.empty else None,
        "shape_counts": cas["shape"].value_counts().to_dict() if not cas.empty else {},
        "spearman_size_vs_virality": info.get("spearman_size_vs_virality"),
        "spearman_size_vs_breadth_depth": info.get("spearman_size_vs_breadth_depth"),
        "sim_nodes": G.number_of_nodes(), "sim_edges": G.number_of_edges(),
        "runs_per_setting": runs,
        "seed_sets": strategies,
        "informed_vs_random_gain_pct": gain,
        "ic_table": ic.round(3).to_dict("records"),
        "lt_tipping_point": ({"between_theta": [drops[0][0], drops[0][1]],
                              "reach_from_to": [drops[0][2], drops[0][3]]}
                             if drops else None),
        "caveats": [
            "Exposure is invisible. We observe ADOPTIONS (replies), never who "
            "merely saw a post - Chapter 5 slide 8. Every reach number is an "
            "adoption count, not an audience.",
            "Boosts are only in the data when they surfaced in a hashtag "
            "timeline; Mastodon does not expose the boosters of a post without "
            "authentication. Our cascades are therefore REPLY cascades.",
            "p and theta are not estimated from data; they are swept across a "
            "range, and the conclusion is only what holds across the range.",
            "Order is not cause. A user posting after their contact did is not "
            "evidence that the contact caused it (homophily, Chapter 4).",
        ],
    }, "ch5_diffusion")
    banner("DONE - Chapter 5")


# --------------------------------------------------------------------------- #
def _fig_cascades(cas: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].scatter(cas["size"], cas["depth"], s=18, alpha=.6,
                  c=cas["structural_virality"], cmap="viridis")
    ax[0].set_xlabel("cascade size (posts)"); ax[0].set_ylabel("depth")
    ax[0].set_xscale("log")
    ax[0].set_title("Size vs depth (colour = structural virality)",
                    fontsize=10, loc="left", fontweight="bold")

    ax[1].hist(cas["structural_virality"], bins=30, color=PALETTE["accent"],
               edgecolor="white")
    ax[1].set_xlabel("structural virality (avg. distance in the tree)")
    ax[1].set_title("Broadcast (low) vs viral (high)",
                    fontsize=10, loc="left", fontweight="bold")

    hl = cas["half_life_h"].clip(upper=48)
    ax[2].hist(hl, bins=30, color=PALETTE["accent2"], edgecolor="white")
    ax[2].axvline(hl.median(), ls="--", color=PALETTE["negative"],
                  label=f"median {hl.median():.1f} h")
    ax[2].set_xlabel("half-life (hours, clipped at 48)")
    ax[2].set_title("How fast half the cascade happens",
                    fontsize=10, loc="left", fontweight="bold")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=.3, color=PALETTE["grid"]); a.set_axisbelow(True)
    fig.suptitle("Chapter 5 · real reply cascades", fontweight="bold",
                 x=.05, ha="left")
    fig.tight_layout(); save_fig(fig, "ch5_cascades"); plt.close(fig)


def _fig_diffusion(ic: pd.DataFrame, lt: pd.DataFrame, n_nodes: int) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    colors = {"random": PALETTE["neutral"], "degree": PALETTE["accent"],
              "pagerank": PALETTE["accent2"], "betweenness": PALETTE["positive"],
              "community": PALETTE["negative"]}
    for s, grp in ic.groupby("strategy"):
        grp = grp.sort_values("p")
        ax[0].plot(grp["p"], grp["mean_reach"], "o-", label=s,
                   color=colors.get(s), lw=2)
        ax[0].fill_between(grp["p"], grp["mean_reach"] - grp["sd"],
                           grp["mean_reach"] + grp["sd"], alpha=.12,
                           color=colors.get(s))
    ax[0].set_xlabel("activation probability p"); ax[0].set_ylabel("users reached")
    ax[0].set_title("Independent Cascade · mean reach ± 1 sd",
                    loc="left", fontweight="bold")
    ax[0].legend(frameon=False, fontsize=8)

    for s, grp in lt.groupby("strategy"):
        grp = grp.sort_values("theta")
        ax[1].plot(grp["theta"], grp["reach"], "s-", label=s,
                   color=colors.get(s), lw=2)
    ax[1].set_xlabel("threshold theta"); ax[1].set_ylabel("users reached")
    ax[1].set_yscale("symlog")
    ax[1].set_title("Linear Threshold · the tipping point",
                    loc="left", fontweight="bold")
    ax[1].legend(frameon=False, fontsize=8)
    for a in ax:
        a.grid(alpha=.3, color=PALETTE["grid"]); a.set_axisbelow(True)
    fig.suptitle(f"Chapter 5 · simulated spread on {n_nodes:,} connected accounts",
                 fontweight="bold", x=.05, ha="left")
    fig.tight_layout(); save_fig(fig, "ch5_simulation"); plt.close(fig)


if __name__ == "__main__":
    main()

"""
STEP 11 - Gephi export and the network figure  (Chapter 6)
============================================================

Chapter 4 slide 47 draws the line we follow here:

    "Python computes, Gephi shows."

Every number is already computed and stored. This script does two things:

  1. writes GEXF files whose NODES CARRY THE PYTHON VALUES as attributes
     (community, the four centralities, dominant sentiment and stance,
     language, bot flag, post count). Lab 4.2 asks for exactly this, because it
     lets you open the file in Gephi and check Gephi's own Modularity and
     Betweenness against the reference values, instead of trusting either tool.

  2. renders the figure in Python as SVG, so a reproducible version of the
     picture exists even before anyone opens Gephi - same layout seed, same
     filter, same colours, every time.

Chapter 4 slide 46 lists what a good network figure does, and this one does all
six: one variable to size, one to colour, labels only on the nodes we actually
discuss, weak edges filtered *and said so*, a fixed layout seed, and the numbers
printed next to the picture.

The anti-hairball rule
----------------------
A full dump of every node produces the "hairball" the lecture warns about: it
looks impressive and says nothing. We therefore show the giant component,
filtered to accounts with at least `MIN_DEGREE` interactions, and we state the
filter in the caption. The unfiltered graph still ships as GEXF, so nothing is
hidden - the filter is a presentation choice, not a data choice.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from common import (CFG, FIG, GEPHI, PALETTE, PROCESSED, ROOT, banner, log,
                    require, save_json, set_seed)


def _component_key(c):
    """Deterministic 'largest component' selection.

    `max(components, key=len)` is ambiguous when two components tie, and the
    winner then depends on set iteration order, which depends on
    PYTHONHASHSEED. Adding the smallest node id as a tie-break makes the choice
    reproducible across processes.
    """
    return (len(c), min(c))



SEED = CFG["project"]["seed"]
MIN_DEGREE = 2          # accounts with a single interaction add noise, not shape
MAX_NODES = 600         # hard cap so the picture stays readable


def main() -> None:
    set_seed()
    banner("STEP 11 - GEPHI EXPORT + NETWORK FIGURE (Chapter 6)")

    cen = pd.read_parquet(require(PROCESSED / "node_metrics.parquet",
                                  "src/s09_network.py"))
    edges = pd.read_csv(PROCESSED / "edges_weighted.csv")

    # ------------------------------------------------- full directed graph --
    D = nx.from_pandas_edgelist(
        edges, "source", "target",
        edge_attr=["weight", "n_reply", "n_mention", "n_negative"],
        create_using=nx.DiGraph)

    attr_cols = ["community", "community_name", "in_degree", "out_degree",
                 "degree_unw", "betweenness", "closeness", "pagerank",
                 "cross_community_ties", "n_posts", "is_bot", "main_language",
                 "dominant_sentiment"]
    if "dominant_stance" in cen.columns:
        attr_cols.append("dominant_stance")

    idx = cen.set_index("user_id")
    for col in attr_cols:
        if col not in idx.columns:
            continue
        s = idx[col]
        # GEXF cannot store NaN or numpy types - cast to plain Python
        vals = {}
        for k, v in s.items():
            if k not in D:
                continue
            if pd.isna(v):
                vals[k] = -1 if np.issubdtype(type(v), np.number) else "unknown"
            elif isinstance(v, (np.integer,)):
                vals[k] = int(v)
            elif isinstance(v, (np.floating,)):
                vals[k] = round(float(v), 6)
            elif isinstance(v, (np.bool_, bool)):
                vals[k] = bool(v)
            else:
                vals[k] = str(v)
        nx.set_node_attributes(D, vals, col)
    # Gephi uses "Label" for on-canvas text; pseudonym only, never a handle.
    nx.set_node_attributes(D, {n: n for n in D.nodes}, "label")

    full = GEPHI / "network_full.gexf"
    nx.write_gexf(D, full)
    log(f"full graph   -> {full.relative_to(ROOT)}  "
        f"({D.number_of_nodes():,} nodes, {D.number_of_edges():,} edges)")

    # ------------------------------------------------------ filtered view ---
    U = D.to_undirected()
    giant = max(nx.connected_components(U), key=_component_key)
    U = U.subgraph(giant).copy()
    keep = [n for n, d in U.degree() if d >= MIN_DEGREE]
    V = U.subgraph(keep).copy()
    if V.number_of_nodes() > MAX_NODES:
        top = sorted(V.degree, key=lambda x: -x[1])[:MAX_NODES]
        V = V.subgraph([n for n, _ in top]).copy()
    if V.number_of_nodes() and not nx.is_connected(V):
        V = V.subgraph(max(nx.connected_components(V), key=_component_key)).copy()

    filt = GEPHI / "network_figure.gexf"
    nx.write_gexf(V, filt)
    log(f"figure graph -> {filt.relative_to(ROOT)}  "
        f"({V.number_of_nodes():,} nodes, {V.number_of_edges():,} edges)")

    # ------------------------------------------------------------ figures ---
    if V.number_of_nodes() >= 10:
        pos = nx.spring_layout(V, seed=SEED, k=1.6 / np.sqrt(V.number_of_nodes()),
                               iterations=320, weight="weight")
        _draw(V, pos, cen, colour_by="community_name",
              title="Who talks to whom about generative AI",
              name="ch6_network_communities")
        key = "dominant_stance" if "dominant_stance" in cen.columns else "dominant_sentiment"
        _draw(V, pos, cen, colour_by=key,
              title=f"The same network, coloured by {key.replace('_', ' ')}",
              name="ch6_network_stance")
    else:
        log("graph too small to draw a meaningful figure")

    _write_gephi_guide(D, V)
    save_json({
        "gexf_full": str(full.relative_to(ROOT)),
        "gexf_figure": str(filt.relative_to(ROOT)),
        "node_attributes_stored": attr_cols,
        "figure_filter": f"giant component, degree >= {MIN_DEGREE}, "
                         f"top {MAX_NODES} by degree",
        "figure_nodes": V.number_of_nodes(),
        "figure_edges": V.number_of_edges(),
        "layout": f"networkx spring_layout, seed {SEED}, 320 iterations, "
                  f"edge weights used",
        "svg_files": ["outputs/figures/ch6_network_communities.svg",
                      "outputs/figures/ch6_network_stance.svg"],
    }, "ch6_gephi_export")
    banner("DONE - Chapter 6")


# --------------------------------------------------------------------------- #
def _draw(V, pos, cen, colour_by: str, title: str, name: str) -> None:
    idx = cen.set_index("user_id")
    nodes = list(V.nodes())

    vals = idx[colour_by].reindex(nodes).fillna("unknown").astype(str) \
        if colour_by in idx.columns else pd.Series("unknown", index=nodes)

    # Colour the eight largest groups IN THIS FIGURE and fold the rest into one
    # honest "other" category with its count in the legend. The alternative -
    # colouring seven arbitrary groups and leaving the majority grey - makes the
    # grey look like missing data when it is really "lots of small clusters".
    counts = vals.value_counts()
    top_vals = [v for v in counts.head(8).index if v != "unknown"]
    n_other = int(counts.drop(index=top_vals, errors="ignore").sum())
    if colour_by in ("dominant_stance", "dominant_sentiment"):
        cmap = {v: PALETTE.get(v, PALETTE["neutral"]) for v in top_vals}
    else:
        base = ["#c0392b", "#e67e22", "#27ae60", "#2c3e50", "#8e44ad",
                "#16a085", "#d4a017", "#2980b9"]
        cmap = {v: base[i % len(base)] for i, v in enumerate(top_vals)}
    OTHER = "#c9d2d8"
    colours = [cmap.get(v, OTHER) for v in vals]

    pr = idx["pagerank"].reindex(nodes).fillna(0).values
    sizes = 22 + 1500 * np.sqrt(pr / max(pr.max(), 1e-9))   # sqrt: area ~ value

    fig, ax = plt.subplots(figsize=(13.5, 11.2))
    w = np.array([V[u][v].get("weight", 1) for u, v in V.edges()], dtype=float)
    nx.draw_networkx_edges(V, pos, ax=ax, edge_color="#7b8a96",
                           width=0.4 + 1.4 * (w / max(w.max(), 1)), alpha=.45)
    nx.draw_networkx_nodes(V, pos, ax=ax, node_color=colours, node_size=sizes,
                           linewidths=.6, edgecolors="white", alpha=.93)

    # Label only the accounts we actually discuss: top 8 by PageRank and the
    # top 4 brokers. Privacy: these labels are pseudonyms by construction.
    sub_idx = idx.reindex(nodes)
    disc = set(sub_idx.nlargest(6, "pagerank").index)
    if "cross_community_ties" in sub_idx.columns:
        disc |= set(sub_idx.nlargest(3, "cross_community_ties").index)
    for n in disc:
        if n in pos:
            ax.annotate(n, pos[n], fontsize=7.5, fontweight="bold", ha="center",
                        va="center", color="#11191f", xytext=(0, 11),
                        textcoords="offset points",
                        path_effects=[pe.withStroke(linewidth=2.8,
                                                    foreground="white")])

    handles = [plt.Line2D([], [], marker="o", ls="", markersize=9,
                          markerfacecolor=c, markeredgecolor="white",
                          label=f"{str(v)[:38]}  ({counts.get(v, 0)})")
               for v, c in cmap.items()]
    if n_other:
        handles.append(plt.Line2D([], [], marker="o", ls="", markersize=9,
                                  markerfacecolor=OTHER, markeredgecolor="white",
                                  label=f"all other clusters  ({n_other})"))
    # The legend goes BELOW the canvas. Inside the canvas it covered a real
    # cluster, and a legend that hides data is worse than no legend.
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.01),
              ncol=3, frameon=False, fontsize=8.5,
              title=colour_by.replace("_", " ") + "  (accounts shown)",
              title_fontsize=9, labelspacing=.5, columnspacing=1.6)

    ax.set_title(title, fontsize=16, fontweight="bold", loc="left", pad=16)
    ax.text(0, 1.012,
            f"{V.number_of_nodes():,} accounts · {V.number_of_edges():,} ties · "
            f"node size = PageRank · colour = {colour_by.replace('_',' ')} · "
            f"giant component, accounts with ≥{MIN_DEGREE} interactions · "
            f"spring layout, seed {SEED}",
            transform=ax.transAxes, fontsize=9, color="#5a6a75")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    log(f"figure -> outputs/figures/{name}.svg (+ .png)")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def _write_gephi_guide(D, V) -> None:
    p = ROOT / "docs" / "gephi_workshop.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"""# Gephi walkthrough (Chapter 6 / Lab 4.2)

The Python values are already inside the GEXF, so Gephi can be used the way the
lecture intends: to *see* the structure and to *check* our numbers - not to
compute the analysis a second time from scratch.

Files:

| File | Nodes | Edges | Use |
|---|---|---|---|
| `outputs/gephi/network_full.gexf` | {D.number_of_nodes():,} | {D.number_of_edges():,} | the complete directed graph |
| `outputs/gephi/network_figure.gexf` | {V.number_of_nodes():,} | {V.number_of_edges():,} | the filtered view behind the slide figure |

Every node already carries: `community`, `community_name`, `in_degree`,
`out_degree`, `betweenness`, `closeness`, `pagerank`, `cross_community_ties`,
`n_posts`, `is_bot`, `main_language`, `dominant_sentiment`, `dominant_stance`.

## Steps

1. **Open** `network_figure.gexf` (File -> Open). Keep *Graph Type: Directed*.
2. **Layout** -> `ForceAtlas2`.
   - tick **Dissuade Hubs** and **Prevent Overlap**
   - *Scaling* 10, *Gravity* 1.0
   - run ~60 s, then **Stop**.
3. **Statistics** (right panel): run *Average Degree*, *Network Diameter*,
   *Modularity* (resolution 1.0), *PageRank*.
4. **Appearance**
   - *Nodes -> Colour -> Partition -> `community_name`* (or `Modularity Class`
     if you want Gephi's own split)
   - *Nodes -> Size -> Ranking -> `pagerank`*, min 10 / max 90.
5. **Labels**: turn node labels on, then *Label Adjust*. The labels are
   pseudonyms (`u1a2b3c4d`) - that is deliberate and must stay that way.
6. **Filters** -> *Topology -> Giant Component*, and *Degree Range* >= {MIN_DEGREE}
   if you reopened the full file.
7. **Preview** -> *Preset: Default Straight*, Edge opacity ~30, curved edges off
   -> **Refresh** -> **Export -> SVG**.

## The comparison table Lab 4.2 asks for

Fill this in from the Statistics panel and from `outputs/tables/ch4_network_stats.json`:

| Measure | Python (networkx) | Gephi | Same? |
|---|---|---|---|
| Nodes / Edges | | | |
| Average degree | | | |
| Network diameter | | | |
| Modularity Q (res 1.0) | | | |
| Number of communities | | | |
| Top node by PageRank | | | |
| Top node by betweenness | | | |

**Expect small differences and be ready to explain them.** The usual causes:

* Gephi's *Modularity* is randomised - it has its own seed, so the community
  count can differ by one or two between runs. Ours is fixed at
  `seed = {SEED}`.
* Gephi computes betweenness on the graph *as loaded* (directed, including
  every component). We compute it on the **undirected giant component**,
  because a shortest-path distance to an unreachable node is undefined.
* Gephi's *Average Degree* for a directed graph counts in + out.
""", encoding="utf-8")
    log(f"guide  -> {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

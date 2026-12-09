# Gephi walkthrough (Chapter 6 / Lab 4.2)

The Python values are already inside the GEXF, so Gephi can be used the way the
lecture intends: to *see* the structure and to *check* our numbers - not to
compute the analysis a second time from scratch.

Files:

| File | Nodes | Edges | Use |
|---|---|---|---|
| `outputs/gephi/network_full.gexf` | 2,102 | 2,551 | the complete directed graph |
| `outputs/gephi/network_figure.gexf` | 474 | 752 | the filtered view behind the slide figure |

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
6. **Filters** -> *Topology -> Giant Component*, and *Degree Range* >= 2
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
  `seed = 42`.
* Gephi computes betweenness on the graph *as loaded* (directed, including
  every component). We compute it on the **undirected giant component**,
  because a shortest-path distance to an unreachable node is undefined.
* Gephi's *Average Degree* for a directed graph counts in + out.

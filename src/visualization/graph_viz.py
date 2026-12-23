from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from src.graph.evidence_graph import EvidenceGraph

matplotlib.use("Agg")


def _scc_layered_depths(nxg: nx.DiGraph) -> dict[str, int]:
    """Layer depths for every node, robust to cycles and disconnected
    components, via longest path over the SCC condensation DAG."""
    if nxg.number_of_nodes() == 0:
        return {}
    cond = nx.condensation(nxg)
    members = nx.get_node_attributes(cond, "members")
    comp_depth: dict[int, int] = {}
    for comp_id in nx.topological_sort(cond):
        prev = [comp_depth[p] for p in cond.predecessors(comp_id)]
        comp_depth[comp_id] = 1 + max(prev) if prev else 0
    depths: dict[str, int] = {}
    for comp_id, comp_nodes in members.items():
        for nid in comp_nodes:
            depths[nid] = comp_depth[comp_id]
    return depths


def _layered_layout(nxg: nx.DiGraph, graph: EvidenceGraph) -> dict[str, tuple[float, float]]:
    if nxg.number_of_nodes() > 0 and all(
        graph.nodes[nid].depth_from_root == 0 for nid in nxg.nodes()
    ):
        depth_map = _scc_layered_depths(nxg)
    else:
        depth_map = {nid: graph.nodes[nid].depth_from_root for nid in nxg.nodes()}

    depths: dict[int, list[str]] = {}
    for nid in nxg.nodes():
        depths.setdefault(depth_map[nid], []).append(nid)

    pos: dict[str, tuple[float, float]] = {}
    for depth, nodes in depths.items():
        x = depth * 6.0
        n = len(nodes)
        for i, nid in enumerate(sorted(nodes)):
            y = (i - (n - 1) / 2) * 4.0
            pos[nid] = (x, y)
    return pos


def _extract_focus_subgraph(
    nxg: nx.DiGraph,
    focus_nodes: set[str],
    hops: int = 2,
) -> nx.DiGraph:
    relevant: set[str] = set(focus_nodes)

    for node in focus_nodes:
        if node not in nxg:
            continue
        frontier = {node}
        for _ in range(hops):
            frontier = {p for f in frontier for p in nxg.predecessors(f)}
            relevant.update(frontier)
        frontier = {node}
        for _ in range(hops):
            frontier = {s for f in frontier for s in nxg.successors(f)}
            relevant.update(frontier)

    return nxg.subgraph(relevant)


def plot_evidence_graph(
    graph: EvidenceGraph,
    ranked_nodes: list[tuple[str, float]] | None = None,
    output_path: str | Path = "evidence_graph.png",
    fmt: str = "png",
    focus_nodes: list[str] | None = None,
    hops: int = 2,
    predicted_component: str | None = None,
) -> None:
    nxg_full = graph.build_nx()

    if focus_nodes:
        focus_set = set(focus_nodes)
        nxg = _extract_focus_subgraph(nxg_full, focus_set, hops=hops)
    else:
        nxg = nxg_full

    pos = _layered_layout(nxg, graph)

    if pos:
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        fig_w = max(8.0, min(30.0, (max(xs) - min(xs) + 8.0) / 3.0))
        fig_h = max(8.0, min(30.0, (max(ys) - min(ys) + 8.0) / 3.0))
    else:
        fig_w, fig_h = 8.0, 8.0
    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))
    fig.patch.set_facecolor("white")

    pred_lower = predicted_component.strip().lower() if predicted_component else None

    for node_id in nxg.nodes():
        is_rc = graph.nodes[node_id].is_root_cause
        is_pred = pred_lower is not None and node_id.lower() == pred_lower

        if is_rc and is_pred:
            nxg.nodes[node_id]["viz_color"] = "#2ECC40"
        elif is_pred:
            nxg.nodes[node_id]["viz_color"] = "#FFD700"
        elif is_rc:
            nxg.nodes[node_id]["viz_color"] = "#D62728"
        elif ranked_nodes and any(
            nid == node_id for nid, _ in ranked_nodes[:5]
        ):
            nxg.nodes[node_id]["viz_color"] = "#FF7F0E"
        else:
            nxg.nodes[node_id]["viz_color"] = "#7F7F7F"

    node_sizes: list[float] = []
    for node_id in nxg.nodes():
        node = graph.nodes[node_id]
        size = max(400, min(2500, node.span_count * 40))
        node_sizes.append(size)

    node_colors = [
        nxg.nodes[n].get("viz_color", "#7F7F7F") for n in nxg.nodes()
    ]

    edge_widths: list[float] = []
    edge_colors: list[str] = []
    for u, v, data in nxg.edges(data=True):
        count = int(data.get("call_count", 1))
        width = max(0.5, min(5.0, np.log10(count + 1) * 2))
        edge_widths.append(width)
        err_rate = float(data.get("error_rate", 0))
        edge_colors.append("#D62728" if err_rate > 0.01 else "#AAAAAA")

    labels = {
        n: (n[:20] + "..." if len(n) > 20 else n)
        for n in nxg.nodes()
    }

    nx.draw_networkx_edges(
        nxg, pos, ax=ax,
        width=edge_widths,
        edge_color=edge_colors,
        arrows=True,
        arrowsize=18,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.1",
        min_source_margin=15,
        min_target_margin=15,
    )

    nx.draw_networkx_nodes(
        nxg, pos, ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="black",
        linewidths=0.5,
        alpha=0.9,
    )

    nx.draw_networkx_labels(
        nxg, pos, ax=ax,
        labels=labels,
        font_size=9,
        font_color="black",
    )

    total_nodes = len(nxg_full.nodes())
    shown_nodes = len(nxg.nodes())
    s = graph.summary()
    subtitle = f" (showing {shown_nodes}/{total_nodes} services)" if focus_nodes else ""
    ax.set_title(
        f"{graph.incident_id} - {shown_nodes} services, {s['n_edges']} edges{subtitle}",
        fontsize=14, fontweight="bold", pad=15,
    )
    ax.axis("off")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_elements: list[Any] = [
        Patch(facecolor="#2ECC40", label="Correctly predicted root cause"),
        Patch(facecolor="#D62728", label="Root cause (missed)"),
        Patch(facecolor="#FFD700", label="Wrong prediction"),
        Patch(facecolor="#FF7F0E", label="Ranked suspect"),
        Patch(facecolor="#7F7F7F", label="Normal service"),
        Line2D([0], [0], color="#D62728", lw=2, label="High-error edge (>1%)"),
        Line2D([0], [0], color="#AAAAAA", lw=2, label="Normal edge"),
    ]
    ax.legend(
        handles=legend_elements, loc="upper right",
        fontsize=9, framealpha=0.9,
    )

    output = Path(output_path)
    fig.savefig(output, dpi=300, bbox_inches="tight", format=fmt)
    plt.close(fig)

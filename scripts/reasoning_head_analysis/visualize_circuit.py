"""Visualize EAP-IG reasoning circuits as a layered graph.

Produces two outputs:
1. A layered network diagram showing head-to-head composition edges
2. A simplified chain diagram showing the main reasoning pathways

Usage:
    python scripts/reasoning_head_analysis/visualize_circuit.py \
        --circuit results/.../circuit.json \
        --output results/.../circuit_visualization.png
"""
import argparse
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def load_head_edges(circuit_path, min_score=0.01):
    """Extract head-to-head edges from circuit.json, summing across q/k/v."""
    with open(circuit_path) as f:
        circuit = json.load(f)

    edges = circuit["edges"]
    head_edges = {}  # (src, tgt) -> {q: score, k: score, v: score, total: score}

    for edge_name, edge_data in edges.items():
        parts = edge_name.split("->")
        if len(parts) != 2:
            continue
        src = parts[0]
        tgt_full = parts[1]

        qkv = ""
        if "<" in tgt_full:
            tgt = tgt_full.split("<")[0]
            qkv = tgt_full.split("<")[1].rstrip(">")
        else:
            tgt = tgt_full

        if not (src.startswith("a") and tgt.startswith("a") and ".h" in src and ".h" in tgt):
            continue

        score = abs(edge_data.get("score", 0))
        if score < min_score / 3:  # individual qkv can be smaller
            continue

        key = (src, tgt)
        if key not in head_edges:
            head_edges[key] = {"q": 0, "k": 0, "v": 0, "total": 0}
        if qkv:
            head_edges[key][qkv] = score
        head_edges[key]["total"] += score

    # Filter by total score
    head_edges = {k: v for k, v in head_edges.items() if v["total"] >= min_score}
    return head_edges, circuit["cfg"]


def parse_head(name):
    """Parse 'a15.h7' -> (15, 7)"""
    parts = name.split(".")
    layer = int(parts[0][1:])
    head = int(parts[1][1:])
    return layer, head


def plot_circuit(head_edges, cfg, output_path, top_n_edges=60, title="EAP-IG Reasoning Circuit"):
    """Draw a layered graph of the reasoning circuit."""
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]

    # Get top edges by score
    sorted_edges = sorted(head_edges.items(), key=lambda x: x[1]["total"], reverse=True)
    top_edges = sorted_edges[:top_n_edges]

    # Collect all nodes that appear in top edges
    active_nodes = set()
    for (src, tgt), _ in top_edges:
        active_nodes.add(src)
        active_nodes.add(tgt)

    # Compute hub scores for sizing
    hub_in = defaultdict(float)
    hub_out = defaultdict(float)
    for (src, tgt), data in top_edges:
        hub_out[src] += data["total"]
        hub_in[tgt] += data["total"]
    hub_total = {n: hub_in.get(n, 0) + hub_out.get(n, 0) for n in active_nodes}
    max_hub = max(hub_total.values()) if hub_total else 1

    # Layout: x = layer, y = spread within layer
    node_positions = {}
    nodes_by_layer = defaultdict(list)
    for node in active_nodes:
        layer, head = parse_head(node)
        nodes_by_layer[layer].append(node)

    for layer in sorted(nodes_by_layer.keys()):
        nodes = sorted(nodes_by_layer[layer], key=lambda n: parse_head(n)[1])
        n = len(nodes)
        for i, node in enumerate(nodes):
            x = layer
            y = (i - (n - 1) / 2) * 1.2  # spread vertically
            node_positions[node] = (x, y)

    # Plot
    fig, ax = plt.subplots(figsize=(22, 10))

    # Draw edges
    max_score = top_edges[0][1]["total"] if top_edges else 1
    for (src, tgt), data in top_edges:
        if src not in node_positions or tgt not in node_positions:
            continue
        x0, y0 = node_positions[src]
        x1, y1 = node_positions[tgt]
        score = data["total"]
        alpha = 0.15 + 0.75 * (score / max_score)
        width = 0.3 + 4.0 * (score / max_score)

        # Color by dominant qkv type
        dominant = max(["q", "k", "v"], key=lambda k: data[k])
        colors = {"v": "#2196F3", "q": "#FF5722", "k": "#4CAF50"}
        color = colors[dominant]

        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="->,head_width=0.15,head_length=0.1",
                color=color, alpha=alpha, lw=width,
                connectionstyle="arc3,rad=0.1",
            ),
        )

    # Draw nodes
    for node, (x, y) in node_positions.items():
        size = 200 + 1500 * (hub_total.get(node, 0) / max_hub)
        # Color by role: mostly sender (red), mostly receiver (blue), hub (purple)
        in_score = hub_in.get(node, 0)
        out_score = hub_out.get(node, 0)
        total = in_score + out_score
        if total > 0:
            ratio = out_score / total  # 1 = pure sender, 0 = pure receiver
            r = 0.3 + 0.5 * ratio
            b = 0.3 + 0.5 * (1 - ratio)
            g = 0.2
            color = (r, g, b)
        else:
            color = (0.5, 0.5, 0.5)

        ax.scatter(x, y, s=size, c=[color], edgecolors="black", linewidths=1.0, zorder=5)
        ax.annotate(node.replace("a", "L").replace(".h", ".H"),
                    (x, y), ha="center", va="center", fontsize=6.5,
                    fontweight="bold", zorder=6)

    # Layer labels
    active_layers = sorted(nodes_by_layer.keys())
    for layer in active_layers:
        ax.text(layer, ax.get_ylim()[0] - 0.5, f"L{layer}", ha="center", va="top",
                fontsize=8, color="gray")

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#2196F3", alpha=0.7, label="V-composition (value flow)"),
        mpatches.Patch(facecolor="#FF5722", alpha=0.7, label="Q-composition (query steering)"),
        mpatches.Patch(facecolor="#4CAF50", alpha=0.7, label="K-composition (key matching)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.8, 0.2, 0.3),
                   markersize=10, label="Sender (early layers)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.3, 0.2, 0.8),
                   markersize=10, label="Receiver (late layers)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.55, 0.2, 0.55),
                   markersize=14, label="Hub (both)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9, framealpha=0.9)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(min(active_layers) - 1, max(active_layers) + 1)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved circuit visualization to {output_path}")

    # Also save a simplified chain view
    chain_path = output_path.replace(".png", "_chains.png")
    plot_chains(head_edges, cfg, chain_path, top_n_edges=top_n_edges)


def plot_chains(head_edges, cfg, output_path, top_n_edges=60):
    """Trace and visualize the main reasoning chains."""
    # Build adjacency from top edges
    sorted_edges = sorted(head_edges.items(), key=lambda x: x[1]["total"], reverse=True)
    top_edges = sorted_edges[:top_n_edges]

    adj = defaultdict(list)
    in_degree = defaultdict(float)
    out_degree = defaultdict(float)
    for (src, tgt), data in top_edges:
        adj[src].append((tgt, data["total"]))
        in_degree[tgt] += data["total"]
        out_degree[src] += data["total"]

    all_nodes = set()
    for (src, tgt), _ in top_edges:
        all_nodes.add(src)
        all_nodes.add(tgt)

    # Find chain starters: nodes with outgoing but no/low incoming
    starters = [(n, out_degree[n]) for n in all_nodes
                if out_degree.get(n, 0) > 0.02 and in_degree.get(n, 0) < 0.02]
    starters.sort(key=lambda x: x[1], reverse=True)

    # Trace chains
    def trace(start, max_depth=10):
        chain = [(start, 0)]
        visited = {start}
        current = start
        for _ in range(max_depth):
            neighbors = adj.get(current, [])
            if not neighbors:
                break
            best_tgt, best_score = max(neighbors, key=lambda x: x[1])
            if best_tgt in visited:
                break
            chain.append((best_tgt, best_score))
            visited.add(best_tgt)
            current = best_tgt
        return chain

    chains = []
    for start, _ in starters[:8]:
        chain = trace(start)
        if len(chain) >= 3:
            chains.append(chain)

    # Also trace from known hubs
    for hub in ["a11.h8", "a15.h7", "a10.h5"]:
        if hub in adj:
            chain = trace(hub)
            if len(chain) >= 2:
                chains.append(chain)

    # Deduplicate chains that share >70% nodes
    unique_chains = []
    for chain in chains:
        nodes = set(n for n, _ in chain)
        is_dup = False
        for existing in unique_chains:
            existing_nodes = set(n for n, _ in existing)
            overlap = len(nodes & existing_nodes) / max(len(nodes), len(existing_nodes))
            if overlap > 0.7:
                is_dup = True
                break
        if not is_dup:
            unique_chains.append(chain)

    # Plot
    fig, ax = plt.subplots(figsize=(20, max(4, len(unique_chains) * 1.5)))

    colors = plt.cm.Set2(np.linspace(0, 1, max(len(unique_chains), 1)))

    for i, chain in enumerate(unique_chains):
        y = -i * 1.5

        for j, (node, score) in enumerate(chain):
            layer, head = parse_head(node)
            x = layer

            # Node
            ax.scatter(x, y, s=400, c=[colors[i]], edgecolors="black", linewidths=1.5, zorder=5)
            label = f"L{layer}.H{head}"
            ax.annotate(label, (x, y), ha="center", va="center", fontsize=7,
                        fontweight="bold", zorder=6)

            # Edge to next
            if j > 0:
                prev_node = chain[j - 1][0]
                prev_layer, _ = parse_head(prev_node)
                x0 = prev_layer
                ax.annotate(
                    "", xy=(x - 0.3, y), xytext=(x0 + 0.3, y),
                    arrowprops=dict(arrowstyle="->,head_width=0.2",
                                    color=colors[i], lw=2, alpha=0.8),
                )
                # Score label on edge
                mid_x = (x0 + x) / 2
                ax.text(mid_x, y + 0.3, f"{score:.3f}", ha="center", va="bottom",
                        fontsize=6, color="gray")

    ax.set_xlim(-1, cfg["n_layers"])
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_title("Reasoning Chains (strongest paths through the circuit)", fontsize=13, fontweight="bold")
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Layer grid
    for l in range(cfg["n_layers"]):
        ax.axvline(l, color="gray", alpha=0.1, lw=0.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved chain visualization to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--circuit", required=True, help="Path to circuit.json")
    parser.add_argument("--output", required=True, help="Output PNG path")
    parser.add_argument("--top_n", type=int, default=60, help="Number of top edges to show")
    parser.add_argument("--min_score", type=float, default=0.01, help="Minimum edge score")
    parser.add_argument("--title", type=str, default="EAP-IG Reasoning Circuit")
    args = parser.parse_args()

    head_edges, cfg = load_head_edges(args.circuit, min_score=args.min_score)
    print(f"Loaded {len(head_edges)} head-to-head edges (min_score={args.min_score})")
    plot_circuit(head_edges, cfg, args.output, top_n_edges=args.top_n, title=args.title)

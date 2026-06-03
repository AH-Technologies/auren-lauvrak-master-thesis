"""Aggregate EAP-IG circuits across seeds/datasets to find stable reasoning circuits.

For each head-to-head edge, computes:
  - Mean score across runs
  - How many runs the edge appears in (consistency)
  - Only keeps edges that appear in >= min_runs

Then extracts connected components as "stable circuits" and visualizes them.

Usage:
    python scripts/reasoning_head_analysis/aggregate_circuits.py \
        --circuit_dir results/.../eap_ig \
        --output_dir results/.../eap_ig/aggregated_circuits
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def load_head_edges(circuit_path):
    """Extract head-to-head edges from a single circuit.json."""
    with open(circuit_path) as f:
        circuit = json.load(f)

    edges = {}
    for edge_name, edge_data in circuit["edges"].items():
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
        key = (src, tgt)
        if key not in edges:
            edges[key] = {"q": 0, "k": 0, "v": 0, "total": 0}
        if qkv:
            edges[key][qkv] += score
        edges[key]["total"] += score

    return edges, circuit["cfg"]


def parse_head(name):
    """Parse 'a15.h7' -> (15, 7)"""
    parts = name.split(".")
    return int(parts[0][1:]), int(parts[1][1:])


def aggregate_edges(circuit_paths, min_score_per_run=0.005):
    """Aggregate edges across multiple circuit runs."""
    all_edges = defaultdict(lambda: {"scores": [], "q_scores": [], "k_scores": [], "v_scores": []})
    cfg = None

    for path in circuit_paths:
        edges, c = load_head_edges(path)
        if cfg is None:
            cfg = c
        run_name = os.path.basename(os.path.dirname(path))

        for (src, tgt), data in edges.items():
            if data["total"] >= min_score_per_run:
                key = (src, tgt)
                all_edges[key]["scores"].append(data["total"])
                all_edges[key]["q_scores"].append(data["q"])
                all_edges[key]["k_scores"].append(data["k"])
                all_edges[key]["v_scores"].append(data["v"])

    n_runs = len(circuit_paths)

    # Compute aggregated stats
    agg = {}
    for (src, tgt), data in all_edges.items():
        n_present = len(data["scores"])
        agg[(src, tgt)] = {
            "mean_score": np.mean(data["scores"]),
            "std_score": np.std(data["scores"]) if n_present > 1 else 0,
            "n_present": n_present,
            "consistency": n_present / n_runs,
            "mean_q": np.mean(data["q_scores"]),
            "mean_k": np.mean(data["k_scores"]),
            "mean_v": np.mean(data["v_scores"]),
        }

    return agg, cfg, n_runs


def find_connected_components(edges, nodes):
    """Find connected components using union-find."""
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for (src, tgt) in edges:
        union(src, tgt)

    components = defaultdict(set)
    for n in nodes:
        components[find(n)].add(n)

    return list(components.values())


def plot_aggregated_circuit(agg, cfg, n_runs, output_path, min_consistency=0.5, top_n=80,
                            title="Aggregated Reasoning Circuit"):
    """Visualize the aggregated circuit with consistency encoding."""
    # Filter by consistency
    consistent_edges = {k: v for k, v in agg.items()
                        if v["consistency"] >= min_consistency}

    # Sort by mean score and take top N
    sorted_edges = sorted(consistent_edges.items(),
                          key=lambda x: x[1]["mean_score"], reverse=True)
    top_edges = dict(sorted_edges[:top_n])

    # Collect active nodes
    active_nodes = set()
    for src, tgt in top_edges:
        active_nodes.add(src)
        active_nodes.add(tgt)

    # Find connected components
    components = find_connected_components(top_edges.keys(), active_nodes)
    components.sort(key=len, reverse=True)

    # Assign colors to components
    comp_colors = plt.cm.Set1(np.linspace(0, 1, max(len(components), 1)))
    node_comp = {}
    for i, comp in enumerate(components):
        for node in comp:
            node_comp[node] = i

    # Hub scores
    hub_in = defaultdict(float)
    hub_out = defaultdict(float)
    for (src, tgt), data in top_edges.items():
        hub_out[src] += data["mean_score"]
        hub_in[tgt] += data["mean_score"]
    hub_total = {n: hub_in.get(n, 0) + hub_out.get(n, 0) for n in active_nodes}
    max_hub = max(hub_total.values()) if hub_total else 1

    # Layout
    nodes_by_layer = defaultdict(list)
    for node in active_nodes:
        layer, _ = parse_head(node)
        nodes_by_layer[layer].append(node)

    node_positions = {}
    for layer in sorted(nodes_by_layer.keys()):
        nodes = sorted(nodes_by_layer[layer], key=lambda n: parse_head(n)[1])
        n = len(nodes)
        for i, node in enumerate(nodes):
            node_positions[node] = (layer, (i - (n - 1) / 2) * 1.2)

    # Plot
    fig, ax = plt.subplots(figsize=(24, 12))

    max_score = max(d["mean_score"] for d in top_edges.values()) if top_edges else 1

    for (src, tgt), data in top_edges.items():
        if src not in node_positions or tgt not in node_positions:
            continue
        x0, y0 = node_positions[src]
        x1, y1 = node_positions[tgt]

        score = data["mean_score"]
        consistency = data["consistency"]

        # Width = score, alpha = consistency
        alpha = 0.2 + 0.7 * consistency
        width = 0.3 + 4.0 * (score / max_score)

        # Color by dominant qkv
        dominant = max(["q", "k", "v"], key=lambda k: data[f"mean_{k}"])
        colors = {"v": "#2196F3", "q": "#FF5722", "k": "#4CAF50"}
        color = colors[dominant]

        # Dash pattern for low consistency
        linestyle = "-" if consistency >= 0.8 else (0, (5, 3))

        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="->,head_width=0.15,head_length=0.1",
                color=color, alpha=alpha, lw=width,
                connectionstyle="arc3,rad=0.1",
                linestyle=linestyle,
            ),
        )

    # Draw nodes
    for node, (x, y) in node_positions.items():
        size = 250 + 1500 * (hub_total.get(node, 0) / max_hub)
        comp_idx = node_comp.get(node, 0)
        color = comp_colors[comp_idx]

        ax.scatter(x, y, s=size, c=[color], edgecolors="black", linewidths=1.2, zorder=5)
        ax.annotate(node.replace("a", "L").replace(".h", ".H"),
                    (x, y), ha="center", va="center", fontsize=6.5,
                    fontweight="bold", zorder=6)

    # Layer labels
    active_layers = sorted(nodes_by_layer.keys())
    ylim = ax.get_ylim()
    for layer in active_layers:
        ax.text(layer, ylim[0] - 0.5, f"L{layer}", ha="center", va="top",
                fontsize=8, color="gray")

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#2196F3", alpha=0.7, label="V-composition"),
        mpatches.Patch(facecolor="#FF5722", alpha=0.7, label="Q-composition"),
        mpatches.Patch(facecolor="#4CAF50", alpha=0.7, label="K-composition"),
        plt.Line2D([0], [0], color="gray", lw=2, label="Consistent (>=80% runs)"),
        plt.Line2D([0], [0], color="gray", lw=2, linestyle="dashed", label="Partial (<80% runs)"),
    ]
    # Add component labels
    for i, comp in enumerate(components[:5]):
        comp_nodes = sorted(comp, key=lambda n: parse_head(n))
        layers = sorted(set(parse_head(n)[0] for n in comp))
        label = f"Circuit {i+1}: {len(comp)} heads, L{layers[0]}-L{layers[-1]}"
        legend_elements.append(
            plt.Line2D([0], [0], marker="o", color="w",
                       markerfacecolor=comp_colors[i], markersize=10, label=label))

    ax.legend(handles=legend_elements, loc="upper left", fontsize=9, framealpha=0.9)

    subtitle = f"Aggregated across {n_runs} runs | min consistency={min_consistency:.0%} | top {top_n} edges"
    ax.set_title(f"{title}\n{subtitle}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_yticks([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(min(active_layers) - 1, max(active_layers) + 1)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved aggregated circuit to {output_path}")

    return components


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--circuit_dir", required=True,
                        help="Directory containing subdirs with circuit.json files")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--min_consistency", type=float, default=0.5,
                        help="Minimum fraction of runs an edge must appear in")
    parser.add_argument("--top_n", type=int, default=80)
    parser.add_argument("--min_score", type=float, default=0.005,
                        help="Minimum score per run to count an edge")
    args = parser.parse_args()

    # Find all circuit.json files
    circuit_paths = []
    for root, dirs, files in os.walk(args.circuit_dir):
        for f in files:
            if f == "circuit.json":
                circuit_paths.append(os.path.join(root, f))
    circuit_paths.sort()

    print(f"Found {len(circuit_paths)} circuit files:")
    for p in circuit_paths:
        print(f"  {p}")

    # Aggregate
    agg, cfg, n_runs = aggregate_edges(circuit_paths, min_score_per_run=args.min_score)
    print(f"\nTotal unique edges (any run): {len(agg)}")

    consistent = {k: v for k, v in agg.items() if v["consistency"] >= args.min_consistency}
    print(f"Edges with consistency >= {args.min_consistency:.0%}: {len(consistent)}")

    # Stats by consistency level
    for thresh in [1.0, 0.83, 0.67, 0.5, 0.33]:
        n = sum(1 for v in agg.values() if v["consistency"] >= thresh)
        print(f"  >= {thresh:.0%} ({int(thresh * n_runs)}/{n_runs} runs): {n} edges")

    os.makedirs(args.output_dir, exist_ok=True)

    # Visualize
    components = plot_aggregated_circuit(
        agg, cfg, n_runs,
        os.path.join(args.output_dir, "aggregated_circuit.png"),
        min_consistency=args.min_consistency,
        top_n=args.top_n,
        title="Stable Reasoning Circuits (EAP-IG, aggregated)",
    )

    # Print circuits
    print(f"\nFound {len(components)} connected components:")
    for i, comp in enumerate(components):
        nodes = sorted(comp, key=lambda n: parse_head(n))
        layers = sorted(set(parse_head(n)[0] for n in comp))
        print(f"\n  Circuit {i+1}: {len(comp)} heads, layers {layers[0]}-{layers[-1]}")
        print(f"    Heads: {', '.join(n.replace('a','L').replace('.h','.H') for n in nodes)}")

        # Find edges within this component
        comp_edges = [(src, tgt, agg[(src, tgt)])
                      for (src, tgt) in consistent
                      if src in comp and tgt in comp]
        comp_edges.sort(key=lambda x: x[2]["mean_score"], reverse=True)
        print(f"    Top edges:")
        for src, tgt, data in comp_edges[:5]:
            print(f"      {src} -> {tgt}: mean={data['mean_score']:.4f}, "
                  f"consistency={data['consistency']:.0%}")

    # Save circuit data as JSON for downstream use
    circuit_data = {
        "n_runs": n_runs,
        "circuit_files": circuit_paths,
        "min_consistency": args.min_consistency,
        "components": [],
    }
    for i, comp in enumerate(components):
        nodes = sorted(comp, key=lambda n: parse_head(n))
        comp_edges = {f"{src}->{tgt}": {
            "mean_score": float(agg[(src, tgt)]["mean_score"]),
            "consistency": float(agg[(src, tgt)]["consistency"]),
            "n_present": int(agg[(src, tgt)]["n_present"]),
        } for (src, tgt) in consistent if src in comp and tgt in comp}

        circuit_data["components"].append({
            "id": i,
            "heads": nodes,
            "head_labels": [n.replace("a", "L").replace(".h", ".H") for n in nodes],
            "n_heads": len(nodes),
            "layer_range": [min(parse_head(n)[0] for n in nodes),
                           max(parse_head(n)[0] for n in nodes)],
            "edges": comp_edges,
        })

    json_path = os.path.join(args.output_dir, "stable_circuits.json")
    with open(json_path, "w") as f:
        json.dump(circuit_data, f, indent=2)
    print(f"\nSaved circuit data to {json_path}")

    # Also save head lists per circuit for ablation
    for i, comp_data in enumerate(circuit_data["components"]):
        heads = [(parse_head(n)) for n in comp_data["heads"]]
        print(f"\nCircuit {i+1} head list (for ablation): {heads}")


if __name__ == "__main__":
    main()

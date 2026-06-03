"""Build a head_importance.pt file ordered by circuit topology (hub-outward).

Starts from the central hub (highest hub_score head) and expands outward
along the strongest edges using BFS. Heads closer to the hub get higher
importance scores. Only includes Circuit 1 (reasoning pipeline, L7+),
excluding Circuit 2 (language infrastructure, L0-L3).

This produces a head_importance.pt compatible with ablate_systematic.py,
where --do_incremental will ablate in circuit order (hub first).

Usage:
    python scripts/reasoning_head_analysis/build_circuit_importance.py \
        --circuits stable_circuits.json \
        --agg_dir aggregated_circuits/ \
        --output_dir results/.../circuit_ordered/
"""
import argparse
import json
import os
from collections import defaultdict

import torch
import numpy as np


def parse_head(name):
    parts = name.split(".")
    return int(parts[0][1:]), int(parts[1][1:])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--circuits", required=True, help="Path to stable_circuits.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_layers", type=int, default=28)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--min_score", type=float, default=0.005)
    args = parser.parse_args()

    with open(args.circuits) as f:
        data = json.load(f)

    # Use Circuit 1 (reasoning pipeline, the larger one)
    circuit1 = data["components"][0]
    circuit1_heads = set(circuit1["heads"])
    edges = circuit1["edges"]

    print(f"Circuit 1: {len(circuit1_heads)} heads")
    print(f"Circuit 1 edges: {len(edges)}")

    # Build adjacency (bidirectional for BFS, but track direction)
    adj = defaultdict(list)
    for edge_key, edge_data in edges.items():
        src, tgt = edge_key.split("->")
        score = edge_data["mean_score"]
        if score >= args.min_score:
            adj[src].append((tgt, score))
            adj[tgt].append((src, score))  # bidirectional for BFS

    # Compute hub scores to find the starting point
    hub_in = defaultdict(float)
    hub_out = defaultdict(float)
    for edge_key, edge_data in edges.items():
        src, tgt = edge_key.split("->")
        score = edge_data["mean_score"]
        hub_out[src] += score
        hub_in[tgt] += score

    hub_total = {}
    for h in circuit1_heads:
        hub_total[h] = hub_in.get(h, 0) + hub_out.get(h, 0)

    # Start from the hub with highest score
    hub = max(hub_total, key=hub_total.get)
    print(f"\nStarting BFS from hub: {hub} (hub_score={hub_total[hub]:.3f})")

    # BFS from hub, prioritizing strongest edges
    visited = set()
    order = []  # heads in circuit-expansion order
    queue = [(hub, 0)]  # (head, distance)
    visited.add(hub)

    while queue:
        # Sort queue by distance (BFS), then by edge strength for ties
        current, dist = queue.pop(0)
        order.append((current, dist, hub_total.get(current, 0)))

        # Get neighbors sorted by edge strength (strongest first)
        neighbors = sorted(adj.get(current, []), key=lambda x: x[1], reverse=True)
        for neighbor, score in neighbors:
            if neighbor not in visited and neighbor in circuit1_heads:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))

    # Add any remaining circuit heads not reached by BFS
    for h in sorted(circuit1_heads, key=lambda x: hub_total.get(x, 0), reverse=True):
        if h not in visited:
            order.append((h, 99, hub_total.get(h, 0)))
            print(f"  Warning: {h} not reached by BFS, appending at end")

    # Print the ordering
    print(f"\nCircuit-ordered heads ({len(order)} total):")
    for i, (head, dist, hub_score) in enumerate(order):
        layer, h = parse_head(head)
        print(f"  #{i+1:2d}: L{layer}.H{h} (distance={dist}, hub_score={hub_score:.3f})")

    # Build head_importance tensor
    # Score = reverse rank order (highest for hub, decreasing outward)
    head_scores = torch.zeros(args.n_layers, args.n_heads)
    n = len(order)
    for i, (head, dist, hub_score) in enumerate(order):
        layer, h = parse_head(head)
        # Score decreases from hub outward
        head_scores[layer, h] = float(n - i)

    # Build active_heads and top20_heads
    active_heads = [(parse_head(h)[0], parse_head(h)[1]) for h, _, _ in order]
    top20_heads = sorted(active_heads[:20])

    os.makedirs(args.output_dir, exist_ok=True)

    importance_path = os.path.join(args.output_dir, "head_importance.pt")
    torch.save({
        "head_scores": head_scores,
        "active_heads": active_heads,
        "top20_heads": top20_heads,
        "config": {
            "model": "Qwen/Qwen2.5-Math-1.5B",
            "method": "circuit_ordered_eap_ig",
            "description": "Heads ordered by BFS distance from central hub (L15.H7) "
                          "in the aggregated reasoning circuit. Circuit 1 only (L7-L23), "
                          "excluding language infrastructure circuit (L0-L3).",
            "n_runs_aggregated": data["n_runs"],
            "circuit_id": 0,
            "hub": hub,
            "n_circuit_heads": len(order),
            "ordering": [{"rank": i+1, "head": h, "layer": parse_head(h)[0],
                          "head_idx": parse_head(h)[1], "bfs_distance": d,
                          "hub_score": float(hs)}
                         for i, (h, d, hs) in enumerate(order)],
        },
    }, importance_path)
    print(f"\nSaved circuit-ordered importance to {importance_path}")

    # Summary for ablation planning
    print(f"\nAblation plan (incremental, hub-outward):")
    for k in [1, 2, 3, 5, 8, 10, 15, 20]:
        if k <= len(order):
            heads = [f"L{parse_head(h)[0]}.H{parse_head(h)[1]}" for h, _, _ in order[:k]]
            print(f"  top-{k:2d}: {', '.join(heads)}")


if __name__ == "__main__":
    main()

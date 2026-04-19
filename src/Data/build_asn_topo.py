"""
Script A: Build ASN topology from CAIDA as-rel.txt.

Extracts the 19-node Tier-1 clique, builds:
  - asn/asn.json       (networkx node-link format, capacity by degree)
  - asn/tunnels.txt    (K=4 shortest paths via Yen's algorithm)
"""

import os
import json
import heapq
from collections import defaultdict

AS_REL_FILE = os.path.join(os.path.dirname(__file__), "20260401.as-rel.txt")
OUT_DIR = os.path.join(os.path.dirname(__file__), "asn")

# 19 Tier-1 AS clique from file header
CLIQUE_ASN = [174, 209, 286, 701, 1239, 1299, 2828, 2914,
              3257, 3320, 3356, 3491, 5511, 6453, 6461,
              6762, 6830, 7018, 12956]

CAPACITY_BASE = 600000.0   # scaled to match gravity-model traffic magnitude
K_PATHS = 4                # Yen's K


def parse_asrel(filepath, node_set):
    """Return list of (u, v) undirected edges among node_set."""
    edges = set()
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split("|")
            if len(parts) < 2:
                continue
            try:
                a, b = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if a in node_set and b in node_set and a != b:
                edges.add((min(a, b), max(a, b)))
    return list(edges)


def build_directed_graph(edges, nodes):
    """Build adjacency list (both directions)."""
    g = defaultdict(set)
    for u, v in edges:
        g[u].add(v)
        g[v].add(u)
    return g


def degree_capacity(node, graph):
    return CAPACITY_BASE * len(graph[node])


def yen_k_shortest(graph, source, target, K):
    """Yen's algorithm for K shortest loopless paths (hop count)."""
    def dijkstra(g, src, tgt, forbidden_nodes=None, forbidden_edges=None):
        forbidden_nodes = forbidden_nodes or set()
        forbidden_edges = forbidden_edges or set()
        dist = {src: 0}
        prev = {src: None}
        pq = [(0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == tgt:
                # reconstruct
                path = []
                cur = tgt
                while cur is not None:
                    path.append(cur)
                    cur = prev[cur]
                return list(reversed(path))
            if d > dist.get(u, float("inf")):
                continue
            for v in g[u]:
                if v in forbidden_nodes:
                    continue
                if (u, v) in forbidden_edges:
                    continue
                nd = d + 1
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        return None

    A = []
    B = []
    first = dijkstra(graph, source, target)
    if first is None:
        return []
    A.append(first)

    for k in range(1, K):
        prev_path = A[k - 1]
        for i in range(len(prev_path) - 1):
            spur_node = prev_path[i]
            root_path = prev_path[:i + 1]

            forbidden_edges = set()
            for path in A:
                if path[:i + 1] == root_path and i + 1 < len(path):
                    forbidden_edges.add((path[i], path[i + 1]))

            forbidden_nodes = set(root_path[:-1])

            spur_path = dijkstra(graph, spur_node, target,
                                 forbidden_nodes=forbidden_nodes,
                                 forbidden_edges=forbidden_edges)
            if spur_path is None:
                continue
            total = root_path[:-1] + spur_path
            if total not in B:
                B.append(total)

        if not B:
            break
        B.sort(key=lambda p: len(p))
        A.append(B.pop(0))

    return A


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    node_set = set(CLIQUE_ASN)

    print("Parsing AS relationships...")
    edges = parse_asrel(AS_REL_FILE, node_set)

    # remap AS numbers to 0..N-1
    nodes = sorted(node_set)
    asn_to_idx = {asn: i for i, asn in enumerate(nodes)}
    N = len(nodes)
    print(f"Nodes: {N}, Edges (undirected): {len(edges)}")

    # build graph with remapped indices
    graph = defaultdict(set)
    for u, v in edges:
        ui, vi = asn_to_idx[u], asn_to_idx[v]
        graph[ui].add(vi)
        graph[vi].add(ui)

    # --- asn.json ---
    json_nodes = [{"id": i} for i in range(N)]
    json_links = []
    for ui in range(N):
        for vi in graph[ui]:
            cap = CAPACITY_BASE * (len(graph[ui]) + len(graph[vi])) / 2
            json_links.append({"source": ui, "target": vi, "capacity": round(cap, 1)})

    topo = {
        "directed": True,
        "multigraph": False,
        "graph": {},
        "nodes": json_nodes,
        "links": json_links,
    }
    json_path = os.path.join(OUT_DIR, "asn.json")
    with open(json_path, "w") as f:
        json.dump(topo, f)
    print(f"Saved {json_path}")

    # --- tunnels.txt ---
    tunnels_path = os.path.join(OUT_DIR, "tunnels.txt")
    lines = []
    for src in range(N):
        for dst in range(N):
            if src == dst:
                continue
            paths = yen_k_shortest(graph, src, dst, K_PATHS)
            if not paths:
                # fallback: direct if connected, else skip
                paths = [[src, dst]] if dst in graph[src] else []
            path_strs = ",".join("-".join(str(n) for n in p) for p in paths)
            lines.append(f"{src} {dst}:{path_strs}")

    with open(tunnels_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {tunnels_path}  ({len(lines)} commodity entries)")
    print("Script A done.")


if __name__ == "__main__":
    main()

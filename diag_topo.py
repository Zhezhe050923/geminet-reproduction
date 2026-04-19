"""Diagnostic: compare topology sparsity."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from networkx.readwrite import json_graph

for name in ['GEANT', 'asn', 'Facebook_pod_a', 'Facebook_pod_b']:
    path = os.path.join('src', 'Data', name, name + '.json')
    if not os.path.exists(path):
        print(f"{name}: file not found")
        continue
    with open(path) as f:
        G = json_graph.node_link_graph(json.load(f))
    n = G.number_of_nodes()
    e = G.number_of_edges()
    max_e = n * (n - 1)
    print(f"{name}: nodes={n}, edges={e}, max_directed={max_e}, sparsity={e/max_e:.3f}")

# tunnels stats
import re
for name in ['GEANT', 'asn']:
    tun = os.path.join('src', 'Data', name, 'tunnels.txt')
    if not os.path.exists(tun):
        print(f"{name}: no tunnels.txt")
        continue
    with open(tun) as f:
        lines = [l for l in f if l.strip() and ':' in l]
    total_paths = sum(len(l.split(':')[1].split(',')) for l in lines if l.split(':')[1].strip())
    comms = len(lines)
    print(f"{name}: commodities={comms}, total_paths={total_paths}, avg_paths/comm={total_paths/comms:.1f}")

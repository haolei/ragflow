import networkx as nx
from graspologic.partition import hierarchical_leiden

G = nx.powerlaw_cluster_graph(1000, 5, 0.1, seed=42)
parts = hierarchical_leiden(G, max_cluster_size=20)
levels = sorted(list(set(p.level for p in parts)))
print(f"Levels: {levels}")
for l in levels:
    pl = [p for p in parts if p.level == l]
    print(f"Level {l} community count: {len(set(p.cluster for p in pl))}")


import os
import sys
import time
import pandas as pd
import networkx as nx
import logging
import glob

# Add workspace root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from graphrag.general import leiden as cpu_leiden

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_graph_cpu(base_dir, size):
    data_path = os.path.join(base_dir, f"graph_financial_{size}")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}. Please run test_gpu_scaling.py first to generate data.")

    logging.info(f"Loading data from {data_path}...")
    t0 = time.time()
    
    # Load Nodes (Optional for NetworkX structure but good for summary)
    # NetworkX builds nodes implicitly from edges usually, but strict node loading is better
    # Reading all parquet files
    node_files = glob.glob(os.path.join(data_path, "nodes/*.parquet"))
    nodes_dfs = [pd.read_parquet(f) for f in node_files]
    nodes_df = pd.concat(nodes_dfs, ignore_index=True)
    
    edge_files = glob.glob(os.path.join(data_path, "edges/*.parquet"))
    edges_dfs = [pd.read_parquet(f) for f in edge_files]
    edges_df = pd.concat(edges_dfs, ignore_index=True)
    
    t_load_pd = time.time()
    logging.info(f"Pandas Load: {t_load_pd - t0:.2f}s")
    
    # Build NetworkX Graph
    logging.info("Building NetworkX Graph...")
    G = nx.Graph()
    
    # Add nodes with attributes if needed (Leiden uses weight/rank if present, else defaults)
    # Assuming defaults for now to match GPU test which set rank=1, weight=1
    # Adding nodes fast, converting to string to match Leiden requirements (normalize_node_names expects str)
    G.add_nodes_from([str(n) for n in nodes_df['id'].tolist()])
    
    # Add Edges
    # tuples of (src, dst, weight)
    # Convert src/dst to str as well
    st_start = time.time()
    edges_list = list(zip(edges_df['source'].astype(str), edges_df['target'].astype(str), edges_df['weight']))
    G.add_weighted_edges_from(edges_list)
    
    t_build = time.time()
    logging.info(f"NetworkX Build: {t_build - t_load_pd:.2f}s")
    
    return G, len(nodes_df), len(edges_df), t_build - t0

def test_cpu_scaling():
    base_dir = "test_data_financial"
    size = 8000000 
    
    try:
        # 1. Load Data
        G, V, E, build_time = load_graph_cpu(base_dir, size)
        
        logging.info(f"Loaded Graph: {V} Nodes, {E} Edges")
        
        # 2. Run CPU Leiden
        logging.info("Running CPU Leiden (graspologic)...")
        t_start = time.time()
        
        # args matching the GPU test defaults
        args = {
            "max_cluster_size": 12,
            "use_lcc": True,
            "seed": 0xDEADBEEF,
            "verbose": True
        }
        
        results = cpu_leiden.run(G, args)
        
        t_end = time.time()
        leiden_time = t_end - t_start
        total_time = build_time + leiden_time
        
        logging.info(f"SUCCESS: Total={total_time:.2f}s (Build={build_time:.2f}s, Leiden={leiden_time:.2f}s)")
        
        # 3. Print Summary
        summary = pd.DataFrame([{
            "V": V,
            "E": E,
            "Device": "CPU",
            "Status": "Success" if results else "Empty",
            "TotalTime": total_time,
            "BuildTime": build_time,
            "LeidenTime": leiden_time,
        }])
        
        print("\n=== CPU Performance Summary ===")
        print(summary.to_string(index=False))
        
    except Exception as e:
        logging.error(f"CPU Test Failed: {e}", exc_info=True)

if __name__ == "__main__":
    test_cpu_scaling()

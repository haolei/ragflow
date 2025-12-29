
import os
import sys
import glob
import numpy as np
import warnings
import pickle

# Ensure RAPIDS libraries are in LD_LIBRARY_PATH for dask workers
# This is necessary because dask-cuda workers might not inherit the full path resolution logic of the main process
# if libraries are in non-standard locations (like pip installed wheels).
try:
    # Find site-packages
    site_packages = next(p for p in sys.path if 'site-packages' in p)
    # Find all lib64 directories under site-packages (e.g. libcugraph/lib64, libraft/lib64)
    # Also include the generic site-packages/lib64 if it exists
    patterns = [os.path.join(site_packages, '*', 'lib64'), os.path.join(site_packages, 'lib64')]
    lib64_dirs = []
    for pattern in patterns:
        lib64_dirs.extend(glob.glob(pattern))
    
    extra_libs = ":".join(lib64_dirs)
    current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
    
    # Update LD_LIBRARY_PATH
    if extra_libs:
        os.environ['LD_LIBRARY_PATH'] = f"{current_ld_path}:{extra_libs}" if current_ld_path else extra_libs
        print(f"Updated LD_LIBRARY_PATH with {len(lib64_dirs)} paths for RAPIDS compatibility.")
except Exception as e:
    print(f"Warning: Could not automatically set LD_LIBRARY_PATH: {e}")

import time
import pandas as pd
import networkx as nx
import cudf
import cugraph
import cugraph.dask as dcg
from dask.distributed import Client
from dask_cuda import LocalCUDACluster
import logging
import dask.dataframe as dd
import dask
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Silence known dask concat FutureWarning from internal dispatch
warnings.filterwarnings(
    "ignore",
    message=r"The behavior of array concatenation with empty entries is deprecated.*",
    category=FutureWarning,
)

# Helper to create dask_cudf from local pandas via scatter/delayed to avoid "Sending large graph" warning
def create_dask_cudf_from_pandas(pdf, client, npartitions):
    import dask.dataframe as dd
    import cudf
    import dask_cudf
    from dask import delayed
    import math
    
    total_rows = len(pdf)
    if total_rows == 0:
        empty = cudf.DataFrame(pdf)
        return dask_cudf.from_cudf(empty, npartitions=1)

    # Split pandas dataframe into chunks
    # Ensure at least 1 row per chunk unless total_rows < npartitions
    real_npartitions = min(npartitions, total_rows)
    chunk_size = math.ceil(total_rows / real_npartitions)
    chunks = [pdf.iloc[i:i+chunk_size] for i in range(0, total_rows, chunk_size)]
    
    # Scatter chunks to workers (returns futures)
    # This avoids embedding the dataframe in the task graph
    futures = client.scatter(chunks)
    
    # Create delayed objects that convert pandas chunk to cudf dataframe
    # We define a meta object for valid dask inference
    meta = cudf.DataFrame(pdf.iloc[:0])
    
    @delayed
    def to_cudf(chunk):
        # Explicit constructor usage to avoid FutureWarning about from_pandas
        return cudf.DataFrame(chunk)
        
    delayed_dfs = [to_cudf(f) for f in futures]
    
    # Create dask dataframe from delayed objects
    # Note: dask_cudf.from_delayed might not be available in all versions, 
    # using dd.from_delayed with cudf meta is safer and effectively creates a dask-cudf compatible df
    return dd.from_delayed(delayed_dfs, meta=meta)

# Patch cugraph.dask.Graph if missing (modern cugraph versions use cugraph.Graph)
import cugraph.dask
import cugraph
if not hasattr(cugraph.dask, 'Graph'):
    cugraph.dask.Graph = cugraph.Graph
if not hasattr(cugraph.dask, 'connected_components'):
    # In some versions it's weakly_connected_components
    if hasattr(cugraph.dask, 'weakly_connected_components'):
        cugraph.dask.connected_components = cugraph.dask.weakly_connected_components
    else:
        cugraph.dask.connected_components = cugraph.connected_components

# Configure logging to see INFO messages from leiden.py
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(message)s', force=True)

# Disable unnecessary logging
logging.getLogger("distributed").setLevel(logging.ERROR)
logging.getLogger("dask_cuda").setLevel(logging.ERROR)

# Add workspace root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Lazy import CPU leiden to avoid heavy load on workers
# from graphrag.general import leiden as general_leiden
from graphrag.cugraph import leiden as cugraph_leiden

def test_real_gpu_comparison():
    from graphrag.general import leiden as general_leiden
    print("Initializing Local CUDA Cluster...")
    # Initialize with a subset of GPUs to avoid overwhelming the system
    cluster = LocalCUDACluster(CUDA_VISIBLE_DEVICES="0,1")
    client = Client(cluster)
    
    # Initialize Comms for distributed cuGraph
    import cugraph.dask.comms as dask_comms
    if not dask_comms.comms.is_initialized():
        dask_comms.comms.initialize(p2p=True)
    
    try:
        # 2. Generate a Hierarchical Planted Partition Graph
        # Structure:
        # - Top Level: Super-Clusters (Level 0)
        # - Sub Level: Sub-Clusters inside Super-Clusters (Level 1)
        #
        # Configuration (5x Enlarge):
        # 250 Super-Clusters
        # 4 Sub-Clusters per Super-Cluster
        # 200 Nodes per Sub-Cluster
        # Total Nodes: 250 * 4 * 200 = 200,000
        
        num_super_clusters = 250
        sub_clusters_per_super = 4
        nodes_per_sub_cluster = 200
        
        p_within_sub = 0.50     # Strong structure for Level 1
        p_within_super = 0.05   # Weak structure for Level 0 (combines sub-clusters)
        p_global = 0.00005      # Very weak noise between super-clusters
        
        cache_file = f"hier_graph_{num_super_clusters}x{sub_clusters_per_super}x{nodes_per_sub_cluster}_{p_within_sub}_{p_within_super}.pkl"
        
        if os.path.exists(cache_file):
            print(f"Loading graph from {cache_file}...")
            with open(cache_file, 'rb') as f:
                G_nx = pickle.load(f)
        else:
            print(f"Generating hierarchical planted partition graph...")
            print(f"Structure: {num_super_clusters} super-clusters x {sub_clusters_per_super} sub-clusters x {nodes_per_sub_cluster} nodes")
            
            sub_graphs = []
            for i in range(num_super_clusters):
                # Generate super-cluster with sub-structure
                # This creates 'sub_clusters_per_super' blocks with p_within_sub density
                # and connects them with p_within_super density
                g_super = nx.planted_partition_graph(
                    sub_clusters_per_super, 
                    nodes_per_sub_cluster, 
                    p_within_sub, 
                    p_within_super, 
                    seed=42 + i
                )
                sub_graphs.append(g_super)
            
            print("Merging super-clusters...")
            G_nx = nx.disjoint_union_all(sub_graphs)
            
            # Add global noise
            n_total = G_nx.number_of_nodes()
            n_noise_edges = int((n_total * (n_total - 1) / 2) * p_global)
            print(f"Adding {n_noise_edges} global noise edges...")
            
            # Use numpy for fast random edge generation
            np.random.seed(42)
            us = np.random.randint(0, n_total, n_noise_edges)
            vs = np.random.randint(0, n_total, n_noise_edges)
            
            noise_edges = []
            for u, v in zip(us, vs):
                if u != v:
                    noise_edges.append((int(u), int(v)))
            
            G_nx.add_edges_from(noise_edges)
            
            print(f"Saving graph to {cache_file}...")
            with open(cache_file, 'wb') as f:
                pickle.dump(G_nx, f)
        
        print(f"Graph stats: {G_nx.number_of_nodes()} nodes, {G_nx.number_of_edges()} edges")
        
        for n in G_nx.nodes():
            G_nx.nodes[n]['rank'] = 1.0
            G_nx.nodes[n]['weight'] = 1.0

        # 3. Run General Leiden (Graspologic - CPU)
        print("\n" + "-"*30)
        print("RUNNING GENERAL LEIDEN (CPU)")
        print("-"*30)
        start_time = time.time()
        # Graspologic internally normalizes to uppercase, so let's do it here
        # to ensure the results match the original graph nodes in the comparison loop.
        G_nx_normalized = nx.relabel_nodes(G_nx, {n: f"NODE_{n}" for n in G_nx.nodes()})
        for n in G_nx_normalized.nodes():
            G_nx_normalized.nodes[n]['rank'] = 1.0
            G_nx_normalized.nodes[n]['weight'] = 1.0
        
        general_results = general_leiden.run(G_nx_normalized, {"max_cluster_size": 300, "use_lcc": True})
        cpu_duration = time.time() - start_time
        print(f"General Leiden completed in {cpu_duration:.2f} seconds")

        # 4. Run Cugraph Leiden (GPU)
        print("\n" + "-"*30)
        print("RUNNING CUGRAPH LEIDEN (GPU)")
        print("-"*30)
        
        # MAP STRING IDS TO INTEGERS to avoid distributed renumbering crashes (string->float errors)
        # cugraph.dask often fails when renumbering back to string types due to type inference issues during merge
        sorted_nodes = sorted(list(G_nx_normalized.nodes()))
        node_to_int = {n: i for i, n in enumerate(sorted_nodes)}
        int_to_str = {i: n for n, i in node_to_int.items()}
        
        nodes_df = pd.DataFrame({
            'id': [node_to_int[n] for n in sorted_nodes], 
            'rank': [1.0]*len(sorted_nodes), 
            'weight': [1.0]*len(sorted_nodes)
        })
        
        edges_list = list(G_nx_normalized.edges())
        edges_df = pd.DataFrame({
            'source': [node_to_int[u] for u, v in edges_list], 
            'target': [node_to_int[v] for u, v in edges_list], 
            'weight': [1.0]*len(edges_list)
        })
        
        import dask_cudf
        # Use more partitions for GPU distribution
        # Scatter data to avoid "Sending large graph" warning
        # Pass PANDAS frames to helper to allow numpy splitting
        
        nodes_ddf = create_dask_cudf_from_pandas(nodes_df, client, npartitions=4)
        edges_ddf = create_dask_cudf_from_pandas(edges_df, client, npartitions=4)

        start_time = time.time()
        # Build distributed cuGraph Graph
        gpu_G = dcg.Graph(directed=False)
        gpu_G.from_dask_cudf_edgelist(edges_ddf, source='source', destination='target', renumber=True)
        
        # Run the implementation from graphrag/cugraph/leiden.py
        # Align theta with graspologic default (0.01)
        # Attempting to use cugraph default theta to see if it stabilizes results.
        cugraph_results_int = cugraph_leiden.run(gpu_G, nodes_ddf, edges_ddf, {
            "max_cluster_size": 300, 
            "use_lcc": True,
            "theta": 0.01,
            "resolution": 1.0, 
            # max_iter defaults to 100 which is better for convergence than 2
        })
        gpu_duration = time.time() - start_time
        print(f"Cugraph Leiden completed in {gpu_duration:.2f} seconds")
        
        # Map results back to string IDs for comparison
        cugraph_results = {}
        for level, communities in cugraph_results_int.items():
            level_res = {}
            for comm_id, data in communities.items():
                level_res[comm_id] = {
                    "weight": data["weight"],
                    "nodes": [int_to_str[nid] for nid in data["nodes"]]
                }
            cugraph_results[level] = level_res

        # 5. Output Summary
        print("\n" + "="*50)
        print("PERFORMANCE SUMMARY")
        print("="*50)
        print(f"CPU Implementation: {cpu_duration:.2f}s")
        print(f"GPU Implementation: {gpu_duration:.2f}s")
        if gpu_duration > 0:
            print(f"Acceleration: {cpu_duration/gpu_duration:.2f}x")
        
        print("\nHierarchy Snapshot:")
        all_levels = sorted(set(list(general_results.keys()) + list(cugraph_results.keys())))
        for level in all_levels:
            cpu_info = general_results.get(level, {})
            gpu_info = cugraph_results.get(level, {})
            print(f"Level {level}: [CPU] {len(cpu_info)} communities | [GPU] {len(gpu_info)} communities")

        # 6. Similarity Analysis
        print("\n" + "="*50)
        print("SIMILARITY ANALYSIS (ARI / NMI)")
        print("="*50)
        
        if general_results and cugraph_results:
            common_levels = sorted(set(general_results.keys()) & set(cugraph_results.keys()))
            
            for lvl in common_levels:
                print(f"\nAnalyzing Level {lvl}...")
                
                # Build maps: node -> community_id
                cpu_node_map = {}
                for cid, cdata in general_results[lvl].items():
                    for node in cdata["nodes"]:
                        cpu_node_map[node] = cid
                        
                gpu_node_map = {}
                for cid, cdata in cugraph_results[lvl].items():
                    for node in cdata["nodes"]:
                        gpu_node_map[node] = cid
                        
                # Intersection of nodes
                common_nodes = sorted(list(set(cpu_node_map.keys()) & set(gpu_node_map.keys())))
                
                # Filter out unassigned nodes (if any)
                common_nodes = [n for n in common_nodes if n in cpu_node_map and n in gpu_node_map]
                
                print(f"  Comparing over {len(common_nodes)} common nodes")
                
                if len(common_nodes) < 2:
                    print("  Not enough common nodes to calculate metrics.")
                    continue
                    
                cpu_labels = [cpu_node_map[n] for n in common_nodes]
                gpu_labels = [gpu_node_map[n] for n in common_nodes]
                
                ari = adjusted_rand_score(cpu_labels, gpu_labels)
                nmi = normalized_mutual_info_score(cpu_labels, gpu_labels)
                
                print(f"  Adjusted Rand Index (ARI): {ari:.4f}")
                print(f"  Normalized Mutual Info (NMI): {nmi:.4f}")
                
                # Interpretation
                if ari > 0.90:
                    print("  => EXCELLENT alignmnent")
                elif ari > 0.75:
                    print("  => GOOD alignment (Expected given stochasticity)")
                elif ari > 0.5:
                    print("  => MODERATE alignment")
                else:
                    print("  => LOW alignment (Verify graph construction and seed handling)")

        else:
            print("\nNo results to compare.")

    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\nShutting down cluster...")
        try:
            import cugraph.dask.comms as dask_comms
            dask_comms.comms.destroy()
        except Exception:
            pass
        client.close()
        cluster.close()

if __name__ == "__main__":
    test_real_gpu_comparison()

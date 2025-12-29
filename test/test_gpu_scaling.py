
import os
import sys
import time
import shutil
import glob
import numpy as np
import pandas as pd

# Ensure RAPIDS libraries are in LD_LIBRARY_PATH for dask workers
try:
    # Find site-packages
    site_packages = next(p for p in sys.path if 'site-packages' in p)
    # Find all lib64 directories under site-packages (e.g. libcugraph/lib64, libraft/lib64)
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

import cudf
import dask_cudf
from dask.distributed import Client
from dask_cuda import LocalCUDACluster
import logging
import gc
import cugraph

# Add workspace root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from graphrag.cugraph import leiden as cugraph_leiden

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_financial_dataset(base_dir, num_nodes):
    """
    Generates a synthetic financial knowledge graph (US Market Simulation).
    
    Structure based on User Specs:
    - ~500k Nodes Base (Scaled by num_nodes)
    - Hierarchical Communities:
        - L1: 15 Sectors (Macro)
        - L2: ~300 Industries (Micro)
    - Edge Weights:
        - Strong (10.0): Supply Chain, Subsidiaries (Intra-Community Core)
        - Medium (3.0): Competition (Intra-Community Boundary)
        - Weak (0.5): Holdings, Co-occurrence (Cross-Community Noise)
    - E/V Ratio: ~30 (Target 10M-20M edges for 500k nodes)
    """
    output_dir = os.path.join(base_dir, f"graph_financial_{num_nodes}")
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
             
    os.makedirs(output_dir)
    nodes_dir = os.path.join(output_dir, "nodes")
    edges_dir = os.path.join(output_dir, "edges")
    os.makedirs(nodes_dir)
    os.makedirs(edges_dir)
    
    # 1. Configuration
    # Scale relative to 500k benchmark
    scale = num_nodes / 500000.0
    
    # Hierarchy
    n_sectors = 15
    n_industries = int(300 * scale)
    ind_per_sector = max(1, n_industries // n_sectors)
    
    nodes_per_ind = num_nodes // n_industries
    
    logging.info(f"Generating Financial Graph: {num_nodes} Nodes")
    logging.info(f"  - Sectors: {n_sectors}")
    logging.info(f"  - Industries: {n_industries} (~{nodes_per_ind} nodes each)")
    logging.info(f"  - Target Edge Ratio: ~30-40")

    rng = np.random.default_rng(42)
    total_edges = 0
    
    # Helper to write chunks
    def write_chunk(chunk_id, src, dst, w, nodes_ids=None):
        # Edges
        df_e = pd.DataFrame({
            'source': src.astype(np.int64), 
            'target': dst.astype(np.int64), 
            'weight': w.astype(np.float32)
        })
        df_e.to_parquet(os.path.join(edges_dir, f"part_{chunk_id}.parquet"), index=False)
        
        # Nodes (Partial)
        if nodes_ids is not None:
            df_n = pd.DataFrame({'id': nodes_ids.astype(np.int64)})
            # Assign random ranks/weights for PageRank/Leiden
            df_n['rank'] = 1.0
            df_n['weight'] = 1.0 
            df_n.to_parquet(os.path.join(nodes_dir, f"part_{chunk_id}.parquet"), index=False)
            
        return len(df_e)

    chunk_idx = 0
    
    # 2. Industry Blocks (Parallel generating chunks)
    # We process industries in batches to manage RAM
    batch_size = 10 # industries per chunk
    
    for i_start in range(0, n_industries, batch_size):
        i_end = min(i_start + batch_size, n_industries)
        
        all_src = []
        all_dst = []
        all_w   = []
        all_nodes = []
        
        for i_ind in range(i_start, i_end):
            # Node Range for this Industry
            start_id = i_ind * nodes_per_ind
            end_id = start_id + nodes_per_ind
            # Clip if last
            if i_ind == n_industries - 1:
                end_id = num_nodes
            
            ind_nodes = np.arange(start_id, end_id, dtype=np.int64)
            n_local = len(ind_nodes)
            all_nodes.append(ind_nodes)
            
            # A. Core Assets (Stocks) - Approx 5%
            n_stocks = max(5, int(n_local * 0.05))
            stock_ids = ind_nodes[:n_stocks]
            other_ids = ind_nodes[n_stocks:]
            
            # --- Type 1: Strong Connections (Subsidiaries/Supply Chain Internal) ---
            # Weight: 10.0
            # Each "Other" node connects to 1-3 Stocks (Hubs)
            # Density: ~2 * n_others
            n_links = len(other_ids) * 2
            us = rng.choice(stock_ids, size=n_links)
            vs = np.repeat(other_ids, 2)[:n_links]
            all_src.append(us)
            all_dst.append(vs)
            all_w.append(np.full(len(us), 10.0))
            
            # --- Type 2: Competition (Stock-Stock) ---
            # Weight: 3.0
            # Dense core among stocks
            n_comp = n_stocks * 5
            us = rng.choice(stock_ids, size=n_comp)
            vs = rng.choice(stock_ids, size=n_comp)
            # filter self
            mask = us != vs
            all_src.append(us[mask])
            all_dst.append(vs[mask])
            all_w.append(np.full(np.sum(mask), 3.0))
            
            # --- Type 3: Events/Concepts (Dense Clustering) ---
            # Weight: 1.0 - 3.0
            # Assume 20% of 'others' are concepts that link to MANY nodes in industry
            n_concepts = int(len(other_ids) * 0.2)
            concepts = other_ids[:n_concepts]
            entities = ind_nodes  # concepts link to anyone
            
            # Each concept links to ~20 entities
            n_concept_edges = n_concepts * 20
            us = np.repeat(concepts, 20)
            vs = rng.choice(entities, size=len(us))
            all_src.append(us)
            all_dst.append(vs)
            all_w.append(np.full(len(us), 2.0)) # Averaged weight
            
        # Write Industry Batch
        c_src = np.concatenate(all_src)
        c_dst = np.concatenate(all_dst)
        c_w   = np.concatenate(all_w)
        c_nodes = np.concatenate(all_nodes)
        
        total_edges += write_chunk(chunk_idx, c_src, c_dst, c_w, c_nodes)
        chunk_idx += 1
        
        del c_src, c_dst, c_w, c_nodes
        gc.collect()
        
    logging.info(f"Generated Intra-Industry Edges. Total so far: {total_edges}")
    
    # 3. Supply Chain (Cross-Industry Strong)
    # Weight: 10.0
    # Link industries randomly
    logging.info("Generating Supply Chain (Cross-Industry)...")
    
    n_supply_rels = int(n_industries * 2) # Each industry supplies ~2 others
    supply_src = []
    supply_dst = []
    supply_w = []
    
    for _ in range(n_supply_rels):
        # Pick Ind A -> Ind B
        idx_a, idx_b = rng.choice(n_industries, 2, replace=False)
        
        # Pick nodes from A (Suppliers) and B (Consumers)
        start_a = idx_a * nodes_per_ind
        start_b = idx_b * nodes_per_ind
        
        # 50 edges per relation
        us = rng.integers(start_a, start_a + nodes_per_ind, 50)
        vs = rng.integers(start_b, start_b + nodes_per_ind, 50)
        
        supply_src.append(us)
        supply_dst.append(vs)
        supply_w.append(np.full(len(us), 10.0))
        
    # Write Supply Chain Chunk
    if supply_src:
        total_edges += write_chunk(chunk_idx, np.concatenate(supply_src), np.concatenate(supply_dst), np.concatenate(supply_w))
        chunk_idx += 1
        
    # 4. Institutional Holdings (Global Noise / Weak)
    # Weight: 0.5 (CRITICAL)
    # Picks "Institutions" (random nodes) connecting to GLOBAL set
    logging.info("Generating Institutional Holdings...")
    
    n_institutions = max(50, int(100 * scale))
    # Pick random IDs to be "BlackRock" etc
    inst_ids = rng.choice(num_nodes, n_institutions, replace=False)
    
    inst_src = []
    inst_dst = []
    inst_w = []
    
    for inst_id in inst_ids:
        # Portfolio size: 1000 - 5000 stocks (if scale allows)
        port_size = rng.integers(1000, 5000)
        # Random targets globally
        targets = rng.integers(0, num_nodes, port_size)
        
        inst_src.append(np.full(port_size, inst_id))
        inst_dst.append(targets)
        inst_w.append(np.full(port_size, 0.5, dtype=np.float32))
        
    if inst_src:
        total_edges += write_chunk(chunk_idx, np.concatenate(inst_src), np.concatenate(inst_dst), np.concatenate(inst_w))
        chunk_idx += 1

    logging.info(f"Final Dataset: {num_nodes} Nodes, {total_edges} Edges")
    
    # Metadata
    pd.DataFrame({'V': [num_nodes], 'E': [total_edges]}).to_parquet(os.path.join(output_dir, "metadata.parquet"))
    return output_dir, num_nodes, total_edges


import math

def estimate_gpu_workers(V, E, gpu_mem_gb=16):
    """
    Estimate needed GPUs using data-driven formula (Jan 2026).
    Formula: Base 4GB + V*6KB + E*80B
    """
    base_overhead = 4 * 1024**3
    node_bytes = V * 6000
    # Safe estimate for edge memory overhead in Dask shuffle
    edge_bytes = E * 80
    
    mem_bytes = base_overhead + node_bytes + edge_bytes
    gpu_capacity = gpu_mem_gb * 1024**3
    
    n_gpus = max(1, math.ceil(mem_bytes / gpu_capacity))
    return n_gpus, mem_bytes / 1024**3

def test_scaling():
    # Target size for 4 GPUs (16GB each = 64GB Total)
    # User Spec: 500k nodes for financial simulation.
    # We will generate a scaled-up version (x4) to stress test a 4 GPU cluster
    # 2M nodes should yield ~80M edges, which is moderate.
    sizes = [8000000, 16000000, 32000000] # Scaled to 8M, 16M, 32M nodes per user request
    
    base_dir = "test_data_financial"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        
    results = []
    
    for size in sizes:
        # 1. Generate Data (Parquet)
        path, V, E = generate_financial_dataset(base_dir, size)
        
        # 2. Allocate Resources
        # We assume 16GB cards for calculation as requested
        n_gpus, est_mem = estimate_gpu_workers(V, E, gpu_mem_gb=16)
        
        # Cap at 8 GPUs if estimation exceeds available hardware
        if n_gpus > 8:
            logging.warning(f"Estimated need for {n_gpus} GPUs, but capping at 8.")
            n_gpus = 8

        try:
            # 3. Initialize Cluster
            # Prioritize GPUs 1-6 (Idle), then 0, then 7 (Busy)
            preferred_indices = [1, 2, 3, 4, 5, 6, 0, 7]
            selected_indices = preferred_indices[:n_gpus]
            cuda_visible_devices = ",".join(map(str, selected_indices))
            
            logging.info(f"--- Launching Cluster with {n_gpus} GPUs (Devices: {cuda_visible_devices}) ---")
            cluster = LocalCUDACluster(CUDA_VISIBLE_DEVICES=cuda_visible_devices)
            client = Client(cluster)
            import cugraph.dask.comms as dask_comms
            dask_comms.comms.initialize(p2p=True)
            
            # 4. Load Data (Lazy Dask)
            # Read directory of parquet files
            # This does NOT load all data to memory, only metadata
            nodes_ddf = dask_cudf.read_parquet(os.path.join(path, "nodes/*.parquet"))
            edges_ddf = dask_cudf.read_parquet(os.path.join(path, "edges/*.parquet"))
            
            # Repartition for parallelism
            # Good practice: 2-8 partitions per worker
            nodes_ddf = nodes_ddf.repartition(npartitions=n_gpus*8)
            edges_ddf = edges_ddf.repartition(npartitions=n_gpus*8)
            
            start_t = time.time()
            
            # 5. Build Graph
            # This triggers the first heavy shuffle
            t_build_start = time.time()
            logging.info("Building Graph (triggers shuffle)...")
            G = cugraph.Graph(directed=False)
            G.from_dask_cudf_edgelist(edges_ddf, source='source', destination='target', renumber=True)
            t_build_end = time.time()
            
            # 6. Run Leiden
            t_leiden_start = time.time()
            logging.info(f"Graph loaded (Build time: {t_build_end - t_build_start:.2f}s). Running Leiden...")
            
            # User customization: Increase max_cluster_size to 1000 to reduce hierarchical levels
            res = cugraph_leiden.run(G, nodes_ddf, edges_ddf, {
                "max_cluster_size": 1000, 
                "theta": 0.01,
                "resolution": 1.0,
                "max_iter": 20
            })
            t_leiden_end = time.time()
            
            if not res:
                raise ValueError("Empty result")
                
            dur = time.time() - start_t
            logging.info(f"SUCCESS: Total={dur:.2f}s (Build={t_build_end - t_build_start:.2f}s, Leiden={t_leiden_end - t_leiden_start:.2f}s)")
            results.append({
                'V': V, 'E': E, 'GPUs': n_gpus, 'Status': 'Success', 
                'TotalTime': dur, 'BuildTime': t_build_end - t_build_start, 
                'LeidenTime': t_leiden_end - t_leiden_start,
                'EstGB': est_mem
            })
            
        except Exception as e:
            logging.error(f"FAILED: {e}")
            results.append({'V': V, 'E': E, 'GPUs': n_gpus, 'Status': 'Failed', 'Error': str(e), 'EstGB': est_mem})
        finally:
            try:
                dask_comms.comms.destroy()
                client.close()
                cluster.close()
            except:
                pass
            time.sleep(10)
                
    print(pd.DataFrame(results))
    pd.DataFrame(results).to_csv("scaling_results.csv", index=False)

if __name__ == "__main__":
    test_scaling()

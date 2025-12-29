
import os
import sys
import time
import shutil
import math
import glob
import numpy as np
import pandas as pd
import logging
import gc
import cudf
import dask_cudf
from dask.distributed import Client
from dask_cuda import LocalCUDACluster
import cugraph

# Add workspace root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from graphrag.cugraph import leiden as cugraph_leiden

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_estimation(V, E, gpu_mem_gb=16):
    """
    Derived from Physical Verification (Jan 2026).
    Data Points (Peak Memory):
      500k Nodes, 25M Edges  -> 8.5 GB
      1M Nodes,   63M Edges  -> 12.7 GB
      2M Nodes,   177M Edges -> 21.2 GB
      
    Analysis:
      Memory scales linearly with V (~8.5 KB/node) in this regime.
      E has lower impact than expected, but we keep a safety term.
      Base overhead for Dask-CUDA cluster is significant (~4GB).
      
    Formula:
      Base: 4 GB
      Per Node: 6 KB (DataFrame rows, renumbering maps)
      Per Edge: 80 Bytes (Storage + Shuffle buffer)
      
    This predicts:
      500k: 4 + 3 + 2 = 9 GB (Actual 8.5) -> Safe
      2M:   4 + 12 + 14 = 30 GB (Actual 21.2) -> Conservative/Safe
      5M:   4 + 30 + 65 = ~99 GB -> Requires ~7x 16GB cards.
    """
    base_overhead = 4 * 1024**3
    node_bytes = V * 6000
    edge_bytes = E * 80
    
    mem_bytes = base_overhead + node_bytes + edge_bytes
    
    gpu_capacity = gpu_mem_gb * 1024**3
    n_gpus = max(1, math.ceil(mem_bytes / gpu_capacity))
    return n_gpus, mem_bytes / 1024**3

def generate_block_edges(start_node_id, num_nodes, p_in, seed):
    """Generate random edges using numpy."""
    rng = np.random.default_rng(seed)
    approx_edges = int(num_nodes * (num_nodes - 1) / 2 * p_in)
    if approx_edges == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    n_gen = int(approx_edges * 1.1) + 100
    us = rng.integers(0, num_nodes, n_gen, dtype=np.int64)
    vs = rng.integers(0, num_nodes, n_gen, dtype=np.int64)
    
    mask = us < vs 
    us = us[mask]
    vs = vs[mask]
    
    if len(us) > approx_edges:
        us = us[:approx_edges]
        vs = vs[:approx_edges]
        
    return us + start_node_id, vs + start_node_id

def generate_synthetic_parquet(base_dir, num_nodes):
    """Generates synthetic graph to parquet."""
    output_dir = os.path.join(base_dir, f"graph_{num_nodes}")
    if os.path.exists(output_dir):
        try:
             meta = pd.read_parquet(os.path.join(output_dir, "metadata.parquet"))
             return output_dir, int(meta['V'][0]), int(meta['E'][0])
        except:
             shutil.rmtree(output_dir)
             
    os.makedirs(output_dir)
    nodes_dir = os.path.join(output_dir, "nodes")
    edges_dir = os.path.join(output_dir, "edges")
    os.makedirs(nodes_dir)
    os.makedirs(edges_dir)
    
    nodes_per_sub = 200
    subs_per_super = 4
    nodes_per_super = nodes_per_sub * subs_per_super # 800
    
    num_super_clusters = max(1, int(num_nodes / nodes_per_super))
    actual_nodes = num_super_clusters * nodes_per_super
    
    logging.info(f"Generating {actual_nodes} nodes (Target: {num_nodes})...")
    
    total_edges = 0
    chunk_size = 100 
    
    for chunk_idx, i_start in enumerate(range(0, num_super_clusters, chunk_size)):
        i_end = min(i_start + chunk_size, num_super_clusters)
        all_src, all_dst = [], []
        
        for i in range(i_start, i_end):
            sc_start_id = i * nodes_per_super
            for sub_i in range(subs_per_super):
                sub_start = sc_start_id + (sub_i * nodes_per_sub)
                u, v = generate_block_edges(sub_start, nodes_per_sub, 0.5, seed=i*10+sub_i)
                all_src.append(u)
                all_dst.append(v)
            u, v = generate_block_edges(sc_start_id, nodes_per_super, 0.05, seed=i*99)
            all_src.append(u)
            all_dst.append(v)
            
        chunk_src = np.concatenate(all_src)
        chunk_dst = np.concatenate(all_dst)
        
        df_edges = pd.DataFrame({'source': chunk_src, 'target': chunk_dst, 'weight': 1.0})
        df_edges['source'] = df_edges['source'].astype('int64')
        df_edges['target'] = df_edges['target'].astype('int64')
        df_edges.to_parquet(os.path.join(edges_dir, f"part_{chunk_idx}.parquet"), index=False)
        total_edges += len(df_edges)
        
        node_ids = np.arange(i_start * nodes_per_super, i_end * nodes_per_super, dtype=np.int64)
        df_nodes = pd.DataFrame({'id': node_ids, 'rank': 1.0, 'weight': 1.0})
        df_nodes.to_parquet(os.path.join(nodes_dir, f"part_{chunk_idx}.parquet"), index=False)
        
        del df_edges, df_nodes, chunk_src, chunk_dst
        gc.collect()

    p_global = 0.00005
    n_global = int((actual_nodes * (actual_nodes-1) / 2) * p_global)
    if n_global > 0:
        rng = np.random.default_rng(42)
        us = rng.integers(0, actual_nodes, n_global, dtype=np.int64)
        vs = rng.integers(0, actual_nodes, n_global, dtype=np.int64)
        mask = us != vs
        df_noise = pd.DataFrame({'source': us[mask], 'target': vs[mask], 'weight': 1.0})
        df_noise.to_parquet(os.path.join(edges_dir, "noise.parquet"), index=False)
        total_edges += len(df_noise)
        
    logging.info(f"Dataset generated: {actual_nodes} nodes, {total_edges} edges")
    pd.DataFrame({'V': [actual_nodes], 'E': [total_edges]}).to_parquet(os.path.join(output_dir, "metadata.parquet"))
    
    return output_dir, actual_nodes, total_edges

import threading
import subprocess

class GPUMonitor(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__()
        self.interval = interval
        self.running = True
        self.peak_memory_mb = 0
        self.history = []

    def run(self):
        while self.running:
            try:
                # Use nvidia-smi to get memory used per GPU
                # We assume we are checking the GPUs being used. 
                # If dask uses all visible, we might sum them or take max.
                # For this test we usually run on 1 or 2.
                # Let's verify peak TOTAL usage (sum of all GPUs allocated)
                res = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    encoding="utf-8"
                )
                # Split lines, parse integers
                mems = [int(x.strip()) for x in res.strip().split('\n') if x.strip()]
                
                # We want the peak of the SUM of active GPUs (approx for cluster usage)
                # But since we might be running alongside other stuff, careful.
                # Assuming cleaner env for test.
                current_total = sum(mems) # simple sum approach
                self.history.append(current_total)
                self.peak_memory_mb = max(self.peak_memory_mb, current_total)
            except Exception as e:
                pass
            time.sleep(self.interval)

    def stop(self):
        self.running = False
        self.join()
        return self.peak_memory_mb

def test_estimator_calibration():
    # 1. Define Synthetic Scenarios
    # Test range: Small to Huge
    # We add 1M size to get better data points
    node_sizes = [500000, 1000000, 2000000, 5000000] 
    
    base_dir = "test_data_est"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
        
    print("\n\n=== 1. Worker Estimation Table (Formula Dry Run) ===")
    print(f"{'Nodes':<12} | {'Edges':<12} | {'Est.Mem (GB)':<12} | {'Req. 16G Cards':<15} | {'Req. 32G Cards':<15}")
    print("-" * 80)
    
    test_datasets = []
    
    for size in node_sizes:
        # Generate metadata but don't load yet
        path, V, E = generate_synthetic_parquet(base_dir, size)
        
        needed_16, mem_gb = get_estimation(V, E, gpu_mem_gb=16)
        needed_32, _ = get_estimation(V, E, gpu_mem_gb=32)
        
        print(f"{V:<12} | {E:<12} | {mem_gb:<12.2f} | {needed_16:<15} | {needed_32:<15}")
        test_datasets.append((path, V, E, needed_32, mem_gb))

    print("-" * 80)
    print("\nNote: 'Req 32G Cards' matches current available hardware for verification.")
    
    # 2. Validation Run
    
    print("\n\n=== 2. Physical Verification & Data Collection ===")
    collected_data = [] # (V, E, peak_gb)
    
    for path, V, E, req_32g, est_mem in test_datasets:
        # We limit verification to cases that require 1 or 2 GPUs to keep test fast
        if req_32g > 2:
            print(f"Skipping {V} nodes (Requires {req_32g} GPUs) which exceeds typical test cluster or takes too long.")
            continue
            
        print(f"\n--- Testing {V} Nodes ({E} Edges) ---")
        print(f"Estimated Memory: {est_mem:.2f} GB")
        
        n_gpus = req_32g
        if n_gpus > 4:
            continue

        try:
            print(f"Launching Cluster with {n_gpus} GPUs...")
            cluster = LocalCUDACluster(CUDA_VISIBLE_DEVICES=",".join(map(str, range(n_gpus))))
            client = Client(cluster)
            
            # Start Monitor
            monitor = GPUMonitor(interval=0.2)
            monitor.start()
            
            import cugraph.dask.comms as dask_comms
            if not dask_comms.comms.is_initialized():
                dask_comms.comms.initialize(p2p=True)
            
            logging.info("Cluster ready. Loading data...")
            start_t = time.time()
            
            # Load
            nodes_ddf = dask_cudf.read_parquet(os.path.join(path, "nodes/*.parquet"))
            edges_ddf = dask_cudf.read_parquet(os.path.join(path, "edges/*.parquet"))
            
            nodes_ddf = nodes_ddf.repartition(npartitions=n_gpus*8)
            edges_ddf = edges_ddf.repartition(npartitions=n_gpus*8)
            
            # Build
            logging.info("Building Graph...")
            G = cugraph.Graph(directed=False)
            G.from_dask_cudf_edgelist(edges_ddf, source='source', destination='target', renumber=True)
            
            # Run Leiden (Compute Intensive)
            logging.info("Running Leiden...")
            cugraph_leiden.run(G, nodes_ddf, edges_ddf, {
                "max_cluster_size": 300, 
                "max_iter": 20
            })
            
            dur = time.time() - start_t
            peak_mb = monitor.stop() # MB
            peak_gb = peak_mb / 1024.0
            
            # BASE usage adjustment
            # Assuming 'empty' GPU has ~0 usage (or we should have captured start usage)
            # But the monitor captures 'total used' - if we started from 0 used, it's correct.
            # Usually there is system overhead (~300MB). Let's assume raw reading.
            
            print(f"[SUCCESS] Processed in {dur:.2f}s. Peak Memory: {peak_gb:.2f} GB")
            collected_data.append({'V': V, 'E': E, 'PeakGB': peak_gb})
            
        except Exception as e:
            if 'monitor' in locals() and monitor.is_alive():
                monitor.stop()
            print(f"[FAILED] Error: {e}")
        finally:
            try:
                dask_comms.comms.destroy()
                client.close()
                cluster.close()
            except:
                pass
            time.sleep(5)

    # 3. Derive Formula
    if collected_data:
        print("\n\n=== 3. Derived Estimation Formula ===")
        print("Data Points:")
        for d in collected_data:
            print(f"  V={d['V']}, E={d['E']} -> Peak={d['PeakGB']:.2f} GB")
            
        # Fit Linear Model: Peak = C * (V*alpha + E) + overhead?
        # Usually E dominates memory. 
        # Let's try to find 'Bytes Per Edge' and 'Bytes Per Node'
        # Mem (Bytes) = V * B_v + E * B_e
        # We can solve for B_v, B_e if we have 2 points.
        # But E is related to V approx linearly in sparse graphs? No, E varies.
        # Here we have 500k->25M, 1M->?, 2M->177M
        
        # Simple heuristic derivation
        # We can use numpy lstsq
        # A = [ [V, E] ... ]
        # y = [ PeakBytes ... ]
        # x = [B_v, B_e]
        
        try:
            vars_matrix = np.array([[d['V'], d['E']] for d in collected_data])
            peaks_bytes = np.array([d['PeakGB'] * 1024**3 for d in collected_data])
            
            # Solve Ax = b for non-negative x
            # Since we have few points and maybe noise, simple lstsq
            solution, residuals, rank, s = np.linalg.lstsq(vars_matrix, peaks_bytes, rcond=None)
            byte_per_node = solution[0]
            byte_per_edge = solution[1]
            
            print(f"\nDerived Coefficients (Linear Fit):")
            print(f"  Bytes per Node (V): {byte_per_node:.2f}")
            print(f"  Bytes per Edge (E): {byte_per_edge:.2f}")
            
            # Propose new formula with Safety Factor
            print("\nRecommended Formula (with 1.5x Safety Margin):")
            rec_node = byte_per_node * 1.5
            rec_edge = byte_per_edge * 1.5
            
            print(f"  mem_bytes = (V * {rec_node:.0f} + E * {rec_edge:.0f})")
            
            # Check 5M prediction
            # 5M, ~800M edges
            pred_5m = (5000000 * rec_node + 817000000 * rec_edge) / 1024**3
            print(f"  Prediction for 5M Nodes (817M Edges): {pred_5m:.2f} GB")
            
        except Exception as e:
            print(f"Could not derive formula: {e}")


if __name__ == "__main__":
    test_estimator_calibration()

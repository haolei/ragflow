"""
Distributed cuGraph Data Loading.

Uses dask_cudf for distributed loading and cugraph.dask for
distributed graph operations on Kubernetes.
"""
import logging
import os
import cugraph
import dask_cudf
import cugraph.dask as dcg
from typing import List, Tuple

from graphrag.cugraph.storage import get_latest_version_from_dir, create_version_timestamp
from pathlib import Path


def load_distributed_graph(
    nodes_paths: List[str], 
    edges_paths: List[str]
) -> Tuple[cugraph.Graph, dask_cudf.DataFrame, dask_cudf.DataFrame]:
    """
    Load graph using dask_cudf for distributed multi-GPU processing.
    
    This function must be called AFTER DaskKubeCluster is initialized
    and connected. The Dask scheduler distributes data across GPU workers.
    
    Args:
        nodes_paths: Paths to nodes.parquet (accessible from all workers)
        edges_paths: Paths to edges.parquet (accessible from all workers)
        
    Returns:
        (G, nodes_ddf, edges_ddf) - Distributed graph and DataFrames
    """
    logging.info(f"Loading distributed graph: {len(edges_paths)} edge files, {len(nodes_paths)} node files")
    
    # Load edges as distributed DataFrame
    edges_ddf = dask_cudf.read_parquet(edges_paths)
    nodes_ddf = dask_cudf.read_parquet(nodes_paths)
    
    logging.info("Building distributed cugraph Graph...")
    
    # Create distributed Graph
    G = cugraph.Graph(directed=False)
    G.from_dask_cudf_edgelist(
        edges_ddf,
        source="source",
        destination="target",
        edge_attr="weight",
        renumber=True  # Handle non-contiguous IDs
    )
    
    return G, nodes_ddf, edges_ddf

def prepare_merge_inputs(pending_path: str, global_path: str) -> Tuple[List[str], List[str], str]:
    """
    Identify all Parquet files to merge.
    
    This runs on the orchestrator node (no GPU needed).
    Paths must be accessible from all Kubernetes workers (e.g., S3, GCS, PVC).
    """
    latest_global = get_latest_version_from_dir(Path(global_path))
    
    nodes_paths = []
    edges_paths = []
    
    if latest_global:
        nodes_paths.append(str(latest_global / "nodes.parquet"))
        edges_paths.append(str(latest_global / "edges.parquet"))
        
    # Manually list pending since we have the specific path
    p_path = Path(pending_path)
    if p_path.exists():
        pending_subgraphs = [d for d in p_path.iterdir() if d.is_dir()]
        for sg_path in pending_subgraphs:
            nodes_paths.append(str(sg_path / "nodes.parquet"))
            edges_paths.append(str(sg_path / "edges.parquet"))
        
    return nodes_paths, edges_paths, create_version_timestamp()

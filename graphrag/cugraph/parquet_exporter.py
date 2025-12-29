# Parquet Export Module
"""
Export NetworkX graphs to Parquet format for GraphScope consumption.
Handles DataFrame conversion and schema standardization.
"""

import logging
from pathlib import Path
from typing import Tuple, Union, Optional

import networkx as nx
import pandas as pd

from graphrag.cugraph.storage import get_pending_subgraph_path


def graph_to_dataframes(graph: nx.Graph, is_global: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert a NetworkX graph to Pandas DataFrames for nodes and edges.
    
    Schema:
    - Nodes: id, label, description, source_id, weight, entity_type
    - Edges: source, target, type, weight, source_id, description
    
    Args:
        graph: NetworkX graph with node/edge attributes
        is_global: If True, trim descriptions to 200 chars. If False, keep full text (for subgraphs).
        
    Returns:
        Tuple of (nodes_df, edges_df)
    """
    # Extract nodes
    nodes_data = []
    for node_id, attrs in graph.nodes(data=True):
        desc = attrs.get("description", "")
        if is_global:
            desc = _trim_text(desc, 200)
            
        nodes_data.append({
            "id": str(node_id),
            "label": "Entity",
            "entity_type": attrs.get("entity_type", "UNKNOWN"),
            "description": desc,
            "source_id": attrs.get("source_id", []),
            "weight": float(attrs.get("weight", 1.0)),
            "rank": int(attrs.get("rank", 0)),
            "pagerank": float(attrs.get("pagerank", 0.0)),
        })
    
    nodes_df = pd.DataFrame(nodes_data)
    
    # Extract edges
    edges_data = []
    for source, target, attrs in graph.edges(data=True):
        desc = attrs.get("description", "")
        if is_global:
            desc = _trim_text(desc, 200)
            
        edges_data.append({
            "source": str(source),
            "target": str(target),
            "type": attrs.get("type", "RELATION"),
            "weight": float(attrs.get("weight", 1.0)),
            "source_id": attrs.get("source_id", []),
            "description": desc,
            "keywords": attrs.get("keywords", []),
        })
    
    edges_df = pd.DataFrame(edges_data)
    
    return nodes_df, edges_df


def _trim_text(text: str, max_len: int) -> str:
    """Trim text to max length."""
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[:max_len]


def export_subgraph_to_parquet(
    graph: nx.Graph,
    doc_id: str,
    mount_path: str
) -> Path:
    """
    Export a subgraph to Parquet files at the pending path.
    
    Args:
        graph: NetworkX subgraph to export
        doc_id: Document ID (used as subgraph ID)
        mount_path: OSS mount path (optional)
        
    Returns:
        Path to the subgraph directory
    """
    output_dir = get_pending_subgraph_path(doc_id, mount_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    nodes_df, edges_df = graph_to_dataframes(graph)
    
    nodes_path = output_dir / "nodes.parquet"
    edges_path = output_dir / "edges.parquet"
    
    nodes_df.to_parquet(nodes_path, index=False)
    edges_df.to_parquet(edges_path, index=False)
    
    logging.info(f"Exported subgraph {doc_id}: {len(nodes_df)} nodes, {len(edges_df)} edges to {output_dir}")
    
    return output_dir


def load_subgraph_from_parquet(path_or_nodes: Union[str, Path], edges_path: Optional[Union[str, Path]] = None) -> nx.Graph:
    """
    Load a subgraph from Parquet files.
    
    Args:
        path_or_nodes: Path to directory containing nodes.parquet and edges.parquet
                       OR path to nodes.parquet file.
        edges_path: Path to edges.parquet file (optional, if path_or_nodes is a directory).
        
    Returns:
        NetworkX graph
    """
    if edges_path is None:
        subgraph_path = Path(path_or_nodes)
        nodes_df = pd.read_parquet(subgraph_path / "nodes.parquet")
        edges_df = pd.read_parquet(subgraph_path / "edges.parquet")
    else:
        nodes_df = pd.read_parquet(path_or_nodes)
        edges_df = pd.read_parquet(edges_path)
    
    graph = nx.Graph()
    
    # Add nodes
    for _, row in nodes_df.iterrows():
        attrs = row.to_dict()
        node_id = attrs.pop("id")
        graph.add_node(node_id, **attrs)
    
    # Add edges
    for _, row in edges_df.iterrows():
        attrs = row.to_dict()
        source = attrs.pop("source")
        target = attrs.pop("target")
        graph.add_edge(source, target, **attrs)
    
    return graph


def export_global_graph_to_parquet(
    graph: nx.Graph,
    version: str,
    mount_path: str = None
) -> Path:
    """
    Export global graph to versioned Parquet storage.
    
    Args:
        graph: NetworkX global graph
        version: Version timestamp
        mount_path: OSS mount path (optional)
        
    Returns:
        Path to the version directory
    """
    from graphrag.cugraph.storage import get_global_graph_path
    
    output_dir = get_global_graph_path(version, mount_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    nodes_df, edges_df = graph_to_dataframes(graph, is_global=True)
    
    nodes_path = output_dir / "nodes.parquet"
    edges_path = output_dir / "edges.parquet"
    
    nodes_df.to_parquet(nodes_path, index=False)
    edges_df.to_parquet(edges_path, index=False)
    
    logging.info(f"Exported global graph v{version}: {len(nodes_df)} nodes, {len(edges_df)} edges")
    
    return output_dir

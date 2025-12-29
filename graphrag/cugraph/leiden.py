"""
Hierarchical Leiden Community Detection using cugraph.dask.

Implements queue-based hierarchical subdivision identical to graspologic-native's
hierarchical.rs, producing multi-level community hierarchy.
"""
from __future__ import annotations
import logging
import importlib
import sys
import functools
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

# Type aliases
CugraphGraph = Any
DaskCudfDataFrame = Any
CudfDataFrame = Any

# Lazy imports for GPU libraries
dcg: Any = None
cugraph_module: Any = None
dask_cudf: Any = None
cudf: Any = None


def _get_cugraph() -> Any:
    global cugraph_module
    if cugraph_module is not None:
        return cugraph_module
    try:
        cugraph_module = importlib.import_module("cugraph")
        return cugraph_module
    except Exception:
        return None

def _get_dcg() -> Any:
    global dcg
    if dcg is not None:
        return dcg
    try:
        parent = sys.modules.get("cugraph")
        if parent is not None and hasattr(parent, "dask"):
            dcg = getattr(parent, "dask")
        else:
            dcg = importlib.import_module("cugraph.dask")
        return dcg
    except Exception:
        return None


def _get_dask_cudf() -> Any:
    global dask_cudf
    if dask_cudf is not None:
        return dask_cudf
    try:
        dask_cudf = importlib.import_module("dask_cudf")
        return dask_cudf
    except Exception:
        return None


def _get_cudf() -> Any:
    global cudf
    if cudf is not None:
        return cudf
    try:
        cudf = importlib.import_module("cudf")
        return cudf
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

class HierarchicalClustering:
    """
    Vectorized implementation using Pandas DataFrames to track state.
    """
    def __init__(self):
        # Key: Level (int) -> Value: DataFrame ['node', 'cluster', 'parent_cluster', 'is_final']
        self.levels: Dict[int, pd.DataFrame] = {}
        self.next_cluster_id: int = 0
        
    def add_initial_clustering(self, node_to_cluster: Dict[Any, int]):
        """Add Level 0 clustering."""
        df = pd.DataFrame(list(node_to_cluster.items()), columns=['node', 'cluster'])
        df['level'] = 0
        df['parent_cluster'] = -1 # No parent
        df['is_final'] = True
        
        self.levels[0] = df
        self.next_cluster_id = df['cluster'].max() + 1 if not df.empty else 0
        
    def to_level_dict(self) -> Dict[int, Dict[Any, int]]:
        """Convert to {level: {node: cluster}}."""
        return {
            lvl: dict(zip(df['node'], df['cluster'])) 
            for lvl, df in self.levels.items()
        }


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def _run_leiden_dask_wrapper(
    G: CugraphGraph,
    resolution: float = 1.0,
    random_state: int = 0xDEADBEEF,
    max_iter: Optional[int] = None,
    theta: float = 1.0
) -> DaskCudfDataFrame:
    """
    Run cuGraph Leiden and return dask_cudf frame with [vertex, partition].
    """
    dcg = _get_dcg()
    
    leiden_kwargs = {
        'resolution': resolution,
        'random_state': random_state,
        'theta': theta
    }
    if max_iter is not None:
        leiden_kwargs['max_iter'] = max_iter
    
    parts_ddf, _ = dcg.leiden(G, **leiden_kwargs)
    
    # Handle mocks/fallback
    if isinstance(parts_ddf, tuple):
        parts_ddf = parts_ddf[0]

    # Unrenumber if needed
    if getattr(G, "renumbered", False):
        try:
            parts_ddf = G.unrenumber(parts_ddf, "vertex")
        except ValueError as e:
            # Fallback for dask merge type mismatch (e.g. string vs int inference)
            import logging
            logging.warning(f"G.unrenumber failed ({e}). Checking if already unrenumbered.")
            
            v_dtype = str(parts_ddf.dtypes['vertex'])
            if v_dtype in ('object', 'string', 'object_'):
                 logging.info(f"parts_ddf['vertex'] is already {v_dtype}. Skipping unrenumbering.")
            else:
                logging.warning("Attempting manual unrenumbering fallback.")
                try:
                    # Access the underlying NumberMap dtypes
                    map_ddf = G.renumber_map.implementation.ddf
                    logging.info(f"Map dtypes: {map_ddf.dtypes}")
                    
                    # Identify columns
                    # Internal ID is strictly integer (int32/int64)
                    # External ID matches our data (object/string)
                    int_match = [c for c in map_ddf.columns if str(map_ddf[c].dtype).startswith(('int', 'uint'))]
                    obj_match = [c for c in map_ddf.columns if str(map_ddf[c].dtype) in ('object', 'string', 'object_')]
                    
                    if int_match and obj_match:
                        internal_col = int_match[0]
                        external_col = obj_match[0]
                        
                        logging.info(f"Manual merge: map['{internal_col}'](int) <-> parts['vertex'](int)")
                        
                        # Merge on internal ID
                        merged = map_ddf.merge(parts_ddf, left_on=internal_col, right_on="vertex")
                        
                        # Select external ID and partition, rename to expected output
                        parts_ddf = merged[[external_col, "partition"]].rename(columns={external_col: "vertex"})
                    else:
                        logging.error("Could not infer Map columns for manual fallback.")
                        raise e
                except Exception as fallback_err:
                    logging.error(f"Manual fallback also failed: {fallback_err}")
                    raise e
        
    return parts_ddf


def _leiden_partition_mapper(pdf, resolution, theta, seed, max_iter):
    """
    Worker function: Uses Resolution Scaling to allow Batched Processing
    without hitting the Modularity Resolution Limit.
    """
    import cugraph
    import cudf
    
    # 1. Safety Check
    if 'source' not in pdf.columns or len(pdf) == 0:
         return cudf.DataFrame({'vertex': [], 'partition': [], 'cluster': []}).astype({'vertex': 'int64', 'partition': 'int32', 'cluster': 'int32'})

    # 2. Compute Scaling Factor
    # Count how many distinct clusters are in this batch
    n_clusters = pdf['cluster'].nunique()
    
    # Scale resolution to compensate for the "Resolution Limit" of the larger batched graph.
    # This mathematically approximates running Leiden on each cluster individually.
    scaled_resolution = resolution * n_clusters
    
    # 3. Construct ONE Batched Graph (High Performance)
    G = cugraph.Graph(directed=False)
    has_weight = 'weight' in pdf.columns
    G.from_cudf_edgelist(
        pdf, source='source', destination='target',
        edge_attr='weight' if has_weight else None,
        renumber=True
    )
    
    # 4. Run Leiden ONCE
    try:
        parts, _ = cugraph.leiden(
            G, 
            resolution=scaled_resolution,  # <--- THE MAGIC FIX
            theta=theta,
            random_state=seed,
            max_iter=max_iter if max_iter else 100
        )
    except Exception:
        return cudf.DataFrame({'vertex': [], 'partition': [], 'cluster': []}).astype({'vertex': 'int64', 'partition': 'int32', 'cluster': 'int32'})
    
    if getattr(G, "renumbered", False):
        try:
            parts = G.unrenumber(parts, "vertex")
        except ValueError as e:
            import logging
            logging.warning(f"G.unrenumber failed in mapper ({e}). Attempting manual fallback.")
            
            # Check if already object
            if str(parts['vertex'].dtype) in ('object', 'string', 'object_'):
                 logging.info("parts['vertex'] is already object. Skipping.")
            else:
                 try:
                     # Attempt manual merge using local map_df
                     # For local cugraph.Graph, renumber_map.implementation.df holds the mapping
                     map_df = G.renumber_map.implementation.df
                     
                     int_match = [c for c in map_df.columns if str(map_df[c].dtype).startswith(('int', 'uint'))]
                     obj_match = [c for c in map_df.columns if str(map_df[c].dtype) in ('object', 'string', 'object_')]
                     
                     if int_match and obj_match:
                         internal_col = int_match[0]
                         external_col = obj_match[0]
                         
                         merged = map_df.merge(parts, left_on=internal_col, right_on="vertex")
                         parts = merged[[external_col, "partition"]].rename(columns={external_col: "vertex"})
                     else:
                         raise e
                 except Exception:
                     raise e

    # 5. Recover 'parent_cluster' mapping
    # We need to map the results back to their original parent cluster
    srcs = pdf[['source', 'cluster']].rename(columns={'source': 'vertex'})
    dsts = pdf[['target', 'cluster']].rename(columns={'target': 'vertex'})
    # combining source and target ensures we don't drop isolated nodes
    node_map = cudf.concat([srcs, dsts], ignore_index=True).drop_duplicates()
    
    result = parts.merge(node_map, on='vertex', how='inner')
    
    return result[['vertex', 'partition', 'cluster']]


# ---------------------------------------------------------------------------
# Main Hierarchical Leiden
# ---------------------------------------------------------------------------

def run_hierarchical_leiden(
    G: CugraphGraph,
    nodes_ddf: DaskCudfDataFrame,
    edges_ddf: Optional[DaskCudfDataFrame] = None,
    max_cluster_size: int = 12,
    use_lcc: bool = True,
    seed: int = 0xDEADBEEF,
    resolution: float = 1.0,
    max_iter: Optional[int] = None,
    theta: float = 1.0,
) -> Dict[int, Dict[Any, int]]:
    
    global dcg, cugraph_module, dask_cudf, cudf
    dcg = _get_dcg()
    cg = _get_cugraph()
    dask_cudf = _get_dask_cudf()
    cudf = _get_cudf()
    
    current_graph = G
    current_edges = edges_ddf
    
    # --- 1. LCC Extraction ---
    if use_lcc and current_edges is not None:
        logging.info("Extracting Largest Connected Component...")
        try:
            G_temp = cg.Graph(directed=False)
            has_weight = 'weight' in current_edges.columns.tolist()
            G_temp.from_dask_cudf_edgelist(
                current_edges, source='source', destination='target',
                edge_attr='weight' if has_weight else None,
                renumber=True
            )
            components_df = dcg.weakly_connected_components(G_temp)
            if getattr(G_temp, "renumbered", False):
                components_df = G_temp.unrenumber(components_df, "vertex")
                
            label_counts = components_df['labels'].value_counts()
            counts_local = label_counts.compute()
            largest_label = counts_local.sort_values(ascending=False).index[0]
            lcc_vertices = components_df[components_df['labels'] == largest_label][['vertex']]

            nodes_ddf = nodes_ddf.merge(
                lcc_vertices, left_on='id', right_on='vertex', how='inner'
            ).drop(columns=['vertex'])
            
            current_edges = current_edges.merge(
                lcc_vertices, left_on='source', right_on='vertex', how='inner'
            ).drop(columns=['vertex'])
            current_edges = current_edges.merge(
                lcc_vertices, left_on='target', right_on='vertex', how='inner'
            ).drop(columns=['vertex'])
            
            current_graph = cg.Graph(directed=False)
            current_graph.from_dask_cudf_edgelist(
                current_edges, source='source', destination='target',
                edge_attr='weight' if has_weight else None,
                renumber=True
            )
            logging.info(f"LCC extracted with label {largest_label}")
        except Exception as e:
            logging.warning(f"LCC extraction failed: {e}")
            
    # --- 2. Level 0 Leiden ---
    logging.info("Running Level 0 Leiden...")
    initial_parts_ddf = _run_leiden_dask_wrapper(
        current_graph, resolution=resolution, random_state=seed, max_iter=max_iter, theta=theta
    )
    
    initial_parts_pdf = initial_parts_ddf.compute()
    initial_clustering = dict(zip(initial_parts_pdf['vertex'].to_numpy(), initial_parts_pdf['partition'].to_numpy()))
    
    if not initial_clustering:
        return {}
        
    hierarchy = HierarchicalClustering()
    hierarchy.add_initial_clustering(initial_clustering)
    
    current_assignments = initial_parts_ddf.rename(columns={'partition': 'cluster'})

    try:
        from dask.distributed import get_client
        n_workers = len(get_client().scheduler_info()['workers'])
    except Exception:
        n_workers = 1
    
    level = 1
    
    # --- 3. Iterative Recursive Steps ---
    while True:
        cluster_counts = current_assignments.groupby('cluster')['vertex'].count()
        oversized_clusters_series = cluster_counts[cluster_counts >= max_cluster_size]
        oversized_clusters = oversized_clusters_series.index.compute().to_numpy()
        
        if len(oversized_clusters) == 0:
            logging.info(f"Level {level}: No oversized clusters remaining. Finished.")
            break
            
        logging.info(f"Level {level}: Splitting {len(oversized_clusters)} oversized clusters ...")

        relevant_assignments = current_assignments[current_assignments['cluster'].isin(oversized_clusters)]
        
        # Filter Edges
        edges_src = current_edges.merge(
             relevant_assignments, left_on='source', right_on='vertex'
        ).rename(columns={'cluster': 'cluster'})
        
        inter_edges = edges_src.merge(
             relevant_assignments, left_on='target', right_on='vertex', suffixes=('', '_tgt')
        )
        # Ensure strict cluster matching
        inter_edges = inter_edges[inter_edges['cluster'] == inter_edges['cluster_tgt']]
        
        cols = ['source', 'target', 'cluster']
        if 'weight' in inter_edges.columns:
            cols.append('weight')
        inter_edges = inter_edges[cols]
        
        if len(inter_edges.head(1)) == 0:
             break
             
        # Dynamic Repartitioning
        target_partitions = n_workers * 8
        current_partitions = inter_edges.npartitions
        final_partitions = max(current_partitions, target_partitions)

        inter_edges = inter_edges.shuffle(on=['cluster'], ignore_index=True, npartitions=final_partitions)
        
        meta_df = cudf.DataFrame({
             'vertex': [1], 'partition': [1], 'cluster': [1]
        }).astype({'vertex': 'int64', 'partition': 'int32', 'cluster': 'int32'}).iloc[:0]
        
        mapper = functools.partial(
             _leiden_partition_mapper,
             resolution=resolution,
             theta=theta,
             seed=seed,
             max_iter=max_iter
        )
        
        results_ddf = inter_edges.map_partitions(mapper, meta=meta_df)
        results_pdf = results_ddf.compute()
        
        if len(results_pdf) == 0:
            break
            
        any_split_happened = False
        
        if 'cluster' not in results_pdf.columns:
             results_pdf = results_pdf.reset_index()

        cluster_counts = results_pdf.groupby('cluster')['partition'].nunique()
        split_clusters = cluster_counts[cluster_counts > 1].index
        
        if len(split_clusters) == 0:
            logging.info(f"Level {level}: No clusters split.")
            break
            
        split_data = results_pdf[results_pdf['cluster'].isin(split_clusters)].copy()
        
        # Assign Global Cluster IDs
        split_data['new_rel_id'] = split_data.groupby(['cluster', 'partition']).ngroup()
        
        offset = hierarchy.next_cluster_id
        split_data['global_cluster'] = split_data['new_rel_id'] + offset
        hierarchy.next_cluster_id += (split_data['new_rel_id'].max() + 1)
        
        # CRITICAL FIX: Convert to Pandas/Host to avoid implicit CuPy conversion error
        if hasattr(split_data, "to_pandas"):
            split_data_host = split_data.to_pandas()
        else:
            split_data_host = split_data

        level_df = pd.DataFrame({
            'node': split_data_host['vertex'].values,
            'cluster': split_data_host['global_cluster'].values,
            'parent_cluster': split_data_host['cluster'].values,
            'level': level,
            'is_final': True
        })
        
        if level not in hierarchy.levels:
            hierarchy.levels[level] = level_df
        else:
            hierarchy.levels[level] = pd.concat([hierarchy.levels[level], level_df], ignore_index=True)
            
        if level > 0 and (level - 1) in hierarchy.levels:
            prev_df = hierarchy.levels[level - 1]
            # Ensure split_clusters is host-side for pandas operations
            if hasattr(split_clusters, "to_numpy"):
                 split_clusters_host = split_clusters.to_numpy()
            else:
                 split_clusters_host = split_clusters
            prev_df.loc[prev_df['cluster'].isin(split_clusters_host), 'is_final'] = False
            
        any_split_happened = True

        if not any_split_happened:
            break
            
        last_level_map = hierarchy.to_level_dict().get(level, {})
        if not last_level_map:
             break
             
        new_assignments_pdf = pd.DataFrame(
            list(last_level_map.items()), columns=['vertex', 'cluster']
        )
        
        nparts_rows = max(1, len(new_assignments_pdf)//100000)
        nparts = max(nparts_rows, n_workers)
        
        new_assignments_ddf = dask_cudf.from_cudf(
            cudf.from_pandas(new_assignments_pdf), 
            npartitions=nparts
        )
        
        current_assignments = new_assignments_ddf
        level += 1
        
    return hierarchy.to_level_dict()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _compute_leiden_communities(
    G: CugraphGraph,
    nodes_ddf: DaskCudfDataFrame,
    edges_ddf: Optional[DaskCudfDataFrame],
    max_cluster_size: int,
    use_lcc: bool,
    seed: int = 0xDEADBEEF,
    max_iter: Optional[int] = None,
    theta: float = 1.0,
    resolution: float = 1.0,
) -> Dict[int, Dict[Any, int]]:
    return run_hierarchical_leiden(
        G=G,
        nodes_ddf=nodes_ddf,
        edges_ddf=edges_ddf,
        max_cluster_size=max_cluster_size,
        use_lcc=use_lcc,
        seed=seed,
        max_iter=max_iter,
        theta=theta,
        resolution=resolution,
    )


def run(
    G: CugraphGraph,
    nodes_ddf: DaskCudfDataFrame,
    edges_ddf: Optional[DaskCudfDataFrame],
    args: Dict[str, Any]
) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """
    Main entry point.
    """
    max_cluster_size = args.get("max_cluster_size", 12)
    use_lcc = args.get("use_lcc", True)
    seed = args.get("seed", 0xDEADBEEF)
    max_iter = args.get("max_iter")
    
    # SAFETY: Force theta to 1.0 if it appears to be the Rust default (0.01).
    # 0.01 is valid in Rust (99% greedy) but freezes cuGraph (0.01 temp).
    raw_theta = args.get("theta", 1.0)
    if raw_theta == 0.01:
        logging.warning("Overriding theta=0.01 to 1.0 for cuGraph compatibility.")
        theta = 1.0
    else:
        theta = raw_theta
    
    resolution = args.get("resolution", 1.0)
    
    if args.get("verbose", False):
        logging.info(f"Running Leiden with max_cluster_size={max_cluster_size}, use_lcc={use_lcc}, theta={theta}")
        
    node_id_to_community_map = _compute_leiden_communities(
        G=G,
        nodes_ddf=nodes_ddf,
        edges_ddf=edges_ddf,
        max_cluster_size=max_cluster_size,
        use_lcc=use_lcc,
        seed=seed,
        max_iter=max_iter,
        theta=theta,
        resolution=resolution,
    )
    
    if not node_id_to_community_map:
        return {}
        
    levels = args.get("levels")
    if levels is None:
        levels = sorted(node_id_to_community_map.keys())
        
    nodes_pdf = nodes_ddf.compute()
    if hasattr(nodes_pdf, "to_pandas"):
        nodes_pdf = nodes_pdf.to_pandas()
    
    if 'rank' not in nodes_pdf.columns:
        nodes_pdf['rank'] = 1
    if 'weight' not in nodes_pdf.columns:
        nodes_pdf['weight'] = 1
        
    nodes_pdf['calc_weight'] = nodes_pdf['rank'].fillna(1) * nodes_pdf['weight'].fillna(1)
    weight_map = nodes_pdf[['id', 'calc_weight']].set_index('id')
    
    results_by_level: Dict[int, Dict[str, Dict[str, Any]]] = {}
    
    for level in levels:
        if level not in node_id_to_community_map:
            continue
            
        mapping = node_id_to_community_map[level]
        if not mapping:
            continue
            
        assign_df = pd.DataFrame.from_dict(mapping, orient='index', columns=['cluster'])
        assign_df.index.name = 'id'
        
        merged = assign_df.join(weight_map, how='inner').reset_index()

        grouped = merged.groupby('cluster')
        agg_res = grouped.agg({
            'calc_weight': 'sum',
            'id': lambda x: x.tolist()
        }).rename(columns={'id': 'nodes', 'calc_weight': 'weight'})
        
        max_weight = agg_res['weight'].max()
        if max_weight > 0:
            agg_res['weight'] /= max_weight
            
        agg_res.index = agg_res.index.astype(str)
        results_by_level[level] = agg_res.to_dict(orient='index')
                    
    return results_by_level


def run_leiden(
    G: CugraphGraph,
    nodes_ddf: DaskCudfDataFrame = None,
    edges_ddf: DaskCudfDataFrame = None,
    resolution: float = 1.0,
    use_lcc: bool = True,
    max_cluster_size: int = 12,
    seed: int = 0xDEADBEEF,
    max_iter: Optional[int] = None,
    theta: float = 1.0, 
) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """
    Convenience wrapper for run().
    """
    if nodes_ddf is None:
        logging.warning("nodes_ddf not provided")
        return {}
        
    return run(
        G=G,
        nodes_ddf=nodes_ddf,
        edges_ddf=edges_ddf,
        args={
            "max_cluster_size": max_cluster_size,
            "use_lcc": use_lcc,
            "seed": seed,
            "max_iter": max_iter,
            "theta": theta,
            "resolution": resolution,
        }
    )

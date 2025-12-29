import logging
import os
import cudf
import cugraph

def save_graph(nodes_df: cudf.DataFrame, edges_df: cudf.DataFrame, path: str):
    """
    Save graph dataframes to Parquet.
    """
    try:
        os.makedirs(path, exist_ok=True)
        
        nodes_path = os.path.join(path, "nodes.parquet")
        edges_path = os.path.join(path, "edges.parquet")
        
        logging.info(f"Saving graph to {path}...")
        
        nodes_df.to_parquet(nodes_path, compression="snappy")
        edges_df.to_parquet(edges_path, compression="snappy")
        
        logging.info("Graph saved successfully.")
        
    except Exception as e:
        logging.error(f"Failed to save graph to Parquet: {e}")
        raise

"""
Distributed PageRank using cugraph.dask.
"""
import logging
import cugraph
import cugraph.dask as dcg
import dask_cudf

def run_pagerank(G: cugraph.Graph, alpha: float = 0.85, max_iter: int = 100) -> dask_cudf.DataFrame:
    """
    Run distributed PageRank on a dask cugraph Graph.
    
    Args:
        G: Distributed cugraph Graph
        alpha: Damping factor
        max_iter: Maximum iterations
        
    Returns:
        dask_cudf.DataFrame with columns ['vertex', 'pagerank']
    """
    logging.info(f"Running distributed PageRank (alpha={alpha}, max_iter={max_iter})...")
    
    pr_ddf = dcg.pagerank(G, alpha=alpha, max_iter=max_iter, tol=1e-6)
    
    logging.info("PageRank complete.")
    return pr_ddf

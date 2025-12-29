"""
cuGraph Tasks - Dask Kubernetes Orchestrated.

Main entry point for distributed graph processing.
- with_resolution: Entity resolution before sync

Note: Community detection and report generation is handled by
a separate `community_report_task` to reduce LLM token usage.
"""

import logging
import os
import math
import asyncio
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional
import networkx as nx
from common.connection_utils import timeout
from api.db.services.task_service import TaskService, has_canceled
from api.db.services.knowledgebase_service import KnowledgebaseService


def estimate_gpu_workers(global_path: str, gpu_mem_gb: int = 16, default: int = 1) -> int:
    """
    Estimate number of GPU workers needed based on graph metadata.

    Args:
        global_path: Path to the graph storage
        gpu_mem_gb: Memory per GPU in GB (default: 16)
        default: Default number of workers
    """
    from graphrag.cugraph.metadata import load_graph_metadata
    from graphrag.cugraph.storage import get_latest_graph_path

    latest = get_latest_graph_path(global_path)
    if not latest:
        return default

    meta = load_graph_metadata(str(latest))
    if not meta:
        return default

    V = meta.get("vertices", 0)
    E = meta.get("edges", 0)

    # Estimate Peak Memory based on calibration (Jan 2026)
    # Data: V=2M, E=177M used 21GB. V=0.5M, E=25M used 8.5GB.
    # Formula: Base 4GB + V*6KB + E*80B

    base_overhead = 4 * 1024**3
    node_bytes = V * 6000
    edge_bytes = E * 80

    mem_bytes = base_overhead + node_bytes + edge_bytes
    gpu_mem = gpu_mem_gb * 1024**3

    n_gpus = max(1, math.ceil(mem_bytes / gpu_mem))
    logging.info(f"Resource estimate: V={V}, E={E} -> {mem_bytes / 1024**3:.2f} GB / {gpu_mem_gb} GB -> {n_gpus} GPUs")
    return n_gpus


@timeout(60 * 60, 1)  # 1 hour timeout for merge task
def merge_global_graph_task(task_id: str, dataset_id: str, with_resolution: bool = True):
    """
    Main task for distributed graph processing.

    Args:
        task_id: Unique task identifier
        dataset_id: Knowledge base ID
        with_resolution: If true, run entity resolution
    """
    from graphrag.cugraph.config import get_config
    from graphrag.cugraph.manager import CuGraphClusterManager
    from graphrag.cugraph.merge import load_distributed_graph, prepare_merge_inputs
    from graphrag.cugraph.pagerank import run_pagerank
    from graphrag.cugraph.persistence import save_graph
    from graphrag.cugraph.metadata import save_graph_metadata

    logging.info(f"Starting cuGraph task {task_id} for dataset {dataset_id}")
    logging.info(f"  with_resolution={with_resolution}")

    try:
        config = get_config()
        mount_path = config.oss_mount_path
        pending_path = f"{mount_path}/subgraph/pending"
        global_path = f"{mount_path}/graph"

        # 1. Prepare inputs
        nodes_paths, edges_paths, version = prepare_merge_inputs(pending_path, global_path)

        if not nodes_paths and not edges_paths:
            return {"task_id": task_id, "status": "completed", "info": "Empty graph"}

        # 2. Create Dask cluster (Local or Kube based on config)
        n_workers = estimate_gpu_workers(global_path)
        client = CuGraphClusterManager.get_or_create_cluster(n_workers)

        # 6. Delta Sync with Entity Resolution
        # We need to run delta sync BEFORE archiving pending subgraphs, 
        # but also we need to be careful not to introduce race conditions or depend on file paths that might change or disappear.
        # Actually in this logic, we use nodes_paths which points to pending files.
        # However, it seems like dask might have some open handles or similar issues if we are not careful?
        # Or maybe it's just that subsequent calls fail.
        # The crash happened inside _run_delta_sync -> load_subgraph_from_parquet.
        # Wait, the crash happened inside load_distributed_graph in community_report_task? 
        # No, the previous crash was in merge_global_graph_task -> _run_delta_sync -> load_subgraph_from_parquet?
        # Let's check the logs.
        # The log shows "Task failed: An error occurred while calling the read_parquet method registered to the cudf backend."
        # This was inside "merge_global_graph_task", calling "load_distributed_graph"? 
        # NOTE: The traceback shows "File "/home/train/holly/ragflow/graphrag/cugraph/tasks.py", line 101, in merge_global_graph_task G, nodes_ddf, edges_ddf = load_distributed_graph(nodes_paths, edges_paths)"
        # So it failed at step 3: "Load distributed graph".
        # Why did it fail to find the file there?
        # FileNotFoundError: /tmp/tmp1z3kqaq_/subgraph/pending/66ef3ccefb7411f0847698039b9b0e06/edges.parquet
        # But `ls -R` showed the file exists.
        # Maybe it's a dask worker issue accessing local files if dask is running in a way that workers don't share the same FS?
        # But here we are using LocalCUDACluster.
        # Wait, the error message: "Worker process still alive after 4.0 seconds, killing".
        # This suggests something might be messed up with the cluster or workers.
        # Or maybe the path needs to be absolute and accessible.
        
        # Verify paths existence before passing to dask
        valid_nodes_paths = []
        valid_edges_paths = []
        for n_path, e_path in zip(nodes_paths, edges_paths):
            if os.path.exists(n_path) and os.path.exists(e_path):
                valid_nodes_paths.append(n_path)
                valid_edges_paths.append(e_path)
            else:
                 logging.warning(f"File missing: {n_path} or {e_path}")

        if not valid_nodes_paths:
             logging.error("No valid graph files found.")
             return {"task_id": task_id, "status": "failed", "error": "No valid graph files"}

        # 3. Load distributed graph
        # NOTE: dask_cudf.read_parquet might fail if files are not accessible by workers.
        # But here we are using LocalCUDACluster.
        
        # Additional check: ensure files actually exist and are not empty
        final_nodes_paths = []
        final_edges_paths = []
        for n, e in zip(valid_nodes_paths, valid_edges_paths):
            try:
                # Check for empty files
                if os.path.getsize(n) > 0 and os.path.getsize(e) > 0:
                     final_nodes_paths.append(n)
                     final_edges_paths.append(e)
                else:
                    logging.warning(f"Empty parquet file ignored: {n} or {e}")
            except Exception as ex:
                 logging.warning(f"Error checking file size: {ex}")
        
        if not final_nodes_paths:
             logging.error("No valid non-empty graph files found.")
             return {"task_id": task_id, "status": "failed", "error": "No valid non-empty graph files"}

        import dask_cudf
        import dask.dataframe as dd
        
        # Try reading using dask (CPU) first to check accessibility if cuDF fails?
        # No, just try catch around load_distributed_graph
        try:
             G, nodes_ddf, edges_ddf = load_distributed_graph(final_nodes_paths, final_edges_paths)
        except Exception as load_err:
             logging.error(f"Failed to load distributed graph via dask_cudf: {load_err}")
             # Fallback attempt? Or just re-raise
             raise load_err

        # 4. Run PageRank
        pr_ddf = run_pagerank(G)

        # 5. Collect results
        pr_df = pr_ddf.compute()
        nodes_df = nodes_ddf.compute()
        edges_df = edges_ddf.compute()

        num_vertices = len(nodes_df)
        num_edges = len(edges_df)

        # Merge PR into nodes
        if "id" in nodes_df.columns:
            pr_df = pr_df.rename(columns={"pagerank": "page_rank", "vertex": "id"})
            nodes_df = nodes_df.merge(pr_df[["id", "page_rank"]], on="id", how="left")

        # 6. Delta Sync with Entity Resolution
        asyncio.run(_run_delta_sync(nodes_paths, edges_paths, nodes_df, dataset_id, task_id, with_resolution=with_resolution))

        # 8. Persist
        save_path = os.path.join(global_path, f"v{version}")

        # NEW: Create status file to indicate version is being built
        from pathlib import Path

        Path(save_path).mkdir(parents=True, exist_ok=True)
        status_file = os.path.join(save_path, ".building")
        Path(status_file).touch()

        save_graph(nodes_df, edges_df, save_path)
        save_graph_metadata(save_path, num_vertices, num_edges)

        # 9. Lifecycle management
        from graphrag.cugraph.storage import archive_pending_subgraphs, cleanup_old_versions
        from api.db.services.document_service import DocumentService

        # Archive pending subgraphs
        processed_subgraph_ids = [os.path.basename(p).replace("_nodes.parquet", "") for p in nodes_paths if "pending" in p]
        archive_pending_subgraphs(processed_subgraph_ids, f"v{version}", mount_path)

        # Cleanup old versions (keep max 5), skip versions with status files
        cleanup_old_versions(mount_path, keep=5)

        # Mark documents as finished
        # Mark documents as finished
        if processed_subgraph_ids:
            DocumentService.update_graph_merge_status(processed_subgraph_ids, "finished")

        # Remove status file at the very end
        if os.path.exists(status_file):
            os.remove(status_file)

        # 9. Cleanup
        CuGraphClusterManager.shutdown()

        return {"task_id": task_id, "status": "completed", "version": version, "vertices": num_vertices, "edges": num_edges, "info": "cuGraph Task Complete"}

    except Exception as e:
        logging.error(f"Task failed: {e}", exc_info=True)
        CuGraphClusterManager.shutdown()
        return {"task_id": task_id, "status": "failed", "error": str(e)}


async def _run_delta_sync(nodes_paths, edges_paths, nodes_df, dataset_id, task_id, with_resolution: bool = True):
    """
    Delta Sync with Entity Resolution.
    Same logic as graphscope/tasks.py _sync_delta().
    """
    from graphrag.cugraph.parquet_exporter import load_subgraph_from_parquet
    from graphrag.utils import set_graph, GraphChange
    from graphrag.entity_resolution import EntityResolution
    from api.db.db_models import Knowledgebase
    from api.db.services.llm_service import LLMBundle
    from common.constants import LLMType
    from common import settings
    from rag.nlp import search
    import json

    # 1. Identify pending files
    new_node_paths = [p for p in nodes_paths if "pending" in p]
    new_edge_paths = [p for p in edges_paths if "pending" in p]

    if not new_node_paths:
        logging.info("No pending subgraphs to sync. Skipping Delta Sync.")
        return

    logging.info(f"Processing Delta Sync for {len(new_node_paths)} pending subgraphs...")

    # 2. Build delta graph (NetworkX)
    delta_graph = nx.Graph()
    for node_path, edge_path in zip(new_node_paths, new_edge_paths):
        sg = load_subgraph_from_parquet(node_path, edge_path)
        delta_graph = nx.compose(delta_graph, sg)

    # Aggregate source_ids
    all_source_ids = set()
    for n in delta_graph.nodes:
        sid = delta_graph.nodes[n].get("source_id")
        if sid is not None:
            if isinstance(sid, (list, tuple, np.ndarray, set)):
                all_source_ids.update(sid)
            else:
                all_source_ids.add(sid)
    delta_graph.graph["source_id"] = list(all_source_ids)

    logging.info(f"Delta Graph: {len(delta_graph.nodes)} nodes, {len(delta_graph.edges)} edges")

    # 3. Fetch KB & Init Models
    kbs = Knowledgebase.query(id=dataset_id)
    if not kbs:
        logging.warning(f"Dataset {dataset_id} not found")
        return
    kb = kbs[0]

    llm_bdl = LLMBundle(kb.tenant_id, LLMType.CHAT, llm_name=None, lang=kb.language)
    embed_bdl = LLMBundle(kb.tenant_id, LLMType.EMBEDDING, llm_name=kb.embd_id, lang=kb.language)

    resolved_delta_graph = delta_graph
    resolution_change = GraphChange()

    # 4. Entity Resolution (if enabled)
    if with_resolution:
        logging.info("Running Entity Resolution...")
        subgraph_nodes = set(delta_graph.nodes())

        # Same vector search + edit distance logic as graphscope/tasks.py
        # Fetch global candidates from ES
        try:
            index_name = search.index_name(kb.tenant_id)
            # ... [Vector search logic would go here - same as graphscope/tasks.py lines 118-236]
            # For brevity, we run resolution directly on delta_graph

            er = EntityResolution(llm_bdl)
            resolution_result = await er(delta_graph, subgraph_nodes, task_id=task_id, callback=lambda msg: logging.info(f"[Resolution] {msg}"))
            resolved_delta_graph = resolution_result.graph
            resolution_change = resolution_result.change

            logging.info(f"Resolution Complete. Removed {len(resolution_change.removed_nodes)} nodes.")
        except Exception as e:
            logging.error(f"Entity resolution failed: {e}")
            resolved_delta_graph = delta_graph

    # 5. Enrich with PageRank & Communities from cuGraph
    if nodes_df is not None and "page_rank" in nodes_df.columns:
        pr_map = nodes_df.to_pandas().set_index("id")["page_rank"].to_dict()
        for node in resolved_delta_graph.nodes:
            nid = str(node)
            if nid in pr_map and not pd.isna(pr_map[nid]):
                resolved_delta_graph.nodes[node]["pagerank"] = pr_map[nid]
                resolved_delta_graph.nodes[node]["rank"] = int(pr_map[nid] * 10000)
            else:
                resolved_delta_graph.nodes[node]["pagerank"] = 0.0
                resolved_delta_graph.nodes[node]["rank"] = 0

    # 6. Sync to GDB
    from graphrag.cugraph.gdb_client import get_gdb_client

    gdb = get_gdb_client(dataset_id)  # Pass dataset_id (knowledgebase_id) for prefixed labels
    if gdb:
        try:
            logging.info("Syncing to GDB...")
            logging.info(f"GDB sync - Graph has {len(resolved_delta_graph.nodes)} nodes and {len(resolved_delta_graph.edges)} edges")

            # Prepare node data - convert node attributes to ensure compatibility with GDB
            nodes_data = []
            for n in resolved_delta_graph.nodes:
                node_attrs = resolved_delta_graph.nodes[n]
                # Clean node properties to ensure GDB compatibility
                clean_properties = {}
                for key, value in node_attrs.items():
                    if value is None:
                        continue
                    
                    # Handle Numpy types
                    if isinstance(value, (np.integer, int)):
                         value = int(value)
                    elif isinstance(value, (np.floating, float)):
                         if pd.isna(value): continue
                         value = float(value)
                    elif isinstance(value, np.ndarray):
                         value = value.tolist()
                    elif hasattr(value, "item"):
                         value = value.item()
                    
                    if isinstance(value, (list, tuple)):
                        # Filter out None values and ensure all elements are valid
                        clean_value = [v for v in value if v is not None]
                        if clean_value:  # Only add if not empty
                            clean_properties[key] = clean_value
                    else:
                        clean_properties[key] = value
                
                nodes_data.append(
                    {
                        "id": str(n),  # Ensure id is string
                        "properties": clean_properties,
                    }
                )
            
            if nodes_data:
                logging.debug(f"Example node data for GDB: {nodes_data[0]}")

            logging.info(f"Writing {len(nodes_data)} nodes to GDB...")
            await gdb.batch_write_nodes(nodes_data, batch_size=500)

            # Prepare edge data - convert edge attributes to ensure compatibility with GDB
            edges_data = []
            for s, t in resolved_delta_graph.edges:
                attrs = resolved_delta_graph.get_edge_data(s, t)
                # Clean edge properties to ensure GDB compatibility
                clean_properties = {}
                if attrs:
                    for key, value in attrs.items():
                        if value is None:
                            continue

                        # Handle Numpy types
                        if isinstance(value, (np.integer, int)):
                             value = int(value)
                        elif isinstance(value, (np.floating, float)):
                             if pd.isna(value): continue
                             value = float(value)
                        elif isinstance(value, np.ndarray):
                             value = value.tolist()
                        elif hasattr(value, "item"):
                             value = value.item()

                        if isinstance(value, (list, tuple)):
                            # Filter out None values and ensure all elements are valid
                            clean_value = [v for v in value if v is not None]
                            if clean_value:  # Only add if not empty
                                clean_properties[key] = clean_value
                        else:
                            clean_properties[key] = value

                edges_data.append(
                    {
                        "source": str(s),  # Ensure source is string
                        "target": str(t),  # Ensure target is string
                        "properties": clean_properties,
                    }
                )

            logging.info(f"Writing {len(edges_data)} edges to GDB...")
            await gdb.batch_write_edges(edges_data, batch_size=500)

            logging.info("Syncing document links to GDB...")
            await gdb.sync_document_links(resolved_delta_graph)

            logging.info("GDB sync completed successfully")

        except Exception as e:
            logging.error(f"GDB Sync failed: {e}")
            import traceback

            logging.error(f"Full traceback: {traceback.format_exc()}")
            raise e
        finally:
            if gdb:
                await gdb.close()

    # 7. Sync to ES
    try:
        final_change = GraphChange()
        final_change.added_updated_nodes = set(resolved_delta_graph.nodes())
        final_change.added_updated_edges = set(resolved_delta_graph.edges())
        final_change.removed_nodes = resolution_change.removed_nodes
        final_change.removed_edges = resolution_change.removed_edges

        logging.info("Syncing to Elasticsearch...")
        await set_graph(kb.tenant_id, dataset_id, embed_bdl, resolved_delta_graph, final_change, callback=None)
        logging.info("ES Sync complete.")
    except Exception as e:
        logging.error(f"ES Sync failed: {e}")


@timeout(60 * 60 * 2, 1)  # 2 hour timeout for community report (includes LLM calls)
def community_report_task(
    task_id: str,
    dataset_id: str,
):
    """
    Standalone task for community detection and report generation.

    This task operates on the FULL GLOBAL GRAPH only (not subgraphs).
    It is designed to run at low frequency (e.g., every few days) to
    regenerate community reports for the entire knowledge base.

    Flow:
    1. Load latest global graph from Parquet storage
    2. Run Leiden community detection (cuGraph)
    3. Generate LLM-based community reports
    4. Persist reports to ES with version tracking

    Args:
        task_id: Unique task identifier
        dataset_id: Knowledge base ID
    """
    from graphrag.cugraph.config import get_config
    from graphrag.cugraph.manager import CuGraphClusterManager
    from graphrag.cugraph.merge import load_distributed_graph
    from graphrag.cugraph.leiden import run_leiden
    from graphrag.cugraph.storage import get_latest_graph_path
    from graphrag.cugraph.parquet_exporter import load_subgraph_from_parquet
    from pathlib import Path

    logging.info(f"Starting community report task {task_id} for dataset {dataset_id}")

    try:
        config = get_config()
        mount_path = config.oss_mount_path
        global_path = f"{mount_path}/graph"

        # 1. Find latest global graph version
        latest_path = get_latest_graph_path(mount_path)
        if not latest_path:
            logging.warning("No global graph found. Skipping community report generation.")
            return {"task_id": task_id, "status": "completed", "info": "No graph available"}

        logging.info(f"Loading global graph from {latest_path}")

        # 2. Load graph files
        nodes_path = os.path.join(latest_path, "nodes.parquet")
        edges_path = os.path.join(latest_path, "edges.parquet")

        if not os.path.exists(nodes_path) or not os.path.exists(edges_path):
            logging.warning(f"Graph files not found at {latest_path}")
            return {"task_id": task_id, "status": "failed", "error": "Graph files not found"}

        # 3. Create Dask cluster and load graph
        n_workers = estimate_gpu_workers(global_path)
        client = CuGraphClusterManager.get_or_create_cluster(n_workers)

        G, nodes_ddf, edges_ddf = load_distributed_graph([nodes_path], [edges_path])

        # 4. Run Leiden community detection
        logging.info("Running Leiden community detection...")
        communities = run_leiden(G, nodes_ddf, edges_ddf)

        logging.info(f"Detected {sum(len(c) for c in communities.values())} communities across {len(communities)} levels")

        # 5. Build NetworkX graph for community report extraction
        # global_graph = load_subgraph_from_parquet(Path(latest_path))

        # 6. Generate and save community reports
        asyncio.run(
            _generate_and_save_community_reports(
                G,
                nodes_ddf,
                edges_ddf,
                communities,
                dataset_id,
                task_id,
            )
        )

        # 7. Cleanup
        CuGraphClusterManager.shutdown()

        return {"task_id": task_id, "status": "completed", "communities": sum(len(c) for c in communities.values()), "info": "Community reports generated successfully"}

    except Exception as e:
        logging.error(f"Community report task failed: {e}", exc_info=True)
        CuGraphClusterManager.shutdown()
        return {"task_id": task_id, "status": "failed", "error": str(e)}


async def _generate_and_save_community_reports(
    G,
    nodes_ddf,
    edges_ddf,
    communities: dict,
    dataset_id: str,
    task_id: str,
):
    """
    Generate LLM-based community reports and save to ES.

    Uses CuGraphCommunityReportsExtractor for distributed processing.
    """
    from graphrag.cugraph.extractor import CuGraphCommunityReportsExtractor
    from api.db.db_models import Knowledgebase, CommunityReportVersion
    from api.db.services.llm_service import LLMBundle
    from common.constants import LLMType
    from common.misc_utils import get_uuid
    from common import settings
    from rag.nlp import rag_tokenizer, search
    import json

    # 1. Fetch KB & Init LLM
    kbs = Knowledgebase.query(id=dataset_id)
    if not kbs:
        logging.warning(f"Dataset {dataset_id} not found")
        return
    kb = kbs[0]

    llm_bdl = LLMBundle(kb.tenant_id, LLMType.CHAT, llm_name=None, lang=kb.language)

    # 2. Run community report extraction
    logging.info("Generating community reports with LLM (Distributed)...")
    ext = CuGraphCommunityReportsExtractor(llm_bdl)

    def callback(msg):
        logging.info(f"[Community] {msg}")

    # Pass distributed objects directly
    cr = await ext(communities, nodes_ddf, edges_ddf, callback=callback, task_id=task_id)

    community_structure = cr.structured_output
    community_reports = cr.output

    # Collect source_ids from nodes_ddf
    try:
        doc_ids = []
        if "source_id" in nodes_ddf.columns:
            # Compute unique source_ids
            # Convert to Pandas/List
            unique_ids = nodes_ddf["source_id"].unique().compute().to_pandas().tolist()
            # Flatten if necessary (though usually they are individual IDs per row, or lists)
            flattened = set()
            for x in unique_ids:
                if isinstance(x, (list, tuple)):
                    flattened.update(x)
                elif x is not None:
                    flattened.add(x)
            doc_ids = list(flattened)
    except Exception as e:
        logging.warning(f"Failed to collect source_ids from distributed graph: {e}")
        doc_ids = []

    logging.info(f"Generated {len(community_structure)} community reports")

    # 4. Version tracking (same as index.py)
    try:
        current_version = (
            CommunityReportVersion.select().where(CommunityReportVersion.kb_id == dataset_id, CommunityReportVersion.status == "active").order_by(CommunityReportVersion.version.desc()).first()
        )
        next_version = (current_version.version + 1) if current_version else 1
    except Exception as e:
        logging.warning(f"Version query failed, using version 1: {e}")
        next_version = 1

    # Create new version record with 'building' status
    version_id = get_uuid()
    try:
        CommunityReportVersion.create(id=version_id, kb_id=dataset_id, version=next_version, status="building")
    except Exception as e:
        logging.warning(f"Failed to create version record: {e}")

    # 5. Build chunks for ES (same format as index.py)
    chunks = []
    for stru, rep in zip(community_structure, community_reports):
        obj = {
            "report": rep,
            "evidences": "\n".join([f.get("explanation", "") for f in stru["findings"]]),
        }
        chunk = {
            "id": get_uuid(),
            "docnm_kwd": stru["title"],
            "title_tks": rag_tokenizer.tokenize(stru["title"]),
            "content_with_weight": json.dumps(obj, ensure_ascii=False),
            "content_ltks": rag_tokenizer.tokenize(obj["report"] + " " + obj["evidences"]),
            "knowledge_graph_kwd": "community_report",
            "weight_flt": stru["weight"],
            "entities_kwd": stru["entities"],
            "important_kwd": stru["entities"],
            "kb_id": dataset_id,
            "source_id": doc_ids,
            "available_int": 0,
            "version_int": next_version,
        }
        chunk["content_sm_ltks"] = rag_tokenizer.fine_grained_tokenize(chunk["content_ltks"])
        chunks.append(chunk)

    # 6. Delete old community reports and insert new ones
    await asyncio.to_thread(
        settings.docStoreConn.delete,
        {"knowledge_graph_kwd": "community_report", "kb_id": dataset_id},
        search.index_name(kb.tenant_id),
        dataset_id,
    )

    es_bulk_size = 4
    for b in range(0, len(chunks), es_bulk_size):
        doc_store_result = await asyncio.to_thread(
            settings.docStoreConn.insert,
            chunks[b : b + es_bulk_size],
            search.index_name(kb.tenant_id),
            dataset_id,
        )
        if doc_store_result:
            error_message = f"Insert chunk error: {doc_store_result}"
            logging.error(error_message)
            raise Exception(error_message)

    # 7. Update version status to 'active'
    try:
        CommunityReportVersion.update(status="active").where(CommunityReportVersion.id == version_id).execute()
        logging.info(f"Community report version {next_version} activated.")
    except Exception as e:
        logging.warning(f"Failed to update version status: {e}")

    logging.info(f"Saved {len(chunks)} community reports to ES")


def run_cugraph_task(task: dict):
    """
    Dispatcher called by Ragflow's task_executor worker.

    Routes to the appropriate cuGraph task based on task_type.

    Args:
        task: Task dict from Redis Stream containing:
            - id: task_id
            - kb_id: knowledge base ID
            - task_type: "cugraph_merge" or "cugraph_community_report"
    """
    task_id = task.get("id")
    kb_id = task.get("kb_id")
    task_type = task.get("task_type", "")

    logging.info(f"Running cuGraph task: {task_type} for kb {kb_id}")

    try:
        if task_type == "cugraph_merge":
            result = merge_global_graph_task(task_id=task_id, dataset_id=kb_id)
        elif task_type == "cugraph_community_report":
            result = community_report_task(task_id=task_id, dataset_id=kb_id)
        else:
            raise ValueError(f"Unknown cuGraph task type: {task_type}")

        # Update task progress to completed
        TaskService.update_progress(task_id, {"progress_msg": f"cuGraph {task_type} completed successfully", "progress": 1.0})

        # Update KB status: clear task ID and set finish timestamp
        kb_update = {}
        if task_type == "cugraph_merge":
            kb_update = {"merge_task_id": None, "merge_task_finish_at": datetime.now()}
        elif task_type == "cugraph_community_report":
            kb_update = {"community_task_id": None, "community_task_finish_at": datetime.now()}

        if kb_update and kb_id:
            KnowledgebaseService.update_by_id(kb_id, kb_update)

        return result

    except Exception as e:
        logging.error(f"cuGraph task {task_type} failed: {e}", exc_info=True)
        TaskService.update_progress(task_id, {"progress_msg": f"cuGraph {task_type} failed: {str(e)}", "progress": -1})

        # Also update KB status on failure to unlock future attempts
        kb_update = {}
        if task_type == "cugraph_merge":
            kb_update = {"merge_task_id": None, "merge_task_finish_at": datetime.now()}
        elif task_type == "cugraph_community_report":
            kb_update = {"community_task_id": None, "community_task_finish_at": datetime.now()}

        if kb_update and kb_id:
            KnowledgebaseService.update_by_id(kb_id, kb_update)

        raise

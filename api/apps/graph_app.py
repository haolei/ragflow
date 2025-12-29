# Graph API Module
"""
HTTP API for cuGraph distributed graph operations.

Following Ragflow's task execution pattern:
HTTP request → Check existing task → Create Task in DB → Queue to Redis → Worker executes
"""

import logging
import os
from quart import Blueprint, request

from api.db.services.knowledgebase_service import KnowledgebaseService
from api.db.services.task_service import TaskService, queue_cugraph_task
from api.utils.api_utils import get_json_result, validate_request


graph_bp = Blueprint("graph", __name__, url_prefix="/graph")


def _check_cugraph_enabled():
    """Check if cuGraph is enabled via environment variable."""
    return os.getenv("CuGraphEnabled", "").lower() == "true"


@graph_bp.route("/merge", methods=["POST"])
@validate_request("dataset_id")
async def trigger_merge():
    """
    POST /v1/api/graph/merge
    
    Trigger manual merge of pending subgraphs into global graph.
    Only one merge task is allowed per KB at a time.
    
    Request Body:
        {"dataset_id": "xxx"}
    
    Returns:
        {"code": 0, "data": {"task_id": "..."}, "message": "..."}
    """
    if not _check_cugraph_enabled():
        return get_json_result(
            code=400,
            message="cuGraph not enabled. Set CuGraphEnabled=true in environment."
        )
    
    req = await request.get_json()
    dataset_id = req.get("dataset_id")
    
    if not dataset_id:
        return get_json_result(code=400, message="dataset_id is required")
    
    # Verify dataset exists
    ok, kb = KnowledgebaseService.get_by_id(dataset_id)
    if not ok:
        return get_json_result(code=404, message=f"Dataset {dataset_id} not found")
    
    # Check if a merge task is already running (1 task per KB limit)
    if kb.merge_task_id:
        ok, task = TaskService.get_by_id(kb.merge_task_id)
        if ok and task and task.progress not in [-1, 1]:
            return get_json_result(
                code=409,
                message=f"Merge task {kb.merge_task_id} already in progress (progress={task.progress}). Only one merge task allowed per KB."
            )
    
    # Queue cuGraph merge task (creates Task in DB, pushes to Redis)
    try:
        task_id = queue_cugraph_task(
            kb_id=dataset_id,
            tenant_id=kb.tenant_id,
            task_type="merge",
            priority=0
        )
        
        # Store task_id in KB for tracking
        if not KnowledgebaseService.update_by_id(kb.id, {"merge_task_id": task_id}):
            logging.warning(f"Cannot save merge_task_id for kb {dataset_id}")
        
    except AssertionError as e:
        logging.error(f"Redis queue failed: {e}")
        return get_json_result(code=500, message="Task queue failed. Check Redis status.")
    except Exception as e:
        logging.error(f"Merge task launch failed: {e}")
        return get_json_result(code=500, message=f"Task launch failed: {str(e)}")
    
    return get_json_result(
        data={"task_id": task_id, "status": "pending"},
        message="Merge task queued successfully"
    )


@graph_bp.route("/community-report", methods=["POST"])
@validate_request("dataset_id")
async def trigger_community_report():
    """
    POST /v1/api/graph/community-report
    
    Trigger community detection and LLM report generation on the full global graph.
    Only one community report task is allowed per KB at a time.
    Designed for low-frequency execution (e.g., every few days).
    
    Request Body:
        {"dataset_id": "xxx"}
    
    Returns:
        {"code": 0, "data": {"task_id": "..."}, "message": "..."}
    """
    if not _check_cugraph_enabled():
        return get_json_result(
            code=400,
            message="cuGraph not enabled. Set CuGraphEnabled=true in environment."
        )
    
    req = await request.get_json()
    dataset_id = req.get("dataset_id")
    
    if not dataset_id:
        return get_json_result(code=400, message="dataset_id is required")
    
    # Verify dataset exists
    ok, kb = KnowledgebaseService.get_by_id(dataset_id)
    if not ok:
        return get_json_result(code=404, message=f"Dataset {dataset_id} not found")
    
    # Check if a community task is already running (1 task per KB limit)
    if kb.community_task_id:
        ok, task = TaskService.get_by_id(kb.community_task_id)
        if ok and task and task.progress not in [-1, 1]:
            return get_json_result(
                code=409,
                message=f"Community report task {kb.community_task_id} already in progress. Only one task allowed per KB."
            )
    
    # Queue cuGraph community report task
    try:
        task_id = queue_cugraph_task(
            kb_id=dataset_id,
            tenant_id=kb.tenant_id,
            task_type="community_report",
            priority=0
        )
        
        # Store task_id in KB for tracking
        if not KnowledgebaseService.update_by_id(kb.id, {"community_task_id": task_id}):
            logging.warning(f"Cannot save community_task_id for kb {dataset_id}")
        
    except AssertionError as e:
        logging.error(f"Redis queue failed: {e}")
        return get_json_result(code=500, message="Task queue failed. Check Redis status.")
    except Exception as e:
        logging.error(f"Community report task launch failed: {e}")
        return get_json_result(code=500, message=f"Task launch failed: {str(e)}")
    
    return get_json_result(
        data={"task_id": task_id, "status": "pending"},
        message="Community report task queued successfully"
    )


@graph_bp.route("/trace/merge", methods=["GET"])
async def trace_merge():
    """
    GET /v1/api/graph/trace/merge?dataset_id=xxx
    
    Get status of the current merge task for a KB.
    """
    dataset_id = request.args.get("dataset_id", "")
    if not dataset_id:
        return get_json_result(code=400, message="dataset_id is required")
    
    ok, kb = KnowledgebaseService.get_by_id(dataset_id)
    if not ok:
        return get_json_result(code=404, message="Dataset not found")
    
    if not kb.merge_task_id:
        return get_json_result(data={})
    
    ok, task = TaskService.get_by_id(kb.merge_task_id)
    if not ok:
        return get_json_result(data={})
    
    return get_json_result(data=task.to_dict() if task else {})


@graph_bp.route("/trace/community-report", methods=["GET"])
async def trace_community_report():
    """
    GET /v1/api/graph/trace/community-report?dataset_id=xxx
    
    Get status of the current community report task for a KB.
    """
    dataset_id = request.args.get("dataset_id", "")
    if not dataset_id:
        return get_json_result(code=400, message="dataset_id is required")
    
    ok, kb = KnowledgebaseService.get_by_id(dataset_id)
    if not ok:
        return get_json_result(code=404, message="Dataset not found")
    
    if not kb.community_task_id:
        return get_json_result(data={})
    
    ok, task = TaskService.get_by_id(kb.community_task_id)
    if not ok:
        return get_json_result(data={})
    
    return get_json_result(data=task.to_dict() if task else {})


@graph_bp.route("/versions/<dataset_id>", methods=["GET"])
async def list_graph_versions(dataset_id: str):
    """
    GET /v1/api/graph/versions/<dataset_id>
    
    List available graph versions for a dataset.
    """
    from pathlib import Path
    from graphrag.cugraph.storage import get_mount_path
    
    if not _check_cugraph_enabled():
        return get_json_result(
            code=400,
            message="cuGraph not enabled. Set CuGraphEnabled=true."
        )
    
    mount_path = get_mount_path()
    graph_dir = Path(mount_path) / "graph"
    
    if not graph_dir.exists():
        return get_json_result(data={"versions": []})
    
    versions = sorted(
        [d.name for d in graph_dir.iterdir() if d.is_dir()],
        reverse=True
    )
    
    return get_json_result(data={"versions": versions[:10]})

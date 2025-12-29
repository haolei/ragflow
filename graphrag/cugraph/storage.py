# OSS Storage Utilities
"""
Path utilities for OSS-based graph storage.
Manages pending subgraphs and versioned global graphs.
"""

import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from graphrag.cugraph.config import get_config


def get_mount_path() -> str:
    """Get the OSS mount path from config."""
    return get_config().oss_mount_path


def get_pending_subgraph_path(sub_graph_id: str, mount_path: Optional[str] = None) -> Path:
    """
    Get path for pending subgraph storage.
    Returns: {mount_path}/subgraph/pending/{sub_graph_id}/
    """
    if mount_path is None:
        mount_path = get_mount_path()
    return Path(mount_path) / "subgraph" / "pending" / sub_graph_id


def get_global_graph_path(version: str, mount_path: Optional[str] = None) -> Path:
    """
    Get path for global graph version storage.
    Returns: {mount_path}/graph/{version}/
    """
    if mount_path is None:
        mount_path = get_mount_path()
    return Path(mount_path) / "graph" / version



def get_latest_version_from_dir(graph_dir: Path) -> Optional[Path]:
    """Get the latest version directory from a given graph root directory."""
    if not graph_dir.exists():
        return None
    
    versions = sorted(
        [d for d in graph_dir.iterdir() if d.is_dir()],
        key=lambda x: x.name,
        reverse=True
    )
    
    return versions[0] if versions else None


def get_latest_graph_path(mount_path: Optional[str] = None) -> Optional[Path]:
    """
    Get path to the latest global graph version.
    Returns None if no versions exist.
    """
    if mount_path is None:
        mount_path = get_mount_path()
    graph_dir = Path(mount_path) / "graph"
    
    return get_latest_version_from_dir(graph_dir)


def list_pending_subgraphs(mount_path: Optional[str] = None) -> List[Path]:
    """List all pending subgraph directories."""
    if mount_path is None:
        mount_path = get_mount_path()
    pending_dir = Path(mount_path) / "subgraph" / "pending"
    
    if not pending_dir.exists():
        return []
    
    return [d for d in pending_dir.iterdir() if d.is_dir()]


def create_version_timestamp() -> str:
    """Create a version timestamp string for graph versioning."""
    return datetime.utcnow().strftime("%Y%m%d%H%M%S")


def cleanup_old_versions(mount_path: Optional[str] = None, keep: int = 5):
    """
    Keep only the N most recent graph versions, delete the rest.
    
    Args:
        mount_path: OSS mount path
        keep: Number of versions to keep
    """
    if mount_path is None:
        mount_path = get_mount_path()
    graph_dir = Path(mount_path) / "graph"
    
    if not graph_dir.exists():
        return
    
    versions = sorted(
        [d for d in graph_dir.iterdir() if d.is_dir()],
        key=lambda x: x.name,
        reverse=True
    )
    
    # Delete old versions beyond keep limit, but skip if .building exists
    for old_version in versions[keep:]:
        status_file = old_version / ".building"
        if not status_file.exists():
            shutil.rmtree(old_version)


def archive_pending_subgraphs(
    sub_graph_ids: List[str],
    version: str,
    mount_path: Optional[str] = None
):
    """
    Move pending subgraphs to the version archive after merge.
    
    Args:
        sub_graph_ids: List of subgraph IDs to archive
        version: Version timestamp to archive under
        mount_path: OSS mount path
    """
    if mount_path is None:
        mount_path = get_mount_path()
    
    archive_dir = get_global_graph_path(version, mount_path) / "archived_subgraphs"
    archive_dir.mkdir(parents=True, exist_ok=True)
    
    for sub_id in sub_graph_ids:
        source = get_pending_subgraph_path(sub_id, mount_path)
        if source.exists():
            dest = archive_dir / sub_id
            shutil.move(str(source), str(dest))


def clear_pending_subgraphs(sub_graph_ids: List[str], mount_path: Optional[str] = None):
    """
    Remove pending subgraph directories after successful merge.
    
    Args:
        sub_graph_ids: List of subgraph IDs to remove
        mount_path: OSS mount path
    """
    if mount_path is None:
        mount_path = get_mount_path()
    
    for sub_id in sub_graph_ids:
        path = get_pending_subgraph_path(sub_id, mount_path)
        if path.exists():
            shutil.rmtree(path)

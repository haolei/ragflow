import json
import logging
import os
from typing import Optional, Dict

def load_graph_metadata(path: str) -> Optional[Dict[str, int]]:
    """
    Load graph metadata (vertex/edge counts) from json file.
    
    Args:
        path: Directory containing metadata.json
    Returns:
        Dict with 'vertices' and 'edges' counts, or None if not found.
    """
    meta_path = os.path.join(path, "metadata.json")
    if not os.path.exists(meta_path):
        return None
        
    try:
        with open(meta_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logging.warning(f"Failed to load metadata from {meta_path}: {e}")
        return None

def save_graph_metadata(path: str, vertices: int, edges: int):
    """
    Save graph metadata to json file.
    """
    meta_path = os.path.join(path, "metadata.json")
    try:
        data = {
            "vertices": vertices,
            "edges": edges,
            "timestamp": os.path.getmtime(path) if os.path.exists(path) else 0
        }
        with open(meta_path, 'w') as f:
            json.dump(data, f, indent=2)
        logging.info(f"Saved graph metadata to {meta_path}: V={vertices}, E={edges}")
    except Exception as e:
        logging.error(f"Failed to save metadata to {meta_path}: {e}")

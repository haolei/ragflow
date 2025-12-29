# GDB Client Module
"""
Aliyun GDB client for graph database operations.
Uses neo4j driver with Bolt protocol.
"""

import os
import logging
from typing import Optional
import numpy as np

try:
    import neo4j
    from neo4j import AsyncGraphDatabase
except ImportError:
    neo4j = None
    AsyncGraphDatabase = None


def get_gdb_client(knowledgebase_id: str = None) -> Optional["GDBClient"]:
    """
    Get GDB client instance from environment configuration.
    Returns None if GDB is not configured.
    """
    uri = os.getenv("GDB_URI")
    user = os.getenv("GDB_USER")
    password = os.getenv("GDB_PASSWORD")

    if not uri or not user or not password:
        logging.warning("GDB credentials not configured. Set GDB_URI, GDB_USER, GDB_PASSWORD.")
        return None

    if "://" not in uri:
        uri = f"bolt://{uri}"

    return GDBClient(uri, (user, password), knowledgebase_id)


class GDBClient:
    """Client for Aliyun Graph Database operations."""

    def __init__(self, uri: str, auth: tuple, knowledgebase_id: str = None):
        if neo4j is None:
            raise ImportError("neo4j driver is not installed. Install it with: pip install neo4j")
        self.uri = uri
        self.auth = auth
        self.knowledgebase_id = knowledgebase_id
        self.driver = AsyncGraphDatabase.driver(uri, auth=auth)

    async def close(self):
        """Close the driver connection."""
        await self.driver.close()

    def _get_prefixed_label(self, base_label: str) -> str:
        """Helper method to get prefixed label based on knowledgebase_id."""
        label = f"{self.knowledgebase_id}_{base_label}" if self.knowledgebase_id else base_label
        return f"`{label}`"

    async def does_document_exist(self, doc_id: str) -> bool:
        """Check if a Document node exists in GDB."""
        # Create prefixed label if knowledgebase_id is set
        doc_label = self._get_prefixed_label("Document")
        query = f"MATCH (d:{doc_label} {{id: $doc_id}}) RETURN count(d) > 0 AS exists"
        async with self.driver.session() as session:
            result = await session.run(query, doc_id=doc_id)
            record = await result.single()
            return record["exists"] if record else False

    async def does_entity_linked_to_doc(self, entity_name: str, doc_id: str) -> bool:
        """Check if an Entity is linked to a Document via SOURCE_FROM edge."""
        # Create prefixed labels if knowledgebase_id is set
        entity_label = self._get_prefixed_label("Entity")
        doc_label = self._get_prefixed_label("Document")
        query = f"""
        MATCH (e:{entity_label} {{name: $entity_name}})-[:SOURCE_FROM]->(d:{doc_label} {{id: $doc_id}})
        RETURN count(e) > 0 AS exists
        """
        async with self.driver.session() as session:
            result = await session.run(query, entity_name=entity_name, doc_id=doc_id)
            record = await result.single()
            return record["exists"] if record else False

    async def batch_write_nodes(self, nodes: list, batch_size: int = 500):
        """
        Batch write Entity nodes to GDB using UNWIND.

        Args:
            nodes: List of dicts with 'id' and 'properties' keys
            batch_size: Number of nodes per batch (GDB has transaction limits)
        """
        if not nodes:
            return

        # Prepare nodes data ensuring properties are properly formatted for GDB
        prepared_nodes = []
        for node in nodes:
            if "id" not in node or node["id"] is None:
                logging.warning(f"Skipping node without valid id: {node}")
                continue

            props = node.get("properties", {})
            # Handle special property types that GDB supports
            clean_props = {}
            for k, v in props.items():
                # Skip None values as they might not be supported by GDB
                if v is not None:
                    # Handle list properties - GDB treats them as sets
                    if isinstance(v, list):
                        # Filter out None values from lists
                        clean_props[k] = [item for item in v if item is not None]
                    else:
                        clean_props[k] = v

            prepared_nodes.append({"id": node["id"], "properties": clean_props})

        # Use prefixed label if knowledgebase_id is set
        entity_label = self._get_prefixed_label("Entity")
        query = f"""
        UNWIND $nodes AS n
        MERGE (e:{entity_label} {{id: n.id}})
        SET e += n.properties
        """
        for i in range(0, len(prepared_nodes), batch_size):
            batch = prepared_nodes[i : i + batch_size]
            if batch:  # Only execute if batch is not empty
                async with self.driver.session() as session:
                    await session.run(query, nodes=batch)
            logging.debug(f"Written {min(i + batch_size, len(prepared_nodes))}/{len(prepared_nodes)} nodes to GDB")

    async def batch_write_edges(self, edges: list, batch_size: int = 500):
        """
        Batch write RELATION edges to GDB using UNWIND.

        Args:
            edges: List of dicts with 'source', 'target', and 'properties' keys
            batch_size: Number of edges per batch
        """
        if not edges:
            return

        # Prepare edges data ensuring properties are properly formatted for GDB
        prepared_edges = []
        for edge in edges:
            if "source" not in edge or "target" not in edge or edge["source"] is None or edge["target"] is None:
                logging.warning(f"Skipping edge without valid source/target: {edge}")
                continue

            props = edge.get("properties", {})
            # Handle special property types that GDB supports
            clean_props = {}
            for k, v in props.items():
                # Skip None values as they might not be supported by GDB
                if v is not None:
                    # Handle list properties - GDB treats them as sets
                    if isinstance(v, list):
                        # Filter out None values from lists
                        clean_props[k] = [item for item in v if item is not None]
                    else:
                        clean_props[k] = v

            prepared_edges.append({"source": edge["source"], "target": edge["target"], "properties": clean_props})

        # Get prefixed labels
        entity_label = self._get_prefixed_label("Entity")

        # First ensure all nodes exist before creating relationships
        all_sources = set(edge["source"] for edge in prepared_edges)
        all_targets = set(edge["target"] for edge in prepared_edges)
        all_node_ids = list(all_sources | all_targets)

        # Create any missing nodes first
        if all_node_ids:
            create_nodes_query = f"""
            UNWIND $node_ids AS id
            MERGE (e:{entity_label} {{id: id}})
            """
            for i in range(0, len(all_node_ids), batch_size):
                batch = all_node_ids[i : i + batch_size]
                if batch:
                    async with self.driver.session() as session:
                        await session.run(create_nodes_query, node_ids=batch)

        # Now create the edges - using prefixed labels
        query = f"""
        UNWIND $edges AS e
        MATCH (s:{entity_label} {{id: e.source}}), (t:{entity_label} {{id: e.target}})
        MERGE (s)-[r:RELATION]->(t)
        SET r += e.properties
        """
        for i in range(0, len(prepared_edges), batch_size):
            batch = prepared_edges[i : i + batch_size]
            if batch:  # Only execute if batch is not empty
                async with self.driver.session() as session:
                    await session.run(query, edges=batch)
            logging.debug(f"Written {min(i + batch_size, len(prepared_edges))}/{len(prepared_edges)} edges to GDB")

    async def sync_document_links(self, graph):
        """
        Create Document nodes and SOURCE_FROM edges based on graph source_ids.
        All unique source_ids across all entities become Document nodes.

        Args:
            graph: NetworkX graph with nodes containing 'source_id' lists
        """
        # 1. Collect ALL unique doc_ids from all node source_id lists
        all_doc_ids = set()
        for node in graph.nodes:
            source_ids = graph.nodes[node].get("source_id", [])
            if isinstance(source_ids, (list, np.ndarray, set, tuple)):
                all_doc_ids.update(source_ids)
            elif source_ids:
                all_doc_ids.add(source_ids)

        if not all_doc_ids:
            logging.info("No document IDs found to sync")
            return

        # 2. Create Document nodes in batches
        all_doc_ids_list = list(all_doc_ids)

        # Get prefixed labels
        entity_label = self._get_prefixed_label("Entity")
        doc_label = self._get_prefixed_label("Document")

        # First ensure all Entity nodes exist that will be linked to documents
        entity_ids = list(graph.nodes())
        if entity_ids:
            create_entities_query = f"""
            UNWIND $entity_ids AS id
            MERGE (e:{entity_label} {{id: id}})
            """
            for i in range(0, len(entity_ids), 500):
                batch = entity_ids[i : i + 500]
                if batch:
                    async with self.driver.session() as session:
                        await session.run(create_entities_query, entity_ids=batch)

        # Now create Document nodes
        doc_query = f"""
        UNWIND $docs AS d
        MERGE (:{doc_label} {{id: d}})
        """
        for i in range(0, len(all_doc_ids_list), 500):
            batch = all_doc_ids_list[i : i + 500]
            if batch:
                async with self.driver.session() as session:
                    await session.run(doc_query, docs=batch)
        logging.info(f"Created/merged {len(all_doc_ids)} Document nodes in GDB")

        # 3. Create SOURCE_FROM edges
        links = []
        for node in graph.nodes:
            source_ids = graph.nodes[node].get("source_id", [])
            if isinstance(source_ids, (list, np.ndarray, set, tuple)):
                for doc_id in source_ids:
                    if doc_id is not None and node is not None:
                        links.append({"entity": str(node), "doc": str(doc_id)})
            elif source_ids and source_ids is not None:
                links.append({"entity": str(node), "doc": str(source_ids)})

        if links:
            link_query = f"""
            UNWIND $links AS l
            MATCH (e:{entity_label} {{id: l.entity}}), (d:{doc_label} {{id: l.doc}})
            MERGE (e)-[:SOURCE_FROM]->(d)
            """
            for i in range(0, len(links), 500):
                batch = links[i : i + 500]
                if batch:
                    async with self.driver.session() as session:
                        await session.run(link_query, links=batch)

        logging.info(f"Created/merged {len(links)} SOURCE_FROM edges in GDB")

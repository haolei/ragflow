# Tests for CuGraph Parquet Exporter
"""
Unit tests for graphrag.cugraph.parquet_exporter module.
"""

import pytest
import networkx as nx
import pandas as pd
from pathlib import Path
import tempfile
import shutil
import os



class TestGraphToDataframes:
    """Tests for graph_to_dataframes function."""

    def test_empty_graph(self):
        """Test conversion of empty graph."""
        from graphrag.cugraph.parquet_exporter import graph_to_dataframes
        
        graph = nx.Graph()
        nodes_df, edges_df = graph_to_dataframes(graph)
        
        assert len(nodes_df) == 0
        assert len(edges_df) == 0

    def test_nodes_schema(self):
        """Test that nodes DataFrame has correct schema."""
        from graphrag.cugraph.parquet_exporter import graph_to_dataframes
        
        graph = nx.Graph()
        graph.add_node("entity1", description="Test entity", source_id=["doc1", "doc2"], weight=1.5)
        
        nodes_df, _ = graph_to_dataframes(graph)
        
        assert "id" in nodes_df.columns
        assert "description" in nodes_df.columns
        assert "source_id" in nodes_df.columns
        assert "weight" in nodes_df.columns
        assert nodes_df.iloc[0]["id"] == "entity1"

    def test_edges_schema(self):
        """Test that edges DataFrame has correct schema."""
        from graphrag.cugraph.parquet_exporter import graph_to_dataframes
        
        graph = nx.Graph()
        graph.add_node("entity1")
        graph.add_node("entity2")
        graph.add_edge("entity1", "entity2", type="RELATION", weight=2.0, source_id=["doc1"])
        
        _, edges_df = graph_to_dataframes(graph)
        
        assert "source" in edges_df.columns
        assert "target" in edges_df.columns
        assert "type" in edges_df.columns
        assert "weight" in edges_df.columns
        assert len(edges_df) == 1

    def test_description_trimming(self):
        """Test that descriptions are trimmed only when is_global=True."""
        from graphrag.cugraph.parquet_exporter import graph_to_dataframes
        
        long_description = "A" * 300
        graph = nx.Graph()
        graph.add_node("entity1", description=long_description)
        
        # Case 1: is_global=False (Subgraph) - No trimming
        nodes_df, _ = graph_to_dataframes(graph, is_global=False)
        assert len(nodes_df.iloc[0]["description"]) == 300
        
        # Case 2: is_global=True (Global Graph) - Trimming to 200
        nodes_df_g, _ = graph_to_dataframes(graph, is_global=True)
        assert len(nodes_df_g.iloc[0]["description"]) == 200


class TestParquetExport:
    """Tests for Parquet export/import functions."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests."""
        temp = tempfile.mkdtemp()
        yield temp
        shutil.rmtree(temp)

    def test_export_subgraph_creates_files(self, temp_dir):
        """Test that export creates nodes.parquet and edges.parquet."""
        from graphrag.cugraph.parquet_exporter import export_subgraph_to_parquet
        
        graph = nx.Graph()
        graph.add_node("entity1", description="Test", source_id=["doc1"])
        graph.add_node("entity2", description="Test2", source_id=["doc1"])
        graph.add_edge("entity1", "entity2", type="RELATION", weight=1.0)
        
        output_dir = export_subgraph_to_parquet(graph, "test_doc", temp_dir)
        
        assert (output_dir / "nodes.parquet").exists()
        assert (output_dir / "edges.parquet").exists()

    def test_round_trip(self, temp_dir):
        """Test that graph can be exported and loaded back."""
        from graphrag.cugraph.parquet_exporter import (
            export_subgraph_to_parquet,
            load_subgraph_from_parquet
        )
        
        graph = nx.Graph()
        graph.add_node("entity1", description="Test entity", source_id=["doc1"])
        graph.add_node("entity2", description="Another entity", source_id=["doc2"])
        graph.add_edge("entity1", "entity2", type="RELATION", weight=1.5)
        
        output_dir = export_subgraph_to_parquet(graph, "test_doc", temp_dir)
        loaded_graph = load_subgraph_from_parquet(output_dir)
        
        assert len(loaded_graph.nodes) == 2
        assert len(loaded_graph.edges) == 1
        assert "entity1" in loaded_graph.nodes
        assert "entity2" in loaded_graph.nodes

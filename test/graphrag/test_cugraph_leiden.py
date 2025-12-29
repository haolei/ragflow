"""Tests for cugraph Leiden implementation."""
import sys
import pytest
import pandas as pd
from unittest.mock import MagicMock, patch


@pytest.fixture(autouse=True)
def mock_gpu_libs():
    """Mock GPU libraries for testing without GPU."""
    with patch.dict(sys.modules, {
        'cugraph': MagicMock(),
        'cugraph.dask': MagicMock(),
        'dask_cudf': MagicMock(),
        'cudf': MagicMock(),
    }):
        yield


class TestHierarchicalClustering:
    """Test HierarchicalClustering data structure."""
    
    def test_add_initial_clustering(self):
        """Test adding Level 0 clustering."""
        if 'graphrag.cugraph.leiden' in sys.modules:
            del sys.modules['graphrag.cugraph.leiden']
            
        from graphrag.cugraph.leiden import HierarchicalClustering
        
        hc = HierarchicalClustering()
        hc.add_initial_clustering({'a': 0, 'b': 0, 'c': 1, 'd': 1})
        
        # Should have 4 entries
        assert len(hc.entries) == 4
        
        # All should be Level 0 and final
        for entry in hc.entries:
            assert entry.level == 0
            assert entry.is_final_cluster is True
            assert entry.parent_cluster is None
            
        # Check cluster ranges
        assert 0 in hc.cluster_ranges
        assert 1 in hc.cluster_ranges
        
    def test_insert_subnetwork_clustering(self):
        """Test inserting subclustering at Level 1."""
        if 'graphrag.cugraph.leiden' in sys.modules:
            del sys.modules['graphrag.cugraph.leiden']
            
        from graphrag.cugraph.leiden import HierarchicalClustering
        
        hc = HierarchicalClustering()
        hc.add_initial_clustering({'a': 0, 'b': 0, 'c': 1})
        
        # Split cluster 0 into sub-clusters
        hc.insert_subnetwork_clustering(
            sub_node_to_cluster={'a': 0, 'b': 1},
            parent_cluster=0,
            level=1
        )
        
        # Parent entries should be marked as non-final
        for entry in hc.entries:
            if entry.cluster == 0 and entry.level == 0:
                assert entry.is_final_cluster is False
                
        # Level dict should have both levels
        level_dict = hc.to_level_dict()
        assert 0 in level_dict
        assert 1 in level_dict
        
    def test_get_nodes_by_cluster(self):
        """Test getting current final cluster memberships."""
        if 'graphrag.cugraph.leiden' in sys.modules:
            del sys.modules['graphrag.cugraph.leiden']
            
        from graphrag.cugraph.leiden import HierarchicalClustering
        
        hc = HierarchicalClustering()
        hc.add_initial_clustering({'a': 0, 'b': 0, 'c': 1})
        
        nodes_by_cluster = hc.get_nodes_by_cluster()
        
        assert 0 in nodes_by_cluster
        assert 1 in nodes_by_cluster
        assert set(nodes_by_cluster[0]) == {'a', 'b'}
        assert nodes_by_cluster[1] == ['c']


class TestRunHierarchicalLeiden:
    """Test run_hierarchical_leiden function."""
    
    def test_basic_structure(self):
        """Test that hierarchical Leiden produces correct structure."""
        if 'graphrag.cugraph.leiden' in sys.modules:
            del sys.modules['graphrag.cugraph.leiden']
            
        from graphrag.cugraph.leiden import run_hierarchical_leiden
        import cugraph.dask as dcg
        import dask_cudf
        import cudf
        
        # Setup mocks
        G = MagicMock()
        G.renumbered = False
        
        nodes_ddf = MagicMock()
        edges_ddf = MagicMock()
        
        # Mock Leiden result - 2 clusters, one oversized
        parts_pdf = pd.DataFrame({
            'vertex': ['a', 'b', 'c', 'd', 'e'],
            'partition': [0, 0, 0, 0, 1]  # Cluster 0 has 4 nodes
        })
        parts_ddf = MagicMock()
        parts_ddf.compute.return_value = parts_pdf
        
        dcg.leiden.return_value = (parts_ddf, 0.5)
        
        # Mock subgraph building
        sub_G = MagicMock()
        sub_G.renumbered = False
        dcg.Graph.return_value = sub_G
        
        # Mock sub-Leiden - splits cluster 0 into 2
        sub_parts_pdf = pd.DataFrame({
            'vertex': ['a', 'b', 'c', 'd'],
            'partition': [0, 0, 1, 1]
        })
        sub_parts_ddf = MagicMock()
        sub_parts_ddf.compute.return_value = sub_parts_pdf
        
        # Return different results for initial vs sub leiden
        dcg.leiden.side_effect = [
            (parts_ddf, 0.5),  # Initial Leiden
            (sub_parts_ddf, 0.3),  # Sub Leiden
        ]
        
        # Mock edge filtering
        edges_ddf.merge.return_value = edges_ddf
        edges_ddf.drop.return_value = edges_ddf
        edges_ddf.head.return_value = [1]  # Has edges
        
        # Run
        result = run_hierarchical_leiden(
            G, nodes_ddf, edges_ddf,
            max_cluster_size=3,
            use_lcc=False,
            seed=42
        )
        
        # Should have Level 0
        assert 0 in result
        
        # Initial Leiden should be called
        assert dcg.leiden.call_count >= 1


class TestRun:
    """Test run() entry point."""
    
    def test_output_format(self):
        """Test that run() produces correct output format."""
        if 'graphrag.cugraph.leiden' in sys.modules:
            del sys.modules['graphrag.cugraph.leiden']
            
        from graphrag.cugraph.leiden import run
        import cugraph.dask as dcg
        
        G = MagicMock()
        G.renumbered = False
        
        # Mock nodes
        nodes_pdf = pd.DataFrame({
            'id': ['a', 'b', 'c'],
            'rank': [1.0, 2.0, 1.0],
            'weight': [1.0, 1.0, 1.0]
        })
        nodes_ddf = MagicMock()
        nodes_ddf.compute.return_value = nodes_pdf
        
        # Mock Leiden - single cluster (no splitting needed)
        parts_pdf = pd.DataFrame({
            'vertex': ['a', 'b', 'c'],
            'partition': [0, 0, 0]
        })
        parts_ddf = MagicMock()
        parts_ddf.compute.return_value = parts_pdf
        
        dcg.leiden.return_value = (parts_ddf, 0.5)
        
        result = run(
            G, nodes_ddf, None,
            args={'max_cluster_size': 10, 'use_lcc': False}
        )
        
        # Should have level 0
        assert 0 in result
        
        # Should have community with correct format
        for comm_id, comm_data in result[0].items():
            assert 'weight' in comm_data
            assert 'nodes' in comm_data
            assert isinstance(comm_data['weight'], float)
            assert isinstance(comm_data['nodes'], list)

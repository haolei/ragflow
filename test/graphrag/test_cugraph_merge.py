# Tests for CuGraph Merge Operations
"""
Integration tests for graphrag.cugraph.merge module.
"""

import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path
import tempfile
import shutil
import sys

# Mock modules globally for this test file context if possible, 
# but pytest runs tests individually. 
# We'll use a fixture to mock the modules.

@pytest.fixture(autouse=True)
def mock_cugraph_modules():
    """Mock cugraph and dask_cudf modules for all tests in this file."""
    with patch.dict(sys.modules, {
        "dask_cudf": MagicMock(),
        "cugraph.dask": MagicMock(),
        "cugraph": MagicMock(),
        "cudf": MagicMock(),
    }):
        yield

class TestMergeInputs:
    """Tests for prepare_merge_inputs."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory."""
        temp = tempfile.mkdtemp()
        yield temp
        shutil.rmtree(temp)

    def test_prepare_merge_inputs_empty(self, temp_dir):
        """Test with no files."""
        # Clean potential previous import
        if 'graphrag.cugraph.merge' in sys.modules:
            del sys.modules['graphrag.cugraph.merge']
            
        from graphrag.cugraph.merge import prepare_merge_inputs
        
        pending = Path(temp_dir) / "pending"
        global_p = Path(temp_dir) / "global"
        pending.mkdir()
        global_p.mkdir()
        

        nodes, edges, version = prepare_merge_inputs(str(pending), str(global_p))
        
        assert nodes == []
        assert edges == []
        assert version != ""

    def test_prepare_merge_inputs_with_files(self, temp_dir):
        """Test finding pending subgraphs and global graph."""
        if 'graphrag.cugraph.merge' in sys.modules:
            del sys.modules['graphrag.cugraph.merge']
            
        from graphrag.cugraph.merge import prepare_merge_inputs
        
        # Setup global graph v1
        global_p = Path(temp_dir) / "global"
        v1 = global_p / "v1"
        v1.mkdir(parents=True)
        (v1 / "nodes.parquet").touch()
        (v1 / "edges.parquet").touch()
        (v1 / "metadata.json").write_text('{"timestamp": 100}')
        
        # Setup pending subgraphs
        pending = Path(temp_dir) / "pending"
        s1 = pending / "doc1"
        s1.mkdir(parents=True)
        (s1 / "nodes.parquet").touch()
        (s1 / "edges.parquet").touch()
        
        nodes, edges, version = prepare_merge_inputs(str(pending), str(global_p))
        
        # Should have v1 + s1
        assert len(nodes) == 2
        assert len(edges) == 2
        assert any("v1/nodes.parquet" in str(n) for n in nodes)


class TestDistributedLoader:
    """Tests for load_distributed_graph."""

    def test_loader_calls_dask(self):
        """Test that loader calls dask_cudf and cugraph.dask correctly."""
        # Ensure module is re-imported with mocks
        if 'graphrag.cugraph.merge' in sys.modules:
            del sys.modules['graphrag.cugraph.merge']

        from graphrag.cugraph.merge import load_distributed_graph
        import dask_cudf
        import cugraph.dask as dcg
        
        # Setup mocks on the mocked module objects
        edges_mock = MagicMock(name="edges")
        nodes_mock = MagicMock(name="nodes")
        dask_cudf.read_parquet.side_effect = [edges_mock, nodes_mock]
        
        mock_graph = MagicMock()
        dcg.Graph.return_value = mock_graph
        
        nodes_paths = ["n1.parquet"]
        edges_paths = ["e1.parquet"]
        
        G, nodes, edges = load_distributed_graph(nodes_paths, edges_paths)
        
        # Verify usage
        assert dask_cudf.read_parquet.call_count == 2
        dcg.Graph.assert_called_with(directed=False)
        mock_graph.from_dask_cudf_edgelist.assert_called()

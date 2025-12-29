
import os
import sys
import pandas as pd
import networkx as nx
from unittest.mock import MagicMock, patch
from typing import Any, Dict
import unittest

# Add workspace root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Mock GPU libraries for environments without GPUs
class MockDaskCudf:
    @staticmethod
    def from_cudf(df, npartitions=1):
        mock = MagicMock()
        mock.compute.return_value = df
        mock.merge.side_effect = lambda other, **kwargs: mock # Simple mock merge
        mock.drop.return_value = mock
        mock.head.side_effect = lambda n: df.head(n)
        mock.columns = df.columns
        # Mock ddf[column]
        def get_item(key):
            col_mock = MagicMock()
            col_mock.value_counts.return_value.idxmax.return_value.compute.return_value = df[key].iloc[0] if not df.empty else 0
            return col_mock
        mock.__getitem__.side_effect = get_item
        return mock

class MockCudf:
    @staticmethod
    def DataFrame(data):
        return pd.DataFrame(data)

def simulate_leiden_on_nodes(nodes):
    """A helper to simulate leiden results for our test graph."""
    if len(nodes) > 4:
        # Initial split: Clique 1 vs Clique 2
        return [0 if int(n) <= 3 else 1 for n in nodes]
    
    # Sub-split: Split a clique into two halves
    return [0 if i < len(nodes) // 2 else 1 for i in range(len(nodes))]

class TestLeidenComparison(unittest.TestCase):

    def setUp(self):
        self.mock_dcg = MagicMock()
        # Ensure cugraph.dask can be found via cugraph.dask or cugraph.dask attribute
        self.mock_dcg.dask = self.mock_dcg
        
        # Mock dcg.Graph
        class MockGraph:
            def __init__(self, directed=False):
                self.directed = directed
                self.renumbered = False
                self.edges_data = None
                self.nodes_data = None
            def from_dask_cudf_edgelist(self, df, source, destination, edge_attr=None, renumber=True):
                self.edges_data = df.compute()
                self.renumbered = renumber
            def unrenumber(self, df, column):
                return df

        self.mock_dcg.Graph.side_effect = MockGraph
        
        # Mock dcg.leiden
        def mock_leiden(G, **kwargs):
            if hasattr(G, 'edges_data') and G.edges_data is not None:
                nodes = sorted(list(set(G.edges_data['source'].tolist() + G.edges_data['target'].tolist())))
            else:
                nodes = ["0","1","2","3","4","5","6","7"]
            
            partition = simulate_leiden_on_nodes(nodes)
            df = pd.DataFrame({'vertex': nodes, 'partition': partition})
            
            parts_ddf = MagicMock()
            parts_ddf.compute.return_value = df
            return (parts_ddf, 0.8)
        
        self.mock_dcg.leiden.side_effect = mock_leiden
        
        # Mock dcg.connected_components
        def mock_cc(G):
            if G.edges_data is not None:
                nodes = sorted(list(set(G.edges_data['source'].tolist() + G.edges_data['target'].tolist())))
            else:
                nodes = [0,1,2,3,4,5,6,7]
            df = pd.DataFrame({'vertex': nodes, 'labels': [0]*len(nodes)})
            cc_ddf = MockDaskCudf.from_cudf(df)
            return cc_ddf

        self.mock_dcg.connected_components.side_effect = mock_cc

        self.patches = patch.dict(sys.modules, {
            'cugraph': self.mock_dcg,
            'cugraph.dask': self.mock_dcg,
            'dask_cudf': MockDaskCudf,
            'cudf': MockCudf,
        })
        self.patches.start()
        
        # Force re-import of cugraph.leiden if already imported
        if 'graphrag.cugraph.leiden' in sys.modules:
            import importlib
            importlib.reload(sys.modules['graphrag.cugraph.leiden'])

    def tearDown(self):
        self.patches.stop()

    def test_compare_leiden_implementations(self):
        from graphrag.general import leiden as general_leiden
        from graphrag.cugraph import leiden as cugraph_leiden

        # 1. Setup a common Graph with STRING node IDs
        # Cluster 1: "0","1","2","3"
        # Cluster 2: "4","5","6","7"
        # One bridge: ("3","4")
        edges = [
            ("0", "1"), ("0", "2"), ("0", "3"), ("1", "2"), ("1", "3"), ("2", "3"), # Clique 1 (Size 4)
            ("4", "5"), ("4", "6"), ("4", "7"), ("5", "6"), ("5", "7"), ("6", "7"), # Clique 2 (Size 4)
            ("3", "4") # Bridge
        ]
        
        G_nx = nx.Graph()
        G_nx.add_edges_from(edges)
        for n in G_nx.nodes():
            G_nx.nodes[n]['rank'] = 1.0
            G_nx.nodes[n]['weight'] = 1.0

        # Set max_cluster_size to 3 to trigger hierarchical subdivision
        max_cluster_size = 3

        print("\n" + "="*50)
        print(f"RUNNING GENERAL LEIDEN (GRASPOLOGIC) - max_size={max_cluster_size}")
        print("="*50)
        general_results = general_leiden.run(G_nx, {"max_cluster_size": max_cluster_size, "use_lcc": False})
        
        for level, communities in general_results.items():
            print(f"Level {level}: {len(communities)} communities")
            for cid, data in communities.items():
                print(f"  ID {cid}: Nodes {sorted(data['nodes'])} (Weight: {data['weight']:.2f})")

        print("\n" + "="*50)
        print(f"RUNNING CUGRAPH LEIDEN (MOCKED) - max_size={max_cluster_size}")
        print("="*50)
        
        nodes_df = pd.DataFrame({'id': sorted(list(G_nx.nodes())), 'rank': [1.0]*8, 'weight': [1.0]*8})
        edges_df = pd.DataFrame({'source': [u for u, v in edges], 'target': [v for u, v in edges], 'weight': [1.0]*len(edges)})
        
        nodes_ddf = MockDaskCudf.from_cudf(nodes_df)
        edges_ddf = MockDaskCudf.from_cudf(edges_df)
        
        mock_G = self.mock_dcg.Graph()
        mock_G.from_dask_cudf_edgelist(edges_ddf, source='source', destination='target')

        cugraph_results = cugraph_leiden.run(mock_G, nodes_ddf, edges_ddf, {"max_cluster_size": max_cluster_size, "use_lcc": False})
        
        for level, communities in cugraph_results.items():
            print(f"Level {level}: {len(communities)} communities")
            for cid, data in communities.items():
                print(f"  ID {cid}: Nodes {sorted(data['nodes'])} (Weight: {data['weight']:.2f})")

        # Validations
        self.assertIsInstance(general_results, dict)
        self.assertIsInstance(cugraph_results, dict)
        self.assertTrue(len(general_results) > 0)
        self.assertTrue(len(cugraph_results) > 0)
        self.assertIn(0, general_results)
        self.assertIn(0, cugraph_results)

        gen_l0 = general_results[0]
        cug_l0 = cugraph_results[0]
        self.assertEqual(len(gen_l0), len(cug_l0))
        
        print("\nComparison Summary:")
        print(f"General Levels: {list(general_results.keys())}")
        print(f"Cugraph Levels: {list(cugraph_results.keys())}")
        
        print("\nSUCCESS: Both implementations return compatible data structures.")

if __name__ == "__main__":
    unittest.main()


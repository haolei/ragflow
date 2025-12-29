
import unittest
from unittest.mock import patch, MagicMock
import os
import json
import sys

# Mock imports if needed, though patching in the test method is better
# We need to make sure graphrag.cugraph.manager can be imported even if dependencies are missing in the test env
# But assuming the environment has the dependencies or we mock them.

from graphrag.cugraph.manager import CuGraphClusterManager

class TestCuGraphClusterManager(unittest.TestCase):

    def setUp(self):
        self.dask_spec = json.dumps({
            "apiVersion": "kubernetes.dask.org/v1",
            "kind": "DaskCluster",
            "metadata": {
                "name": "rapids-dask-cluster",
                "namespace": "dask-operator",
                "labels": {
                    "dask.org/cluster-name": "dask-operator"
                }
            },
            "spec": {
                "idleTimeout": 300,
                "worker": {
                    "replicas": "${WORKER_NUM}",
                    "spec": {
                        "containers": [{
                            "name": "worker",
                            "image": "registry/worker:${IMAGE_TAG}"
                        }]
                    }
                },
                "scheduler": {
                    "spec": {
                        "containers": [{
                            "name": "scheduler",
                            "image": "registry/scheduler:${IMAGE_TAG}"
                        }]
                    }
                }
            }
        })

    @patch('graphrag.cugraph.manager.get_config')
    @patch('dask_kubernetes.operator.KubeCluster')
    def test_create_kube_cluster_with_spec(self, mock_kube_cluster, mock_get_config):
        # Setup mocks
        mock_config = MagicMock()
        mock_config.dash_local_enable = False
        mock_get_config.return_value = mock_config
        
        mock_client = MagicMock()
        
        # We need to mock Client as well since it is instantiated in _create_kube_cluster
        with patch('graphrag.cugraph.manager.Client') as mock_dask_client:
            mock_dask_client.return_value = mock_client
            
            # Set environment variables
            env_vars = {
                "DASK_NAMESPACE": "test-namespace",
                "DASK_CLUSTER_NAME": "test-cluster",
                "DASK_CLUSTER_SPEC": self.dask_spec,
                "IMAGE_TAG": "v1.0.0"
            }
            
            with patch.dict(os.environ, env_vars):
                # Update class attributes to reflect env vars as if the module was just loaded
                CuGraphClusterManager.NAMESPACE = env_vars["DASK_NAMESPACE"]
                CuGraphClusterManager.CLUSTER_NAME = env_vars["DASK_CLUSTER_NAME"]
                
                # Reset the singleton client/cluster for the test
                CuGraphClusterManager._client = None
                CuGraphClusterManager._cluster = None
                
                # Call the method
                n_workers = 3
                CuGraphClusterManager._create_kube_cluster(n_workers=n_workers)
                
                # Verify KubeCluster was called with custom_cluster_spec
                self.assertTrue(mock_kube_cluster.called)
                call_args = mock_kube_cluster.call_args
                
                # Check arguments
                kwargs = call_args.kwargs
                self.assertIn("custom_cluster_spec", kwargs)
                self.assertIn("namespace", kwargs)
                self.assertEqual(kwargs["namespace"], "test-namespace")
                
                spec = kwargs["custom_cluster_spec"]
                # Verify substitution
                self.assertEqual(spec["spec"]["worker"]["replicas"], 3) 
                
                self.assertIn("v1.0.0", spec["spec"]["worker"]["spec"]["containers"][0]["image"])
                
if __name__ == '__main__':
    unittest.main()

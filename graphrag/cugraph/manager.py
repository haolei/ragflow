"""
Dask Cluster Manager for cuGraph.

Manages dask clusters (Kubernetes or Local CUDA) for
distributed cuGraph operations.
"""
import logging
import os
import sys
import glob
from typing import Optional
from dask.distributed import Client
from graphrag.cugraph.config import get_config

class CuGraphClusterManager:
    """
    Manages dask clusters for distributed cuGraph.
    
    Supports:
    - KubeCluster: For production Kubernetes environments.
    - LocalCUDACluster: For single-node multi-GPU development/testing.
    """
    _cluster = None
    _client = None
    
    # Configuration
    NAMESPACE = os.getenv("DASK_NAMESPACE", "default")
    CLUSTER_NAME = os.getenv("DASK_CLUSTER_NAME", "cugraph-cluster")
    RAPIDS_IMAGE = os.getenv("RAPIDS_IMAGE", "nvcr.io/nvidia/rapidsai/base:24.10-cuda12.2-py3.12")
    
    @classmethod
    def setup_ld_library_path(cls):
        """
        Ensure RAPIDS libraries are in LD_LIBRARY_PATH for local dask workers.
        Reference from test_gpu_scaling.py
        """
        try:
            # Find site-packages
            site_packages = next(p for p in sys.path if 'site-packages' in p)
            # Find all lib64 directories under site-packages (e.g. libcugraph/lib64, libraft/lib64)
            patterns = [os.path.join(site_packages, '*', 'lib64'), os.path.join(site_packages, 'lib64')]
            lib64_dirs = []
            for pattern in patterns:
                lib64_dirs.extend(glob.glob(pattern))
            
            extra_libs = ":".join(lib64_dirs)
            current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
            
            # Update LD_LIBRARY_PATH
            if extra_libs:
                os.environ['LD_LIBRARY_PATH'] = f"{current_ld_path}:{extra_libs}" if current_ld_path else extra_libs
                logging.info(f"Updated LD_LIBRARY_PATH with {len(lib64_dirs)} paths for RAPIDS compatibility.")
        except Exception as e:
            logging.warning(f"Could not automatically set LD_LIBRARY_PATH: {e}")

    @classmethod
    def get_or_create_cluster(cls, n_workers: int = 1) -> Client:
        """
        Get or create a dask cluster.
        
        Args:
            n_workers: Number of GPU workers to scale to.
            
        Returns:
            Dask Client connected to the cluster.
        """
        config = get_config()
        
        if cls._client is not None:
            # Scale existing cluster if needed
            # LocalCUDACluster doesn't support n_workers scale easily without recreating if n_workers changes drastically
            # But for now we just return if client exists.
            return cls._client

        if config.dash_local_enable:
            return cls._create_local_cuda_cluster(n_workers)
        else:
            return cls._create_kube_cluster(n_workers)

    @classmethod
    def _create_local_cuda_cluster(cls, n_workers: int) -> Client:
        """Create a LocalCUDACluster."""
        try:
            from dask_cuda import LocalCUDACluster
            import cugraph.dask.comms as dask_comms
            
            # Load available GPU indices from environment if set, otherwise use preferred order.
            # Reference from test_gpu_scaling.py (avoiding busy device 7)
            env_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            if env_visible:
                device_pool = [d.strip() for d in env_visible.split(",") if d.strip()]
            else:
                device_pool = ["1", "2", "3", "4", "5", "6", "0", "7"]
            
            selected_indices = device_pool[:n_workers]
            cuda_visible_devices = ",".join(selected_indices)

            logging.info(f"Creating LocalCUDACluster with {n_workers} GPUs (Devices: {cuda_visible_devices})")
            cls.setup_ld_library_path()
            
            cls._cluster = LocalCUDACluster(CUDA_VISIBLE_DEVICES=cuda_visible_devices)
            cls._client = Client(cls._cluster)
            
            # Initialize cugraph comms
            dask_comms.comms.initialize(p2p=True)
            logging.info(f"LocalCUDACluster client connected: {cls._client}")
            return cls._client
        except Exception as e:
            logging.error(f"Failed to create LocalCUDACluster: {e}")
            raise

    @classmethod
    def _create_kube_cluster(cls, n_workers: int) -> Client:
        """Create a KubeCluster."""
        try:
            from dask_kubernetes.operator import KubeCluster
            import json
            import yaml
            
            cluster_spec_env = os.getenv("DASK_CLUSTER_SPEC")
            
            if cluster_spec_env:
                logging.info("Found DASK_CLUSTER_SPEC, creating cluster with custom spec.")
                image_tag = os.getenv("IMAGE_TAG", "latest")
                
                # Fill template
                spec_str = cluster_spec_env
                
                # customized handling for integer field ${WORKER_NUM} to ensure it's not a string in JSON
                if '"${WORKER_NUM}"' in spec_str:
                    spec_str = spec_str.replace('"${WORKER_NUM}"', str(n_workers))
                
                # General replacement
                spec_str = spec_str.replace("${WORKER_NUM}", str(n_workers))
                spec_str = spec_str.replace("${IMAGE_TAG}", image_tag)
                
                # Load spec
                try:
                    cluster_spec = json.loads(spec_str)
                except json.JSONDecodeError:
                    cluster_spec = yaml.safe_load(spec_str)
                
                logging.info(f"Creating Dask Kubernetes cluster: {cls.CLUSTER_NAME} with spec")
                logging.info(f"  Namespace: {cls.NAMESPACE}")
                
                cls._cluster = KubeCluster(
                    name=cls.CLUSTER_NAME,
                    namespace=cls.NAMESPACE,
                    custom_cluster_spec=cluster_spec,
                )
                
                # In custom spec mode, scale might be handled by the spec calling 'replicas'.
                # But KubeCluster might wait for 'n_workers' if passed? 
                # The user says "start the cluster only use custom spec".
                # If the spec already has replicas=${WORKER_NUM}, then the cluster will come up with that many workers.
                # We probably don't need to call .scale(n_workers) again immediately, or maybe we do to be sure.
                # But strict interpretation: spec defines it.
                
                # However, if the user didn't put replicas in spec, but used env var for it...
                # The user example has "replicas": "${WORKER_NUM}".
                
            else:
                logging.info(f"Creating Dask Kubernetes cluster: {cls.CLUSTER_NAME}")
                logging.info(f"  Namespace: {cls.NAMESPACE}")
                logging.info(f"  Image: {cls.RAPIDS_IMAGE}")
                logging.info(f"  Workers: {n_workers}")
                
                cls._cluster = KubeCluster(
                    name=cls.CLUSTER_NAME,
                    namespace=cls.NAMESPACE,
                    image=cls.RAPIDS_IMAGE,
                    worker_command="dask_cuda_worker --resources 'GPU=1'",
                    n_workers=0,  # Start with 0, scale after
                )
            
                # Scale to requested workers
                cls._cluster.scale(n_workers)
            
            # Create client
            cls._client = Client(cls._cluster)
            logging.info(f"Dask client connected: {cls._client}")
            
            return cls._client
            
        except ImportError:
            raise ImportError("dask-kubernetes not installed. Install with: pip install dask-kubernetes")
        except Exception as e:
            logging.error(f"Failed to create Dask cluster: {e}")
            raise
    
    @classmethod
    def get_client(cls) -> Optional[Client]:
        """Get existing client if available."""
        return cls._client
    
    @classmethod
    def shutdown(cls):
        """Shutdown cluster and release resources."""
        if cls._client:
            # If it was a cugraph session, might need to destroy comms
            try:
                import cugraph.dask.comms as dask_comms
                dask_comms.comms.destroy()
            except:
                pass
            cls._client.close()
            cls._client = None
        if cls._cluster:
            logging.info("Shutting down dask cluster...")
            cls._cluster.close()
            cls._cluster = None

# Alias for backward compatibility if needed, though it's better to update references
DaskKubeCluster = CuGraphClusterManager

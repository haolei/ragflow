import os
import logging
from dataclasses import dataclass

@dataclass
class CuGraphConfig:
    enabled: bool
    oss_mount_path: str
    gdb_uri: str
    gdb_user: str
    gdb_password: str
    dash_local_enable: bool

def get_config() -> CuGraphConfig:
    return CuGraphConfig(
        enabled=os.getenv("CuGraphEnabled", "").lower() == "true",
        oss_mount_path=os.getenv("OSS_MOUNT_PATH", "/ragflow/data"),
        gdb_uri=os.getenv("GDB_URI", ""),
        gdb_user=os.getenv("GDB_USER", ""),
        gdb_password=os.getenv("GDB_PASSWORD", ""),
        dash_local_enable=os.getenv("DashLocalEnable", "").lower() == "true"
    )

def check_gpu_availability():
    try:
        import pynvml
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        if device_count > 0:
            logging.info(f"GPU Capability Verified: {device_count} devices found.")
            return True
        else:
            logging.warning("No GPU devices found.")
            return False
    except ImportError:
        logging.warning("pynvml not installed, assuming GPU might be available via CUDA drivers.")
        # Fallback check
        try:
            import cupy
            return True
        except ImportError:
            logging.error("CuPy not installed or no CUDA device detected.")
            return False
    except Exception as e:
        logging.error(f"GPU Check failed: {e}")
        return False

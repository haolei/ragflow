#
#  Copyright 2024 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#
"""
Clean stub for Ray remote functions.

This file must NOT have any top-level imports of ragflow/common modules.
All business logic imports are delayed until the function runs on the Worker.
This allows Ray Head (which doesn't have ragflow code) to register the function
without failing on import errors.
"""
import os

RAY_ENABLED = os.environ.get('RAY_ENABLED', '0') == '1'

if RAY_ENABLED:
    import ray

    @ray.remote(resources={"ragflow_worker": 1},num_gpus=float(os.environ.get('RAY_NUM_GPUS', 1)),num_cpus=float(os.environ.get('RAY_NUM_CPUS', 1)))
    def build_chunks_remote(task):
        """
        Remote function stub for building chunks.
        All imports are delayed until this function runs on the Worker.
        """
        # Delayed imports - only executed on Worker which has the full image
        import asyncio
        import logging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
        # --- FIX START: Disable uvloop for this task ---
        # ragflow relies on nest_asyncio, which crashes if uvloop is active.
        # We enforce the standard DefaultEventLoopPolicy before importing ragflow.
        try:
            asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
            logging.info("Successfully set asyncio.DefaultEventLoopPolicy to avoid uvloop conflict.")
        except Exception as e:
            logging.warning(f"Failed to set event loop policy: {e}")
        # --- FIX END ---

        from common import settings

        if settings.STORAGE_IMPL is None:
            settings.init_settings()
            settings.check_and_install_torch()
        from rag.svr.task_executor import do_build_chunks

        def noop_callback(*args, **kwargs):
            pass

        return asyncio.run(do_build_chunks(task, noop_callback))

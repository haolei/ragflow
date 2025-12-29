#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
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
import asyncio
import sys
import types
from types import SimpleNamespace


def test_do_handle_task_graphrag_cugraph_enabled(monkeypatch, tmp_path):
    sys.modules.setdefault("xgboost", types.ModuleType("xgboost"))
    sys.modules.setdefault("pkg_resources", types.ModuleType("pkg_resources"))
    sys.modules.setdefault("umap", types.ModuleType("umap"))
    graspologic_module = types.ModuleType("graspologic")
    graspologic_module.__path__ = []
    graspologic_partition = types.ModuleType("graspologic.partition")
    graspologic_partition.hierarchical_leiden = lambda *_args, **_kwargs: None
    graspologic_module.partition = graspologic_partition
    graspologic_utils = types.ModuleType("graspologic.utils")
    graspologic_utils.largest_connected_component = lambda *_args, **_kwargs: None
    graspologic_module.utils = graspologic_utils
    sys.modules.setdefault("graspologic", graspologic_module)
    sys.modules.setdefault("graspologic.partition", graspologic_partition)
    sys.modules.setdefault("graspologic.utils", graspologic_utils)

    rag_app_module = types.ModuleType("rag.app")
    rag_app_module.__path__ = []
    app_submodules = [
        "laws",
        "paper",
        "presentation",
        "manual",
        "qa",
        "table",
        "book",
        "resume",
        "picture",
        "naive",
        "one",
        "audio",
        "email",
        "tag",
    ]
    for sub in app_submodules:
        sub_mod = types.ModuleType(f"rag.app.{sub}")
        setattr(rag_app_module, sub, sub_mod)
        sys.modules.setdefault(f"rag.app.{sub}", sub_mod)
    sys.modules.setdefault("rag.app", rag_app_module)
    from rag.svr import task_executor
    from graphrag.general import index as graphrag_index
    from graphrag.cugraph import parquet_exporter as parquet_exporter_mod
    from graphrag.cugraph import storage as storage_mod

    monkeypatch.setenv("CuGraphEnabled", "true")

    progress_calls = []

    def fake_set_progress(task_id, from_page=0, to_page=-1, prog=None, msg=""):
        progress_calls.append({"task_id": task_id, "prog": prog, "msg": msg})

    monkeypatch.setattr(task_executor, "set_progress", fake_set_progress)

    monkeypatch.setattr(task_executor, "init_kb", lambda *args, **kwargs: None)
    monkeypatch.setattr(task_executor, "has_canceled", lambda _task_id: False)
    monkeypatch.setattr(graphrag_index, "has_canceled", lambda _task_id: False)

    class FakeLLMBundle:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, texts):
            return [[0.1, 0.2, 0.3]], 0

    monkeypatch.setattr(task_executor, "LLMBundle", FakeLLMBundle)

    status_calls = []

    class FakeDocumentService:
        @staticmethod
        def update_graphrag_status(doc_ids, status):
            status_calls.append((tuple(doc_ids), status))

    monkeypatch.setattr(task_executor, "DocumentService", FakeDocumentService)

    kb_config = {
        "graphrag": {
            "use_graphrag": True,
            "resolution": True,
            "community": True,
            "method": "light",
            "entity_types": ["organization"],
        }
    }
    kb = SimpleNamespace(parser_config=kb_config, id="kb_1")

    class FakeKnowledgebaseService:
        @staticmethod
        def get_by_id(_kb_id):
            return True, kb

    monkeypatch.setattr(task_executor, "KnowledgebaseService", FakeKnowledgebaseService)

    class FakeRetriever:
        def chunk_list(self, doc_id, tenant_id, kb_ids, max_count=10000, fields=None, sort_by_position=True):
            return [
                {"content_with_weight": "chunk one", "doc_id": doc_id},
                {"content_with_weight": "chunk two", "doc_id": doc_id},
            ]

    monkeypatch.setattr(graphrag_index.settings, "retriever", FakeRetriever())
    monkeypatch.setattr(graphrag_index.settings, "OSS_MOUNT_PATH", str(tmp_path), raising=False)

    class FakeLock:
        def __init__(self, *args, **kwargs):
            pass

        async def spin_acquire(self):
            return True

        def release(self):
            return True

    monkeypatch.setattr(graphrag_index, "RedisDistributedLock", FakeLock)

    export_calls = []

    def fake_get_pending_subgraph_path(doc_id, mount_path):
        return str(tmp_path / f"{doc_id}.parquet")

    def fake_export_subgraph_to_parquet(subgraph, export_path):
        export_calls.append((subgraph, export_path))

    monkeypatch.setattr(storage_mod, "get_pending_subgraph_path", fake_get_pending_subgraph_path)
    monkeypatch.setattr(parquet_exporter_mod, "export_subgraph_to_parquet", fake_export_subgraph_to_parquet)

    async def fake_does_graph_contains(*_args, **_kwargs):
        return False

    async def fake_merge_subgraph(*_args, **_kwargs):
        raise AssertionError("merge_subgraph should not run when CuGraphEnabled is true")

    async def fake_resolve_entities(*_args, **_kwargs):
        raise AssertionError("resolve_entities should not run when CuGraphEnabled is true")

    async def fake_extract_community(*_args, **_kwargs):
        raise AssertionError("extract_community should not run when CuGraphEnabled is true")

    monkeypatch.setattr(graphrag_index, "does_graph_contains", fake_does_graph_contains)
    monkeypatch.setattr(graphrag_index, "merge_subgraph", fake_merge_subgraph)
    monkeypatch.setattr(graphrag_index, "resolve_entities", fake_resolve_entities)
    monkeypatch.setattr(graphrag_index, "extract_community", fake_extract_community)
    monkeypatch.setattr(graphrag_index, "tidy_graph", lambda *_args, **_kwargs: None)

    class FakeExtractor:
        def __init__(self, *_args, **_kwargs):
            pass

        async def __call__(self, doc_id, chunks, callback, task_id=""):
            return [
                {
                    "entity_name": f"Entity_{doc_id}",
                    "description": "desc",
                }
            ], []

    monkeypatch.setattr(graphrag_index, "LightKGExt", FakeExtractor)
    monkeypatch.setattr(graphrag_index, "GeneralKGExt", FakeExtractor)

    task = {
        "id": "task_1",
        "task_type": "graphrag",
        "from_page": 0,
        "to_page": 0,
        "tenant_id": "tenant_1",
        "embd_id": "embd_1",
        "language": "en",
        "llm_id": "llm_1",
        "kb_id": "kb_1",
        "doc_id": "doc_root",
        "name": "doc_name",
        "parser_config": {},
        "parser_id": "naive",
        "doc_ids": ["doc_1"],
    }

    asyncio.run(task_executor.do_handle_task(task))

    assert status_calls[0] == (("doc_1",), "processing")
    assert ("doc_1",) in [call[0] for call in status_calls]
    assert any(call[1] == "finished" for call in status_calls)

    assert export_calls, "subgraph export should be triggered"
    assert export_calls[0][1].endswith("doc_1.parquet")

    assert any(call["prog"] == 1.0 for call in progress_calls)

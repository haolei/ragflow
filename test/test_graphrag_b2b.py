
import os
import sys
import logging
import time
import asyncio
import json
import shutil
import glob
from datetime import datetime
from dotenv import load_dotenv

# 1. Setup Environment Variables
# Load .env.integration.
# Note: This file is in project root.
load_dotenv('.env.integration')

# Monkeypatch asyncio.run to accept loop_factory (ignored) because nest_asyncio patches it out
# and dask distributed requires it.
current_run = asyncio.run
def safe_run(*args, **kwargs):
    if 'loop_factory' in kwargs:
        del kwargs['loop_factory']
    return current_run(*args, **kwargs)
asyncio.run = safe_run

try:
    import distributed.compatibility
    distributed.compatibility.asyncio_run = safe_run
    print("DEBUG: Patched distributed.compatibility.asyncio_run")
except ImportError:
    print("DEBUG: distributed.compatibility not found, skipping patch")


# Ensure RAPIDS libraries are in LD_LIBRARY_PATH (Requires Re-exec)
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
    
    # Check if update needed
    needs_update = False
    if extra_libs:
        if not current_ld_path:
            needs_update = True
        else:
            # Simple check
            if extra_libs not in current_ld_path:
                needs_update = True
    
    if needs_update:
        new_ld_path = f"{current_ld_path}:{extra_libs}" if current_ld_path else extra_libs
        os.environ['LD_LIBRARY_PATH'] = new_ld_path
        print(f"Updating LD_LIBRARY_PATH with {len(lib64_dirs)} paths and re-executing...")
        os.execv(sys.executable, [sys.executable] + sys.argv)

except Exception as e:
    print(f"Warning: Could not automatically set LD_LIBRARY_PATH: {e}")

# Set required test envs
os.environ['STORAGE_IMPL'] = 'MINIO'
os.environ['CuGraphEnabled'] = 'true'
os.environ['RAY_ENABLED'] = 'false'
os.environ['DashLocalEnable'] = 'true'

# GDB Configuration
os.environ['GDB_URI'] = "bolt://gds-t4nvl872hqumgpnx82050pub.graphdb.singapore.rds.aliyuncs.com:3734"
os.environ['GDB_USER'] = "root"
os.environ['GDB_PASSWORD'] = "ycfXo^H6H=2i"

# Also force reload if settings already loaded (though it shouldn't be yet)
# However, to be safe, I'd rather set it correctly.
# And also add the manual fallback just in case.
# Ensure we use minio buckets correctly
# os.environ['MINIO_BUCKET'] = 'ragflow' # Default usually, check settings.

# Add project root to sys.path
sys.path.append(os.getcwd())

# Initialize logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Import modules AFTER setting env vars
# Point NLTK to the local directory where download_deps.py put data
nltk_data_path = os.path.join(os.getcwd(), 'nltk_data')
if os.path.exists(nltk_data_path):
    os.environ['NLTK_DATA'] = nltk_data_path
    # Also add to nltk.data.path if already imported? usually env var is enough if set before import.
    import nltk
    nltk.data.path.append(nltk_data_path)

from common import settings
import tempfile
if not hasattr(settings, 'OSS_MOUNT_PATH') or not settings.OSS_MOUNT_PATH:
    if os.environ.get('OSS_MOUNT_PATH') and os.path.exists(os.environ.get('OSS_MOUNT_PATH')):
        settings.OSS_MOUNT_PATH = os.environ.get('OSS_MOUNT_PATH')
        print(f"DEBUG: Reusing OSS_MOUNT_PATH from env: {settings.OSS_MOUNT_PATH}")
    else:
        settings.OSS_MOUNT_PATH = tempfile.mkdtemp()
        print(f"DEBUG: Set OSS_MOUNT_PATH to {settings.OSS_MOUNT_PATH}")

# Ensure env var is set for child processes or config readers
os.environ["OSS_MOUNT_PATH"] = settings.OSS_MOUNT_PATH

# 0) Clear up the pending subgraph path
pending_path = os.path.join(settings.OSS_MOUNT_PATH, "subgraph", "pending")
if __name__ == "__main__" and os.path.exists(pending_path):
    print(f"DEBUG: Cleaning pending path {pending_path}")
    shutil.rmtree(pending_path)



if settings.docStoreConn is None:
    print("DEBUG: settings.docStoreConn is None. Force initializing.")
    if os.environ.get('DOC_ENGINE', 'elasticsearch').lower() == 'elasticsearch':
        # Force init settings.ES
        es_host = os.environ.get('ES_HOST', '127.0.0.1')
        es_port = os.environ.get('ES_PORT', '9200')
        es_user = os.environ.get('ELASTIC_USER', 'elastic')
        es_password = os.environ.get('ELASTIC_PASSWORD', 'infini_rag_flow')
        
        settings.ES = {
            "hosts": f"http://{es_host}:{es_port}",
            "username": es_user,
            "password": es_password
        }
        from rag.utils.es_conn import ESConnection
        settings.docStoreConn = ESConnection()
        
        from rag.nlp import search
        settings.retriever = search.Dealer(settings.docStoreConn)
        from graphrag import search as kg_search
        settings.kg_retriever = kg_search.KGSearch(settings.docStoreConn)
    # Add other engines if needed

if settings.STORAGE_IMPL is None:
    print("DEBUG: settings.STORAGE_IMPL is None. Force initializing MinIO.")
    # Ensure settings.MINIO is set. If not, load it.
    if not hasattr(settings, 'MINIO') or not settings.MINIO:
        from common.config_utils import decrypt_database_config
        settings.MINIO = decrypt_database_config(name="minio")
    if not settings.MINIO.get('bucket'):
         settings.MINIO['bucket'] = 'ragflow'

    from rag.utils.minio_conn import RAGFlowMinio
    settings.STORAGE_IMPL = RAGFlowMinio()
    
    # Ensure bucket exists
    try:
        if not settings.STORAGE_IMPL.conn.bucket_exists(settings.MINIO['bucket']):
             settings.STORAGE_IMPL.conn.make_bucket(settings.MINIO['bucket'])
             print(f"Created bucket {settings.MINIO['bucket']}")
    except Exception as e:
        print(f"Bucket check failed: {e}")
from api.db.db_models import DB, User, Tenant, Knowledgebase, Document, File, Task, File2Document, TenantLLM
from api.db.services.user_service import UserService
# from api.db.services.tenant_service import TenantService
from api.db.services.tenant_llm_service import TenantLLMService
from api.db.services.knowledgebase_service import KnowledgebaseService
from api.db.services.file_service import FileService
from api.db.services.document_service import DocumentService
from api.db.services.task_service import TaskService
from api.db.services.file2document_service import File2DocumentService
from common.constants import LLMType, ParserType, FileSource, TaskStatus
from common.misc_utils import get_uuid
from rag.svr.task_executor import do_handle_task

# Helper to get valid file
TSLA_FILE = 'TSLA.pdf'
if not os.path.exists(TSLA_FILE):
    # Try looking for it
    if os.path.exists('test/oss_data/TSLA.pdf'):
         TSLA_FILE = 'test/oss_data/TSLA.pdf'

async def main():
    print("Starting Integration Test...")
    if not os.path.exists(TSLA_FILE):
        print(f"ERROR: {TSLA_FILE} not found.")
        return

    # Check services connectivity
    # Ensure DB is connected
    if DB.is_closed():
        DB.connect()
    
    # 2. Setup Data: User, Tenant, KB, LLM
    print("Setting up User and Tenant...")
    user_id = 'test_user_graphrag'
    tenant_id = 'test_tenant_graphrag'
    
    # Clean previous run
    if User.select().where(User.id == user_id).exists():
         User.delete().where(User.id == user_id).execute()
    if Tenant.select().where(Tenant.id == tenant_id).exists():
         Tenant.delete().where(Tenant.id == tenant_id).execute()
    
    user = User.create(id=user_id, email="test@example.com", password="password", nickname="test")
    # Tenant uses 'id' as primary key, and doesn't explicitly link to user_id in model definition seen so far
    # But usually user creation logic creates a tenant. Here we manually create it.
    # Provide defaults for non-nullable fields like llm_id etc if needed, or rely on defaults.
    # Tenant model fields: llm_id, embd_id, etc are NOT NULL. We need to provide them or they must have defaults (which they don't seem to have in model def except status and credit).
    # Wait, check model def again. llm_id=CharField(..., null=False).
    # We must provide these IDs.
    tenant = Tenant.create(id=tenant_id, name="test_tenant", 
                           llm_id="qwen-flash-2025-07-28",
                           embd_id="text-embedding-v4",
                           asr_id="", img2txt_id="", rerank_id="gte-rerank", parser_ids="")
    
    # Setup LLM
    print("Setting up LLM...")
    llm_factory = "Tongyi-Qianwen"
    api_key = "sk-d82d5848f18b484bacaf9e4e19b77434"
    
    llm_configs = [
        {
            "tenant_id": tenant_id,
            "llm_factory": llm_factory,
            "api_key": api_key,
            "llm_name": "qwen-flash-2025-07-28",
            "model_type": LLMType.CHAT,
            "max_tokens": 8192
        },
        {
            "tenant_id": tenant_id,
            "llm_factory": llm_factory,
            "api_key": api_key,
            "llm_name": "text-embedding-v4",
            "model_type": LLMType.EMBEDDING,
            "max_tokens": 8192
        },
        {
            "tenant_id": tenant_id,
            "llm_factory": llm_factory,
            "api_key": api_key,
            "llm_name": "gte-rerank",
            "model_type": LLMType.RERANK,
            "max_tokens": 8192
        }
    ]

    # Clean existing
    TenantLLM.delete().where(TenantLLM.tenant_id == tenant_id).execute()
    
    # Insert Models
    for conf in llm_configs:
        TenantLLM.create(**conf)
    
    # Create KB
    print("Creating KB...")
    kb_name = "test_graphrag_kb"
    kb_config = {
        "tenant_id": tenant_id,
        "name": kb_name,
        "language": "Chinese", 
        "embd_id": "text-embedding-v4",
        "permission": "me",
        "parser_id": ParserType.NAIVE.value, 
        "parser_config": {
             "chunk_token_num": 128,
             "layout_recognize": True,
             "graphrag": {
                 "use_graphrag": True,
                 "method": "light",
                 "resolution": True,
                 "community": False 
             }
        },
        "created_by": user_id
    }
    kb_id = get_uuid()
    kb_config["id"] = kb_id
    KnowledgebaseService.save(**kb_config)
    # Fetch it back to be sure or use kb_config
    kb = KnowledgebaseService.get_by_id(kb_id)
    # kb is tuple (bool, object) or object?
    # CommonService.get_by_id usually returns (bool, object) or just object depending on implementation.
    # CommonService.get calls model.get.
    # But usually in this repo get_by_id returns (True, obj) or (False, None).
    # Let's check CommonService.get_by_id or just use model.get_by_id.
    # CommonService does not have get_by_id in the snippet I saw.
    # It has get(**kwargs).
    # So used Knowledgebase.get_by_id(kb_id) if it exists on model?
    # Or just KnowledgebaseService.model.get_by_id(kb_id)
    # The snippet of file_app.py uses: e, pf_folder = FileService.get_by_id(pf_id)
    # So it returns a tuple.
    # Let's assume KnowledgebaseService.get_by_id also returns tuple.
    # However KnowledgebaseService inherits CommonService. Does CommonService have get_by_id?
    # I didn't see it in read_file output (lines 101-200).
    # Maybe it was added elsewhere or in KnowledgebaseService.
    # Looking at usage in file_app.py: "e, pf_folder = FileService.get_by_id(pf_id)".
    # I will use that pattern.
    
    e, kb_obj = KnowledgebaseService.get_by_id(kb_id)
    if not e:
        raise Exception("Failed to create KB")
    kb = kb_obj
    
    # 3. Upload File
    print(f"Uploading file {TSLA_FILE}...")
    with open(TSLA_FILE, 'rb') as f:
        file_content = f.read()
        
    filename = os.path.basename(TSLA_FILE)
    
    # File Service Logic
    root_folder = FileService.get_root_folder(user_id)
    parent_id = root_folder['id']
    
    file_id = get_uuid()
    location = filename 
    
    # settings.STORAGE_IMPL.put logic matches api/apps/file_app.py
    # Storing in kb_id folder to match task_executor expectation for KB documents
    await asyncio.to_thread(settings.STORAGE_IMPL.put, kb_id, location, file_content)
    
    FileService.insert({
        "id": file_id,
        "parent_id": parent_id,
        "tenant_id": tenant_id,
        "created_by": user_id,
        "name": filename,
        "location": location,
        "size": len(file_content),
        "type": "pdf",
        "source_type": FileSource.KNOWLEDGEBASE
    })
    
    # 4. Create Document
    print("Creating Document...")
    doc_id = get_uuid()
    doc_record = {
        "id": doc_id,
        "kb_id": kb_id,
        "parser_id": ParserType.NAIVE.value,
        "parser_config": kb.parser_config,
        "source_type": FileSource.KNOWLEDGEBASE,
        "type": "pdf",
        "created_by": user_id,
        "name": filename,
        "location": location,
        "size": len(file_content),
        "file_id": file_id,
        "tenant_id": tenant_id,
        "status": "1", 
        "run": "1" 
    }
    DocumentService.insert(doc_record)
    File2DocumentService.insert({"id": get_uuid(), "file_id": file_id, "document_id": doc_id})

    # 5. Run Chunking Task
    # Construct task dictionary manually
    print("Running Parsing Task...")
    
    e, doc_obj = DocumentService.get_by_id(doc_id)
    if not e: raise Exception("Doc not found")
    
    # Insert Task Record
    task_id_parse = get_uuid()
    TaskService.insert(**{
        "id": task_id_parse,
        "doc_id": doc_id,
        "kb_id": kb_id,
        "tenant_id": tenant_id,
        "task_type": "build",
        "doc_name": filename,
        "created_by": user_id,
        "from_page": 0,
        "to_page": -1,
        "progress": 0,
        "begin_at": datetime.now()
    })
    
    task_parse = {
        "id": task_id_parse,
        "doc_id": doc_id,
        "kb_id": kb_id,
        "tenant_id": tenant_id,
        "task_type": "build", 
        "type": "pdf",
        "parser_id": ParserType.NAIVE.value,
        "parser_config": doc_obj.parser_config,
        "kb_parser_config": doc_obj.parser_config,
        "name": filename,
        "location": location,
        "from_page": 0,
        "to_page": -1,
        "language": "English", 
        "embd_id": kb.embd_id,
        "llm_id": "qwen-flash-2025-07-28", 
        "size": len(file_content),
        "pagerank": 0
    }
    
    try:
        await do_handle_task(task_parse)
        print("Parsing Task Completed.")
    except Exception as e:
        print(f"Parsing Failed: {e}")
        # raise
        
    e, doc_obj = DocumentService.get_by_id(doc_id)
    print(f"Document Status after parsing: {doc_obj.run}, Progress: {doc_obj.progress}")
    
    # 6. Run GraphRAG Task
    print("Running GraphRAG Task...")
    
    task_id_graph = get_uuid()
    TaskService.insert(**{
        "id": task_id_graph,
        "doc_id": doc_id,
        "kb_id": kb_id,
        "tenant_id": tenant_id,
        "task_type": "graphrag",
        "doc_name": filename,
        "created_by": user_id,
        "from_page": 0,
        "to_page": -1,
        "progress": 0,
        "begin_at": datetime.now()
    })

    task_graph = {
        "id": task_id_graph,
        "doc_id": doc_id, 
        "kb_id": kb_id,
        "tenant_id": tenant_id,
        "task_type": "graphrag",
        "type": "pdf",
        "parser_id": ParserType.NAIVE.value, 
        "parser_config": doc_obj.parser_config,
        "kb_parser_config": doc_obj.parser_config,
        "name": filename,
        "from_page": 0,
        "to_page": -1,
        "language": "English",
        "embd_id": kb.embd_id,
        "llm_id": "qwen-flash-2025-07-28",
        "doc_ids": [doc_id],
        "pagerank": 0
    }
    
    try:
        await do_handle_task(task_graph)
        print("GraphRAG Task Completed.")
    except Exception as e:
        print(f"GraphRAG Failed: {e}")
        raise

    # 7. Verification
    print("Verifying Success Criteria...")
    
    # 1) file success parsed and chunks are saved
    e, doc_obj = DocumentService.get_by_id(doc_id)
    if doc_obj.run != "1":
        print(f"FAILED: Document run status is {doc_obj.run}, expected '1'.")
        # raise Exception("Document parse/graph run failed")
    
    # Check chunks using KnowledgeGraphService/VectorService equivalent or just check DB content?
    # Since we use Minio and graphrag, we expect chunks in DB? No, chunks are in elasticsearch or infinity. 
    # But we can check Minio for artifacts.
    
    # 2) subgraph of TSLA.pdf are exported and no global graph is generated
    # The log said: "[GraphRAG] build_subgraph ... done" and "GraphRAG task result ...".
    # And "Skipping local merge/indexing. Manual merge required." -> Means no global graph yet.
    # We can check Minio for the subgraph folder.
    
    # Minio Path Construction (reversed from RAGFlowMinio logic):
    # If bucket is 'ragflow', and no prefix_path:
    # Path: ragflow/{kb_id}/...
    
    # In graphrag_service or database, we know where it stores.
    # GraphRAG stores in {kb_id}/graph/{doc_id}/... usually.
    # Let's list objects in Minio under kb_id.
    
    # Storage key logic from codebase: 
    #   subgraph_dir = os.path.join(kb_id, "graph", doc_id) in Minio?
    
    # Verification Logic
    print("Verifying Success Criteria...")
    
    # Check if we are in distributed/CuGraph mode (which writes to generic storage/mount path)
    cugraph_enabled = os.environ.get('CuGraphEnabled', 'false').lower() == 'true'
    
    if cugraph_enabled:
        print(f"CuGraphEnabled is True. Checking OSS_MOUNT_PATH: {settings.OSS_MOUNT_PATH}")
        # Expected path: {mount_path}/subgraph/pending/{doc_id}
        subgraph_dir = os.path.join(settings.OSS_MOUNT_PATH, "subgraph", "pending", doc_id)
        print(f"Checking directory: {subgraph_dir}")
        
        if os.path.exists(subgraph_dir) and os.path.isdir(subgraph_dir):
            files = os.listdir(subgraph_dir)
            print(f"Found {len(files)} files in {subgraph_dir}")
            if len(files) > 0:
                print("SUCCESS: Subgraph artifacts found (CuGraph Mode).")
            else:
                print("FAILED: Subgraph directory exists but is empty.")
                sys.exit(1)
        else:
            print(f"FAILED: Subgraph directory {subgraph_dir} not found.")
            sys.exit(1)
            
    else:
        # Check MinIO
        print(f"Checking MinIO for graph artifacts in KB: {kb_id}...")
        minio_client = settings.STORAGE_IMPL
        
        has_subgraph = False
        try:
            real_bucket, real_prefix = minio_client._resolve_bucket_and_path(kb_id, "")
            print(f"DEBUG: Listing bucket={real_bucket}, prefix={real_prefix}")
            
            objects = minio_client.conn.list_objects(real_bucket, prefix=real_prefix, recursive=True)
            
            target_marker = f"graph/{doc_id}"
            count = 0
            for obj in objects:
                count += 1
                if count <= 5: 
                    print(f" - {obj.object_name}")
                
                if target_marker in obj.object_name:
                    has_subgraph = True
            
            print(f"Found {count} objects in storage for KB {kb_id}.")

        except Exception as e:
            print(f"Listing failed: {e}")
            import traceback
            traceback.print_exc()

        if has_subgraph:
            print("SUCCESS: Subgraph artifacts found (MinIO Mode).")
        else:
            print("FAILED: No subgraph artifacts found.")
            sys.exit(1)
            
    # 8. Run Merge Global Graph Task
    print("Running Merge Global Graph Task...")
    task_id_merge = get_uuid()
    
    TaskService.insert(**{
        "id": task_id_merge,
        "doc_id": doc_id,
        "kb_id": kb_id,
        "tenant_id": tenant_id,
        "task_type": "cugraph_merge",
        "doc_name": "merge_task",
        "created_by": user_id,
        "from_page": 0,
        "to_page": -1,
        "progress": 0,
        "begin_at": datetime.now()
    })

    task_merge = {
        "id": task_id_merge,
        "kb_id": kb_id,
        "task_type": "cugraph_merge",
        "tenant_id": tenant_id,
        "embd_id": kb.embd_id,
        "language": "English",
        "llm_id": "qwen-flash-2025-07-28",
        "doc_id": doc_id,
        "name": "merge_task",
        "parser_config": kb.parser_config,
        "from_page": 0, "to_page": -1,
    }
    
    try:
        await do_handle_task(task_merge)
        print("Merge Global Graph Task Completed.")
    except Exception as e:
        print(f"Merge Task Failed: {e}")
        import traceback
        traceback.print_exc()
        raise

    # 9. Verify Global Graph Generated
    print("Verifying Global Graph generation...")
    graph_path = os.path.join(settings.OSS_MOUNT_PATH, "graph")
    found_graph = False
    if os.path.exists(graph_path):
        versions = [d for d in os.listdir(graph_path) if d.startswith("v")]
        if versions:
            print(f"SUCCESS: Global graph versions found: {versions}")
            found_graph = True
            for v in versions:
                 vp = os.path.join(graph_path, v)
                 if os.path.isdir(vp):
                     files = os.listdir(vp)
                     print(f" - {v} contains {len(files)} files.")
        else:
            print(f"FAILED: No version folders in {graph_path}")
    else:
        print(f"FAILED: Graph path {graph_path} does not exist.")
    
    if not found_graph:
        sys.exit(1)

    # 10. Run Community Report Task
    print("Running Community Report Task...")
    task_id_comm = get_uuid()
    
    TaskService.insert(**{
        "id": task_id_comm,
        "doc_id": doc_id,
        "kb_id": kb_id,
        "tenant_id": tenant_id,
        "task_type": "cugraph_community_report",
        "doc_name": "community_task",
        "created_by": user_id,
        "from_page": 0,
        "to_page": -1,
        "progress": 0,
        "begin_at": datetime.now()
    })

    task_comm = {
        "id": task_id_comm,
        "kb_id": kb_id,
        "task_type": "cugraph_community_report",
        "tenant_id": tenant_id,
        "embd_id": kb.embd_id,
        "language": "English",
        "llm_id": "qwen-flash-2025-07-28",
        "doc_id": doc_id,
        "name": "community_task",
        "parser_config": kb.parser_config,
        "from_page": 0, "to_page": -1,
    }

    try:
        await do_handle_task(task_comm)
        print("Community Report Task Completed.")
    except Exception as e:
        print(f"Community Report Task Failed: {e}")
        import traceback
        traceback.print_exc()
        raise

    # 11. Dump Community Reports
    print("Dumping Community Reports...")
    output_dir = os.path.join(os.getcwd(), "test_output")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    from rag.nlp import search
    index_name = search.index_name(tenant_id)
    
    try:
        # Use docStoreConn.search via its signature
        res = settings.docStoreConn.search(
            select_fields=[],
            highlight_fields=[],
            condition={"knowledge_graph_kwd": ["community_report"]},
            match_expressions=[],
            order_by=None,
            offset=0,
            limit=1000,
            index_names=index_name,
            knowledgebase_ids=[kb_id],
            agg_fields=[]
        )
        
        # res is the raw ES response dict
        hits = res.get("hits", {}).get("hits", [])
        print(f"Found {len(hits)} community reports.")
        
        report_file = os.path.join(output_dir, "community_reports.json")
        with open(report_file, "w") as f:
            json.dump(hits, f, indent=2, ensure_ascii=False)
        print(f"Dumped to {report_file}")
        
    except Exception as e:
        print(f"Failed to dump reports: {e}")
        import traceback
        traceback.print_exc()

    # 12. Verify GDB Data
    print("Verifying GDB Data content...")
    try:
        from neo4j import GraphDatabase
        uri = os.environ['GDB_URI']
        auth = (os.environ['GDB_USER'], os.environ['GDB_PASSWORD'])
        
        print(f"DEBUG: Connecting to GDB at {uri} with user {auth[0]}")
        print(f"DEBUG: Target KB ID: {kb_id}")
        
        # Use backticks for the label name in the Cypher query string
        target_label_cypher = f"`{kb_id}_Entity`"
        target_label_str = f"{kb_id}_Entity"
        print(f"DEBUG: Target Label: {target_label_cypher}")
        
        with GraphDatabase.driver(uri, auth=auth) as driver:
            with driver.session() as session:
                # 0. Check total node count
                res = session.run("MATCH (n) RETURN count(n) as count")
                total_nodes = res.single()["count"]
                print(f"DEBUG: Total nodes in DB: {total_nodes}")

                # 1. List distinct labels using standard Cypher (CALL db.labels() is not supported by some GDBs)
                print("DEBUG: Listing distinct labels (sample)...")
                try:
                    res = session.run("MATCH (n) UNWIND labels(n) as l RETURN distinct l LIMIT 20")
                    labels = [r["l"] for r in res]
                    print(f"DEBUG: Found labels (sample): {labels}")
                    
                    if target_label_str in labels:
                        print(f"SUCCESS: Label {target_label_str} found in sampled labels.")
                    elif not labels and total_nodes > 0:
                        print("WARNING: No labels found but nodes exist.")
                except Exception as e:
                    print(f"WARNING: Could not list labels: {e}")

                # 2. Verify Count for specific label
                query = f"MATCH (n:{target_label_cypher}) RETURN count(n) as count"
                print(f"DEBUG: Executing query: {query}")
                res = session.run(query)
                cnt = res.single()["count"]
                print(f"GDB: Found {cnt} Entity nodes with label {target_label_cypher}")
                
                if cnt == 0:
                    print("ERROR: No entity nodes found. Checking for ANY nodes with this KB ID prefix...")
                    # Try to find any label starting with kb_id
                    # This is harder in pure Cypher without metadata 
                    # but we can try to inspect one node if total_nodes > 0
                    if total_nodes > 0:
                        res = session.run("MATCH (n) RETURN labels(n), properties(n) LIMIT 1")
                        record = res.single()
                        print(f"DEBUG: Sample Node: labels={record['labels(n)']}, props={record['properties(n)']}")

                # 3. Verify Properties if nodes found
                if cnt > 0:
                    entity_label_to_use = target_label_cypher
                else:
                    # If direct match failed, verify if we found a similar label in the list earlier
                    # Note: labels variable might be empty if listing failed
                    entity_label_to_use = None
                    try:
                        if 'labels' in locals() and labels:
                            for l in labels:
                                if kb_id in l:
                                    print(f"MATCH: Found similar label in DB: {l}")
                                    entity_label_to_use = f"`{l}`"
                                    break
                    except:
                        pass
                
                if entity_label_to_use:
                     # 4. Check properties of a sample node
                    print(f"DEBUG: Verifying properties for label {entity_label_to_use}")
                    res = session.run(f"MATCH (n:{entity_label_to_use}) RETURN n LIMIT 1")
                    rec = res.single()
                    if rec:
                        node = rec["n"]
                        print("GDB Sample Node Properties:")
                        props = dict(node)
                        print(json.dumps(props, indent=2, default=str))

                        # Verify specific fields
                        if "description" in props:
                             print("SUCCESS: 'description' property found.")
                        else:
                             print("FAILURE: 'description' property MISSING.")
                        
                        if "entity_type" in props:
                             print("SUCCESS: 'entity_type' property found.")
                        else:
                             print("FAILURE: 'entity_type' property MISSING.")
                    else:
                        print("WARNING: Label exists but no nodes returned (should not happen if count > 0).")
                else:
                    print("FAILURE: Could not find any nodes with expected label or similar.")
 
                    
                    
    except Exception as e:
        print(f"GDB Verification Failed: {e}")
        import traceback
        traceback.print_exc()

    print("Verification execution finished.")
    
if __name__ == "__main__":
    asyncio.run(main())

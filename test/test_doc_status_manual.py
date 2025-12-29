import sys
import os
import unittest
from datetime import datetime
from peewee import SqliteDatabase, Model, CharField, DateTimeField

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

# 1. Setup Test DB
import tempfile
temp_db_file = tempfile.NamedTemporaryFile(delete=False).name
test_db = SqliteDatabase(temp_db_file)

# 2. Patch DB in api.db.db_models BEFORE importing DocumentService
import api.db.db_models

# Mock the lock method which is not present in SqliteDatabase but used in decorators
def dummy_lock(name, timeout=10):
    class DummyContext:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def __call__(self, func): return func
    return DummyContext()

# Patch the global DB object
# We need to preserve the original DB class structure if possible, 
# but replacing it with test_db (SqliteDatabase) is easier for Peewee compatibility.
# We inject the missing 'lock' method.
test_db.lock = dummy_lock

# Replace the DB object in the module
api.db.db_models.DB = test_db

# Also patch DataBaseModel.Meta.database to point to test_db
api.db.db_models.DataBaseModel._meta.database = test_db

# 3. Now import DocumentService (it will import the patched DB from db_models)
from api.db.db_models import Document
from api.db.services.document_service import DocumentService

class TestDocumentStatus(unittest.TestCase):
    def setUp(self):
        # Initialize test DB
        if not test_db.is_closed():
            test_db.close()
        test_db.connect()
        
        # Determine actual model from DocumentService to be safe
        self.DocumentModel = Document
        # Bind the model to the test database
        test_db.bind([self.DocumentModel])
        
        test_db.create_tables([self.DocumentModel])
        
        # Create dummy documents
        self.kb_id = "kb1"
        self.defaults = {
            "thumbnail": None,
            "parser_id": "parser1",
            "parser_config": {},
            "source_type": "local",
            "type": "txt",
            "created_by": "user1",
            "size": 100,
            "token_num": 10,
            "chunk_num": 1,
            "progress": 0.0,
            "process_duration": 0.0,
            "suffix": "txt"
        }
        
        self.doc1 = Document.create(id="doc1", kb_id=self.kb_id, name="doc1", graphrag_status=None, **self.defaults)
        self.doc2 = Document.create(id="doc2", kb_id=self.kb_id, name="doc2", graphrag_status="finished", graphrag_processed_at=datetime.now(), **self.defaults)
        self.doc3 = Document.create(id="doc3", kb_id=self.kb_id, name="doc3", graphrag_status="failed", **self.defaults)
        self.doc4 = Document.create(id="doc4", kb_id=self.kb_id, name="doc4", raptor_status=None, **self.defaults)

    def tearDown(self):
        test_db.drop_tables([Document])
        test_db.close()

    def test_get_docs_for_graphrag(self):
        # Test default (only unprocessed or failed)
        docs = DocumentService.get_docs_for_graphrag(self.kb_id)
        doc_ids = sorted([d['id'] for d in docs])
        self.assertEqual(doc_ids, ['doc1', 'doc3', 'doc4']) # doc2 is finished, doc4 is null

        # Test force=True
        docs = DocumentService.get_docs_for_graphrag(self.kb_id, force=True)
        doc_ids = sorted([d['id'] for d in docs])
        self.assertEqual(doc_ids, ['doc1', 'doc2', 'doc3', 'doc4'])
        
        # Test doc_ids filter
        docs = DocumentService.get_docs_for_graphrag(self.kb_id, doc_ids=['doc2'], force=True)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]['id'], 'doc2')

    def test_update_graphrag_status(self):
        DocumentService.update_graphrag_status(['doc1'], 'processing')
        d1 = Document.get_by_id('doc1')
        self.assertEqual(d1.graphrag_status, 'processing')
        
        DocumentService.update_graphrag_status(['doc1'], 'finished')
        d1 = Document.get_by_id('doc1')
        self.assertEqual(d1.graphrag_status, 'finished')
        self.assertIsNotNone(d1.graphrag_processed_at)

    def test_get_docs_for_raptor(self):
        # Test default
        docs = DocumentService.get_docs_for_raptor(self.kb_id)
        doc_ids = sorted([d['id'] for d in docs])
        # All docs have raptor_status=None by default except explicitly set ones
        # doc1, doc2, doc3, doc4 all have raptor_status=None (default)
        self.assertEqual(len(docs), 4)

        # Update doc4 to finished
        DocumentService.update_raptor_status(['doc4'], 'finished')
        
        docs = DocumentService.get_docs_for_raptor(self.kb_id)
        doc_ids = sorted([d['id'] for d in docs])
        self.assertEqual(doc_ids, ['doc1', 'doc2', 'doc3'])
        
        docs = DocumentService.get_docs_for_raptor(self.kb_id, force=True)
        self.assertEqual(len(docs), 4)

if __name__ == '__main__':
    unittest.main()

import requests
import json
import argparse
import sys
import time

def get_failed_documents(base_url, token, kb_id, cookie=None):
    """
    Retrieves a list of failed documents (run_status='4') from the specific knowledge base.
    """
    url = f"{base_url}/v1/document/list?kb_id={kb_id}"
    headers = {
        "Authorization": token,  # Include 'Bearer ' prefix in the token string if needed, or assume it's passed correctly
        "Content-Type": "application/json"
    }
    if cookie:
        headers["Cookie"] = cookie
    
    # run_status '4' means FAIL
    payload = {
        "kb_id": kb_id,
        "page": 1,
        "page_size": 10, # Retrieve enough documents
        "run_status": ["4"], 
        "return_empty_metadata": True
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()
        
        if data.get("code") != 0:
            print(f"Error fetching documents: {data.get('message')}")
            return []
            
        docs = data.get("data", {}).get("docs", [])
        return [doc["id"] for doc in docs]
        
    except requests.exceptions.RequestException as e:
        print(f"HTTP Request failed: {e}")
        return []

def retry_documents(base_url, token, doc_ids, cookie=None):
    """
    Retries the specified documents by setting their status to RUNNING (run='1').
    """
    if not doc_ids:
        print("No documents to retry.")
        return

    url = f"{base_url}/v1/document/run"
    headers = {
        "Authorization": token,
        "Content-Type": "application/json"
    }
    if cookie:
        headers["Cookie"] = cookie
    
    # run '1' means RUNNING
    payload = {
        "doc_ids": doc_ids,
        "run": "1" 
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        
        if result.get("code") == 0:
            print(f"Successfully triggered retry for {len(doc_ids)} documents.")
        else:
            print(f"Failed to trigger retry: {result.get('message')}")
            
    except requests.exceptions.RequestException as e:
        print(f"HTTP Request failed: {e}")

def main():
    parser = argparse.ArgumentParser(description="Retry failed documents in RagFlow.")
    parser.add_argument("--url", default="http://127.0.0.1:9380", help="Base URL of the RagFlow API")
    parser.add_argument("--token", required=True, help="Authorization Token (e.g., 'Bearer <api_key>')")
    parser.add_argument("--kb_id", required=True, help="Knowledge Base ID")
    parser.add_argument("--cookie", help="Cookie header string (e.g. 'session=...; route=...')")
    
    args = parser.parse_args()
    
    print(f"Fetching failed documents for KB: {args.kb_id}...")
    failed_doc_ids = get_failed_documents(args.url, args.token, args.kb_id, args.cookie)
    # failed_doc_ids = []
    
    # failed_doc_ids.extend(["444b5546fc4a11f08f146b62b9ed3138", "85c05716fc4e11f08f146b62b9ed3138","ba9862f8fc7b11f08f146b62b9ed3138"])
    if failed_doc_ids:
        print(f"Found {len(failed_doc_ids)} failed documents.")
        print(failed_doc_ids)
        confirm = input("Do you want to retry all of them? (y/n): ")
        if confirm.lower() == 'y':
            for i, doc_id in enumerate(failed_doc_ids):
                print(f"Processing {i+1}/{len(failed_doc_ids)}: {doc_id}")
                retry_documents(args.url, args.token, [doc_id], args.cookie)
                time.sleep(0.1)
        else:
            print("Operation cancelled.")
    else:
        print("No failed documents found.")
    # retry_documents(args.url, args.token, ["29afc318fc4811f08f146b62b9ed3138"], args.cookie)

if __name__ == "__main__":
    main()

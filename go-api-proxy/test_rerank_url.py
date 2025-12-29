import httpx
orig_send = httpx.Client.send
def patched_send(self, request, **kwargs):
    print("REQUEST_URL:", request.url)
    print("REQUEST_METHOD:", request.method)
    content = request.content.decode() if request.content else ""
    print("REQUEST_BODY:", content[:500])
    return orig_send(self, request, **kwargs)
httpx.Client.send = patched_send

import dashscope, pymysql
dashscope.base_http_api_url = "https://dashscope-intl.aliyuncs.com/api/v1"
conn = pymysql.connect(host="127.0.0.1", port=3306, user="root", password="passme", database="ragflow")
cursor = conn.cursor(pymysql.cursors.DictCursor)
cursor.execute("SELECT api_key FROM tenant_llm WHERE llm_name=%s LIMIT 1", ("qwen3-rerank",))
row = cursor.fetchone()
conn.close()

resp = dashscope.TextReRank.call(
    api_key=row["api_key"],
    model="qwen3-rerank",
    query="test",
    documents=["hello"],
    top_n=1,
    return_documents=False
)
print("Response_status:", resp.status_code)

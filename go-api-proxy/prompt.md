goal:
create a new golang project in go-api-proxy ,  this project is a golang http server which act as alternative to specific api serivce endpoints for better performance.
 the following api should be re-implement in golang project:
1)   endpoint /ask in conversaction_app.py  ,     no login check required
2)   endpoint /retrieval in doc.py, no token  check required

steps of implement:
1) read original python version implentation, understand the calltrace of configuration, service, database, LLM
2) implement the golang version of the entire logic include http api,  related service function configuration, database/elastic search/redis  and llm code.  the implementation should exact aligned with python version
3) write unittest to make all test pass

additional requirements:
well structured folder in go-api-proxy  directory
docker file
necessary connection pool of elastic search/mysql/redis
best proctice fo golang http server performance 

task:  continue modify the golang version to aligned with python version and the integration tests passed

integration tests: 
integration test using real online database(ES, mysql dump, redis) for go-api-proxy to test the retrievalHandler and askHandler, NO MOCK AT ALL

1) in integration test, call golang version retrievalHandler then call python version,  make sure the chunk retrieved has 90% overlap between the two results. (use rerank_id="qwen3-rerank", toc_enhance=true)
2) in integration test, call golang version askHandler output the result to console, do not visit python version, make sure the function works.

Parameters:

use "Techtronic Industries Competitive Landscape" as question for retrieval and ask
Python Ragflow Host:  http://ragflow.opensocial.co
api key: ragflow-1SPBwpvIeNKhBVSCUnTJycCuoKFxs6uCTfMfF5K9Wh8
detail document of python retrieval function:  http://ragflow.opensocial.co/user-setting/api#retrieve-chunks
tenant_id: 512e353ed99611f0bd4f52d310d28f13
knowledgebase_id: d95bcf0cdfd611f088c100163e12d14c
search_id: b4b41064fe5911f0a10fd55981fdd58f
we should use production database config https://dashscope-intl.aliyuncs.com/compatible-mode/v1 to update dataase for local testing
others database connection variables are in .env file

Steps:
1) launch mysql8 docker with user "root" and password "passme", create database "ragflow", import sql from file "db_dump.sql" to  database "ragflow".
2) the ES connection info is in .env, DO NOT launch ES docker, 
2) test connection for local redis localhost:6379, use local redis, DO NOT lanch redis docker
2) populate .env for environment variables
3) implement and run integration test with .env variables

Cautions:
DO NOT modify .env file 
NO mocking at any situation, when you encounter a block, ask me to help, do not mock by yourself


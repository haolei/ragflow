# Go API Proxy Docker Build

This directory contains the Dockerfile for building the Go API Proxy container with all required NLP resources.

## Building the Container

From the RAGFlow root directory:

```bash
docker build -f go-api-proxy/Dockerfile -t ragflow-go-api-proxy:latest .
```

The build uses a multi-stage approach:

1. **data-builder stage**: Downloads NLTK data (wordnet, punkt) and HUQIE dictionary
2. **builder stage**: Compiles the Go binary with optimizations
3. **runtime stage**: Creates minimal Alpine-based image with binary and NLP resources

## Required Resources

The container includes:

- **NLTK Data** (`/app/nltk_data/`):
  - wordnet - for synonym expansion
  - punkt, punkt_tab - for sentence tokenization

- **HUQIE Dictionary** (`/app/huqie.txt`):
  - 555K+ Chinese word entries with frequency and POS tags
  - Used for Chinese text segmentation

- **NER Data** (`/app/rag/res/ner.json`):
  - Named Entity Recognition database (10K+ entries)

- **Synonyms** (`/app/rag/res/synonym.json`):
  - Synonym mappings for query expansion

- **Tiktoken** (`/app/cl100k_base.tiktoken`):
  - OpenAI tokenizer for token counting

## Running the Container

```bash
docker run -d \
  --name go-api-proxy \
  -p 8080:8080 \
  -e MYSQL_HOST=mysql \
  -e REDIS_HOST=redis \
  -e ES_HOST=elasticsearch \
  --env-file .env \
  ragflow-go-api-proxy:latest
```

## Environment Variables

Required:
- `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DB`
- `REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD`, `REDIS_DB`
- `ES_HOST`, `ES_PORT`, `ES_USER`, `ES_PASSWORD`

Optional (with defaults):
- `GO_API_PORT=8080`
- `NLTK_DATA=/app/nltk_data`
- `HUQIE_PATH=/app/huqie.txt`
- `NER_JSON_PATH=/app/rag/res/ner.json`
- `SYNONYM_JSON_PATH=/app/rag/res/synonym.json`

## Health Check

The container includes a health check endpoint at `/health` that runs every 30s.

## Build Arguments

- `BUILD_VERSION`: Version tag (default: dev)
- `BUILD_COMMIT`: Git commit hash
- `BUILD_DATE`: Build timestamp
- `TARGETARCH`: Target architecture (amd64, arm64)

Example with build args:

```bash
docker build \
  -f go-api-proxy/Dockerfile \
  --build-arg BUILD_VERSION=v1.0.0 \
  --build-arg BUILD_COMMIT=$(git rev-parse HEAD) \
  --build-arg BUILD_DATE=$(date -u +"%Y-%m-%dT%H:%M:%SZ") \
  -t ragflow-go-api-proxy:v1.0.0 \
  .
```

## Image Size

The final image is approximately 50-60MB (Alpine base + Go binary + NLP data).

## Security

- Runs as non-root user (uid=1000, gid=1000)
- Minimal Alpine base image with security updates
- UPX-compressed binary (optional)
- No shell or package manager in runtime image

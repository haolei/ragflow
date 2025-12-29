# Build stage
FROM golang:1.25-alpine AS builder

# Build arguments for flexibility
ARG BUILD_VERSION=dev
ARG BUILD_COMMIT=unknown
ARG BUILD_DATE=unknown
ARG TARGETARCH=amd64

WORKDIR /app

# Install build dependencies
RUN apk add --no-cache \
    git \
    ca-certificates \
    make \
    upx

# Copy go mod files first for better caching
COPY go-api-proxy/go.mod go-api-proxy/go.sum ./

# Download dependencies with verification
RUN go mod download && \
    go mod verify

# Copy source code
COPY go-api-proxy .

# Build the binary with optimizations and build info
RUN CGO_ENABLED=0 GOOS=linux GOARCH=${TARGETARCH} go build \
    -trimpath \
    -ldflags="-w -s -X main.Version=${BUILD_VERSION} -X main.Commit=${BUILD_COMMIT} -X main.BuildDate=${BUILD_DATE}" \
    -o /go-api-proxy \
    ./cmd/server

# Compress binary with UPX (optional, comment out if causing issues)
RUN upx --best --lzma /go-api-proxy || true

# Data preparation stage - download required NLP resources
FROM python:3.12 AS data-builder

WORKDIR /data

# Install dependencies for downloading resources
# RUN apk add --no-cache \
#     git \
#     curl \
#     unzip

# Install Python packages needed for download_deps.py
RUN pip install --no-cache-dir nltk huggingface-hub

# Create download script
COPY <<'EOF' /data/download_nlp_resources.py
#!/usr/bin/env python3
import os
import nltk

# Download NLTK data
local_dir = os.path.abspath("nltk_data")
os.makedirs(local_dir, exist_ok=True)

for data in ["wordnet", "punkt", "punkt_tab"]:
    print(f"Downloading nltk {data}...")
    nltk.download(data, download_dir=local_dir)

# Download HUQIE dictionary (from infinity package)
print("Installing infinity package to get HUQIE dictionary...")
import subprocess
subprocess.run(["pip", "install", "--no-cache-dir", "infinity-sdk>=0.0.64"], check=True)

print("Resource download complete!")
EOF

RUN chmod +x /data/download_nlp_resources.py && \
    python3 /data/download_nlp_resources.py

# Download cl100k_base.tiktoken
RUN curl -L -o /data/cl100k_base.tiktoken \
    https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken

# Locate and copy HUQIE dictionary from infinity package
RUN python3 -c "import site; print(site.getsitepackages()[0])" > /tmp/site_packages && \
    SITE_PKG=$(cat /tmp/site_packages) && \
    cp $SITE_PKG/infinity/huqie.txt /data/huqie.txt

# Runtime stage
FROM alpine:3.20

ARG BUILD_VERSION=dev

# OCI labels for metadata
LABEL org.opencontainers.image.title="RAGFlow Go API Proxy" \
      org.opencontainers.image.description="Production-ready Go API proxy for RAGFlow" \
      org.opencontainers.image.vendor="RAGFlow" \
      org.opencontainers.image.version="${BUILD_VERSION}" \
      org.opencontainers.image.source="https://github.com/infiniflow/ragflow" \
      maintainer="ragflow-team"

WORKDIR /app

# Install runtime dependencies and security updates
RUN apk --no-cache upgrade && \
    apk --no-cache add \
    ca-certificates \
    tzdata \
    curl \
    && rm -rf /var/cache/apk/*

# Copy binary from builder
COPY --from=builder /go-api-proxy /app/go-api-proxy

# Copy NLP resources from data-builder
COPY --from=data-builder /data/nltk_data /app/nltk_data
RUN cd /app/nltk_data/corpora && unzip wordnet.zip && cd /app
COPY --from=data-builder /data/huqie.txt /app/huqie.txt
COPY --from=data-builder /data/cl100k_base.tiktoken /app/cl100k_base.tiktoken

# Copy ner.json and synonym.json from source (these should be in the context)
COPY rag/res/ner.json /app/rag/res/ner.json
COPY rag/res/synonym.json /app/rag/res/synonym.json

# Create a non-root user with specific UID/GID for consistency
RUN addgroup -g 1000 appgroup && \
    adduser -D -u 1000 -G appgroup appuser && \
    chown -R appuser:appgroup /app

# Switch to non-root user
USER appuser

# Expose the service port
EXPOSE 8080

# Health check with curl for better reliability
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Environment variables with production defaults
ENV GO_API_PORT=8080 \
    TZ=UTC \
    GOMAXPROCS=0 \
    NLTK_DATA=/app/nltk_data \
    HUQIE_PATH=/app/huqie.txt \
    NER_JSON_PATH=/app/rag/res/ner.json \
    SYNONYM_JSON_PATH=/app/rag/res/synonym.json

# Use exec form to ensure proper signal handling
ENTRYPOINT ["/app/go-api-proxy"]

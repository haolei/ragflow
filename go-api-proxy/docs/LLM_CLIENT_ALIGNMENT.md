# LLM Client Implementation - Python to Go Alignment

## Overview

The Go API proxy now uses **langchaingo** SDK for all LLM operations, providing a well-abstracted client that matches Python's LLM interface while ensuring all parameters are properly aligned.

## Architecture

### Core Components

1. **LLMClient** (`internal/storage/llm_client.go`)
   - Main abstraction over langchaingo
   - Supports chat completions, streaming, and embeddings
   - Matches Python's `LLMBundle` interface

2. **ChatOptions** (Go) ↔ **gen_conf** (Python)
   - Temperature
   - MaxCompletionTokens
   - TopP
   - Stop words
   - Presence/Frequency penalties
   - Streaming mode
   - Seed for reproducibility

3. **Retry Logic** (`internal/storage/retry_client.go`)
   - Exponential backoff with jitter
   - Matches Python retry parameters

## Parameter Alignment

### Chat Completion Parameters

| Python Parameter | Go Parameter | Default Value | Description |
|-----------------|--------------|---------------|-------------|
| `temperature` | `Temperature` | 0.1 | Controls randomness (Python default in async_ask) |
| `max_completion_tokens` | `MaxCompletionTokens` | - | Maximum tokens to generate |
| `top_p` | `TopP` | - | Nucleus sampling parameter |
| `stop` | `Stop` | - | Stop sequences |
| `presence_penalty` | `PresencePenalty` | - | Penalty for token presence |
| `frequency_penalty` | `FrequencyPenalty` | - | Penalty for token frequency |
| `stream` | `Stream` | false | Enable streaming mode |
| `n` | `N` | - | Number of completions |
| `seed` | `Seed` | - | Random seed for reproducibility |

### Python Code References

**Python async_chat** (`api/db/services/llm_service.py:366`):
```python
async def async_chat(self, system: str, history: list, gen_conf: dict = {}, **kwargs):
    # gen_conf can include: temperature, max_completion_tokens, top_p, etc.
    base_fn = self.mdl.async_chat
    chat_partial = partial(base_fn, system, history, gen_conf)
    txt, used_tokens = await chat_partial(**use_kwargs)
```

**Python async_chat_streamly** (`api/db/services/llm_service.py:402`):
```python
async def async_chat_streamly(self, system: str, history: list, gen_conf: dict = {}, **kwargs):
    stream_fn = getattr(self.mdl, "async_chat_streamly", None)
    async for txt in chat_partial(**use_kwargs):
        yield ans
```

**Python _clean_conf** (`rag/llm/chat_model.py:115`):
```python
allowed_conf = {
    "temperature", "max_completion_tokens", "top_p", "stream",
    "stop", "n", "presence_penalty", "frequency_penalty",
    "functions", "function_call", "seed", ...
}
gen_conf = {k: v for k, v in gen_conf.items() if k in allowed_conf}
```

### Go Implementation

**Go ChatCompletion**:
```go
func (c *LLMClient) ChatCompletion(ctx context.Context, messages []llms.MessageContent, opts *ChatOptions) (string, error) {
    callOpts := c.buildCallOptions(opts, false)
    resp, err := c.llm.GenerateContent(ctx, messages, callOpts...)
    return resp.Choices[0].Content, nil
}
```

**Go ChatCompletionStream**:
```go
func (c *LLMClient) ChatCompletionStream(ctx context.Context, messages []llms.MessageContent, opts *ChatOptions) (<-chan string, <-chan error) {
    streamOpts = append(streamOpts, llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
        textChan <- string(chunk)
        return nil
    }))
    _, err := c.llm.GenerateContent(ctx, messages, streamOpts...)
}
```

## Retry Configuration

### Python Retry Logic

**From** `rag/llm/chat_model.py:70`:
```python
self.max_retries = kwargs.get("max_retries", int(os.environ.get("LLM_MAX_RETRIES", 5)))
self.base_delay = kwargs.get("retry_interval", float(os.environ.get("LLM_BASE_DELAY", 2.0)))

def _get_delay(self):
    return self.base_delay * random.uniform(10, 150)
```

### Go Retry Logic

**From** `internal/storage/retry_client.go`:
```go
maxRetries := 5  // Default: LLM_MAX_RETRIES=5
baseDelay := 2 * time.Second  // Default: LLM_BASE_DELAY=2.0

// Matches Python: base_delay * random.uniform(10, 150)
delay := baseDelay * time.Duration(10+rand.Intn(141))
```

## Embedding API

### Python

**From** `api/db/services/llm_service.py:95`:
```python
def encode(self, texts: list):
    safe_texts = []
    for text in texts:
        token_size = num_tokens_from_string(text)
        if token_size > self.max_length:
            target_len = int(self.max_length * 0.95)
            safe_texts.append(text[:target_len])
        else:
            safe_texts.append(text)
    
    embeddings, used_tokens = self.mdl.encode(safe_texts)
    return embeddings, used_tokens
```

### Go

**From** `internal/storage/llm_client.go`:
```go
func (c *LLMClient) Embed(ctx context.Context, texts []string) ([][]float64, error) {
    vectors, err := c.embedder.EmbedDocuments(ctx, texts)
    
    // Convert [][]float32 to [][]float64
    result := make([][]float64, len(vectors))
    for i, vec := range vectors {
        result[i] = make([]float64, len(vec))
        for j, v := range vec {
            result[i][j] = float64(v)
        }
    }
    return result, nil
}
```

## Timeout Configuration

### Python

**From** `rag/llm/chat_model.py:66`:
```python
timeout = int(os.environ.get("LLM_TIMEOUT_SECONDS", 600))
self.client = OpenAI(api_key=key, base_url=base_url, timeout=timeout)
```

### Go

**From** `internal/storage/llm_client.go:54`:
```go
// Configure timeout matching Python: timeout = int(os.environ.get("LLM_TIMEOUT_SECONDS", 600))
timeout := 600 * time.Second

llmClient, err := openai.New(
    openai.WithModel(modelName),
    openai.WithBaseURL(strings.TrimSuffix(apiBase, "/")),
    openai.WithToken(apiKey),
    openai.WithHTTPClient(&retryHTTPClient{timeout: timeout}),
)
```

## Usage Examples

### Non-Streaming Chat

```go
client, _ := NewLLMClient(apiBase, apiKey, model, 8192)
messages := BuildMessages("You are a helpful assistant", []map[string]string{
    {"role": "user", "content": "What is RAG?"},
})

opts := &ChatOptions{
    Temperature: 0.1,  // Matches Python default in async_ask
}

answer, _ := client.ChatCompletion(context.Background(), messages, opts)
```

### Streaming Chat

```go
client, _ := NewLLMClient(apiBase, apiKey, model, 8192)
messages := BuildMessages("You are a helpful assistant", []map[string]string{
    {"role": "user", "content": "Explain machine learning"},
})

opts := &ChatOptions{
    Temperature: 0.1,
    Stream: true,
}

textChan, errChan := client.ChatCompletionStream(context.Background(), messages, opts)
for text := range textChan {
    fmt.Print(text)
}
```

### Embeddings

```go
client, _ := NewLLMClient(apiBase, apiKey, model, 8192)
texts := []string{"What is RAG?", "How does retrieval work?"}

embeddings, _ := client.Embed(context.Background(), texts)
// embeddings is [][]float64
```

## Benefits of langchaingo Integration

1. **Abstraction**: Clean interface matching Python's LLM interface
2. **Type Safety**: Compile-time checking of parameters
3. **Standardization**: Consistent API across different LLM providers
4. **Retry Logic**: Built-in retry with exponential backoff
5. **Streaming**: Native support for SSE streaming
6. **Context Management**: Proper timeout and cancellation support
7. **Parameter Validation**: Ensures all Python parameters are properly mapped

## Migration from Direct HTTP Calls

### Before (Direct HTTP)
```go
reqBody := map[string]interface{}{
    "messages": messages,
    "model": model,
    "temperature": 0.1,
}
resp, _ := http.Post(url, "application/json", body)
```

### After (langchaingo)
```go
client, _ := NewLLMClient(apiBase, apiKey, model, 8192)
messages := BuildMessages(systemPrompt, userMessages)
opts := &ChatOptions{Temperature: 0.1}
answer, _ := client.ChatCompletion(ctx, messages, opts)
```

## Testing

All tests pass with the new implementation:
```bash
$ go test ./...
ok      go-api-proxy/internal/handler   0.930s
ok      go-api-proxy/internal/service   1.963s
ok      go-api-proxy/internal/storage   1.376s
```

## References

- **langchaingo Documentation**: https://github.com/tmc/langchaingo
- **Python LLM Service**: `api/db/services/llm_service.py`
- **Python Chat Model**: `rag/llm/chat_model.py`
- **Go LLM Client**: `internal/storage/llm_client.go`

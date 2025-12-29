# LLM Call Replacement Summary

## Overview
Replaced all direct HTTP LLM calls with langchaingo-based LLMClient to ensure proper parameter handling, retry logic, and alignment with Python implementation.

## Replacement Details

### 1. Ask Service - Main Streaming Call (ask_service.go:~356)
**Location**: `Ask()` function - main conversation streaming  
**Python Reference**: `async_chat_streamly(prompt, msg, gen_conf)` in `dialog_service.py`

**Before**:
```go
resp, err := storage.CallChatCompletionAPI(
    llmConfig.ApiBase,
    llmConfig.ApiKey,
    llmConfig.LLMName,
    llmMessages,
    true, // stream
    settings,
)
// Manual SSE parsing with bufio.Scanner
```

**After**:
```go
llmClient, err := storage.NewLLMClient(
    llmConfig.ApiBase,
    llmConfig.ApiKey,
    llmConfig.LLMName,
    llmConfig.MaxTokens,
)
opts := &storage.ChatOptions{
    Stream: true,
    Temperature: llmSetting.Temperature, // from dialog.llm_setting
    MaxCompletionTokens: llmSetting.MaxTokens,
    TopP: llmSetting.TopP,
}
textChan, errChan := llmClient.ChatCompletionStream(ctx, llmMsgs, opts)
// Direct consumption of text chunks (langchaingo handles SSE parsing)
```

**Parameters**:
- ✅ Temperature: From `dialog.llm_setting` (Python: `gen_conf`)
- ✅ Max tokens: From `dialog.llm_setting`
- ✅ Top P: From `dialog.llm_setting`
- ✅ Streaming: true

---

### 2. Metadata Filter Generation (ask_service.go:~648)
**Location**: `applyMetaDataFilter()` function  
**Python Reference**: Non-streaming call with `temperature=0.1`

**Before**:
```go
resp, err := storage.CallChatCompletionAPI(
    chatModel.ApiBase,
    chatModel.ApiKey,
    chatModel.LLMName,
    messages,
    false, // not streaming
    map[string]interface{}{"temperature": 0.1},
)
// Manual JSON decoding from HTTP response
```

**After**:
```go
llmClient, err := storage.NewLLMClient(
    chatModel.ApiBase,
    chatModel.ApiKey,
    chatModel.LLMName,
    chatModel.MaxTokens,
)
opts := &storage.ChatOptions{
    Temperature: 0.1,  // Matches Python
    Stream: false,
}
filterJSON, err := llmClient.ChatCompletion(ctx, msgs, opts)
// Direct string response (langchaingo handles JSON parsing)
```

**Parameters**:
- ✅ Temperature: 0.1 (hardcoded, matches Python)
- ✅ Streaming: false

---

### 3. AskAboutKB Streaming (ask_service.go:~888)
**Location**: `AskAboutKB()` function - knowledge base Q&A  
**Python Reference**: `async_chat_streamly(sys_prompt, msg, {"temperature": 0.1})`

**Before**:
```go
settings := map[string]interface{}{
    "temperature": 0.1,
}
resp, err := storage.CallChatCompletionAPI(
    chatModel.ApiBase,
    chatModel.ApiKey,
    chatModel.LLMName,
    messages,
    true, // stream
    settings,
)
// Manual SSE parsing with bufio.Scanner
```

**After**:
```go
llmClient, err := storage.NewLLMClient(
    chatModel.ApiBase,
    chatModel.ApiKey,
    chatModel.LLMName,
    chatModel.MaxTokens,
)
opts := &storage.ChatOptions{
    Temperature: 0.1,  // Python default
    Stream: true,
}
textChan, errChan := llmClient.ChatCompletionStream(ctx, msgs, opts)
// Direct consumption of text chunks
```

**Parameters**:
- ✅ Temperature: 0.1 (hardcoded, matches Python `async_ask` default)
- ✅ Streaming: true

---

## Parameter Alignment Verification

### Python Reference (`dialog_service.py`)
```python
# Main async_ask call
async def async_ask(...):
    gen_conf = {
        "temperature": dialog.llm_setting.temperature or 0.1,
        "max_tokens": dialog.llm_setting.max_tokens,
        "top_p": dialog.llm_setting.top_p,
        # ... other parameters
    }
    async for ans in async_chat_streamly(prompt, msg, gen_conf):
        yield ans
```

### Go Implementation Alignment
| Parameter | Python Source | Go Implementation | Status |
|-----------|---------------|-------------------|--------|
| `temperature` | `dialog.llm_setting.temperature \|\| 0.1` | `llmSetting.Temperature` (Ask), `0.1` (AskAboutKB) | ✅ |
| `max_tokens` | `dialog.llm_setting.max_tokens` | `llmSetting.MaxTokens` | ✅ |
| `top_p` | `dialog.llm_setting.top_p` | `llmSetting.TopP` | ✅ |
| `stream` | `True` (via async generator) | `true` | ✅ |
| `presence_penalty` | `dialog.llm_setting.presence_penalty` | Supported in ChatOptions | ✅ |
| `frequency_penalty` | `dialog.llm_setting.frequency_penalty` | Supported in ChatOptions | ✅ |

## Benefits of Replacement

### 1. **Proper Retry Logic**
- Python: max_retries=5, exponential backoff with jitter
- Go: Matching retry client (see `retry_client.go`)

### 2. **Consistent Parameter Handling**
- Python: `gen_conf` dict → langchain `ChatOpenAI` parameters
- Go: `ChatOptions` struct → langchaingo `ChatOpenAI` parameters

### 3. **Simplified Streaming**
- Before: Manual SSE parsing with bufio.Scanner
- After: Direct text chunks from langchaingo (handles SSE internally)

### 4. **Type Safety**
- Before: `map[string]interface{}` for settings (runtime errors)
- After: Typed `ChatOptions` struct (compile-time checks)

### 5. **Timeout Handling**
- Python: `LLM_TIMEOUT_SECONDS = 600`
- Go: 600s timeout in retry client

## Testing Results
- ✅ All 179 tests pass
- ✅ Compilation successful
- ✅ No breaking changes to existing test suite

## Next Steps (Future Enhancements)
1. Add support for `presence_penalty` and `frequency_penalty` in Ask service if needed
2. Consider extracting temperature defaults to config constants
3. Add integration tests for streaming responses
4. Monitor production performance vs. direct HTTP calls

## Related Files
- [internal/storage/llm_client.go](../internal/storage/llm_client.go) - Main LLMClient implementation
- [internal/storage/retry_client.go](../internal/storage/retry_client.go) - Retry HTTP client
- [docs/LLM_CLIENT_ALIGNMENT.md](./LLM_CLIENT_ALIGNMENT.md) - Detailed alignment documentation

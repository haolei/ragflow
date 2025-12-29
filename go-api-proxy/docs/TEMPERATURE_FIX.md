# Temperature Setting Alignment Fix

## Issue
`extractKeywords` and other LLM calls in `retrieval_service.go` were not explicitly passing `temperature=0.2` to match Python's implementation.

## Python Reference

### keyword_extraction (rag/prompts/generator.py:186)
```python
async def keyword_extraction(chat_mdl, content, topn=3):
    kwd = await chat_mdl.async_chat(rendered_prompt, msg[1:], {"temperature": 0.2})
```

### cross_languages (rag/prompts/generator.py:250)
```python
async def cross_languages(tenant_id, llm_id, query, languages=[]):
    ans = await chat_mdl.async_chat(rendered_sys_prompt, [{"role": "user", "content": rendered_user_prompt}], {"temperature": 0.2})
```

## Fix Applied

### Before
```go
// extractKeywordsWithTopN - implicit default temperature
resp, err := s.llmService.ChatCompletion(chatLLM.TenantID, chatLLM.LLMName, messages, false)

// crossLanguages - implicit default temperature  
resp, err := s.llmService.ChatCompletion(tenantID, chatLLM.LLMName, messages, false)

// callLLM - implicit default temperature
resp, err := s.llmService.ChatCompletion(tenantID, modelName, messages, false)
```

### After
```go
// extractKeywordsWithTopN - explicit temperature=0.2
opts := &storage.ChatOptions{
    Temperature: 0.2,
}
resp, err := s.llmService.ChatCompletionWithOptions(chatLLM.TenantID, chatLLM.LLMName, messages, false, opts)

// crossLanguages - explicit temperature=0.2
opts := &storage.ChatOptions{
    Temperature: 0.2,
}
resp, err := s.llmService.ChatCompletionWithOptions(tenantID, chatLLM.LLMName, messages, false, opts)

// callLLM - explicit temperature=0.2
opts := &storage.ChatOptions{
    Temperature: 0.2,
}
resp, err := s.llmService.ChatCompletionWithOptions(tenantID, modelName, messages, false, opts)
```

## Impact

✅ **All LLM calls in retrieval_service.go now explicitly use temperature=0.2**
✅ **Matches Python implementation exactly**
✅ **More readable and maintainable - no implicit defaults**

## Verification

| Function | Python Temperature | Go Temperature | Status |
|----------|-------------------|----------------|--------|
| extractKeywords | 0.2 | 0.2 (explicit) | ✅ |
| crossLanguages | 0.2 | 0.2 (explicit) | ✅ |
| callLLM | 0.2 | 0.2 (explicit) | ✅ |

## Testing
- ✅ Build successful
- ✅ All 179 tests passing
- ✅ No regressions

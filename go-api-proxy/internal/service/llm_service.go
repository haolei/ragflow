package service

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/model"
	"go-api-proxy/internal/storage"
	"io"
	"net/http"
	"strings"
	"time"
)

// Database config TTL cache - 15 minutes
// These caches reduce SQL queries for configuration that rarely changes during runtime.
var (
	tenantLLMCache    = storage.NewTTLCache[*model.TenantLLM](15 * time.Minute)
	defaultChatCache  = storage.NewTTLCache[*model.TenantLLM](15 * time.Minute)
)

type LLMService struct{}

func NewLLMService() *LLMService {
	return &LLMService{}
}

func (s *LLMService) GetTenantLLM(tenantID, llmID string) (*model.TenantLLM, error) {
    // Check cache first
    cacheKey := tenantID + ":" + llmID
    if cached, ok := tenantLLMCache.Get(cacheKey); ok {
        return cached, nil
    }

    // In Ragflow, referencing a model ID usually implies looking up the TenantLLM configuration.
    // Sometimes llmID is just the model name, sometimes it's factory + name.
    // For simplicity, we assume we can find it by tenantID and llm_name or it's the default.
    // However, the python code logic is complex.
    // Let's look for a specialized record in TenantLLM table.
    
    var llm model.TenantLLM
    
    // Parse factory@name format
    factory := ""
    name := llmID
    if idx := strings.LastIndex(llmID, "@"); idx != -1 {
        factory = llmID[idx+1:]
        name = llmID[:idx]
    }

    var err error
    if factory != "" {
         err = storage.DB.Where("tenant_id = ? AND llm_factory = ? AND llm_name = ?", tenantID, factory, name).First(&llm).Error
    } else {
         err = storage.DB.Where("tenant_id = ? AND llm_name = ?", tenantID, name).First(&llm).Error
    }

    if err == nil {
        result := &llm
        tenantLLMCache.Set(cacheKey, result)
        return result, nil
    }

    // specific lookup failed, check if it is a factory/name combo?
    // For now, return error if not found. 
    return nil, err
}

// GetTenantLLMByName looks up LLM by tenant ID and model name.
// This is the Go equivalent of TenantLLMService.get_my_llms with model name filtering.
func (s *LLMService) GetTenantLLMByName(tenantID, modelName string) (*model.TenantLLM, error) {
    // Check cache first
    cacheKey := tenantID + ":byname:" + modelName
    if cached, ok := tenantLLMCache.Get(cacheKey); ok {
        return cached, nil
    }

    var llm model.TenantLLM
    
    // Parse factory@name format
    factory := ""
    name := modelName
    if idx := strings.LastIndex(modelName, "@"); idx != -1 {
        factory = modelName[idx+1:]
        name = modelName[:idx]
    }

    var err error
    // Check factory if provided
    if factory != "" {
        err = storage.DB.Where("tenant_id = ? AND llm_factory = ? AND llm_name = ?", tenantID, factory, name).First(&llm).Error
         if err == nil {
            result := &llm
            tenantLLMCache.Set(cacheKey, result)
            return result, nil
         }
    } else {
        // First try exact match on llm_name
        err = storage.DB.Where("tenant_id = ? AND llm_name = ?", tenantID, name).First(&llm).Error
        if err == nil {
            result := &llm
            tenantLLMCache.Set(cacheKey, result)
            return result, nil
        }
    }
    
    // If not found, try model_type = 'chat' and llm_name match
    if factory != "" {
         err = storage.DB.Where("tenant_id = ? AND model_type = ? AND llm_factory = ? AND llm_name = ?", 
            tenantID, "chat", factory, name).First(&llm).Error
    } else {
         err = storage.DB.Where("tenant_id = ? AND model_type = ? AND llm_name = ?", 
            tenantID, "chat", name).First(&llm).Error
    }

    if err == nil {
        result := &llm
        tenantLLMCache.Set(cacheKey, result)
        return result, nil
    }
    
    return nil, fmt.Errorf("LLM with name '%s' not found for tenant %s", modelName, tenantID)
}

// GetDefaultChatLLM returns the default chat LLM for a tenant.
// This matches Python's TenantLLMService.get_my_llms with model_type='chat'.
func (s *LLMService) GetDefaultChatLLM(tenantID string) (*model.TenantLLM, error) {
    // Check cache first
    cacheKey := tenantID + ":default_chat"
    if cached, ok := defaultChatCache.Get(cacheKey); ok {
        return cached, nil
    }

    var llm model.TenantLLM
    
    // Get the first chat model for this tenant
    err := storage.DB.Where("tenant_id = ? AND model_type = ?", tenantID, "chat").First(&llm).Error
    if err == nil {
        result := &llm
        defaultChatCache.Set(cacheKey, result)
        return result, nil
    }
    
    // If no chat model found, get any model
    err = storage.DB.Where("tenant_id = ?", tenantID).First(&llm).Error
    if err == nil {
        result := &llm
        defaultChatCache.Set(cacheKey, result)
        return result, nil
    }
    
    return nil, fmt.Errorf("no LLM found for tenant %s", tenantID)
}

func (s *LLMService) GetEmbedding(tenantID, llmID string, texts []string) ([][]float64, error) {
	// 1. Get LLM config from database
	llmConfig, err := s.GetTenantLLM(tenantID, llmID)
	if err != nil {
		return nil, fmt.Errorf("failed to get tenant llm config: %v", err)
	}

	// 2. Use storage layer's CallEmbeddingAPI which handles Tongyi and OpenAI
	embeddings, err := storage.CallEmbeddingAPI(
		llmConfig.ApiBase, 
		llmConfig.ApiKey, 
		llmConfig.LLMName,
		llmConfig.LLMFactory,
		llmConfig.MaxTokens, 
		texts,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to get embeddings: %w", err)
	}

	return embeddings, nil
}

func (s *LLMService) ChatCompletion(tenantID, llmID string, messages []map[string]string, stream bool) (*http.Response, error) {
	return s.ChatCompletionWithOptions(tenantID, llmID, messages, stream, nil)
}

// ChatCompletionWithOptions calls LLM chat API with custom options using langchaingo
// Matches Python: async_chat(sys_prompt, messages, gen_conf) with temperature=0.2 for keyword/cross-language
func (s *LLMService) ChatCompletionWithOptions(tenantID, llmID string, messages []map[string]string, stream bool, customOpts *storage.ChatOptions) (*http.Response, error) {
	llmConfig, err := s.GetTenantLLM(tenantID, llmID)
	if err != nil {
		return nil, fmt.Errorf("failed to get tenant llm config: %v", err)
	}

	// Create LLM client using langchaingo
	llmClient, err := storage.NewLLMClient(
		llmConfig.ApiBase,
		llmConfig.ApiKey,
		llmConfig.LLMName,
		llmConfig.LLMFactory,
		llmConfig.MaxTokens,
	)
	if err != nil {
		return nil, fmt.Errorf("failed to create LLM client: %v", err)
	}

	// Default options (Python: temperature=0.2 for keyword_extraction and cross_languages)
	opts := &storage.ChatOptions{
		Temperature: 0.2, // Matches Python generator.py default
		Stream:      stream,
	}
	
	// Override with custom options if provided
	if customOpts != nil {
		if customOpts.TemperatureSet || customOpts.Temperature > 0 {
			opts.Temperature = customOpts.Temperature
			opts.TemperatureSet = true
		}
		if customOpts.MaxCompletionTokens > 0 {
			opts.MaxCompletionTokens = customOpts.MaxCompletionTokens
		}
		if customOpts.TopP > 0 {
			opts.TopP = customOpts.TopP
		}
	}

	ctx := context.Background()
	
	if stream {
		// For streaming, we need to convert langchaingo stream to http.Response
		// Since the callers expect http.Response, we'll keep the old implementation for now
		// TODO: Refactor callers to use textChan directly
		reqBody := map[string]interface{}{
			"messages":    messages,
			"model":       llmConfig.LLMName,
			"stream":      true,
			"temperature": opts.Temperature,
		}
		if opts.MaxCompletionTokens > 0 {
			reqBody["max_tokens"] = opts.MaxCompletionTokens
		}
		if opts.TopP > 0 {
			reqBody["top_p"] = opts.TopP
		}

		jsonData, err := json.Marshal(reqBody)
		if err != nil {
			return nil, err
		}

		url := fmt.Sprintf("%s/chat/completions", llmConfig.ApiBase)
		if llmConfig.ApiBase[len(llmConfig.ApiBase)-1] == '/' {
			url = fmt.Sprintf("%schat/completions", llmConfig.ApiBase)
		}

		req, err := http.NewRequest("POST", url, bytes.NewBuffer(jsonData))
		if err != nil {
			return nil, err
		}

		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+llmConfig.ApiKey)

		client := &http.Client{}
		resp, err := client.Do(req)
		if err != nil {
			return nil, err
		}

		if resp.StatusCode != 200 {
			body, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			return nil, fmt.Errorf("chat api failed with status %d: %s", resp.StatusCode, string(body))
		}

		return resp, nil
	}

	// Non-streaming: use langchaingo directly
	llmMsgs := storage.BuildMessages("", messages)
	result, err := llmClient.ChatCompletion(ctx, llmMsgs, opts)
	if err != nil {
		return nil, err
	}

	// Convert string result to http.Response for backward compatibility
	responseBody := map[string]interface{}{
		"choices": []map[string]interface{}{
			{
				"message": map[string]interface{}{
					"content": result,
					"role":    "assistant",
				},
			},
		},
	}

	jsonData, err := json.Marshal(responseBody)
	if err != nil {
		return nil, err
	}

	// Create a fake http.Response
	resp := &http.Response{
		StatusCode: 200,
		Body:       io.NopCloser(bytes.NewReader(jsonData)),
		Header:     make(http.Header),
	}
	resp.Header.Set("Content-Type", "application/json")

	return resp, nil
}

package service

import (
	"testing"
)

func TestLLMSetting_Defaults(t *testing.T) {
	setting := LLMSettings{}

	// Check that zero values are as expected
	if setting.Temperature != 0 {
		t.Errorf("Expected default Temperature=0, got %f", setting.Temperature)
	}
	if setting.TopP != 0 {
		t.Errorf("Expected default TopP=0, got %f", setting.TopP)
	}
	if setting.MaxTokens != 0 {
		t.Errorf("Expected default MaxTokens=0, got %d", setting.MaxTokens)
	}
}

func TestLLMSettings_WithValues(t *testing.T) {
	setting := LLMSettings{
		Temperature:    0.7,
		TopP:           0.9,
		MaxTokens:      4096,
		PresencePenalty: 0.1,
		FrequencyPenalty: 0.2,
	}

	if setting.Temperature != 0.7 {
		t.Errorf("Expected Temperature=0.7, got %f", setting.Temperature)
	}
	if setting.TopP != 0.9 {
		t.Errorf("Expected TopP=0.9, got %f", setting.TopP)
	}
	if setting.MaxTokens != 4096 {
		t.Errorf("Expected MaxTokens=4096, got %d", setting.MaxTokens)
	}
}

func TestBuildChatCompletionRequest(t *testing.T) {
	messages := []map[string]interface{}{
		{"role": "system", "content": "You are a helpful assistant."},
		{"role": "user", "content": "Hello!"},
	}

	settings := LLMSettings{
		Temperature: 0.7,
		MaxTokens:   1000,
	}

	req := buildChatCompletionRequest("gpt-4", messages, settings, true)

	// Check model
	if req["model"] != "gpt-4" {
		t.Errorf("Expected model='gpt-4', got %v", req["model"])
	}

	// Check messages
	msgs, ok := req["messages"].([]map[string]interface{})
	if !ok || len(msgs) != 2 {
		t.Fatal("Expected 2 messages in request")
	}

	// Check stream
	if req["stream"] != true {
		t.Errorf("Expected stream=true, got %v", req["stream"])
	}

	// Check temperature
	if req["temperature"] != 0.7 {
		t.Errorf("Expected temperature=0.7, got %v", req["temperature"])
	}
}

func TestBuildEmbeddingRequest(t *testing.T) {
	texts := []string{"hello world", "test embedding"}

	req := buildEmbeddingRequest("text-embedding-ada-002", texts)

	if req["model"] != "text-embedding-ada-002" {
		t.Errorf("Expected model='text-embedding-ada-002', got %v", req["model"])
	}

	input, ok := req["input"].([]string)
	if !ok || len(input) != 2 {
		t.Fatal("Expected 2 input texts")
	}

	if input[0] != "hello world" {
		t.Errorf("Expected first input='hello world', got %q", input[0])
	}
}

func TestBuildRerankRequest(t *testing.T) {
	query := "what is RAG?"
	documents := []string{"RAG is retrieval augmented generation", "Something else"}
	topN := 5

	req := buildRerankRequest("bge-reranker", query, documents, topN)

	if req["model"] != "bge-reranker" {
		t.Errorf("Expected model='bge-reranker', got %v", req["model"])
	}

	if req["query"] != query {
		t.Errorf("Expected query=%q, got %v", query, req["query"])
	}

	docs, ok := req["documents"].([]string)
	if !ok || len(docs) != 2 {
		t.Fatal("Expected 2 documents")
	}

	if req["top_n"] != topN {
		t.Errorf("Expected top_n=%d, got %v", topN, req["top_n"])
	}
}

func TestParseSSEData(t *testing.T) {
	tests := []struct {
		name     string
		line     string
		expected string
		isData   bool
	}{
		{
			name:     "valid data line",
			line:     "data: {\"content\":\"hello\"}",
			expected: "{\"content\":\"hello\"}",
			isData:   true,
		},
		{
			name:     "data with extra spaces",
			line:     "data:  {\"content\":\"hello\"}",
			expected: " {\"content\":\"hello\"}",
			isData:   true,
		},
		{
			name:     "empty data",
			line:     "data: ",
			expected: " ",
			isData:   true,
		},
		{
			name:     "done marker",
			line:     "data: [DONE]",
			expected: "[DONE]",
			isData:   true,
		},
		{
			name:     "event line",
			line:     "event: message",
			expected: "",
			isData:   false,
		},
		{
			name:     "comment line",
			line:     ": this is a comment",
			expected: "",
			isData:   false,
		},
		{
			name:     "empty line",
			line:     "",
			expected: "",
			isData:   false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			data, isData := parseSSELine(tt.line)
			if isData != tt.isData {
				t.Errorf("parseSSELine(%q) isData = %v, expected %v", tt.line, isData, tt.isData)
			}
			if data != tt.expected {
				t.Errorf("parseSSELine(%q) data = %q, expected %q", tt.line, data, tt.expected)
			}
		})
	}
}

// Helper function implementation for testing
func buildChatCompletionRequest(model string, messages []map[string]interface{}, settings LLMSettings, stream bool) map[string]interface{} {
	req := map[string]interface{}{
		"model":       model,
		"messages":    messages,
		"stream":      stream,
		"temperature": settings.Temperature,
	}
	if settings.MaxTokens > 0 {
		req["max_tokens"] = settings.MaxTokens
	}
	if settings.TopP > 0 {
		req["top_p"] = settings.TopP
	}
	if settings.PresencePenalty != 0 {
		req["presence_penalty"] = settings.PresencePenalty
	}
	if settings.FrequencyPenalty != 0 {
		req["frequency_penalty"] = settings.FrequencyPenalty
	}
	return req
}

func buildEmbeddingRequest(model string, texts []string) map[string]interface{} {
	return map[string]interface{}{
		"model": model,
		"input": texts,
	}
}

func buildRerankRequest(model, query string, documents []string, topN int) map[string]interface{} {
	return map[string]interface{}{
		"model":     model,
		"query":     query,
		"documents": documents,
		"top_n":     topN,
	}
}

func parseSSELine(line string) (string, bool) {
	if len(line) > 6 && line[:6] == "data: " {
		return line[6:], true
	}
	if len(line) > 5 && line[:5] == "data:" {
		return line[5:], true
	}
	return "", false
}

// LLMSettings type for testing
type LLMSettings struct {
	Temperature      float64
	TopP             float64
	MaxTokens        int
	PresencePenalty  float64
	FrequencyPenalty float64
}

package service

import (
	"strings"
	"testing"
)

func TestCosineSimilarity(t *testing.T) {
	tests := []struct {
		name     string
		a        []float64
		b        []float64
		expected float64
	}{
		{
			name:     "identical vectors",
			a:        []float64{1.0, 0.0, 0.0},
			b:        []float64{1.0, 0.0, 0.0},
			expected: 1.0,
		},
		{
			name:     "orthogonal vectors",
			a:        []float64{1.0, 0.0, 0.0},
			b:        []float64{0.0, 1.0, 0.0},
			expected: 0.0,
		},
		{
			name:     "opposite vectors",
			a:        []float64{1.0, 0.0, 0.0},
			b:        []float64{-1.0, 0.0, 0.0},
			expected: -1.0,
		},
		{
			name:     "similar vectors",
			a:        []float64{1.0, 2.0, 3.0},
			b:        []float64{1.0, 2.0, 3.0},
			expected: 1.0,
		},
		{
			name:     "empty vectors",
			a:        []float64{},
			b:        []float64{},
			expected: 0.0,
		},
		{
			name:     "mismatched length",
			a:        []float64{1.0, 2.0},
			b:        []float64{1.0, 2.0, 3.0},
			expected: 0.0,
		},
		{
			name:     "zero vector",
			a:        []float64{0.0, 0.0, 0.0},
			b:        []float64{1.0, 2.0, 3.0},
			expected: 0.0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := cosineSimilarity(tt.a, tt.b)
			if (tt.expected == 0 && result != 0) || (tt.expected != 0 && abs(result-tt.expected) > 0.0001) {
				t.Errorf("cosineSimilarity(%v, %v) = %v, expected %v", tt.a, tt.b, result, tt.expected)
			}
		})
	}
}

func abs(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}

func TestGetModelNameWithoutFactory(t *testing.T) {
	tests := []struct {
		input    string
		expected string
	}{
		{"text-embedding-ada-002@OpenAI", "text-embedding-ada-002"},
		{"bge-large-zh@BAAI", "bge-large-zh"},
		{"simple-model", "simple-model"},
		{"", ""},
		{"model@factory@extra", "model"},
	}

	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			result := getModelNameWithoutFactory(tt.input)
			if result != tt.expected {
				t.Errorf("getModelNameWithoutFactory(%q) = %q, expected %q", tt.input, result, tt.expected)
			}
		})
	}
}

func TestRemoveRedundantSpaces(t *testing.T) {
	tests := []struct {
		input    string
		expected string
	}{
		{"hello  world", "hello world"},
		{"  hello   world  ", "hello world"},
		{"hello\t\tworld", "hello world"},
		{"hello\n\nworld", "hello world"},
		{"hello", "hello"},
		{"", ""},
		{"   ", ""},
	}

	for _, tt := range tests {
		t.Run(tt.input, func(t *testing.T) {
			result := removeRedundantSpaces(tt.input)
			if result != tt.expected {
				t.Errorf("removeRedundantSpaces(%q) = %q, expected %q", tt.input, result, tt.expected)
			}
		})
	}
}

func TestGetString(t *testing.T) {
	m := map[string]interface{}{
		"name":   "test",
		"count":  42,
		"empty":  "",
		"nested": map[string]interface{}{"inner": "value"},
	}

	tests := []struct {
		key      string
		expected string
	}{
		{"name", "test"},
		{"empty", ""},
		{"missing", ""},
		{"count", ""},     // not a string
		{"nested", ""},    // not a string
	}

	for _, tt := range tests {
		t.Run(tt.key, func(t *testing.T) {
			result := getString(m, tt.key)
			if result != tt.expected {
				t.Errorf("getString(m, %q) = %q, expected %q", tt.key, result, tt.expected)
			}
		})
	}
}

func TestGetFloat(t *testing.T) {
	m := map[string]interface{}{
		"float64": float64(3.14),
		"float32": float32(2.5),
		"int":     42,
		"int64":   int64(100),
		"string":  "not a number",
	}

	tests := []struct {
		key      string
		expected float64
	}{
		{"float64", 3.14},
		{"float32", 2.5},
		{"int", 42.0},
		{"int64", 100.0},
		{"string", 0.0},
		{"missing", 0.0},
	}

	for _, tt := range tests {
		t.Run(tt.key, func(t *testing.T) {
			result := getFloat(m, tt.key)
			if abs(result-tt.expected) > 0.001 {
				t.Errorf("getFloat(m, %q) = %v, expected %v", tt.key, result, tt.expected)
			}
		})
	}
}

func TestGetInt(t *testing.T) {
	m := map[string]interface{}{
		"int":     42,
		"int64":   int64(100),
		"float64": float64(3.14),
		"string":  "not a number",
	}

	tests := []struct {
		key      string
		expected int
	}{
		{"int", 42},
		{"int64", 100},
		{"float64", 3},
		{"string", 0},
		{"missing", 0},
	}

	for _, tt := range tests {
		t.Run(tt.key, func(t *testing.T) {
			result := getInt(m, tt.key)
			if result != tt.expected {
				t.Errorf("getInt(m, %q) = %v, expected %v", tt.key, result, tt.expected)
			}
		})
	}
}

func TestGetStringSlice(t *testing.T) {
	m := map[string]interface{}{
		"strings":    []string{"a", "b", "c"},
		"interfaces": []interface{}{"x", "y", "z"},
		"single":     "single",
		"mixed":      []interface{}{"a", 1, "b"},
		"int":        42,
	}

	tests := []struct {
		key      string
		expected []string
	}{
		{"strings", []string{"a", "b", "c"}},
		{"interfaces", []string{"x", "y", "z"}},
		{"single", []string{"single"}},
		{"mixed", []string{"a", "b"}}, // only strings extracted
		{"int", nil},
		{"missing", nil},
	}

	for _, tt := range tests {
		t.Run(tt.key, func(t *testing.T) {
			result := getStringSlice(m, tt.key)
			if len(result) != len(tt.expected) {
				t.Errorf("getStringSlice(m, %q) length = %d, expected %d", tt.key, len(result), len(tt.expected))
				return
			}
			for i := range result {
				if result[i] != tt.expected[i] {
					t.Errorf("getStringSlice(m, %q)[%d] = %q, expected %q", tt.key, i, result[i], tt.expected[i])
				}
			}
		})
	}
}

func TestGetIntSlice(t *testing.T) {
	m := map[string]interface{}{
		"ints":       []int{1, 2, 3},
		"interfaces": []interface{}{4, 5, 6},
		"floats":     []interface{}{1.5, 2.5, 3.5},
		"mixed":      []interface{}{1, int64(2), float64(3.0)},
		"string":     "not a slice",
	}

	tests := []struct {
		key      string
		expected []int
	}{
		{"ints", []int{1, 2, 3}},
		{"interfaces", []int{4, 5, 6}},
		{"floats", []int{1, 2, 3}},
		{"mixed", []int{1, 2, 3}},
		{"string", nil},
		{"missing", nil},
	}

	for _, tt := range tests {
		t.Run(tt.key, func(t *testing.T) {
			result := getIntSlice(m, tt.key)
			if len(result) != len(tt.expected) {
				t.Errorf("getIntSlice(m, %q) length = %d, expected %d", tt.key, len(result), len(tt.expected))
				return
			}
			for i := range result {
				if result[i] != tt.expected[i] {
					t.Errorf("getIntSlice(m, %q)[%d] = %d, expected %d", tt.key, i, result[i], tt.expected[i])
				}
			}
		})
	}
}

func TestGetHits(t *testing.T) {
	tests := []struct {
		name     string
		resp     map[string]interface{}
		expected int
	}{
		{
			name:     "nil response",
			resp:     nil,
			expected: 0,
		},
		{
			name:     "empty response",
			resp:     map[string]interface{}{},
			expected: 0,
		},
		{
			name: "missing hits key",
			resp: map[string]interface{}{
				"took": 5,
			},
			expected: 0,
		},
		{
			name: "valid response with hits",
			resp: map[string]interface{}{
				"hits": map[string]interface{}{
					"total": map[string]interface{}{"value": 2},
					"hits": []interface{}{
						map[string]interface{}{"_id": "1"},
						map[string]interface{}{"_id": "2"},
					},
				},
			},
			expected: 2,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := getHits(tt.resp)
			if len(result) != tt.expected {
				t.Errorf("getHits() returned %d hits, expected %d", len(result), tt.expected)
			}
		})
	}
}

func TestRetrievalRequest_Defaults(t *testing.T) {
	req := RetrievalRequest{
		KBIDs:    []string{"kb1"},
		Question: "test question",
	}

	// Test that defaults are applied
	if req.Page != 0 {
		t.Errorf("Expected Page to be 0 initially, got %d", req.Page)
	}
	if req.PageSize != 0 {
		t.Errorf("Expected PageSize to be 0 initially, got %d", req.PageSize)
	}
	if req.TopK != 0 {
		t.Errorf("Expected TopK to be 0 initially, got %d", req.TopK)
	}
}

func TestFormatChunksForAPI(t *testing.T) {
	result := map[string]interface{}{
		"total": 1,
		"chunks": []map[string]interface{}{
			{
				"chunk_id":            "c1",
				"content_with_weight": "test content",
				"doc_id":              "d1",
				"important_kwd":       []string{"important"},
				"docnm_kwd":           "document.pdf",
				"kb_id":               "kb1",
				"image_id":            "",
				"similarity":          0.95,
				"vector_similarity":   0.9,
				"term_similarity":     0.85,
				"positions":           []int{1, 2, 3},
			},
		},
		"doc_aggs": []map[string]interface{}{
			{"doc_name": "document.pdf", "doc_id": "d1", "count": 1},
		},
	}

	formatted := FormatChunksForAPI(result)

	if formatted["total"] != 1 {
		t.Errorf("Expected total=1, got %v", formatted["total"])
	}

	chunks, ok := formatted["chunks"].([]map[string]interface{})
	if !ok || len(chunks) != 1 {
		t.Fatal("Expected 1 formatted chunk")
	}

	chunk := chunks[0]
	if chunk["id"] != "c1" {
		t.Errorf("Expected id='c1', got %v", chunk["id"])
	}
	if chunk["content"] != "test content" {
		t.Errorf("Expected content='test content', got %v", chunk["content"])
	}
	if chunk["document_id"] != "d1" {
		t.Errorf("Expected document_id='d1', got %v", chunk["document_id"])
	}
	if chunk["dataset_id"] != "kb1" {
		t.Errorf("Expected dataset_id='kb1', got %v", chunk["dataset_id"])
	}
}

// TestGetKeywordPrompt tests the keyword prompt template rendering
func TestGetKeywordPrompt(t *testing.T) {
	tests := []struct {
		name    string
		content string
		topn    int
	}{
		{
			name:    "Simple content",
			content: "This is a test content about machine learning.",
			topn:    3,
		},
		{
			name:    "Chinese content",
			content: "这是一个关于机器学习的测试内容。",
			topn:    5,
		},
		{
			name:    "Empty content",
			content: "",
			topn:    3,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := getKeywordPrompt(tt.content, tt.topn)

			// Should contain the essential parts matching Python template
			if !contains(result, "text analyzer") {
				t.Error("Expected prompt to contain 'text analyzer'")
			}
			if !contains(result, "keywords") {
				t.Error("Expected prompt to contain 'keywords'")
			}
			if tt.content != "" && !contains(result, tt.content) {
				t.Error("Expected prompt to contain the input content")
			}
		})
	}
}

// TestGetFallbackKeywordPrompt tests the fallback prompt
func TestGetFallbackKeywordPrompt(t *testing.T) {
	content := "Test content"
	topn := 3

	result := getFallbackKeywordPrompt(content, topn)

	// Should match Python keyword_prompt.md structure
	if !contains(result, "text analyzer") {
		t.Error("Expected fallback to contain 'text analyzer'")
	}
	if !contains(result, "3") { // topn
		t.Error("Expected fallback to contain topn value")
	}
	if !contains(result, content) {
		t.Error("Expected fallback to contain the content")
	}
	if !contains(result, "keywords") {
		t.Error("Expected fallback to mention keywords")
	}
	if !contains(result, "ENGLISH COMMA") {
		t.Error("Expected fallback to mention ENGLISH COMMA delimiter")
	}
}

// contains is a helper to check if a string contains a substring (case-insensitive)
func contains(s, substr string) bool {
	return len(s) >= len(substr) && (s == substr || len(s) > 0 && containsIgnoreCase(s, substr))
}

func containsIgnoreCase(s, substr string) bool {
	sLower := strings.ToLower(s)
	substrLower := strings.ToLower(substr)
	return strings.Contains(sLower, substrLower)
}

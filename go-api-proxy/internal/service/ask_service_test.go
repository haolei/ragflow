package service

import (
	"strings"
	"testing"

	"go-api-proxy/internal/model"
)

func TestAskRequest_Fields(t *testing.T) {
	// Test the simplified AskRequest (for /ask endpoint)
	req := AskRequest{
		Question: "What is RAG?",
		KBIDs:    []string{"kb1", "kb2"},
		SearchID: "search-123",
		UserID:   "user-123",
	}

	if req.Question != "What is RAG?" {
		t.Errorf("Expected Question='What is RAG?', got %q", req.Question)
	}
	if len(req.KBIDs) != 2 {
		t.Errorf("Expected 2 KBIDs, got %d", len(req.KBIDs))
	}
	if req.SearchID != "search-123" {
		t.Errorf("Expected SearchID='search-123', got %q", req.SearchID)
	}
	if req.UserID != "user-123" {
		t.Errorf("Expected UserID='user-123', got %q", req.UserID)
	}
}

func TestDialogAskRequest_Fields(t *testing.T) {
	// Test DialogAskRequest (for dialog-based chat)
	req := DialogAskRequest{
		Question:  "What is RAG?",
		SessionID: "session-123",
		Stream:    true,
		DocIDs:    []string{"doc1", "doc2"},
		Quote:     true,
		KBIDs:     []string{"kb1", "kb2"},
		DialogID:  "dialog-123",
	}

	if req.Question != "What is RAG?" {
		t.Errorf("Expected Question='What is RAG?', got %q", req.Question)
	}
	if req.SessionID != "session-123" {
		t.Errorf("Expected SessionID='session-123', got %q", req.SessionID)
	}
	if !req.Stream {
		t.Error("Expected Stream=true")
	}
	if len(req.DocIDs) != 2 || req.DocIDs[0] != "doc1" || req.DocIDs[1] != "doc2" {
		t.Errorf("Expected DocIDs=['doc1', 'doc2'], got %v", req.DocIDs)
	}
	if !req.Quote {
		t.Error("Expected Quote=true")
	}
	if len(req.KBIDs) != 2 {
		t.Errorf("Expected 2 KBIDs, got %d", len(req.KBIDs))
	}
	if req.DialogID != "dialog-123" {
		t.Errorf("Expected DialogID='dialog-123', got %q", req.DialogID)
	}
}

func TestAskResponse_Fields(t *testing.T) {
	resp := AskResponse{
		Answer:    "This is the answer",
		ID:        "resp-123",
		SessionID: "session-456",
		CreatedAt: 1234567890.0,
		Thought:   "Thinking...",
	}

	if resp.Answer != "This is the answer" {
		t.Errorf("Expected Answer='This is the answer', got %q", resp.Answer)
	}
	if resp.ID != "resp-123" {
		t.Errorf("Expected ID='resp-123', got %q", resp.ID)
	}
	if resp.SessionID != "session-456" {
		t.Errorf("Expected SessionID='session-456', got %q", resp.SessionID)
	}
}

func TestSSEMessage_Fields(t *testing.T) {
	msg := SSEMessage{
		Code:    200,
		Message: "OK",
		Data:    map[string]string{"key": "value"},
	}

	if msg.Code != 200 {
		t.Errorf("Expected Code=200, got %d", msg.Code)
	}
	if msg.Message != "OK" {
		t.Errorf("Expected Message='OK', got %q", msg.Message)
	}
	if msg.Data == nil {
		t.Error("Expected Data to be set")
	}
}

func TestFormatKnowledgePrompt(t *testing.T) {
	ref := &model.Reference{
		Chunks: []model.Chunk{
			{
				ChunkID:           "c1",
				ContentWithWeight: "Paris is the capital of France.",
				DocID:             "d1",
				DocnmKwd:          "geography.pdf",
			},
			{
				ChunkID:           "c2",
				ContentWithWeight: "The Eiffel Tower is in Paris.",
				DocID:             "d2",
				DocnmKwd:          "landmarks.pdf",
			},
		},
	}

	result := formatKnowledgePrompt(ref, 5000)

	if len(result) != 2 {
		t.Fatalf("Expected 2 knowledge entries, got %d", len(result))
	}

	// Check that content is included
	if !strings.Contains(result[0], "Paris is the capital of France") {
		t.Error("Expected first entry to contain Paris content")
	}
	if !strings.Contains(result[1], "The Eiffel Tower is in Paris") {
		t.Error("Expected second entry to contain Eiffel Tower content")
	}

	// Check that IDs are present
	if !strings.Contains(result[0], "ID: 0") {
		t.Error("Expected first entry to have ID: 0")
	}
	if !strings.Contains(result[1], "ID: 1") {
		t.Error("Expected second entry to have ID: 1")
	}
}

func TestFormatKnowledgePrompt_NilReference(t *testing.T) {
	result := formatKnowledgePrompt(nil, 5000)
	if result != nil {
		t.Errorf("Expected nil for nil reference, got %v", result)
	}
}

func TestFormatKnowledgePrompt_EmptyChunks(t *testing.T) {
	ref := &model.Reference{
		Chunks: []model.Chunk{},
	}
	result := formatKnowledgePrompt(ref, 5000)
	if result != nil {
		t.Errorf("Expected nil for empty chunks, got %v", result)
	}
}

func TestFormatKnowledgePrompt_TokenLimit(t *testing.T) {
	// Create many chunks to test token limiting
	chunks := make([]model.Chunk, 100)
	for i := 0; i < 100; i++ {
		chunks[i] = model.Chunk{
			ChunkID:           "c" + string(rune(i)),
			ContentWithWeight: strings.Repeat("word ", 100), // ~100 tokens per chunk
			DocID:             "d" + string(rune(i)),
		}
	}

	ref := &model.Reference{Chunks: chunks}

	// Set a low token limit
	result := formatKnowledgePrompt(ref, 500)

	// Should be limited, not all 100 chunks
	if len(result) >= 100 {
		t.Errorf("Expected token limiting to reduce chunks, got %d entries", len(result))
	}
}

func TestInsertCitations(t *testing.T) {
	// Test that existing citations are preserved
	answer := "This is a fact [ID:0]. Another fact [ID:1]."
	ref := &model.Reference{
		Chunks: []model.Chunk{
			{ChunkID: "c1", Content: "test"},
		},
	}

	result := insertCitations(answer, ref)
	// Should not modify answer that already has citations
	if result != answer {
		t.Errorf("Expected citations to be preserved, got %q", result)
	}
}

func TestInsertCitations_NilReference(t *testing.T) {
	answer := "Test answer"
	result := insertCitations(answer, nil)
	if result != answer {
		t.Errorf("Expected answer unchanged for nil ref, got %q", result)
	}
}

func TestGetDefaultPromptConfig(t *testing.T) {
	config := getDefaultPromptConfig()

	if config.System == "" {
		t.Error("Expected System prompt to be set")
	}
	if config.Prologue == "" {
		t.Error("Expected Prologue to be set")
	}
	if !config.Quote {
		t.Error("Expected Quote to be true by default")
	}
	if len(config.Parameters) == 0 {
		t.Error("Expected at least one parameter")
	}

	// Check that knowledge parameter exists
	hasKnowledge := false
	for _, p := range config.Parameters {
		if p.Key == "knowledge" {
			hasKnowledge = true
			break
		}
	}
	if !hasKnowledge {
		t.Error("Expected 'knowledge' parameter in default config")
	}
}

func TestGetDefaultSystemPrompt(t *testing.T) {
	prompt := getDefaultSystemPrompt()

	if !strings.Contains(prompt, "knowledge base") {
		t.Error("Expected system prompt to mention knowledge base")
	}
	if !strings.Contains(prompt, "{knowledge}") {
		t.Error("Expected system prompt to have {knowledge} placeholder")
	}
}

func TestGetCitationPrompt(t *testing.T) {
	prompt := getCitationPrompt()

	if !strings.Contains(prompt, "Citation") {
		t.Error("Expected citation prompt to mention Citation")
	}
	if !strings.Contains(prompt, "[ID:") {
		t.Error("Expected citation prompt to show ID format")
	}
}

func TestAskRequest_Defaults(t *testing.T) {
	req := AskRequest{}

	// Check zero values for simplified AskRequest
	if req.Question != "" {
		t.Error("Expected empty Question by default")
	}
	if len(req.KBIDs) != 0 {
		t.Error("Expected empty KBIDs by default")
	}
	if req.SearchID != "" {
		t.Error("Expected empty SearchID by default")
	}
	if req.UserID != "" {
		t.Error("Expected empty UserID by default")
	}
}

func TestDialogAskRequest_Defaults(t *testing.T) {
	req := DialogAskRequest{}

	// Check zero values for DialogAskRequest
	if req.Question != "" {
		t.Error("Expected empty Question by default")
	}
	if req.Stream {
		t.Error("Expected Stream=false by default")
	}
	if req.Quote {
		t.Error("Expected Quote=false by default")
	}
}

// TestIsChinese tests the isChinese function for Chinese character detection
func TestIsChinese(t *testing.T) {
	tests := []struct {
		name     string
		char     rune
		expected bool
	}{
		{"Chinese character 中", '中', true},
		{"Chinese character 国", '国', true},
		{"Chinese character 文", '文', true},
		{"ASCII letter a", 'a', false},
		{"ASCII letter Z", 'Z', false},
		{"Number 5", '5', false},
		{"Space", ' ', false},
		{"Punctuation .", '.', false},
		{"Japanese Hiragana あ", 'あ', false},
		{"Korean Hangul 한", '한', false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := isChinese(tt.char)
			if result != tt.expected {
				t.Errorf("isChinese(%q) = %v, expected %v", tt.char, result, tt.expected)
			}
		})
	}
}

// TestIsChineseText tests the isChineseText function for text detection
func TestIsChineseText(t *testing.T) {
	tests := []struct {
		name     string
		text     string
		expected bool
	}{
		{"Pure Chinese", "这是中文测试", true},
		{"Pure English", "This is English", false},
		{"Mixed mostly Chinese", "这是测试test", true},         // >20% Chinese
		{"Mixed mostly English", "This is 中文", false},        // <20% Chinese
		{"Empty string", "", false},
		{"Numbers only", "12345", false},
		{"Punctuation only", "...,,,", false},
		{"Chinese with punctuation", "中文，测试。", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := isChineseText(tt.text)
			if result != tt.expected {
				t.Errorf("isChineseText(%q) = %v, expected %v", tt.text, result, tt.expected)
			}
		})
	}
}

// TestTokenize tests the tokenize function for English text
func TestTokenize(t *testing.T) {
	tests := []struct {
		name     string
		text     string
		expected []string
	}{
		{
			name:     "Simple English sentence",
			text:     "Hello World",
			expected: []string{"hello", "world"},
		},
		{
			name:     "English with punctuation",
			text:     "Hello, World!",
			expected: []string{"hello,", "world!"},
		},
		{
			name:     "Multiple spaces",
			text:     "Hello   World",
			expected: []string{"hello", "world"},
		},
		{
			name:     "Empty string",
			text:     "",
			expected: []string{},
		},
		{
			name:     "Single word",
			text:     "Hello",
			expected: []string{"hello"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := tokenize(tt.text)
			if len(result) != len(tt.expected) {
				t.Errorf("tokenize(%q) returned %d tokens, expected %d", tt.text, len(result), len(tt.expected))
				return
			}
			for i, tok := range result {
				if tok != tt.expected[i] {
					t.Errorf("tokenize(%q)[%d] = %q, expected %q", tt.text, i, tok, tt.expected[i])
				}
			}
		})
	}
}

// TestTokenizeChinese tests the tokenizeChinese function for Chinese text
func TestTokenizeChinese(t *testing.T) {
	tests := []struct {
		name     string
		text     string
		expected []string
	}{
		{
			name:     "Pure Chinese",
			text:     "中文",
			expected: []string{"中", "文"},
		},
		{
			name:     "Chinese with English",
			text:     "测试test文本",
			expected: []string{"测", "试", "test", "文", "本"},
		},
		{
			name:     "Chinese with spaces",
			text:     "中文 测试",
			expected: []string{"中", "文", "测", "试"},
		},
		{
			name:     "Mixed Chinese English with spaces",
			text:     "hello 世界 world",
			expected: []string{"hello", "世", "界", "world"},
		},
		{
			name:     "Empty string",
			text:     "",
			expected: []string{},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := tokenizeChinese(tt.text)
			if len(result) != len(tt.expected) {
				t.Errorf("tokenizeChinese(%q) returned %v, expected %v", tt.text, result, tt.expected)
				return
			}
			for i, tok := range result {
				if tok != tt.expected[i] {
					t.Errorf("tokenizeChinese(%q)[%d] = %q, expected %q", tt.text, i, tok, tt.expected[i])
				}
			}
		})
	}
}

// TestHybridSimilarity tests the hybridSimilarity function
func TestHybridSimilarity(t *testing.T) {
	pieceVec := []float64{1.0, 0.0, 0.0}
	chunkVecs := [][]float64{
		{1.0, 0.0, 0.0},  // identical
		{0.0, 1.0, 0.0},  // orthogonal
		{0.5, 0.5, 0.0},  // similar
	}
	pieceToks := []string{"hello", "world"}
	chunkToks := [][]string{
		{"hello", "world"},  // identical
		{"foo", "bar"},      // different
		{"hello", "test"},   // partial match
	}

	sims := hybridSimilarity(pieceVec, chunkVecs, pieceToks, chunkToks, 0.3, 0.7)

	if len(sims) != 3 {
		t.Errorf("Expected 3 similarities, got %d", len(sims))
	}

	// First chunk should have highest similarity (identical vector and tokens)
	if sims[0] < sims[1] || sims[0] < sims[2] {
		t.Errorf("Expected first chunk to have highest similarity, got %v", sims)
	}
}

// TestTokenSimilarity tests the tokenSimilarity function
func TestTokenSimilarity(t *testing.T) {
	aToks := []string{"hello", "world", "test"}
	bTokss := [][]string{
		{"hello", "world", "test"},  // identical
		{"foo", "bar", "baz"},       // completely different
		{"hello", "test"},           // partial match
	}

	sims := tokenSimilarity(aToks, bTokss)

	if len(sims) != 3 {
		t.Errorf("Expected 3 similarities, got %d", len(sims))
	}

	// First should be highest (identical)
	if sims[0] < 0.99 {
		t.Errorf("Expected first similarity close to 1.0, got %f", sims[0])
	}

	// Second should be near 0 (no match)
	if sims[1] > 0.01 {
		t.Errorf("Expected second similarity close to 0, got %f", sims[1])
	}
}

// TestDictSimilarity tests the dictSimilarity function
func TestDictSimilarity(t *testing.T) {
	tests := []struct {
		name     string
		qtwt     map[string]int
		dtwt     map[string]int
		expected float64
	}{
		{
			name:     "Identical",
			qtwt:     map[string]int{"a": 1, "b": 1},
			dtwt:     map[string]int{"a": 1, "b": 1},
			expected: 1.0,
		},
		{
			name:     "No overlap",
			qtwt:     map[string]int{"a": 1, "b": 1},
			dtwt:     map[string]int{"c": 1, "d": 1},
			expected: 0.0,
		},
		{
			name:     "Partial overlap",
			qtwt:     map[string]int{"a": 1, "b": 1},
			dtwt:     map[string]int{"a": 1, "c": 1},
			expected: 0.5,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := dictSimilarity(tt.qtwt, tt.dtwt)
			// Allow small epsilon for floating point comparison
			if result < tt.expected-0.01 || result > tt.expected+0.01 {
				t.Errorf("dictSimilarity() = %f, expected ~%f", result, tt.expected)
			}
		})
	}
}

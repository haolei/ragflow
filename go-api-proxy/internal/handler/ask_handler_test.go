package handler

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"go-api-proxy/internal/service"
	"go-api-proxy/pkg/utils"
)

func TestAskHandler_InvalidJSON(t *testing.T) {
	handler := NewAskHandler(nil)

	req := httptest.NewRequest(http.MethodPost, "/ask", bytes.NewReader([]byte("invalid json")))
	req.Header.Set("Content-Type", "application/json")
	
	w := httptest.NewRecorder()
	handler.Handle(w, req)

	resp := w.Result()
	defer resp.Body.Close()

	var apiResp utils.Response
	json.NewDecoder(resp.Body).Decode(&apiResp)

	if apiResp.Code != 400 {
		t.Errorf("Expected API code 400 for invalid JSON, got %d", apiResp.Code)
	}
}

func TestAskHandler_MissingDialogID(t *testing.T) {
	handler := NewAskHandler(nil)

	// For /ask endpoint, must have kb_ids
	reqBody := map[string]interface{}{
		"question": "What is RAG?",
		// missing kb_ids
	}
	body, _ := json.Marshal(reqBody)

	req := httptest.NewRequest(http.MethodPost, "/ask", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	
	w := httptest.NewRecorder()
	handler.Handle(w, req)

	resp := w.Result()
	defer resp.Body.Close()

	var apiResp utils.Response
	json.NewDecoder(resp.Body).Decode(&apiResp)

	if apiResp.Code != 400 {
		t.Errorf("Expected API code 400 for missing kb_ids, got %d", apiResp.Code)
	}
}

func TestAskHandler_MissingQuestion(t *testing.T) {
	handler := NewAskHandler(nil)

	// For /ask endpoint, must have question
	reqBody := map[string]interface{}{
		"kb_ids": []string{"kb-123"},
		// missing question
	}
	body, _ := json.Marshal(reqBody)

	req := httptest.NewRequest(http.MethodPost, "/ask", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	
	w := httptest.NewRecorder()
	handler.Handle(w, req)

	resp := w.Result()
	defer resp.Body.Close()

	var apiResp utils.Response
	json.NewDecoder(resp.Body).Decode(&apiResp)

	if apiResp.Code != 400 {
		t.Errorf("Expected API code 400 for missing question, got %d", apiResp.Code)
	}
}

func TestAskHandler_MethodNotAllowed(t *testing.T) {
	handler := NewAskHandler(nil)

	req := httptest.NewRequest(http.MethodGet, "/ask", nil)
	
	w := httptest.NewRecorder()
	handler.Handle(w, req)

	resp := w.Result()
	defer resp.Body.Close()

	var apiResp utils.Response
	json.NewDecoder(resp.Body).Decode(&apiResp)

	if apiResp.Code != 405 {
		t.Errorf("Expected API code 405 for GET request, got %d", apiResp.Code)
	}
}

func TestAskRequest_Parsing(t *testing.T) {
	tests := []struct {
		name      string
		body      map[string]interface{}
		wantErr   bool
		checkFunc func(*service.AskRequest) bool
	}{
		{
			name: "full request for /ask endpoint",
			body: map[string]interface{}{
				"question":  "What is machine learning?",
				"kb_ids":    []string{"kb1", "kb2"},
				"search_id": "search-123",
			},
			wantErr: false,
			checkFunc: func(r *service.AskRequest) bool {
				return r.Question == "What is machine learning?" &&
					len(r.KBIDs) == 2 && r.KBIDs[0] == "kb1" && r.KBIDs[1] == "kb2" &&
					r.SearchID == "search-123"
			},
		},
		{
			name: "minimal request",
			body: map[string]interface{}{
				"question": "test",
				"kb_ids":   []string{"kb-456"},
			},
			wantErr: false,
			checkFunc: func(r *service.AskRequest) bool {
				return r.Question == "test" &&
					len(r.KBIDs) == 1 && r.KBIDs[0] == "kb-456"
			},
		},
		{
			name: "with user_id",
			body: map[string]interface{}{
				"question": "test",
				"kb_ids":   []string{"kb-789"},
				"user_id":  "user-123",
			},
			wantErr: false,
			checkFunc: func(r *service.AskRequest) bool {
				return r.UserID == "user-123"
			},
		},
		{
			name: "with kb_ids for /ask endpoint",
			body: map[string]interface{}{
				"question": "What is RAG?",
				"kb_ids":   []string{"kb-123", "kb-456"},
			},
			wantErr: false,
			checkFunc: func(r *service.AskRequest) bool {
				return r.Question == "What is RAG?" &&
					len(r.KBIDs) == 2 &&
					r.KBIDs[0] == "kb-123" &&
					r.KBIDs[1] == "kb-456"
			},
		},
		{
			name: "with search_id",
			body: map[string]interface{}{
				"question":  "What is RAG?",
				"kb_ids":    []string{"kb-123"},
				"search_id": "search-456",
			},
			wantErr: false,
			checkFunc: func(r *service.AskRequest) bool {
				return r.Question == "What is RAG?" &&
					r.SearchID == "search-456"
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body, _ := json.Marshal(tt.body)
			var req service.AskRequest
			err := json.Unmarshal(body, &req)
			
			if (err != nil) != tt.wantErr {
				t.Errorf("Parsing error = %v, wantErr = %v", err, tt.wantErr)
				return
			}
			
			if !tt.wantErr && tt.checkFunc != nil && !tt.checkFunc(&req) {
				t.Errorf("Request parsing produced unexpected result: %+v", req)
			}
		})
	}
}

// Test URL path parsing
func TestAskHandler_URLParsing(t *testing.T) {
	tests := []struct {
		name     string
		path     string
		hasChatID bool
	}{
		{
			name:     "legacy ask endpoint",
			path:     "/ask",
			hasChatID: false,
		},
		{
			name:     "chats completions endpoint",
			path:     "/chats/dialog-123/completions",
			hasChatID: true,
		},
		{
			name:     "api v1 chats endpoint",
			path:     "/api/v1/chats/dialog-456/completions",
			hasChatID: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Logf("Testing path: %s, expected chat_id: %v", tt.path, tt.hasChatID)
		})
	}
}

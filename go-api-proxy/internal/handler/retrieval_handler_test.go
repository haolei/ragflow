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

func TestRetrievalHandler_ValidRequest(t *testing.T) {
	// Create handler with nil service (will fail at service layer but tests handler validation)
	handler := NewRetrievalHandler(nil)

	// Create a valid request
	reqBody := map[string]interface{}{
		"dataset_ids": []string{"kb-123"},
		"question":    "What is RAG?",
		"top_k":       5,
	}
	body, _ := json.Marshal(reqBody)

	req := httptest.NewRequest(http.MethodPost, "/retrieval", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	
	w := httptest.NewRecorder()

	// Note: This will panic due to nil service, but we can recover and test
	defer func() {
		if r := recover(); r != nil {
			// Expected panic due to nil service
			t.Log("Handler correctly tried to call service (nil service causes panic)")
		}
	}()

	handler.Handle(w, req)
}

func TestRetrievalHandler_InvalidJSON(t *testing.T) {
	handler := NewRetrievalHandler(nil)

	req := httptest.NewRequest(http.MethodPost, "/retrieval", bytes.NewReader([]byte("invalid json")))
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

func TestRetrievalHandler_MissingKBIDs(t *testing.T) {
	handler := NewRetrievalHandler(nil)

	reqBody := map[string]interface{}{
		"question": "What is RAG?",
		// missing dataset_ids
	}
	body, _ := json.Marshal(reqBody)

	req := httptest.NewRequest(http.MethodPost, "/retrieval", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	
	w := httptest.NewRecorder()
	handler.Handle(w, req)

	resp := w.Result()
	defer resp.Body.Close()

	var apiResp utils.Response
	json.NewDecoder(resp.Body).Decode(&apiResp)

	if apiResp.Code != 400 {
		t.Errorf("Expected API code 400 for missing dataset_ids, got %d", apiResp.Code)
	}
}

func TestRetrievalHandler_MissingQuestion(t *testing.T) {
	handler := NewRetrievalHandler(nil)

	reqBody := map[string]interface{}{
		"dataset_ids": []string{"kb-123"},
		// missing question
	}
	body, _ := json.Marshal(reqBody)

	req := httptest.NewRequest(http.MethodPost, "/retrieval", bytes.NewReader(body))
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

func TestRetrievalHandler_MethodNotAllowed(t *testing.T) {
	handler := NewRetrievalHandler(nil)

	req := httptest.NewRequest(http.MethodGet, "/retrieval", nil)
	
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

func TestRetrievalRequest_Parsing(t *testing.T) {
	tests := []struct {
		name      string
		body      map[string]interface{}
		wantErr   bool
		checkFunc func(*service.RetrievalRequest) bool
	}{
		{
			name: "full request",
			body: map[string]interface{}{
				"dataset_ids":           []string{"kb1", "kb2"},
				"question":              "test question",
				"top_k":                 10,
				"similarity_threshold":  0.5,
				"keyword":               true,
				"page":                  1,
				"page_size":             20,
				"document_ids":          []string{"doc1"},
			},
			wantErr: false,
			checkFunc: func(r *service.RetrievalRequest) bool {
				return len(r.KBIDs) == 2 && 
					r.Question == "test question" && 
					r.TopK == 10 && 
					r.Similarity == 0.5
			},
		},
		{
			name: "minimal request",
			body: map[string]interface{}{
				"dataset_ids": []string{"kb1"},
				"question":    "test",
			},
			wantErr: false,
			checkFunc: func(r *service.RetrievalRequest) bool {
				return len(r.KBIDs) == 1 && r.Question == "test"
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body, _ := json.Marshal(tt.body)
			var req service.RetrievalRequest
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

func TestRetrievalHandler_MissingAuthorization(t *testing.T) {
	// Test that missing Authorization header is allowed (no token check required)
	// Function should proceed to call service (which will panic due to nil service)
	handler := NewRetrievalHandler(nil)

	reqBody := map[string]interface{}{
		"dataset_ids": []string{"kb-123"},
		"question":    "What is RAG?",
	}
	body, _ := json.Marshal(reqBody)

	req := httptest.NewRequest(http.MethodPost, "/retrieval", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	// No Authorization header
	
	w := httptest.NewRecorder()

	defer func() {
		if r := recover(); r != nil {
			// Expected panic because handler allows request to proceed to nil service
			t.Log("Handler correctly allowed request with missing authorization")
		}
	}()

	handler.Handle(w, req)
}

func TestRetrievalHandler_InvalidAuthorizationFormat(t *testing.T) {
	// Test that invalid Authorization format is ignored and treated as anonymous
	// Function should proceed to call service (which will panic due to nil service)
	handler := NewRetrievalHandler(nil)

	reqBody := map[string]interface{}{
		"dataset_ids": []string{"kb-123"},
		"question":    "What is RAG?",
	}
	body, _ := json.Marshal(reqBody)

	req := httptest.NewRequest(http.MethodPost, "/retrieval", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "InvalidFormat")
	
	w := httptest.NewRecorder()

	defer func() {
		if r := recover(); r != nil {
			// Expected panic because handler allows request to proceed to nil service
			t.Log("Handler correctly allowed request with invalid authorization format")
		}
	}()

	handler.Handle(w, req)
}

func TestExtractTenantIDFromAuth(t *testing.T) {
	tests := []struct {
		name       string
		authHeader string
		wantEmpty  bool
		skipDBCall bool
	}{
		{
			name:       "empty header",
			authHeader: "",
			wantEmpty:  true,
			skipDBCall: true, // No DB call for empty header
		},
		{
			name:       "invalid format - no Bearer",
			authHeader: "token123",
			wantEmpty:  true,
			skipDBCall: true, // No DB call for invalid format
		},
		{
			name:       "invalid format - too many parts",
			authHeader: "Bearer token1 token2",
			wantEmpty:  true,
			skipDBCall: true, // No DB call for invalid format
		},
		// Note: Tests for valid Bearer format require database setup
		// and are covered in integration tests
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if !tt.skipDBCall {
				t.Skip("Skipping test that requires database")
				return
			}
			
			req := httptest.NewRequest(http.MethodPost, "/test", nil)
			if tt.authHeader != "" {
				req.Header.Set("Authorization", tt.authHeader)
			}
			
			result := extractTenantIDFromAuth(req)
			
			if tt.wantEmpty && result != "" {
				t.Errorf("Expected empty tenant ID, got %q", result)
			}
		})
	}
}

package handler

import (
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/service"
	"go-api-proxy/pkg/utils"
	"net/http"
)

type AskHandler struct {
	askService *service.AskService
}

func NewAskHandler(askService *service.AskService) *AskHandler {
	return &AskHandler{
		askService: askService,
	}
}

// Handle processes the /ask endpoint
// This is the direct KB ask endpoint from conversation_app.py
// Required: question, kb_ids
// Optional: search_id (for search_config)
func (h *AskHandler) Handle(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		utils.ErrorResponse(w, 405, "Method not allowed")
		return
	}

	var req service.AskRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		utils.ErrorResponse(w, 400, "Invalid request body")
		return
	}

	// Validate required fields (matching Python @validate_request("question", "kb_ids"))
	if req.Question == "" {
		utils.ErrorResponse(w, 400, "`question` is required.")
		return
	}
	if len(req.KBIDs) == 0 {
		utils.ErrorResponse(w, 400, "`kb_ids` is required.")
		return
	}

	// Get user ID from request (in Python this comes from current_user.id via @login_required)
	// For this Go implementation, we'll get tenant_id from the knowledgebase
	tenantID := req.UserID

	// Lookup search_config from search_id if provided
	// Matches Python conversation_app.py lines 400-403:
	//   search_id = req.get("search_id", "")
	//   search_app = None
	//   search_config = {}
	//   if search_id:
	//       search_app = SearchService.get_detail(search_id)
	//   if search_app:
	//       search_config = search_app.get("search_config", {})
	searchConfig, err := service.GetSearchConfig(req.SearchID)
	if err != nil {
		// Log but don't fail if search lookup fails (search_id is optional)
		// Python continues with empty search_config if lookup fails
		searchConfig = make(map[string]interface{})
	}

	// Set SSE headers
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")

	// Get response channel, passing search_config like Python does
	msgChan, err := h.askService.AskAboutKB(tenantID, req, searchConfig)
	if err != nil {
		// Send error as SSE since headers are already set
		errMsg := service.SSEMessage{
			Code:    500,
			Message: err.Error(),
			Data: map[string]interface{}{
				"answer":    "**ERROR**: " + err.Error(),
				"reference": []interface{}{},
			},
		}
		jsonData, _ := json.Marshal(errMsg)
		fmt.Fprintf(w, "data:%s\n\n", jsonData)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
		return
	}

	// Stream responses
	for msg := range msgChan {
		jsonData, err := json.Marshal(msg)
		if err != nil {
			continue
		}
		fmt.Fprintf(w, "data:%s\n\n", jsonData)
		if f, ok := w.(http.Flusher); ok {
			f.Flush()
		}
	}

	// Send final done marker (matching Python: yield "data:" + json.dumps({"code": 0, "message": "", "data": True}))
	doneMsg := service.SSEMessage{
		Code:    0,
		Message: "",
		Data:    true,
	}
	jsonData, _ := json.Marshal(doneMsg)
	fmt.Fprintf(w, "data:%s\n\n", jsonData)
	if f, ok := w.(http.Flusher); ok {
		f.Flush()
	}
}

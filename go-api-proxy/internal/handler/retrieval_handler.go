package handler

import (
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/service"
	"go-api-proxy/pkg/utils"
	"net/http"
	"strings"
)

type RetrievalHandler struct {
	retrievalService *service.RetrievalService
}

func NewRetrievalHandler(retrievalService *service.RetrievalService) *RetrievalHandler {
	return &RetrievalHandler{
		retrievalService: retrievalService,
	}
}

func (h *RetrievalHandler) Handle(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		utils.ErrorResponse(w, 405, "Method not allowed")
		return
	}

	var req service.RetrievalRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		utils.ErrorResponse(w, 400, "Invalid request body")
		return
	}

	if len(req.KBIDs) == 0 {
		utils.ErrorResponse(w, 400, "`dataset_ids` is required.")
		return
	}
	
	if req.Question == "" {
		utils.ErrorResponse(w, 400, "`question` is required.")
		return
	}

	// Extract tenant_id from Authorization header if present
	// Note: Prompt requirement says "no token check required" for this endpoint
	// So we allow empty tenantID (will be derived from KB later)
	tenantID := extractTenantIDFromAuth(r)
	
	// If tenantID is present (token provided and valid), we check ownership
	if tenantID != "" {
		for _, kbID := range req.KBIDs {
			if !service.IsKBAccessibleByTenant(kbID, tenantID) {
				utils.ErrorResponse(w, 403, fmt.Sprintf("You don't own the dataset %s.", kbID))
				return
			}
		}
	}
	// If no token provided, we skip ownership check here. 
	// The service will derive tenantID from the KB itself.
	// This implies assuming the caller is authorized if they know the KB ID (internal proxy usage).

	// Call retrieval service
	result, err := h.retrievalService.Retrieve(tenantID, req)
	if err != nil {
		if err.Error() == "no knowledgebase found" {
			utils.ErrorResponse(w, 400, "Dataset not found.")
			return
		}
		if err.Error() == "datasets use different embedding models" {
			utils.JSONResponse(w, 102, "Datasets use different embedding models.", nil)
			return
		}
		// Handle document scope validation errors
		if strings.HasPrefix(err.Error(), "the datasets don't own the document") {
			utils.ErrorResponse(w, 400, err.Error())
			return
		}
		utils.ErrorResponse(w, 500, err.Error())
		return
	}

	// Format response to match Python API
	formattedResult := service.FormatChunksForAPI(result)
	// Python get_result() uses empty message string by default for retrieval endpoint
	utils.JSONResponse(w, 0, "", formattedResult)
}

// extractTenantIDFromAuth extracts tenant/user ID from Authorization header
// Matches Python @token_required which validates API token and extracts user_id
func extractTenantIDFromAuth(r *http.Request) string {
	authHeader := r.Header.Get("Authorization")
	if authHeader == "" {
		return ""
	}
	
	parts := strings.Split(authHeader, " ")
	if len(parts) != 2 || strings.ToLower(parts[0]) != "bearer" {
		return ""
	}
	
	token := parts[1]
	
	// Look up the API token to get tenant_id (matches Python APIToken.query)
	tenantID, err := service.GetTenantIDFromAPIToken(token)
	if err != nil {
		return ""
	}
	
	return tenantID
}

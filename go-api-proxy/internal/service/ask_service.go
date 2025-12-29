package service

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/model"
	"go-api-proxy/internal/storage"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"text/template"
	"time"

	"github.com/google/uuid"
	"github.com/pkoukk/tiktoken-go"
)

// ptrBool returns a pointer to a bool value
func ptrBool(b bool) *bool {
	return &b
}

type AskService struct {
	retrievalService *RetrievalService
	llmService       *LLMService
}

func NewAskService(retrievalService *RetrievalService, llmService *LLMService) *AskService {
	return &AskService{
		retrievalService: retrievalService,
		llmService:       llmService,
	}
}

// Search config TTL cache (15 minutes)
var searchConfigCache = storage.NewTTLCache[map[string]interface{}](15 * time.Minute)

// GetSearchConfig looks up search_config from search_id
// Matches Python: search_app = SearchService.get_detail(search_id)
//                 search_config = search_app.get("search_config", {})
func GetSearchConfig(searchID string) (map[string]interface{}, error) {
	if searchID == "" {
		return make(map[string]interface{}), nil
	}
	
	// Check cache first
	if cached, ok := searchConfigCache.Get(searchID); ok {
		return cached, nil
	}

	var search model.Search
	if err := storage.DB.Where("id = ? AND status = ?", searchID, "1").First(&search).Error; err != nil {
		return nil, err
	}
	
	// Parse search_config JSON
	var cfg map[string]interface{}
	if err := json.Unmarshal([]byte(search.SearchConfig), &cfg); err != nil {
		return nil, err
	}
	
	searchConfigCache.Set(searchID, cfg)
	return cfg, nil
}

// AskRequest matches the Python /ask endpoint from conversation_app.py
// Python /ask endpoint only accepts: question, kb_ids, search_id
// All other parameters come from search_config looked up via search_id
type AskRequest struct {
	Question string   `json:"question"`  // Required
	KBIDs    []string `json:"kb_ids"`    // Required
	SearchID string   `json:"search_id"` // Optional - used to load search_config
	UserID   string   `json:"user_id"`   // For tenant resolution (from auth in Python)
}

// DialogAskRequest is for dialog-based chat (the /chats/{chat_id}/completions endpoint)
// This has more parameters than the simple /ask endpoint
type DialogAskRequest struct {
	Question          string                 `json:"question"`
	SessionID         string                 `json:"session_id"`
	Stream            bool                   `json:"stream"`
	Name              string                 `json:"name"`
	UserID            string                 `json:"user_id"`
	DocIDs            []string               `json:"doc_ids"`
	Quote             bool                   `json:"quote"`
	MetadataCondition map[string]interface{} `json:"metadata_condition"`
	KBIDs             []string               `json:"kb_ids"`
	DialogID          string                 `json:"dialog_id"`
}

// AskResponse represents a streaming response chunk
type AskResponse struct {
	Answer      string           `json:"answer"`
	Reference   *model.Reference `json:"reference"`
	AudioBinary []byte           `json:"audio_binary,omitempty"`
	Prompt      string           `json:"prompt,omitempty"`
	ID          string           `json:"id,omitempty"`
	SessionID   string           `json:"session_id,omitempty"`
	CreatedAt   float64          `json:"created_at,omitempty"`
	Thought     string           `json:"thought,omitempty"`
}

// SSEMessage represents a server-sent event message
type SSEMessage struct {
	Code    int         `json:"code"`
	Message string      `json:"message,omitempty"`
	Data    interface{} `json:"data"`
}

// makeErrorSSEMessage creates an error SSE message matching Python format
// Python: yield "data:" + json.dumps({"code": 500, "message": str(e), "data": {"answer": "**ERROR**: " + str(e), "reference": []}})
func makeErrorSSEMessage(code int, message string) SSEMessage {
	return SSEMessage{
		Code:    code,
		Message: message,
		Data: map[string]interface{}{
			"answer":    "**ERROR**: " + message,
			"reference": []interface{}{},
		},
	}
}

// Ask handles dialog-based chat (the /chats/{chat_id}/completions endpoint)
func (s *AskService) Ask(tenantID string, chatID string, req DialogAskRequest) (<-chan SSEMessage, error) {
	outChan := make(chan SSEMessage)
	
	go func() {
		defer close(outChan)
		
		// Set defaults
		if req.Name == "" {
			req.Name = "New session"
		}
		if !req.Stream {
			req.Stream = true // Default to streaming
		}
		// Quote is controlled by request (not forced)
		
		// 1. Get Dialog configuration
		var dialog model.Dialog
		if err := storage.DB.Where("id = ? AND status = '1'", chatID).First(&dialog).Error; err != nil {
			outChan <- SSEMessage{Code: 500, Message: fmt.Sprintf("Dialog not found: %v", err)}
			return
		}
		
		if tenantID == "" {
			tenantID = dialog.TenantID
		}
		
		// Parse dialog configuration
		var promptConfig model.PromptConfig
		if dialog.PromptConfig != "" {
			if err := json.Unmarshal([]byte(dialog.PromptConfig), &promptConfig); err != nil {
				log.Printf("Failed to parse prompt config: %v", err)
				promptConfig = getDefaultPromptConfig()
			}
		} else {
			promptConfig = getDefaultPromptConfig()
		}
		
		var llmSetting model.LLMSetting
		if dialog.LLMSetting != "" {
			json.Unmarshal([]byte(dialog.LLMSetting), &llmSetting)
		}
		
		// Parse KB IDs from dialog
		var kbIDs []string
		if dialog.KbIDs != "" {
			json.Unmarshal([]byte(dialog.KbIDs), &kbIDs)
		}
		if len(req.KBIDs) > 0 {
			kbIDs = append(kbIDs, req.KBIDs...)
		}
		
		// 2. Handle session
		var conv model.Conversation
		var messages []model.Message
		sessionID := req.SessionID
		isNewSession := false
		
		if sessionID == "" {
			// Create new session
			sessionID = uuid.New().String()
			isNewSession = true
			conv = model.Conversation{
				ID:        sessionID,
				DialogID:  chatID,
				Name:      req.Name,
				UserID:    req.UserID,
			}
			
			// Initial assistant message (prologue)
			prologue := promptConfig.Prologue
			if prologue == "" {
				prologue = "Hi! I'm your assistant. What can I do for you?"
			}
			
			messages = []model.Message{
				{Role: "assistant", Content: prologue, CreatedAt: float64(time.Now().Unix())},
			}
			msgJSON, _ := json.Marshal(messages)
			conv.Message = string(msgJSON)
			refJSON, _ := json.Marshal([]model.Reference{{}})
			conv.Reference = string(refJSON)
			
			if err := storage.DB.Create(&conv).Error; err != nil {
				outChan <- SSEMessage{Code: 500, Message: fmt.Sprintf("Failed to create session: %v", err)}
				return
			}
			
			// If no question provided, just return the prologue
			if req.Question == "" {
				outChan <- SSEMessage{
					Code: 0,
					Data: AskResponse{
						Answer:    prologue,
						Reference: &model.Reference{},
						SessionID: sessionID,
					},
				}
				outChan <- SSEMessage{Code: 0, Data: true}
				return
			}
		} else {
			// Load existing session
			if err := storage.DB.Where("id = ? AND dialog_id = ?", sessionID, chatID).First(&conv).Error; err != nil {
				outChan <- SSEMessage{Code: 500, Message: fmt.Sprintf("Session not found: %v", err)}
				return
			}
			
			// Parse existing messages
			if conv.Message != "" {
				json.Unmarshal([]byte(conv.Message), &messages)
			}
		}
		
		// If no question, return error
		if req.Question == "" {
			outChan <- SSEMessage{Code: 400, Message: "question is required"}
			return
		}
		
		// 3. Add user message
		userMsgID := uuid.New().String()
		userMsg := model.Message{
			Role:      "user",
			Content:   req.Question,
			ID:        userMsgID,
			CreatedAt: float64(time.Now().Unix()),
		}
		messages = append(messages, userMsg)
		
		// 4. Retrieve knowledge
		docIDs := req.DocIDs // DocIDs is now []string
		
		var kbinfos *model.Reference
		var knowledges []string
		
		if len(kbIDs) > 0 {
			// Build retrieval request
			retrievalReq := RetrievalRequest{
				KBIDs:            kbIDs,
				Question:         req.Question,
				Page:             1,
				PageSize:         dialog.TopN,
				TopK:             dialog.TopK,
				Similarity:       dialog.SimilarityThreshold,
				VectorSimilarity: dialog.VectorSimilarityWeight,
				DocIDs:           docIDs,
				RerankID:         dialog.RerankID,
				Highlight:        NewFlexibleBool(false),
			}
			
			if retrievalReq.PageSize <= 0 {
				retrievalReq.PageSize = 6
			}
			if retrievalReq.TopK <= 0 {
				retrievalReq.TopK = 1024
			}
			if retrievalReq.Similarity <= 0 {
				retrievalReq.Similarity = 0.2
			}
			if retrievalReq.VectorSimilarity <= 0 {
				retrievalReq.VectorSimilarity = 0.3
			}
			
			var err error
			kbinfos, err = s.retrievalService.RetrieveForRAG(tenantID, retrievalReq)
			if err != nil {
				log.Printf("Retrieval failed: %v", err)
				kbinfos = &model.Reference{}
			}
			
			// Format knowledge for prompt
			knowledges = formatKnowledgePrompt(kbinfos, 8192) // TODO: get max_tokens from model config
		}
		
		if kbinfos == nil {
			kbinfos = &model.Reference{}
		}
		
		// 5. Check empty response
		if len(knowledges) == 0 && promptConfig.EmptyResponse != "" {
			emptyResp := promptConfig.EmptyResponse
			outChan <- SSEMessage{
				Code: 0,
				Data: AskResponse{
					Answer:    emptyResp,
					Reference: kbinfos,
					SessionID: sessionID,
					Prompt:    fmt.Sprintf("\n\n### Query:\n%s", req.Question),
				},
			}
			outChan <- SSEMessage{Code: 0, Data: true}
			return
		}
		
		// 6. Build prompt
		knowledgeText := ""
		if len(knowledges) > 0 {
			knowledgeText = "\n------\n" + strings.Join(knowledges, "\n\n------\n\n")
		}
		
		systemPrompt := promptConfig.System
		if systemPrompt == "" {
			systemPrompt = getDefaultSystemPrompt()
		}
		systemPrompt = strings.ReplaceAll(systemPrompt, "{knowledge}", knowledgeText)
		
		// Add citation instructions if quoting is enabled
		if len(knowledges) > 0 && promptConfig.Quote && req.Quote {
			systemPrompt += "\n\n" + getCitationPrompt()
		}
		
		// 7. Build messages for LLM
		llmMessages := []map[string]string{
			{"role": "system", "content": systemPrompt},
		}
		
		// Add conversation history (excluding system messages)
		for _, m := range messages {
			if m.Role == "system" {
				continue
			}
			// Skip initial assistant message if it's just the prologue
			if m.Role == "assistant" && len(llmMessages) == 1 {
				continue
			}
			// Remove citation markers from history
			content := regexp.MustCompile(`##\d+\$\$`).ReplaceAllString(m.Content, "")
			llmMessages = append(llmMessages, map[string]string{
				"role":    m.Role,
				"content": content,
			})
		}
		
		// 8. Get LLM config
		llmConfig, err := s.llmService.GetTenantLLM(tenantID, dialog.LLMID)
		if err != nil {
			// Try to find default chat model
			var tLLM model.TenantLLM
			if dbErr := storage.DB.Where("tenant_id = ? AND model_type = 'chat'", tenantID).First(&tLLM).Error; dbErr != nil {
				outChan <- SSEMessage{Code: 500, Message: fmt.Sprintf("No chat model found: %v", err)}
				return
			}
			llmConfig = &tLLM
		}
		
		// 9. Call LLM using new LLMClient
		// Create LLM client
		llmClient, err := storage.NewLLMClient(
			llmConfig.ApiBase,
			llmConfig.ApiKey,
			llmConfig.LLMName,
			llmConfig.LLMFactory,
			llmConfig.MaxTokens,
		)
		if err != nil {
			outChan <- SSEMessage{Code: 500, Message: fmt.Sprintf("Failed to create LLM client: %v", err)}
			return
		}
		
		// Build options from llmSetting (matching Python gen_conf)
		opts := &storage.ChatOptions{
			Stream: true,
		}
		
		// Python dialog.llm_setting parameters
		if llmSetting.Temperature > 0 {
			opts.Temperature = llmSetting.Temperature
		}
		if llmSetting.MaxTokens > 0 {
			opts.MaxCompletionTokens = llmSetting.MaxTokens
		}
		if llmSetting.TopP > 0 {
			opts.TopP = llmSetting.TopP
		}
		
		// Build langchaingo messages
		llmMsgs := storage.BuildMessages("", llmMessages)
		
		// Call streaming chat
		ctx := context.Background()
		textChan, errChan := llmClient.ChatCompletionStream(ctx, llmMsgs, opts)
		
		// Handle streaming errors in separate goroutine
		go func() {
			if err := <-errChan; err != nil {
				log.Printf("Streaming error: %v", err)
				outChan <- SSEMessage{Code: 500, Message: fmt.Sprintf("LLM streaming failed: %v", err)}
			}
		}()
		
		// 10. Stream response from textChan
		var fullAnswer strings.Builder
		assistantMsgID := uuid.New().String()
		
		for chunk := range textChan {
			if chunk == "" {
				continue
			}
			
			// Directly use chunk from textChan (already parsed by langchaingo)
			fullAnswer.WriteString(chunk)
			
			outChan <- SSEMessage{
				Code: 0,
				Data: AskResponse{
					Answer:    fullAnswer.String(),
					Reference: kbinfos,
					ID:        assistantMsgID,
					SessionID: sessionID,
				},
			}
		}
		
		// 11. Post-process answer (insert citations if needed)
		finalAnswer := fullAnswer.String()
		if len(knowledges) > 0 && promptConfig.Quote && req.Quote {
			finalAnswer = insertCitations(finalAnswer, kbinfos)
		}
		
		// 12. Update conversation
		assistantMsg := model.Message{
			Role:      "assistant",
			Content:   finalAnswer,
			ID:        assistantMsgID,
			CreatedAt: float64(time.Now().Unix()),
		}
		messages = append(messages, assistantMsg)
		
		msgJSON, _ := json.Marshal(messages)
		conv.Message = string(msgJSON)
		
		// Update reference
		var refs []model.Reference
		if conv.Reference != "" {
			json.Unmarshal([]byte(conv.Reference), &refs)
		}
		refs = append(refs, *kbinfos)
		refJSON, _ := json.Marshal(refs)
		conv.Reference = string(refJSON)
		
		storage.DB.Save(&conv)
		
		// 13. Send final message
		outChan <- SSEMessage{
			Code: 0,
			Data: AskResponse{
				Answer:    finalAnswer,
				Reference: kbinfos,
				ID:        assistantMsgID,
				SessionID: sessionID,
			},
		}
		outChan <- SSEMessage{Code: 0, Data: true}
		
		// Log for debugging
		if isNewSession {
			log.Printf("Created new session %s for dialog %s", sessionID, chatID)
		}
	}()
	
	return outChan, nil
}

// isKBAccessible checks if a user has access to a knowledge base
// Matches Python KnowledgebaseService.accessible
func isKBAccessible(kbID, userID string) bool {
	var count int64
	err := storage.DB.Table("knowledgebase").
		Joins("JOIN user_tenant ON user_tenant.tenant_id = knowledgebase.tenant_id").
		Where("knowledgebase.id = ? AND user_tenant.user_id = ?", kbID, userID).
		Count(&count).Error
	if err != nil {
		return false
	}
	return count > 0
}

// extractModelName extracts the model name without factory suffix
// Matches Python TenantLLMService.split_model_name_and_factory
func extractModelName(embdID string) string {
	// Format is typically "model_name@factory" or just "model_name"
	parts := strings.Split(embdID, "@")
	return parts[0]
}

// applyMetaDataFilter applies metadata filtering rules and returns the filtered doc_ids
// Matches Python apply_meta_data_filter from common/metadata_utils.py
// Supports three modes: auto, semi_auto, manual
func (s *AskService) applyMetaDataFilter(
	metaDataFilter map[string]interface{},
	kbIDs []string,
	question string,
	tenantID string,
	baseDocIDs []string,
) ([]string, error) {
	docIDs := make([]string, len(baseDocIDs))
	copy(docIDs, baseDocIDs)

	method, _ := metaDataFilter["method"].(string)

	// Get metadata for the KBs
	metas, err := getMetaByKBs(kbIDs)
	if err != nil {
		return nil, fmt.Errorf("failed to get metadata: %v", err)
	}

	switch method {
	case "auto":
		// Generate filter conditions via LLM
		filters, err := s.genMetaFilter(metas, question, tenantID)
		if err != nil {
			log.Printf("Auto meta filter generation failed: %v", err)
			return docIDs, nil
		}
		logic := "and"
		if l, ok := filters["logic"].(string); ok {
			logic = l
		}
		conditions := extractConditions(filters)
		filteredIDs := metaFilter(metas, conditions, logic)
		docIDs = append(docIDs, filteredIDs...)
		if len(docIDs) == 0 {
			return nil, nil // Signal empty result for auto mode
		}

	case "semi_auto":
		// Generate conditions using selected metadata keys only
		selectedKeys, _ := metaDataFilter["semi_auto"].([]interface{})
		if len(selectedKeys) > 0 {
			filteredMetas := make(map[string]map[interface{}][]string)
			for _, k := range selectedKeys {
				key, _ := k.(string)
				if val, ok := metas[key]; ok {
					filteredMetas[key] = val
				}
			}
			if len(filteredMetas) > 0 {
				filters, err := s.genMetaFilter(filteredMetas, question, tenantID)
				if err != nil {
					log.Printf("Semi-auto meta filter generation failed: %v", err)
					return docIDs, nil
				}
				logic := "and"
				if l, ok := filters["logic"].(string); ok {
					logic = l
				}
				conditions := extractConditions(filters)
				filteredIDs := metaFilter(metas, conditions, logic)
				docIDs = append(docIDs, filteredIDs...)
				if len(docIDs) == 0 {
					return nil, nil // Signal empty result for semi_auto mode
				}
			}
		}

	case "manual":
		// Directly filter based on provided conditions
		filters, _ := metaDataFilter["manual"].([]interface{})
		if len(filters) > 0 {
			conditions := make([]map[string]interface{}, 0, len(filters))
			for _, f := range filters {
				if filter, ok := f.(map[string]interface{}); ok {
					conditions = append(conditions, filter)
				}
			}
			logic := "and"
			if l, ok := metaDataFilter["logic"].(string); ok {
				logic = l
			}
			filteredIDs := metaFilter(metas, conditions, logic)
			docIDs = append(docIDs, filteredIDs...)
			// For manual mode, return ["-999"] if no matches (matches Python)
			if len(conditions) > 0 && len(docIDs) == 0 {
				return []string{"-999"}, nil
			}
		}
	}

	return docIDs, nil
}

// extractConditions extracts conditions from filter result
func extractConditions(filters map[string]interface{}) []map[string]interface{} {
	conditions, _ := filters["conditions"].([]interface{})
	result := make([]map[string]interface{}, 0, len(conditions))
	for _, c := range conditions {
		if cond, ok := c.(map[string]interface{}); ok {
			result = append(result, cond)
		}
	}
	return result
}

// genMetaFilter generates metadata filter conditions via LLM
// Matches Python gen_meta_filter from rag/prompts/generator.py
func (s *AskService) genMetaFilter(metas map[string]map[interface{}][]string, question string, tenantID string) (map[string]interface{}, error) {
	// Build metadata structure for prompt
	metaDataStructure := make(map[string][]string)
	for key, values := range metas {
		keys := make([]string, 0, len(values))
		for k := range values {
			keys = append(keys, fmt.Sprintf("%v", k))
		}
		metaDataStructure[key] = keys
	}

	metaJSON, _ := json.Marshal(metaDataStructure)

	// Build system prompt for metadata filter generation
	currentDate := time.Now().Format("2006-01-02")
	sysPrompt := fmt.Sprintf(`You are a metadata filter generator. Given metadata keys and their possible values, generate filter conditions based on the user's question.

Current date: %s

Available metadata keys and values:
%s

User's question: %s

Generate a JSON response with the following structure:
{
  "conditions": [
    {"key": "metadata_key", "op": "operator", "value": "filter_value"}
  ],
  "logic": "and" or "or"
}

Available operators: contains, not contains, in, not in, start with, end with, empty, not empty, =, ≠, >, <, ≥, ≤

Only include filters that are clearly relevant to the user's question.
If no relevant filters can be determined, return: {"conditions": [], "logic": "and"}

Respond with only valid JSON, no explanation.`, currentDate, string(metaJSON), question)

	// Get chat model
	chatModel, err := s.llmService.GetDefaultChatLLM(tenantID)
	if err != nil {
		return map[string]interface{}{"conditions": []interface{}{}}, err
	}

	// Call LLM using new LLMClient (matches Python temperature=0.1)
	llmClient, err := storage.NewLLMClient(
		chatModel.ApiBase,
		chatModel.ApiKey,
		chatModel.LLMName,
		chatModel.LLMFactory,
		chatModel.MaxTokens,
	)
	if err != nil {
		return map[string]interface{}{"conditions": []interface{}{}}, err
	}
	
	// Build messages
	msgs := storage.BuildMessages(sysPrompt, []map[string]string{
		{"role": "user", "content": "Generate filters:"},
	})
	
	// Set options (Python uses temperature=0.1)
	opts := &storage.ChatOptions{
		Temperature: 0.1,
		Stream:      false,
	}
	
	// Non-streaming completion
	ctx := context.Background()
	filterJSON, err := llmClient.ChatCompletion(ctx, msgs, opts)
	if err != nil {
		return map[string]interface{}{"conditions": []interface{}{}}, err
	}

	// Parse JSON from response
	content := filterJSON
	// Remove potential markdown code block markers
	content = regexp.MustCompile("```json\\n?|```\\n?").ReplaceAllString(content, "")
	content = strings.TrimSpace(content)

	var result map[string]interface{}
	if err := json.Unmarshal([]byte(content), &result); err != nil {
		log.Printf("Failed to parse meta filter response: %v, content: %s", err, content)
		return map[string]interface{}{"conditions": []interface{}{}}, nil
	}

	return result, nil
}

// AskAboutKB implements the /ask endpoint from conversation_app.py
// This directly queries knowledge bases without requiring a pre-configured dialog
// Matches Python async_ask function in dialog_service.py
// Now accepts search_config as parameter (looked up by handler) to match Python architecture
func (s *AskService) AskAboutKB(tenantID string, req AskRequest, searchConfig map[string]interface{}) (<-chan SSEMessage, error) {
	outChan := make(chan SSEMessage)
	
	go func() {
		defer close(outChan)
		
		// 2. Get parameters from search_config (matches Python async_ask)
		// Python: doc_ids = search_config.get("doc_ids", [])
		var docIDs []string
		if ids, ok := searchConfig["doc_ids"].([]interface{}); ok {
			for _, id := range ids {
				if s, ok := id.(string); ok {
					docIDs = append(docIDs, s)
				}
			}
		}
		
		// Python: kb_ids = search_config.get("kb_ids", kb_ids)
		kbIDs := req.KBIDs
		if ids, ok := searchConfig["kb_ids"].([]interface{}); ok && len(ids) > 0 {
			kbIDs = make([]string, 0, len(ids))
			for _, id := range ids {
				if s, ok := id.(string); ok {
					kbIDs = append(kbIDs, s)
				}
			}
		}
		
		// Python: chat_llm_name = search_config.get("chat_id", chat_llm_name)
		chatLLMName := ""
		if name, ok := searchConfig["chat_id"].(string); ok {
			chatLLMName = name
		}
		
		// Python: rerank_id = search_config.get("rerank_id", "")
		rerankID := ""
		if id, ok := searchConfig["rerank_id"].(string); ok {
			rerankID = id
		}
		
		// Python: meta_data_filter = search_config.get("meta_data_filter")
		var metaDataFilter map[string]interface{}
		if filter, ok := searchConfig["meta_data_filter"].(map[string]interface{}); ok {
			metaDataFilter = filter
		}
		
		// 3. Get knowledgebases and validate
		var kbs []model.Knowledgebase
		if err := storage.DB.Where("id IN ?", kbIDs).Find(&kbs).Error; err != nil || len(kbs) == 0 {
			outChan <- makeErrorSSEMessage(500, "Knowledgebase not found")
			return
		}
		
		// 4. Permission check - validate tenant owns the KB
		// Use tenant_id-based check since we receive tenant_id (not user_id)
		if tenantID != "" {
			for _, kbID := range kbIDs {
				if !IsKBAccessibleByTenant(kbID, tenantID) {
					outChan <- makeErrorSSEMessage(403, fmt.Sprintf("You don't own the dataset %s.", kbID))
					return
				}
			}
		}
		
		// 5. Get embedding model - Python silently uses the first one if multiple exist
		// Python: embedding_list = list(set([kb.embd_id for kb in kbs]))
		//         embd_mdl = LLMBundle(tenant_id, LLMType.EMBEDDING, llm_name=embedding_list[0])
		// Note: Python does NOT error on multiple embedding models, it just uses the first
		embdID := kbs[0].EmbdID
		
		// Get tenant ID from KB if not provided
		if tenantID == "" {
			tenantID = kbs[0].TenantID
		}
		
		// Collect tenant IDs from all KBs
		tenantIDSet := make(map[string]bool)
		for _, kb := range kbs {
			tenantIDSet[kb.TenantID] = true
		}
		tenantIDs := make([]string, 0, len(tenantIDSet))
		for tid := range tenantIDSet {
			tenantIDs = append(tenantIDs, tid)
		}
		
		// Apply meta_data_filter if provided (matches Python)
		// Python: if meta_data_filter: doc_ids = await apply_meta_data_filter(...)
		if metaDataFilter != nil && len(metaDataFilter) > 0 {
			filteredDocIDs, err := s.applyMetaDataFilter(metaDataFilter, kbIDs, req.Question, tenantID, docIDs)
			if err != nil {
				log.Printf("Metadata filtering failed: %v", err)
			} else if filteredDocIDs != nil {
				docIDs = filteredDocIDs
			}
		}
		
		// Get similarity threshold (default 0.1 - matches Python async_ask)
		similarityThreshold := 0.1
		if thresh, ok := searchConfig["similarity_threshold"].(float64); ok {
			similarityThreshold = thresh
		}
		
		// Get vector similarity weight (default 0.3)
		vectorSimilarityWeight := 0.3
		if weight, ok := searchConfig["vector_similarity_weight"].(float64); ok {
			vectorSimilarityWeight = weight
		}
		
		// Get top_k (default 1024)
		topK := 1024
		if k, ok := searchConfig["top_k"].(float64); ok {
			topK = int(k)
		}
		
		// 4. Build retrieval request (matches Python async_ask retriever.retrieval call)
		retrievalReq := RetrievalRequest{
			KBIDs:            kbIDs,
			Question:         req.Question,
			Page:             1,
			PageSize:         12, // matches Python default
			Similarity:       similarityThreshold,
			VectorSimilarity: vectorSimilarityWeight,
			TopK:             topK,
			DocIDs:           docIDs,
			RerankID:         rerankID,
			Highlight:        NewFlexibleBool(false),
		}
		
		// 4. Perform retrieval
		kbinfos, err := s.retrievalService.RetrieveForRAG(tenantID, retrievalReq)
		if err != nil {
			log.Printf("Retrieval failed: %v", err)
			kbinfos = &model.Reference{}
		}
		if kbinfos == nil {
			kbinfos = &model.Reference{}
		}
		
		// 5. Get chat model configuration
		var chatModel *model.TenantLLM
		if chatLLMName != "" {
			chatModel, _ = s.llmService.GetTenantLLMByName(tenantID, chatLLMName)
		}
		if chatModel == nil {
			// Find default chat model
			var tLLM model.TenantLLM
			if err := storage.DB.Where("tenant_id = ? AND model_type = 'chat'", tenantID).First(&tLLM).Error; err != nil {
				outChan <- makeErrorSSEMessage(500, "No chat model configured")
				return
			}
			chatModel = &tLLM
		}
		
		// Get max tokens from model (rough estimate)
		maxTokens := 8192
		
		// 6. Format knowledge prompt (kb_prompt function)
		knowledges := formatKnowledgePrompt(kbinfos, maxTokens)
		
		// 7. Build system prompt (ASK_SUMMARY template)
		// Matches: PROMPT_JINJA_ENV.from_string(ASK_SUMMARY).render(knowledge="\n".join(knowledges))
		sysPrompt := getAskSummaryPrompt(knowledges)
		
		// 8. Build user message
		msg := []map[string]string{
			{"role": "user", "content": req.Question},
		}
		
		// 9. Call LLM with streaming using new LLMClient
		// Python: async_chat_streamly(sys_prompt, msg, {"temperature": 0.1})
		llmClient, err := storage.NewLLMClient(
			chatModel.ApiBase,
			chatModel.ApiKey,
			chatModel.LLMName,
			chatModel.LLMFactory,
			chatModel.MaxTokens,
		)
		if err != nil {
			outChan <- makeErrorSSEMessage(500, fmt.Sprintf("Failed to create LLM client: %v", err))
			return
		}
		
		// Build messages (system + user)
		msgs := storage.BuildMessages(sysPrompt, msg)
		
		// Set options (Python default: temperature=0.1)
		opts := &storage.ChatOptions{
			Temperature: 0.1,
			Stream:      true,
		}
		
		// Stream response
		ctx := context.Background()
		textChan, errChan := llmClient.ChatCompletionStream(ctx, msgs, opts)
		
		// Handle errors in background
		go func() {
			if streamErr := <-errChan; streamErr != nil {
				log.Printf("Streaming error: %v", streamErr)
			}
		}()
		
		// 10. Stream answer chunks (matching Python: yield {"answer": answer, "reference": {}})
		var fullAnswer strings.Builder
		
		for chunk := range textChan {
			if chunk == "" {
				continue
			}
			
			fullAnswer.WriteString(chunk)
			
			// Stream partial answer (matching Python yield)
			outChan <- SSEMessage{
				Code:    0,
				Message: "",
				Data: map[string]interface{}{
					"answer":    fullAnswer.String(),
					"reference": map[string]interface{}{},
				},
			}
		}
		
		// 11. Final response with citations (decorate_answer)
		answer := fullAnswer.String()
		
		// Insert citations if knowledge was used
		var citedDocIDs map[string]bool
		if len(kbinfos.Chunks) > 0 {
			answer, citedDocIDs = s.insertCitationsWithEmbedding(answer, kbinfos, tenantID, embdID)
		}
		
		// Filter doc_aggs to only include cited documents (matches Python decorate_answer)
		filteredDocAggs := kbinfos.DocAggs
		if len(citedDocIDs) > 0 {
			var recallDocs []model.DocAgg
			for _, d := range kbinfos.DocAggs {
				if citedDocIDs[d.DocID] {
					recallDocs = append(recallDocs, d)
				}
			}
			if len(recallDocs) > 0 {
				filteredDocAggs = recallDocs
			}
		}
		
		// Check for invalid API key error (matches Python)
		answerLower := strings.ToLower(answer)
		if strings.Contains(answerLower, "invalid key") || strings.Contains(answerLower, "invalid api") {
			answer += " Please set LLM API-Key in 'User Setting -> Model Providers -> API-Key'"
		}
		
		// Build final reference (matching Python decorate_answer)
		finalRef := map[string]interface{}{
			"total":    len(kbinfos.Chunks),
			"chunks":   formatChunksForReference(kbinfos.Chunks),
			"doc_aggs": filteredDocAggs,
		}
		
		// Final yield with decorated answer
		outChan <- SSEMessage{
			Code:    0,
			Message: "",
			Data: map[string]interface{}{
				"answer":    answer,
				"reference": finalRef,
			},
		}
	}()
	
	return outChan, nil
}

// Citation weights matching Python async_ask: tkweight=0.7, vtweight=0.3
const (
	citationTkWeight = 0.7
	citationVtWeight = 0.3
	citationThreshold = 0.63 // Initial threshold, will be reduced if no citations found
)

// insertCitationsWithEmbedding inserts citations using embedding similarity
// Matches Python retriever.insert_citations(answer, content_ltks, vectors, embd_mdl, tkweight=0.7, vtweight=0.3)
func (s *AskService) insertCitationsWithEmbedding(answer string, kbinfos *model.Reference, tenantID, embdID string) (string, map[string]bool) {
	if len(kbinfos.Chunks) == 0 {
		return answer, nil
	}
	
	// Split answer into sentences - matches Python regex split
	// Python: re.split(r"([^\|][；。？!！\n]|[a-z][.?;!][ \n])", answer)
	pieces := splitAnswerIntoPieces(answer)
	
	// Filter pieces that are too short
	var validPieces []string
	var validIndices []int
	for i, piece := range pieces {
		if len(piece) >= 5 {
			validPieces = append(validPieces, piece)
			validIndices = append(validIndices, i)
		}
	}
	
	if len(validPieces) == 0 {
		return answer, nil
	}
	
	// Get embedding config
	embdConfig, err := s.llmService.GetTenantLLM(tenantID, embdID)
	if err != nil {
		log.Printf("Failed to get embedding config for citations: %v", err)
		return answer, nil
	}
	
	// Encode answer pieces
	answerVectors, err := storage.CallEmbeddingAPI(
		embdConfig.ApiBase,
		embdConfig.ApiKey,
		embdConfig.LLMName,
		embdConfig.LLMFactory,
		embdConfig.MaxTokens,
		validPieces,
	)
	if err != nil {
		log.Printf("Failed to encode answer pieces: %v", err)
		return answer, nil
	}
	
	// Extract chunk vectors and content tokens
	chunkVectors := make([][]float64, len(kbinfos.Chunks))
	chunkTokens := make([][]string, len(kbinfos.Chunks))
	for i, chunk := range kbinfos.Chunks {
		chunkVectors[i] = chunk.Vector
		// Simple tokenization (space-split)
		chunkTokens[i] = tokenize(chunk.ContentLtks)
	}
	
	// Find citations using hybrid similarity
	cites := make(map[int][]string)
	thr := citationThreshold
	
	for thr > 0.3 && len(cites) == 0 {
		for i, piece := range validPieces {
			pieceTokens := tokenize(piece)
			sims := hybridSimilarity(answerVectors[i], chunkVectors, pieceTokens, chunkTokens, citationTkWeight, citationVtWeight)
			
			// Find max similarity
			maxSim := 0.0
			for _, sim := range sims {
				if sim > maxSim {
					maxSim = sim
				}
			}
			
			if maxSim*0.99 < thr {
				continue
			}
			
			// Collect citations above threshold
			var citesForPiece []string
			for j, sim := range sims {
				if sim > maxSim*0.99 {
					citesForPiece = append(citesForPiece, fmt.Sprintf("%d", j))
					if len(citesForPiece) >= 4 {
						break
					}
				}
			}
			if len(citesForPiece) > 0 {
				cites[validIndices[i]] = citesForPiece
			}
		}
		thr *= 0.8
	}
	
	// Build result with citations
	var result strings.Builder
	cited := make(map[string]bool)
	for i, piece := range pieces {
		result.WriteString(piece)
		if cs, ok := cites[i]; ok {
			for _, c := range cs {
				if !cited[c] {
					result.WriteString(fmt.Sprintf(" [ID:%s]", c))
					cited[c] = true
				}
			}
		}
	}
	
	// Collect cited chunk indices for doc_aggs filtering
	citedIndices := make(map[string]bool)
	for c := range cited {
		idx, _ := strconv.Atoi(c)
		if idx < len(kbinfos.Chunks) {
			citedIndices[kbinfos.Chunks[idx].DocID] = true
		}
	}
	
	return result.String(), citedIndices
}

// splitAnswerIntoPieces splits an answer into sentence pieces
// Matches Python: re.split(r"([^\|][；。？!！\n]|[a-z][.?;!][ \n])", answer)
func splitAnswerIntoPieces(answer string) []string {
	// Handle code blocks first - keep them intact
	codeBlockPattern := regexp.MustCompile("```")
	codeParts := codeBlockPattern.Split(answer, -1)
	
	if len(codeParts) >= 3 {
		// Has code blocks - process non-code parts separately
		var pieces []string
		for i, part := range codeParts {
			if i%2 == 1 {
				// Inside code block - keep as is
				pieces = append(pieces, "```"+part+"```\n")
			} else {
				// Outside code block - split into sentences
				pieces = append(pieces, splitSentences(part)...)
			}
		}
		return pieces
	}
	
	return splitSentences(answer)
}

// splitSentences splits text into sentences
func splitSentences(text string) []string {
	// Match sentence-ending punctuation: ；。？!！\n or lowercase letter followed by .?;! and space/newline
	pattern := regexp.MustCompile(`([^|][；。？!！\n]|[a-z][.?;!][ \n])`)
	indices := pattern.FindAllStringIndex(text, -1)
	
	if len(indices) == 0 {
		return []string{text}
	}
	
	var pieces []string
	lastEnd := 0
	for _, idx := range indices {
		// Include the punctuation with the sentence
		pieces = append(pieces, text[lastEnd:idx[1]-1])
		lastEnd = idx[1] - 1
	}
	if lastEnd < len(text) {
		pieces = append(pieces, text[lastEnd:])
	}
	
	return pieces
}

// isChinese checks if a character is a Chinese character
// Matches Python is_chinese from rag/nlp/__init__.py
func isChinese(r rune) bool {
	// Unicode range for CJK Unified Ideographs
	return r >= '\u4e00' && r <= '\u9fff'
}

// isChineseText checks if text is primarily Chinese (>20% Chinese characters)
// Matches Python is_chinese from rag/nlp/__init__.py
func isChineseText(text string) bool {
	if text == "" {
		return false
	}
	chinese := 0
	total := 0
	for _, ch := range text {
		total++
		if isChinese(ch) {
			chinese++
		}
	}
	return float64(chinese)/float64(total) > 0.2
}

// tokenize performs tokenization that handles both English and Chinese text
// Matches Python rag_tokenizer.tokenize behavior:
// - For English: whitespace-based tokenization
// - For Chinese: character-level segmentation (each character is a token)
// - For mixed: combination of both approaches
func tokenize(text string) []string {
	text = strings.ToLower(text)
	
	// Check if text is primarily Chinese
	if isChineseText(text) {
		return tokenizeChinese(text)
	}
	
	// For non-Chinese text, use whitespace tokenization
	return strings.Fields(text)
}

// tokenizeChinese performs character-level tokenization for Chinese text
// Matches Python rag_tokenizer behavior for Chinese text
func tokenizeChinese(text string) []string {
	var tokens []string
	var currentWord strings.Builder
	
	for _, r := range text {
		if isChinese(r) {
			// Flush any accumulated non-Chinese word
			if currentWord.Len() > 0 {
				word := strings.TrimSpace(currentWord.String())
				if word != "" {
					tokens = append(tokens, word)
				}
				currentWord.Reset()
			}
			// Add Chinese character as a separate token
			tokens = append(tokens, string(r))
		} else if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
			// Whitespace - flush current word
			if currentWord.Len() > 0 {
				word := strings.TrimSpace(currentWord.String())
				if word != "" {
					tokens = append(tokens, word)
				}
				currentWord.Reset()
			}
		} else {
			// Non-Chinese, non-whitespace - accumulate
			currentWord.WriteRune(r)
		}
	}
	
	// Flush any remaining word
	if currentWord.Len() > 0 {
		word := strings.TrimSpace(currentWord.String())
		if word != "" {
			tokens = append(tokens, word)
		}
	}
	
	return tokens
}

// hybridSimilarity computes hybrid similarity between a piece vector/tokens and chunk vectors/tokens
// Matches Python: hybrid_similarity(avec, bvecs, atks, btkss, tkweight, vtweight)
func hybridSimilarity(pieceVec []float64, chunkVecs [][]float64, pieceToks []string, chunkToks [][]string, tkweight, vtweight float64) []float64 {
	sims := make([]float64, len(chunkVecs))
	
	// Calculate cosine similarities
	vtSims := make([]float64, len(chunkVecs))
	for i, chunkVec := range chunkVecs {
		if len(chunkVec) == 0 || len(pieceVec) != len(chunkVec) {
			vtSims[i] = 0
		} else {
			vtSims[i] = cosineSimilarity(pieceVec, chunkVec)
		}
	}
	
	// Calculate token similarities
	tkSims := tokenSimilarity(pieceToks, chunkToks)
	
	// Combine with weights
	for i := range sims {
		sims[i] = vtSims[i]*vtweight + tkSims[i]*tkweight
	}
	
	return sims
}

// tokenSimilarity calculates token overlap similarity
// Matches Python token_similarity
func tokenSimilarity(aToks []string, bTokss [][]string) []float64 {
	aDict := make(map[string]int)
	for _, t := range aToks {
		aDict[t]++
	}
	
	sims := make([]float64, len(bTokss))
	for i, bToks := range bTokss {
		bDict := make(map[string]int)
		for _, t := range bToks {
			bDict[t]++
		}
		sims[i] = dictSimilarity(aDict, bDict)
	}
	return sims
}

// dictSimilarity calculates similarity between two token count dictionaries
func dictSimilarity(qtwt, dtwt map[string]int) float64 {
	s := 1e-9
	for k, v := range qtwt {
		if _, ok := dtwt[k]; ok {
			s += float64(v)
		}
	}
	q := 1e-9
	for _, v := range qtwt {
		q += float64(v)
	}
	return s / q
}

// formatChunksForReference formats chunks for the reference response
func formatChunksForReference(chunks []model.Chunk) []map[string]interface{} {
	result := make([]map[string]interface{}, 0, len(chunks))
	for _, c := range chunks {
		chunk := map[string]interface{}{
			"id":                  c.ChunkID,
			"content":             c.ContentWithWeight,
			"document_id":         c.DocID,
			"document_name":       c.DocnmKwd,
			"dataset_id":          c.KbID,
			"image_id":            c.ImageID,
			"similarity":          c.Similarity,
			"vector_similarity":   c.VectorSimilarity,
			"term_similarity":     c.TermSimilarity,
			"positions":           c.Positions,
		}
		result = append(result, chunk)
	}
	return result
}

// getAskSummaryPrompt returns the ASK_SUMMARY prompt template
// Matches Python: PROMPT_JINJA_ENV.from_string(ASK_SUMMARY).render(knowledge="\n".join(knowledges))
// Loads template from internal/prompts/ask_summary.md
func getAskSummaryPrompt(knowledges []string) string {
	knowledgeText := strings.Join(knowledges, "\n")
	if knowledgeText == "" {
		knowledgeText = "(No relevant information found)"
	}
	
	// Load template from file (matches Python loading from rag/prompts/ask_summary.md)
	promptPath := filepath.Join("internal", "prompts", "ask_summary.md")
	templateBuf, err := os.ReadFile(promptPath)
	if err != nil {
		log.Printf("Warning: Failed to load prompt template from %s: %v. Using fallback.", promptPath, err)
		return getFallbackAskSummaryPrompt(knowledgeText)
	}
	
	// Parse and render template (Jinja-like {{ knowledge }} syntax)
	tmpl, err := template.New("ask_summary").Delims("{{", "}}").Parse(string(templateBuf))
	if err != nil {
		log.Printf("Warning: Failed to parse prompt template: %v. Using fallback.", err)
		return getFallbackAskSummaryPrompt(knowledgeText)
	}
	
	var buf bytes.Buffer
	if err := tmpl.Execute(&buf, map[string]string{"knowledge": knowledgeText}); err != nil {
		log.Printf("Warning: Failed to render prompt template: %v. Using fallback.", err)
		return getFallbackAskSummaryPrompt(knowledgeText)
	}
	
	return buf.String()
}

// getFallbackAskSummaryPrompt returns a fallback prompt if file loading fails
func getFallbackAskSummaryPrompt(knowledgeText string) string {
	return fmt.Sprintf(`Role: You're a smart assistant. Your name is Miss R.
Task: Summarize the information from knowledge bases and answer user's question.
Requirements and restriction:
  - DO NOT make things up, especially for numbers.
  - If the information from knowledge is irrelevant with user's question, JUST SAY: Sorry, no relevant information provided.
  - Answer with markdown format text.
  - Answer in language of user's question.
  - DO NOT make things up, especially for numbers.

### Information from knowledge bases

%s

The above is information from knowledge bases.`, knowledgeText)
}

// insertCitationsWithEmbedding inserts citations using embedding similarity
// Matches Python retriever.insert_citations from rag/nlp/search.py
func (s *AskService) insertCitationsWithEmbeddingV2(answer string, chunks []model.Chunk, tenantID, embdID string) string {
	if len(chunks) == 0 {
		return answer
	}
	
	// Split answer into pieces (sentences) - matches Python regex split
	// Python: re.split(r"([^\|][；。？!！\n]|[a-z][.?;!][ \n])", answer)
	sentencePattern := regexp.MustCompile(`([^|][；。？!！\n]|[a-z][.?;!][ \n])`)
	pieces := sentencePattern.Split(answer, -1)
	
	if len(pieces) < 2 {
		// For short answers, try to find best matching chunk
		for i, chunk := range chunks {
			if chunk.Similarity > 0.6 {
				return answer + fmt.Sprintf(" [ID:%d]", i)
			}
		}
		return answer
	}
	
	// Simple citation insertion based on chunk similarity scores
	// For each sentence piece, find chunks with high similarity and add citation
	result := ""
	cited := make(map[int]bool)
	
	for _, piece := range pieces {
		result += piece
		if len(piece) < 5 {
			continue
		}
		// Add citations for high-similarity chunks
		for i, chunk := range chunks {
			if chunk.Similarity > 0.5 && !cited[i] {
				result += fmt.Sprintf(" [ID:%d]", i)
				cited[i] = true
				break // Only one citation per sentence piece
			}
		}
	}
	
	return result
}

// formatKnowledgePrompt formats retrieved chunks into knowledge prompt
func formatKnowledgePrompt(kbinfos *model.Reference, maxTokens int) []string {
	if kbinfos == nil || len(kbinfos.Chunks) == 0 {
		return nil
	}
	
	// Collect DocIDs to fetch metadata
	docIDs := make([]string, 0)
	docIDSet := make(map[string]bool)
	for _, chunk := range kbinfos.Chunks {
		if chunk.DocID != "" && !docIDSet[chunk.DocID] {
			docIDs = append(docIDs, chunk.DocID)
			docIDSet[chunk.DocID] = true
		}
	}
	
	// Fetch metadata map
	docMetas := make(map[string]map[string]interface{})
	if len(docIDs) > 0 && storage.DB != nil {
		var docs []model.Document
		if err := storage.DB.Table("document").
			Select("id, meta_fields").
			Where("id IN ?", docIDs).
			Find(&docs).Error; err == nil {
			
			for _, d := range docs {
				if d.MetaFields != "" {
					var meta map[string]interface{}
					if json.Unmarshal([]byte(d.MetaFields), &meta) == nil {
						docMetas[d.ID] = meta
					}
				}
			}
		}
	}

	knowledges := make([]string, 0, len(kbinfos.Chunks))
	usedTokens := 0
	
	// Get tokenizer for accurate counting
	tkm, err := tiktoken.GetEncoding("cl100k_base")
	
	for i, chunk := range kbinfos.Chunks {
		content := chunk.ContentWithWeight
		if content == "" {
			content = chunk.Content
		}
		if content == "" {
			continue
		}
		
		// Count tokens
		tokenCount := 0
		if err == nil {
			tokenCount = len(tkm.Encode(content, nil, nil))
		} else {
			// Fallback if tokenizer load fails
			tokenCount = len(content) / 4
		}
		
		if usedTokens+tokenCount > int(float64(maxTokens)*0.97) {
			log.Printf("Not all retrieval into prompt: %d/%d", len(knowledges), len(kbinfos.Chunks))
			break
		}
		
		// Build knowledge entry - matches Python order: Title -> URL -> Meta -> Content
		// Python: cnt += draw_node("Title", ...)
		//         cnt += draw_node("URL", ...) if "url" in ck else ""
		//         for k, v in docs.get(...).items(): cnt += draw_node(k, v)
		entry := fmt.Sprintf("ID: %d", i)
		if chunk.DocnmKwd != "" {
			entry += fmt.Sprintf("\n├── Title: %s", chunk.DocnmKwd)
		}
		
		// URL comes before meta fields (matching Python order)
		if chunk.URL != "" {
			entry += fmt.Sprintf("\n├── URL: %s", chunk.URL)
		}
		
		// Add Meta fields (sorted for consistency)
		if meta, ok := docMetas[chunk.DocID]; ok {
			var keys []string
			for k := range meta {
				if k != "title" && k != "url" {
					keys = append(keys, k)
				}
			}
			sort.Strings(keys)
			for _, k := range keys {
				entry += fmt.Sprintf("\n├── %s: %v", k, meta[k])
			}
		}
		entry += fmt.Sprintf("\n└── Content:\n%s", content)
		
		knowledges = append(knowledges, entry)
		usedTokens += tokenCount
	}
	
	return knowledges
}

// insertCitations inserts citation markers into the answer
func insertCitations(answer string, kbinfos *model.Reference) string {
	// If citations are already present, don't add more
	if regexp.MustCompile(`\[ID:\d+\]`).MatchString(answer) {
		return answer
	}
	
	// Simple citation insertion based on sentence matching
	// This is a simplified version of the Python implementation
	// In production, you might want to use embedding similarity for better citation placement
	
	return answer
}

func getDefaultPromptConfig() model.PromptConfig {
	return model.PromptConfig{
		System: getDefaultSystemPrompt(),
		Prologue: "Hi! I'm your assistant. What can I do for you?",
		Parameters: []model.PromptParam{
			{Key: "knowledge", Optional: false},
		},
		Quote: true,
	}
}

func getDefaultSystemPrompt() string {
	return `You are an intelligent assistant. Please summarize the content of the knowledge base to answer the question. Please list the data in the knowledge base and answer in detail. When all knowledge base content is irrelevant to the question, your answer must include the sentence "The answer you are looking for is not found in the knowledge base!" Answers need to consider chat history.
Here is the knowledge base:
{knowledge}
The above is the knowledge base.`
}

func getCitationPrompt() string {
	return `# Citation Instructions
- Cite your sources by adding [ID:X] markers at the end of relevant sentences, where X is the ID number from the knowledge base above.
- Only cite sources that directly support your statements.
- If multiple sources support a claim, cite all relevant ones: [ID:1][ID:3]
- Do not cite sources for common knowledge or your own analysis.`
}

package storage

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/config"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
	"time"

	elasticsearch "github.com/elastic/go-elasticsearch/v8"
	"github.com/tmc/langchaingo/llms"
)

var ES *elasticsearch.Client
var esConfig *config.Config

func InitES(cfg *config.Config) {
	esConfig = cfg
	esUrl := cfg.ESUrl
	if !strings.HasPrefix(esUrl, "http://") && !strings.HasPrefix(esUrl, "https://") {
		esUrl = "http://" + esUrl
	}
	// If no port is specified (last colon is from the protocol), add default 9200
	if strings.LastIndex(esUrl, ":") < 6 {
		esUrl += ":9200"
	}
	cfgES := elasticsearch.Config{
		Addresses: []string{esUrl},
		Username:  cfg.ESUsername,
		Password:  cfg.ESPassword,
		Transport: &http.Transport{
			TLSClientConfig:       &tls.Config{InsecureSkipVerify: true},
			MaxIdleConns:          10,
			IdleConnTimeout:       90 * time.Second,
			TLSHandshakeTimeout:   10 * time.Second,
			ResponseHeaderTimeout: 600 * time.Second, // Match Python's 600s timeout
		},
	}

	var err error
	ES, err = elasticsearch.NewClient(cfgES)
	if err != nil {
		log.Fatalf("Error creating the client: %s", err)
	}

	res, err := ES.Info()
	if err != nil {
		log.Fatalf("Error getting response: %s", err)
	}
	defer res.Body.Close()

	if res.IsError() {
		log.Fatalf("Error: %s", res.String())
	}

	log.Println("Connected to ElasticSearch")
}

// IndexName returns the index name for a given tenant
func IndexName(tenantID string) string {
	// The Python code uses a simple mapping: ragflow_{tenantID}
	// Our investigation shows that ES has an ALIAS "ragflow_{tenantID}" which points to "ragflow_{tenantID}_shard8"
	// So we should just use the alias name, which is what Python likely does (or what we assumed initially)
	// But let's be explicit and try using the alias which we know exists
	return fmt.Sprintf("ragflow_%s", tenantID)
}

// Search executes a raw JSON query against ElasticSearch
func Search(index string, query map[string]interface{}) (map[string]interface{}, error) {
	var buf strings.Builder
	if err := json.NewEncoder(&buf).Encode(query); err != nil {
		return nil, fmt.Errorf("error encoding query: %s", err)
	}

	log.Printf("DEBUG: Sending ES query to index=%s, query_size=%d bytes", index, buf.Len())

	// Dump query to file for debugging
	if err := os.WriteFile("/tmp/es_query.json", []byte(buf.String()), 0644); err != nil {
		log.Printf("WARNING: Failed to write debug query file: %v", err)
	}

	startTime := time.Now()
	res, err := ES.Search(
		ES.Search.WithContext(nil),
		ES.Search.WithIndex(index),
		ES.Search.WithBody(strings.NewReader(buf.String())),
		ES.Search.WithTrackTotalHits(true),
	)
	elapsed := time.Since(startTime)
	log.Printf("DEBUG: ES Search took %v", elapsed)

	if err != nil {
		log.Printf("ERROR: ES Search request failed: %v", err)
		return nil, fmt.Errorf("error searching: %s", err)
	}
	defer res.Body.Close()

	// ... rest of function

	var r map[string]interface{}
	if err := json.NewDecoder(res.Body).Decode(&r); err != nil {
		return nil, fmt.Errorf("error parsing the response body: %s", err)
	}

	return r, nil
}

// SearchWithHighlight executes a search with highlight support
func SearchWithHighlight(index string, query map[string]interface{}, highlightFields []string) (map[string]interface{}, error) {
	if len(highlightFields) > 0 {
		highlight := map[string]interface{}{
			"fields":    map[string]interface{}{},
			"pre_tags":  []string{"<em>"},
			"post_tags": []string{"</em>"},
		}
		for _, field := range highlightFields {
			highlight["fields"].(map[string]interface{})[field] = map[string]interface{}{}
		}
		query["highlight"] = highlight
	}
	return Search(index, query)
}

// MultiSearch performs search across multiple indices
func MultiSearch(indices []string, query map[string]interface{}) (map[string]interface{}, error) {
	indexStr := strings.Join(indices, ",")
	return Search(indexStr, query)
}

// GetDocument retrieves a single document by ID
func GetDocument(index, docID string) (map[string]interface{}, error) {
	res, err := ES.Get(index, docID)
	if err != nil {
		return nil, fmt.Errorf("error getting document: %s", err)
	}
	defer res.Body.Close()

	if res.IsError() {
		return nil, fmt.Errorf("document not found: %s", res.Status())
	}

	var r map[string]interface{}
	if err := json.NewDecoder(res.Body).Decode(&r); err != nil {
		return nil, fmt.Errorf("error parsing response: %s", err)
	}

	return r, nil
}

// TAG_FLD matches Python constant from common/constants.py
const TAG_FLD = "tag_feas"

// PAGERANK_FLD matches Python constant from common/constants.py
const PAGERANK_FLD = "pagerank_fea"

// BuildHybridQuery builds a hybrid search query combining keyword and vector search
// rankFeature: optional map of tag->score for rank_feature boosting (from label_question)
func BuildHybridQuery(
	question string,
	queryVector []float64,
	kbIDs []string,
	docIDs []string,
	topK int,
	similarity float64,
	vectorWeight float64,
	highlightFields []string,
	sourceFields []string,
) map[string]interface{} {
	return BuildHybridQueryWithRankFeature(question, queryVector, kbIDs, docIDs, topK, topK, similarity, vectorWeight, highlightFields, sourceFields, nil)
}

// BuildHybridQueryWithRankFeature builds a hybrid search query with optional rank_feature boosting
// Matches Python es_conn.py search method with rank_feature support
func BuildHybridQueryWithRankFeature(
	question string,
	queryVector []float64,
	kbIDs []string,
	docIDs []string,
	topK int,
	resultSize int,
	similarity float64,
	vectorWeight float64,
	highlightFields []string,
	sourceFields []string,
	rankFeature map[string]float64,
) map[string]interface{} {
	// Build filter
	// Match Python logic for filters
	filter := []map[string]interface{}{
		{"terms": map[string]interface{}{"kb_id": kbIDs}},
	}

	// available_int logic: match Python's must_not range < 1 (effectively >= 1)
	filter = append(filter, map[string]interface{}{
		"bool": map[string]interface{}{
			"must_not": map[string]interface{}{
				"range": map[string]interface{}{
					"available_int": map[string]interface{}{"lt": 1},
				},
			},
		},
	})

	if len(docIDs) > 0 {
		filter = append(filter, map[string]interface{}{
			"terms": map[string]interface{}{"doc_id": docIDs},
		})
	}

	vectorField := fmt.Sprintf("q_%d_vec", len(queryVector))

	candidates := topK * 2
	if candidates > 10000 {
		candidates = 10000
	}

	// Build the keyword query clause to match Python's bool_query.must
	// Python query_fields: ["title_tks^10", "title_sm_tks^5", "important_kwd^30",
	//   "important_tks^20", "question_tks^20", "content_ltks^2", "content_sm_ltks"]
	mustClause := map[string]interface{}{
		"query_string": map[string]interface{}{
			"query":                question,
			"fields":               []string{"title_tks^10", "title_sm_tks^5", "important_kwd^30", "important_tks^20", "question_tks^20", "content_ltks^2", "content_sm_ltks"},
			"type":                 "best_fields",
			"minimum_should_match": "0%",
			"boost":                1,
		},
	}

	// Calculate boost for keyword part
	// Python: bool_query.boost = 1.0 - vector_similarity_weight
	keywordBoost := 1.0 - vectorWeight

	// CRITICAL: Python builds kNN filter BEFORE adding rank_feature to bool_query.
	// The kNN filter contains: must (keyword), filter (kb_id etc), boost.
	// The rank_feature should clauses are added AFTER kNN, only to the outer query.
	// So we must build separate structures for kNN filter vs outer query.

	// kNN filter bool query — does NOT include rank_feature
	knnFilterBool := map[string]interface{}{
		"must":   []interface{}{mustClause},
		"filter": filter,
		"boost":  keywordBoost,
	}

	// Build kNN query for vector search
	knn := map[string]interface{}{
		"field":          vectorField,
		"query_vector":   queryVector,
		"k":              topK,
		"num_candidates": candidates,
		"filter": map[string]interface{}{
			"bool": knnFilterBool,
		},
	}

	// Add similarity threshold if specified (matches Python: s.knn(..., similarity=similarity))
	if similarity > 0 {
		knn["similarity"] = similarity
	}

	// Build outer query bool — same base structure but WITH rank_feature in should
	// Python: after kNN is built, rank_feature is appended to bool_query.should,
	// then s.query(bool_query) sets the outer query.
	outerBool := map[string]interface{}{
		"must":   []interface{}{mustClause},
		"filter": filter,
		"boost":  keywordBoost,
	}

	if len(rankFeature) > 0 {
		shouldClauses := []interface{}{}
		for field, score := range rankFeature {
			rankField := field
			if field != PAGERANK_FLD {
				rankField = fmt.Sprintf("%s.%s", TAG_FLD, field)
			}
			shouldClauses = append(shouldClauses, map[string]interface{}{
				"rank_feature": map[string]interface{}{
					"field":  rankField,
					"linear": map[string]interface{}{},
					"boost":  score,
				},
			})
		}
		outerBool["should"] = shouldClauses
	}

	// Combined query - Python sends both "knn" (with filter) and "query" (with boost)
	// The "knn" part uses the filter (WITHOUT rank_feature) to restrict candidates.
	// The "query" part (WITH rank_feature) adds text scores to the final scoring.
	query := map[string]interface{}{
		"knn":     knn,
		"query":   map[string]interface{}{"bool": outerBool},
		"_source": sourceFields,
		"size":    resultSize,
	}

	// Add highlight
	if len(highlightFields) > 0 {
		highlight := map[string]interface{}{
			"fields":    map[string]interface{}{},
			"pre_tags":  []string{"<em>"},
			"post_tags": []string{"</em>"},
		}
		for _, field := range highlightFields {
			highlight["fields"].(map[string]interface{})[field] = map[string]interface{}{}
		}
		query["highlight"] = highlight
	}

	return query
}

// BuildKeywordOnlyQuery builds a keyword-only search query (when no embedding model)
func BuildKeywordOnlyQuery(
	question string,
	kbIDs []string,
	docIDs []string,
	topK int,
	sourceFields []string,
) map[string]interface{} {
	filter := []map[string]interface{}{
		{"terms": map[string]interface{}{"kb_id": kbIDs}},
		{"term": map[string]interface{}{"available_int": 1}},
	}
	if len(docIDs) > 0 {
		filter = append(filter, map[string]interface{}{
			"terms": map[string]interface{}{"doc_id": docIDs},
		})
	}

	return map[string]interface{}{
		"query": map[string]interface{}{
			"bool": map[string]interface{}{
				"must": map[string]interface{}{
					"multi_match": map[string]interface{}{
						"query":                question,
						"fields":               []string{"title_tks^10", "title_sm_tks^5", "important_kwd^30", "important_tks^20", "question_tks^20", "content_ltks^2", "content_sm_ltks"},
						"minimum_should_match": "30%",
					},
				},
				"filter": filter,
			},
		},
		"_source": sourceFields,
		"size":    topK,
	}
}

// CallEmbeddingAPI calls an embedding API to get vectors using langchaingo
// Matches Python: encode(texts: list) -> embeddings, used_tokens
// Uses OpenAI-compatible SDK - works for OpenAI, Tongyi, and other compatible providers
func CallEmbeddingAPI(apiBase, apiKey, model, factory string, maxTokens int, texts []string) ([][]float64, error) {
	// Create LLM client using langchaingo
	// All providers (OpenAI, Tongyi, etc.) use OpenAI-compatible endpoint
	// Tongyi: /compatible-mode/v1 endpoint supports OpenAI-compatible embedding API
	client, err := NewLLMClient(apiBase, apiKey, model, factory, maxTokens)
	if err != nil {
		return nil, fmt.Errorf("failed to create LLM client: %w", err)
	}

	// Use context with timeout (matches Python timeout)
	ctx, cancel := context.WithTimeout(context.Background(), 600*time.Second)
	defer cancel()

	// Call embed
	embeddings, err := client.Embed(ctx, texts)
	if err != nil {
		return nil, fmt.Errorf("embedding failed: %w", err)
	}

	return embeddings, nil
}

// CallRerankAPI calls a rerank API to rerank chunks.
// factory is the LLM factory name (e.g. "Tongyi-Qianwen") used to select the correct API format.
func CallRerankAPI(apiBase, apiKey, model, query string, documents []string, factory string) ([]float64, error) {
	// DashScope (Tongyi-Qianwen) uses a different endpoint and request format
	if factory == "Tongyi-Qianwen" {
		return callDashScopeRerankAPI(apiBase, apiKey, model, query, documents)
	}
	return callStandardRerankAPI(apiBase, apiKey, model, query, documents)
}

// callStandardRerankAPI calls the standard OpenAI-compatible /rerank endpoint
func callStandardRerankAPI(apiBase, apiKey, model, query string, documents []string) ([]float64, error) {
	reqBody := map[string]interface{}{
		"model":     model,
		"query":     query,
		"documents": documents,
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return nil, err
	}

	url := strings.TrimSuffix(apiBase, "/") + "/rerank"
	req, err := http.NewRequest("POST", url, bytes.NewBuffer(jsonData))
	if err != nil {
		return nil, err
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+apiKey)

	client := &http.Client{Timeout: 120 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("rerank api failed with status %d: %s", resp.StatusCode, string(body))
	}

	var result struct {
		Results []struct {
			Index          int     `json:"index"`
			RelevanceScore float64 `json:"relevance_score"`
		} `json:"results"`
	}

	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}

	scores := make([]float64, len(documents))
	for _, r := range result.Results {
		if r.Index < len(scores) {
			scores[r.Index] = r.RelevanceScore
		}
	}

	return scores, nil
}

// callDashScopeRerankAPI calls the DashScope native rerank API.
// Matches Python: dashscope.TextReRank.call(api_key, model, query, documents, top_n, return_documents)
// URL: {base_url}/services/rerank/text-rerank/text-rerank
// Body: {"model": "...", "input": {"query": "...", "documents": [...]}, "parameters": {"top_n": N}}
// Response: {"output": {"results": [{"index": N, "relevance_score": F}]}}
func callDashScopeRerankAPI(apiBase, apiKey, model, query string, documents []string) ([]float64, error) {
	// DashScope rerank uses native API at /api/v1, not OpenAI-compatible endpoint
	// Database may have /compatible-mode/v1 for chat/embedding, so convert for rerank API
	rerankAPIBase := apiBase
	if strings.Contains(apiBase, "/compatible-mode/v1") {
		rerankAPIBase = strings.Replace(apiBase, "/compatible-mode/v1", "/api/v1", 1)
		log.Printf("Converting DashScope endpoint for rerank API: %s -> %s", apiBase, rerankAPIBase)
	}
	
	reqBody := map[string]interface{}{
		"model": model,
		"input": map[string]interface{}{
			"query":     query,
			"documents": documents,
		},
		"parameters": map[string]interface{}{
			"top_n":            len(documents),
			"return_documents": false,
		},
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return nil, err
	}

	url := strings.TrimSuffix(rerankAPIBase, "/") + "/services/rerank/text-rerank/text-rerank"
	req, err := http.NewRequest("POST", url, bytes.NewBuffer(jsonData))
	if err != nil {
		return nil, err
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+apiKey)

	client := &http.Client{Timeout: 120 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != 200 {
		body, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("dashscope rerank api failed with status %d: %s", resp.StatusCode, string(body))
	}

	var result struct {
		Output struct {
			Results []struct {
				Index          int     `json:"index"`
				RelevanceScore float64 `json:"relevance_score"`
			} `json:"results"`
		} `json:"output"`
	}

	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}

	scores := make([]float64, len(documents))
	for _, r := range result.Output.Results {
		if r.Index < len(scores) {
			scores[r.Index] = r.RelevanceScore
		}
	}

	return scores, nil
}

// CallChatCompletionAPI calls a chat completion API using langchaingo
// Matches Python: async_chat_streamly(system, history, gen_conf) or async_chat(...)
func CallChatCompletionAPI(apiBase, apiKey, model string, maxTokens int, messages []map[string]string, stream bool, settings map[string]interface{}) (*http.Response, error) {
	// Create LLM client using langchaingo
	// Note: factory is unknown here, rely on URL pattern detection
	client, err := NewLLMClient(apiBase, apiKey, model, "", maxTokens)
	if err != nil {
		return nil, fmt.Errorf("failed to create LLM client: %w", err)
	}

	// Use context with timeout
	ctx, cancel := context.WithTimeout(context.Background(), 600*time.Second)
	defer cancel()

	// Convert settings to ChatOptions
	opts := &ChatOptions{Stream: stream}

	// Python default temperature is 0.1 for async_ask
	if temp, ok := settings["temperature"].(float64); ok {
		opts.Temperature = temp
	} else {
		opts.Temperature = 0.1 // Default from Python
	}

	if maxTokens, ok := settings["max_completion_tokens"].(int); ok {
		opts.MaxCompletionTokens = maxTokens
	} else if maxTokens, ok := settings["max_tokens"].(int); ok {
		opts.MaxCompletionTokens = maxTokens
	}

	if topP, ok := settings["top_p"].(float64); ok {
		opts.TopP = topP
	}

	if stop, ok := settings["stop"].([]string); ok {
		opts.Stop = stop
	}

	// Build langchaingo messages
	// Extract system prompt from first message if it exists
	systemPrompt := ""
	var userMessages []map[string]string

	for _, msg := range messages {
		if msg["role"] == "system" {
			systemPrompt = msg["content"]
		} else {
			userMessages = append(userMessages, msg)
		}
	}

	llmMessages := BuildMessages(systemPrompt, userMessages)

	if stream {
		// For streaming, we need to return an http.Response compatible structure
		// This is a workaround to maintain API compatibility
		return createStreamingResponse(ctx, client, llmMessages, opts)
	}

	// Non-streaming completion
	answer, err := client.ChatCompletion(ctx, llmMessages, opts)
	if err != nil {
		return nil, fmt.Errorf("chat completion failed: %w", err)
	}

	// Create a fake HTTP response with the answer
	return createJSONResponse(answer), nil
}

// createStreamingResponse creates an HTTP response for streaming chat
func createStreamingResponse(ctx context.Context, client *LLMClient, messages []llms.MessageContent, opts *ChatOptions) (*http.Response, error) {
	textChan, errChan := client.ChatCompletionStream(ctx, messages, opts)

	// Create a pipe to stream data
	pr, pw := io.Pipe()

	go func() {
		defer pw.Close()

		for {
			select {
			case text, ok := <-textChan:
				if !ok {
					return
				}
				// Write SSE format: data: {"choices":[{"delta":{"content":"..."}}]}\n\n
				sseData := fmt.Sprintf("data: {\"choices\":[{\"delta\":{\"content\":%q}}]}\n\n", text)
				if _, err := pw.Write([]byte(sseData)); err != nil {
					return
				}

			case err := <-errChan:
				if err != nil {
					log.Printf("Streaming error: %v", err)
				}
				return

			case <-ctx.Done():
				return
			}
		}
	}()

	resp := &http.Response{
		StatusCode: 200,
		Body:       pr,
		Header:     make(http.Header),
	}
	resp.Header.Set("Content-Type", "text/event-stream")
	resp.Header.Set("Cache-Control", "no-cache")
	resp.Header.Set("Connection", "keep-alive")

	return resp, nil
}

// createJSONResponse creates a fake HTTP response with JSON body
func createJSONResponse(content string) *http.Response {
	result := map[string]interface{}{
		"choices": []map[string]interface{}{
			{
				"message": map[string]string{
					"role":    "assistant",
					"content": content,
				},
			},
		},
	}

	jsonData, _ := json.Marshal(result)
	resp := &http.Response{
		StatusCode: 200,
		Body:       io.NopCloser(bytes.NewReader(jsonData)),
		Header:     make(http.Header),
	}
	resp.Header.Set("Content-Type", "application/json")

	return resp
}

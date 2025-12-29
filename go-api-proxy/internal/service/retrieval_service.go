package service

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/model"
	"go-api-proxy/internal/storage"
	"go-api-proxy/internal/utils"
	"log"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"text/template"
	"time"
)

const (
	// TAG_FLD matches Python constant from common/constants.py
	TAG_FLD = "tag_feas"
	// PAGERANK_FLD matches Python constant from common/constants.py
	PAGERANK_FLD = "pagerank_fea"
)

// Knowledgebase TTL cache (15 minutes)
var kbCache = storage.NewTTLCache[[]model.Knowledgebase](15 * time.Minute)

// FlexibleBool handles both boolean and string values for JSON unmarshaling
// Matches Python behavior where highlight accepts "False"/"false" strings
type FlexibleBool struct {
	Value *bool
}

// NewFlexibleBool creates a FlexibleBool with the given value
func NewFlexibleBool(v bool) FlexibleBool {
	return FlexibleBool{Value: &v}
}

func (fb *FlexibleBool) UnmarshalJSON(data []byte) error {
	var b bool
	if err := json.Unmarshal(data, &b); err == nil {
		fb.Value = &b
		return nil
	}
	
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		s = strings.ToLower(strings.TrimSpace(s))
		if s == "false" || s == "0" || s == "" {
			v := false
			fb.Value = &v
		} else {
			v := true
			fb.Value = &v
		}
		return nil
	}
	
	// If null or cannot parse, leave as nil (will use default)
	return nil
}

type RetrievalService struct {
	llmService *LLMService
	kgService  *KGService
}

func NewRetrievalService(llmService *LLMService) *RetrievalService {
	return &RetrievalService{
		llmService: llmService,
		kgService:  NewKGService(llmService),
	}
}

// RetrievalRequest matches the Python API request structure
type RetrievalRequest struct {
	KBIDs             []string               `json:"dataset_ids"`
	Question          string                 `json:"question"`
	Page              int                    `json:"page"`
	PageSize          int                    `json:"page_size"`
	Similarity        float64                `json:"similarity_threshold"`
	VectorSimilarity  float64                `json:"vector_similarity_weight"`
	TopK              int                    `json:"top_k"`
	DocIDs            []string               `json:"document_ids"`
	RerankID          string                 `json:"rerank_id"`
	Highlight         FlexibleBool           `json:"highlight"`         // Handles both bool and string ("false"/"False") like Python
	UseKG             bool                   `json:"use_kg"`
	TocEnhance        bool                   `json:"toc_enhance"`
	CrossLanguages    []string               `json:"cross_languages"`
	Keyword           bool                   `json:"keyword"`
	MetadataCondition map[string]interface{} `json:"metadata_condition"`
	QVec              []float64              `json:"q_vec"`
}

// RetrievalResult matches the Python API response structure
type RetrievalResult struct {
	Total   int                      `json:"total"`
	Chunks  []map[string]interface{} `json:"chunks"`
	DocAggs []map[string]interface{} `json:"doc_aggs"`
}

// sourceFields are the fields we need from ES
var sourceFields = []string{
	"docnm_kwd", "content_ltks", "kb_id", "img_id", "title_tks",
	"important_kwd", "position_int", "doc_id", "page_num_int",
	"top_int", "create_timestamp_flt", "knowledge_graph_kwd",
	"question_kwd", "question_tks", "doc_type_kwd", "available_int",
	"content_with_weight", "mom_id", "_score",
}

func (s *RetrievalService) Retrieve(tenantID string, req RetrievalRequest) (map[string]interface{}, error) {
	// Set defaults (matching Python defaults)
	if req.Page <= 0 {
		req.Page = 1
	}
	if req.PageSize <= 0 {
		req.PageSize = 30
	}
	if req.TopK <= 0 {
		req.TopK = 1024
	}
	if req.Similarity == 0 {
		req.Similarity = 0.2
	}
	if req.VectorSimilarity == 0 {
		req.VectorSimilarity = 0.3
	}
	// Python defaults highlight to True unless explicitly set to "False"/"false"
	highlight := true
	if req.Highlight.Value != nil {
		highlight = *req.Highlight.Value
	}

	result := map[string]interface{}{
		"total":    0,
		"chunks":   []map[string]interface{}{},
		"doc_aggs": []map[string]interface{}{},
	}

	if req.Question == "" {
		return result, nil
	}

	// 1. Get Knowledgebase infos to find embedding model (cached for 15 minutes)
	kbCacheKey := strings.Join(req.KBIDs, ",")
	var kbs []model.Knowledgebase
	if cached, ok := kbCache.Get(kbCacheKey); ok {
		kbs = cached
	} else {
		err := storage.DB.Where("id IN ?", req.KBIDs).Find(&kbs).Error
		if err != nil {
			return nil, fmt.Errorf("failed to query knowledgebases: %v", err)
		}
		if len(kbs) > 0 {
			kbCache.Set(kbCacheKey, kbs)
		}
	}
	if len(kbs) == 0 {
		return nil, fmt.Errorf("no knowledgebase found")
	}

	// 2. Check if all KBs use same embedding model (BEFORE any retrieval work)
	// Matches Python: check embedding models before doing anything else
	embdID := kbs[0].EmbdID
	for _, kb := range kbs {
		if getModelNameWithoutFactory(kb.EmbdID) != getModelNameWithoutFactory(embdID) {
			return nil, fmt.Errorf("datasets use different embedding models")
		}
	}

	// 3. Apply metadata filtering if metadata_condition is provided and doc_ids is empty
	// Matches Python: doc_ids = meta_filter(metas, convert_conditions(metadata_condition), logic)
	if len(req.DocIDs) == 0 && req.MetadataCondition != nil {
		metas, err := getMetaByKBs(req.KBIDs)
		if err != nil {
			return nil, fmt.Errorf("failed to get metadata: %v", err)
		}
		filters := convertMetadataConditions(req.MetadataCondition)
		logic := "and"
		if l, ok := req.MetadataCondition["logic"].(string); ok {
			logic = l
		}
		req.DocIDs = metaFilter(metas, filters, logic)
		// If metadata_condition has conditions but no docs match, return empty result immediately
		// Matches Python lines 1539-1541: if not doc_ids and metadata_condition.get("conditions"): return empty
		conditions, hasConditions := req.MetadataCondition["conditions"].([]interface{})
		if len(req.DocIDs) == 0 && hasConditions && len(conditions) > 0 {
			return result, nil
		}
		// Otherwise set marker for no matches to avoid querying everything
		if len(req.DocIDs) == 0 {
			req.DocIDs = []string{"-999"} // marker for no matches
		}
	}
	
	// 4. Validate document ownership (matches Python validation)
	// Python validates: for doc_id in doc_ids: if doc_id not in doc_ids_list: error
	if len(req.DocIDs) > 0 && req.DocIDs[0] != "-999" {
		validDocIDs, err := listDocumentsByKBs(req.KBIDs)
		if err != nil {
			return nil, fmt.Errorf("failed to validate documents: %v", err)
		}
		validDocSet := make(map[string]bool)
		for _, id := range validDocIDs {
			validDocSet[id] = true
		}
		for _, docID := range req.DocIDs {
			if !validDocSet[docID] {
				return nil, fmt.Errorf("the datasets don't own the document %s", docID)
			}
		}
	}

	// Collect tenant IDs for index names
	tenantIDs := make(map[string]bool)
	for _, kb := range kbs {
		tenantIDs[kb.TenantID] = true
	}

	// Resolve tenantID if not provided
	if tenantID == "" {
		tenantID = kbs[0].TenantID
	}

	// 5. Get embedding model config
	embdConfig, err := s.llmService.GetTenantLLM(tenantID, embdID)
	if err != nil {
		return nil, fmt.Errorf("failed to get embedding model config: %v", err)
	}

	// 4. Preprocess query: cross-language translation and keyword extraction
	question := req.Question
	
	// Cross-language translation (matches Python cross_languages)
	if len(req.CrossLanguages) > 0 {
		translatedQ, err := s.crossLanguages(tenantID, question, req.CrossLanguages)
		if err == nil && translatedQ != "" {
			question = translatedQ
		}
	}
	
	// Keyword extraction (matches Python keyword_extraction)
	if req.Keyword {
		chatLLM, err := s.llmService.GetDefaultChatLLM(tenantID)
		if err == nil {
			keywords, err := s.extractKeywords(chatLLM, question)
			if err == nil && keywords != "" {
				question += " " + keywords
			}
		}
	}
	
	// 7. Get Query Embedding
	var queryVector []float64
	if len(req.QVec) > 0 {
		queryVector = req.QVec
	} else {
		embeddings, err := storage.CallEmbeddingAPI(
			embdConfig.ApiBase,
			embdConfig.ApiKey,
			embdConfig.LLMName,
			embdConfig.LLMFactory,
			embdConfig.MaxTokens,
			[]string{question},
		)
		if err != nil {
			return nil, fmt.Errorf("failed to get embeddings: %v", err)
		}
		queryVector = embeddings[0]
	}

	// 8. Build index names for all tenant IDs
	var indexNames []string
	for tid := range tenantIDs {
		indexNames = append(indexNames, storage.IndexName(tid))
	}
	indexStr := strings.Join(indexNames, ",")

	// 9. Calculate RERANK_LIMIT (matching Python logic)
	rerankLimit := int(math.Ceil(float64(64)/float64(req.PageSize))) * req.PageSize
	if req.PageSize <= 1 {
		rerankLimit = 1
	}

	// 10. Build rank_feature for tag-based scoring (matches Python label_question)
	tagService := NewTagService()
	rankFeature, _ := tagService.LabelQuestion(question, kbs)

	// 11. Build and execute search query
	highlightFields := []string{}
	if highlight {
		highlightFields = []string{"content_ltks", "title_tks"}
	}

	// Add vector field and tag_feas to source fields
	vectorField := fmt.Sprintf("q_%d_vec", len(queryVector))
	allSourceFields := append(sourceFields, vectorField, TAG_FLD, PAGERANK_FLD)

	// Tokenize question for keyword search to match index's pre-tokenized fields (matches Python behavior)
	// The fields *_tks and *_ltks are analyzed with "whitespace", so we must provide pre-stemmed tokens
	// Python's FulltextQueryer.question() generates a query with per-term IDF boosts and
	// bigram phrase proximity queries. We replicate that format here.
	tokens := utils.Tokenize(question)
	tokenizedQuestion := utils.BuildQueryText(tokens)

	// Python's search logic uses a FusionExpr with weights "0.05,0.95" for the initial retrieval
	// heavily favoring vector similarity to select candidates.
	// It then re-ranks them in memory using the user-provided weights (default 0.3 vector, 0.7 text).
	// To approximate this in Go without client-side re-ranking, we use the Python retrieval weight (0.95)
	// instead of the user-provided weight (0.3) for the ES query. 
	// This ensures we look at the same "high-vector-score" candidate pool as Python.
	// NOTE: We ignore req.VectorSimilarity for the ES retrieval query to match Python's hardcoded behavior
	retrievalVectorWeight := 0.95

	query := storage.BuildHybridQueryWithRankFeature(
		tokenizedQuestion,
		queryVector,
		req.KBIDs,
		req.DocIDs,
		req.TopK,
		rerankLimit,
		req.Similarity,
		retrievalVectorWeight,
		highlightFields,
		allSourceFields,
		rankFeature,
	)
	
	resp, err := storage.Search(indexStr, query)
	if err != nil {
		return nil, fmt.Errorf("search failed: %v", err)
	}
	
	// 7. Parse search results
	hits := getHits(resp)
	if len(hits) == 0 {
		return result, nil
	}

	// 8. Extract chunks from hits (also extracts tag_feas and pagerank for rank_feature scoring)
	searchResults := extractSearchResults(hits, queryVector, vectorField)

	// 9. Apply rank_feature scores to similarity calculation (matches Python _rank_feature_scores)
	// Python always passes rank_feature={"rank": 10} (default), which ensures pagerank is always added.
	// We must always call RankFeatureScores to add pagerank, even when LabelQuestion returns nil.
	if rankFeature == nil {
		rankFeature = map[string]float64{PAGERANK_FLD: 10}
	}
	if len(searchResults) > 0 {
		chunks := make([]map[string]interface{}, len(searchResults))
		for i, sr := range searchResults {
			chunks[i] = sr.RawSource
		}
		rankScores := tagService.RankFeatureScores(rankFeature, chunks)
		for i := range searchResults {
			searchResults[i].RankFeatureScore = rankScores[i]
		}
	}

	// 10. Rerank if rerank model is specified
	if req.RerankID != "" && len(searchResults) > 0 {
		rerankConfig, err := s.llmService.GetTenantLLM(tenantID, req.RerankID)
		if err == nil {
			// Build documents and token lists matching Python's rerank_by_model:
			// Python: content_ltks = sres.field[i][cfield].split()  ← simple whitespace split, NOT re-tokenize
			//         title_tks = [t for t in sres.field[i].get("title_tks", "").split() if t]
			//         important_kwd = sres.field[i].get("important_kwd", [])
			//         tks = content_ltks + title_tks + important_kwd
			// document = remove_redundant_spaces(" ".join(tks))
			documents := make([]string, len(searchResults))
			docTokensList := make([][]string, len(searchResults))
			for i, sr := range searchResults {
				// Use strings.Fields() to match Python's .split() on already-tokenized text
				contentTokens := strings.Fields(sr.ContentLtks)
				titleTokens := nonEmpty(strings.Fields(sr.TitleTks))
				combined := make([]string, 0, len(contentTokens)+len(titleTokens)+len(sr.ImportantKwd))
				combined = append(combined, contentTokens...)
				combined = append(combined, titleTokens...)
				combined = append(combined, sr.ImportantKwd...)
				docTokensList[i] = combined

				tks := sr.ContentLtks
				if sr.TitleTks != "" {
					tks += " " + sr.TitleTks
				}
				for _, kwd := range sr.ImportantKwd {
					tks += " " + kwd
				}
				documents[i] = removeRedundantSpaces(tks)
			}

			// Compute token similarities (matches Python: tksim = self.qryr.token_similarity(keywords, ins_tw))
			// Python: _, keywords = self.qryr.question(query) — includes synonym expansion
			queryTokens := utils.TokenizeWithSynonyms(question)
			tokenSims := utils.TokenSimilarityBatch(queryTokens, docTokensList)

			scores, err := storage.CallRerankAPI(
				rerankConfig.ApiBase,
				rerankConfig.ApiKey,
				rerankConfig.LLMName,
				question,
				documents,
				rerankConfig.LLMFactory,
			)
			if err == nil {
				for i := range searchResults {
					// Combine rerank score with keyword similarity + rank_feature (matches Python rerank_by_model)
					// Python: tkweight * tksim + vtweight * vtsim + rank_fea
					searchResults[i].TermSimilarity = tokenSims[i]
					baseSim := (1-req.VectorSimilarity)*tokenSims[i] + req.VectorSimilarity*scores[i]
					searchResults[i].Similarity = baseSim + searchResults[i].RankFeatureScore
					searchResults[i].VectorSimilarity = scores[i]
				}
			}
		}
        } else {
                // Without reranker, compute hybrid similarity using client-side reranking
                // This matches Python's rerank() method in search.py
                searchResults = clientSideRerank(searchResults, question, queryVector, 1-req.VectorSimilarity, req.VectorSimilarity)
        }

	// 11. Apply Knowledge Graph retrieval if enabled
	// NOTE: KG chunk is inserted AFTER sort/filter/paginate (see below),
	// matching Python: ranks["chunks"].insert(0, ck)
	var kgChunk *searchResult
	if req.UseKG {
		chatLLM, err := s.llmService.GetDefaultChatLLM(tenantID)
		if err == nil {
			embd := embdModelConfig{
				ModelName: embdConfig.LLMName,
				ApiKey:    embdConfig.ApiKey,
				ApiBase:   embdConfig.ApiBase,
				Factory:   embdConfig.LLMFactory,
				MaxTokens: embdConfig.MaxTokens,
			}
			llmInfo := &chatLLMInfo{
				LLMName:  chatLLM.LLMName,
				TenantID: tenantID,
			}
			chunk, err := s.kgService.Retrieval(question, tenantIDsList(tenantIDs), req.KBIDs,
				embd, llmInfo, 8196, 6, 6, 1, 0.3, 0.3)
			if err == nil && chunk.ContentWithWeight != "" {
				kgChunk = &chunk
			} else if err != nil {
				log.Printf("KG retrieval failed: %v", err)
			}
		}
	}

	// 12. Sort by similarity
	sort.Slice(searchResults, func(i, j int) bool {
		return searchResults[i].Similarity > searchResults[j].Similarity
	})

	// 11. Filter by similarity threshold
	var validResults []searchResult
	for _, sr := range searchResults {
		if sr.Similarity >= req.Similarity {
			validResults = append(validResults, sr)
		}
	}
	
	total := len(validResults)
	if total == 0 {
		return result, nil
	}

	// 12. Paginate
	maxPages := int(math.Max(float64(rerankLimit/req.PageSize), 1))
	pageIndex := (req.Page - 1) % maxPages
	begin := pageIndex * req.PageSize
	end := begin + req.PageSize
	if begin > len(validResults) {
		begin = len(validResults)
	}
	if end > len(validResults) {
		end = len(validResults)
	}

	pageResults := validResults[begin:end]

	// 12b. Apply TOC enhancement if enabled (matches Python flow: called on paginated chunks)
	// Python: retrieval_by_toc(question, ranks["chunks"], tenant_ids, chat_mdl, size)
	if req.TocEnhance && len(pageResults) > 0 {
		chatLLM, err := s.llmService.GetDefaultChatLLM(tenantID)
		if err == nil {
			enhancedResults, err := s.retrievalByTOC(question, pageResults, tenantIDsList(tenantIDs), chatLLM.LLMName, req.PageSize)
			if err == nil && len(enhancedResults) > 0 {
				pageResults = enhancedResults
			}
		}
	}

	// 12c. Insert KG chunk at index 0 of paginated results
	// Matches Python: ranks["chunks"].insert(0, ck) — done AFTER retrieval/rerank/pagination
	if kgChunk != nil {
		pageResults = append([]searchResult{*kgChunk}, pageResults...)
	}

	// 13. Build response chunks (matching Python format)
	chunks := make([]map[string]interface{}, 0, len(pageResults))
	for _, sr := range pageResults {
		chunk := map[string]interface{}{
			"chunk_id":            sr.ID,
			"content_ltks":        sr.ContentLtks,
			"content_with_weight": sr.ContentWithWeight,
			"doc_id":              sr.DocID,
			"docnm_kwd":           sr.DocnmKwd,
			"kb_id":               sr.KbID,
			"important_kwd":       sr.ImportantKwd,
			"image_id":            sr.ImgID,
			"similarity":          sr.Similarity,
			"vector_similarity":   sr.VectorSimilarity,
			"term_similarity":     sr.TermSimilarity,
			"positions":           sr.Positions,
			"doc_type_kwd":        sr.DocTypeKwd,
		}
		if highlight && sr.Highlight != "" {
			chunk["highlight"] = sr.Highlight
		} else if highlight {
			chunk["highlight"] = sr.ContentWithWeight
		}
		chunks = append(chunks, chunk)
	}

	// 14. Build doc aggregations
	docAggs := make(map[string]struct {
		DocID string
		Count int
	})
	for _, sr := range validResults {
		if _, exists := docAggs[sr.DocnmKwd]; !exists {
			docAggs[sr.DocnmKwd] = struct {
				DocID string
				Count int
			}{DocID: sr.DocID, Count: 0}
		}
		agg := docAggs[sr.DocnmKwd]
		agg.Count++
		docAggs[sr.DocnmKwd] = agg
	}

	// Sort by count descending
	type aggEntry struct {
		Name  string
		DocID string
		Count int
	}
	var aggList []aggEntry
	for name, agg := range docAggs {
		aggList = append(aggList, aggEntry{Name: name, DocID: agg.DocID, Count: agg.Count})
	}
	sort.Slice(aggList, func(i, j int) bool {
		return aggList[i].Count > aggList[j].Count
	})

	docAggsList := make([]map[string]interface{}, 0, len(aggList))
	for _, agg := range aggList {
		docAggsList = append(docAggsList, map[string]interface{}{
			"doc_name": agg.Name,
			"doc_id":   agg.DocID,
			"count":    agg.Count,
		})
	}

	return map[string]interface{}{
		"total":    total,
		"chunks":   chunks,
		"doc_aggs": docAggsList,
	}, nil
}

// RetrieveForRAG retrieves chunks formatted for RAG usage
func (s *RetrievalService) RetrieveForRAG(tenantID string, req RetrievalRequest) (*model.Reference, error) {
	result, err := s.Retrieve(tenantID, req)
	if err != nil {
		return nil, err
	}

	chunks, _ := result["chunks"].([]map[string]interface{})
	docAggs, _ := result["doc_aggs"].([]map[string]interface{})
	total, _ := result["total"].(int)

	ref := &model.Reference{
		Total:   total,
		Chunks:  make([]model.Chunk, len(chunks)),
		DocAggs: make([]model.DocAgg, len(docAggs)),
	}

	for i, chunk := range chunks {
		ref.Chunks[i] = model.Chunk{
			ChunkID:           getString(chunk, "chunk_id"),
			ContentWithWeight: getString(chunk, "content_with_weight"),
			ContentLtks:       getString(chunk, "content_ltks"),
			DocID:             getString(chunk, "doc_id"),
			DocnmKwd:          getString(chunk, "docnm_kwd"),
			KbID:              getString(chunk, "kb_id"),
			ImageID:           getString(chunk, "image_id"),
			Similarity:        getFloat(chunk, "similarity"),
			VectorSimilarity:  getFloat(chunk, "vector_similarity"),
			TermSimilarity:    getFloat(chunk, "term_similarity"),
			DocTypeKwd:        getString(chunk, "doc_type_kwd"),
			Highlight:         getString(chunk, "highlight"),
			ImportantKwd:      getStringSlice(chunk, "important_kwd"),
			Positions:         getIntSlice(chunk, "positions"),
		}
		// Get vector if available
		if v, ok := chunk["vector"].([]float64); ok {
			ref.Chunks[i].Vector = v
		}
	}

	for i, agg := range docAggs {
		ref.DocAggs[i] = model.DocAgg{
			DocName: getString(agg, "doc_name"),
			DocID:   getString(agg, "doc_id"),
			Count:   getInt(agg, "count"),
		}
	}

	return ref, nil
}

// FormatChunksForAPI formats chunks for the external API response
func FormatChunksForAPI(result map[string]interface{}) map[string]interface{} {
	chunks, _ := result["chunks"].([]map[string]interface{})

	// Rename keys to match Python API
	renamedChunks := make([]map[string]interface{}, len(chunks))
	for i, chunk := range chunks {
		renamedChunks[i] = map[string]interface{}{
			"id":                 chunk["chunk_id"],
			"content":            chunk["content_with_weight"],
			"document_id":        chunk["doc_id"],
			"important_keywords": chunk["important_kwd"],
			"document_keyword":   chunk["docnm_kwd"],
			"dataset_id":         chunk["kb_id"],
			"image_id":           chunk["image_id"],
			"similarity":         chunk["similarity"],
			"vector_similarity":  chunk["vector_similarity"],
			"term_similarity":    chunk["term_similarity"],
			"positions":          chunk["positions"],
		}
		if h, ok := chunk["highlight"]; ok {
			renamedChunks[i]["highlight"] = h
		}
	}

	return map[string]interface{}{
		"total":    result["total"],
		"chunks":   renamedChunks,
		"doc_aggs": result["doc_aggs"],
	}
}

// Rerank performs reranking of chunks by similarity
func (s *RetrievalService) Rerank(chunks []map[string]interface{}, question string) {
	sort.Slice(chunks, func(i, j int) bool {
		simI, _ := chunks[i]["similarity"].(float64)
		simJ, _ := chunks[j]["similarity"].(float64)
		return simI > simJ
	})
}

// searchResult holds parsed search result data
type searchResult struct {
	ID                string
	ESScore           float64
	ContentLtks       string
	ContentWithWeight string
	DocID             string
	DocnmKwd          string
	KbID              string
	ImgID             string
	ImportantKwd      []string
	Positions         []int
	DocTypeKwd        string
	Vector            []float64
	Highlight         string
	Similarity        float64
	VectorSimilarity  float64
	TermSimilarity    float64
	RankFeatureScore  float64                // Score from rank_feature (tag-based boosting)
	RawSource         map[string]interface{} // Raw source for rank_feature calculation
	// Token-based fields for Python-style reranking
	TitleTks          string
	QuestionTks       string
	Tokens            []string // Combined weighted tokens for similarity
}

func getHits(resp map[string]interface{}) []interface{} {
	if resp == nil {
		return nil
	}
	hitsObj, ok := resp["hits"].(map[string]interface{})
	if !ok {
		return nil
	}
	hits, ok := hitsObj["hits"].([]interface{})
	if !ok {
		return nil
	}
	return hits
}

func extractSearchResults(hits []interface{}, queryVector []float64, vectorField string) []searchResult {
	results := make([]searchResult, 0, len(hits))

	for _, hit := range hits {
		h, ok := hit.(map[string]interface{})
		if !ok {
			continue
		}

		source, ok := h["_source"].(map[string]interface{})
		if !ok {
			continue
		}

		sr := searchResult{
			ID:      getString(h, "_id"),
			ESScore: getFloat(h, "_score"),
		}

		sr.ContentLtks = getString(source, "content_ltks")
		sr.ContentWithWeight = getString(source, "content_with_weight")
		sr.DocID = getString(source, "doc_id")
		sr.DocnmKwd = getString(source, "docnm_kwd")
		sr.KbID = getString(source, "kb_id")
		sr.ImgID = getString(source, "img_id")
		sr.DocTypeKwd = getString(source, "doc_type_kwd")
		sr.ImportantKwd = getStringSlice(source, "important_kwd")
		sr.Positions = getIntSlice(source, "position_int")
		sr.TitleTks = getString(source, "title_tks")
		sr.QuestionTks = getString(source, "question_tks")

		// Store raw source for rank_feature calculation
		sr.RawSource = source

		// Get vector for reranking
		if vec, ok := source[vectorField].([]interface{}); ok {
			sr.Vector = make([]float64, len(vec))
			for i, v := range vec {
				if f, ok := v.(float64); ok {
					sr.Vector[i] = f
				}
			}
		}

		// Get highlight
		if highlight, ok := h["highlight"].(map[string]interface{}); ok {
			if contentHighlight, ok := highlight["content_with_weight"].([]interface{}); ok && len(contentHighlight) > 0 {
				sr.Highlight = fmt.Sprintf("%v", contentHighlight[0])
			}
		}

		// Calculate initial similarities from ES score
		sr.Similarity = sr.ESScore
		sr.VectorSimilarity = sr.ESScore
		sr.TermSimilarity = sr.ESScore

		// If we have vectors, compute cosine similarity
		if len(sr.Vector) > 0 && len(queryVector) == len(sr.Vector) {
			sr.VectorSimilarity = cosineSimilarity(queryVector, sr.Vector)
		}

		results = append(results, sr)
	}

	return results
}

func cosineSimilarity(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}

	var dotProduct, normA, normB float64
	for i := range a {
		dotProduct += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	if normA == 0 || normB == 0 {
		return 0
	}

	return dotProduct / (math.Sqrt(normA) * math.Sqrt(normB))
}

func getModelNameWithoutFactory(modelID string) string {
	// Remove factory suffix like "@OpenAI" from model name
	parts := strings.Split(modelID, "@")
	return parts[0]
}

// removeRedundantSpaces matches Python's common.string_utils.remove_redundant_spaces
// 1. Remove spaces after left-boundary characters (opening brackets, etc.)
// 2. Remove spaces before right-boundary characters (closing brackets, punctuation, etc.)
var (
	reLeftBoundary  = regexp.MustCompile(`(?i)([^a-z0-9.,\)>]) +([^ ])`)
	reRightBoundary = regexp.MustCompile(`(?i)([^ ]) +([^a-z0-9.,\(<])`)
)

func removeRedundantSpaces(s string) string {
	s = reLeftBoundary.ReplaceAllString(s, "${1}${2}")
	return reRightBoundary.ReplaceAllString(s, "${1}${2}")
}

// nonEmpty filters out empty strings from a slice.
// Matches Python's [t for t in s.split() if t].
func nonEmpty(ss []string) []string {
	out := make([]string, 0, len(ss))
	for _, s := range ss {
		if s != "" {
			out = append(out, s)
		}
	}
	return out
}

func getString(m map[string]interface{}, key string) string {
	if v, ok := m[key]; ok {
		if s, ok := v.(string); ok {
			return s
		}
	}
	return ""
}

func getFloat(m map[string]interface{}, key string) float64 {
	if v, ok := m[key]; ok {
		switch val := v.(type) {
		case float64:
			return val
		case float32:
			return float64(val)
		case int:
			return float64(val)
		case int64:
			return float64(val)
		}
	}
	return 0
}

func getInt(m map[string]interface{}, key string) int {
	if v, ok := m[key]; ok {
		switch val := v.(type) {
		case int:
			return val
		case int64:
			return int(val)
		case float64:
			return int(val)
		}
	}
	return 0
}

func getStringSlice(m map[string]interface{}, key string) []string {
	if v, ok := m[key]; ok {
		switch val := v.(type) {
		case []string:
			return val
		case []interface{}:
			result := make([]string, 0, len(val))
			for _, item := range val {
				if s, ok := item.(string); ok {
					result = append(result, s)
				}
			}
			return result
		case string:
			return []string{val}
		}
	}
	return nil
}

func getIntSlice(m map[string]interface{}, key string) []int {
	if v, ok := m[key]; ok {
		switch val := v.(type) {
		case []int:
			return val
		case []interface{}:
			result := make([]int, 0, len(val))
			for _, item := range val {
				switch n := item.(type) {
				case int:
					result = append(result, n)
				case int64:
					result = append(result, int(n))
				case float64:
					result = append(result, int(n))
				}
			}
			return result
		case string:
			var arr []int
			if json.Unmarshal([]byte(val), &arr) == nil {
				return arr
			}
		}
	}
	return nil
}

// listDocumentsByKBs returns list of document IDs belonging to the given KBs
// Matches Python KnowledgebaseService.list_documents_by_ids
func listDocumentsByKBs(kbIDs []string) ([]string, error) {
	var docIDs []string
	err := storage.DB.Table("document").
		Where("kb_id IN ?", kbIDs).
		Pluck("id", &docIDs).Error
	if err != nil {
		return nil, err
	}
	return docIDs, nil
}

// getMetaByKBs retrieves metadata from documents in the specified KBs
// Matches Python DocumentService.get_meta_by_kbs
func getMetaByKBs(kbIDs []string) (map[string]map[interface{}][]string, error) {
	var docs []struct {
		ID         string
		MetaFields string
	}
	err := storage.DB.Table("document").
		Select("id, meta_fields").
		Where("kb_id IN ?", kbIDs).
		Find(&docs).Error
	if err != nil {
		return nil, err
	}

	meta := make(map[string]map[interface{}][]string)
	for _, doc := range docs {
		var metaFields map[string]interface{}
		if err := json.Unmarshal([]byte(doc.MetaFields), &metaFields); err != nil {
			continue
		}
		for k, v := range metaFields {
			if _, ok := meta[k]; !ok {
				meta[k] = make(map[interface{}][]string)
			}
			// Handle list values
			vList := []interface{}{v}
			if vArr, ok := v.([]interface{}); ok {
				vList = vArr
			}
			for _, vv := range vList {
				if _, ok := meta[k][vv]; !ok {
					meta[k][vv] = []string{}
				}
				meta[k][vv] = append(meta[k][vv], doc.ID)
			}
		}
	}
	return meta, nil
}

// convertMetadataConditions converts metadata conditions from request format to filter format
// Matches Python convert_conditions
func convertMetadataConditions(metadataCondition map[string]interface{}) []map[string]interface{} {
	conditions, ok := metadataCondition["conditions"].([]interface{})
	if !ok {
		return []map[string]interface{}{}
	}

	opMapping := map[string]string{
		"is":     "=",
		"not is": "≠",
	}

	filters := make([]map[string]interface{}, 0, len(conditions))
	for _, cond := range conditions {
		condMap, ok := cond.(map[string]interface{})
		if !ok {
			continue
		}
		op := condMap["comparison_operator"].(string)
		if mappedOp, exists := opMapping[op]; exists {
			op = mappedOp
		}
		filters = append(filters, map[string]interface{}{
			"op":    op,
			"key":   condMap["name"],
			"value": condMap["value"],
		})
	}
	return filters
}

// metaFilter filters documents based on metadata conditions
// Matches Python meta_filter
func metaFilter(metas map[string]map[interface{}][]string, filters []map[string]interface{}, logic string) []string {
	docIDsSet := make(map[string]bool)
	first := true

	for key, v2docs := range metas {
		for _, filter := range filters {
			if key != filter["key"].(string) {
				continue
			}

			filteredIDs := filterByOperator(v2docs, filter["op"].(string), filter["value"])
			if first {
				for _, id := range filteredIDs {
					docIDsSet[id] = true
				}
				first = false
			} else {
				newSet := make(map[string]bool)
				for _, id := range filteredIDs {
					newSet[id] = true
				}
				if logic == "and" {
					// Intersection
					for id := range docIDsSet {
						if !newSet[id] {
							delete(docIDsSet, id)
						}
					}
				} else {
					// Union
					for id := range newSet {
						docIDsSet[id] = true
					}
				}
			}
			if len(docIDsSet) == 0 {
				return []string{}
			}
		}
	}

	docIDs := make([]string, 0, len(docIDsSet))
	for id := range docIDsSet {
		docIDs = append(docIDs, id)
	}
	return docIDs
}

// filterByOperator applies a single filter operator
func filterByOperator(v2docs map[interface{}][]string, operator string, value interface{}) []string {
	var ids []string
	for input, docIDs := range v2docs {
		match := false

		// Convert to string for comparison
		inputStr := fmt.Sprintf("%v", input)
		valueStr := fmt.Sprintf("%v", value)
		inputStrLower := strings.ToLower(inputStr)
		valueStrLower := strings.ToLower(valueStr)

		// Try numeric comparison for numeric operators
		var inputNum, valueNum float64
		var numericComparison bool
		if operator == "=" || operator == "≠" || operator == ">" || operator == "<" || operator == "≥" || operator == "≤" {
			if in, err1 := strconv.ParseFloat(inputStr, 64); err1 == nil {
				if vn, err2 := strconv.ParseFloat(valueStr, 64); err2 == nil {
					inputNum = in
					valueNum = vn
					numericComparison = true
				}
			}
		}

		switch operator {
		case "contains":
			match = strings.Contains(valueStrLower, inputStrLower)
		case "not contains":
			match = !strings.Contains(valueStrLower, inputStrLower)
		case "in":
			match = strings.Contains(valueStrLower, inputStrLower)
		case "not in":
			match = !strings.Contains(valueStrLower, inputStrLower)
		case "start with":
			match = strings.HasPrefix(valueStrLower, inputStrLower)
		case "end with":
			match = strings.HasSuffix(valueStrLower, inputStrLower)
		case "empty":
			match = inputStr == "" || inputStr == "null"
		case "not empty":
			match = inputStr != "" && inputStr != "null"
		case "=":
			if numericComparison {
				match = inputNum == valueNum
			} else {
				match = inputStrLower == valueStrLower
			}
		case "≠":
			if numericComparison {
				match = inputNum != valueNum
			} else {
				match = inputStrLower != valueStrLower
			}
		case ">":
			if numericComparison {
				match = inputNum > valueNum
			}
		case "<":
			if numericComparison {
				match = inputNum < valueNum
			}
		case "≥":
			if numericComparison {
				match = inputNum >= valueNum
			}
		case "≤":
			if numericComparison {
				match = inputNum <= valueNum
			}
		}

		if match {
			ids = append(ids, docIDs...)
		}
	}
	return ids
}

// crossLanguages translates query to multiple languages using LLM
// Matches Python cross_languages from rag/prompts/generator.py
func (s *RetrievalService) crossLanguages(tenantID, query string, languages []string) (string, error) {
	// Get chat LLM
	chatLLM, err := s.llmService.GetDefaultChatLLM(tenantID)
	if err != nil {
		return query, err
	}

	// Build prompts (simplified version)
	userPrompt := fmt.Sprintf("Query: %s\nLanguages: %v\n\nTranslate the query into each language and output them separated by '==='.", 
		query, languages)

	// Call LLM with temperature=0.2 (Python: async_chat(sys_prompt, msg, {"temperature": 0.2}))
	messages := []map[string]string{
		{"role": "user", "content": userPrompt},
	}
	opts := &storage.ChatOptions{
		Temperature: 0.2,
	}
	resp, err := s.llmService.ChatCompletionWithOptions(tenantID, chatLLM.LLMName, messages, false, opts)
	if err != nil {
		return query, err
	}
	defer resp.Body.Close()

	var result struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return query, err
	}

	if len(result.Choices) > 0 {
		content := result.Choices[0].Message.Content
		// Remove thinking tags and errors
		content = regexp.MustCompile(`(?s)^.*</think>`).ReplaceAllString(content, "")
		if strings.Contains(content, "**ERROR**") {
			return query, nil
		}
		// Join translations
		translations := strings.Split(content, "===")
		var validTranslations []string
		for _, t := range translations {
			t = strings.TrimSpace(t)
			if t != "" {
				validTranslations = append(validTranslations, t)
			}
		}
		if len(validTranslations) > 0 {
			return strings.Join(validTranslations, "\n"), nil
		}
	}

	return query, nil
}

// extractKeywords extracts keywords from query using LLM
// Matches Python keyword_extraction from rag/prompts/generator.py
// Uses Jinja2-style template from rag/prompts/keyword_prompt.md
func (s *RetrievalService) extractKeywords(chatLLM *model.TenantLLM, content string) (string, error) {
	return s.extractKeywordsWithTopN(chatLLM, content, 3)
}

// extractKeywordsWithTopN extracts keywords with configurable topn parameter
// Matches Python keyword_extraction(chat_mdl, content, topn=3)
func (s *RetrievalService) extractKeywordsWithTopN(chatLLM *model.TenantLLM, content string, topn int) (string, error) {
	// Load and render template from file (matches Python KEYWORD_PROMPT_TEMPLATE)
	sysPrompt := getKeywordPrompt(content, topn)

	messages := []map[string]string{
		{"role": "system", "content": sysPrompt},
		{"role": "user", "content": "Output: "},
	}

	// Python: async_chat(rendered_prompt, msg[1:], {"temperature": 0.2})
	opts := &storage.ChatOptions{
		Temperature: 0.2,
	}
	resp, err := s.llmService.ChatCompletionWithOptions(chatLLM.TenantID, chatLLM.LLMName, messages, false, opts)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	var result struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return "", err
	}

	if len(result.Choices) > 0 {
		kwd := result.Choices[0].Message.Content
		// Remove thinking tags (matches Python: re.sub(r"^.*</think>", "", kwd, flags=re.DOTALL))
		kwd = regexp.MustCompile(`(?s)^.*</think>`).ReplaceAllString(kwd, "")
		if strings.Contains(kwd, "**ERROR**") {
			return "", nil
		}
		return strings.TrimSpace(kwd), nil
	}

	return "", nil
}

// getKeywordPrompt loads and renders the keyword extraction prompt template
// Matches Python: PROMPT_JINJA_ENV.from_string(KEYWORD_PROMPT_TEMPLATE).render(content=content, topn=topn)
func getKeywordPrompt(content string, topn int) string {
	promptPath := filepath.Join("internal", "prompts", "keyword_prompt.md")
	templateBuf, err := os.ReadFile(promptPath)
	if err != nil {
		// Fallback to embedded template
		return getFallbackKeywordPrompt(content, topn)
	}

	// Parse and render template (Jinja-like {{ content }}, {{ topn }} syntax)
	tmpl, err := template.New("keyword_prompt").Delims("{{", "}}").Parse(string(templateBuf))
	if err != nil {
		return getFallbackKeywordPrompt(content, topn)
	}

	var buf bytes.Buffer
	if err := tmpl.Execute(&buf, map[string]interface{}{
		"content": content,
		"topn":    topn,
	}); err != nil {
		return getFallbackKeywordPrompt(content, topn)
	}

	return buf.String()
}

// getFallbackKeywordPrompt returns a fallback prompt if file loading fails
// Matches Python keyword_prompt.md template exactly
func getFallbackKeywordPrompt(content string, topn int) string {
	return fmt.Sprintf(`## Role
You are a text analyzer.

## Task
Extract the most important keywords/phrases of a given piece of text content.

## Requirements
- Summarize the text content, and give the top %d important keywords/phrases.
- The keywords MUST be in the same language as the given piece of text content.
- The keywords are delimited by ENGLISH COMMA.
- Output keywords ONLY.

---

## Text Content
%s`, topn, content)
}

// tenantIDsList converts tenant ID map to slice
func tenantIDsList(tenantIDs map[string]bool) []string {
	var result []string
	for id := range tenantIDs {
		result = append(result, id)
	}
	return result
}

// callLLM is a helper to call LLM for various tasks
// Uses temperature=0.2 matching Python generator.py defaults
func (s *RetrievalService) callLLM(modelName string, prompt string, tenantID string) (string, error) {
	messages := []map[string]string{
		{"role": "user", "content": prompt},
	}

	// Explicitly set temperature to match Python defaults
	opts := &storage.ChatOptions{
		Temperature: 0.2,
	}
	resp, err := s.llmService.ChatCompletionWithOptions(tenantID, modelName, messages, false, opts)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	var result struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return "", err
	}

	if len(result.Choices) > 0 {
		content := result.Choices[0].Message.Content
		// Remove thinking tags
		content = regexp.MustCompile(`(?s)<think>.*?</think>`).ReplaceAllString(content, "")
		return strings.TrimSpace(content), nil
	}

	return "", nil
}

// labelQuestion implements rank feature scoring based on tags
func (s *RetrievalService) labelQuestion(question string, tenantIDs []string, kbIDs []string, chatLLM string) (map[string]interface{}, error) {
	// Get tag KBs from parser_config
	var tagKBs []struct {
		TenantID string
		KBID     string
		AllTags  []string
	}

	for _, kbID := range kbIDs {
		var config struct {
			TagKBIDs []string `json:"tag_kb_id"`
		}
		err := storage.DB.Table("knowledgebase").
			Select("parser_config").
			Where("id = ?", kbID).
			Where("tenant_id IN ?", tenantIDs).
			Scan(&config).Error
		if err != nil {
			continue
		}

		// For each tag KB, get all tags
		for _, tagKBID := range config.TagKBIDs {
			var tags []string
			err := storage.DB.Table("chunk").
				Select("DISTINCT name_kwd").
				Where("kb_id = ?", tagKBID).
				Where("tenant_id IN ?", tenantIDs).
				Pluck("name_kwd", &tags).Error
			if err == nil && len(tags) > 0 {
				tagKBs = append(tagKBs, struct {
					TenantID string
					KBID     string
					AllTags  []string
				}{
					KBID:    tagKBID,
					AllTags: tags,
				})
			}
		}
	}

	if len(tagKBs) == 0 {
		return nil, nil
	}

	// TODO: Call LLM to tag the question and compute cosine similarity with chunk tags
	// This is a simplified version - Python version uses cosine similarity for ranking
	// For now, return empty map to indicate no rank boost
	_ = question // Use to avoid unused parameter warning
	return make(map[string]interface{}), nil
}

// flexInt handles both integer and string values for JSON unmarshaling
type flexInt int

func (fi *flexInt) UnmarshalJSON(data []byte) error {
	var intVal int
	if err := json.Unmarshal(data, &intVal); err == nil {
		*fi = flexInt(intVal)
		return nil
	}
	var strVal string
	if err := json.Unmarshal(data, &strVal); err == nil {
		n, err := strconv.Atoi(strVal)
		if err == nil {
			*fi = flexInt(n)
			return nil
		}
	}
	*fi = 0
	return nil
}

// tocItem represents a TOC entry parsed from content_with_weight JSON
type tocItem struct {
	Level flexInt  `json:"level"`
	Title string   `json:"title"`
	IDs   []string `json:"ids"`
}

// tocScoreResult represents the LLM's scoring response for a TOC item
type tocScoreResult struct {
	Level json.RawMessage `json:"level"`
	Title string          `json:"title"`
	Score int             `json:"score"`
}

// retrievalByTOC implements TOC-based retrieval enhancement matching Python's retrieval_by_toc
// Python flow:
// 1. Find best doc by cumulative similarity across chunks
// 2. Fetch TOC chunks (toc_kwd="toc") for that doc
// 3. Parse content_with_weight as JSON to get structured TOC [{level, title, ids}]
// 4. Call LLM with structured prompt to score each TOC item
// 5. Map scores to chunk IDs, merge with existing chunks
// 6. Return sorted top-N
func (s *RetrievalService) retrievalByTOC(question string, chunks []searchResult, tenantIDs []string, chatLLM string, topN int) ([]searchResult, error) {
	if len(chunks) == 0 {
		return chunks, nil
	}

	// 1. Find best document by cumulative similarity (matches Python)
	// Python: ranks = {}; for ck in chunks: ranks[doc_id] += similarity
	// doc_id = sorted(ranks, key=lambda x: x[1]*-1)[0][0]
	docRanks := make(map[string]float64)
	docKbID := make(map[string]string)
	for _, ck := range chunks {
		docRanks[ck.DocID] += ck.Similarity
		docKbID[ck.DocID] = ck.KbID
	}
	bestDocID := ""
	bestScore := -1.0
	for docID, score := range docRanks {
		if score > bestScore {
			bestScore = score
			bestDocID = docID
		}
	}
	kbIDs := []string{docKbID[bestDocID]}

	// 2. Build index names from tenant IDs
	var indexNames []string
	for _, tid := range tenantIDs {
		indexNames = append(indexNames, storage.IndexName(tid))
	}
	indexStr := strings.Join(indexNames, ",")

	// 3. Search for TOC chunks in this document
	// Python: self.dataStore.search(["content_with_weight"], [], {"doc_id": doc_id, "toc_kwd": "toc"}, [], ...)
	tocQuery := map[string]interface{}{
		"query": map[string]interface{}{
			"bool": map[string]interface{}{
				"must": []interface{}{
					map[string]interface{}{
						"term": map[string]interface{}{
							"doc_id": bestDocID,
						},
					},
					map[string]interface{}{
						"term": map[string]interface{}{
							"toc_kwd": "toc",
						},
					},
				},
				"filter": []interface{}{
					map[string]interface{}{
						"terms": map[string]interface{}{
							"kb_id": kbIDs,
						},
					},
				},
			},
		},
		"_source": []string{"content_with_weight"},
		"size":    128,
	}

	var tocBuf bytes.Buffer
	if err := json.NewEncoder(&tocBuf).Encode(tocQuery); err != nil {
		return chunks, err
	}

	res, err := storage.ES.Search(
		storage.ES.Search.WithContext(context.Background()),
		storage.ES.Search.WithIndex(indexStr),
		storage.ES.Search.WithBody(&tocBuf),
	)
	if err != nil {
		return chunks, err
	}
	defer res.Body.Close()

	if res.IsError() {
		return chunks, fmt.Errorf("ES TOC search error: %s", res.String())
	}

	var tocResult struct {
		Hits struct {
			Hits []struct {
				Source map[string]interface{} `json:"_source"`
			} `json:"hits"`
		} `json:"hits"`
	}
	if err := json.NewDecoder(res.Body).Decode(&tocResult); err != nil {
		return chunks, err
	}

	if len(tocResult.Hits.Hits) == 0 {
		return chunks, nil
	}

	// 4. Parse TOC content_with_weight as JSON (matches Python: json.loads(doc["content_with_weight"]))
	var toc []tocItem
	for _, hit := range tocResult.Hits.Hits {
		if content, ok := hit.Source["content_with_weight"].(string); ok {
			var items []tocItem
			if err := json.Unmarshal([]byte(content), &items); err != nil {
				log.Printf("TOC parse error: %v", err)
				continue
			}
			toc = append(toc, items...)
		}
	}
	if len(toc) == 0 {
		return chunks, nil
	}

	// 5. Build LLM prompt matching Python's TOC_RELEVANCE prompts
	// Python: toc_json = "[\n" + "\n".join([json.dumps({"level": d["level"], "title": d["title"]}) for d in toc]) + "\n]"
	var tocJSONLines []string
	for _, t := range toc {
		line, _ := json.Marshal(map[string]interface{}{"level": int(t.Level), "title": t.Title})
		tocJSONLines = append(tocJSONLines, string(line))
	}
	tocJSON := "[\n" + strings.Join(tocJSONLines, "\n") + "\n]\n"

	systemPrompt := `You are an expert logical reasoning assistant specializing in hierarchical Table of Contents (TOC) relevance evaluation.

## GOAL
You will receive:
1. A JSON list of TOC items, each with fields: {"level": <integer>, "title": <string>}
2. A user query (natural language question).

You must assign a relevance score (integer) to every TOC entry, based on how related its title is to the query.

## RULES

### Scoring System
- 5: highly relevant (directly answers or matches the query intent)
- 3: somewhat related (same topic or partially overlaps)
- 1: weakly related (vague or tangential)
- 0: no clear relation
- -1: explicitly irrelevant or contradictory

### Hierarchy Traversal
- The TOC is hierarchical: smaller level = higher layer (e.g., level 1 is top-level, level 2 is a subsection).
- You must traverse in hierarchical order — interpret the structure based on levels (1 > 2 > 3).
- If a high-level item (level 1) is strongly related (score 5), its child items (level 2, 3) are likely relevant too.
- If a high-level item is unrelated (-1 or 0), its deeper children are usually less relevant unless the titles clearly match the query.
- Lower (deeper) levels provide more specific content; prefer assigning higher scores if they directly match the query.

### Output Format
Return a JSON array, preserving the input order but adding a new key "score":
[{"level": 1, "title": "Introduction", "score": 0}, {"level": 2, "title": "Definition of Sustainability", "score": 5}]

### Constraints
- Output only the JSON array — no explanations or reasoning text.`

	userPrompt := fmt.Sprintf(`You will now receive:
1. A JSON list of TOC items (each with level and title)
2. A user query string.

Traverse the TOC hierarchically based on level numbers and assign scores (5,3,1,0,-1) according to the rules in the system prompt.
Output only the JSON array with the added "score" field.

---

**Input TOC:**
%s

**Query:**
%s`, tocJSON, question)

	// 6. Call LLM to score TOC items
	// Python uses gen_conf={"temperature": 0.0, "top_p": 0.9}
	messages := []map[string]string{
		{"role": "system", "content": systemPrompt},
		{"role": "user", "content": userPrompt},
	}

	opts := &storage.ChatOptions{
		Temperature:    0.0,
		TemperatureSet: true,
	}
	llmResp, err := s.llmService.ChatCompletionWithOptions(tenantIDs[0], chatLLM, messages, false, opts)
	if err != nil {
		return chunks, nil
	}
	defer llmResp.Body.Close()

	var chatResult struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(llmResp.Body).Decode(&chatResult); err != nil {
		return chunks, nil
	}

	if len(chatResult.Choices) == 0 {
		return chunks, nil
	}

	content := chatResult.Choices[0].Message.Content
	// Remove thinking tags
	content = regexp.MustCompile(`(?s)^.*</think>`).ReplaceAllString(content, "")
	// Remove markdown code block markers
	content = regexp.MustCompile("(?s)```json\\s*\\n?").ReplaceAllString(content, "")
	content = regexp.MustCompile("(?s)```\\s*$").ReplaceAllString(content, "")
	content = strings.TrimSpace(content)

	// 7. Parse LLM response as JSON array of scored TOC items
	var scoredTOC []tocScoreResult
	if err := json.Unmarshal([]byte(content), &scoredTOC); err != nil {
		log.Printf("TOC LLM response parse error: %v, content: %s", err, content)
		return chunks, nil
	}

	// 8. Map scores to chunk IDs (matches Python logic)
	// Python: for ti, sc in zip(toc, ans):
	//   if sc.get("score", -1) < 1: continue
	//   for id in ti.get("ids", []): id2score[id].append(sc["score"]/5.)
	// for id in id2score: id2score[id] = np.mean(id2score[id])
	// return [(id, sc) for id, sc in id2score.items() if sc >= 0.3][:topn]
	id2scores := make(map[string][]float64)
	for i := 0; i < len(toc) && i < len(scoredTOC); i++ {
		score := scoredTOC[i].Score
		if score < 1 {
			continue
		}
		normalizedScore := float64(score) / 5.0
		for _, id := range toc[i].IDs {
			id2scores[id] = append(id2scores[id], normalizedScore)
		}
	}

	// Compute mean scores and filter
	id2score := make(map[string]float64)
	for id, scores := range id2scores {
		sum := 0.0
		for _, s := range scores {
			sum += s
		}
		mean := sum / float64(len(scores))
		if mean >= 0.3 {
			id2score[id] = mean
		}
	}

	if len(id2score) == 0 {
		return chunks, nil
	}

	// 9. Merge with existing chunks (matches Python logic)
	// Python: for cid, sim in ids:
	//   if cid in id2idx: chunks[id2idx[cid]]["similarity"] += sim; continue
	//   chunk = self.dataStore.get(cid, idx_nms, kb_ids); ...append
	id2idx := make(map[string]int)
	for i, ck := range chunks {
		id2idx[ck.ID] = i
	}

	for cid, sim := range id2score {
		if idx, exists := id2idx[cid]; exists {
			// Add score to existing chunk's similarity (matches Python: chunks[id2idx[cid]]["similarity"] += sim)
			chunks[idx].Similarity += sim
			continue
		}

		// Fetch new chunk from ES (matches Python: chunk = self.dataStore.get(cid, idx_nms, kb_ids))
		for _, idxName := range indexNames {
			doc, err := storage.GetDocument(idxName, cid)
			if err != nil || doc == nil {
				continue
			}
			source, ok := doc["_source"].(map[string]interface{})
			if !ok {
				continue
			}

			newChunk := searchResult{
				ID:               cid,
				ContentLtks:      getString(source, "content_ltks"),
				ContentWithWeight: getString(source, "content_with_weight"),
				DocID:            bestDocID,
				DocnmKwd:         getString(source, "docnm_kwd"),
				KbID:             getString(source, "kb_id"),
				ImportantKwd:     getStringSlice(source, "important_kwd"),
				ImgID:            getString(source, "img_id"),
				Similarity:       sim,
				VectorSimilarity: sim,
				TermSimilarity:   sim,
				Positions:        getIntSlice(source, "position_int"),
				DocTypeKwd:       getString(source, "doc_type_kwd"),
			}

			// Get vector field
			for k, v := range source {
				if strings.HasSuffix(k, "_vec") {
					if vec, ok := v.([]interface{}); ok {
						newChunk.Vector = make([]float64, len(vec))
						for j, val := range vec {
							if f, ok := val.(float64); ok {
								newChunk.Vector[j] = f
							}
						}
					}
					break
				}
			}

			chunks = append(chunks, newChunk)
			break
		}
	}

	// 10. Sort by similarity descending, return top-N (matches Python)
	sort.Slice(chunks, func(i, j int) bool {
		return chunks[i].Similarity > chunks[j].Similarity
	})
	if len(chunks) > topN {
		chunks = chunks[:topN]
	}

	return chunks, nil
}

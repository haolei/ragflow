package service

import (
	"context"
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/model"
	"go-api-proxy/internal/storage"
	"math"
	"strings"
	"time"

	"github.com/cespare/xxhash/v2"
)

const (
	// Tag cache expiration time (10 minutes, matches Python)
	tagCacheTTL = 600 * time.Second
)

// TagService handles tag-based scoring (rank_feature)
type TagService struct{}

func NewTagService() *TagService {
	return &TagService{}
}

// LabelQuestion extracts tags from question based on tag KBs configured in parser_config
// Matches Python label_question from rag/app/tag.py
func (s *TagService) LabelQuestion(question string, kbs []model.Knowledgebase) (map[string]float64, error) {
	if question == "" || len(kbs) == 0 {
		return nil, nil
	}

	// Collect tag_kb_ids from all KBs' parser_config
	var tagKBIDs []string
	var topnTags int = 3

	for _, kb := range kbs {
		if kb.ParserConfig == "" {
			continue
		}
		var parserConfig struct {
			TagKBIDs  []string `json:"tag_kb_ids"`
			TopnTags  int      `json:"topn_tags"`
		}
		if err := json.Unmarshal([]byte(kb.ParserConfig), &parserConfig); err != nil {
			continue
		}
		if len(parserConfig.TagKBIDs) > 0 {
			tagKBIDs = append(tagKBIDs, parserConfig.TagKBIDs...)
		}
		if parserConfig.TopnTags > 0 {
			topnTags = parserConfig.TopnTags
		}
	}

	if len(tagKBIDs) == 0 {
		return nil, nil
	}

	// Deduplicate tagKBIDs
	tagKBIDsMap := make(map[string]bool)
	uniqueTagKBIDs := make([]string, 0)
	for _, id := range tagKBIDs {
		if !tagKBIDsMap[id] {
			tagKBIDsMap[id] = true
			uniqueTagKBIDs = append(uniqueTagKBIDs, id)
		}
	}
	tagKBIDs = uniqueTagKBIDs

	// Get all tags from cache or ES
	allTags, err := s.getAllTagsInPortion(tagKBIDs, kbs[0].TenantID)
	if err != nil || len(allTags) == 0 {
		return nil, err
	}

	// Get tenant IDs for tag KBs
	var tagKBs []model.Knowledgebase
	if err := storage.DB.Where("id IN ?", tagKBIDs).Find(&tagKBs).Error; err != nil {
		return nil, err
	}
	if len(tagKBs) == 0 {
		return nil, nil
	}

	tenantIDsMap := make(map[string]bool)
	for _, kb := range tagKBs {
		tenantIDsMap[kb.TenantID] = true
	}
	var tenantIDs []string
	for tid := range tenantIDsMap {
		tenantIDs = append(tenantIDs, tid)
	}

	// Call tag_query to get matching tags
	tags, err := s.tagQuery(question, tenantIDs, tagKBIDs, allTags, topnTags)
	if err != nil {
		return nil, err
	}

	return tags, nil
}

// getAllTagsInPortion retrieves all tags from tag KBs with their proportion
// Matches Python all_tags_in_portion from rag/nlp/search.py
func (s *TagService) getAllTagsInPortion(tagKBIDs []string, tenantID string) (map[string]float64, error) {
	// Try to get from cache first
	cacheKey := s.getTagsCacheKey(tagKBIDs)
	cachedTags, err := s.getTagsFromCache(cacheKey)
	if err == nil && cachedTags != nil {
		return cachedTags, nil
	}

	// Query ES for tag aggregation
	indexName := storage.IndexName(tenantID)
	
	// Build aggregation query
	query := map[string]interface{}{
		"query": map[string]interface{}{
			"bool": map[string]interface{}{
				"filter": []interface{}{
					map[string]interface{}{
						"terms": map[string]interface{}{
							"kb_id": tagKBIDs,
						},
					},
				},
			},
		},
		"size": 0,
		"aggs": map[string]interface{}{
			"aggs_tag_kwd": map[string]interface{}{
				"terms": map[string]interface{}{
					"field": "tag_kwd",
					"size":  1000000,
				},
			},
		},
	}

	resp, err := storage.Search(indexName, query)
	if err != nil {
		return nil, err
	}

	// Parse aggregation results
	aggs, ok := resp["aggregations"].(map[string]interface{})
	if !ok {
		return nil, nil
	}
	tagAgg, ok := aggs["aggs_tag_kwd"].(map[string]interface{})
	if !ok {
		return nil, nil
	}
	buckets, ok := tagAgg["buckets"].([]interface{})
	if !ok {
		return nil, nil
	}

	// Calculate total and proportions (matches Python: (c + 1) / (total + S))
	S := 1000.0
	var total float64
	tagCounts := make(map[string]float64)
	for _, bucket := range buckets {
		b, ok := bucket.(map[string]interface{})
		if !ok {
			continue
		}
		key, _ := b["key"].(string)
		count, _ := b["doc_count"].(float64)
		tagCounts[key] = count
		total += count
	}

	allTags := make(map[string]float64)
	for tag, count := range tagCounts {
		allTags[tag] = (count + 1) / (total + S)
	}

	// Cache the result
	s.setTagsToCache(cacheKey, allTags)

	return allTags, nil
}

// tagQuery matches question against tags and returns ranked results
// Matches Python tag_query from rag/nlp/search.py
func (s *TagService) tagQuery(question string, tenantIDs []string, kbIDs []string, allTags map[string]float64, topnTags int) (map[string]float64, error) {
	if len(tenantIDs) == 0 || len(kbIDs) == 0 {
		return nil, nil
	}

	// Build index names
	var indexNames []string
	for _, tid := range tenantIDs {
		indexNames = append(indexNames, storage.IndexName(tid))
	}
	indexStr := strings.Join(indexNames, ",")

	// Build query matching Python's qryr.question(question, min_match=0.0)
	query := map[string]interface{}{
		"query": map[string]interface{}{
			"bool": map[string]interface{}{
				"must": []interface{}{
					map[string]interface{}{
						"query_string": map[string]interface{}{
							"fields": []string{"content_ltks^2", "title_tks^10"},
							"query":  question,
							"minimum_should_match": "0%",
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
		"size": 0,
		"aggs": map[string]interface{}{
			"aggs_tag_kwd": map[string]interface{}{
				"terms": map[string]interface{}{
					"field": "tag_kwd",
					"size":  1000000,
				},
			},
		},
	}

	resp, err := storage.Search(indexStr, query)
	if err != nil {
		return nil, err
	}

	// Parse aggregation results
	aggs, ok := resp["aggregations"].(map[string]interface{})
	if !ok {
		return map[string]float64{}, nil
	}
	tagAgg, ok := aggs["aggs_tag_kwd"].(map[string]interface{})
	if !ok {
		return map[string]float64{}, nil
	}
	buckets, ok := tagAgg["buckets"].([]interface{})
	if !ok || len(buckets) == 0 {
		return map[string]float64{}, nil
	}

	// Calculate scores (matches Python formula)
	// tag_fea = sorted([(a, round(0.1*(c + 1) / (cnt + S) / max(1e-6, all_tags.get(a, 0.0001)))) for a, c in aggs],
	//                  key=lambda x: x[1] * -1)[:topn_tags]
	S := 1000.0
	var total float64
	tagCounts := make(map[string]float64)
	for _, bucket := range buckets {
		b, ok := bucket.(map[string]interface{})
		if !ok {
			continue
		}
		key, _ := b["key"].(string)
		count, _ := b["doc_count"].(float64)
		tagCounts[key] = count
		total += count
	}

	type tagScore struct {
		tag   string
		score float64
	}
	var scores []tagScore
	for tag, count := range tagCounts {
		allTagScore := allTags[tag]
		if allTagScore < 1e-6 {
			allTagScore = 0.0001
		}
		score := math.Round(0.1 * (count + 1) / (total + S) / allTagScore)
		scores = append(scores, tagScore{tag: tag, score: score})
	}

	// Sort by score descending
	for i := 0; i < len(scores)-1; i++ {
		for j := i + 1; j < len(scores); j++ {
			if scores[j].score > scores[i].score {
				scores[i], scores[j] = scores[j], scores[i]
			}
		}
	}

	// Take top N
	if len(scores) > topnTags {
		scores = scores[:topnTags]
	}

	// Build result map (replace dots with underscores, max(1, score))
	result := make(map[string]float64)
	for _, ts := range scores {
		key := strings.ReplaceAll(ts.tag, ".", "_")
		result[key] = math.Max(1, ts.score)
	}

	return result, nil
}

// RankFeatureScores calculates rank feature scores for search results
// Matches Python _rank_feature_scores from rag/nlp/search.py
func (s *TagService) RankFeatureScores(queryRankFeature map[string]float64, chunks []map[string]interface{}) []float64 {
	scores := make([]float64, len(chunks))

	// Get pagerank values
	for i, chunk := range chunks {
		if pr, ok := chunk[PAGERANK_FLD].(float64); ok {
			scores[i] = pr
		}
	}

	if len(queryRankFeature) == 0 {
		return scores
	}

	// Calculate query denominator: sqrt(sum(s*s for t,s in query_rfea))
	var qDenorSq float64
	for tag, score := range queryRankFeature {
		if tag != PAGERANK_FLD {
			qDenorSq += score * score
		}
	}
	qDenor := math.Sqrt(qDenorSq)
	if qDenor == 0 {
		return scores
	}

	// Calculate cosine similarity for each chunk's tags
	for i, chunk := range chunks {
		pagerank := scores[i] // Keep pagerank
		
		// Get chunk's tag_feas
		tagFeas, ok := chunk[TAG_FLD]
		if !ok {
			continue
		}

		var chunkTags map[string]float64
		switch v := tagFeas.(type) {
		case string:
			if err := json.Unmarshal([]byte(v), &chunkTags); err != nil {
				continue
			}
		case map[string]interface{}:
			chunkTags = make(map[string]float64)
			for k, val := range v {
				if f, ok := val.(float64); ok {
					chunkTags[k] = f
				}
			}
		case map[string]float64:
			chunkTags = v
		default:
			continue
		}

		if len(chunkTags) == 0 {
			continue
		}

		// Calculate cosine similarity
		// nor = sum(query_rfea[t] * sc for t, sc in chunk_tags if t in query_rfea)
		// denor = sum(sc * sc for sc in chunk_tags.values())
		// similarity = nor / sqrt(denor) / q_denor
		var nor, denorSq float64
		for tag, sc := range chunkTags {
			if queryScore, exists := queryRankFeature[tag]; exists {
				nor += queryScore * sc
			}
			denorSq += sc * sc
		}

		if denorSq > 0 {
			similarity := nor / math.Sqrt(denorSq) / qDenor
			scores[i] = similarity*10.0 + pagerank
		}
	}

	return scores
}

// getTagsCacheKey generates a cache key for tag KB IDs
func (s *TagService) getTagsCacheKey(kbIDs []string) string {
	h := xxhash.New()
	h.Write([]byte(fmt.Sprintf("%v", kbIDs)))
	return fmt.Sprintf("tags_%x", h.Sum64())
}

// getTagsFromCache retrieves tags from Redis cache
func (s *TagService) getTagsFromCache(key string) (map[string]float64, error) {
	if storage.Redis == nil {
		return nil, fmt.Errorf("redis not initialized")
	}

	ctx := context.Background()
	data, err := storage.Redis.Get(ctx, key).Bytes()
	if err != nil {
		return nil, err
	}

	var tags map[string]float64
	if err := json.Unmarshal(data, &tags); err != nil {
		return nil, err
	}

	return tags, nil
}

// setTagsToCache stores tags in Redis cache
func (s *TagService) setTagsToCache(key string, tags map[string]float64) error {
	if storage.Redis == nil {
		return nil
	}

	data, err := json.Marshal(tags)
	if err != nil {
		return err
	}

	ctx := context.Background()
	return storage.Redis.Set(ctx, key, data, tagCacheTTL).Err()
}

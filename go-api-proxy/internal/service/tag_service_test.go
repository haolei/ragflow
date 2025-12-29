package service

import (
	"testing"
)

func TestRankFeatureScores_EmptyQueryFeature(t *testing.T) {
	tagService := NewTagService()

	chunks := []map[string]interface{}{
		{"pagerank_fea": 0.5, "tag_feas": `{"tag1": 2.0}`},
		{"pagerank_fea": 0.3, "tag_feas": `{"tag2": 1.5}`},
		{"pagerank_fea": 0.0},
	}

	// With empty query rank feature, should only return pagerank values
	scores := tagService.RankFeatureScores(nil, chunks)

	if len(scores) != 3 {
		t.Errorf("Expected 3 scores, got %d", len(scores))
	}
	if scores[0] != 0.5 {
		t.Errorf("Expected score[0] = 0.5, got %f", scores[0])
	}
	if scores[1] != 0.3 {
		t.Errorf("Expected score[1] = 0.3, got %f", scores[1])
	}
	if scores[2] != 0.0 {
		t.Errorf("Expected score[2] = 0.0, got %f", scores[2])
	}
}

func TestRankFeatureScores_WithMatchingTags(t *testing.T) {
	tagService := NewTagService()

	// Query has tag1 with score 2.0
	queryFeature := map[string]float64{
		"tag1": 2.0,
	}

	// Chunk has same tag with same score - should get max cosine similarity
	chunks := []map[string]interface{}{
		{"pagerank_fea": 0.5, "tag_feas": `{"tag1": 2.0}`},
		{"pagerank_fea": 0.3, "tag_feas": `{"tag2": 1.5}`}, // No matching tags
		{"pagerank_fea": 0.0}, // No tags
	}

	scores := tagService.RankFeatureScores(queryFeature, chunks)

	if len(scores) != 3 {
		t.Errorf("Expected 3 scores, got %d", len(scores))
	}

	// First chunk has matching tag - should have high similarity
	// cosine = (2*2) / sqrt(4) / sqrt(4) = 4 / 2 / 2 = 1.0
	// final score = 1.0 * 10 + 0.5 = 10.5
	expectedScore0 := 10.0 + 0.5
	if scores[0] != expectedScore0 {
		t.Errorf("Expected score[0] = %f, got %f", expectedScore0, scores[0])
	}

	// Second chunk has no matching tags - should only have pagerank
	if scores[1] != 0.3 {
		t.Errorf("Expected score[1] = 0.3, got %f", scores[1])
	}

	// Third chunk has no tags - should be 0
	if scores[2] != 0.0 {
		t.Errorf("Expected score[2] = 0.0, got %f", scores[2])
	}
}

func TestRankFeatureScores_MapFormat(t *testing.T) {
	tagService := NewTagService()

	queryFeature := map[string]float64{
		"tag1": 2.0,
	}

	// Test with map[string]interface{} format (as returned from ES)
	chunks := []map[string]interface{}{
		{
			"pagerank_fea": 0.5,
			"tag_feas": map[string]interface{}{
				"tag1": 2.0,
			},
		},
	}

	scores := tagService.RankFeatureScores(queryFeature, chunks)

	if len(scores) != 1 {
		t.Errorf("Expected 1 score, got %d", len(scores))
	}

	expectedScore := 10.0 + 0.5
	if scores[0] != expectedScore {
		t.Errorf("Expected score = %f, got %f", expectedScore, scores[0])
	}
}

func TestRankFeatureScores_PartialMatch(t *testing.T) {
	tagService := NewTagService()

	// Query has two tags
	queryFeature := map[string]float64{
		"tag1": 2.0,
		"tag2": 3.0,
	}

	// Chunk has only one matching tag
	chunks := []map[string]interface{}{
		{
			"rank": 0.0,
			"tag_feas": `{"tag1": 2.0, "tag3": 1.0}`,
		},
	}

	scores := tagService.RankFeatureScores(queryFeature, chunks)

	// cosine = (2*2) / sqrt(4+9) / sqrt(4+1) = 4 / sqrt(13) / sqrt(5)
	// = 4 / 3.606 / 2.236 = 0.496
	// final score = 0.496 * 10 + 0 = ~4.96

	if len(scores) != 1 {
		t.Errorf("Expected 1 score, got %d", len(scores))
	}

	// Should be positive but less than perfect match
	if scores[0] <= 0 || scores[0] >= 10.0 {
		t.Errorf("Expected partial match score between 0 and 10, got %f", scores[0])
	}
}

func TestRankFeatureScores_PageRankOnly(t *testing.T) {
	tagService := NewTagService()

	// Query has pagerank feature
	queryFeature := map[string]float64{
		PAGERANK_FLD: 1.0,
	}

	chunks := []map[string]interface{}{
		{"pagerank_fea": 0.8},
		{"pagerank_fea": 0.4},
	}

	scores := tagService.RankFeatureScores(queryFeature, chunks)

	// PAGERANK_FLD is excluded from cosine calculation
	// So should just return pagerank values
	if scores[0] != 0.8 {
		t.Errorf("Expected score[0] = 0.8, got %f", scores[0])
	}
	if scores[1] != 0.4 {
		t.Errorf("Expected score[1] = 0.4, got %f", scores[1])
	}
}

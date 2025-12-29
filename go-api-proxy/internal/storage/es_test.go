package storage

import (
	"encoding/json"
	"testing"
)

func TestBuildHybridQueryWithRankFeature(t *testing.T) {
	question := "test question"
	queryVector := []float64{0.1, 0.2, 0.3}
	kbIDs := []string{"kb1", "kb2"}
	docIDs := []string{}
	topK := 10
	similarity := 0.2
	vectorWeight := 0.7
	highlightFields := []string{"content_ltks", "title_tks"}
	sourceFields := []string{"docnm_kwd", "content_ltks"}

	t.Run("without rank_feature", func(t *testing.T) {
		query := BuildHybridQuery(
			question,
			queryVector,
			kbIDs,
			docIDs,
			topK,
			similarity,
			vectorWeight,
			highlightFields,
			sourceFields,
		)

		// Check basic structure
		if query["knn"] == nil {
			t.Error("Expected knn to be present")
		}
		if query["query"] == nil {
			t.Error("Expected query to be present")
		}

		// Verify should clauses only have multi_match
		boolQuery := query["query"].(map[string]interface{})["bool"].(map[string]interface{})
		// Without rank_feature, there should be no "should" clauses
		shouldClauses, hasShould := boolQuery["should"]
		if hasShould && shouldClauses != nil {
			t.Errorf("Expected no should clauses without rank_feature, got %v", shouldClauses)
		}
	})

	t.Run("with rank_feature", func(t *testing.T) {
		rankFeature := map[string]float64{
			"tag1": 2.0,
			"tag2": 1.5,
		}

		query := BuildHybridQueryWithRankFeature(
			question,
			queryVector,
			kbIDs,
			docIDs,
			topK,
			topK,
			similarity,
			vectorWeight,
			highlightFields,
			sourceFields,
			rankFeature,
		)

		// Verify should clauses include rank_feature
		boolQuery := query["query"].(map[string]interface{})["bool"].(map[string]interface{})
		shouldClauses := boolQuery["should"].([]interface{})

		// Should have 2 rank_feature clauses (no multi_match in should anymore)
		if len(shouldClauses) != 2 {
			t.Errorf("Expected 2 should clauses (2 rank_feature), got %d", len(shouldClauses))
		}

		// Check that rank_feature clauses are correctly formatted
		hasRankFeature := false
		for _, clause := range shouldClauses {
			c := clause.(map[string]interface{})
			if _, ok := c["rank_feature"]; ok {
				hasRankFeature = true
				rf := c["rank_feature"].(map[string]interface{})
				field := rf["field"].(string)
				// Should be prefixed with tag_feas.
				if field != "tag_feas.tag1" && field != "tag_feas.tag2" {
					t.Errorf("Unexpected rank_feature field: %s", field)
				}
			}
		}
		if !hasRankFeature {
			t.Error("Expected rank_feature clauses to be present")
		}
	})

	t.Run("with pagerank", func(t *testing.T) {
		rankFeature := map[string]float64{
			"pagerank_fea": 1.0, // PAGERANK_FLD
			"tag1":         2.0,
		}

		query := BuildHybridQueryWithRankFeature(
			question,
			queryVector,
			kbIDs,
			docIDs,
			topK,
			topK,
			similarity,
			vectorWeight,
			highlightFields,
			sourceFields,
			rankFeature,
		)

		boolQuery := query["query"].(map[string]interface{})["bool"].(map[string]interface{})
		shouldClauses := boolQuery["should"].([]interface{})

		// Should have 2 rank_feature clauses
		if len(shouldClauses) != 2 {
			t.Errorf("Expected 2 should clauses, got %d", len(shouldClauses))
		}

		// Check that pagerank field is not prefixed
		foundPagerank := false
		foundTagged := false
		for _, clause := range shouldClauses {
			c := clause.(map[string]interface{})
			if rf, ok := c["rank_feature"]; ok {
				rfMap := rf.(map[string]interface{})
				field := rfMap["field"].(string)
				if field == "pagerank_fea" {
					foundPagerank = true
				}
				if field == "tag_feas.tag1" {
					foundTagged = true
				}
			}
		}
		if !foundPagerank {
			t.Error("Expected pagerank field without tag_feas prefix")
		}
		if !foundTagged {
			t.Error("Expected tag1 field with tag_feas prefix")
		}
	})

	t.Run("query is valid JSON", func(t *testing.T) {
		rankFeature := map[string]float64{
			"tag1": 2.0,
		}

		query := BuildHybridQueryWithRankFeature(
			question,
			queryVector,
			kbIDs,
			docIDs,
			topK,
			topK,
			similarity,
			vectorWeight,
			highlightFields,
			sourceFields,
			rankFeature,
		)

		// Should be serializable to JSON
		jsonBytes, err := json.Marshal(query)
		if err != nil {
			t.Errorf("Failed to marshal query to JSON: %v", err)
		}
		if len(jsonBytes) == 0 {
			t.Error("Expected non-empty JSON")
		}
	})
}

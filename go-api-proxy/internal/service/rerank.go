package service

import (
	"go-api-proxy/internal/utils"
	"strings"
)

// clientSideRerank implements Python-style client-side reranking
// Matches Python's rerank() method from rag/nlp/search.py lines 292-329
func clientSideRerank(searchResults []searchResult, question string, queryVector []float64, tkweight, vtweight float64) []searchResult {
	if len(searchResults) == 0 {
		return searchResults
	}
	
	// Tokenize query with synonyms (matches Python: _, keywords = self.qryr.question(query))
	queryTokens := utils.TokenizeWithSynonyms(question)
	
	// Prepare document tokens for each result
	// Python: content_ltks = list(OrderedDict.fromkeys(sres.field[i][cfield].split()))
	//         title_tks = [t for t in sres.field[i].get("title_tks", "").split() if t]
	//         question_tks = [t for t in sres.field[i].get("question_tks", "").split() if t]
	//         important_kwd = sres.field[i].get("important_kwd", [])
	//         tks = content_ltks + title_tks * 2 + important_kwd * 5 + question_tks * 6
	docTokensList := make([][]string, len(searchResults))
	for i, sr := range searchResults {
		// OrderedDict.fromkeys dedup for content_ltks
		contentTokens := uniqueOrdered(strings.Fields(sr.ContentLtks))
		titleTokens := nonEmpty(strings.Fields(sr.TitleTks))
		questionTokens := nonEmpty(strings.Fields(sr.QuestionTks))
		importantTokens := sr.ImportantKwd // Already tokenized
		
		// Combine with weights (Python multiplies by repeating)
		combined := make([]string, 0, len(contentTokens)+len(titleTokens)*2+len(importantTokens)*5+len(questionTokens)*6)
		combined = append(combined, contentTokens...)
		for j := 0; j < 2; j++ {
			combined = append(combined, titleTokens...)
		}
		for j := 0; j < 5; j++ {
			combined = append(combined, importantTokens...)
		}
		for j := 0; j < 6; j++ {
			combined = append(combined, questionTokens...)
		}
		
		docTokensList[i] = combined
		searchResults[i].Tokens = combined
	}
	
	// Calculate vector similarities (already computed in extractSearchResults)
	vectorSims := make([]float64, len(searchResults))
	for i, sr := range searchResults {
		vectorSims[i] = sr.VectorSimilarity
	}
	
	// Calculate token similarities (matches Python: self.qryr.token_similarity)
	tokenSims := utils.TokenSimilarityBatch(queryTokens, docTokensList)
	
	// Combine similarities: hybrid_sim = vector_sim * vtweight + token_sim * tkweight
	// Then add rank_feature scores
	for i := range searchResults {
		hybridSim := vectorSims[i]*vtweight + tokenSims[i]*tkweight
		searchResults[i].Similarity = hybridSim + searchResults[i].RankFeatureScore
		searchResults[i].TermSimilarity = tokenSims[i]
	}
	
	return searchResults
}

// uniqueOrdered removes duplicates while preserving order (matches Python's OrderedDict.fromkeys)
func uniqueOrdered(ss []string) []string {
	seen := make(map[string]bool)
	out := make([]string, 0, len(ss))
	for _, s := range ss {
		if !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

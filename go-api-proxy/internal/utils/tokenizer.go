package utils

import (
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"

	"github.com/kljensen/snowball"
)

// Tokenize splits text into tokens using the RagTokenizer (HUQIE dictionary).
// Matches Python's rag_tokenizer.tokenize() behavior exactly.
// Returns a list of stemmed/segmented tokens.
func Tokenize(text string) []string {
	rt := GetRagTokenizer()
	if rt != nil && len(rt.trie) > 0 {
		// Use full RagTokenizer (matches Python)
		result := rt.Tokenize(text)
		return strings.Fields(result)
	}

	// Fallback: simple Snowball stemming (when HUQIE not loaded)
	text = strings.ToLower(text)
	tokens := []string{}
	for _, token := range strings.Fields(text) {
		token = strings.TrimFunc(token, func(r rune) bool {
			return !isLetterOrDigit(r)
		})
		if token != "" {
			stemmed, err := snowball.Stem(token, "english", true)
			if err == nil {
				tokens = append(tokens, stemmed)
			} else {
				tokens = append(tokens, token)
			}
		}
	}
	return tokens
}

func isLetterOrDigit(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '_' || r == '-'
}

// TokenizeWithSynonyms matches Python's FulltextQueryer.question() keyword extraction.
// Returns the base tokens + tokenized synonyms for each token, matching:
//   keywords = [t for t in tks if t]
//   for tk, w in tks_w[:256]:
//       syn = self.syn.lookup(tk)
//       syn = rag_tokenizer.tokenize(" ".join(syn)).split()
//       keywords.extend(syn)
func TokenizeWithSynonyms(text string) []string {
	tokens := Tokenize(text)
	keywords := make([]string, 0, len(tokens)*2)
	for _, t := range tokens {
		if t != "" {
			keywords = append(keywords, t)
		}
	}

	syn := synonymDealer
	if syn == nil {
		return keywords
	}

	rt := GetRagTokenizer()
	for _, tk := range tokens {
		if tk == "" {
			continue
		}
		syns := syn.Lookup(tk, 8)
		if len(syns) == 0 {
			continue
		}
		// Python: syn = rag_tokenizer.tokenize(" ".join(syn)).split()
		synText := strings.Join(syns, " ")
		if rt != nil && len(rt.trie) > 0 {
			synTokenized := rt.Tokenize(synText)
			for _, s := range strings.Fields(synTokenized) {
				if s != "" {
					keywords = append(keywords, s)
				}
			}
		} else {
			for _, s := range strings.Fields(synText) {
				if s != "" {
					keywords = append(keywords, s)
				}
			}
		}
	}

	return keywords
}

// TermFrequency calculates term frequency for tokens
func TermFrequency(tokens []string) map[string]float64 {
	tf := make(map[string]float64)
	for _, token := range tokens {
		tf[token]++
	}
	
	// Normalize by document length (BM25-style)
	docLen := float64(len(tokens))
	if docLen > 0 {
		for token := range tf {
			tf[token] = tf[token] / docLen
		}
	}
	
	return tf
}

// TokenSimilarity calculates similarity between query tokens and document tokens
// Uses term weights from TermWeightDealer when available.
// Matches Python's query.py FulltextQueryer.similarity()
func TokenSimilarity(queryTokens []string, docTokens []string) float64 {
	if len(queryTokens) == 0 || len(docTokens) == 0 {
		return 0.0
	}
	
	tw := GetTermWeightDealer()
	if tw != nil {
		// Use IDF-based weights (matches Python)
		qtwt := make(map[string]float64)
		for _, tw := range tw.Weights(queryTokens, false) {
			qtwt[tw.Token] += tw.Weight
		}
		dtwt := make(map[string]float64)
		for _, tw := range tw.Weights(docTokens, false) {
			dtwt[tw.Token] += tw.Weight
		}
		
		s := 1e-9
		for k, v := range qtwt {
			if _, ok := dtwt[k]; ok {
				s += v
			}
		}
		q := 1e-9
		for _, v := range qtwt {
			q += v
		}
		return s / q
	}

	// Fallback: simple TF-based similarity
	queryTF := TermFrequency(queryTokens)
	docTF := TermFrequency(docTokens)
	
	score := 1e-9
	for token, qWeight := range queryTF {
		if _, exists := docTF[token]; exists {
			score += qWeight
		}
	}
	queryNorm := 1e-9
	for _, weight := range queryTF {
		queryNorm += weight
	}
	return score / queryNorm
}

// TokenSimilarityBatch calculates token similarity for multiple documents
func TokenSimilarityBatch(queryTokens []string, docTokensList [][]string) []float64 {
	similarities := make([]float64, len(docTokensList))
	for i, docTokens := range docTokensList {
		similarities[i] = TokenSimilarity(queryTokens, docTokens)
	}
	return similarities
}

// CombineTokens combines multiple token lists with weights
// Used to combine content_ltks, title_tks, important_kwd, question_tks
func CombineTokens(tokenLists ...[]string) []string {
	combined := []string{}
	for _, tokens := range tokenLists {
		combined = append(combined, tokens...)
	}
	return combined
}

// BuildQueryText formats tokenized terms into a query_string that matches
// Python's FulltextQueryer.question() output. Uses IDF-based term weights
// from TermWeightDealer when available, with synonym expansion and bigram phrases.
//
// Matches Python query.py: English path (lines 57-78)
func BuildQueryText(tokens []string) string {
	return BuildQueryTextWithSynonyms(tokens, true)
}

// BuildQueryTextWithSynonyms formats tokenized terms with optional synonym expansion.
// Uses IDF-based term weights from TermWeightDealer when available.
func BuildQueryTextWithSynonyms(tokens []string, useSynonyms bool) string {
	if len(tokens) == 0 {
		return ""
	}

	// Get term weights
	tw := GetTermWeightDealer()
	rt := GetRagTokenizer()
	
	// Compute (token, weight) pairs
	type tkw struct {
		token  string
		weight float64
	}
	var tksW []tkw

	if tw != nil {
		// Use IDF-based weights (matches Python)
		weights := tw.Weights(tokens, false)
		for _, w := range weights {
			tksW = append(tksW, tkw{w.Token, w.Weight})
		}
	} else {
		// Fallback: uniform weights
		w := 1.0 / float64(len(tokens))
		for _, tk := range tokens {
			tksW = append(tksW, tkw{tk, w})
		}
	}

	// Clean tokens (matches Python regex filters)
	skipRe := regexp.MustCompile(`^[.^+\(\)-]`)
	cleanRe1 := regexp.MustCompile(`[ \\"'^]`)
	cleanRe2 := regexp.MustCompile(`^[a-z0-9]$`)
	cleanRe3 := regexp.MustCompile(`^[\+-]`)

	var cleaned []tkw
	for _, tw := range tksW {
		tk := cleanRe1.ReplaceAllString(tw.token, "")
		if tk == "" {
			continue
		}
		tk = cleanRe2.ReplaceAllString(tk, "")
		if tk == "" {
			continue
		}
		tk = cleanRe3.ReplaceAllString(tk, "")
		tk = strings.TrimSpace(tk)
		if tk == "" {
			continue
		}
		if skipRe.MatchString(tk) {
			continue
		}
		cleaned = append(cleaned, tkw{tk, tw.weight})
	}

	if len(cleaned) == 0 {
		return strings.Join(tokens, " ")
	}

	// Limit to 256 tokens (matches Python: tks_w[:256])
	if len(cleaned) > 256 {
		cleaned = cleaned[:256]
	}

	var parts []string

	// Individual term clauses with synonym expansion
	// Python: q = ["({}^{:.4f}".format(tk, w) + " {})".format(syn) ...]
	for _, tw := range cleaned {
		synPart := ""
		if useSynonyms {
			syns := LookupSynonyms(tw.token)
			if len(syns) > 0 {
				synWeight := tw.weight / 4.0
				var synTerms []string
				for _, s := range syns {
					var stemmed []string
					if rt != nil {
						stemmed = strings.Fields(rt.Tokenize(s))
					} else {
						stemmed = Tokenize(s)
					}
					for _, st := range stemmed {
						st = strings.TrimSpace(st)
						if st != "" && st != tw.token {
							synTerms = append(synTerms, fmt.Sprintf("\"%s\"^%.4f", st, synWeight))
						}
					}
				}
				if len(synTerms) > 0 {
					synPart = " " + strings.Join(synTerms, " ")
				}
			}
		}
		parts = append(parts, fmt.Sprintf("(%s^%.4f%s)", tw.token, tw.weight, synPart))
	}

	// Bigram phrase proximity clauses
	// Python: max(tks_w[i-1][1], tks_w[i][1]) * 2
	for i := 1; i < len(cleaned); i++ {
		left := strings.TrimSpace(cleaned[i-1].token)
		right := strings.TrimSpace(cleaned[i].token)
		if left == "" || right == "" {
			continue
		}
		phraseWeight := math.Max(cleaned[i-1].weight, cleaned[i].weight) * 2
		parts = append(parts, fmt.Sprintf("\"%s %s\"^%.4f", left, right, phraseWeight))
	}

	return strings.Join(parts, " ")
}

// BuildChineseQueryText builds a query for Chinese text.
// Matches Python query.py: Chinese path (lines 80-170)
func BuildChineseQueryText(txt string) string {
	rt := GetRagTokenizer()
	tw := GetTermWeightDealer()
	if rt == nil || tw == nil {
		return txt
	}

	// Python: self.tw.split(txt)[:256]
	parts := tw.Split(txt)
	if len(parts) > 256 {
		parts = parts[:256]
	}

	subSpecialChar := regexp.MustCompile(`[,\./;'\[\]\\` + "`" + `~!@#$%\^&\*\(\)=\+_<>\?:"\{\}\|，。；''【】、！￥……（）——《》？：""-]+`)

	var qs []string
	for _, tt := range parts {
		if tt == "" {
			continue
		}
		twts := tw.Weights([]string{tt}, true)
		syns := LookupSynonyms(tt)

		// Sort by weight descending
		sort.Slice(twts, func(i, j int) bool { return twts[i].Weight > twts[j].Weight })

		var tms []string
		for _, twt := range twts {
			tk := twt.Token
			w := twt.Weight

			// Fine-grained tokenize if needed
			var sm []string
			if needFineGrainedTokenize(tk) {
				smRaw := strings.Fields(rt.FineGrainedTokenize(tk))
				for _, m := range smRaw {
					m = subSpecialChar.ReplaceAllString(m, "")
					if len([]rune(m)) > 1 {
						m = subSpecialCharStr(m)
						if len([]rune(m)) > 1 {
							sm = append(sm, m)
						}
					}
				}
			}

			// Get synonyms for this sub-token
			tkSyns := LookupSynonyms(tk)
			var tkSynStrs []string
			for _, s := range tkSyns {
				s = subSpecialCharStr(s)
				if s != "" {
					fgt := rt.FineGrainedTokenize(s)
					if strings.Contains(fgt, " ") {
						tkSynStrs = append(tkSynStrs, fmt.Sprintf("\"%s\"", fgt))
					} else {
						tkSynStrs = append(tkSynStrs, fgt)
					}
				}
			}

			tk = subSpecialCharStr(tk)
			if strings.Contains(tk, " ") {
				tk = fmt.Sprintf("\"%s\"", tk)
			}
			if len(tkSynStrs) > 0 {
				tk = fmt.Sprintf("(%s OR (%s)^0.2)", tk, strings.Join(tkSynStrs, " "))
			}
			if len(sm) > 0 {
				tk = fmt.Sprintf("%s OR \"%s\" OR (\"%s\"~2)^0.5", tk, strings.Join(sm, " "), strings.Join(sm, " "))
			}
			if strings.TrimSpace(tk) != "" {
				tms = append(tms, fmt.Sprintf("(%s)^%g", tk, w))
			}
		}

		tmsStr := strings.Join(tms, " ")

		if len(twts) > 1 {
			tmsStr += fmt.Sprintf(" (\"%s\"~2)^1.5", rt.Tokenize(tt))
		}

		synParts := []string{}
		for _, s := range syns {
			s = subSpecialCharStr(s)
			if s != "" {
				synParts = append(synParts, fmt.Sprintf("\"%s\"", rt.Tokenize(s)))
			}
		}
		synStr := strings.Join(synParts, " OR ")

		if synStr != "" && tmsStr != "" {
			tmsStr = fmt.Sprintf("(%s)^5 OR (%s)^0.7", tmsStr, synStr)
		}

		qs = append(qs, tmsStr)
	}

	if len(qs) > 0 {
		var nonEmpty []string
		for _, q := range qs {
			if q != "" {
				nonEmpty = append(nonEmpty, fmt.Sprintf("(%s)", q))
			}
		}
		if len(nonEmpty) > 0 {
			return strings.Join(nonEmpty, " OR ")
		}
	}
	return txt
}

func needFineGrainedTokenize(tk string) bool {
	if len([]rune(tk)) < 3 {
		return false
	}
	re := regexp.MustCompile(`^[0-9a-z\.\+#_\*-]+$`)
	return !re.MatchString(tk)
}

func subSpecialCharStr(s string) string {
	re := regexp.MustCompile(`[+\-&|!(){}[\]^"~*?:\\\/]`)
	return re.ReplaceAllString(s, "")
}

// IDF calculation (for future BM25 enhancement)
func CalculateIDF(docCount int, termDocCount int) float64 {
	if termDocCount == 0 {
		return 0.0
	}
	return math.Log(float64(docCount) / float64(termDocCount))
}

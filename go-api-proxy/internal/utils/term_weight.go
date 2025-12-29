package utils

import (
	"encoding/json"
	"fmt"
	"log"
	"math"
	"os"
	"regexp"
	"strings"
	"sync"
)

// TermWeightDealer matches Python's rag/nlp/term_weight.py Dealer class.
// It computes IDF-based term weights using the HUQIE dictionary and NER data.
type TermWeightDealer struct {
	ne       map[string]string // NER entities from ner.json
	df       map[string]int    // Document frequency from term.freq (if available)
	stopWords map[string]bool
}

var (
	termWeightDealer     *TermWeightDealer
	termWeightDealerOnce sync.Once
)

// GetTermWeightDealer returns the singleton TermWeightDealer.
func GetTermWeightDealer() *TermWeightDealer {
	return termWeightDealer
}

// InitTermWeightDealer initializes the global term weight dealer.
func InitTermWeightDealer(nerJSONPath string, termFreqPath string) {
	termWeightDealerOnce.Do(func() {
		termWeightDealer = newTermWeightDealer(nerJSONPath, termFreqPath)
	})
}

func newTermWeightDealer(nerJSONPath, termFreqPath string) *TermWeightDealer {
	d := &TermWeightDealer{
		ne: make(map[string]string),
		df: make(map[string]int),
		stopWords: map[string]bool{
			"请问": true, "您": true, "你": true, "我": true, "他": true,
			"是": true, "的": true, "就": true, "有": true, "于": true,
			"及": true, "即": true, "在": true, "为": true, "最": true,
			"从": true, "以": true, "了": true, "将": true, "与": true,
			"吗": true, "吧": true, "中": true, "#": true, "什么": true,
			"怎么": true, "哪个": true, "哪些": true, "啥": true, "相关": true,
		},
	}

	// Load ner.json
	if nerJSONPath != "" {
		data, err := os.ReadFile(nerJSONPath)
		if err != nil {
			log.Printf("Warning: Load ner.json FAIL: %v", err)
		} else {
			if err := json.Unmarshal(data, &d.ne); err != nil {
				log.Printf("Warning: Parse ner.json FAIL: %v", err)
			} else {
				log.Printf("TermWeightDealer: loaded %d NER entries", len(d.ne))
			}
		}
	}

	// Load term.freq (if exists)
	if termFreqPath != "" {
		if data, err := os.ReadFile(termFreqPath); err == nil {
			lines := strings.Split(string(data), "\n")
			for _, line := range lines {
				line = strings.TrimSpace(line)
				if line == "" {
					continue
				}
				parts := strings.SplitN(line, "\t", 2)
				if len(parts) == 2 {
					var freq int
					_, err := fmt.Sscanf(parts[1], "%d", &freq)
					if err == nil {
						d.df[parts[0]] = freq
					}
				} else {
					d.df[parts[0]] = 0
				}
			}
			log.Printf("TermWeightDealer: loaded %d term.freq entries", len(d.df))
		} else {
			log.Printf("Warning: Load term.freq FAIL: %v", err)
		}
	}

	return d
}

// Weights computes IDF-based term weights for a list of tokens.
// Matches Python: term_weight.Dealer.weights(tks, preprocess=False)
// Returns list of (token, normalized_weight) pairs.
func (d *TermWeightDealer) Weights(tks []string, preprocess bool) []TokenWeight {
	if len(tks) == 0 {
		return nil
	}

	rt := GetRagTokenizer()

	numPattern := regexp.MustCompile(`^[0-9,.]{2,}$`)
	shortLetterPattern := regexp.MustCompile(`^[a-z]{1,2}$`)
	numSpacePattern := regexp.MustCompile(`^[0-9. -]{2,}$`)
	letterPattern := regexp.MustCompile(`^[a-z. -]+$`)

	ner := func(t string) float64 {
		if numPattern.MatchString(t) {
			return 2
		}
		if shortLetterPattern.MatchString(t) {
			return 0.01
		}
		if d.ne == nil || len(d.ne) == 0 {
			return 1
		}
		nerType, ok := d.ne[t]
		if !ok {
			return 1
		}
		m := map[string]float64{
			"toxic": 2, "func": 1, "corp": 3, "loca": 3,
			"sch": 3, "stock": 3, "firstnm": 1,
		}
		if v, ok := m[nerType]; ok {
			return v
		}
		return 1
	}

	postag := func(t string) float64 {
		if rt == nil {
			return 1
		}
		tag := rt.Tag(t)
		switch tag {
		case "r", "c", "d":
			return 0.3
		case "ns", "nt":
			return 3
		case "n":
			return 2
		}
		numTagRe := regexp.MustCompile(`^[0-9-]+$`)
		if numTagRe.MatchString(tag) {
			return 2
		}
		return 1
	}

	var freq func(t string) float64
	freq = func(t string) float64 {
		if numSpacePattern.MatchString(t) {
			return 3
		}
		var s float64
		if rt != nil {
			s = float64(rt.Freq(t))
		}
		if s == 0 && letterPattern.MatchString(t) {
			return 300
		}
		if s == 0 && len([]rune(t)) >= 4 {
			// Try fine-grained tokenization
			if rt != nil {
				parts := strings.Fields(rt.FineGrainedTokenize(t))
				var validParts []string
				for _, p := range parts {
					if len([]rune(p)) > 1 {
						validParts = append(validParts, p)
					}
				}
				if len(validParts) > 1 {
					minFreq := math.MaxFloat64
					for _, p := range validParts {
						f := freq(p)
						if f < minFreq {
							minFreq = f
						}
					}
					s = minFreq / 6.0
				}
			}
		}
		return math.Max(s, 10)
	}

	var dfFunc func(t string) float64
	dfFunc = func(t string) float64 {
		if numSpacePattern.MatchString(t) {
			return 5
		}
		if v, ok := d.df[t]; ok {
			return float64(v) + 3
		}
		if letterPattern.MatchString(t) {
			return 300
		}
		if len([]rune(t)) >= 4 && rt != nil {
			parts := strings.Fields(rt.FineGrainedTokenize(t))
			var validParts []string
			for _, p := range parts {
				if len([]rune(p)) > 1 {
					validParts = append(validParts, p)
				}
			}
			if len(validParts) > 1 {
				minDf := math.MaxFloat64
				for _, p := range validParts {
					f := dfFunc(p)
					if f < minDf {
						minDf = f
					}
				}
				return math.Max(3, minDf/6.0)
			}
		}
		return 3
	}

	idf := func(s, N float64) float64 {
		return math.Log10(10 + ((N - s + 0.5) / (s + 0.5)))
	}

	var tw []TokenWeight

	if !preprocess {
		// Direct weights calculation
		for _, t := range tks {
			idf1 := idf(freq(t), 10000000)
			idf2 := idf(dfFunc(t), 1000000000)
			w := (0.3*idf1 + 0.7*idf2) * ner(t) * postag(t)
			tw = append(tw, TokenWeight{Token: t, Weight: w})
		}
	} else {
		// Preprocess: tokenize, merge, then weight
		for _, tk := range tks {
			tt := d.TokenMerge(d.Pretoken(tk, true, true))
			for _, t := range tt {
				idf1 := idf(freq(t), 10000000)
				idf2 := idf(dfFunc(t), 1000000000)
				w := (0.3*idf1 + 0.7*idf2) * ner(t) * postag(t)
				tw = append(tw, TokenWeight{Token: t, Weight: w})
			}
		}
	}

	// Normalize weights
	sum := 0.0
	for _, tw := range tw {
		sum += tw.Weight
	}
	if sum > 0 {
		for i := range tw {
			tw[i].Weight /= sum
		}
	}

	return tw
}

// TokenWeight represents a token with its computed weight.
type TokenWeight struct {
	Token  string
	Weight float64
}

// Pretoken matches Python: term_weight.Dealer.pretoken()
func (d *TermWeightDealer) Pretoken(txt string, num bool, stpwd bool) []string {
	rt := GetRagTokenizer()
	patt := regexp.MustCompile(`[~—\t @#%!<>,\.\?":;'\{\}\[\]_=\(\)\|，。？》•●○↓《；''：""【¥ 】…￥！、·（）×` + "`" + `&\\/「」\\]`)

	var res []string
	tokenized := ""
	if rt != nil {
		tokenized = rt.Tokenize(txt)
	} else {
		tokenized = strings.ToLower(txt)
	}

	for _, t := range strings.Fields(tokenized) {
		tk := t
		if stpwd && d.stopWords[tk] {
			continue
		}
		numRe := regexp.MustCompile(`^[0-9]$`)
		if numRe.MatchString(tk) && !num {
			continue
		}
		if patt.MatchString(t) {
			tk = "#"
		}
		if tk != "#" && tk != "" {
			res = append(res, tk)
		}
	}
	return res
}

// TokenMerge matches Python: term_weight.Dealer.token_merge()
func (d *TermWeightDealer) TokenMerge(tks []string) []string {
	oneTerm := func(t string) bool {
		if len([]rune(t)) == 1 {
			return true
		}
		re := regexp.MustCompile(`^[0-9a-z]{1,2}$`)
		return re.MatchString(t)
	}

	var res []string
	i := 0
	for i < len(tks) {
		if i == 0 && oneTerm(tks[i]) && len(tks) > 1 {
			alphaRe := regexp.MustCompile(`^[0-9a-zA-Z]`)
			if len([]rune(tks[i+1])) > 1 && !alphaRe.MatchString(tks[i+1]) {
				res = append(res, strings.Join(tks[0:2], " "))
				i = 2
				continue
			}
		}

		j := i
		for j < len(tks) && tks[j] != "" && !d.stopWords[tks[j]] && oneTerm(tks[j]) {
			j++
		}
		if j-i > 1 {
			if j-i < 5 {
				res = append(res, strings.Join(tks[i:j], " "))
				i = j
			} else {
				res = append(res, strings.Join(tks[i:i+2], " "))
				i = i + 2
			}
		} else {
			if len(tks[i]) > 0 {
				res = append(res, tks[i])
			}
			i++
		}
	}
	var filtered []string
	for _, t := range res {
		if t != "" {
			filtered = append(filtered, t)
		}
	}
	return filtered
}

// Split matches Python: term_weight.Dealer.split()
// Merges adjacent English tokens.
func (d *TermWeightDealer) Split(txt string) []string {
	spaceRe := regexp.MustCompile(`[ \t]+`)
	txt = spaceRe.ReplaceAllString(txt, " ")
	parts := strings.Fields(txt)
	alphaRe := regexp.MustCompile(`.*[a-zA-Z]$`)

	var tks []string
	for _, t := range parts {
		if len(tks) > 0 && alphaRe.MatchString(tks[len(tks)-1]) &&
			alphaRe.MatchString(t) &&
			d.ne[t] != "func" && d.ne[tks[len(tks)-1]] != "func" {
			tks[len(tks)-1] = tks[len(tks)-1] + " " + t
		} else {
			tks = append(tks, t)
		}
	}
	return tks
}

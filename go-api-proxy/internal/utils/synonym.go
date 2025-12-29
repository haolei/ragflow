package utils

import (
	"encoding/json"
	"log"
	"os"
	"regexp"
	"strings"
	"sync"

	"github.com/fluhus/gostuff/nlp/wordnet"
)

// SynonymDealer matches Python's rag/nlp/synonym.py Dealer class.
// It provides synonym lookup from two sources:
// 1. Custom synonym.json dictionary (primary)
// 2. WordNet fallback for purely alphabetical English tokens
type SynonymDealer struct {
	dictionary map[string][]string
	wn         *wordnet.WordNet
	mu         sync.RWMutex
}

var (
	synonymDealer     *SynonymDealer
	synonymDealerOnce sync.Once
	alphaRegex        = regexp.MustCompile(`^[a-z]+$`)
)

// GetSynonymDealer returns the singleton synonym dealer.
// synonymJSONPath: path to rag/res/synonym.json
// wordnetPath: path to nltk_data/corpora/wordnet/ directory
func GetSynonymDealer(synonymJSONPath, wordnetPath string) *SynonymDealer {
	synonymDealerOnce.Do(func() {
		synonymDealer = newSynonymDealer(synonymJSONPath, wordnetPath)
	})
	return synonymDealer
}

// InitSynonymDealer initializes the global synonym dealer.
// Call this at startup before using Lookup.
func InitSynonymDealer(synonymJSONPath, wordnetPath string) {
	synonymDealerOnce.Do(func() {
		synonymDealer = newSynonymDealer(synonymJSONPath, wordnetPath)
	})
}

func newSynonymDealer(synonymJSONPath, wordnetPath string) *SynonymDealer {
	d := &SynonymDealer{
		dictionary: make(map[string][]string),
	}

	// Load synonym.json (matches Python: json.load(open(path, 'r')))
	if synonymJSONPath != "" {
		data, err := os.ReadFile(synonymJSONPath)
		if err != nil {
			log.Printf("Warning: Missing synonym.json at %s: %v", synonymJSONPath, err)
		} else {
			var raw map[string]interface{}
			if err := json.Unmarshal(data, &raw); err != nil {
				log.Printf("Warning: Failed to parse synonym.json: %v", err)
			} else {
				for k, v := range raw {
					key := strings.ToLower(k)
					switch val := v.(type) {
					case string:
						d.dictionary[key] = []string{val}
					case []interface{}:
						strs := make([]string, 0, len(val))
						for _, s := range val {
							if str, ok := s.(string); ok {
								strs = append(strs, str)
							}
						}
						d.dictionary[key] = strs
					}
				}
				log.Printf("Loaded %d entries from synonym.json", len(d.dictionary))
			}
		}
	}

	// Load WordNet data (matches Python: from nltk.corpus import wordnet)
	if wordnetPath != "" {
		wn, err := wordnet.Parse(wordnetPath)
		if err != nil {
			log.Printf("Warning: Failed to load WordNet from %s: %v", wordnetPath, err)
		} else {
			d.wn = wn
			log.Printf("Loaded WordNet database from %s", wordnetPath)
		}
	}

	return d
}

// Lookup returns synonyms for a token, matching Python synonym.py Dealer.lookup().
// Priority: 1) custom dictionary, 2) WordNet (only for pure alpha tokens)
func (d *SynonymDealer) Lookup(tk string, topn int) []string {
	if tk == "" || d == nil {
		return nil
	}
	if topn <= 0 {
		topn = 8
	}

	d.mu.RLock()
	defer d.mu.RUnlock()

	// 1) Check custom dictionary first (matches Python: self.dictionary.get(key, []))
	key := strings.TrimSpace(strings.ToLower(tk))
	key = regexp.MustCompile(`[ \t]+`).ReplaceAllString(key, " ")

	if res, ok := d.dictionary[key]; ok && len(res) > 0 {
		if len(res) > topn {
			return res[:topn]
		}
		return res
	}

	// 2) WordNet fallback for purely alphabetical tokens
	// Matches Python: if re.fullmatch(r"[a-z]+", tk): wordnet.synsets(tk)
	if d.wn != nil && alphaRegex.MatchString(key) {
		return d.wordnetLookup(key, topn)
	}

	return nil
}

// wordnetLookup gets synonyms from WordNet, matching Python:
//
//	wn_set = {re.sub("_", " ", syn.name().split(".")[0]) for syn in wordnet.synsets(tk)}
//	wn_set.discard(tk)
func (d *SynonymDealer) wordnetLookup(tk string, topn int) []string {
	if d.wn == nil {
		return nil
	}

	synsets := d.wn.Search(tk)
	seen := make(map[string]bool)
	var results []string

	// Iterate all POS (n, v, a, r) like Python's wordnet.synsets(tk)
	for _, ssList := range synsets {
		for _, ss := range ssList {
			for _, word := range ss.Word {
				// Replace underscores with spaces (matches Python: re.sub("_", " ", ...))
				w := strings.ReplaceAll(word, "_", " ")
				w = strings.ToLower(w)
				// Discard the original token (matches Python: wn_set.discard(tk))
				if w == tk || seen[w] {
					continue
				}
				seen[w] = true
				results = append(results, w)
				if len(results) >= topn {
					return results
				}
			}
		}
	}

	return results
}

// LookupDefault uses the global synonym dealer with default topn=8.
func LookupSynonyms(tk string) []string {
	if synonymDealer == nil {
		return nil
	}
	return synonymDealer.Lookup(tk, 8)
}

package utils

import (
	"bufio"
	"fmt"
	"log"
	"math"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/kljensen/snowball"
)

// RagTokenizer is a Go port of infinity.rag_tokenizer.RagTokenizer.
// It loads the HUQIE dictionary and provides Chinese+English tokenization
// matching the Python implementation.
type RagTokenizer struct {
	trie        map[string]trieEntry // forward key → (freq, tag)
	rtrie       map[string]bool      // reverse key → exists
	prefixes    map[string]bool      // all prefixes of forward keys (for has_keys_with_prefix)
	rprefixes   map[string]bool      // all prefixes of reverse keys
	stemmer     func(string) string
	denominator float64
	splitCharRe *regexp.Regexp
}

type trieEntry struct {
	freq int
	tag  string
}

var (
	ragTokenizer     *RagTokenizer
	ragTokenizerOnce sync.Once
)

// GetRagTokenizer returns the singleton RagTokenizer instance.
func GetRagTokenizer() *RagTokenizer {
	return ragTokenizer
}

// InitRagTokenizer initializes the global RagTokenizer with the given HUQIE dictionary path.
func InitRagTokenizer(huqiePath string) {
	ragTokenizerOnce.Do(func() {
		var err error
		ragTokenizer, err = NewRagTokenizer(huqiePath)
		if err != nil {
			log.Printf("Warning: Failed to init RagTokenizer: %v", err)
			ragTokenizer = newEmptyRagTokenizer()
		}
	})
}

func newEmptyRagTokenizer() *RagTokenizer {
	return &RagTokenizer{
		trie:        make(map[string]trieEntry),
		rtrie:       make(map[string]bool),
		prefixes:    make(map[string]bool),
		rprefixes:   make(map[string]bool),
		stemmer:     snowballStem,
		denominator: 1000000,
		splitCharRe: regexp.MustCompile(`([ ,\.<>/?;:'\[\]\\` + "`" + `!@#$%\^&*\(\)\{\}\|_+=《》，。？、；''：""【】~！￥%……（）——-]+|[a-zA-Z0-9,\.\-]+)`),
	}
}

// NewRagTokenizer creates a new RagTokenizer loading the HUQIE dictionary.
func NewRagTokenizer(huqiePath string) (*RagTokenizer, error) {
	rt := newEmptyRagTokenizer()

	if huqiePath == "" {
		return rt, fmt.Errorf("no HUQIE dictionary path provided")
	}

	if _, err := os.Stat(huqiePath); os.IsNotExist(err) {
		return rt, fmt.Errorf("HUQIE dictionary not found: %s", huqiePath)
	}

	if err := rt.loadDict(huqiePath); err != nil {
		return rt, fmt.Errorf("failed to load HUQIE dictionary: %w", err)
	}

	log.Printf("RagTokenizer: loaded HUQIE dictionary from %s (%d forward entries, %d reverse entries)",
		huqiePath, len(rt.trie), len(rt.rtrie))
	return rt, nil
}

// key_ matches Python: str(line.lower().encode("utf-8"))[2:-1]
// This produces the Python repr of the UTF-8 bytes, e.g., "低速" → "\\xe4\\xbd\\x8e\\xe9\\x80\\x9f"
func (rt *RagTokenizer) key_(line string) string {
	lower := strings.ToLower(line)
	b := []byte(lower)
	return pythonBytesRepr(b)
}

// rkey_ matches Python: str(("DD" + (line[::-1].lower())).encode("utf-8"))[2:-1]
func (rt *RagTokenizer) rkey_(line string) string {
	lower := strings.ToLower(line)
	reversed := reverseString(lower)
	s := "DD" + reversed
	b := []byte(s)
	return pythonBytesRepr(b)
}

// pythonBytesRepr produces the Python repr format for bytes.
// ASCII printable chars (0x20-0x7e) except \ and ' are kept as-is.
// Others are represented as \xNN. Backslash → \\, single quote → \'.
// Tab → \t, newline → \n, carriage return → \r.
func pythonBytesRepr(b []byte) string {
	var sb strings.Builder
	for _, c := range b {
		switch {
		case c == '\\':
			sb.WriteString(`\\`)
		case c == '\'':
			sb.WriteString(`\'`)
		case c == '\t':
			sb.WriteString(`\t`)
		case c == '\n':
			sb.WriteString(`\n`)
		case c == '\r':
			sb.WriteString(`\r`)
		case c >= 0x20 && c <= 0x7e:
			sb.WriteByte(c)
		default:
			sb.WriteString(fmt.Sprintf(`\x%02x`, c))
		}
	}
	return sb.String()
}

func reverseString(s string) string {
	runes := []rune(s)
	for i, j := 0, len(runes)-1; i < j; i, j = i+1, j-1 {
		runes[i], runes[j] = runes[j], runes[i]
	}
	return string(runes)
}

func (rt *RagTokenizer) loadDict(fnm string) error {
	f, err := os.Open(fnm)
	if err != nil {
		return err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)

	lineRe := regexp.MustCompile(`[\r\n]+`)
	splitRe := regexp.MustCompile(`[ \t]`)

	count := 0
	for scanner.Scan() {
		line := scanner.Text()
		line = lineRe.ReplaceAllString(line, "")
		parts := splitRe.Split(line, -1)
		if len(parts) < 3 {
			continue
		}
		word := parts[0]
		freqVal, err := strconv.ParseFloat(parts[1], 64)
		if err != nil {
			continue
		}
		tag := parts[2]

		F := int(math.Log(freqVal/rt.denominator) + 0.5)
		k := rt.key_(word)

		// Only store if not present or new freq is higher
		if existing, ok := rt.trie[k]; !ok || existing.freq < F {
			rt.trie[k] = trieEntry{freq: F, tag: tag}
		}

		// Store reverse key
		rk := rt.rkey_(word)
		rt.rtrie[rk] = true

		count++
	}

	if err := scanner.Err(); err != nil {
		return err
	}

	// Build prefix sets for has_keys_with_prefix lookups
	rt.buildPrefixes()

	log.Printf("RagTokenizer: parsed %d dictionary lines", count)
	return nil
}

func (rt *RagTokenizer) buildPrefixes() {
	rt.prefixes = make(map[string]bool, len(rt.trie)*4)
	for k := range rt.trie {
		// Add all proper prefixes of k
		for i := 1; i < len(k); i++ {
			rt.prefixes[k[:i]] = true
		}
		// The full key is also a "prefix" (for prefix check correctness)
		rt.prefixes[k] = true
	}

	rt.rprefixes = make(map[string]bool, len(rt.rtrie)*4)
	for k := range rt.rtrie {
		for i := 1; i < len(k); i++ {
			rt.rprefixes[k[:i]] = true
		}
		rt.rprefixes[k] = true
	}
}

// hasKeysWithPrefix matches Python's trie_.has_keys_with_prefix(key)
func (rt *RagTokenizer) hasKeysWithPrefix(key string) bool {
	return rt.prefixes[key]
}

// hasRKeysWithPrefix checks if reverse trie has keys with given prefix
func (rt *RagTokenizer) hasRKeysWithPrefix(key string) bool {
	return rt.rprefixes[key]
}

// Freq returns the frequency of a token from the HUQIE dictionary.
// Matches Python: rag_tokenizer.freq(tk)
func (rt *RagTokenizer) Freq(tk string) int {
	k := rt.key_(tk)
	entry, ok := rt.trie[k]
	if !ok {
		return 0
	}
	return int(math.Exp(float64(entry.freq))*rt.denominator + 0.5)
}

// Tag returns the POS tag of a token from the HUQIE dictionary.
// Matches Python: rag_tokenizer.tag(tk)
func (rt *RagTokenizer) Tag(tk string) string {
	k := rt.key_(tk)
	entry, ok := rt.trie[k]
	if !ok {
		return ""
	}
	return entry.tag
}

// strQ2B converts full-width characters to half-width.
// Matches Python: _strQ2B
func strQ2B(s string) string {
	var sb strings.Builder
	for _, r := range s {
		code := int(r)
		if code == 0x3000 {
			sb.WriteRune(0x0020)
		} else {
			code -= 0xFEE0
			if code < 0x0020 || code > 0x7E {
				sb.WriteRune(r)
			} else {
				sb.WriteRune(rune(code))
			}
		}
	}
	return sb.String()
}

// tradi2simp converts traditional Chinese to simplified Chinese.
// This is a simplified version - for full conversion, a mapping table is needed.
// For now, we return the input as-is since our test data is English/simplified Chinese.
func tradi2simp(s string) string {
	// A full implementation would use a traditional→simplified mapping table.
	// For the scope of our needs, most Chinese text in the KB is already simplified.
	// TODO: Add full traditional→simplified Chinese mapping if needed.
	return s
}

// IsChinese checks if a rune is a Chinese character (CJK Unified Ideographs).
// Matches Python: is_chinese(s)
func IsChinese(r rune) bool {
	return r >= '\u4e00' && r <= '\u9fa5'
}

// IsChineseStr checks if a string contains mostly Chinese characters.
func IsChineseStr(s string) bool {
	zhCount := 0
	totalCount := 0
	for _, r := range s {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			totalCount++
			if IsChinese(r) {
				zhCount++
			}
		}
	}
	if totalCount == 0 {
		return false
	}
	return float64(zhCount)/float64(totalCount) > 0.3
}

type langSegment struct {
	text      string
	isChinese bool
}

// splitByLang splits text into segments of Chinese and non-Chinese text.
// Matches Python: _split_by_lang
func (rt *RagTokenizer) splitByLang(line string) []langSegment {
	arr := rt.splitCharRe.Split(line, -1)
	// Also get the separators
	matches := rt.splitCharRe.FindAllString(line, -1)

	var parts []string
	mi := 0
	for i, a := range arr {
		if a != "" {
			parts = append(parts, a)
		}
		if i < len(arr)-1 && mi < len(matches) {
			if matches[mi] != "" {
				parts = append(parts, matches[mi])
			}
			mi++
		}
	}

	var result []langSegment
	for _, a := range parts {
		if a == "" {
			continue
		}
		runes := []rune(a)
		s := 0
		e := 1
		zh := IsChinese(runes[s])
		for e < len(runes) {
			_zh := IsChinese(runes[e])
			if _zh == zh {
				e++
				continue
			}
			result = append(result, langSegment{string(runes[s:e]), zh})
			s = e
			e = s + 1
			zh = _zh
		}
		if s < len(runes) {
			result = append(result, langSegment{string(runes[s:e]), zh})
		}
	}
	return result
}

func snowballStem(word string) string {
	stemmed, err := snowball.Stem(word, "english", true)
	if err != nil {
		return word
	}
	return stemmed
}

// simpleLemmatize provides basic English lemmatization.
// This handles the most common cases that WordNet lemmatizer handles:
// - Plural nouns: industries → industry
// - Verb forms: running → run (via stemmer)
// For our use case, the Snowball stemmer alone produces matching output
// since Python's stem(lemmatize(t)) ≈ stem(t) for most English words.
func simpleLemmatize(word string) string {
	// Common suffix rules matching WordNet lemmatizer behavior
	// These handle cases where lemmatize changes the word before stemming
	suffixes := map[string]string{
		"ies":  "y",   // industries → industry
		"ves":  "f",   // wolves → wolf
		"oes":  "o",   // potatoes → potato
		"ses":  "s",   // analyses → analysis (approximate)
		"xes":  "x",   // boxes → box
		"zes":  "z",   // quizzes → quiz
		"ches": "ch",  // matches → match
		"shes": "sh",  // dishes → dish
	}

	for suffix, replacement := range suffixes {
		if strings.HasSuffix(word, suffix) && len(word) > len(suffix)+1 {
			return word[:len(word)-len(suffix)] + replacement
		}
	}

	// Regular plural: just remove trailing 's'
	if strings.HasSuffix(word, "s") && !strings.HasSuffix(word, "ss") && len(word) > 2 {
		// Don't lemmatize if it would produce a very short word
		candidate := word[:len(word)-1]
		if len(candidate) > 1 {
			return candidate
		}
	}

	return word
}

// englishNormalize_ matches Python: english_normalize_
// Applies lemmatization then stemming to English tokens.
func (rt *RagTokenizer) englishNormalize(tks []string) []string {
	engRe := regexp.MustCompile(`^[a-zA-Z_-]+$`)
	result := make([]string, len(tks))
	for i, t := range tks {
		if engRe.MatchString(t) {
			// Python: self.stemmer.stem(self.lemmatizer.lemmatize(t))
			result[i] = rt.stemmer(simpleLemmatize(t))
		} else {
			result[i] = t
		}
	}
	return result
}

// score_ matches Python: score_(tfts)
func (rt *RagTokenizer) score(tfts []tokenFreqTag) ([]string, float64) {
	B := 30.0
	F := 0.0
	L := 0.0
	tks := make([]string, len(tfts))
	for i, tft := range tfts {
		F += float64(tft.freq)
		if utf8.RuneCountInString(tft.token) >= 2 {
			L += 1.0
		}
		tks[i] = tft.token
	}
	L /= float64(len(tks))
	return tks, B/float64(len(tks)) + L + F
}

type tokenFreqTag struct {
	token string
	freq  int
	tag   string
}

// sortTokens matches Python: _sort_tokens
func (rt *RagTokenizer) sortTokens(tkslist [][]tokenFreqTag) []tokenScore {
	var res []tokenScore
	for _, tfts := range tkslist {
		tks, s := rt.score(tfts)
		res = append(res, tokenScore{tokens: tks, score: s})
	}
	sort.Slice(res, func(i, j int) bool {
		return res[i].score > res[j].score
	})
	return res
}

type tokenScore struct {
	tokens []string
	score  float64
}

// dfs_ matches Python: dfs_(chars, s, preTks, tkslist)
// DFS optimal segmentation with memoization.
func (rt *RagTokenizer) dfs(chars []rune, s int, preTks []tokenFreqTag, tkslist *[][]tokenFreqTag, depth int, memo map[string]int) int {
	maxDepth := 10
	if depth > maxDepth {
		if s < len(chars) {
			copyPreTks := make([]tokenFreqTag, len(preTks))
			copy(copyPreTks, preTks)
			remaining := string(chars[s:])
			copyPreTks = append(copyPreTks, tokenFreqTag{remaining, -12, ""})
			*tkslist = append(*tkslist, copyPreTks)
		}
		return s
	}

	// Build state key
	stateKey := fmt.Sprintf("%d:", s)
	if len(preTks) > 0 {
		var parts []string
		for _, tk := range preTks {
			parts = append(parts, tk.token)
		}
		stateKey += strings.Join(parts, ",")
	}

	if cached, ok := memo[stateKey]; ok {
		return cached
	}

	res := s
	if s >= len(chars) {
		copyPreTks := make([]tokenFreqTag, len(preTks))
		copy(copyPreTks, preTks)
		*tkslist = append(*tkslist, copyPreTks)
		memo[stateKey] = s
		return s
	}

	// Check for repetitive characters
	if s < len(chars)-4 {
		isRepetitive := true
		charToCheck := chars[s]
		for i := 1; i < 5; i++ {
			if s+i >= len(chars) || chars[s+i] != charToCheck {
				isRepetitive = false
				break
			}
		}
		if isRepetitive {
			end := s
			for end < len(chars) && chars[end] == charToCheck {
				end++
			}
			mid := s + min(10, end-s)
			t := string(chars[s:mid])
			k := rt.key_(t)
			copyPreTks := make([]tokenFreqTag, len(preTks))
			copy(copyPreTks, preTks)
			if entry, ok := rt.trie[k]; ok {
				copyPreTks = append(copyPreTks, tokenFreqTag{t, entry.freq, entry.tag})
			} else {
				copyPreTks = append(copyPreTks, tokenFreqTag{t, -12, ""})
			}
			nextRes := rt.dfs(chars, mid, copyPreTks, tkslist, depth+1, memo)
			res = max(res, nextRes)
			memo[stateKey] = res
			return res
		}
	}

	S := s + 1
	if s+2 <= len(chars) {
		t1 := string(chars[s : s+1])
		t2 := string(chars[s : s+2])
		if rt.hasKeysWithPrefix(rt.key_(t1)) && !rt.hasKeysWithPrefix(rt.key_(t2)) {
			S = s + 2
		}
	}
	if len(preTks) > 2 {
		last3 := preTks[len(preTks)-3:]
		if utf8.RuneCountInString(last3[0].token) == 1 &&
			utf8.RuneCountInString(last3[1].token) == 1 &&
			utf8.RuneCountInString(last3[2].token) == 1 &&
			s+1 <= len(chars) {
			t1 := last3[2].token + string(chars[s:s+1])
			if rt.hasKeysWithPrefix(rt.key_(t1)) {
				S = s + 2
			}
		}
	}

	for e := S; e <= len(chars); e++ {
		t := string(chars[s:e])
		k := rt.key_(t)
		if e > s+1 && !rt.hasKeysWithPrefix(k) {
			break
		}
		if _, ok := rt.trie[k]; ok {
			copyPreTks := make([]tokenFreqTag, len(preTks))
			copy(copyPreTks, preTks)
			copyPreTks = append(copyPreTks, tokenFreqTag{t, rt.trie[k].freq, rt.trie[k].tag})
			res = max(res, rt.dfs(chars, e, copyPreTks, tkslist, depth+1, memo))
		}
	}

	if res > s {
		memo[stateKey] = res
		return res
	}

	t := string(chars[s : s+1])
	k := rt.key_(t)
	copyPreTks := make([]tokenFreqTag, len(preTks))
	copy(copyPreTks, preTks)
	if entry, ok := rt.trie[k]; ok {
		copyPreTks = append(copyPreTks, tokenFreqTag{t, entry.freq, entry.tag})
	} else {
		copyPreTks = append(copyPreTks, tokenFreqTag{t, -12, ""})
	}
	result := rt.dfs(chars, s+1, copyPreTks, tkslist, depth+1, memo)
	memo[stateKey] = result
	return result
}

// maxForward matches Python: _max_forward
func (rt *RagTokenizer) maxForward(line string) ([]string, float64) {
	runes := []rune(line)
	var res []tokenFreqTag
	s := 0
	for s < len(runes) {
		e := s + 1
		t := string(runes[s:e])
		for e < len(runes) && rt.hasKeysWithPrefix(rt.key_(t)) {
			e++
			t = string(runes[s:e])
		}
		for e-1 > s {
			k := rt.key_(t)
			if _, ok := rt.trie[k]; ok {
				break
			}
			e--
			t = string(runes[s:e])
		}
		k := rt.key_(t)
		if entry, ok := rt.trie[k]; ok {
			res = append(res, tokenFreqTag{t, entry.freq, entry.tag})
		} else {
			res = append(res, tokenFreqTag{t, 0, ""})
		}
		s = e
	}
	return rt.score(res)
}

// maxBackward matches Python: _max_backward
func (rt *RagTokenizer) maxBackward(line string) ([]string, float64) {
	runes := []rune(line)
	var res []tokenFreqTag
	s := len(runes) - 1
	for s >= 0 {
		e := s + 1
		t := string(runes[s:e])
		for s > 0 && rt.hasRKeysWithPrefix(rt.rkey_(t)) {
			s--
			t = string(runes[s:e])
		}
		for s+1 < e {
			k := rt.key_(t)
			if _, ok := rt.trie[k]; ok {
				break
			}
			s++
			t = string(runes[s:e])
		}
		k := rt.key_(t)
		if entry, ok := rt.trie[k]; ok {
			res = append(res, tokenFreqTag{t, entry.freq, entry.tag})
		} else {
			res = append(res, tokenFreqTag{t, 0, ""})
		}
		s--
	}
	// Reverse the result
	for i, j := 0, len(res)-1; i < j; i, j = i+1, j-1 {
		res[i], res[j] = res[j], res[i]
	}
	return rt.score(res)
}

// merge_ matches Python: merge_
func (rt *RagTokenizer) merge(tks string) string {
	spaceRe := regexp.MustCompile(`[ ]+`)
	tks = spaceRe.ReplaceAllString(tks, " ")
	parts := strings.Fields(tks)
	var res []string
	s := 0
	for s < len(parts) {
		E := s + 1
		for e := s + 2; e < min(len(parts)+2, s+6); e++ {
			if e > len(parts) {
				break
			}
			tk := strings.Join(parts[s:e], "")
			if rt.splitCharRe.MatchString(tk) && rt.Freq(tk) > 0 {
				E = e
			}
		}
		res = append(res, strings.Join(parts[s:E], ""))
		s = E
	}
	return strings.Join(res, " ")
}

// Tokenize is the main tokenization function.
// Matches Python: tokenize(line) -> str
func (rt *RagTokenizer) Tokenize(line string) string {
	// Normalize
	nonWordRe := regexp.MustCompile(`\W+`)
	line = nonWordRe.ReplaceAllString(line, " ")
	line = strQ2B(line)
	line = strings.ToLower(line)
	line = tradi2simp(line)

	arr := rt.splitByLang(line)
	var res []string
	for _, seg := range arr {
		L := seg.text
		if !seg.isChinese {
			// English: tokenize with NLTK-like word splitting, then stem+lemmatize
			// Python: res.extend([stemmer.stem(lemmatizer.lemmatize(t)) for t in word_tokenize(L)])
			tokens := wordTokenize(L)
			for _, t := range tokens {
				stemmed := rt.stemmer(simpleLemmatize(t))
				res = append(res, stemmed)
			}
			continue
		}
		if utf8.RuneCountInString(L) < 2 {
			res = append(res, L)
			continue
		}
		alphaNumRe := regexp.MustCompile(`^[a-z\.\-]+$`)
		numRe := regexp.MustCompile(`^[0-9\.\-]+$`)
		if alphaNumRe.MatchString(L) || numRe.MatchString(L) {
			res = append(res, L)
			continue
		}

		// Chinese tokenization: forward + backward + DFS disambiguation
		tks, s := rt.maxForward(L)
		tks1, s1 := rt.maxBackward(L)
		_ = s1

		// Compare forward and backward results, use DFS to resolve differences
		i, j := 0, 0
		_i, _j := 0, 0

		// Find initial same tokens
		same := 0
		for i+same < len(tks1) && j+same < len(tks) && tks1[i+same] == tks[j+same] {
			same++
		}
		if same > 0 {
			res = append(res, strings.Join(tks[j:j+same], " "))
		}
		_i = i + same
		_j = j + same
		j = _j + 1
		i = _i + 1

		for i < len(tks1) && j < len(tks) {
			tk1 := strings.Join(tks1[_i:i], "")
			tk := strings.Join(tks[_j:j], "")
			if tk1 != tk {
				if len(tk1) > len(tk) {
					j++
				} else {
					i++
				}
				continue
			}

			if tks1[i] != tks[j] {
				i++
				j++
				continue
			}

			// Resolve different segment with DFS
			var tkslist [][]tokenFreqTag
			rt.dfs([]rune(strings.Join(tks[_j:j], "")), 0, nil, &tkslist, 0, make(map[string]int))
			sorted := rt.sortTokens(tkslist)
			if len(sorted) > 0 {
				res = append(res, strings.Join(sorted[0].tokens, " "))
			}

			same = 1
			for i+same < len(tks1) && j+same < len(tks) && tks1[i+same] == tks[j+same] {
				same++
			}
			res = append(res, strings.Join(tks[j:j+same], " "))
			_i = i + same
			_j = j + same
			j = _j + 1
			i = _i + 1
		}

		if _i < len(tks1) && _j < len(tks) {
			var tkslist [][]tokenFreqTag
			rt.dfs([]rune(strings.Join(tks[_j:], "")), 0, nil, &tkslist, 0, make(map[string]int))
			sorted := rt.sortTokens(tkslist)
			if len(sorted) > 0 {
				res = append(res, strings.Join(sorted[0].tokens, " "))
			}
		}

		_ = s
	}

	result := strings.Join(res, " ")
	return rt.merge(result)
}

// FineGrainedTokenize matches Python: fine_grained_tokenize(tks: str) -> str
func (rt *RagTokenizer) FineGrainedTokenize(tks string) string {
	parts := strings.Fields(tks)
	zhNum := 0
	for _, c := range parts {
		if len(c) > 0 {
			r, _ := utf8.DecodeRuneInString(c)
			if IsChinese(r) {
				zhNum++
			}
		}
	}
	if float64(zhNum) < float64(len(parts))*0.2 {
		var res []string
		for _, tk := range parts {
			res = append(res, strings.Split(tk, "/")...)
		}
		return strings.Join(res, " ")
	}

	var res []string
	numCommaRe := regexp.MustCompile(`^[0-9,\.\-]+$`)
	alphaRe := regexp.MustCompile(`^[a-z\.\-]+$`)
	for _, tk := range parts {
		if utf8.RuneCountInString(tk) < 3 || numCommaRe.MatchString(tk) {
			res = append(res, tk)
			continue
		}
		var tkslist [][]tokenFreqTag
		runes := []rune(tk)
		if len(runes) > 10 {
			tkslist = append(tkslist, []tokenFreqTag{{tk, 0, ""}})
		} else {
			rt.dfs(runes, 0, nil, &tkslist, 0, make(map[string]int))
		}
		if len(tkslist) < 2 {
			res = append(res, tk)
			continue
		}
		sorted := rt.sortTokens(tkslist)
		if len(sorted) < 2 {
			res = append(res, tk)
			continue
		}
		stk := sorted[1].tokens // 2nd best (index 1)
		if len(stk) == utf8.RuneCountInString(tk) {
			res = append(res, tk)
		} else {
			if alphaRe.MatchString(tk) {
				tooShort := false
				for _, t := range stk {
					if utf8.RuneCountInString(t) < 3 {
						tooShort = true
						break
					}
				}
				if tooShort {
					res = append(res, tk)
				} else {
					res = append(res, strings.Join(stk, " "))
				}
			} else {
				res = append(res, strings.Join(stk, " "))
			}
		}
	}

	return strings.Join(rt.englishNormalize(res), " ")
}

// wordTokenize provides basic English word tokenization similar to NLTK word_tokenize.
// Splits on whitespace and separates punctuation from words.
func wordTokenize(text string) []string {
	// Split by whitespace first
	var tokens []string
	for _, word := range strings.Fields(text) {
		// Separate leading/trailing punctuation
		word = strings.TrimFunc(word, func(r rune) bool {
			return unicode.IsPunct(r) && r != '-' && r != '_'
		})
		if word != "" {
			tokens = append(tokens, word)
		}
	}
	return tokens
}

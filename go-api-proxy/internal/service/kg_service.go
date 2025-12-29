package service

import (
	"context"
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/storage"
	"log"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/cespare/xxhash/v2"
	"github.com/google/uuid"
)

// KGService implements Knowledge Graph retrieval matching Python's KGSearch class
// Reference: graphrag/search.py
type KGService struct {
	llmService *LLMService
}

func NewKGService(llmService *LLMService) *KGService {
	return &KGService{llmService: llmService}
}

// ---- LLM Cache (matches Python graphrag/utils.py get_llm_cache / set_llm_cache) ----

// llmCacheKey produces the same cache key as Python:
// xxhash64(str(llm_name) + str(txt) + str(history) + str(gen_conf))
func llmCacheKey(llmName, txt string, history []map[string]string, genConf map[string]interface{}) string {
	histJSON, _ := json.Marshal(history)
	confJSON, _ := json.Marshal(genConf)
	data := fmt.Sprintf("%s%s%s%s", llmName, txt, string(histJSON), string(confJSON))
	h := xxhash.Sum64String(data)
	return fmt.Sprintf("%x", h)
}

func getLLMCache(llmName, txt string, history []map[string]string, genConf map[string]interface{}) (string, bool) {
	if storage.Redis == nil {
		return "", false
	}
	k := llmCacheKey(llmName, txt, history, genConf)
	ctx := context.Background()
	val, err := storage.Redis.Get(ctx, k).Result()
	if err != nil {
		return "", false
	}
	return val, true
}

func setLLMCache(llmName, txt, value string, history []map[string]string, genConf map[string]interface{}) {
	if storage.Redis == nil {
		return
	}
	k := llmCacheKey(llmName, txt, history, genConf)
	ctx := context.Background()
	storage.Redis.Set(ctx, k, value, 24*time.Hour)
}

// ---- Chat helper matching Python KGSearch._chat ----

func (s *KGService) chat(tenantID string, llm *chatLLMInfo, system string, history []map[string]string, genConf map[string]interface{}) (string, error) {
	// Check cache first
	if cached, ok := getLLMCache(llm.LLMName, system, history, genConf); ok {
		return cached, nil
	}

	// Build messages: system prompt + history
	messages := []map[string]string{
		{"role": "system", "content": system},
	}
	messages = append(messages, history...)

	resp, err := s.llmService.ChatCompletionWithOptions(tenantID, llm.LLMName, messages, false, nil)
	if err != nil {
		return "", fmt.Errorf("LLM chat failed: %w", err)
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

	response := ""
	if len(result.Choices) > 0 {
		response = result.Choices[0].Message.Content
		// Remove thinking tags
		response = regexp.MustCompile(`(?s)<think>.*?</think>`).ReplaceAllString(response, "")
		response = strings.TrimSpace(response)
	}

	if strings.Contains(response, "**ERROR**") {
		return "", fmt.Errorf("LLM returned error: %s", response)
	}

	// Cache the response
	setLLMCache(llm.LLMName, system, response, history, genConf)

	return response, nil
}

type chatLLMInfo struct {
	LLMName  string
	TenantID string
}

// ---- Entity/Relation types from ES ----

// entityInfo holds parsed entity data from ES results
type entityInfo struct {
	Sim      float64
	Pagerank float64
	NHopEnts []nHopEntry
	Desc     string // raw content_with_weight JSON
}

// nHopEntry matches Python's n_hop_with_weight JSON structure
type nHopEntry struct {
	Path    []string  `json:"path"`
	Weights []float64 `json:"weights"`
}

// relationInfo holds parsed relation data from ES results
type relationInfo struct {
	Sim      float64
	Pagerank float64
	Desc     string
}

// relKey is a pair of entity names for a relation, always sorted
type relKey struct {
	From string
	To   string
}

// ---- ES Search Helpers ----

// getEntityType2Samples matches Python graphrag/utils.py get_entity_type2samples
// Searches for knowledge_graph_kwd=ty2ents docs, parses content_with_weight JSON
func (s *KGService) getEntityType2Samples(idxNames []string, kbIDs []string) map[string][]string {
	// Build filter-only ES query (no text, no vector)
	query := buildKGFilterQuery(kbIDs, map[string]interface{}{
		"knowledge_graph_kwd": "ty2ents",
	}, []string{"content_with_weight"}, 10000, nil)

	indexStr := strings.Join(idxNames, ",")
	res, err := storage.Search(indexStr, query)
	if err != nil {
		log.Printf("KG: getEntityType2Samples search error: %v", err)
		return map[string][]string{}
	}

	result := make(map[string][]string)
	hits := extractHits(res)
	for _, hit := range hits {
		cww, _ := hit.Source["content_with_weight"].(string)
		if cww == "" {
			continue
		}
		var smp map[string][]string
		if err := json.Unmarshal([]byte(cww), &smp); err != nil {
			log.Printf("KG: ty2ents parse error: %v", err)
			continue
		}
		for ty, ents := range smp {
			result[ty] = append(result[ty], ents...)
		}
	}
	return result
}

// getRelevantEntsByKeywords matches Python KGSearch.get_relevant_ents_by_keywords
// Vector search with knowledge_graph_kwd=entity filter
func (s *KGService) getRelevantEntsByKeywords(keywords []string, kbIDs []string, idxNames []string,
	embdConfig embdModelConfig, simThr float64, N int) (map[string]*entityInfo, error) {

	if len(keywords) == 0 {
		return map[string]*entityInfo{}, nil
	}

	// Get embedding for keywords
	queryText := strings.Join(keywords, ", ")
	embeddings, err := storage.CallEmbeddingAPI(embdConfig.ApiBase, embdConfig.ApiKey, embdConfig.ModelName, embdConfig.Factory, embdConfig.MaxTokens, []string{queryText})
	if err != nil {
		return nil, fmt.Errorf("embedding failed: %w", err)
	}
	if len(embeddings) == 0 || len(embeddings[0]) == 0 {
		return nil, fmt.Errorf("empty embedding returned")
	}
	queryVector := embeddings[0]

	// Build kNN vector search with entity filter
	query := buildKGVectorQuery(queryVector, kbIDs, map[string]interface{}{
		"knowledge_graph_kwd": "entity",
	}, []string{"content_with_weight", "entity_kwd", "rank_flt", "n_hop_with_weight"}, N, simThr)

	indexStr := strings.Join(idxNames, ",")
	res, err := storage.Search(indexStr, query)
	if err != nil {
		return nil, fmt.Errorf("entity search failed: %w", err)
	}

	return parseEntityResults(res, simThr), nil
}

// getRelevantEntsByTypes matches Python KGSearch.get_relevant_ents_by_types
// Filter search with entity_type_kwd, ordered by rank_flt desc
func (s *KGService) getRelevantEntsByTypes(types []string, kbIDs []string, idxNames []string, N int) map[string]*entityInfo {
	if len(types) == 0 {
		return map[string]*entityInfo{}
	}

	query := buildKGFilterQuery(kbIDs, map[string]interface{}{
		"knowledge_graph_kwd": "entity",
		"entity_type_kwd":     types,
	}, []string{"entity_kwd", "rank_flt"}, N, &orderBySpec{Field: "rank_flt", Desc: true})

	indexStr := strings.Join(idxNames, ",")
	res, err := storage.Search(indexStr, query)
	if err != nil {
		log.Printf("KG: getRelevantEntsByTypes search error: %v", err)
		return map[string]*entityInfo{}
	}

	return parseEntityResults(res, 0) // simThr=0 for type-based search
}

// getRelevantRelationsByTxt matches Python KGSearch.get_relevant_relations_by_txt
// Vector search with knowledge_graph_kwd=relation filter
func (s *KGService) getRelevantRelationsByTxt(txt string, kbIDs []string, idxNames []string,
	embdConfig embdModelConfig, simThr float64, N int) (map[relKey]*relationInfo, error) {

	if txt == "" {
		return map[relKey]*relationInfo{}, nil
	}

	embeddings, err := storage.CallEmbeddingAPI(embdConfig.ApiBase, embdConfig.ApiKey, embdConfig.ModelName, embdConfig.Factory, embdConfig.MaxTokens, []string{txt})
	if err != nil {
		return nil, fmt.Errorf("embedding failed: %w", err)
	}
	if len(embeddings) == 0 || len(embeddings[0]) == 0 {
		return nil, fmt.Errorf("empty embedding returned")
	}
	queryVector := embeddings[0]

	query := buildKGVectorQuery(queryVector, kbIDs, map[string]interface{}{
		"knowledge_graph_kwd": "relation",
	}, []string{"content_with_weight", "from_entity_kwd", "to_entity_kwd", "weight_int"}, N, simThr)

	indexStr := strings.Join(idxNames, ",")
	res, err := storage.Search(indexStr, query)
	if err != nil {
		return nil, fmt.Errorf("relation search failed: %w", err)
	}

	return parseRelationResults(res, simThr), nil
}

// getRelation matches Python graphrag/utils.py get_relation
// Searches for a specific relation between two entities
func (s *KGService) getRelation(tenantID string, kbIDs []string, fromEnt, toEnt string) map[string]interface{} {
	ents := []string{fromEnt, toEnt}
	// Deduplicate
	entSet := make(map[string]bool)
	for _, e := range ents {
		entSet[e] = true
	}
	uniqueEnts := make([]string, 0, len(entSet))
	for e := range entSet {
		uniqueEnts = append(uniqueEnts, e)
	}

	query := buildKGFilterQuery(kbIDs, map[string]interface{}{
		"knowledge_graph_kwd": "relation",
		"from_entity_kwd":     uniqueEnts,
		"to_entity_kwd":       uniqueEnts,
	}, []string{"content_with_weight"}, 1, nil)

	indexStr := storage.IndexName(tenantID)
	res, err := storage.Search(indexStr, query)
	if err != nil {
		return nil
	}

	hits := extractHits(res)
	for _, hit := range hits {
		cww, _ := hit.Source["content_with_weight"].(string)
		if cww == "" {
			continue
		}
		var parsed map[string]interface{}
		if err := json.Unmarshal([]byte(cww), &parsed); err == nil {
			return parsed
		}
	}
	return nil
}

// getActiveCommunityVersion matches Python KGSearch._get_active_community_version
func (s *KGService) getActiveCommunityVersion(kbIDs []string) (int, bool) {
	if len(kbIDs) == 0 {
		return 0, false
	}

	var result struct {
		Version int    `gorm:"column:version"`
		Status  string `gorm:"column:status"`
	}
	err := storage.DB.Table("community_report_version").
		Where("kb_id = ? AND status = ?", kbIDs[0], "active").
		Order("`version` DESC").
		First(&result).Error
	if err != nil {
		return 0, false
	}
	return result.Version, true
}

// communityRetrieval matches Python KGSearch._community_retrieval_
func (s *KGService) communityRetrieval(entities []string, kbIDs []string, idxNames []string,
	topn int, maxToken *int) string {

	filters := map[string]interface{}{
		"knowledge_graph_kwd": "community_report",
		"entities_kwd":        entities,
	}

	// Filter by active version
	if version, ok := s.getActiveCommunityVersion(kbIDs); ok {
		filters["version_int"] = version
	}

	query := buildKGFilterQuery(kbIDs, filters,
		[]string{"docnm_kwd", "content_with_weight"}, topn,
		&orderBySpec{Field: "weight_flt", Desc: true})

	indexStr := strings.Join(idxNames, ",")
	res, err := storage.Search(indexStr, query)
	if err != nil {
		log.Printf("KG: community search error: %v", err)
		return ""
	}

	hits := extractHits(res)
	var txts []string
	for ii, hit := range hits {
		cww, _ := hit.Source["content_with_weight"].(string)
		docName, _ := hit.Source["docnm_kwd"].(string)
		if cww == "" {
			continue
		}
		var obj struct {
			Report    string `json:"report"`
			Evidences string `json:"evidences"`
		}
		if err := json.Unmarshal([]byte(cww), &obj); err != nil {
			continue
		}
		entry := fmt.Sprintf("# %d. %s\n## Content\n%s\n## Evidences\n%s\n", ii+1, docName, obj.Report, obj.Evidences)
		tokCount := numTokens(entry)
		if maxToken != nil {
			*maxToken -= tokCount
		}
		txts = append(txts, entry)
	}

	if len(txts) == 0 {
		return ""
	}
	return "\n---- Community Report ----\n" + strings.Join(txts, "\n")
}

// ---- Query Rewrite (matches Python KGSearch.query_rewrite) ----

// miniragQuery2Kwd is the prompt template matching Python PROMPTS["minirag_query2kwd"]
const miniragQuery2Kwd = `---Role---

You are a helpful assistant tasked with identifying both answer-type and low-level keywords in the user's query.

---Goal---

Given the query, list both answer-type and low-level keywords.
answer_type_keywords focus on the type of the answer to the certain query, while low-level keywords focus on specific entities, details, or concrete terms.
The answer_type_keywords must be selected from Answer type pool. 
This pool is in the form of a dictionary, where the key represents the Type you should choose from and the value represents the example samples.

---Instructions---

- Output the keywords in JSON format.
- The JSON should have three keys:
  - "answer_type_keywords" for the types of the answer. In this list, the types with the highest likelihood should be placed at the forefront. No more than 3.
  - "entities_from_query" for specific entities or details. It must be extracted from the query.
######################
-Examples-
######################
Example 1:

Query: "How does international trade influence global economic stability?"
Answer type pool: {
 'PERSONAL LIFE': ['FAMILY TIME', 'HOME MAINTENANCE'],
 'STRATEGY': ['MARKETING PLAN', 'BUSINESS EXPANSION'],
 'SERVICE FACILITATION': ['ONLINE SUPPORT', 'CUSTOMER SERVICE TRAINING'],
 'PERSON': ['JANE DOE', 'JOHN SMITH'],
 'FOOD': ['PASTA', 'SUSHI'],
 'EMOTION': ['HAPPINESS', 'ANGER'],
 'PERSONAL EXPERIENCE': ['TRAVEL ABROAD', 'STUDYING ABROAD'],
 'INTERACTION': ['TEAM MEETING', 'NETWORKING EVENT'],
 'BEVERAGE': ['COFFEE', 'TEA'],
 'PLAN': ['ANNUAL BUDGET', 'PROJECT TIMELINE'],
 'GEO': ['NEW YORK CITY', 'SOUTH AFRICA'],
 'GEAR': ['CAMPING TENT', 'CYCLING HELMET'],
 'EMOJI': ['🎉', '🚀'],
 'BEHAVIOR': ['POSITIVE FEEDBACK', 'NEGATIVE CRITICISM'],
 'TONE': ['FORMAL', 'INFORMAL'],
 'LOCATION': ['DOWNTOWN', 'SUBURBS']
}
################
Output:
{
  "answer_type_keywords": ["STRATEGY","PERSONAL LIFE"],
  "entities_from_query": ["Trade agreements", "Tariffs", "Currency exchange", "Imports", "Exports"]
}
#############################
Example 2:

Query: "When was SpaceX's first rocket launch?"
Answer type pool: {
 'DATE AND TIME': ['2023-10-10 10:00', 'THIS AFTERNOON'],
 'ORGANIZATION': ['GLOBAL INITIATIVES CORPORATION', 'LOCAL COMMUNITY CENTER'],
 'PERSONAL LIFE': ['DAILY EXERCISE ROUTINE', 'FAMILY VACATION PLANNING'],
 'STRATEGY': ['NEW PRODUCT LAUNCH', 'YEAR-END SALES BOOST'],
 'SERVICE FACILITATION': ['REMOTE IT SUPPORT', 'ON-SITE TRAINING SESSIONS'],
 'PERSON': ['ALEXANDER HAMILTON', 'MARIA CURIE'],
 'FOOD': ['GRILLED SALMON', 'VEGETARIAN BURRITO'],
 'EMOTION': ['EXCITEMENT', 'DISAPPOINTMENT'],
 'PERSONAL EXPERIENCE': ['BIRTHDAY CELEBRATION', 'FIRST MARATHON'],
 'INTERACTION': ['OFFICE WATER COOLER CHAT', 'ONLINE FORUM DEBATE'],
 'BEVERAGE': ['ICED COFFEE', 'GREEN SMOOTHIE'],
 'PLAN': ['WEEKLY MEETING SCHEDULE', 'MONTHLY BUDGET OVERVIEW'],
 'GEO': ['MOUNT EVEREST BASE CAMP', 'THE GREAT BARRIER REEF'],
 'GEAR': ['PROFESSIONAL CAMERA EQUIPMENT', 'OUTDOOR HIKING GEAR'],
 'EMOJI': ['📅', '⏰'],
 'BEHAVIOR': ['PUNCTUALITY', 'HONESTY'],
 'TONE': ['CONFIDENTIAL', 'SATIRICAL'],
 'LOCATION': ['CENTRAL PARK', 'DOWNTOWN LIBRARY']
}

################
Output:
{
  "answer_type_keywords": ["DATE AND TIME", "ORGANIZATION", "PLAN"],
  "entities_from_query": ["SpaceX", "Rocket launch", "Aerospace", "Power Recovery"]

}
#############################
Example 3:

Query: "What is the role of education in reducing poverty?"
Answer type pool: {
 'PERSONAL LIFE': ['MANAGING WORK-LIFE BALANCE', 'HOME IMPROVEMENT PROJECTS'],
 'STRATEGY': ['MARKETING STRATEGIES FOR Q4', 'EXPANDING INTO NEW MARKETS'],
 'SERVICE FACILITATION': ['CUSTOMER SATISFACTION SURVEYS', 'STAFF RETENTION PROGRAMS'],
 'PERSON': ['ALBERT EINSTEIN', 'MARIA CALLAS'],
 'FOOD': ['PAN-FRIED STEAK', 'POACHED EGGS'],
 'EMOTION': ['OVERWHELM', 'CONTENTMENT'],
 'PERSONAL EXPERIENCE': ['LIVING ABROAD', 'STARTING A NEW JOB'],
 'INTERACTION': ['SOCIAL MEDIA ENGAGEMENT', 'PUBLIC SPEAKING'],
 'BEVERAGE': ['CAPPUCCINO', 'MATCHA LATTE'],
 'PLAN': ['ANNUAL FITNESS GOALS', 'QUARTERLY BUSINESS REVIEW'],
 'GEO': ['THE AMAZON RAINFOREST', 'THE GRAND CANYON'],
 'GEAR': ['SURFING ESSENTIALS', 'CYCLING ACCESSORIES'],
 'EMOJI': ['💻', '📱'],
 'BEHAVIOR': ['TEAMWORK', 'LEADERSHIP'],
 'TONE': ['FORMAL MEETING', 'CASUAL CONVERSATION'],
 'LOCATION': ['URBAN CITY CENTER', 'RURAL COUNTRYSIDE']
}

################
Output:
{
  "answer_type_keywords": ["STRATEGY", "PERSON"],
  "entities_from_query": ["School access", "Literacy rates", "Job training", "Income inequality"]
}
#############################
Example 4:

Query: "Where is the capital of the United States?"
Answer type pool: {
 'ORGANIZATION': ['GREENPEACE', 'RED CROSS'],
 'PERSONAL LIFE': ['DAILY WORKOUT', 'HOME COOKING'],
 'STRATEGY': ['FINANCIAL INVESTMENT', 'BUSINESS EXPANSION'],
 'SERVICE FACILITATION': ['ONLINE SUPPORT', 'CUSTOMER SERVICE TRAINING'],
 'PERSON': ['ALBERTA SMITH', 'BENJAMIN JONES'],
 'FOOD': ['PASTA CARBONARA', 'SUSHI PLATTER'],
 'EMOTION': ['HAPPINESS', 'SADNESS'],
 'PERSONAL EXPERIENCE': ['TRAVEL ADVENTURE', 'BOOK CLUB'],
 'INTERACTION': ['TEAM BUILDING', 'NETWORKING MEETUP'],
 'BEVERAGE': ['LATTE', 'GREEN TEA'],
 'PLAN': ['WEIGHT LOSS', 'CAREER DEVELOPMENT'],
 'GEO': ['PARIS', 'NEW YORK'],
 'GEAR': ['CAMERA', 'HEADPHONES'],
 'EMOJI': ['🏢', '🌍'],
 'BEHAVIOR': ['POSITIVE THINKING', 'STRESS MANAGEMENT'],
 'TONE': ['FRIENDLY', 'PROFESSIONAL'],
 'LOCATION': ['DOWNTOWN', 'SUBURBS']
}
################
Output:
{
  "answer_type_keywords": ["LOCATION"],
  "entities_from_query": ["capital of the United States", "Washington", "New York"]
}
#############################

-Real Data-
######################
Query: %s
Answer type pool:%s
######################
Output:

`

// queryRewrite matches Python KGSearch.query_rewrite
func (s *KGService) queryRewrite(tenantID string, llm *chatLLMInfo, question string, idxNames []string, kbIDs []string) (typeKeywords []string, entitiesFromQuery []string, err error) {
	ty2ents := s.getEntityType2Samples(idxNames, kbIDs)
	ty2entsJSON, _ := json.Marshal(ty2ents)
	hintPrompt := fmt.Sprintf(miniragQuery2Kwd, question, string(ty2entsJSON))

	history := []map[string]string{
		{"role": "user", "content": "Output:"},
	}
	genConf := map[string]interface{}{}

	result, err := s.chat(tenantID, llm, hintPrompt, history, genConf)
	if err != nil {
		return nil, nil, err
	}

	// Parse JSON response (with repair attempt)
	var keywordsData struct {
		AnswerTypeKeywords []string `json:"answer_type_keywords"`
		EntitiesFromQuery  []string `json:"entities_from_query"`
	}

	if err := json.Unmarshal([]byte(result), &keywordsData); err != nil {
		// Try to extract JSON from response
		cleaned := result
		if idx := strings.Index(cleaned, "{"); idx >= 0 {
			end := strings.LastIndex(cleaned, "}")
			if end > idx {
				cleaned = cleaned[idx : end+1]
			}
		}
		if err2 := json.Unmarshal([]byte(cleaned), &keywordsData); err2 != nil {
			return nil, nil, fmt.Errorf("JSON parsing error: %s -> %v", result, err2)
		}
	}

	// Limit entities to 5 (matches Python [:5])
	entities := keywordsData.EntitiesFromQuery
	if len(entities) > 5 {
		entities = entities[:5]
	}

	return keywordsData.AnswerTypeKeywords, entities, nil
}

// ---- embdModelConfig holds embedding model connection info ----
type embdModelConfig struct {
	ModelName string
	ApiKey    string
	ApiBase   string
	Factory   string // LLM Factory name (e.g., "Tongyi-Qianwen")
	MaxTokens int    // Maximum tokens for the model
}

// ---- Main Retrieval Method ----

// Retrieval matches Python KGSearch.retrieval
// Returns a searchResult containing KG entities, relations, and community reports
func (s *KGService) Retrieval(question string, tenantIDs []string, kbIDs []string,
	embd embdModelConfig, llm *chatLLMInfo,
	maxToken int, entTopn int, relTopn int, commTopn int,
	entSimThr float64, relSimThr float64) (searchResult, error) {

	if maxToken == 0 {
		maxToken = 8196
	}
	if entTopn == 0 {
		entTopn = 6
	}
	if relTopn == 0 {
		relTopn = 6
	}
	if commTopn == 0 {
		commTopn = 1
	}
	if entSimThr == 0 {
		entSimThr = 0.3
	}
	if relSimThr == 0 {
		relSimThr = 0.3
	}

	// Build index names from tenant IDs
	idxNames := make([]string, len(tenantIDs))
	for i, tid := range tenantIDs {
		idxNames[i] = storage.IndexName(tid)
	}

	// Step 1: Query rewrite using LLM
	var tyKwds []string
	var ents []string
	var err error

	tyKwds, ents, err = s.queryRewrite(tenantIDs[0], llm, question, idxNames, kbIDs)
	if err != nil {
		log.Printf("KG: query_rewrite failed: %v, falling back to question as entity", err)
		ents = []string{question}
	} else {
		log.Printf("KG: Q: %s, Types: %v, Entities: %v", question, tyKwds, ents)
	}

	// Step 2: Get relevant entities by keywords (vector search)
	entsFromQuery, err := s.getRelevantEntsByKeywords(ents, kbIDs, idxNames, embd, entSimThr, 56)
	if err != nil {
		log.Printf("KG: getRelevantEntsByKeywords failed: %v", err)
		entsFromQuery = map[string]*entityInfo{}
	}

	// Step 3: Get relevant entities by types (filter search)
	entsFromTypes := s.getRelevantEntsByTypes(tyKwds, kbIDs, idxNames, 10000)

	// Step 4: Get relevant relations by text (vector search)
	relsFromTxt, err := s.getRelevantRelationsByTxt(question, kbIDs, idxNames, embd, relSimThr, 56)
	if err != nil {
		log.Printf("KG: getRelevantRelationsByTxt failed: %v", err)
		relsFromTxt = map[relKey]*relationInfo{}
	}

	// Step 5: Process N-hop paths
	nhopPaths := make(map[relKey]*relationInfo)
	for _, ent := range entsFromQuery {
		nhops := ent.NHopEnts
		if nhops == nil {
			continue
		}
		for _, nbr := range nhops {
			path := nbr.Path
			wts := nbr.Weights
			for i := 0; i < len(path)-1; i++ {
				f, t := path[i], path[i+1]
				key := relKey{From: f, To: t}
				if existing, ok := nhopPaths[key]; ok {
					existing.Sim += ent.Sim / float64(2+i)
				} else {
					pagerank := 0.0
					if i < len(wts) {
						pagerank = wts[i]
					}
					nhopPaths[key] = &relationInfo{
						Sim:      ent.Sim / float64(2+i),
						Pagerank: pagerank,
					}
				}
			}
		}
	}

	log.Printf("KG: Retrieved entities: %v", entityNames(entsFromQuery))
	log.Printf("KG: Retrieved relations: %v", relationKeys(relsFromTxt))
	log.Printf("KG: Retrieved entities from types(%v): %v", tyKwds, entityNames(entsFromTypes))
	log.Printf("KG: Retrieved N-hops: %v", relationKeys2(nhopPaths))

	// Step 6: Score boosting
	// P(E|Q) => P(E) * P(Q|E) => pagerank * sim
	// Boost entities that also appear in type search
	for ent := range entsFromTypes {
		if _, ok := entsFromQuery[ent]; ok {
			entsFromQuery[ent].Sim *= 2
		}
	}

	// Boost relations based on n-hop and type matches
	for rk, rel := range relsFromTxt {
		pair := sortedRelKey(rk.From, rk.To)
		s_val := 0.0
		if nhop, ok := nhopPaths[pair]; ok {
			s_val += nhop.Sim
			delete(nhopPaths, pair)
		}
		if _, ok := entsFromTypes[rk.From]; ok {
			s_val += 1
		}
		if _, ok := entsFromTypes[rk.To]; ok {
			s_val += 1
		}
		rel.Sim *= s_val + 1
	}

	// Add remaining n-hop relations not found by query search
	for rk, nhop := range nhopPaths {
		s_val := 0.0
		if _, ok := entsFromTypes[rk.From]; ok {
			s_val += 1
		}
		if _, ok := entsFromTypes[rk.To]; ok {
			s_val += 1
		}
		relsFromTxt[rk] = &relationInfo{
			Sim:      nhop.Sim * (s_val + 1),
			Pagerank: nhop.Pagerank,
		}
	}

	// Step 7: Sort and truncate entities
	sortedEnts := sortMapByScore(entsFromQuery)
	if len(sortedEnts) > entTopn {
		sortedEnts = sortedEnts[:entTopn]
	}

	// Sort and truncate relations
	sortedRels := sortRelsByScore(relsFromTxt)
	if len(sortedRels) > relTopn {
		sortedRels = sortedRels[:relTopn]
	}

	// Step 8: Format entities as CSV (matching Python pandas DataFrame.to_csv())
	var entRows []map[string]string
	for _, entry := range sortedEnts {
		desc := ""
		if entry.Info.Desc != "" {
			var parsed map[string]interface{}
			if err := json.Unmarshal([]byte(entry.Info.Desc), &parsed); err == nil {
				if d, ok := parsed["description"].(string); ok {
					desc = d
				}
			}
		}
		row := map[string]string{
			"Entity":      entry.Name,
			"Score":       fmt.Sprintf("%.2f", entry.Info.Sim*entry.Info.Pagerank),
			"Description": desc,
		}
		entRows = append(entRows, row)
		tokCount := numTokens(fmt.Sprintf("%v", row))
		maxToken -= tokCount
		if maxToken <= 0 {
			entRows = entRows[:len(entRows)-1]
			break
		}
	}

	// Step 9: Format relations as CSV
	var relRows []map[string]string
	for _, entry := range sortedRels {
		desc := ""
		if entry.Info.Desc == "" {
			// Fetch relation description from ES (matches Python get_relation fallback)
			for _, tid := range tenantIDs {
				rela := s.getRelation(tid, kbIDs, entry.Key.From, entry.Key.To)
				if rela != nil {
					if d, ok := rela["description"].(string); ok {
						desc = d
					}
					break
				}
			}
			if desc == "" {
				continue // Skip relations with no description (matches Python "else: continue")
			}
		} else {
			desc = entry.Info.Desc
			// Try to parse JSON description
			var parsed map[string]interface{}
			if err := json.Unmarshal([]byte(desc), &parsed); err == nil {
				if d, ok := parsed["description"].(string); ok {
					desc = d
				}
			}
		}

		row := map[string]string{
			"From Entity": entry.Key.From,
			"To Entity":   entry.Key.To,
			"Score":       fmt.Sprintf("%.2f", entry.Info.Sim*entry.Info.Pagerank),
			"Description": desc,
		}
		relRows = append(relRows, row)
		tokCount := numTokens(fmt.Sprintf("%v", row))
		maxToken -= tokCount
		if maxToken <= 0 {
			relRows = relRows[:len(relRows)-1]
			break
		}
	}

	// Step 10: Format output matching Python pandas CSV format
	entsCSV := ""
	if len(entRows) > 0 {
		entsCSV = "\n---- Entities ----\n" + toCSV(entRows, []string{"Entity", "Score", "Description"})
	}

	relasCSV := ""
	if len(relRows) > 0 {
		relasCSV = "\n---- Relations ----\n" + toCSV(relRows, []string{"From Entity", "To Entity", "Score", "Description"})
	}

	// Step 11: Community retrieval
	entNames := make([]string, len(sortedEnts))
	for i, e := range sortedEnts {
		entNames[i] = e.Name
	}
	communityText := s.communityRetrieval(entNames, kbIDs, idxNames, commTopn, &maxToken)

	// Build result
	kgID := uuid.New().String()

	return searchResult{
		ContentWithWeight: entsCSV + relasCSV + communityText,
		ContentLtks:       "",
		DocID:             "",
		DocnmKwd:          "Related content in Knowledge Graph",
		KbID:              strings.Join(kbIDs, ","),
		ImportantKwd:      []string{},
		ImgID:             "",
		Similarity:        1.0,
		VectorSimilarity:  1.0,
		TermSimilarity:    0,
		ID:                kgID,
	}, nil
}

// ---- ES Query Builders ----

type orderBySpec struct {
	Field string
	Desc  bool
}

// buildKGFilterQuery builds a pure filter ES query (no text, no vector)
// Matches Python's dataStore.search with empty match_expressions
func buildKGFilterQuery(kbIDs []string, extraFilters map[string]interface{},
	sourceFields []string, limit int, orderBy *orderBySpec) map[string]interface{} {

	filters := []interface{}{
		map[string]interface{}{"terms": map[string]interface{}{"kb_id": kbIDs}},
	}

	for k, v := range extraFilters {
		switch val := v.(type) {
		case string:
			filters = append(filters, map[string]interface{}{
				"term": map[string]interface{}{k: val},
			})
		case int:
			filters = append(filters, map[string]interface{}{
				"term": map[string]interface{}{k: val},
			})
		case []string:
			filters = append(filters, map[string]interface{}{
				"terms": map[string]interface{}{k: val},
			})
		case []interface{}:
			filters = append(filters, map[string]interface{}{
				"terms": map[string]interface{}{k: val},
			})
		}
	}

	query := map[string]interface{}{
		"query": map[string]interface{}{
			"bool": map[string]interface{}{
				"filter": filters,
			},
		},
		"_source": sourceFields,
		"size":    limit,
	}

	if orderBy != nil {
		order := "asc"
		if orderBy.Desc {
			order = "desc"
		}
		query["sort"] = []map[string]interface{}{
			{orderBy.Field: map[string]interface{}{
				"order":          order,
				"unmapped_type":  "float",
			}},
		}
	}

	return query
}

// buildKGVectorQuery builds a kNN vector search query with filters
// Matches Python's ESConnection.search with MatchDenseExpr only (no MatchTextExpr)
func buildKGVectorQuery(queryVector []float64, kbIDs []string, extraFilters map[string]interface{},
	sourceFields []string, topK int, similarity float64) map[string]interface{} {

	vectorField := fmt.Sprintf("q_%d_vec", len(queryVector))

	// Build filter conditions
	filters := []interface{}{
		map[string]interface{}{"terms": map[string]interface{}{"kb_id": kbIDs}},
	}

	for k, v := range extraFilters {
		switch val := v.(type) {
		case string:
			filters = append(filters, map[string]interface{}{
				"term": map[string]interface{}{k: val},
			})
		case []string:
			filters = append(filters, map[string]interface{}{
				"terms": map[string]interface{}{k: val},
			})
		}
	}

	// Build the bool filter for kNN
	boolFilter := map[string]interface{}{
		"bool": map[string]interface{}{
			"filter": filters,
		},
	}

	candidates := topK * 2
	if candidates > 10000 {
		candidates = 10000
	}

	// kNN-only query (no text query, matches Python behavior when only MatchDenseExpr is provided)
	knn := map[string]interface{}{
		"field":          vectorField,
		"query_vector":   queryVector,
		"k":              topK,
		"num_candidates": candidates,
		"filter":         boolFilter,
	}

	if similarity > 0 {
		knn["similarity"] = similarity
	}

	query := map[string]interface{}{
		"knn":     knn,
		"_source": sourceFields,
		"size":    topK,
	}

	return query
}

// ---- Result Parsers ----

type esHit struct {
	Source map[string]interface{}
	Score  float64
	ID     string
}

func extractHits(res map[string]interface{}) []esHit {
	var hits []esHit
	hitsObj, ok := res["hits"].(map[string]interface{})
	if !ok {
		return hits
	}
	hitsList, ok := hitsObj["hits"].([]interface{})
	if !ok {
		return hits
	}
	for _, h := range hitsList {
		hMap, ok := h.(map[string]interface{})
		if !ok {
			continue
		}
		hit := esHit{}
		if src, ok := hMap["_source"].(map[string]interface{}); ok {
			hit.Source = src
		}
		if score, ok := hMap["_score"].(float64); ok {
			hit.Score = score
		}
		if id, ok := hMap["_id"].(string); ok {
			hit.ID = id
		}
		hits = append(hits, hit)
	}
	return hits
}

// parseEntityResults parses ES hits into entity info map
// Matches Python KGSearch._ent_info_from_
func parseEntityResults(res map[string]interface{}, simThr float64) map[string]*entityInfo {
	result := make(map[string]*entityInfo)
	hits := extractHits(res)

	for _, hit := range hits {
		if hit.Score < simThr {
			continue
		}

		entityKwd := ""
		if v, ok := hit.Source["entity_kwd"].(string); ok {
			entityKwd = v
		} else if v, ok := hit.Source["entity_kwd"].([]interface{}); ok && len(v) > 0 {
			if s, ok := v[0].(string); ok {
				entityKwd = s
			}
		}
		if entityKwd == "" {
			continue
		}

		pagerank := 0.0
		if v, ok := hit.Source["rank_flt"].(float64); ok {
			pagerank = v
		}

		var nhops []nHopEntry
		if v, ok := hit.Source["n_hop_with_weight"].(string); ok && v != "" {
			json.Unmarshal([]byte(v), &nhops)
		}

		desc := ""
		if v, ok := hit.Source["content_with_weight"].(string); ok {
			desc = v
		}

		result[entityKwd] = &entityInfo{
			Sim:      hit.Score,
			Pagerank: pagerank,
			NHopEnts: nhops,
			Desc:     desc,
		}
	}

	return result
}

// parseRelationResults parses ES hits into relation info map
// Matches Python KGSearch._relation_info_from_
func parseRelationResults(res map[string]interface{}, simThr float64) map[relKey]*relationInfo {
	result := make(map[relKey]*relationInfo)
	hits := extractHits(res)

	for _, hit := range hits {
		if hit.Score < simThr {
			continue
		}

		fromEnt := ""
		toEnt := ""

		if v, ok := hit.Source["from_entity_kwd"].(string); ok {
			fromEnt = v
		} else if v, ok := hit.Source["from_entity_kwd"].([]interface{}); ok && len(v) > 0 {
			if s, ok := v[0].(string); ok {
				fromEnt = s
			}
		}

		if v, ok := hit.Source["to_entity_kwd"].(string); ok {
			toEnt = v
		} else if v, ok := hit.Source["to_entity_kwd"].([]interface{}); ok && len(v) > 0 {
			if s, ok := v[0].(string); ok {
				toEnt = s
			}
		}

		// Sort the pair (matches Python: f, t = sorted([...]))
		key := sortedRelKey(fromEnt, toEnt)

		pagerank := 0.0
		if v, ok := hit.Source["weight_int"].(float64); ok {
			pagerank = v
		}

		desc := ""
		if v, ok := hit.Source["content_with_weight"].(string); ok {
			desc = v
		}

		result[key] = &relationInfo{
			Sim:      hit.Score,
			Pagerank: pagerank,
			Desc:     desc,
		}
	}

	return result
}

// ---- Utility Functions ----

func sortedRelKey(f, t string) relKey {
	if f > t {
		f, t = t, f
	}
	return relKey{From: f, To: t}
}

type scoredEntity struct {
	Name string
	Info *entityInfo
}

func sortMapByScore(m map[string]*entityInfo) []scoredEntity {
	var entries []scoredEntity
	for name, info := range m {
		entries = append(entries, scoredEntity{Name: name, Info: info})
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Info.Sim*entries[i].Info.Pagerank > entries[j].Info.Sim*entries[j].Info.Pagerank
	})
	return entries
}

type scoredRelation struct {
	Key  relKey
	Info *relationInfo
}

func sortRelsByScore(m map[relKey]*relationInfo) []scoredRelation {
	var entries []scoredRelation
	for key, info := range m {
		entries = append(entries, scoredRelation{Key: key, Info: info})
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Info.Sim*entries[i].Info.Pagerank > entries[j].Info.Sim*entries[j].Info.Pagerank
	})
	return entries
}

func entityNames(m map[string]*entityInfo) []string {
	names := make([]string, 0, len(m))
	for n := range m {
		names = append(names, n)
	}
	return names
}

func relationKeys(m map[relKey]*relationInfo) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, fmt.Sprintf("(%s, %s)", k.From, k.To))
	}
	return keys
}

func relationKeys2(m map[relKey]*relationInfo) []string {
	return relationKeys(m)
}

// toCSV formats rows as CSV matching Python pandas DataFrame.to_csv()
// Python's to_csv() adds an index column (0, 1, 2, ...) as the first column
func toCSV(rows []map[string]string, columns []string) string {
	if len(rows) == 0 {
		return ""
	}
	var sb strings.Builder
	// Header: ,Col1,Col2,...  (empty first column for index)
	sb.WriteString(",")
	sb.WriteString(strings.Join(columns, ","))
	sb.WriteString("\n")

	for i, row := range rows {
		sb.WriteString(fmt.Sprintf("%d", i))
		for _, col := range columns {
			val := row[col]
			// Escape CSV: if value contains comma, newline, or quote, wrap in quotes
			if strings.ContainsAny(val, ",\"\n") {
				val = "\"" + strings.ReplaceAll(val, "\"", "\"\"") + "\""
			}
			sb.WriteString(",")
			sb.WriteString(val)
		}
		sb.WriteString("\n")
	}

	return sb.String()
}

// numTokens estimates the token count for a string
// Simple approximation: ~4 chars per token for English
func numTokens(s string) int {
	// Use tiktoken if available, otherwise estimate
	return len(s) / 4
}

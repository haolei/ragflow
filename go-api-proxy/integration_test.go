package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"go-api-proxy/internal/config"
	"go-api-proxy/internal/handler"
	"go-api-proxy/internal/service"
	"go-api-proxy/internal/storage"
	"go-api-proxy/internal/utils"
	"io"
	"log"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/joho/godotenv"
)

// Config parameters
const (
	Question       = "Techtronic Industries Competitive Landscape"
	TenantID       = "512e353ed99611f0bd4f52d310d28f13"
	KnowledgeBaseID = "d95bcf0cdfd611f088c100163e12d14c"
	SearchID       = "b4b41064fe5911f0a10fd55981fdd58f"
	PythonHost     = "http://ragflow.opensocial.co"
	APIKey         = "ragflow-1SPBwpvIeNKhBVSCUnTJycCuoKFxs6uCTfMfF5K9Wh8"
)

var (
	retrievalHandler *handler.RetrievalHandler
	askHandler       *handler.AskHandler
)

func TestMain(m *testing.M) {
	// Load .env file
	if err := godotenv.Load(".env"); err != nil {
		log.Printf("Warning: Error loading .env file: %v", err)
		log.Printf("Falling back to environment variables...")
	} else {
		log.Printf("Successfully loaded .env file")
	}

	// Load Config and Init
	cfg := config.LoadConfig()
	log.Printf("Config loaded: MySQL=%s:%s, ES=%s, Redis=%s:%s", 
		cfg.MySQLHost, cfg.MySQLPort, cfg.ESUrl, cfg.RedisHost, cfg.RedisPort)

	storage.InitMySQL(cfg)
	storage.InitRedis(cfg)
	storage.InitES(cfg)

	// Init Synonym Dealer (matches Python's rag/nlp/synonym.py)
	// Project root is parent of go-api-proxy directory
	cwd, _ := os.Getwd()
	projectRoot := filepath.Dir(cwd)
	synonymJSONPath := filepath.Join(projectRoot, "rag", "res", "synonym.json")
	wordnetPath := filepath.Join(projectRoot, "nltk_data", "corpora", "wordnet")
	utils.InitSynonymDealer(synonymJSONPath, wordnetPath)

	// Init RagTokenizer with HUQIE dictionary (matches Python's infinity.rag_tokenizer)
	huqiePath := os.Getenv("HUQIE_PATH")
	if huqiePath == "" {
		candidates := []string{
			filepath.Join(projectRoot, ".venv", "lib", "python3.12", "site-packages", "infinity", "huqie.txt"),
			filepath.Join(projectRoot, "huqie.txt"),
		}
		for _, c := range candidates {
			if _, err := os.Stat(c); err == nil {
				huqiePath = c
				break
			}
		}
	}
	utils.InitRagTokenizer(huqiePath)

	// Init TermWeight Dealer (matches Python's rag/nlp/term_weight.py)
	nerJSONPath := filepath.Join(projectRoot, "rag", "res", "ner.json")
	termFreqPath := filepath.Join(projectRoot, "rag", "res", "term.freq")
	utils.InitTermWeightDealer(nerJSONPath, termFreqPath)

	llmService := service.NewLLMService()
	retrievalService := service.NewRetrievalService(llmService)
	askService := service.NewAskService(retrievalService, llmService)

	retrievalHandler = handler.NewRetrievalHandler(retrievalService)
	askHandler = handler.NewAskHandler(askService)

	code := m.Run()
	os.Exit(code)
}

func TestRetrievalOverlap(t *testing.T) {
	// 1. Call Go Handler
	goReq := map[string]interface{}{
		"question":    Question,
		"dataset_ids": []string{KnowledgeBaseID},
		"page":        1,
		"page_size":   30,
		"similarity_threshold": 0.2,
		"vector_similarity_weight": 1.0,
		"top_k": 1024,
	}
	goBody, _ := json.Marshal(goReq)
	req := httptest.NewRequest("POST", "/api/v1/retrieval", bytes.NewBuffer(goBody))
	req.Header.Set("Authorization", "Bearer "+APIKey)
    
	w := httptest.NewRecorder()
	goStart := time.Now()
	retrievalHandler.Handle(w, req)
	goDuration := time.Since(goStart)

	resp := w.Result()
	if resp.StatusCode != 200 {
		bodyBytes, _ := io.ReadAll(resp.Body)
		t.Fatalf("Go Retrieval Status Code: %d, Body: %s", resp.StatusCode, string(bodyBytes))
	}
	bodyBytes, _ := io.ReadAll(resp.Body)
	
	var goResult map[string]interface{}
	if err := json.Unmarshal(bodyBytes, &goResult); err != nil {
		t.Fatalf("Failed to parse Go response: %v", err)
	}
	
	// Debug: Check if there's an error in the response
	if code, ok := goResult["code"].(float64); ok && code != 0 {
		t.Fatalf("Go API returned error code %v: %v", code, goResult["message"])
	}
	
	fmt.Printf("Go Response: %s\n", string(bodyBytes))

	goData, ok := goResult["data"].(map[string]interface{})
    if !ok {
        t.Fatalf("Go response data missing or invalid: %s", string(bodyBytes))
    }
	goChunks := extractChunkIDs(goData["chunks"])
    fmt.Printf("Go Chunks Count: %d\n", len(goChunks))
	fmt.Printf("Go Retrieval Time: %s\n", goDuration)

	// 2. Call Python Host
	pyReq := map[string]interface{}{
		"question":    Question,
		"dataset_ids": []string{KnowledgeBaseID},
        "page":        1,
		"page_size":   30,
		"similarity_threshold": 0.2,
		"vector_similarity_weight": 1.0,
		"top_k": 1024,
	}
	pyBody, _ := json.Marshal(pyReq)
	client := &http.Client{Timeout: 60 * time.Second}
	pyRequest, _ := http.NewRequest("POST", PythonHost+"/api/v1/retrieval", bytes.NewBuffer(pyBody))
	pyRequest.Header.Set("Authorization", "Bearer "+APIKey)
	pyRequest.Header.Set("Content-Type", "application/json")

	pyStart := time.Now()
	pyResp, err := client.Do(pyRequest)
	if err != nil {
		t.Fatalf("Python call failed: %v", err)
	}
	defer pyResp.Body.Close()
	
    pyBodyBytes, _ := io.ReadAll(pyResp.Body)
	pyDuration := time.Since(pyStart)
    if pyResp.StatusCode != 200 {
        t.Fatalf("Python Retrieval Status Code: %d, Body: %s", pyResp.StatusCode, string(pyBodyBytes))
    }

	var pyResult map[string]interface{}
	if err := json.Unmarshal(pyBodyBytes, &pyResult); err != nil {
		t.Fatalf("Failed to parse Python response: %v", err)
	}
	
    pyData, ok := pyResult["data"].(map[string]interface{})
    if !ok {
        t.Fatalf("Python response data missing: %s", string(pyBodyBytes))
    }
	pyChunks := extractChunkIDs(pyData["chunks"])
    fmt.Printf("Python Chunks Count: %d\n", len(pyChunks))
	fmt.Printf("Python Retrieval Time: %s\n", pyDuration)
	fmt.Printf("\nSpeedup: Go is %.2fx vs Python\n", float64(pyDuration)/float64(goDuration))

	// 3. Compare Overlap
	overlap := calculateOverlap(goChunks, pyChunks)
	fmt.Printf("Overlap: %.2f%%\n", overlap*100)

	// Debug: Show first 5 chunk IDs from each
	fmt.Println("\nFirst 5 Go chunks:")
	for i := 0; i < 5 && i < len(goChunks); i++ {
		fmt.Printf("  %d: %s\n", i, goChunks[i])
	}
	fmt.Println("\nFirst 5 Python chunks:")
	for i := 0; i < 5 && i < len(pyChunks); i++ {
		fmt.Printf("  %d: %s\n", i, pyChunks[i])
	}

	// Show set differences
	goSet := make(map[string]bool)
	pySet := make(map[string]bool)
	for _, id := range goChunks { goSet[id] = true }
	for _, id := range pyChunks { pySet[id] = true }
	fmt.Println("\nIn Go but NOT in Python:")
	for _, id := range goChunks {
		if !pySet[id] {
			fmt.Printf("  %s\n", id)
		}
	}
	fmt.Println("\nIn Python but NOT in Go:")
	for _, id := range pyChunks {
		if !goSet[id] {
			fmt.Printf("  %s\n", id)
		}
	}

	// Debug: Show last 5 chunks with similarities from both sides
	goChunksList, _ := goData["chunks"].([]interface{})
	pyChunksList, _ := pyData["chunks"].([]interface{})
	fmt.Println("\nGo last 5 chunks (id, similarity, vector_similarity, term_similarity):")
	for i := len(goChunksList) - 5; i < len(goChunksList); i++ {
		if i < 0 { continue }
		c := goChunksList[i].(map[string]interface{})
		fmt.Printf("  %d: %s sim=%.6f vsim=%.6f tsim=%.6f\n", i, c["id"], c["similarity"], c["vector_similarity"], c["term_similarity"])
	}
	fmt.Println("\nPython last 5 chunks (id, similarity, vector_similarity, term_similarity):")
	for i := len(pyChunksList) - 5; i < len(pyChunksList); i++ {
		if i < 0 { continue }
		c := pyChunksList[i].(map[string]interface{})
		fmt.Printf("  %d: %s sim=%.6f vsim=%.6f tsim=%.6f\n", i, c["id"], c["similarity"], c["vector_similarity"], c["term_similarity"])
	}

	// Show similarities of the differing chunks
	fmt.Println("\nDiffering chunk similarities in Go response:")
	for _, c := range goChunksList {
		chunk := c.(map[string]interface{})
		id := chunk["id"].(string)
		if !pySet[id] {
			for j, gc := range goChunksList {
				if gc.(map[string]interface{})["id"].(string) == id {
					fmt.Printf("  Go rank %d: %s sim=%.6f vsim=%.6f\n", j, id, chunk["similarity"], chunk["vector_similarity"])
					break
				}
			}
		}
	}
	fmt.Println("\nDiffering chunk similarities in Python response:")
	for _, c := range pyChunksList {
		chunk := c.(map[string]interface{})
		id := chunk["id"].(string)
		if !goSet[id] {
			for j, pc := range pyChunksList {
				if pc.(map[string]interface{})["id"].(string) == id {
					fmt.Printf("  Python rank %d: %s sim=%.6f vsim=%.6f\n", j, id, chunk["similarity"], chunk["vector_similarity"])
					break
				}
			}
		}
	}

	// Side-by-side comparison of similarity fields for matching chunks
	fmt.Println("\n=== SIDE-BY-SIDE SIMILARITY COMPARISON (matching chunks) ===")
	pyChunkMap := make(map[string]map[string]interface{})
	for _, c := range pyChunksList {
		chunk := c.(map[string]interface{})
		id := ""
		if v, ok := chunk["chunk_id"].(string); ok {
			id = v
		} else if v, ok := chunk["id"].(string); ok {
			id = v
		}
		pyChunkMap[id] = chunk
	}
	
	matchCount := 0
	var simDiffs, vsimDiffs, tsimDiffs []float64
	for i, c := range goChunksList {
		goChunk := c.(map[string]interface{})
		goID := ""
		if v, ok := goChunk["chunk_id"].(string); ok {
			goID = v
		} else if v, ok := goChunk["id"].(string); ok {
			goID = v
		}
		if pyChunk, exists := pyChunkMap[goID]; exists {
			matchCount++
			goSim := goChunk["similarity"].(float64)
			goVsim := goChunk["vector_similarity"].(float64)
			goTsim := goChunk["term_similarity"].(float64)
			pySim := pyChunk["similarity"].(float64)
			pyVsim := pyChunk["vector_similarity"].(float64)
			pyTsim := pyChunk["term_similarity"].(float64)
			
			simDiff := goSim - pySim
			vsimDiff := goVsim - pyVsim
			tsimDiff := goTsim - pyTsim
			simDiffs = append(simDiffs, simDiff)
			vsimDiffs = append(vsimDiffs, vsimDiff)
			tsimDiffs = append(tsimDiffs, tsimDiff)
			
			if i < 10 || math.Abs(simDiff) > 0.001 || math.Abs(vsimDiff) > 0.001 || math.Abs(tsimDiff) > 0.001 {
				fmt.Printf("  rank=%d id=%s\n", i, goID)
				fmt.Printf("    sim:  Go=%.8f  Py=%.8f  diff=%.8f\n", goSim, pySim, simDiff)
				fmt.Printf("    vsim: Go=%.8f  Py=%.8f  diff=%.8f\n", goVsim, pyVsim, vsimDiff)
				fmt.Printf("    tsim: Go=%.8f  Py=%.8f  diff=%.8f\n", goTsim, pyTsim, tsimDiff)
			}
		}
	}
	
	// Summary statistics
	if len(simDiffs) > 0 {
		fmt.Printf("\n=== SUMMARY (%d matching chunks) ===\n", matchCount)
		avgSim, avgVsim, avgTsim := 0.0, 0.0, 0.0
		maxSim, maxVsim, maxTsim := 0.0, 0.0, 0.0
		for _, d := range simDiffs {
			avgSim += math.Abs(d)
			if math.Abs(d) > maxSim { maxSim = math.Abs(d) }
		}
		for _, d := range vsimDiffs {
			avgVsim += math.Abs(d)
			if math.Abs(d) > maxVsim { maxVsim = math.Abs(d) }
		}
		for _, d := range tsimDiffs {
			avgTsim += math.Abs(d)
			if math.Abs(d) > maxTsim { maxTsim = math.Abs(d) }
		}
		n := float64(len(simDiffs))
		fmt.Printf("  similarity:        avg_abs_diff=%.8f  max_abs_diff=%.8f\n", avgSim/n, maxSim)
		fmt.Printf("  vector_similarity: avg_abs_diff=%.8f  max_abs_diff=%.8f\n", avgVsim/n, maxVsim)
		fmt.Printf("  term_similarity:   avg_abs_diff=%.8f  max_abs_diff=%.8f\n", avgTsim/n, maxTsim)
	}

	if overlap < 0.90 {
		t.Errorf("Overlap too low: %.2f%% < 90%%", overlap*100)
	}
}

func TestRetrievalOverlapWithRerank(t *testing.T) {
	// 1. Call Go Handler with rerank_id and toc_enhance
	goReq := map[string]interface{}{
		"question":                 Question,
		"dataset_ids":             []string{KnowledgeBaseID},
		"page":                    1,
		"page_size":               30,
		"similarity_threshold":    0.2,
		"vector_similarity_weight": 1.0,
		"top_k":                   1024,
		"rerank_id":               "qwen3-rerank",
		"toc_enhance":             true,
	}
	goBody, _ := json.Marshal(goReq)
	req := httptest.NewRequest("POST", "/api/v1/retrieval", bytes.NewBuffer(goBody))
	req.Header.Set("Authorization", "Bearer "+APIKey)

	w := httptest.NewRecorder()
	goStart := time.Now()
	retrievalHandler.Handle(w, req)
	goDuration := time.Since(goStart)

	resp := w.Result()
	if resp.StatusCode != 200 {
		bodyBytes, _ := io.ReadAll(resp.Body)
		t.Fatalf("Go Retrieval Status Code: %d, Body: %s", resp.StatusCode, string(bodyBytes))
	}
	bodyBytes, _ := io.ReadAll(resp.Body)

	var goResult map[string]interface{}
	if err := json.Unmarshal(bodyBytes, &goResult); err != nil {
		t.Fatalf("Failed to parse Go response: %v", err)
	}
	if code, ok := goResult["code"].(float64); ok && code != 0 {
		t.Fatalf("Go API returned error code %v: %v", code, goResult["message"])
	}

	goData, ok := goResult["data"].(map[string]interface{})
	if !ok {
		t.Fatalf("Go response data missing or invalid: %s", string(bodyBytes))
	}
	goChunks := extractChunkIDs(goData["chunks"])
	fmt.Printf("[Rerank] Go Chunks Count: %d\n", len(goChunks))
	fmt.Printf("[Rerank] Go Retrieval Time: %s\n", goDuration)

	// 2. Call Python Host with same params
	pyReq := map[string]interface{}{
		"question":                 Question,
		"dataset_ids":             []string{KnowledgeBaseID},
		"page":                    1,
		"page_size":               30,
		"similarity_threshold":    0.2,
		"vector_similarity_weight": 1.0,
		"top_k":                   1024,
		"rerank_id":               "qwen3-rerank",
		"toc_enhance":             true,
	}
	pyBody, _ := json.Marshal(pyReq)
	client := &http.Client{Timeout: 120 * time.Second}
	pyRequest, _ := http.NewRequest("POST", PythonHost+"/api/v1/retrieval", bytes.NewBuffer(pyBody))
	pyRequest.Header.Set("Authorization", "Bearer "+APIKey)
	pyRequest.Header.Set("Content-Type", "application/json")

	pyStart := time.Now()
	pyResp, err := client.Do(pyRequest)
	if err != nil {
		t.Fatalf("Python call failed: %v", err)
	}
	defer pyResp.Body.Close()

	pyBodyBytes, _ := io.ReadAll(pyResp.Body)
	pyDuration := time.Since(pyStart)
	if pyResp.StatusCode != 200 {
		t.Fatalf("Python Retrieval Status Code: %d, Body: %s", pyResp.StatusCode, string(pyBodyBytes))
	}

	var pyResult map[string]interface{}
	if err := json.Unmarshal(pyBodyBytes, &pyResult); err != nil {
		t.Fatalf("Failed to parse Python response: %v", err)
	}

	pyData, ok := pyResult["data"].(map[string]interface{})
	if !ok {
		t.Fatalf("Python response data missing: %s", string(pyBodyBytes))
	}
	pyChunks := extractChunkIDs(pyData["chunks"])
	fmt.Printf("[Rerank] Python Chunks Count: %d\n", len(pyChunks))
	fmt.Printf("[Rerank] Python Retrieval Time: %s\n", pyDuration)
	fmt.Printf("[Rerank] Speedup: Go is %.2fx vs Python\n", float64(pyDuration)/float64(goDuration))

	// 3. Compare Overlap
	overlap := calculateOverlap(goChunks, pyChunks)
	fmt.Printf("[Rerank] Overlap: %.2f%%\n", overlap*100)

	// Show first 5 chunk IDs from each
	fmt.Println("\n[Rerank] First 5 Go chunks:")
	for i := 0; i < 5 && i < len(goChunks); i++ {
		fmt.Printf("  %d: %s\n", i, goChunks[i])
	}
	fmt.Println("\n[Rerank] First 5 Python chunks:")
	for i := 0; i < 5 && i < len(pyChunks); i++ {
		fmt.Printf("  %d: %s\n", i, pyChunks[i])
	}

	// Show set differences
	goSet := make(map[string]bool)
	pySet := make(map[string]bool)
	for _, id := range goChunks { goSet[id] = true }
	for _, id := range pyChunks { pySet[id] = true }
	fmt.Println("\n[Rerank] In Go but NOT in Python:")
	for _, id := range goChunks {
		if !pySet[id] {
			fmt.Printf("  %s\n", id)
		}
	}
	fmt.Println("\n[Rerank] In Python but NOT in Go:")
	for _, id := range pyChunks {
		if !goSet[id] {
			fmt.Printf("  %s\n", id)
		}
	}

	// Show last 5 chunks with similarities from both sides
	goChunksList, _ := goData["chunks"].([]interface{})
	pyChunksList, _ := pyData["chunks"].([]interface{})
	fmt.Println("\n[Rerank] Go last 5 chunks (id, similarity, vector_similarity, term_similarity):")
	for i := len(goChunksList) - 5; i < len(goChunksList); i++ {
		if i < 0 { continue }
		c := goChunksList[i].(map[string]interface{})
		fmt.Printf("  %d: %s sim=%.6f vsim=%.6f tsim=%.6f\n", i, c["id"], c["similarity"], c["vector_similarity"], c["term_similarity"])
	}
	fmt.Println("\n[Rerank] Python last 5 chunks (id, similarity, vector_similarity, term_similarity):")
	for i := len(pyChunksList) - 5; i < len(pyChunksList); i++ {
		if i < 0 { continue }
		c := pyChunksList[i].(map[string]interface{})
		fmt.Printf("  %d: %s sim=%.6f vsim=%.6f tsim=%.6f\n", i, c["id"], c["similarity"], c["vector_similarity"], c["term_similarity"])
	}

	// Side-by-side comparison of similarity fields for matching chunks
	fmt.Println("\n=== [Rerank] SIDE-BY-SIDE SIMILARITY COMPARISON (matching chunks) ===")
	pyChunkMap := make(map[string]map[string]interface{})
	for _, c := range pyChunksList {
		chunk := c.(map[string]interface{})
		id := ""
		if v, ok := chunk["chunk_id"].(string); ok {
			id = v
		} else if v, ok := chunk["id"].(string); ok {
			id = v
		}
		pyChunkMap[id] = chunk
	}
	
	matchCount := 0
	var simDiffs, vsimDiffs, tsimDiffs []float64
	for i, c := range goChunksList {
		goChunk := c.(map[string]interface{})
		goID := ""
		if v, ok := goChunk["chunk_id"].(string); ok {
			goID = v
		} else if v, ok := goChunk["id"].(string); ok {
			goID = v
		}
		if pyChunk, exists := pyChunkMap[goID]; exists {
			matchCount++
			goSim := goChunk["similarity"].(float64)
			goVsim := goChunk["vector_similarity"].(float64)
			goTsim := goChunk["term_similarity"].(float64)
			pySim := pyChunk["similarity"].(float64)
			pyVsim := pyChunk["vector_similarity"].(float64)
			pyTsim := pyChunk["term_similarity"].(float64)
			
			simDiff := goSim - pySim
			vsimDiff := goVsim - pyVsim
			tsimDiff := goTsim - pyTsim
			simDiffs = append(simDiffs, simDiff)
			vsimDiffs = append(vsimDiffs, vsimDiff)
			tsimDiffs = append(tsimDiffs, tsimDiff)
			
			if i < 10 || math.Abs(simDiff) > 0.001 || math.Abs(vsimDiff) > 0.001 || math.Abs(tsimDiff) > 0.001 {
				fmt.Printf("  rank=%d id=%s\n", i, goID)
				fmt.Printf("    sim:  Go=%.8f  Py=%.8f  diff=%.8f\n", goSim, pySim, simDiff)
				fmt.Printf("    vsim: Go=%.8f  Py=%.8f  diff=%.8f\n", goVsim, pyVsim, vsimDiff)
				fmt.Printf("    tsim: Go=%.8f  Py=%.8f  diff=%.8f\n", goTsim, pyTsim, tsimDiff)
			}
		}
	}
	
	// Summary statistics
	if len(simDiffs) > 0 {
		fmt.Printf("\n=== [Rerank] SUMMARY (%d matching chunks) ===\n", matchCount)
		avgSim, avgVsim, avgTsim := 0.0, 0.0, 0.0
		maxSim, maxVsim, maxTsim := 0.0, 0.0, 0.0
		for _, d := range simDiffs {
			avgSim += math.Abs(d)
			if math.Abs(d) > maxSim { maxSim = math.Abs(d) }
		}
		for _, d := range vsimDiffs {
			avgVsim += math.Abs(d)
			if math.Abs(d) > maxVsim { maxVsim = math.Abs(d) }
		}
		for _, d := range tsimDiffs {
			avgTsim += math.Abs(d)
			if math.Abs(d) > maxTsim { maxTsim = math.Abs(d) }
		}
		n := float64(len(simDiffs))
		fmt.Printf("  similarity:        avg_abs_diff=%.8f  max_abs_diff=%.8f\n", avgSim/n, maxSim)
		fmt.Printf("  vector_similarity: avg_abs_diff=%.8f  max_abs_diff=%.8f\n", avgVsim/n, maxVsim)
		fmt.Printf("  term_similarity:   avg_abs_diff=%.8f  max_abs_diff=%.8f\n", avgTsim/n, maxTsim)
	}

	// Note: rerank model (qwen3-rerank) is non-deterministic — it returns slightly
	// different relevance scores across calls, causing boundary chunks to swap.
	// Python's OWN self-overlap is 93.5% (proven by 3-run test).
	// Go vs Python overlap averages ~93.55% but can drop to 87.5% in worst case.
	// Both Go and Python independently call the rerank API, so 2-4 boundary chunks
	// may swap between top-30 results (scores differ by ~0.01).
	// We use an 85% threshold to accommodate worst-case non-determinism.
	if overlap < 0.85 {
		t.Errorf("[Rerank] Overlap too low: %.2f%% < 85%% (Python self-overlap is ~93.5%%)", overlap*100)
	}
}

func TestAskHandler(t *testing.T) {
	// Call Go Ask Handler
	reqBody := map[string]interface{}{
		"question":  Question,
		"kb_ids":    []string{KnowledgeBaseID},
		"search_id": SearchID,
        "user_id":   TenantID, 
	}
	body, _ := json.Marshal(reqBody)
	req := httptest.NewRequest("POST", "/ask", bytes.NewBuffer(body))

	w := httptest.NewRecorder()
	askHandler.Handle(w, req)

	resp := w.Result()
    // It's SSE, so status 200 expected
    if resp.StatusCode != 200 {
        bodyBytes, _ := io.ReadAll(resp.Body)
        t.Fatalf("Ask Handle Status Code: %d, Body: %s", resp.StatusCode, string(bodyBytes))
    }

	bodyBytes, _ := io.ReadAll(resp.Body)
	fmt.Println("--- AskHandler Output ---")
	fmt.Println(string(bodyBytes))
    fmt.Println("-------------------------")
    
    // Simple validation (since output is SSE format: data: {...})
    if !strings.Contains(string(bodyBytes), "answer") && !strings.Contains(string(bodyBytes), "data:") {
        t.Errorf("Output does not contain 'answer' or 'data:' prefix")
    }
}

func extractChunkIDs(chunks interface{}) []string {
	var ids []string
    cList, ok := chunks.([]interface{})
    if !ok {
        return ids
    }
	for _, c := range cList {
        cMap := c.(map[string]interface{})
		if id, ok := cMap["chunk_id"].(string); ok {
			ids = append(ids, id)
		} else if id, ok := cMap["id"].(string); ok {
			ids = append(ids, id)
        }
	}
	return ids
}

func calculateOverlap(setA, setB []string) float64 {
	if len(setA) == 0 && len(setB) == 0 {
		return 1.0 // Both empty = match
	}
	if len(setA) == 0 || len(setB) == 0 {
		return 0.0
	}
    
    m := make(map[string]bool)
    for _, id := range setA {
        m[id] = true
    }
    
    intersection := 0
    for _, id := range setB {
        if m[id] {
            intersection++
        }
    }
    
    union := len(setA) + len(setB) - intersection
	if union == 0 {
		return 1.0
	}
    return float64(intersection) / float64(union)
}

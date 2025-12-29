package main

import (
	"fmt"
	"go-api-proxy/internal/config"
	"go-api-proxy/internal/handler"
	"go-api-proxy/internal/service"
	"go-api-proxy/internal/storage"
	"go-api-proxy/internal/utils"
	"log"
	"net/http"
	"os"
	"path/filepath"
)

func main() {
	// 1. Load Config
	cfg := config.LoadConfig()

	// 2. Init Storage
	storage.InitMySQL(cfg)
	storage.InitRedis(cfg)
	storage.InitES(cfg)

	// 2b. Init Synonym Dealer (matches Python's rag/nlp/synonym.py)
	// Looks for synonym.json and WordNet data relative to project root
	projectRoot := os.Getenv("PROJECT_ROOT")
	if projectRoot == "" {
		// Default: assume go-api-proxy is inside the ragflow project
		exe, _ := os.Executable()
		projectRoot = filepath.Dir(filepath.Dir(filepath.Dir(exe)))
	}
	synonymJSONPath := filepath.Join(projectRoot, "rag", "res", "synonym.json")
	wordnetPath := filepath.Join(projectRoot, "nltk_data", "corpora", "wordnet")
	utils.InitSynonymDealer(synonymJSONPath, wordnetPath)

	// 2c. Init RagTokenizer with HUQIE dictionary (matches Python's infinity.rag_tokenizer)
	huqiePath := os.Getenv("HUQIE_PATH")
	if huqiePath == "" {
		// Try common locations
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

	// 2d. Init TermWeight Dealer (matches Python's rag/nlp/term_weight.py)
	nerJSONPath := filepath.Join(projectRoot, "rag", "res", "ner.json")
	termFreqPath := filepath.Join(projectRoot, "rag", "res", "term.freq")
	utils.InitTermWeightDealer(nerJSONPath, termFreqPath)

	// 3. Init Services
	llmService := service.NewLLMService()
	retrievalService := service.NewRetrievalService(llmService)
	askService := service.NewAskService(retrievalService, llmService)

	// 4. Init Handlers
	retrievalHandler := handler.NewRetrievalHandler(retrievalService)
	askHandler := handler.NewAskHandler(askService)

	// 5. Setup Router
	mux := http.NewServeMux()
	
	// Retrieval endpoint (matches Python: POST /api/v1/retrieval)
	mux.HandleFunc("/api/v1/retrieval", retrievalHandler.Handle)
	
	// Ask endpoint (matches Python: POST /ask from conversation_app.py)
	mux.HandleFunc("/api/v1/search/ask", askHandler.Handle)

    // Health check
    mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
        w.WriteHeader(http.StatusOK)
        w.Write([]byte("OK"))
    })

	// 6. Start Server
	addr := fmt.Sprintf(":%s", cfg.ServerPort)
	log.Printf("Starting server on %s", addr)
	if err := http.ListenAndServe(addr, corsMiddleware(mux)); err != nil {
		log.Fatalf("Server failed: %v", err)
	}
}

func corsMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "POST, GET, OPTIONS, PUT, DELETE")
		w.Header().Set("Access-Control-Allow-Headers", "Accept, Content-Type, Content-Length, Accept-Encoding, X-CSRF-Token, Authorization")

		if r.Method == "OPTIONS" {
			return
		}

		next.ServeHTTP(w, r)
	})
}

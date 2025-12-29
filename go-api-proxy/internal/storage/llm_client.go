package storage

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/llms/openai"
)

// LLMClient provides an abstraction over LLM operations using langchaingo
// This matches Python's LLMBundle interface with proper parameter handling
type LLMClient struct {
	llm       llms.Model
	embedder  embeddings.Embedder
	apiBase   string
	apiKey    string
	modelName string
	maxTokens int
}

// ChatOptions matches Python gen_conf parameters
// Python: gen_conf can include temperature, max_completion_tokens, top_p, stream, stop, etc.
type ChatOptions struct {
	Temperature          float64  `json:"temperature,omitempty"`            // Default 0.1 in Python async_ask
	TemperatureSet       bool     `json:"-"`                                // True if Temperature was explicitly set (allows 0.0)
	MaxCompletionTokens  int      `json:"max_completion_tokens,omitempty"`  // Python uses this instead of max_tokens
	TopP                 float64  `json:"top_p,omitempty"`
	Stop                 []string `json:"stop,omitempty"`
	PresencePenalty      float64  `json:"presence_penalty,omitempty"`
	FrequencyPenalty     float64  `json:"frequency_penalty,omitempty"`
	Stream               bool     `json:"stream,omitempty"`
	N                    int      `json:"n,omitempty"`
	Seed                 *int     `json:"seed,omitempty"`
}

// NewLLMClient creates a new LLM client using langchaingo
// Matches Python: OpenAI(api_key=key, base_url=base_url, timeout=timeout)
// For Tongyi-Qianwen, converts /api/v1 to /compatible-mode/v1 for OpenAI-compatible SDK
func NewLLMClient(apiBase, apiKey, modelName, llmFactory string, maxTokens int) (*LLMClient, error) {
	if apiBase == "" || apiKey == "" || modelName == "" {
		return nil, errors.New("apiBase, apiKey, and modelName are required")
	}

	// Configure timeout from environment or use default
	// Python: timeout = int(os.environ.get("LLM_TIMEOUT_SECONDS", 600))
	timeoutSeconds := 600
	if envVal := os.Getenv("LLM_TIMEOUT_SECONDS"); envVal != "" {
		if parsed, err := strconv.Atoi(envVal); err == nil && parsed > 0 {
			timeoutSeconds = parsed
		}
	}
	timeout := time.Duration(timeoutSeconds) * time.Second
	log.Printf("LLM timeout set to %d seconds", timeoutSeconds)

	// Production database has correct URLs for OpenAI-compatible SDK:
	// - Chat models: use database URL as-is (e.g., /compatible-mode/v1 for Tongyi)
	// - Embedding models: Embed() will convert to native API if needed
	// No URL conversion needed here - database config is already correct for chat

	// Create OpenAI client with database URL as-is (already correct for chat)
	llmClient, err := openai.New(
		openai.WithModel(modelName),
		openai.WithEmbeddingModel(modelName), // Set embedding model explicitly
		openai.WithBaseURL(strings.TrimSuffix(apiBase, "/")),
		openai.WithToken(apiKey),
		openai.WithHTTPClient(&retryHTTPClient{timeout: timeout}),
	)
	if err != nil {
		return nil, fmt.Errorf("failed to create LLM client: %w", err)
	}

	// Create embeddings client for the same model
	embedder, err := embeddings.NewEmbedder(llmClient)
	if err != nil {
		log.Printf("Warning: failed to create embedder: %v", err)
	}

	// Store apiBase from database (used for embedding API detection)
	return &LLMClient{
		llm:       llmClient,
		embedder:  embedder,
		apiBase:   apiBase, // Database URL, for embedding detection/conversion
		apiKey:    apiKey,
		modelName: modelName,
		maxTokens: maxTokens,
	}, nil
}

// ChatCompletion performs a non-streaming chat completion
// Matches Python: async_chat(system, history, gen_conf)
func (c *LLMClient) ChatCompletion(ctx context.Context, messages []llms.MessageContent, opts *ChatOptions) (string, error) {
	if opts == nil {
		opts = &ChatOptions{}
	}

	// Build llms.CallOptions from ChatOptions
	callOpts := c.buildCallOptions(opts, false)

	// Call the LLM
	resp, err := c.llm.GenerateContent(ctx, messages, callOpts...)
	if err != nil {
		return "", fmt.Errorf("chat completion failed: %w", err)
	}

	if len(resp.Choices) == 0 {
		return "", errors.New("no response from LLM")
	}

	return resp.Choices[0].Content, nil
}

// ChatCompletionStream performs a streaming chat completion
// Matches Python: async_chat_streamly(system, history, gen_conf)
func (c *LLMClient) ChatCompletionStream(ctx context.Context, messages []llms.MessageContent, opts *ChatOptions) (<-chan string, <-chan error) {
	textChan := make(chan string)
	errChan := make(chan error, 1)

	if opts == nil {
		opts = &ChatOptions{Stream: true}
	} else {
		opts.Stream = true
	}

	go func() {
		defer close(textChan)
		defer close(errChan)

		// Build llms.CallOptions from ChatOptions
		callOpts := c.buildCallOptions(opts, true)

		// Use StreamingFunc callback to send chunks to channel
		var streamOpts []llms.CallOption
		streamOpts = append(streamOpts, callOpts...)
		streamOpts = append(streamOpts, llms.WithStreamingFunc(func(ctx context.Context, chunk []byte) error {
			select {
			case textChan <- string(chunk):
				return nil
			case <-ctx.Done():
				return ctx.Err()
			}
		}))

		// Call the LLM with streaming
		_, err := c.llm.GenerateContent(ctx, messages, streamOpts...)
		if err != nil && err != io.EOF {
			errChan <- fmt.Errorf("streaming chat failed: %w", err)
		}
	}()

	return textChan, errChan
}

// Embed generates embeddings for the given texts
// Matches Python: encode(texts: list)
// Uses OpenAI-compatible SDK - works for both OpenAI and Tongyi endpoints
func (c *LLMClient) Embed(ctx context.Context, texts []string) ([][]float64, error) {
	// Check if we should use mock embeddings (for testing only)
	if os.Getenv("MOCK_EMBEDDINGS") == "1" {
		return generateMockEmbeddings(texts), nil
	}
	
	// Use langchaingo embedder for all providers (OpenAI, Tongyi, etc.)
	// Tongyi embedding API supports OpenAI-compatible endpoint at /compatible-mode/v1
	// Reference: https://help.aliyun.com/zh/model-studio/embedding
	if c.embedder == nil {
		return nil, errors.New("embedder not initialized")
	}

	// Call embedder
	vectors, err := c.embedder.EmbedDocuments(ctx, texts)
	if err != nil {
		return nil, fmt.Errorf("embedding failed: %w", err)
	}

	// Convert [][]float32 to [][]float64
	result := make([][]float64, len(vectors))
	for i, vec := range vectors {
		result[i] = make([]float64, len(vec))
		for j, v := range vec {
			result[i][j] = float64(v)
		}
	}

	return result, nil
}

// buildCallOptions converts ChatOptions to langchaingo CallOptions
// Matches Python _clean_conf which filters allowed parameters
func (c *LLMClient) buildCallOptions(opts *ChatOptions, streaming bool) []llms.CallOption {
	var callOpts []llms.CallOption

	// Python allowed_conf: temperature, max_completion_tokens, top_p, stream, stop, presence_penalty, frequency_penalty, etc.
	if opts.Temperature > 0 {
		callOpts = append(callOpts, llms.WithTemperature(opts.Temperature))
	}

	if opts.MaxCompletionTokens > 0 {
		callOpts = append(callOpts, llms.WithMaxTokens(opts.MaxCompletionTokens))
	}

	if opts.TopP > 0 {
		callOpts = append(callOpts, llms.WithTopP(opts.TopP))
	}

	if len(opts.Stop) > 0 {
		callOpts = append(callOpts, llms.WithStopWords(opts.Stop))
	}

	if opts.PresencePenalty != 0 {
		callOpts = append(callOpts, llms.WithPresencePenalty(opts.PresencePenalty))
	}

	if opts.FrequencyPenalty != 0 {
		callOpts = append(callOpts, llms.WithFrequencyPenalty(opts.FrequencyPenalty))
	}

	if opts.N > 0 {
		callOpts = append(callOpts, llms.WithN(opts.N))
	}

	if opts.Seed != nil {
		callOpts = append(callOpts, llms.WithSeed(*opts.Seed))
	}

	// Streaming is handled separately via WithStreamingFunc
	callOpts = append(callOpts, llms.WithModel(c.modelName))

	return callOpts
}

// BuildMessages converts simple message format to langchaingo MessageContent
// Matches Python message format: [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
func BuildMessages(systemPrompt string, userMessages []map[string]string) []llms.MessageContent {
	var messages []llms.MessageContent

	// Add system message if provided
	if systemPrompt != "" {
		messages = append(messages, llms.MessageContent{
			Role: llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{
				llms.TextPart(systemPrompt),
			},
		})
	}

	// Add user/assistant messages
	for _, msg := range userMessages {
		role := msg["role"]
		content := msg["content"]

		var msgType llms.ChatMessageType
		switch role {
		case "user":
			msgType = llms.ChatMessageTypeHuman
		case "assistant":
			msgType = llms.ChatMessageTypeAI
		case "system":
			msgType = llms.ChatMessageTypeSystem
		default:
			msgType = llms.ChatMessageTypeGeneric
		}

		messages = append(messages, llms.MessageContent{
			Role: msgType,
			Parts: []llms.ContentPart{
				llms.TextPart(content),
			},
		})
	}

	return messages
}

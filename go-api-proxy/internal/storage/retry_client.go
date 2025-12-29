package storage

import (
	"math/rand"
	"net/http"
	"os"
	"strconv"
	"time"
)

// retryHTTPClient implements exponential backoff retry logic
// Matches Python retry configuration:
// - max_retries = kwargs.get("max_retries", int(os.environ.get("LLM_MAX_RETRIES", 5)))
// - base_delay = kwargs.get("retry_interval", float(os.environ.get("LLM_BASE_DELAY", 2.0)))
type retryHTTPClient struct {
	client     *http.Client
	maxRetries int
	baseDelay  time.Duration
	timeout    time.Duration
}

func (c *retryHTTPClient) Do(req *http.Request) (*http.Response, error) {
	if c.client == nil {
		c.client = &http.Client{
			Timeout: c.timeout,
		}
	}

	var resp *http.Response
	var err error

	maxRetries := c.maxRetries
	if maxRetries == 0 {
		if envVal := os.Getenv("LLM_MAX_RETRIES"); envVal != "" {
			if parsed, err := strconv.Atoi(envVal); err == nil {
				maxRetries = parsed
			} else {
				maxRetries = 5
			}
		} else {
			maxRetries = 5 // Default from Python: LLM_MAX_RETRIES=5
		}
	}

	baseDelay := c.baseDelay
	if baseDelay == 0 {
		if envVal := os.Getenv("LLM_BASE_DELAY"); envVal != "" {
			if parsed, err := strconv.ParseFloat(envVal, 64); err == nil {
				baseDelay = time.Duration(parsed * float64(time.Second))
			} else {
				baseDelay = 2 * time.Second
			}
		} else {
			baseDelay = 2 * time.Second // Default from Python: LLM_BASE_DELAY=2.0
		}
	}

	for attempt := 0; attempt <= maxRetries; attempt++ {
		resp, err = c.client.Do(req)

		// Success - return immediately
		if err == nil && resp.StatusCode < 500 {
			return resp, nil
		}

		// Don't retry on last attempt
		if attempt == maxRetries {
			break
		}

		// Calculate delay with exponential backoff + jitter
		// Python: delay = base_delay * (2 ** attempt) + random jitter
		expBackoff := float64(baseDelay) * float64(int(1)<<uint(attempt)) // 2^attempt
		jitter := float64(baseDelay) * (0.5 + rand.Float64()) // 0.5-1.5x jitter
		delay := time.Duration(expBackoff + jitter)
		if delay > 30*time.Second {
			delay = 30 * time.Second // Cap at 30s
		}
		time.Sleep(delay)

		// Close response body if we're retrying
		if resp != nil {
			resp.Body.Close()
		}
	}

	return resp, err
}

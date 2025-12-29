package storage

import (
	"math"
)

// generateMockEmbeddings generates deterministic mock embeddings for testing
// Uses hash-based approach to ensure same text always produces same vector
func generateMockEmbeddings(texts []string) [][]float64 {
	vectors := make([][]float64, len(texts))
	for i, text := range texts {
		// Create a fixed-size vector (1024 dims like real embeddings)
		vec := make([]float64, 1024)
		hash := uint64(0)
		// Hash the text to get a seed
		for _, char := range text {
			hash = hash*31 + uint64(char)
		}
		// Fill vector with deterministic values based on hash
		for j := range vec {
			// Use different hash value for each dimension
			dimHash := hash*37 + uint64(j)
			// Normalize to [-1, 1]
			vec[j] = 2.0*float64((dimHash%1000)/1000.0) - 1.0
		}
		// Normalize vector to unit length
		norm := 0.0
		for _, v := range vec {
			norm += v * v
		}
		norm = math.Sqrt(norm)
		if norm > 0 {
			for j := range vec {
				vec[j] /= norm
			}
		}
		vectors[i] = vec
	}
	return vectors
}

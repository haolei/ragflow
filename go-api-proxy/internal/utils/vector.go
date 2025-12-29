package utils

import (
	"math"
)

// DotProduct calculates the dot product of two vectors
func DotProduct(a, b []float64) float64 {
	if len(a) != len(b) {
		return 0.0
	}
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// Magnitude calculates the magnitude (L2 norm) of a vector
func Magnitude(v []float64) float64 {
	sum := 0.0
	for _, val := range v {
		sum += val * val
	}
	return math.Sqrt(sum)
}

// CosineSimilarity calculates cosine similarity between two vectors
// Returns value between -1 and 1, where 1 means identical direction
func CosineSimilarity(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0.0
	}
	
	dot := DotProduct(a, b)
	magA := Magnitude(a)
	magB := Magnitude(b)
	
	if magA == 0.0 || magB == 0.0 {
		return 0.0
	}
	
	return dot / (magA * magB)
}

// CosineSimilarityBatch calculates cosine similarity between one vector and multiple vectors
// Returns slice of similarity scores
func CosineSimilarityBatch(query []float64, docs [][]float64) []float64 {
	similarities := make([]float64, len(docs))
	for i, doc := range docs {
		similarities[i] = CosineSimilarity(query, doc)
	}
	return similarities
}

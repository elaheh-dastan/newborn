// Package distance provides distance/similarity metrics between two
// equal-length vectors, shared by knn, cluster and other packages.
package distance

import (
	"math"

	"github.com/elaheh-dastan/newborn/numeric"
)

// Euclidean returns the straight-line (L2) distance between a and b.
func Euclidean[F numeric.Float](a []F, b []F) float64 {
	if len(a) != len(b) {
		panic("vectors must have the same length")
	}

	sum := float64(0)
	for i := range a {
		d := float64(a[i] - b[i])
		sum += d * d
	}

	return math.Sqrt(sum)
}

// Manhattan returns the L1 (taxicab) distance between a and b.
func Manhattan[F numeric.Float](a []F, b []F) float64 {
	if len(a) != len(b) {
		panic("vectors must have the same length")
	}

	sum := float64(0)
	for i := range a {
		sum += math.Abs(float64(a[i] - b[i]))
	}

	return sum
}

// Cosine returns the cosine distance between a and b: 1 - cosine similarity.
// It is 0 for identical directions and up to 2 for opposite directions.
func Cosine[F numeric.Float](a []F, b []F) float64 {
	if len(a) != len(b) {
		panic("vectors must have the same length")
	}

	dot := float64(0)
	normA := float64(0)
	normB := float64(0)

	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		normA += float64(a[i]) * float64(a[i])
		normB += float64(b[i]) * float64(b[i])
	}

	if normA == 0 || normB == 0 {
		return 1
	}

	return 1 - dot/(math.Sqrt(normA)*math.Sqrt(normB))
}

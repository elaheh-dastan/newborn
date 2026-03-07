// Package cluster provides unsupervised clustering algorithms.
package cluster

import (
	"math"

	"github.com/elahe-dastan/newborn/numeric"
)

// KMeans partitions data into K clusters using Lloyd's algorithm.
type KMeans[F numeric.Float] struct {
	K         int
	Centroids [][]F
}

// New returns a KMeans model configured for k clusters.
func New[F numeric.Float](k int) *KMeans[F] {
	return &KMeans[F]{K: k}
}

// Predict returns the index of the centroid closest to point.
func (m *KMeans[F]) Predict(point []F) int {
	best := 0
	bestDist := euclideanDistance(m.Centroids[0], point)

	for i := 1; i < len(m.Centroids); i++ {
		d := euclideanDistance(m.Centroids[i], point)
		if d < bestDist {
			bestDist = d
			best = i
		}
	}

	return best
}

func euclideanDistance[F numeric.Float](first []F, second []F) float64 {
	sumSquaredDistance := float64(0)
	for i := range first {
		d := float64(first[i] - second[i])
		sumSquaredDistance += d * d
	}
	return math.Sqrt(sumSquaredDistance)
}

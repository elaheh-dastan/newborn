// Package cluster provides unsupervised clustering algorithms.
package cluster

import (
	"math"
	"math/rand/v2"

	"github.com/elaheh-dastan/newborn/numeric"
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

// Fit runs Lloyd's algorithm on data for up to maxIters iterations (stopping
// early if assignments stop changing), storing the resulting centroids and
// returning the cluster index assigned to each row of data.
func (m *KMeans[F]) Fit(data [][]F, maxIters int) []int {
	if m.K <= 0 || m.K > len(data) {
		panic("k must be between 1 and the number of data points")
	}

	m.Centroids = make([][]F, m.K)
	perm := rand.Perm(len(data))
	for i := 0; i < m.K; i++ {
		m.Centroids[i] = append([]F(nil), data[perm[i]]...)
	}

	assignments := make([]int, len(data))

	for iter := 0; iter < maxIters; iter++ {
		changed := false

		for i, point := range data {
			cluster := m.Predict(point)
			if cluster != assignments[i] {
				assignments[i] = cluster
				changed = true
			}
		}

		if iter > 0 && !changed {
			break
		}

		sums := make([][]float64, m.K)
		counts := make([]int, m.K)
		numFeatures := len(data[0])
		for i := range sums {
			sums[i] = make([]float64, numFeatures)
		}

		for i, point := range data {
			c := assignments[i]
			counts[c]++
			for j, v := range point {
				sums[c][j] += float64(v)
			}
		}

		for c := range m.Centroids {
			if counts[c] == 0 {
				continue
			}
			newCentroid := make([]F, numFeatures)
			for j := range newCentroid {
				newCentroid[j] = F(sums[c][j] / float64(counts[c]))
			}
			m.Centroids[c] = newCentroid
		}
	}

	return assignments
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

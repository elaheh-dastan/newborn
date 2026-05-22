package cluster_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/cluster"
)

func TestKMeans_Fit(t *testing.T) {
	// Two well-separated groups: around (0,0) and around (10,10).
	data := [][]float64{
		{0, 0}, {0.5, -0.5}, {-0.5, 0.5}, {0.2, 0.1},
		{10, 10}, {10.5, 9.5}, {9.5, 10.5}, {10.2, 10.1},
	}

	m := cluster.New[float64](2)
	assignments := m.Fit(data, 100)

	// Points within the same synthetic group must share a cluster id...
	for i := 1; i < 4; i++ {
		assert.Equal(t, assignments[0], assignments[i])
	}
	for i := 5; i < 8; i++ {
		assert.Equal(t, assignments[4], assignments[i])
	}

	// ...and the two groups must be assigned different cluster ids.
	assert.NotEqual(t, assignments[0], assignments[4])
}

func TestKMeans_Predict(t *testing.T) {
	m := cluster.New[float64](2)
	m.Centroids = [][]float64{{0, 0}, {10, 10}}

	assert.Equal(t, 0, m.Predict([]float64{1, 1}))
	assert.Equal(t, 1, m.Predict([]float64{9, 9}))
}

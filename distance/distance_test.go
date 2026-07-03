package distance_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/distance"
)

func TestEuclidean(t *testing.T) {
	assert.Equal(t, 5.0, distance.Euclidean([]float64{0, 0}, []float64{3, 4}))
}

func TestManhattan(t *testing.T) {
	assert.Equal(t, 7.0, distance.Manhattan([]float64{0, 0}, []float64{3, 4}))
}

func TestCosine(t *testing.T) {
	assert.InDelta(t, 0, distance.Cosine([]float64{1, 0}, []float64{2, 0}), 1e-9)
	assert.InDelta(t, 1, distance.Cosine([]float64{1, 0}, []float64{0, 1}), 1e-9)
	assert.InDelta(t, 2, distance.Cosine([]float64{1, 0}, []float64{-1, 0}), 1e-9)
}

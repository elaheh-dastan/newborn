package bayes_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/bayes"
)

func TestGaussianNB(t *testing.T) {
	// Two well-separated 1D classes: "low" around 0, "high" around 10.
	features := [][]float64{
		{-1}, {0}, {1}, {-0.5}, {0.5},
		{9}, {10}, {11}, {9.5}, {10.5},
	}
	labels := []string{
		"low", "low", "low", "low", "low",
		"high", "high", "high", "high", "high",
	}

	nb := bayes.New[float64, string]()
	nb.Fit(features, labels)

	assert.Equal(t, "low", nb.Predict([]float64{0.2}))
	assert.Equal(t, "high", nb.Predict([]float64{9.8}))
}

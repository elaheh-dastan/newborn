package tree_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/tree"
)

func TestDecisionTree(t *testing.T) {
	// Trivially separable on a single threshold: x <= 5 -> "low", else "high".
	features := [][]float64{{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}}
	labels := []string{
		"low", "low", "low", "low", "low",
		"high", "high", "high", "high", "high",
	}

	dt := tree.New[float64, string](3)
	dt.Fit(features, labels)

	for i, f := range features {
		assert.Equal(t, labels[i], dt.Predict(f))
	}
}

func TestDecisionTree_TwoFeatures(t *testing.T) {
	// Needs two levels of axis-aligned splits: first on feature 0 (x<=3
	// isolates "A"), then on feature 1 (splits the rest into "B"/"C").
	features := [][]float64{
		{1, 1}, {1, 9}, {2, 5},
		{5, 1}, {6, 2},
		{5, 8}, {7, 9},
	}
	labels := []string{"A", "A", "A", "B", "B", "C", "C"}

	dt := tree.New[float64, string](3)
	dt.Fit(features, labels)

	for i, f := range features {
		assert.Equal(t, labels[i], dt.Predict(f))
	}
}

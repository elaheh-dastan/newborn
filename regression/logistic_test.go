package regression

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestLogistic_PredictProba(t *testing.T) {
	l := &Logistic[float64]{
		Bias:    0,
		Weights: []float64{0},
	}

	// z = 0 => sigmoid(0) = 0.5
	assert.InDelta(t, 0.5, l.PredictProba([]float64{1}), 1e-9)
}

func TestLogistic_Train(t *testing.T) {
	// Trivially separable: single feature, label 1 if x > 0, else 0.
	features := [][]float64{{-3}, {-2}, {-1}, {1}, {2}, {3}}
	labels := []float64{0, 0, 0, 1, 1, 1}

	l := NewLogistic[float64]()
	l.Train(features, labels, 0.1, 5000)

	for i, f := range features {
		assert.Equal(t, int(labels[i]), l.Predict(f))
	}
}

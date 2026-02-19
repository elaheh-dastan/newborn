package regression

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestLinear_Predict(t *testing.T) {
	l := &Linear[float64]{
		Bias:    1,
		Weights: []float64{2, 3},
	}

	assert.Equal(t, 1.0+2*4+3*5, l.Predict([]float64{4, 5}))
}

func TestLinear_Train(t *testing.T) {
	// y = 2x + 1
	features := [][]float64{{1}, {2}, {3}, {4}, {5}}
	values := []float64{3, 5, 7, 9, 11}

	l := NewLinear[float64]()
	l.Train(features, values, 0.01, 10000)

	assert.InDelta(t, 2, l.Weights[0], 0.05)
	assert.InDelta(t, 1, l.Bias, 0.1)
}

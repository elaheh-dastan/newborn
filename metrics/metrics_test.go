package metrics_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/metrics"
)

func TestAccuracy(t *testing.T) {
	predicted := []int{1, 0, 1, 1, 0}
	actual := []int{1, 0, 0, 1, 1}

	assert.Equal(t, 0.6, metrics.Accuracy(predicted, actual))
}

func TestAccuracy_Empty(t *testing.T) {
	assert.Equal(t, 0.0, metrics.Accuracy([]int{}, []int{}))
}

func TestMSE(t *testing.T) {
	predicted := []float64{3, 5, 2.5, 7}
	actual := []float64{2.5, 5, 4, 8}

	// ((0.5)^2 + 0^2 + (-1.5)^2 + (-1)^2) / 4 = 3.5 / 4
	assert.InDelta(t, 0.875, metrics.MSE(predicted, actual), 1e-9)
}

func TestConfusionMatrix(t *testing.T) {
	predicted := []int{1, 0, 1, 1, 0}
	actual := []int{1, 0, 0, 1, 1}

	m := metrics.ConfusionMatrix(predicted, actual)

	assert.Equal(t, 2, m[1][1])
	assert.Equal(t, 1, m[1][0])
	assert.Equal(t, 1, m[0][0])
	assert.Equal(t, 1, m[0][1])
}

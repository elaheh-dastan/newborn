package stats_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/stats"
)

func TestSum(t *testing.T) {
	assert.Equal(t, 15.0, stats.Sum([]float64{1, 2, 3, 4, 5}))
}

func TestMean(t *testing.T) {
	assert.Equal(t, 3.0, stats.Mean([]float64{1, 2, 3, 4, 5}))
}

func TestMinMax(t *testing.T) {
	data := []float64{4, 1, 7, 2, 9, 3}

	assert.Equal(t, 1.0, stats.Min(data))
	assert.Equal(t, 9.0, stats.Max(data))
}

func TestVarianceStdDev(t *testing.T) {
	data := []float64{2, 4, 4, 4, 5, 5, 7, 9}

	assert.InDelta(t, 4, stats.Variance(data), 1e-9)
	assert.InDelta(t, 2, stats.StdDev(data), 1e-9)
}

func TestMedian(t *testing.T) {
	assert.Equal(t, 3.0, stats.Median([]float64{5, 1, 3, 2, 4}))
	assert.Equal(t, 2.5, stats.Median([]float64{4, 1, 3, 2}))
}

func TestCovarianceCorrelation(t *testing.T) {
	x := []float64{1, 2, 3, 4, 5}
	y := []float64{2, 4, 6, 8, 10}

	assert.InDelta(t, 4, stats.Covariance(x, y), 1e-9)
	assert.InDelta(t, 1, stats.Correlation(x, y), 1e-9)
}

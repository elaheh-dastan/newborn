// Package stats provides basic descriptive statistics.
package stats

import (
	"math"
	"slices"

	"github.com/elaheh-dastan/newborn/numeric"
)

// Sum returns the sum of data.
func Sum[F numeric.Float](data []F) F {
	var sum F
	for _, v := range data {
		sum += v
	}
	return sum
}

// Mean returns the arithmetic mean of data.
func Mean[F numeric.Float](data []F) float64 {
	if len(data) == 0 {
		return 0
	}
	return float64(Sum(data)) / float64(len(data))
}

// Min returns the smallest value in data. Panics if data is empty.
func Min[F numeric.Float](data []F) F {
	m := data[0]
	for _, v := range data[1:] {
		if v < m {
			m = v
		}
	}
	return m
}

// Max returns the largest value in data. Panics if data is empty.
func Max[F numeric.Float](data []F) F {
	m := data[0]
	for _, v := range data[1:] {
		if v > m {
			m = v
		}
	}
	return m
}

// Variance returns the population variance of data.
func Variance[F numeric.Float](data []F) float64 {
	if len(data) == 0 {
		return 0
	}

	mean := Mean(data)
	sum := 0.0
	for _, v := range data {
		d := float64(v) - mean
		sum += d * d
	}

	return sum / float64(len(data))
}

// StdDev returns the population standard deviation of data.
func StdDev[F numeric.Float](data []F) float64 {
	return math.Sqrt(Variance(data))
}

// Median returns the median of data. Panics if data is empty.
func Median[F numeric.Float](data []F) float64 {
	sorted := append([]F(nil), data...)
	slices.Sort(sorted)

	n := len(sorted)
	if n%2 == 1 {
		return float64(sorted[n/2])
	}

	return (float64(sorted[n/2-1]) + float64(sorted[n/2])) / 2
}

// Covariance returns the population covariance between x and y.
func Covariance[F numeric.Float](x []F, y []F) float64 {
	if len(x) != len(y) {
		panic("x and y must have the same length")
	}

	meanX := Mean(x)
	meanY := Mean(y)

	sum := 0.0
	for i := range x {
		sum += (float64(x[i]) - meanX) * (float64(y[i]) - meanY)
	}

	return sum / float64(len(x))
}

// Correlation returns the Pearson correlation coefficient between x and y.
func Correlation[F numeric.Float](x []F, y []F) float64 {
	return Covariance(x, y) / (StdDev(x) * StdDev(y))
}

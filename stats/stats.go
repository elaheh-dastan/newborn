// Package stats provides basic descriptive statistics.
package stats

import "github.com/elaheh-dastan/newborn/numeric"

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

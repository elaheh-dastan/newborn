// Package linalg provides basic vector and matrix operations used by the
// other packages in this library, and useful on their own.
package linalg

import (
	"math"

	"github.com/elaheh-dastan/newborn/numeric"
)

// Dot returns the dot product of a and b.
func Dot[F numeric.Float](a []F, b []F) F {
	if len(a) != len(b) {
		panic("vectors must have the same length")
	}

	var sum F
	for i := range a {
		sum += a[i] * b[i]
	}

	return sum
}

// Norm returns the Euclidean (L2) norm of a.
func Norm[F numeric.Float](a []F) float64 {
	return math.Sqrt(float64(Dot(a, a)))
}

// Add returns a+b, element-wise.
func Add[F numeric.Float](a []F, b []F) []F {
	if len(a) != len(b) {
		panic("vectors must have the same length")
	}

	result := make([]F, len(a))
	for i := range a {
		result[i] = a[i] + b[i]
	}

	return result
}

// Sub returns a-b, element-wise.
func Sub[F numeric.Float](a []F, b []F) []F {
	if len(a) != len(b) {
		panic("vectors must have the same length")
	}

	result := make([]F, len(a))
	for i := range a {
		result[i] = a[i] - b[i]
	}

	return result
}

// Scale returns a scaled by s.
func Scale[F numeric.Float](a []F, s F) []F {
	result := make([]F, len(a))
	for i, v := range a {
		result[i] = v * s
	}

	return result
}

// Transpose returns the transpose of matrix a.
func Transpose[F numeric.Float](a [][]F) [][]F {
	if len(a) == 0 {
		return nil
	}

	rows := len(a)
	cols := len(a[0])

	result := make([][]F, cols)
	for j := range result {
		result[j] = make([]F, rows)
		for i := range result[j] {
			result[j][i] = a[i][j]
		}
	}

	return result
}

// MatMul returns the matrix product a*b.
func MatMul[F numeric.Float](a [][]F, b [][]F) [][]F {
	if len(a) == 0 || len(b) == 0 || len(a[0]) != len(b) {
		panic("incompatible matrix dimensions")
	}

	rows := len(a)
	inner := len(b)
	cols := len(b[0])

	result := make([][]F, rows)
	for i := range result {
		result[i] = make([]F, cols)
		for j := range result[i] {
			var sum F
			for k := 0; k < inner; k++ {
				sum += a[i][k] * b[k][j]
			}
			result[i][j] = sum
		}
	}

	return result
}

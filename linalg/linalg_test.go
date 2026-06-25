package linalg_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/linalg"
)

func TestDot(t *testing.T) {
	assert.Equal(t, 32.0, linalg.Dot([]float64{1, 2, 3}, []float64{4, 5, 6}))
}

func TestNorm(t *testing.T) {
	assert.Equal(t, 5.0, linalg.Norm([]float64{3, 4}))
}

func TestAddSub(t *testing.T) {
	a := []float64{1, 2, 3}
	b := []float64{4, 5, 6}

	assert.Equal(t, []float64{5, 7, 9}, linalg.Add(a, b))
	assert.Equal(t, []float64{-3, -3, -3}, linalg.Sub(a, b))
}

func TestScale(t *testing.T) {
	assert.Equal(t, []float64{2, 4, 6}, linalg.Scale([]float64{1, 2, 3}, 2))
}

func TestTranspose(t *testing.T) {
	a := [][]float64{{1, 2, 3}, {4, 5, 6}}

	assert.Equal(t, [][]float64{{1, 4}, {2, 5}, {3, 6}}, linalg.Transpose(a))
}

func TestMatMul(t *testing.T) {
	a := [][]float64{{1, 2}, {3, 4}}
	b := [][]float64{{5, 6}, {7, 8}}

	assert.Equal(t, [][]float64{{19, 22}, {43, 50}}, linalg.MatMul(a, b))
}

package knn

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestEuclideanDistance(t *testing.T) {
	first := []float64{3, -5, 2}
	second := []float64{7, 4, 9}

	d := euclideanDistance(first, second)

	assert.Equal(t, 12.083045973594572, d)
}

func TestInsertionSort(t *testing.T) {
	distances := []float64{4.6, 3.6, 1.9, 8.4}
	labels := []int{3, 2, 1, 4}

	insertionSort(distances, labels)

	assert.Equal(t, []int{1, 2, 3, 4}, labels)
}

func TestMode(t *testing.T) {
	labels := []int{1, 2, 1, 3, 1, 2}

	assert.Equal(t, 1, mode(labels))
}

func TestKNN(t *testing.T) {
	currentData := [][]float64{
		{1, 0, 1},
		{0, 1, 1},
		{1, 1, 1},
		{3, 5, 3},
		{8, 5, 1},
	}

	labels := []int{1, 4, 1, 7, 4}

	newData := []float64{0, 0, 0}

	res := KNN(currentData, labels, newData, 3)

	assert.Equal(t, 1, res)
}

// TestKNN_Generics exercises KNN with a float32 feature type and string
// labels to make sure the generic parameters aren't just float64/int in
// disguise.
func TestKNN_Generics(t *testing.T) {
	currentData := [][]float32{
		{1, 0, 1},
		{0, 1, 1},
		{1, 1, 1},
		{3, 5, 3},
		{8, 5, 1},
	}

	labels := []string{"a", "b", "a", "c", "b"}

	newData := []float32{0, 0, 0}

	res := KNN(currentData, labels, newData, 3)

	assert.Equal(t, "a", res)
}

func TestKNN_PanicsOnMismatchedLengths(t *testing.T) {
	assert.Panics(t, func() {
		KNN([][]float64{{1, 2}}, []int{1, 2}, []float64{1, 2}, 1)
	})
}

func BenchmarkKNN(b *testing.B) {
	currentData := make([][]float64, 1000)
	labels := make([]int, len(currentData))
	for i := range currentData {
		currentData[i] = []float64{float64(i), float64(i * 2), float64(i % 7)}
		labels[i] = i % 5
	}

	newData := []float64{500, 1000, 3}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		KNN(currentData, labels, newData, 5)
	}
}

func TestKNN_PanicsOnInvalidK(t *testing.T) {
	currentData := [][]float64{{1}, {2}, {3}}
	labels := []int{1, 2, 3}

	assert.Panics(t, func() {
		KNN(currentData, labels, []float64{1}, 0)
	})

	assert.Panics(t, func() {
		KNN(currentData, labels, []float64{1}, 4)
	})
}

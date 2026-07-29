package preprocessing_test

import (
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/elaheh-dastan/newborn/preprocessing"
)

func TestTrainTestSplit(t *testing.T) {
	features := [][]float64{{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {10}}
	labels := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

	trainX, trainY, testX, testY := preprocessing.TrainTestSplit(features, labels, 0.3, 42)

	assert.Len(t, testX, 3)
	assert.Len(t, testY, 3)
	assert.Len(t, trainX, 7)
	assert.Len(t, trainY, 7)

	// every label should be present exactly once across train+test
	seen := make(map[int]bool)
	for _, l := range append(append([]int{}, trainY...), testY...) {
		assert.False(t, seen[l], "label %d seen twice", l)
		seen[l] = true
	}
	assert.Len(t, seen, 10)

	// same seed produces the same split
	trainX2, _, _, _ := preprocessing.TrainTestSplit(features, labels, 0.3, 42)
	assert.Equal(t, trainX, trainX2)
}

func TestKFold(t *testing.T) {
	folds := preprocessing.KFold(10, 5, 7)

	assert.Len(t, folds, 5)

	seen := make(map[int]int)
	for _, fold := range folds {
		train, val := fold[0], fold[1]

		assert.Len(t, val, 2)
		assert.Len(t, train, 8)

		trainSet := make(map[int]bool, len(train))
		for _, idx := range train {
			trainSet[idx] = true
		}
		for _, idx := range val {
			assert.False(t, trainSet[idx], "index %d in both train and validation", idx)
			seen[idx]++
		}
	}

	// every index must appear in exactly one fold's validation set
	assert.Len(t, seen, 10)
	for idx, count := range seen {
		assert.Equal(t, 1, count, "index %d", idx)
	}
}

func TestStandardize(t *testing.T) {
	data := [][]float64{{1, 10}, {2, 20}, {3, 30}}

	scaled := preprocessing.Standardize(data)

	for _, row := range scaled {
		assert.NotNil(t, row)
	}

	// mean of each scaled column should be ~0
	for j := 0; j < 2; j++ {
		sum := 0.0
		for _, row := range scaled {
			sum += row[j]
		}
		assert.InDelta(t, 0, sum/float64(len(scaled)), 1e-9)
	}
}

func TestMinMaxScale(t *testing.T) {
	data := [][]float64{{1, 10}, {2, 20}, {3, 30}}

	scaled := preprocessing.MinMaxScale(data)

	assert.Equal(t, []float64{0, 0}, scaled[0])
	assert.Equal(t, []float64{0.5, 0.5}, scaled[1])
	assert.Equal(t, []float64{1, 1}, scaled[2])
}

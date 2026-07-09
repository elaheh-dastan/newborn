package knn

import (
	"github.com/elaheh-dastan/newborn/distance"
	"github.com/elaheh-dastan/newborn/numeric"
)

// KNN classifies newData by finding the k nearest neighbours to it among
// currentData (using Euclidean distance) and returning the most frequent
// label among them.
func KNN[F numeric.Float, L comparable](currentData [][]F, labels []L, newData []F, k int) L {
	if len(currentData) != len(labels) {
		panic("length of current data and labels should be the same")
	}

	if k <= 0 || k > len(labels) {
		panic("k must be between 1 and the number of data points")
	}

	distances := make([]float64, len(currentData))

	for i := range distances {
		distances[i] = distance.Euclidean(currentData[i], newData)
	}

	insertionSort(distances, labels)

	firstK := labels[:k]

	return mode(firstK)
}

func insertionSort[L any](distances []float64, labels []L) {
	L2 := len(distances)

	for i := 0; i < L2; i++ {
		j := i
		for j > 0 && distances[j] < distances[j-1] {
			distances[j], distances[j-1] = distances[j-1], distances[j]
			labels[j], labels[j-1] = labels[j-1], labels[j]
			j -= 1
		}
	}
}

func mode[L comparable](labels []L) L {
	m := make(map[L]int)

	var res L
	max := 0

	for _, label := range labels {
		m[label]++
		if m[label] > max {
			max = m[label]
			res = label
		}
	}

	return res
}
